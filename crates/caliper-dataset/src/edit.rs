//! Offline dataset-level **edit operations** — delete / split / merge episodes
//! plus a caliper-only per-episode tags sidecar. Every op leaves a valid,
//! lerobot-loadable v3.0 dataset behind.
//!
//! # Implementation shape: read → rewrite → atomic swap
//!
//! Each op streams the source dataset through [`DatasetReader`] with the
//! transformation applied and re-records it with [`DatasetWriter`] into a
//! **sibling temp directory** (`<root>.caliper-edit-tmp`), then swaps:
//!
//! 1. build the full new dataset in `<root>.caliper-edit-tmp` and push it to
//!    the disk
//! 2. `rename(<root> → <root>.caliper-edit-old)`
//! 3. `rename(<root>.caliper-edit-tmp → <root>)`, both names pushed to the disk
//! 4. `remove_dir_all(<root>.caliper-edit-old)`
//!
//! **Crash behavior**: the original is untouched until step 2. A crash before
//! step 2 leaves at most a stray `.caliper-edit-tmp` sibling; a crash between
//! steps 2 and 3 leaves the dataset at `.caliper-edit-old` (rename it back by
//! hand); a crash between 3 and 4 leaves a stale `.caliper-edit-old` copy.
//! Ops refuse to run while either sibling exists, so a crashed edit is always
//! surfaced.
//!
//! **One at a time**: an op holds the dataset from before it reads it until
//! after the swap, against other edits and against a
//! [`DatasetWriter`], in any process; while another has it, it is
//! [`Error::Busy`]. (The lock is the file `.<name>.caliper-lock` beside the
//! dataset. It stays there, empty, and means nothing by itself.) Programs that
//! do not know of it, LeRobot among them, still have to be kept away by hand.
//!
//! # What the rewrite preserves — and what it doesn't
//!
//! Preserved: everything in `info.json` except the totals, `splits` and
//! `data_path`; per-frame values and timestamps, per-frame `task_index`
//! semantics; columns of `meta/episodes` this crate does not know (both halves
//! of a split keep them, a merge keeps the first episode's); files under
//! `meta/` it does not know, as they are (a sidecar that names episodes by
//! number is not renumbered; the tags below are); any other entry of the
//! dataset root (README, `images/`, …); and what a killed recording left under
//! `data/`, where a parquet file no episode points at gets `.orphan` added to
//! its name, because LeRobot would load it. Regenerated: episode/index
//! numbering (dense), `meta/tasks.parquet` (unused tasks dropped, indices
//! remapped first-seen), all per-episode stats bookkeeping in `meta/episodes`,
//! aggregated `meta/stats.json`, totals, and `splits` (reset to `train: 0:N`).
//! Image (`dtype: "image"`) features ride along byte-for-byte: episode
//! transforms are index-level, so each surviving frame's encoded PNG streams
//! through the writer verbatim (re-validated by decode on the way; image stats
//! are recomputed with everything else). Any other feature layout is rejected
//! loudly, dataset untouched.
//!
//! # Videos
//!
//! No mp4 is opened or re-encoded, only the time spans in `meta/episodes`
//! change, and the files move over as hard links (copies where the filesystem
//! has none), so an edit of a large dataset needs no second copy of its
//! videos:
//!
//! - **delete**: the other episodes keep their spans. An mp4 that only deleted
//!   episodes pointed at is left out of the rewritten dataset and so goes with
//!   the original; one that a surviving episode shares stays whole.
//! - **split**: two spans of the same mp4 that meet at `frame / fps` after the
//!   episode's start.
//! - **merge**: only where, for every camera, the second episode follows the
//!   first in the same mp4 without a gap; anything else would need
//!   re-encoding and is refused. A dataset with one mp4 per episode therefore
//!   cannot be merged.
//!
//! No pixel is looked at either, so the numbers about them come from
//! `meta/episodes`. When it has video stats for every remaining episode, those
//! of `meta/stats.json` are made from them after a delete, and are exact;
//! otherwise they stay and still include the deleted pixels. A split or a
//! merge changes nothing about the pixels of the whole dataset. A merged
//! episode has the stats of its two parts together; each half of a split has
//! those of the whole episode, which is approximate, with its share of the
//! count.
//!
//! # Timestamp semantics
//!
//! v3.0 stores one `timestamp` per frame that **restarts per episode**
//! (lerobot's writer records `frame_index / fps`; delta-timestamp windowing
//! compares values within one episode only). The ops keep that invariant:
//! deletion copies timestamps verbatim; the second half of a **split** is
//! rebased to start at 0; the second episode of a **merge** is rebased to
//! continue `1/fps` after the first (for a continuous-clock source recorded
//! at exactly `1/fps` cadence this reproduces the original values).
//!
//! # Tags sidecar
//!
//! Free-form per-episode tags live in `meta/caliper_tags.json` — a caliper
//! extension. lerobot 0.4.4 never globs `meta/` (it loads `info.json`,
//! `stats.json`, `tasks.parquet` and `episodes/*/*.parquet` by exact path), so
//! the extra file is invisible to it; the oracle proves a tagged dataset still
//! loads. Edit ops remap tag keys alongside episode renumbering.

use crate::Error;
use crate::fsops::{link_or_copy, publish, rename, sync_dir, sync_file, write_partial};
use crate::lock::Lock;
use crate::meta::{Info, format_chunk_file_path, format_video_path};
use crate::reader::{DatasetReader, EpisodeData, VideoSpan};
use crate::stats::FeatureStats;
use crate::writer::{
    DatasetSpec, DatasetWriter, EpisodeTable, FeatureSpec, RESERVED_FEATURES, element_names,
    height_width_channels, orphan_name, read_json_object, video_fact,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Dataset-relative path of the tags sidecar.
pub const TAGS_FILE: &str = "meta/caliper_tags.json";

// ===== tags sidecar =====

/// Read `meta/caliper_tags.json` → episode index → tags. Missing file = no
/// tags (returns an empty map); a present-but-malformed file is an error.
pub fn read_tags(root: impl AsRef<Path>) -> Result<BTreeMap<u64, Vec<String>>, Error> {
    let path = root.as_ref().join(TAGS_FILE);
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let raw = fs::read_to_string(&path)?;
    // JSON object keys are strings; parse them back to episode indices.
    let map: BTreeMap<String, Vec<String>> = serde_json::from_str(&raw)?;
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let idx: u64 = k
            .parse()
            .map_err(|_| Error::Format(format!("{TAGS_FILE}: non-integer episode key '{k}'")))?;
        out.insert(idx, v);
    }
    Ok(out)
}

/// Write the tags sidecar (episodes with an empty tag list are omitted).
/// `root` must already be a dataset (`meta/` must exist). Works while the
/// dataset is being recorded into; refused ([`Error::Busy`]) while an edit is
/// rewriting it, which would lose them.
pub fn write_tags(root: impl AsRef<Path>, tags: &BTreeMap<u64, Vec<String>>) -> Result<(), Error> {
    let meta = root.as_ref().join("meta");
    if !meta.is_dir() {
        return Err(Error::Format(format!(
            "{} is not a dataset (no meta/ directory)",
            root.as_ref().display()
        )));
    }
    // The lock alone does not say who has it; an edit has this folder too.
    let editing = siblings(&dataset_root(root.as_ref())?)?.0.exists();
    let _lock = if editing {
        Some(Lock::take(root.as_ref())?)
    } else {
        None
    };
    let map: BTreeMap<String, &Vec<String>> = tags
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let path = root.as_ref().join(TAGS_FILE);
    write_partial(&path, serde_json::to_string_pretty(&map)?.as_bytes(), false)?;
    Ok(publish(&path, false)?)
}

// ===== edit operations =====

/// Remove `episodes` (positions in the reader's episode order) and renumber
/// the survivors densely: `episode_index`, `index`/frame offsets and
/// `task_index` are all rewritten, now-unused tasks are dropped from
/// `meta/tasks.parquet`, per-episode + aggregated stats are recomputed, and
/// tags are remapped. Deleting every episode is refused (an episode-less
/// dataset is not lerobot-loadable). An mp4 no surviving episode points at
/// goes too; the [module docs](self) say what happens to videos in detail.
pub fn delete_episodes(root: impl AsRef<Path>, episodes: &[usize]) -> Result<(), Error> {
    let root = dataset_root(root.as_ref())?;
    let _lock = Lock::take(&root)?; // before anything is read
    let reader = DatasetReader::open(&root)?;
    let n = reader.total_episodes();
    if episodes.is_empty() {
        return Err(Error::Edit("no episodes to delete".into()));
    }
    let mut drop: Vec<usize> = episodes.to_vec();
    drop.sort_unstable();
    drop.dedup();
    if let Some(&bad) = drop.iter().find(|&&e| e >= n) {
        return Err(Error::Edit(format!("episode {bad} of {n}")));
    }
    if drop.len() == n {
        return Err(Error::Edit(
            "refusing to delete every episode (the result would not be loadable)".into(),
        ));
    }
    let survivors: Vec<usize> = (0..n).filter(|e| !drop.contains(e)).collect();
    let plan: Vec<PlannedEpisode> = survivors
        .iter()
        .map(|&e| PlannedEpisode {
            slices: vec![Slice::full(e, &reader)],
            tasks: reader.episodes()[e].tasks.clone(),
        })
        .collect();
    let old_tags = read_tags(&root)?;
    let new_tags: BTreeMap<u64, Vec<String>> = survivors
        .iter()
        .enumerate()
        .filter_map(|(new, &old)| old_tags.get(&(old as u64)).map(|t| (new as u64, t.clone())))
        .collect();
    rewrite(&root, &reader, &plan, &new_tags)
}

/// Split episode `episode` into two at local frame `frame` (`0 < frame < len`):
/// frames `[0, frame)` and `[frame, len)` become adjacent episodes, both
/// keeping the original episode's tasks and tags; the second half's
/// timestamps are rebased to start at 0. Its videos are not touched: the
/// halves are two spans of the same mp4. Later episodes shift up by one.
pub fn split_episode(root: impl AsRef<Path>, episode: usize, frame: usize) -> Result<(), Error> {
    let root = dataset_root(root.as_ref())?;
    let _lock = Lock::take(&root)?; // before anything is read
    let reader = DatasetReader::open(&root)?;
    let n = reader.total_episodes();
    if episode >= n {
        return Err(Error::Edit(format!("episode {episode} of {n}")));
    }
    let len = reader.episodes()[episode].length as usize;
    if frame == 0 || frame >= len {
        return Err(Error::Edit(format!(
            "split frame must be in (0, {len}), got {frame}"
        )));
    }
    let mut plan = Vec::with_capacity(n + 1);
    for e in 0..n {
        let tasks = reader.episodes()[e].tasks.clone();
        if e == episode {
            plan.push(PlannedEpisode {
                slices: vec![Slice::new(e, 0..frame)],
                tasks: tasks.clone(),
            });
            plan.push(PlannedEpisode {
                slices: vec![Slice::new(e, frame..len)],
                tasks,
            });
        } else {
            plan.push(PlannedEpisode {
                slices: vec![Slice::full(e, &reader)],
                tasks,
            });
        }
    }
    let old_tags = read_tags(&root)?;
    let mut new_tags = BTreeMap::new();
    for (old, tags) in &old_tags {
        let old = *old as usize;
        if old < episode {
            new_tags.insert(old as u64, tags.clone());
        } else if old == episode {
            // both halves inherit the split episode's tags
            new_tags.insert(old as u64, tags.clone());
            new_tags.insert(old as u64 + 1, tags.clone());
        } else {
            new_tags.insert(old as u64 + 1, tags.clone());
        }
    }
    rewrite(&root, &reader, &plan, &new_tags)
}

/// Merge two **adjacent** episodes (`second == first + 1`) into one. The
/// merged episode keeps `first`'s task list, unioned with `second`'s when they
/// differ (each frame keeps its own `task_index`); `second`'s timestamps are
/// rebased to continue `1/fps` after `first`'s last frame, keeping the
/// per-episode-relative timestamp invariant lerobot expects. Tags are the
/// union of both episodes'; later episodes shift down by one.
///
/// With cameras stored as video this works only when, for each of them,
/// `second` directly follows `first` in the same mp4 (as the halves of a split
/// do); otherwise it is refused, saying which camera is in the way.
pub fn merge_episodes(root: impl AsRef<Path>, first: usize, second: usize) -> Result<(), Error> {
    let root = dataset_root(root.as_ref())?;
    let _lock = Lock::take(&root)?; // before anything is read
    let reader = DatasetReader::open(&root)?;
    let n = reader.total_episodes();
    if first >= n || second >= n {
        return Err(Error::Edit(format!("episode {} of {n}", first.max(second))));
    }
    if second != first + 1 {
        return Err(Error::Edit(format!(
            "episodes {first} and {second} are not adjacent (need second == first + 1)"
        )));
    }
    check_videos_touch(&reader, first, second)?;
    let mut plan = Vec::with_capacity(n - 1);
    for e in 0..n {
        if e == second {
            continue;
        }
        if e == first {
            let mut tasks = reader.episodes()[first].tasks.clone();
            for t in &reader.episodes()[second].tasks {
                if !tasks.contains(t) {
                    tasks.push(t.clone());
                }
            }
            plan.push(PlannedEpisode {
                slices: vec![Slice::full(first, &reader), Slice::full(second, &reader)],
                tasks,
            });
        } else {
            plan.push(PlannedEpisode {
                slices: vec![Slice::full(e, &reader)],
                tasks: reader.episodes()[e].tasks.clone(),
            });
        }
    }
    let old_tags = read_tags(&root)?;
    let mut new_tags = BTreeMap::new();
    for (old, tags) in &old_tags {
        let old = *old as usize;
        if old < second {
            let entry: &mut Vec<String> = new_tags.entry(old.min(first) as u64).or_default();
            // `first` may collect from both `first` and `second` (old == first
            // stays at `first`; old == second folds into it below).
            for t in tags {
                if !entry.contains(t) {
                    entry.push(t.clone());
                }
            }
        } else if old == second {
            let entry: &mut Vec<String> = new_tags.entry(first as u64).or_default();
            for t in tags {
                if !entry.contains(t) {
                    entry.push(t.clone());
                }
            }
        } else {
            new_tags.insert(old as u64 - 1, tags.clone());
        }
    }
    rewrite(&root, &reader, &plan, &new_tags)
}

// ===== rewrite plumbing =====

/// One contiguous run of source frames feeding a new episode.
struct Slice {
    episode: usize,
    range: Range<usize>,
}

impl Slice {
    fn new(episode: usize, range: Range<usize>) -> Self {
        Self { episode, range }
    }
    fn len(&self) -> u64 {
        self.range.len() as u64
    }
    fn full(episode: usize, reader: &DatasetReader) -> Self {
        Self {
            episode,
            range: 0..reader.episodes()[episode].length as usize,
        }
    }
}

/// One episode of the rewritten dataset: source slices in order + its
/// episode-level task list.
struct PlannedEpisode {
    slices: Vec<Slice>,
    tasks: Vec<String>,
}

/// Canonicalize + sanity-check the dataset root.
fn dataset_root(root: &Path) -> Result<PathBuf, Error> {
    let canon = fs::canonicalize(root)
        .map_err(|e| Error::Format(format!("cannot resolve {}: {e}", root.display())))?;
    if !canon.is_dir() {
        return Err(Error::Format(format!(
            "{} is not a directory",
            canon.display()
        )));
    }
    Ok(canon)
}

/// Where an edit builds the new dataset, and where it puts the old one for the
/// moment of the swap.
fn siblings(root: &Path) -> Result<(PathBuf, PathBuf), Error> {
    let name = root
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Format(format!("bad dataset path {}", root.display())))?;
    Ok((
        root.with_file_name(format!("{name}.caliper-edit-tmp")),
        root.with_file_name(format!("{name}.caliper-edit-old")),
    ))
}

/// How far apart, in seconds, two spans may be and still count as touching:
/// LeRobot's own tolerance when it looks up a video frame by time.
const TOUCH_S: f64 = 1e-4;

/// Refuse a merge that would need re-encoding: the frames of the merged
/// episode are looked up at `from + i / fps` in one file, so those of `second`
/// must be exactly where `first`'s would continue.
fn check_videos_touch(reader: &DatasetReader, first: usize, second: usize) -> Result<(), Error> {
    let (a, b) = (&reader.episodes()[first], &reader.episodes()[second]);
    for (name, va) in &a.videos {
        let Some(vb) = b.videos.get(name) else {
            continue; // refused later, with the other missing videos
        };
        let why = if (va.chunk_index, va.file_index) != (vb.chunk_index, vb.file_index) {
            format!(
                "they are in different video files ({} and {})",
                video_file(reader.info(), name, va)?,
                video_file(reader.info(), name, vb)?
            )
        } else {
            let end = va.from_timestamp + a.length as f64 / f64::from(reader.fps());
            if (vb.from_timestamp - end).abs() <= TOUCH_S {
                continue;
            }
            format!(
                "in {} the first ends at {end:.4} s and the second starts at {:.4} s",
                video_file(reader.info(), name, va)?,
                vb.from_timestamp
            )
        };
        return Err(Error::Edit(format!(
            "episodes {first} and {second} cannot be merged: for camera '{name}' {why}, and \
             joining them would mean encoding the video again. Keep them as two episodes"
        )));
    }
    Ok(())
}

/// Dataset-relative path of the mp4 a span lies in.
fn video_file(info: &Info, name: &str, span: &VideoSpan) -> Result<String, Error> {
    let template = info
        .video_path
        .as_deref()
        .ok_or_else(|| Error::Format("info.json has video features but no 'video_path'".into()))?;
    format_video_path(template, name, span.chunk_index, span.file_index)
}

/// Rebuild `FeatureSpec`s from `info.json`. Editable features are flat
/// `float32` vectors, `dtype: "image"` camera features (whose PNG bytes
/// stream through the rewrite verbatim) and videos (whose spans do); anything
/// else is rejected loudly — the rewrite would silently drop it otherwise.
/// These only drive the rewrite: `info.json` keeps its own feature entries.
fn feature_specs(info: &Info) -> Result<Vec<FeatureSpec>, Error> {
    let mut specs = Vec::new();
    for (name, f) in &info.features {
        if RESERVED_FEATURES.contains(&name.as_str()) {
            continue;
        }
        if f.dtype == "image" || f.dtype == "video" {
            let &[h, w, c] = &height_width_channels(f)[..] else {
                return Err(Error::Edit(format!(
                    "{} feature '{name}' has shape {:?} — expected (height, width, channels)",
                    f.dtype, f.shape
                )));
            };
            let (h, w, c) = (h as usize, w as usize, c as usize);
            specs.push(if f.dtype == "image" {
                FeatureSpec::image(name.clone(), h, w, c)
            } else {
                let fact = |key| {
                    video_fact(f, key)
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                };
                FeatureSpec::video(name.clone(), h, w, c, fact("codec"), fact("pix_fmt"))
            });
            continue;
        }
        if f.dtype != "float32" || f.shape.len() != 1 {
            return Err(Error::Edit(format!(
                "feature '{name}' is dtype '{}' shape {:?} — edit ops only support flat float32 \
                 vector, image and video features",
                f.dtype, f.shape
            )));
        }
        specs.push(FeatureSpec::vector(
            name.clone(),
            f.shape[0] as usize,
            element_names(&f.names).filter(|n| n.len() as u64 == f.shape[0]),
        ));
    }
    if specs.is_empty() {
        return Err(Error::Edit("dataset declares no user features".into()));
    }
    Ok(specs)
}

/// Stream `plan` through a fresh writer in a sibling temp dir, then atomically
/// swap it in (see the module docs for the exact crash story).
fn rewrite(
    root: &Path,
    reader: &DatasetReader,
    plan: &[PlannedEpisode],
    tags: &BTreeMap<u64, Vec<String>>,
) -> Result<(), Error> {
    let info = reader.info();
    let specs = feature_specs(info)?;
    check_videos_present(root, reader)?;
    let parent = root
        .parent()
        .ok_or_else(|| Error::Format(format!("dataset {} has no parent dir", root.display())))?;
    let (tmp, old) = siblings(root)?;
    if old.exists() {
        return Err(Error::Edit(format!(
            "{} exists — leftover of a crashed edit; inspect/remove it first",
            old.display()
        )));
    }
    // `create_dir` fails if anything is already there. Our lock says that it
    // is nobody's any more, except where the filesystem has no locks: there
    // this is what keeps two edits apart.
    if let Err(e) = fs::create_dir(&tmp) {
        return Err(Error::Edit(format!(
            "cannot claim {} — leftover of a crashed edit; inspect/remove it first ({e})",
            tmp.display()
        )));
    }

    let result = carry_over(root, &tmp, reader, plan)
        .and_then(|()| build_into(&tmp, reader, info, specs, plan, tags))
        .and_then(|()| sync_tree(&tmp.join("data"), true))
        .and_then(|()| sync_tree(&tmp.join("meta"), true))
        .and_then(|()| sync_tree(&tmp, false));
    if let Err(e) = result {
        let _ = fs::remove_dir_all(&tmp); // best-effort cleanup; original untouched
        return Err(e);
    }

    // Swap. The original is untouched until this first rename.
    rename(root, &old)?;
    if let Err(e) = rename(&tmp, root) {
        // Try to restore the original so the failure is not destructive.
        let _ = rename(&old, root);
        let _ = fs::remove_dir_all(&tmp);
        return Err(e.into());
    }
    // Only once the new names are on the disk may the original go.
    sync_dir(parent)?;
    fs::remove_dir_all(&old)?;
    Ok(())
}

/// Write the whole transformed dataset into `tmp` (no swap here).
fn build_into(
    tmp: &Path,
    reader: &DatasetReader,
    info: &Info,
    specs: Vec<FeatureSpec>,
    plan: &[PlannedEpisode],
    tags: &BTreeMap<u64, Vec<String>>,
) -> Result<(), Error> {
    let fps = info.fps;
    let vector_names: Vec<String> = specs
        .iter()
        .filter(|s| !s.is_image() && !s.is_video())
        .map(|s| s.name.clone())
        .collect();
    let image_names: Vec<String> = specs
        .iter()
        .filter(|s| s.is_image())
        .map(|s| s.name.clone())
        .collect();
    let mut spec = DatasetSpec::new(fps, info.robot_type.clone().unwrap_or_default(), specs);
    spec.data_files_size_in_mb = info.data_files_size_in_mb;
    spec.chunks_size = info.chunks_size;
    let table = EpisodeTable::load(reader.root(), reader)?;
    let mut writer = DatasetWriter::replay(tmp, spec, reader, &table)?;
    let video_stats = planned_video_stats(reader, &table, plan);
    let frames: u64 = plan.iter().flat_map(|p| &p.slices).map(Slice::len).sum();
    if frames < reader.episodes().iter().map(|e| e.length).sum() {
        // Some are gone: what is said about all pixels must be about the rest.
        let sources: Vec<usize> = plan
            .iter()
            .flat_map(|p| p.slices.iter().map(|s| s.episode))
            .collect();
        for (name, stats) in &video_stats {
            let all: Vec<&FeatureStats> = stats.iter().collect();
            writer.replace_video_stats(name, &FeatureStats::merged(&all), |q| {
                table.quantile(name, q, &sources)
            });
        }
    }

    let all_tasks = reader.tasks();
    for (n, planned) in plan.iter().enumerate() {
        let mut frame_tasks: Vec<String> = Vec::new();
        // Timestamp of the last frame appended for THIS new episode, used to
        // rebase follow-on slices (merge) to continue at 1/fps cadence.
        let mut last_t: Option<f64> = None;
        let mut regular = true;
        for (slice_no, slice) in planned.slices.iter().enumerate() {
            let ep = reader.read_episode(slice.episode)?;
            if slice.range.end > ep.len() {
                return Err(Error::Edit(format!(
                    "slice {:?} out of range for episode {} (len {})",
                    slice.range,
                    slice.episode,
                    ep.len()
                )));
            }
            // Rebase rule (see module docs): the first slice keeps its
            // timestamps unless it starts mid-episode (split's second half →
            // start at 0); later slices continue after the previous one.
            // Where the source is regular, "after" is counted in frames: the
            // stored times are rounded to f32, and shifting rounded times
            // rounds twice, which 17 minutes into an episode is more than the
            // 0.1 ms by which LeRobot lets a video frame be off.
            let base = ep.timestamps[slice.range.start];
            let moved = (slice_no, slice.range.start) != (0, 0);
            regular = regular && on_the_beat(&ep, fps);
            let offset = match (slice_no, slice.range.start) {
                (0, 0) => 0.0,
                (0, _) => -base,
                _ => last_t.expect("previous slice appended frames") + 1.0 / f64::from(fps) - base,
            };
            for i in slice.range.clone() {
                let t = if moved && regular {
                    frame_tasks.len() as f64 / f64::from(fps)
                } else {
                    ep.timestamps[i] + offset
                };
                let mut values: Vec<(&str, &[f64])> = Vec::with_capacity(vector_names.len());
                let mut rows: Vec<Vec<f64>> = Vec::with_capacity(vector_names.len());
                for name in &vector_names {
                    let feat = ep.features.get(name).ok_or_else(|| {
                        Error::Format(format!(
                            "episode {} is missing feature '{name}'",
                            slice.episode
                        ))
                    })?;
                    rows.push(feat[i].iter().map(|&x| f64::from(x)).collect());
                }
                for (name, row) in vector_names.iter().zip(&rows) {
                    values.push((name.as_str(), row.as_slice()));
                }
                // Image bytes ride along untouched: episode transforms are
                // index-level, so frame `i`'s PNG is appended verbatim (the
                // writer re-validates each frame's decode against the spec).
                let mut images: Vec<(&str, &[u8])> = Vec::with_capacity(image_names.len());
                for name in &image_names {
                    let png = ep
                        .images
                        .get(name)
                        .and_then(|frames| frames.get(i))
                        .ok_or_else(|| {
                            Error::Format(format!(
                                "episode {} is missing image feature '{name}' frame {i}",
                                slice.episode
                            ))
                        })?;
                    images.push((name.as_str(), png.as_slice()));
                }
                writer.add_frame_replay(&values, &images, t)?;
                let ti = usize::try_from(ep.task_indices[i])
                    .ok()
                    .filter(|&x| x < all_tasks.len());
                let task = ti.map(|x| all_tasks[x].clone()).ok_or_else(|| {
                    Error::Format(format!(
                        "episode {}: frame {i} has task_index {} outside tasks.parquet ({})",
                        slice.episode,
                        ep.task_indices[i],
                        all_tasks.len()
                    ))
                })?;
                frame_tasks.push(task);
                last_t = Some(t);
            }
        }
        for (name, span) in planned_videos(reader, planned) {
            writer.register_replay(&name, span);
        }
        for (name, stats) in &video_stats {
            writer.set_replay_stats(name, stats[n].clone());
        }
        writer.save_episode_replay(&planned.tasks, &frame_tasks, planned.slices[0].episode)?;
    }
    writer.finalize()?;

    write_info(tmp, reader)?;
    write_tags(tmp, tags)?;
    Ok(())
}

/// True if every frame of the episode is where its number puts it, `i / fps`,
/// up to LeRobot's tolerance and the f32 it is stored as.
fn on_the_beat(ep: &EpisodeData, fps: u32) -> bool {
    ep.timestamps.iter().enumerate().all(|(i, t)| {
        let at = i as f64 / f64::from(fps);
        (t - at).abs() <= TOUCH_S.max(at * f64::from(f32::EPSILON))
    })
}

/// Per camera, the pixel stats of each planned episode, made from those the
/// episode table has for the episodes it comes from. A camera for which one of
/// them is missing is left out: its rows keep what they have.
fn planned_video_stats(
    reader: &DatasetReader,
    table: &EpisodeTable,
    plan: &[PlannedEpisode],
) -> BTreeMap<String, Vec<FeatureStats>> {
    let mut out = BTreeMap::new();
    for (name, f) in &reader.info().features {
        if f.dtype != "video" {
            continue;
        }
        let source = table.stats_by_episode(name);
        let of_slice = |s: &Slice| {
            let mut stats = source.get(s.episode)?.clone()?;
            let whole = reader.episodes()[s.episode].length;
            if s.len() < whole {
                for n in &mut stats.count {
                    let upto = |frame: usize| *n * frame as u64 / whole;
                    *n = (upto(s.range.end) - upto(s.range.start)).max(1);
                }
            }
            Some(stats)
        };
        let of_episode = |p: &PlannedEpisode| {
            let parts: Vec<FeatureStats> = p.slices.iter().map(of_slice).collect::<Option<_>>()?;
            Some(match &parts[..] {
                [one] => one.clone(), // to the last bit
                _ => FeatureStats::merged(&parts.iter().collect::<Vec<_>>()),
            })
        };
        if let Some(stats) = plan.iter().map(of_episode).collect::<Option<_>>() {
            out.insert(name.clone(), stats);
        }
    }
    out
}

/// Per camera, the stretch of video the planned episode covers.
fn planned_videos(reader: &DatasetReader, planned: &PlannedEpisode) -> BTreeMap<String, VideoSpan> {
    let fps = f64::from(reader.fps());
    let mut out: BTreeMap<String, VideoSpan> = BTreeMap::new();
    for slice in &planned.slices {
        let source = &reader.episodes()[slice.episode];
        for (name, span) in &source.videos {
            let mut span = *span;
            // The end is moved first: it is counted from the source's start.
            if slice.range.end < source.length as usize {
                span.to_timestamp = span.from_timestamp + slice.range.end as f64 / fps;
            }
            if slice.range.start > 0 {
                span.from_timestamp += slice.range.start as f64 / fps;
            }
            out.entry(name.clone())
                .and_modify(|joined| joined.to_timestamp = span.to_timestamp)
                .or_insert(span);
        }
    }
    out
}

/// Every mp4 the episodes point at must be there before anything is built: a
/// dataset whose videos were not downloaded cannot be carried over.
fn check_videos_present(root: &Path, reader: &DatasetReader) -> Result<(), Error> {
    for (i, e) in reader.episodes().iter().enumerate() {
        for (name, f) in &reader.info().features {
            if f.dtype != "video" {
                continue;
            }
            let span = e.videos.get(name).ok_or_else(|| {
                Error::Format(format!(
                    "episode {i} does not say where its '{name}' video is (no videos/{name}/* \
                     columns in meta/episodes)"
                ))
            })?;
            let rel = video_file(reader.info(), name, span)?;
            if !root.join(&rel).is_file() {
                return Err(Error::Edit(format!(
                    "episode {i} points at {rel}, which is not there; download the dataset's \
                     videos first (nothing was changed)"
                )));
            }
        }
    }
    Ok(())
}

/// Bring everything the rewrite does not make itself into the new tree: the
/// swap removes the original folder, and an edit must not destroy what it does
/// not understand. The only files left behind on purpose are mp4s that only
/// episodes outside `plan` point at.
fn carry_over(
    root: &Path,
    tmp: &Path,
    reader: &DatasetReader,
    plan: &[PlannedEpisode],
) -> Result<(), Error> {
    let info = reader.info();
    let mut dropped: HashSet<PathBuf> = HashSet::new();
    for e in reader.episodes() {
        for (name, span) in &e.videos {
            dropped.insert(root.join(video_file(info, name, span)?));
        }
    }
    for slice in plan.iter().flat_map(|p| &p.slices) {
        for (name, span) in &reader.episodes()[slice.episode].videos {
            dropped.remove(&root.join(video_file(info, name, span)?));
        }
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == "data" || name == "meta" {
            continue;
        }
        copy_tree(&entry.path(), &tmp.join(&name), &dropped)?;
    }

    // meta/: what the writer makes anew stays behind, with any staged copy of
    // it a killed commit left.
    let made = [
        "info.json",
        "stats.json",
        "tasks.parquet",
        "episodes",
        "caliper_tags.json",
    ];
    fs::create_dir_all(tmp.join("meta"))?;
    for entry in fs::read_dir(root.join("meta"))? {
        let entry = entry?;
        let name = entry.file_name();
        let plain = name.to_string_lossy();
        if !made.contains(&plain.strip_suffix(".partial").unwrap_or(&plain)) {
            copy_tree(&entry.path(), &tmp.join("meta").join(&name), &dropped)?;
        }
    }

    // data/: whatever is not an episode's file.
    let used = reader
        .episodes()
        .iter()
        .map(|e| {
            let rel =
                format_chunk_file_path(&info.data_path, e.data_chunk_index, e.data_file_index)?;
            Ok(root.join(rel))
        })
        .collect::<Result<HashSet<_>, Error>>()?;
    copy_leftovers(&root.join("data"), &tmp.join("data"), &used)
}

/// Copy the files under `src` that are not in `used`. A parquet file among
/// them would be loaded by LeRobot as part of the dataset, so it is renamed.
fn copy_leftovers(src: &Path, dst: &Path, used: &HashSet<PathBuf>) -> Result<(), Error> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let (from, to) = (entry.path(), dst.join(entry.file_name()));
        if fs::symlink_metadata(&from)?.is_dir() {
            copy_leftovers(&from, &to, used)?;
        } else if !used.contains(&from) {
            let to = if from.extension().is_some_and(|e| e == "parquet") {
                dst.join(orphan_name(&from, &[src, dst]))
            } else {
                to
            };
            copy_tree(&from, &to, &HashSet::new())?;
        }
    }
    Ok(())
}

/// Give everything under `src` a second name under `dst` (or copy it), except
/// the files in `skip`; anything but plain files and directories (symlink,
/// fifo, …) is a loud refusal, dataset untouched.
fn copy_tree(src: &Path, dst: &Path, skip: &HashSet<PathBuf>) -> Result<(), Error> {
    let meta = fs::symlink_metadata(src)?;
    if meta.is_dir() {
        fs::create_dir_all(dst)?;
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            copy_tree(&entry.path(), &dst.join(entry.file_name()), skip)?;
        }
    } else if meta.is_file() {
        if !skip.contains(src) && link_or_copy(src, dst)? {
            sync_file(dst)?;
        }
    } else {
        return Err(Error::Edit(format!(
            "refusing to edit: {} is neither a plain file nor a directory — the rewrite \
             cannot preserve it, and the swap would destroy it",
            src.display()
        )));
    }
    Ok(())
}

/// Push a tree to the disk before the original is given up: its directories
/// and, with `files`, the files too (those carried over by a hard link are
/// where they were).
fn sync_tree(dir: &Path, files: bool) -> Result<(), Error> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            sync_tree(&path, files)?;
        } else if files {
            sync_file(&path)?;
        }
    }
    Ok(sync_dir(dir)?)
}

/// `info.json` of the edited dataset: the source's, key for key, with what the
/// rewrite changed taken from the file the writer made.
fn write_info(tmp: &Path, reader: &DatasetReader) -> Result<(), Error> {
    let mut info = read_json_object(&reader.root().join("meta/info.json"))?;
    let path = tmp.join("meta/info.json");
    let made = read_json_object(&path)?;
    for key in [
        "codebase_version",
        "total_episodes",
        "total_frames",
        "total_tasks",
        "splits",
        "data_path",
    ] {
        info.insert(key.into(), made[key].clone());
    }
    fs::write(&path, serde_json::to_string_pretty(&info)?)?;
    Ok(())
}
