//! [`DatasetWriter`] — streams frames into the LeRobotDataset v3.0 layout.
//!
//! Lifecycle: [`DatasetWriter::create`] → [`add_frame`](DatasetWriter::add_frame)
//! (repeat) → [`save_episode`](DatasetWriter::save_episode) (repeat) →
//! [`finalize`](DatasetWriter::finalize). Episode frames are written to the
//! current `data/chunk-XXX/file-XXX.parquet` as one row group per episode
//! (exactly like lerobot's `pq.ParquetWriter.write_table` per episode), files
//! roll by the same predictive size rule lerobot uses, and episode metadata is
//! buffered and written to `meta/episodes/` on finalize. Dropping the writer
//! auto-finalizes, so a forgotten `finalize()` can never truncate the dataset.
//!
//! Camera data: declare [`FeatureKind::Image`] features and record through
//! [`add_frame_with_images`](DatasetWriter::add_frame_with_images) with one
//! pre-encoded PNG per image feature per frame — encoding stays on the
//! producer side; the writer validates each frame by decoding (shape/8-bit),
//! stores the bytes verbatim in the `struct<bytes, path>` layout lerobot's
//! own writer embeds, and computes the per-channel `(c, 1, 1)` stats lerobot
//! expects in `meta/stats.json`.
//!
//! Cameras stored as lerobot's OTHER camera dtype, `video`, are supported too:
//! declare [`FeatureKind::Video`] features, write the mp4s yourself (this
//! crate encodes no video), and hand the writer each episode's slot in the
//! `videos/{key}/chunk-XXX/file-XXX.mp4` layout via
//! [`register_episode_video`](DatasetWriter::register_episode_video) plus the
//! pixel stats, per episode
//! ([`set_episode_video_stats`](DatasetWriter::set_episode_video_stats)) or for
//! the whole dataset ([`set_video_stats`](DatasetWriter::set_video_stats)). The
//! writer then owns everything `meta/` needs: the four `videos/{key}/*`
//! episode columns, the `dtype: "video"` `info.json` entry with its container
//! `info` sub-dict, and `video_path` — and it verifies at
//! [`finalize`](DatasetWriter::finalize) that every referenced mp4 exists.

mod append;
pub(crate) use append::{
    EpisodeTable, element_names, height_width_channels, orphan_name, video_fact,
};
#[cfg(test)]
mod crash_tests;

use crate::fsops::{self, create_dirs, partial_path, publish};
use crate::lock::Lock;
use crate::meta::{
    DEFAULT_CHUNK_SIZE, DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_DATA_PATH, DEFAULT_EPISODES_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB, DEFAULT_VIDEO_PATH, FeatureInfo, Info, format_chunk_file_path,
    format_video_path, next_chunk_file,
};
use crate::reader::{DatasetReader, VideoSpan};
use crate::stats::{FeatureStats, Quantile, aggregate_quantiles, aggregate_stats, quantiles_of};
use crate::table::{conform, field, stack};
use crate::{CODEBASE_VERSION, Error};
use arrow::array::{
    Array, ArrayRef, BinaryBuilder, FixedSizeListBuilder, Float32Array, Float32Builder,
    Float64Array, Float64Builder, Int64Array, Int64Builder, LargeStringArray, ListBuilder,
    RecordBatchOptions, StringBuilder, StructArray, UInt32Array,
};
use arrow::compute::{cast, take_record_batch};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Feature names lerobot adds implicitly to every dataset — the writer owns
/// these columns, so user features may not shadow them.
pub const RESERVED_FEATURES: [&str; 5] = [
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
];

/// What one user data feature holds per frame.
#[derive(Clone, Debug)]
pub enum FeatureKind {
    /// A fixed-width `float32` vector (e.g. `observation.state`, one element
    /// per joint).
    Vector {
        dim: usize,
        /// Optional per-element names (joint names); `names: null` when absent.
        names: Option<Vec<String>>,
    },
    /// A camera frame stored as lerobot's `dtype: "image"`: the data parquet
    /// carries an Arrow `struct<bytes: binary, path: string>` column whose
    /// `bytes` is one complete PNG file per frame (HF `datasets.Image`
    /// storage). The writer takes PRE-ENCODED PNG bytes — encoding stays on
    /// the producer side — and validates each frame's decoded
    /// height/width/channels against this spec.
    Image {
        height: usize,
        width: usize,
        channels: usize,
    },
    /// A camera stream stored as lerobot's `dtype: "video"`: the frames live
    /// in `videos/{key}/chunk-XXX/file-XXX.mp4` and the data parquet carries
    /// NO column for the key at all. The writer never encodes video — the
    /// caller produces the mp4s and hands over each episode's slot in that
    /// layout via
    /// [`register_episode_video`](DatasetWriter::register_episode_video) plus
    /// the pixel stats via [`set_video_stats`](DatasetWriter::set_video_stats);
    /// the writer owns the four `videos/{key}/*` columns of `meta/episodes`,
    /// the `info.json` entry, and `video_path`.
    ///
    /// `codec` is the CONTAINER-level canonical name lerobot's
    /// `get_video_info` reads back (`"av1"`, `"h264"` — not the encoder name
    /// `libsvtav1`), `pix_fmt` the pixel format the file was encoded in
    /// (`"yuv420p"`); both are facts about the caller's encoder, so both are
    /// caller-supplied.
    Video {
        height: usize,
        width: usize,
        channels: usize,
        codec: String,
        pix_fmt: String,
    },
}

/// One user data feature. See [`FeatureKind`] for the per-frame payloads.
#[derive(Clone, Debug)]
pub struct FeatureSpec {
    pub name: String,
    pub kind: FeatureKind,
}

impl FeatureSpec {
    pub fn vector(name: impl Into<String>, dim: usize, names: Option<Vec<String>>) -> Self {
        Self {
            name: name.into(),
            kind: FeatureKind::Vector { dim, names },
        }
    }

    /// An image feature of `height` × `width` pixels with `channels` samples
    /// per pixel (3 = RGB, 1 = grayscale, 4 = RGBA — must match what the PNG
    /// frames decode to).
    pub fn image(name: impl Into<String>, height: usize, width: usize, channels: usize) -> Self {
        Self {
            name: name.into(),
            kind: FeatureKind::Image {
                height,
                width,
                channels,
            },
        }
    }

    /// A `dtype: "video"` camera feature of `height` × `width` pixels. See
    /// [`FeatureKind::Video`] for what the writer does and does not own.
    pub fn video(
        name: impl Into<String>,
        height: usize,
        width: usize,
        channels: usize,
        codec: impl Into<String>,
        pix_fmt: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: FeatureKind::Video {
                height,
                width,
                channels,
                codec: codec.into(),
                pix_fmt: pix_fmt.into(),
            },
        }
    }

    pub fn is_image(&self) -> bool {
        matches!(self.kind, FeatureKind::Image { .. })
    }

    pub fn is_video(&self) -> bool {
        matches!(self.kind, FeatureKind::Video { .. })
    }
}

/// Dataset-level configuration for [`DatasetWriter::create`].
#[derive(Clone, Debug)]
pub struct DatasetSpec {
    pub fps: u32,
    pub robot_type: String,
    pub features: Vec<FeatureSpec>,
    /// Data files roll to the next `file-XXX.parquet` once they would exceed
    /// this size (default 100, like lerobot). Fractional values are honored so
    /// tests can roll at tiny sizes; the value is recorded in `info.json`.
    pub data_files_size_in_mb: f64,
    /// Max files per `chunk-XXX` directory (default 1000, like lerobot).
    pub chunks_size: u64,
}

impl DatasetSpec {
    pub fn new(fps: u32, robot_type: impl Into<String>, features: Vec<FeatureSpec>) -> Self {
        Self {
            fps,
            robot_type: robot_type.into(),
            features,
            data_files_size_in_mb: DEFAULT_DATA_FILE_SIZE_IN_MB,
            chunks_size: DEFAULT_CHUNK_SIZE,
        }
    }
}

struct EpisodeRecord {
    episode_index: i64,
    /// Episode-level task strings (the `tasks` list column of `meta/episodes`).
    /// Always exactly one for `save_episode`; edit ops may merge episodes with
    /// different tasks, producing a multi-entry list (lerobot's own converter
    /// emits a list here too).
    tasks: Vec<String>,
    length: u64,
    chunk_index: u64,
    file_index: u64,
    from_index: i64,
    to_index: i64,
    /// Per feature with frames in the data file, the stats of this episode.
    stats: BTreeMap<String, FeatureStats>,
    /// Same features, the values at [`Prior::quantiles`] (in that order); empty
    /// when the dataset has no quantiles.
    quantiles: BTreeMap<String, Vec<Vec<f64>>>,
    /// Per video feature, where this episode's frames live. Always covers
    /// every declared video feature (`save_episode` refuses otherwise).
    videos: BTreeMap<String, VideoSpan>,
    /// Per video feature, the pixel stats of this episode, where the caller
    /// gave them.
    video_stats: BTreeMap<String, FeatureStats>,
    /// Row of [`Prior::source_rows`] whose other columns this episode keeps.
    source_row: Option<usize>,
}

/// What was in the dataset before this writer: all empty for a new one.
#[derive(Default)]
struct Prior {
    /// The writer continues a dataset ([`DatasetWriter::append`]).
    resumed: bool,
    /// Episodes and frames already recorded; new ones are numbered from here.
    episodes: usize,
    frames: i64,
    /// Data files those episodes point at.
    data_files: HashSet<(u64, u64)>,
    /// Column types of its newest data file. New files get the same: readers
    /// that load `data/` as one table expect one type per column.
    data_schema: Option<SchemaRef>,
    /// `meta/tasks.parquet` as found: rewritten with its own columns when a
    /// new task turns up, and not touched otherwise.
    task_table: Option<RecordBatch>,
    /// Stats over those episodes, per feature with frames in the data files.
    stats: BTreeMap<String, FeatureStats>,
    /// `meta/stats.json` as found; what this writer does not compute stays.
    stats_json: Map<String, Value>,
    /// The quantiles (`q01`, …) the dataset carries. LeRobot versions differ
    /// here, so they are written only where they already are.
    quantiles: Vec<Quantile>,
    /// The columns new episode rows must have, see [`conform`].
    episode_schema: Option<SchemaRef>,
    /// Finished episodes that share the episode file this writer replaces.
    /// Only after a kill inside a commit, see [`DatasetWriter::append`].
    kept_rows: Option<RecordBatch>,
    /// Last mp4 in use, per video feature.
    last_video: BTreeMap<String, (u64, u64)>,
    /// An edit's source episodes, for the columns the writer does not make.
    source_rows: Option<RecordBatch>,
}

/// Whole-dataset pixel stats of one video feature: `stats` stand for
/// everything up to the first `upto` episodes of this writer, later episodes
/// are folded on top.
struct VideoTotal {
    stats: FeatureStats,
    upto: usize,
    /// Newer than the entry in the dataset's stats.json.
    replaces: bool,
}

/// A finished data file (footer written) that still has its `.partial` name.
struct SealedFile {
    path: PathBuf,
    chunk_index: u64,
    file_index: u64,
}

/// The `meta/` files staged for one commit, `None` where nothing changed.
struct StagedMeta {
    tasks: Option<PathBuf>,
    episodes: Option<PathBuf>,
    stats: PathBuf,
    info: PathBuf,
}

struct OpenDataFile {
    writer: ArrowWriter<File>,
    /// Final path; the file is written as `<path>.partial` and renamed here
    /// by [`DatasetWriter::publish_all`].
    path: PathBuf,
    chunk_index: u64,
    file_index: u64,
    frames: u64,
}

/// True when `dir` exists and holds any regular file at any depth, not
/// counting `except`.
fn has_any_file(dir: &Path, except: &Path) -> Result<bool, Error> {
    if !dir.is_dir() {
        return Ok(false);
    }
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            if has_any_file(&path, except)? {
                return Ok(true);
            }
        } else if path != except {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Refuse a spec that cannot be written. `any_video` lets through videos this
/// crate would not declare for a new dataset (depth, one channel): an edit
/// carries them over without looking inside.
fn validate(spec: &DatasetSpec, any_video: bool) -> Result<(), Error> {
    if spec.features.is_empty() {
        return Err(Error::State("dataset needs at least one feature".into()));
    }
    if spec.fps == 0 {
        return Err(Error::State("fps must be positive".into()));
    }
    if spec.chunks_size == 0 {
        return Err(Error::State("chunks_size must be positive".into()));
    }
    if !spec.data_files_size_in_mb.is_finite() || spec.data_files_size_in_mb <= 0.0 {
        return Err(Error::State(
            "data_files_size_in_mb must be positive".into(),
        ));
    }
    let mut seen: Vec<&str> = Vec::new();
    for f in &spec.features {
        if f.name.contains('/') {
            return Err(Error::State(format!(
                "feature name '{}' may not contain '/'",
                f.name
            )));
        }
        if RESERVED_FEATURES.contains(&f.name.as_str()) {
            return Err(Error::State(format!(
                "feature name '{}' is reserved",
                f.name
            )));
        }
        match &f.kind {
            FeatureKind::Vector { dim, names } => {
                if *dim == 0 {
                    return Err(Error::State(format!(
                        "feature '{}' must have dim >= 1",
                        f.name
                    )));
                }
                if let Some(names) = names
                    && names.len() != *dim
                {
                    return Err(Error::State(format!(
                        "feature '{}': {} names for dim {}",
                        f.name,
                        names.len(),
                        dim
                    )));
                }
            }
            FeatureKind::Image {
                height,
                width,
                channels,
            } => {
                if *height == 0 || *width == 0 {
                    return Err(Error::State(format!(
                        "image feature '{}': height and width must be >= 1, got {height}x{width}",
                        f.name
                    )));
                }
                // PNG carries 1 (gray), 2 (gray+alpha), 3 (RGB) or 4
                // (RGBA) samples per pixel; anything else can never match
                // a decoded frame.
                if !(1..=4).contains(channels) {
                    return Err(Error::State(format!(
                        "image feature '{}': channels must be 1..=4, got {channels}",
                        f.name
                    )));
                }
            }
            FeatureKind::Video {
                height,
                width,
                channels,
                codec,
                pix_fmt,
            } => {
                if *height == 0 || *width == 0 {
                    return Err(Error::State(format!(
                        "video feature '{}': height and width must be >= 1, got {height}x{width}",
                        f.name
                    )));
                }
                // Decoded video frames are RGB (lerobot hands policies a
                // 3-channel CHW tensor whatever the container's chroma
                // layout); anything else would put a shape in info.json
                // that no decode can produce.
                if *channels != 3 && !any_video {
                    return Err(Error::State(format!(
                        "video feature '{}': channels must be 3 (decoded video frames are \
                         RGB), got {channels}",
                        f.name
                    )));
                }
                if codec.trim().is_empty() || pix_fmt.trim().is_empty() {
                    return Err(Error::State(format!(
                        "video feature '{}': codec and pix_fmt must be non-empty (the \
                         container facts lerobot reads back from the mp4)",
                        f.name
                    )));
                }
            }
        }
        if seen.contains(&f.name.as_str()) {
            return Err(Error::State(format!("duplicate feature '{}'", f.name)));
        }
        seen.push(&f.name);
    }
    Ok(())
}

/// Per-channel pixel statistics of ONE decoded frame, in lerobot's normalized
/// [0, 1] scale (`pixel / 255`). Folded per episode in `episode_stats`.
struct PixelStats {
    min: Vec<f64>,
    max: Vec<f64>,
    sum: Vec<f64>,
    sumsq: Vec<f64>,
    /// Per channel, how many pixels have each of the 256 values.
    levels: Vec<[u32; 256]>,
    /// Pixels per frame (`height * width`) — constant per feature by
    /// construction, so folding across frames stays exact.
    pixels: u64,
}

/// One buffered image frame: the caller's PNG bytes verbatim + the channel
/// stats computed from the validating decode at `add_frame` time.
struct ImageFrame {
    png: Vec<u8>,
    stats: PixelStats,
}

/// Per-feature episode buffer, matching the [`FeatureKind`] of its spec.
enum FeatureBuf {
    /// Flattened `f32` rows (`dim` values per frame).
    Vector(Vec<f32>),
    /// One pre-encoded PNG per frame.
    Image(Vec<ImageFrame>),
    /// Video features buffer nothing — their frames never enter the data
    /// parquet. The variant keeps `buf` index-aligned with `spec.features`.
    Video,
}

/// Streaming LeRobotDataset v3.0 writer. See the [module docs](self).
pub struct DatasetWriter {
    root: PathBuf,
    spec: DatasetSpec,
    /// Per-feature buffer for the episode being recorded (parallel to
    /// `spec.features`).
    buf: Vec<FeatureBuf>,
    buf_times: Vec<f64>,
    tasks: Vec<String>,
    /// How many of `tasks` the file on disk holds; `None` before it exists.
    tasks_on_disk: Option<usize>,
    prior: Prior,
    /// Episodes saved by this writer (after `prior.episodes`).
    episodes: Vec<EpisodeRecord>,
    /// Video spans registered for the episode being recorded, keyed by feature
    /// name; consumed by `save_episode`, dropped by `discard_buffered`.
    pending_videos: BTreeMap<String, VideoSpan>,
    /// Pixel stats of the episode being recorded, same life as the spans.
    pending_video_stats: BTreeMap<String, FeatureStats>,
    /// Caller-supplied pixel stats per video feature (the writer decodes no
    /// mp4s), see [`DatasetWriter::video_stats`].
    video_totals: BTreeMap<String, VideoTotal>,
    global_index: i64,
    data: Option<OpenDataFile>,
    /// Finished data files waiting for the episode table that names them.
    sealed: Vec<SealedFile>,
    next_chunk: u64,
    next_file: u64,
    /// The one `meta/episodes` file this writer writes, `(chunk, file)`.
    episode_file: (u64, u64),
    data_path: String,
    video_path: String,
    /// `total_episodes` of the `info.json` on disk, as this writer found or
    /// left it; `None` while there is none.
    published: Option<u64>,
    /// Something is not on disk yet.
    dirty: bool,
    /// The last commit failed after its episodes were in place, see
    /// [`DatasetWriter::publish`].
    unpublished: bool,
    /// The episode table on disk may name episodes that did not make it.
    table_ahead: bool,
    /// Folders in which a file was put in place or a folder made, and which
    /// were not pushed to the disk since.
    unflushed: BTreeSet<PathBuf>,
    finalized: bool,
    /// See [`DatasetWriter::set_commit_every_episode`].
    commit_every_episode: bool,
    /// Folders whose names were already pushed to the disk.
    synced_dirs: HashSet<PathBuf>,
    /// Released when the writer is gone. `None` for an edit, which has it.
    _lock: Option<Lock>,
}

impl DatasetWriter {
    /// Create a fresh dataset at `root`. Fails if `root` already holds one.
    ///
    /// For as long as the writer lives, nothing else can record into the
    /// dataset or [edit](crate::edit) it, in this process or another
    /// ([`Error::Busy`]).
    pub fn create(root: impl AsRef<Path>, spec: DatasetSpec) -> Result<Self, Error> {
        validate(&spec, false)?;
        let root = root.as_ref().to_path_buf();
        // The caller may have made the folder itself, just now.
        let mut unflushed = BTreeSet::from([fsops::parent(&root).to_path_buf()]);
        create_dirs(fsops::parent(&root), &mut unflushed)?;
        let lock = Lock::take(&root)?;
        if root.join("meta/info.json").exists() {
            return Err(Error::State(format!(
                "refusing to overwrite existing dataset at {}",
                root.display()
            )));
        }
        // A crashed recording leaves data files (and possibly partial meta)
        // without info.json: still someone's data, never write over it.
        // (`videos/` is the caller's: video recorders may set it up first. A
        // staged info.json alone is ours, from a kill before the first commit
        // had written anything else: no recording in it.)
        let staged_info = partial_path(&root.join("meta/info.json"));
        if has_any_file(&root.join("meta"), &staged_info)?
            || has_any_file(&root.join("data"), &staged_info)?
        {
            return Err(Error::State(format!(
                "refusing to write into {}: its meta/ or data/ already holds files (an \
                 unfinished or crashed recording?) — pick a new folder",
                root.display()
            )));
        }
        create_dirs(&root.join("meta"), &mut unflushed)?;
        create_dirs(&root.join("data"), &mut unflushed)?;
        unflushed.insert(root.clone());
        let mut writer = Self::start(root, spec, Prior::default(), Some(lock));
        writer.dirty = true; // a dataset without episodes is one too
        writer.unflushed = unflushed;
        Ok(writer)
    }

    /// A writer that puts its first episode after `prior`. Dropped as it is,
    /// it writes nothing.
    fn start(root: PathBuf, spec: DatasetSpec, prior: Prior, lock: Option<Lock>) -> Self {
        let buf = spec
            .features
            .iter()
            .map(|f| match f.kind {
                FeatureKind::Vector { .. } => FeatureBuf::Vector(Vec::new()),
                FeatureKind::Image { .. } => FeatureBuf::Image(Vec::new()),
                FeatureKind::Video { .. } => FeatureBuf::Video,
            })
            .collect();
        Self {
            root,
            spec,
            buf,
            buf_times: Vec::new(),
            tasks: Vec::new(),
            tasks_on_disk: None,
            global_index: prior.frames,
            prior,
            episodes: Vec::new(),
            pending_videos: BTreeMap::new(),
            pending_video_stats: BTreeMap::new(),
            video_totals: BTreeMap::new(),
            data: None,
            sealed: Vec::new(),
            next_chunk: 0,
            next_file: 0,
            episode_file: (0, 0),
            data_path: DEFAULT_DATA_PATH.into(),
            video_path: DEFAULT_VIDEO_PATH.into(),
            published: None,
            dirty: false,
            unpublished: false,
            table_ahead: false,
            unflushed: BTreeSet::new(),
            finalized: false,
            commit_every_episode: false,
            synced_dirs: HashSet::new(),
            _lock: lock,
        }
    }

    /// The pixel statistics `meta/stats.json` holds, or will hold at the next
    /// commit, for the video feature `key`; `None` when there are none yet.
    /// After [`append`](Self::append) this is what the dataset came with, and
    /// `count` says how many frames the numbers were made from (older LeRobot
    /// versions count only the frames they sampled, so it can be lower than
    /// the number of frames recorded).
    ///
    /// A caller that hands over whole-dataset numbers
    /// ([`set_video_stats`](Self::set_video_stats)) folds its new pixels into
    /// these with [`aggregate_stats`]. One that uses
    /// [`set_episode_video_stats`](Self::set_episode_video_stats) need not:
    /// the writer folds.
    pub fn video_stats(&self, key: &str) -> Option<FeatureStats> {
        let total = self.video_totals.get(key);
        let upto = total.map_or(0, |t| t.upto.min(self.episodes.len()));
        let parts: Vec<&FeatureStats> = total
            .map(|t| &t.stats)
            .into_iter()
            .chain(
                self.episodes[upto..]
                    .iter()
                    .filter_map(|e| e.video_stats.get(key)),
            )
            .collect();
        (!parts.is_empty()).then(|| FeatureStats::merged(&parts))
    }

    /// Pixel statistics of the episode being recorded for the video feature
    /// `key`, same scale and shape as [`set_video_stats`](Self::set_video_stats)
    /// but over this episode's frames only (`count = [frames]`). Call before
    /// [`save_episode`](Self::save_episode). The writer stores them with the
    /// episode, as LeRobot does, and folds them into the dataset's numbers,
    /// so every commit leaves a complete `meta/stats.json`.
    pub fn set_episode_video_stats(&mut self, key: &str, stats: FeatureStats) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::State("writer already finalized".into()));
        }
        self.check_video_stats(key, &stats)?;
        self.pending_video_stats.insert(key.to_string(), stats);
        Ok(())
    }

    /// Crash safety for live recording. When on, every
    /// [`save_episode`](Self::save_episode) finishes that episode's data file
    /// and updates `meta/`, each file written under a temporary name, pushed
    /// to the disk (fsync) and then renamed, `info.json` last. Once
    /// `save_episode` has returned, the episode survives a crash, a kill and a
    /// power cut; at any moment before that, the dataset opens with every
    /// episode saved earlier and only the take in progress is lost. If it
    /// returns an error, that says which of the two it is.
    ///
    /// The episode's mp4s are part of it: they must be on disk, complete, when
    /// `save_episode` is called (it refuses otherwise, keeping the frames) and
    /// are pushed to the disk with the rest. On a filesystem that cannot be
    /// told to flush, such as some network shares, a power cut can still cost
    /// the last episodes.
    ///
    /// Costs one data file per episode (still the standard v3.0 layout,
    /// addressed by `data/chunk_index` + `data/file_index`), a rewrite of this
    /// writer's episode rows, and a dozen flushes: about 45 ms per episode on a
    /// laptop SSD, more on a USB stick, so not something to wait for on a
    /// control thread. Off by default, which keeps the size-rolled layout, and
    /// no flushes, for offline writers. Episodes saved before it is switched on
    /// are committed with the next one.
    pub fn set_commit_every_episode(&mut self, on: bool) {
        self.commit_every_episode = on;
    }

    /// Append one frame with an auto timestamp of `frame_index / fps` seconds.
    /// `values` must name every declared vector feature exactly once; datasets
    /// with image features must use
    /// [`add_frame_with_images`](Self::add_frame_with_images).
    pub fn add_frame(&mut self, values: &[(&str, &[f64])]) -> Result<(), Error> {
        let t = self.buf_times.len() as f64 / f64::from(self.spec.fps);
        self.add_frame_at_with_images(values, &[], t)
    }

    /// Append one frame with an explicit timestamp (seconds). Vector-feature
    /// datasets only — see [`add_frame`](Self::add_frame).
    pub fn add_frame_at(&mut self, values: &[(&str, &[f64])], timestamp: f64) -> Result<(), Error> {
        self.add_frame_at_with_images(values, &[], timestamp)
    }

    /// Append one frame carrying camera data, with an auto timestamp of
    /// `frame_index / fps` seconds. `values` must name every declared vector
    /// feature exactly once and `images` every declared image feature exactly
    /// once; each image is one complete pre-encoded PNG file, validated by
    /// decoding (8-bit, height/width/channels must match the spec) — the
    /// bytes are stored verbatim.
    pub fn add_frame_with_images(
        &mut self,
        values: &[(&str, &[f64])],
        images: &[(&str, &[u8])],
    ) -> Result<(), Error> {
        let t = self.buf_times.len() as f64 / f64::from(self.spec.fps);
        self.add_frame_at_with_images(values, images, t)
    }

    /// [`add_frame_with_images`](Self::add_frame_with_images) with an explicit
    /// timestamp (seconds).
    pub fn add_frame_at_with_images(
        &mut self,
        values: &[(&str, &[f64])],
        images: &[(&str, &[u8])],
        timestamp: f64,
    ) -> Result<(), Error> {
        self.add_frame_impl(values, images, timestamp, true)
    }

    /// [`add_frame_at_with_images`](Self::add_frame_at_with_images) without the
    /// increasing-timestamp check: the offline edit ops replay an existing
    /// dataset's frames verbatim, and an old dataset must stay editable.
    pub(crate) fn add_frame_replay(
        &mut self,
        values: &[(&str, &[f64])],
        images: &[(&str, &[u8])],
        timestamp: f64,
    ) -> Result<(), Error> {
        self.add_frame_impl(values, images, timestamp, false)
    }

    fn add_frame_impl(
        &mut self,
        values: &[(&str, &[f64])],
        images: &[(&str, &[u8])],
        timestamp: f64,
        require_increasing: bool,
    ) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::State("writer already finalized".into()));
        }
        // Timestamps are stored as f32 — reject anything that is not finite
        // there (NaN/inf, and f64 magnitudes that overflow the cast), or
        // delta-timestamp windowing silently pairs garbage frames.
        if !(timestamp as f32).is_finite() {
            return Err(Error::State(format!(
                "timestamp {timestamp} is not a finite f32 — NaN/inf timestamps poison \
                 delta-timestamp windowing and every timestamp stat"
            )));
        }
        // Within an episode, stored (f32) timestamps must strictly increase:
        // lerobot pairs frames by timestamp, and a repeated or backwards one
        // silently desyncs delta windows and video decoding.
        if require_increasing
            && let Some(&last) = self.buf_times.last()
            && (timestamp as f32) <= (last as f32)
        {
            return Err(Error::State(format!(
                "timestamp {timestamp} does not increase past the previous frame's {last} \
                 (stored as f32) — timestamps within an episode must strictly increase"
            )));
        }
        // Video features take no per-frame payload here at all — their frames
        // live in the caller's mp4s, so they count towards neither list.
        let n_img = self.spec.features.iter().filter(|f| f.is_image()).count();
        let n_vec = self
            .spec
            .features
            .iter()
            .filter(|f| !f.is_image() && !f.is_video())
            .count();
        // Name/kind checks come FIRST: a payload passed for the wrong kind of
        // feature would otherwise surface as an arithmetic complaint about
        // list lengths, which points at the wrong thing entirely.
        let video_misuse = |name: &str| {
            Error::State(format!(
                "feature '{name}' is a video feature; its frames live in the caller's mp4 files, \
                 not in the data parquet — register each episode with register_episode_video"
            ))
        };
        for (name, _) in values {
            match self.spec.features.iter().find(|f| f.name == *name) {
                Some(f) if f.is_image() => {
                    return Err(Error::State(format!(
                        "feature '{name}' is an image feature; pass it in `images`"
                    )));
                }
                Some(f) if f.is_video() => return Err(video_misuse(name)),
                Some(_) => {}
                None => return Err(Error::State(format!("unknown feature '{name}'"))),
            }
        }
        for (name, _) in images {
            match self.spec.features.iter().find(|f| f.name == *name) {
                Some(f) if f.is_video() => return Err(video_misuse(name)),
                Some(f) if !f.is_image() => {
                    return Err(Error::State(format!(
                        "feature '{name}' is a vector feature; pass it in `values`"
                    )));
                }
                Some(_) => {}
                None => return Err(Error::State(format!("unknown image feature '{name}'"))),
            }
        }
        if values.len() != n_vec {
            return Err(Error::State(format!(
                "frame has {} vector features, dataset declares {n_vec}",
                values.len()
            )));
        }
        if images.len() != n_img {
            return Err(Error::State(format!(
                "frame has {} image features, dataset declares {n_img}{}",
                images.len(),
                if n_img > 0 && images.is_empty() {
                    " (use add_frame_with_images for datasets with image features)"
                } else {
                    ""
                }
            )));
        }
        // Validate everything (including a full decode of every PNG) before
        // mutating any buffer, so a failed frame never leaves the per-feature
        // buffers ragged.
        enum Ordered<'a> {
            Vector(&'a [f64]),
            Image(&'a [u8], PixelStats),
            /// Nothing to buffer — keeps the sequence aligned with
            /// `spec.features` / `buf`.
            Video,
        }
        let mut ordered: Vec<Ordered<'_>> = Vec::with_capacity(self.spec.features.len());
        for feat in &self.spec.features {
            match &feat.kind {
                FeatureKind::Vector { dim, .. } => {
                    let (_, v) = values
                        .iter()
                        .find(|(n, _)| *n == feat.name)
                        .ok_or_else(|| Error::State(format!("missing feature '{}'", feat.name)))?;
                    if v.len() != *dim {
                        return Err(Error::Shape {
                            name: feat.name.clone(),
                            expected: *dim,
                            got: v.len(),
                        });
                    }
                    // Values are stored as f32 — reject anything non-finite
                    // as stored (NaN/inf, and f64 magnitudes that overflow
                    // the cast). A NaN here silently poisons stats.json and
                    // every training loss downstream.
                    if let Some((j, &bad)) = v
                        .iter()
                        .enumerate()
                        .find(|&(_, &x)| !(x as f32).is_finite())
                    {
                        return Err(Error::State(format!(
                            "feature '{}' dof {j}: value {bad} is not a finite f32 — \
                             NaN/inf values poison stats and training losses",
                            feat.name
                        )));
                    }
                    ordered.push(Ordered::Vector(v));
                }
                FeatureKind::Image {
                    height,
                    width,
                    channels,
                } => {
                    let (_, png) =
                        images
                            .iter()
                            .find(|(n, _)| *n == feat.name)
                            .ok_or_else(|| {
                                Error::State(format!("missing image feature '{}'", feat.name))
                            })?;
                    let stats = decode_png_stats(&feat.name, png, [*height, *width, *channels])?;
                    ordered.push(Ordered::Image(png, stats));
                }
                FeatureKind::Video { .. } => ordered.push(Ordered::Video),
            }
        }
        for (buf, v) in self.buf.iter_mut().zip(ordered) {
            match (buf, v) {
                (FeatureBuf::Vector(buf), Ordered::Vector(v)) => {
                    buf.extend(v.iter().map(|&x| x as f32));
                }
                (FeatureBuf::Image(buf), Ordered::Image(png, stats)) => {
                    buf.push(ImageFrame {
                        png: png.to_vec(),
                        stats,
                    });
                }
                (FeatureBuf::Video, Ordered::Video) => {}
                // Buffers are built from the same spec that `ordered` walked.
                _ => unreachable!("buffer kind matches spec kind by construction"),
            }
        }
        self.buf_times.push(timestamp);
        Ok(())
    }

    /// Declare where the episode currently being recorded lives in the mp4
    /// layout of the [`FeatureKind::Video`] feature `key`: its
    /// `videos/{key}/chunk_index`, `file_index`, `from_timestamp` and
    /// `to_timestamp` — the four `meta/episodes` columns lerobot's
    /// `_query_videos` navigates by (it decodes at
    /// `from_timestamp + frame_timestamp` inside that file).
    ///
    /// Call once per video feature per episode, before
    /// [`save_episode`](Self::save_episode); an episode saved with any
    /// declared video feature unregistered is refused, and
    /// [`discard_buffered`](Self::discard_buffered) drops the registrations
    /// along with the frames.
    ///
    /// The indices are the CALLER's, not derived: the writer neither encodes
    /// nor names those files, and the format allows both one-episode-per-file
    /// and several episodes concatenated into one file (lerobot's own writer
    /// does the latter until `video_files_size_in_mb` is hit). What the writer
    /// does enforce is that the layout stays coherent — episodes may not move
    /// backwards through the files, two episodes may not claim overlapping
    /// spans of one file, and the span must be as long as the episode
    /// ([`save_episode`](Self::save_episode) checks that last one, once the
    /// frame count is known).
    pub fn register_episode_video(
        &mut self,
        key: &str,
        chunk_index: u64,
        file_index: u64,
        from_timestamp: f64,
        to_timestamp: f64,
    ) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::State("writer already finalized".into()));
        }
        if !self
            .spec
            .features
            .iter()
            .any(|f| f.name == key && f.is_video())
        {
            return Err(Error::State(format!(
                "'{key}' is not a declared video feature of this dataset"
            )));
        }
        if self.pending_videos.contains_key(key) {
            return Err(Error::State(format!(
                "video feature '{key}' is already registered for the episode being recorded"
            )));
        }
        if !from_timestamp.is_finite() || !to_timestamp.is_finite() {
            return Err(Error::State(format!(
                "video feature '{key}': timestamps {from_timestamp}/{to_timestamp} must be \
                 finite — lerobot seeks the decoder to them"
            )));
        }
        if from_timestamp < 0.0 || to_timestamp <= from_timestamp {
            return Err(Error::State(format!(
                "video feature '{key}': need 0 <= from_timestamp < to_timestamp, got \
                 {from_timestamp}..{to_timestamp}"
            )));
        }
        // Files that were there before this writer are finished: appending to
        // one would mean writing it again.
        if let Some(&(chunk, file)) = self.prior.last_video.get(key)
            && (chunk_index, file_index) <= (chunk, file)
        {
            return Err(Error::State(format!(
                "video feature '{key}': chunk {chunk_index}/file {file_index} lies among the files \
                 of the episodes already in the dataset (up to chunk {chunk}/file {file}); put new \
                 videos where next_video_file('{key}') says"
            )));
        }
        // The previous episode's slot for this key bounds this one: files are
        // written in order, and two episodes sharing a file may not overlap.
        if let Some(prev) = self
            .episodes
            .iter()
            .rev()
            .find_map(|e| e.videos.get(key).copied())
        {
            if (chunk_index, file_index) < (prev.chunk_index, prev.file_index) {
                return Err(Error::State(format!(
                    "video feature '{key}': episode {} lands in chunk {chunk_index}/file \
                     {file_index}, before the previous episode's chunk {}/file {} — the mp4 \
                     layout must advance",
                    self.total_episodes(),
                    prev.chunk_index,
                    prev.file_index
                )));
            }
            if (chunk_index, file_index) == (prev.chunk_index, prev.file_index)
                && from_timestamp < prev.to_timestamp
            {
                return Err(Error::State(format!(
                    "video feature '{key}': episode {} starts at {from_timestamp}s in the same \
                     file the previous episode occupies up to {}s — the spans would overlap and \
                     both episodes would decode the same frames",
                    self.total_episodes(),
                    prev.to_timestamp
                )));
            }
        }
        self.pending_videos.insert(
            key.to_string(),
            VideoSpan {
                chunk_index,
                file_index,
                from_timestamp,
                to_timestamp,
            },
        );
        Ok(())
    }

    /// Pixel statistics for the [`FeatureKind::Video`] feature `key`, over
    /// every frame of every episode, on lerobot's normalized [0, 1] scale:
    /// per-channel `min`/`max`/`mean`/`std` plus `count = [total_frames]`.
    /// They land in `meta/stats.json` with the `(c, 1, 1)` nesting lerobot's
    /// normalization layers broadcast against CHW tensors.
    ///
    /// Caller-supplied because the writer decodes no video — the encoder side
    /// already has the pixels. Call before [`finalize`](Self::finalize), which
    /// refuses to close a dataset whose video features have no stats (a
    /// missing entry silently breaks policy normalization).
    ///
    /// "Every episode" includes those that were there before
    /// [`append`](Self::append): fold them in from
    /// [`video_stats`](Self::video_stats), or hand over one episode at a time
    /// with [`set_episode_video_stats`](Self::set_episode_video_stats). What
    /// is given here stands for all episodes saved so far; stats given per
    /// episode afterwards are folded on top.
    pub fn set_video_stats(&mut self, key: &str, stats: FeatureStats) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::State("writer already finalized".into()));
        }
        self.check_video_stats(key, &stats)?;
        let upto = self.episodes.len();
        let total = VideoTotal {
            stats,
            upto,
            replaces: true,
        };
        self.video_totals.insert(key.to_string(), total);
        self.dirty = true;
        Ok(())
    }

    /// The shape rules both ways of giving video stats share.
    fn check_video_stats(&self, key: &str, stats: &FeatureStats) -> Result<(), Error> {
        let channels = self
            .spec
            .features
            .iter()
            .find_map(|f| match &f.kind {
                FeatureKind::Video { channels, .. } if f.name == key => Some(*channels),
                _ => None,
            })
            .ok_or_else(|| {
                Error::State(format!(
                    "'{key}' is not a declared video feature of this dataset"
                ))
            })?;
        for (what, v) in [
            ("min", &stats.min),
            ("max", &stats.max),
            ("mean", &stats.mean),
            ("std", &stats.std),
        ] {
            if v.len() != channels {
                return Err(Error::State(format!(
                    "video feature '{key}': {what} has {} entries, the feature has {channels} \
                     channels",
                    v.len()
                )));
            }
            if let Some(bad) = v.iter().find(|x| !x.is_finite()) {
                return Err(Error::State(format!(
                    "video feature '{key}': {what} contains {bad}, which is not finite — \
                     non-finite stats poison every normalization layer downstream"
                )));
            }
        }
        if stats.count.len() != 1 {
            return Err(Error::State(format!(
                "video feature '{key}': count must be a single frame total (lerobot's \
                 convention), got {} entries",
                stats.count.len()
            )));
        }
        Ok(())
    }

    /// Close the buffered frames as one episode tagged with `task`, writing
    /// its row group to the current data file (rolling to a new file first if
    /// the size target would be exceeded).
    ///
    /// An error is one of two:
    ///
    /// - [`Error::Unpublished`] (only when
    ///   [committing every episode](Self::set_commit_every_episode)): the
    ///   episode **is** saved, and [`publish`](Self::publish) has to finish
    ///   the commit.
    /// - any other: it is **not** saved. [`total_episodes`](Self::total_episodes)
    ///   does not count it and nothing later will bring it back; its frames
    ///   are still buffered, so call this again, or
    ///   [`discard_buffered`](Self::discard_buffered). (Episodes packed into
    ///   the same data file are lost with it if the file can no longer be
    ///   written; the error says so. When committing every episode there are
    ///   none.)
    pub fn save_episode(&mut self, task: &str) -> Result<(), Error> {
        let t = task.to_string();
        let frame_tasks = vec![t.clone(); self.buf_times.len()];
        self.save(&[t], &frame_tasks, None)
    }

    /// A writer for the offline edit ops: it rebuilds the dataset behind
    /// `reader` episode by episode in the empty dataset folder `root`, keeping
    /// what `table` and the video stats say that the frames do not.
    pub(crate) fn replay(
        root: &Path,
        spec: DatasetSpec,
        reader: &DatasetReader,
        table: &EpisodeTable,
    ) -> Result<Self, Error> {
        validate(&spec, true)?;
        let mut stats_json = append::read_stats_json(reader.root())?;
        let schema = table.schema();
        let quantiles = append::known_quantiles(&stats_json, schema.as_deref());
        stats_json.retain(|name, _| {
            spec.features
                .iter()
                .any(|f| f.is_video() && f.name == *name)
        });
        let prior = Prior {
            stats_json,
            quantiles,
            episode_schema: schema,
            source_rows: Some(table.rows()?),
            ..Prior::default()
        };
        let mut writer = Self::start(root.to_path_buf(), spec, prior, None);
        writer.dirty = true;
        if let Some(template) = &reader.info().video_path {
            writer.video_path = template.clone();
        }
        Ok(writer)
    }

    /// Give the buffered episode the video span the edit worked out, which may
    /// lie anywhere: the source's order and lengths are not judged again.
    pub(crate) fn register_replay(&mut self, key: &str, span: VideoSpan) {
        self.pending_videos.insert(key.to_string(), span);
    }

    /// Pixel stats an edit worked out for the buffered episode; without, it
    /// keeps those of its [source row](EpisodeRecord::source_row).
    pub(crate) fn set_replay_stats(&mut self, key: &str, stats: FeatureStats) {
        self.pending_video_stats.insert(key.to_string(), stats);
    }

    /// What an edit's `meta/stats.json` says about the video feature `key`,
    /// where that is not what the source says. `quantile` gives the value of a
    /// quantile that is there; `None` leaves it as it is.
    pub(crate) fn replace_video_stats(
        &mut self,
        key: &str,
        stats: &FeatureStats,
        quantile: impl Fn(&Quantile) -> Option<Vec<f64>>,
    ) {
        let out = &mut self.prior.stats_json;
        set_stats(out, key, stats, true);
        for q in &self.prior.quantiles {
            if out[key].get(&q.key).is_some()
                && let Some(v) = quantile(q)
            {
                out[key][&q.key] = stat_json(&v, true);
            }
        }
    }

    /// [`save_episode`](Self::save_episode) for the offline edit ops: a task
    /// per frame and an explicit episode-level task list, so that merging
    /// episodes with different tasks does not collapse their frames'
    /// `task_index` values. `frame_tasks` must have one entry per buffered
    /// frame; `episode_tasks` is stored in the `tasks` column of
    /// `meta/episodes` and every string (from both lists) is interned into
    /// `meta/tasks.parquet`. `source_row` is the row of
    /// [`Prior::source_rows`] the episode comes from.
    pub(crate) fn save_episode_replay(
        &mut self,
        episode_tasks: &[String],
        frame_tasks: &[String],
        source_row: usize,
    ) -> Result<(), Error> {
        self.save(episode_tasks, frame_tasks, Some(source_row))
    }

    fn save(
        &mut self,
        episode_tasks: &[String],
        frame_tasks: &[String],
        source_row: Option<usize>,
    ) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::State("writer already finalized".into()));
        }
        let len = self.buf_times.len();
        if len == 0 {
            return Err(Error::State(
                "no frames buffered; call add_frame first".into(),
            ));
        }
        if episode_tasks.is_empty() {
            return Err(Error::State("episode needs at least one task".into()));
        }
        if frame_tasks.len() != len {
            return Err(Error::State(format!(
                "{} frame tasks for {} buffered frames",
                frame_tasks.len(),
                len
            )));
        }
        self.check_registered(len, source_row.is_some())?;
        // Everything that can be refused is refused before the first byte is
        // written.
        if self.commit_every_episode {
            self.check_unchanged()?;
        }
        self.finish_earlier()?;

        let episode = self.total_episodes();
        let (saved, tasks, dirty) = (self.episodes.len(), self.tasks.len(), self.dirty);
        let held = (
            self.pending_videos.clone(),
            self.pending_video_stats.clone(),
        );
        let result = match self.write_episode(episode_tasks, frame_tasks, source_row) {
            Ok(()) if self.commit_every_episode => self.commit(),
            other => other,
        };
        let cause = match result {
            Err(e) if !matches!(e, Error::Unpublished(_)) => e,
            done => {
                self.discard_buffered(); // they are in the dataset now
                return done;
            }
        };
        if self.episodes.len() > saved {
            // Its data file stays where it is, under its `.partial` name.
            let last = self.episodes.pop().expect("longer than before");
            self.sealed.clear();
            self.global_index = last.from_index;
        }
        self.tasks
            .truncate(tasks.max(self.tasks_on_disk.unwrap_or(0)));
        self.dirty = dirty || self.table_ahead;
        (self.pending_videos, self.pending_video_stats) = held;
        let others = match saved - self.episodes.len() {
            0 => String::new(),
            n => format!(" The {n} episode(s) before it were in the same data file and are lost."),
        };
        Err(Error::State(format!(
            "episode {episode} was not saved ({}).{others} Its frames are still held: free some \
             disk space, if that is what was missing, and save it again, or discard it",
            reason(cause)
        )))
    }

    /// Write the buffered frames to the data file and list them as an episode.
    /// They stay buffered.
    fn write_episode(
        &mut self,
        episode_tasks: &[String],
        frame_tasks: &[String],
        source_row: Option<usize>,
    ) -> Result<(), Error> {
        if self.commit_every_episode {
            if self.published.is_none() {
                self.publish_empty_info()?;
            }
            let videos = self.video_files(&self.pending_videos)?;
            self.sync_videos(&videos)?;
        }
        let len = self.buf_times.len();
        let episode_index = self.total_episodes() as i64;
        for t in episode_tasks {
            self.intern_task(t);
        }
        let frame_task_idx: Vec<i64> = frame_tasks.iter().map(|t| self.intern_task(t)).collect();

        let batch = self.build_episode_batch(episode_index, &frame_task_idx)?;
        self.roll_data_file_if_needed(len as u64)?;
        if self.data.is_none() {
            self.open_data_file(batch.schema())?;
        }
        let data = self.data.as_mut().expect("data file just opened");
        let (chunk_index, file_index) = (data.chunk_index, data.file_index);
        // Flush so the on-disk size drives the next rolling decision (one row
        // group per episode, matching lerobot's per-episode write_table).
        if let Err(e) = data.writer.write(&batch).and_then(|()| data.writer.flush()) {
            // What the file holds now is unknown, so it is never written to
            // again.
            self.data = None;
            (self.next_chunk, self.next_file) =
                next_chunk_file(chunk_index, file_index, self.spec.chunks_size);
            self.lose_from(chunk_index, file_index);
            return Err(e.into());
        }
        data.frames += len as u64;

        let (stats, quantiles) = self.episode_stats(episode_index, &frame_task_idx);
        self.episodes.push(EpisodeRecord {
            episode_index,
            tasks: episode_tasks.to_vec(),
            length: len as u64,
            chunk_index,
            file_index,
            from_index: self.global_index,
            to_index: self.global_index + len as i64,
            stats,
            quantiles,
            videos: std::mem::take(&mut self.pending_videos),
            video_stats: std::mem::take(&mut self.pending_video_stats),
            source_row,
        });
        self.dirty = true;
        self.global_index += len as i64;
        Ok(())
    }

    /// Bring what was saved before to an end, so that whatever happens to the
    /// next episode is about that one alone: a commit that
    /// [`publish`](Self::publish) should have finished, and episodes packed
    /// into one data file before committing every episode was switched on.
    fn finish_earlier(&mut self) -> Result<(), Error> {
        let packed = self.commit_every_episode && (self.data.is_some() || !self.sealed.is_empty());
        if !packed && !self.unpublished {
            return Ok(());
        }
        let before = self.episodes.len();
        let mut finish = || {
            self.check_unchanged()?;
            if self.published.is_none() {
                self.publish_empty_info()?;
            }
            self.close_data_file()?;
            if packed {
                // They were written without a flush.
                let mut videos = Vec::new();
                for e in &self.episodes {
                    videos.extend(self.video_files(&e.videos)?);
                }
                self.sync_videos(&videos)?;
                for file in &self.sealed {
                    fsops::sync_file(&partial_path(&file.path))?;
                }
            }
            self.publish_all()
        };
        finish().map_err(|e| {
            let lost = match before - self.episodes.len() {
                0 => String::new(),
                n => format!(" {n} of those are lost."),
            };
            Error::State(format!(
                "this episode was not saved, because the ones saved before it could not be \
                 finished first ({}).{lost} Its frames are still held: free some disk space, if \
                 that is what was missing, and save it again, or discard it",
                reason(e)
            ))
        })
    }

    /// Every declared video feature must have the episode's span, and the span
    /// must cover exactly its frames: an unregistered or mis-sized video is a
    /// silently unreadable (or desynced) episode. A `replay` keeps whatever
    /// span the source dataset has.
    fn check_registered(&self, len: usize, replay: bool) -> Result<(), Error> {
        for name in self.video_feature_names() {
            let Some(span) = self.pending_videos.get(name) else {
                return Err(Error::State(format!(
                    "video feature '{name}' has no registration for the episode being saved; call \
                     register_episode_video('{name}', chunk, file, from_ts, to_ts) after its mp4 \
                     is written"
                )));
            };
            let frames = (span.to_timestamp - span.from_timestamp) * f64::from(self.spec.fps);
            if !replay && (frames - len as f64).abs() > 0.5 {
                return Err(Error::State(format!(
                    "video feature '{name}': the registered span {}..{}s covers {frames:.3} \
                     frames at {} fps, but the episode holds {len} — the video would desync from \
                     the frame data",
                    span.from_timestamp, span.to_timestamp, self.spec.fps
                )));
            }
        }
        Ok(())
    }

    /// The dataset on disk must still be the one this writer opened or last
    /// left there. An edit (delete, split, merge) made meanwhile renumbers
    /// episodes and moves frames; going on would mix the two.
    fn check_unchanged(&self) -> Result<(), Error> {
        let Some(expected) = self.published else {
            return Ok(());
        };
        let found = self.info_on_disk()?;
        let found = found.get("total_episodes").and_then(Value::as_u64);
        if found != Some(expected) {
            return Err(Error::State(format!(
                "{} was changed by something else while it was being recorded into: it held \
                 {expected} episodes and now holds {}. Nothing was written; open it again with \
                 append to go on",
                self.root.display(),
                found.map_or("an unreadable number".into(), |n| n.to_string())
            )));
        }
        Ok(())
    }

    fn info_on_disk(&self) -> Result<Map<String, Value>, Error> {
        read_json_object(&self.root.join("meta/info.json"))
    }

    /// The paths of the mp4s `spans` points at.
    fn video_files(&self, spans: &BTreeMap<String, VideoSpan>) -> Result<Vec<PathBuf>, Error> {
        spans
            .iter()
            .map(|(name, v)| {
                let rel = format_video_path(&self.video_path, name, v.chunk_index, v.file_index)?;
                Ok(self.root.join(rel))
            })
            .collect()
    }

    /// Before an episode is committed, its mp4s must be there and on the disk
    /// themselves: the frame table alone is not the episode.
    fn sync_videos(&mut self, files: &[PathBuf]) -> Result<(), Error> {
        for path in files {
            if !path.is_file() {
                return Err(Error::State(format!(
                    "the episode's video should be at {}, which does not exist: finish writing \
                     the mp4 before save_episode",
                    path.display()
                )));
            }
            self.sync_path(path)?;
        }
        Ok(())
    }

    /// Push the file at `path` and the names it is found by to the disk.
    fn sync_path(&mut self, path: &Path) -> Result<(), Error> {
        fsops::sync_file(path)?;
        fsops::sync_dir(fsops::parent(path))?;
        // The folders above it may have been made without a flush; once is
        // enough.
        for dir in path.ancestors().skip(2) {
            if !self.synced_dirs.contains(dir) {
                fsops::sync_dir(dir)?;
                self.synced_dirs.insert(dir.to_path_buf());
            }
            if dir == self.root {
                break;
            }
        }
        Ok(())
    }

    /// The first commit of a new dataset starts by making it one: an
    /// `info.json` with no episodes, so that a kill or a failure anywhere
    /// later leaves a folder that opens and can be appended to.
    fn publish_empty_info(&mut self) -> Result<(), Error> {
        self.flush_names()?; // the folders `create` made
        let mut info = self.build_info();
        info.total_episodes = 0;
        info.total_frames = 0;
        info.total_tasks = 0;
        info.splits.clear();
        let path = self.root.join("meta/info.json");
        fsops::write_partial(&path, &json_bytes(&info)?, self.commit_every_episode)?;
        self.put_in_place(&path)?;
        self.published = Some(0);
        Ok(self.flush_names()?)
    }

    /// Rename `<path>.partial` to `path`. The new name is on the disk after
    /// the next [`flush_names`](Self::flush_names).
    fn put_in_place(&mut self, path: &Path) -> std::io::Result<()> {
        fsops::rename(&partial_path(path), path)?;
        self.unflushed.insert(fsops::parent(path).to_path_buf());
        Ok(())
    }

    /// When committing every episode: every name given so far is on the disk
    /// before one given later can be. A folder that could not be flushed is
    /// tried again the next time.
    fn flush_names(&mut self) -> std::io::Result<()> {
        while self.commit_every_episode
            && let Some(dir) = self.unflushed.first()
        {
            fsops::sync_dir(dir)?;
            self.unflushed.pop_first();
        }
        Ok(())
    }

    /// Number of episodes in the dataset: those saved so far plus, after
    /// [`append`](Self::append), those that were already there.
    pub fn total_episodes(&self) -> usize {
        self.prior.episodes + self.episodes.len()
    }

    /// Number of frames buffered in the episode currently being recorded.
    pub fn buffered_frames(&self) -> usize {
        self.buf_times.len()
    }

    /// Throw away the frames buffered for the in-progress episode; nothing is
    /// written and the dataset stays open for the next one. This is what an
    /// interactive recorder needs when a take is invalidated part-way through
    /// (the operator aborts, the sim is reset): without it those frames would
    /// either be saved as a bogus episode or make
    /// [`finalize`](Self::finalize) refuse to close the dataset.
    pub fn discard_buffered(&mut self) {
        for b in &mut self.buf {
            match b {
                FeatureBuf::Vector(v) => v.clear(),
                FeatureBuf::Image(v) => v.clear(),
                FeatureBuf::Video => {}
            }
        }
        self.buf_times.clear();
        // The take's videos die with it — the next episode registers its own
        // slots (its mp4 is a different file, or a different span of one).
        self.pending_videos.clear();
        self.pending_video_stats.clear();
    }

    /// Flush everything and write the `meta/` sidecars. Errors if frames were
    /// buffered but never saved via [`save_episode`](Self::save_episode) — the
    /// `Drop` guard, by contrast, silently discards such frames because drop
    /// cannot report.
    pub fn finalize(mut self) -> Result<PathBuf, Error> {
        if !self.buf_times.is_empty() {
            return Err(Error::State(format!(
                "{} buffered frames not saved; call save_episode(task) before finalize",
                self.buf_times.len()
            )));
        }
        self.finalize_impl()?;
        Ok(self.root.clone())
    }

    fn finalize_impl(&mut self) -> Result<(), Error> {
        if self.finalized {
            return Ok(());
        }
        // Mark first: a failed finalize must not run again from Drop.
        self.finalized = true;
        let before = self.episodes.len();
        // Close the data file BEFORE the video gate below: whatever else is
        // wrong, the recorded frames must land with a valid parquet footer.
        // A file that cannot be finished costs its episodes; the meta of those
        // before it is still written.
        let closed = self.close_data_file();
        if let Err(e) = self.check_videos_complete() {
            if self.published.is_none() {
                // Not a dataset yet, so no reader can mistake these for
                // recorded episodes: leave them under their real names.
                for file in &self.sealed {
                    publish(&file.path, self.commit_every_episode)?;
                }
            }
            return Err(e);
        }
        let published = if self.dirty {
            self.check_unchanged().and_then(|()| {
                if self.published.is_none() {
                    self.publish_empty_info()?;
                }
                self.publish_all()
            })
        } else {
            Ok(())
        };
        let lost = before - self.episodes.len();
        closed.and(published).map_err(|e| {
            if lost == 0 {
                return e;
            }
            let keep = self.total_episodes();
            Error::State(format!(
                "{lost} episode(s) from {keep} on were lost: their data file could not be \
                 finished ({}); the dataset keeps the {keep} episode(s) before them",
                reason(e)
            ))
        })
    }

    /// Finish a commit that ended in [`Error::Unpublished`]: push the last
    /// episode's names to the disk and bring `meta/stats.json` and
    /// `meta/info.json` up to date. Does nothing when nothing is outstanding.
    /// On another error, free some disk space, or whatever it says, and call
    /// this again.
    pub fn publish(&mut self) -> Result<(), Error> {
        if !self.unpublished {
            return Ok(());
        }
        self.check_unchanged()?;
        self.publish_all()
    }

    /// Finish the open data file and publish everything: the per-episode
    /// commit of
    /// [`set_commit_every_episode`](Self::set_commit_every_episode). Unlike
    /// finalize it skips the video-stats gate (callers may set those stats
    /// only before close) and leaves the writer open.
    fn commit(&mut self) -> Result<(), Error> {
        self.close_data_file()?;
        self.publish_all()
    }

    /// Write the open data file's footer. It keeps its `.partial` name until
    /// [`publish_all`](Self::publish_all). A file that cannot be finished
    /// costs the episodes in it.
    fn close_data_file(&mut self) -> Result<(), Error> {
        let Some(data) = self.data.take() else {
            return Ok(());
        };
        let (chunk_index, file_index) = (data.chunk_index, data.file_index);
        // Advance first: even if closing fails, the next episode must not
        // reopen (and truncate) this file's path.
        (self.next_chunk, self.next_file) =
            next_chunk_file(chunk_index, file_index, self.spec.chunks_size);
        let closed = data.writer.close().map_err(Error::from).and_then(|_| {
            let partial = partial_path(&data.path);
            Ok(fsops::wrote(&partial, self.commit_every_episode)?)
        });
        if let Err(e) = closed {
            self.lose_from(chunk_index, file_index);
            return Err(e);
        }
        self.sealed.push(SealedFile {
            path: data.path,
            chunk_index,
            file_index,
        });
        Ok(())
    }

    /// Put everything saved so far in place, in an order in which every state
    /// a kill (or, when committing every episode, a power cut) can leave is a
    /// dataset that opens and can be appended to, in LeRobot too:
    ///
    /// 1. write all `meta/` files under temporary names (the data files
    ///    already are): the slow part, which needs the disk space, and nothing
    ///    has changed yet;
    /// 2. the task table: at worst one task no frame uses;
    /// 3. the episode rows. They name data files that are not there yet, which
    ///    `info.json`, still at the old count, tells readers to expect
    ///    (`reader::drop_unfinished`; LeRobot goes by the count and the frames);
    /// 4. the data files. The other way round, a kill between the two would
    ///    leave frames without an episode, and LeRobot, which loads all of
    ///    `data/` and counts rows, would mix them into the next recording;
    /// 5. `stats.json`, then `info.json`, which finishes the commit.
    ///
    /// The episodes of a data file are in the dataset from its rename in 4 on:
    /// every reader of this crate sees them, and [`append`](Self::append) does
    /// 5 if it is missing. A failure up to there takes them back out of this
    /// writer ([`lose_from`](Self::lose_from), or [`save`](Self::save) for the
    /// one it was called for). A failure later is [`Error::Unpublished`].
    fn publish_all(&mut self) -> Result<(), Error> {
        let before = self.episodes.len();
        let result = self.try_publish_all();
        let ahead = self.total_episodes() as u64 > self.published.unwrap_or(0)
            || self.commit_every_episode && !self.unflushed.is_empty();
        self.unpublished = result.is_err() && self.sealed.is_empty() && ahead;
        result.map_err(|e| {
            if !self.unpublished || self.episodes.len() < before {
                return e;
            }
            Error::Unpublished(format!(
                "all {} episodes are saved, the last one too, but the end of the commit failed \
                 ({e}): meta/stats.json and meta/info.json may not count all of them yet. Free \
                 some disk space, if that is what was missing, and publish again; opening the \
                 dataset with append finishes it as well",
                self.total_episodes()
            ))
        })
    }

    fn try_publish_all(&mut self) -> Result<(), Error> {
        // A data file whose name was taken meanwhile cannot be published: its
        // episodes are out before any table names them.
        let mut lost = None;
        if let Some(blocked) = self
            .sealed
            .iter()
            .find(|f| fs::symlink_metadata(&f.path).is_ok())
        {
            let (chunk, file) = (blocked.chunk_index, blocked.file_index);
            lost = Some(Error::State(format!(
                "{} already exists",
                blocked.path.display()
            )));
            self.lose_from(chunk, file);
        }
        let mut staged = self.stage_meta()?;
        if let Some(path) = &staged.tasks {
            self.put_in_place(path)?;
            self.tasks_on_disk = Some(self.tasks.len());
        }
        self.flush_names()?;
        if let Some(path) = &staged.episodes {
            self.put_in_place(path)?;
            self.table_ahead = true;
        }
        self.flush_names()?;
        while let Some(file) = self.sealed.first() {
            let (path, chunk, file) = (file.path.clone(), file.chunk_index, file.file_index);
            if let Err(e) = self.put_in_place(&path) {
                lost = Some(e.into());
                self.lose_from(chunk, file);
                // The rows just published name the lost episodes: publish the
                // table again without them.
                staged = self.stage_meta()?;
                if let Some(path) = &staged.episodes {
                    self.put_in_place(path)?;
                }
                self.flush_names()?;
                break;
            }
            self.sealed.remove(0);
            self.flush_names()?;
        }
        self.table_ahead = false;
        self.publish_counts(&staged.stats, &staged.info)?;
        self.dirty = false;
        lost.map_or(Ok(()), Err)
    }

    /// The last step of a commit: the staged `stats.json`, then `info.json`.
    fn publish_counts(&mut self, stats: &Path, info: &Path) -> Result<(), Error> {
        self.put_in_place(stats)?;
        self.flush_names()?;
        self.put_in_place(info)?;
        // Noted before the flush: whether or not that works, this is what
        // `check_unchanged` will find.
        self.published = Some(self.total_episodes() as u64);
        Ok(self.flush_names()?)
    }

    /// The data file `(chunk, file)` could not be finished: the episodes in it
    /// and after it are not on disk and never will be, so they leave the
    /// in-memory list too — otherwise a later commit, finalize or `Drop` would
    /// publish meta naming a file that does not exist. The `.partial` files
    /// are left where they are. (How many went, the callers see from the list,
    /// and say so.)
    fn lose_from(&mut self, chunk: u64, file: u64) {
        let keep = self
            .episodes
            .iter()
            .position(|e| (e.chunk_index, e.file_index) >= (chunk, file))
            .unwrap_or(self.episodes.len());
        self.episodes.truncate(keep);
        for total in self.video_totals.values_mut() {
            total.upto = total.upto.min(keep);
        }
        self.sealed
            .retain(|f| (f.chunk_index, f.file_index) < (chunk, file));
        self.global_index = self
            .episodes
            .last()
            .map_or(self.prior.frames, |e| e.to_index);
        self.dirty = true;
    }

    /// Write every `meta/` file that has to change to its `.partial`.
    fn stage_meta(&mut self) -> Result<StagedMeta, Error> {
        let tasks = if self.tasks_on_disk == Some(self.tasks.len()) {
            None
        } else {
            Some(self.stage_tasks()?)
        };
        let episodes = self.stage_episodes()?;
        let (stats, info) = self.stage_counts()?;
        Ok(StagedMeta {
            tasks,
            episodes,
            stats,
            info,
        })
    }

    /// `stats.json` and `info.json`, as they should be now, in their
    /// `.partial`.
    fn stage_counts(&self) -> Result<(PathBuf, PathBuf), Error> {
        let durable = self.commit_every_episode;
        let stats = self.root.join("meta/stats.json");
        fsops::write_partial(&stats, &json_bytes(&self.build_stats())?, durable)?;
        let info = self.root.join("meta/info.json");
        let json = if self.published.is_some() {
            self.updated_info()?
        } else {
            json_bytes(&self.build_info())?
        };
        fsops::write_partial(&info, &json, durable)?;
        Ok((stats, info))
    }

    /// The `info.json` on disk with the counts brought up to date. Everything
    /// else in it is kept: the features with whatever LeRobot wrote about
    /// their encoder, and keys this crate does not know.
    fn updated_info(&self) -> Result<Vec<u8>, Error> {
        let mut info = self.info_on_disk()?;
        let total = self.total_episodes();
        let before = info
            .get("total_episodes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        info.insert("total_episodes".into(), json!(total));
        info.insert("total_frames".into(), json!(self.global_index));
        info.insert("total_tasks".into(), json!(self.tasks.len()));
        // A split somebody made by hand is theirs; the default one covers
        // everything.
        let default = json!({"train": format!("0:{before}")});
        let splits = info.entry("splits").or_insert(Value::Null);
        if *splits == default || splits.as_object().is_none_or(Map::is_empty) {
            *splits = json!({"train": format!("0:{total}")});
        }
        json_bytes(&info)
    }

    /// `meta/stats.json`: what was there, with the numbers of every feature
    /// this writer adds to brought up to date.
    fn build_stats(&self) -> Map<String, Value> {
        let mut out = self.prior.stats_json.clone();
        let parts: Vec<BTreeMap<String, FeatureStats>> = std::iter::once(&self.prior.stats)
            .filter(|s| !s.is_empty())
            .chain(self.episodes.iter().map(|e| &e.stats))
            .cloned()
            .collect();
        let image_names = self.image_feature_names();
        for (name, stats) in aggregate_stats(&parts) {
            let nested = image_names.contains(&name.as_str());
            let old = out.get(&name).cloned();
            set_stats(&mut out, &name, &stats, nested);
            let per_episode: Vec<&Vec<Vec<f64>>> = self
                .episodes
                .iter()
                .filter_map(|e| e.quantiles.get(&name))
                .collect();
            for (i, q) in self.prior.quantiles.iter().enumerate() {
                let mut parts: Vec<Vec<f64>> = per_episode.iter().map(|e| e[i].clone()).collect();
                if self.prior.episodes > 0 {
                    // An entry without this quantile stays without it: the new
                    // episodes alone would not speak for the dataset.
                    let old = old.as_ref().and_then(|o| o.get(&q.key));
                    let Some(v) = old.and_then(flat_json_numbers) else {
                        continue;
                    };
                    parts.push(v);
                }
                if let Some(v) = aggregate_quantiles(q, &parts) {
                    out[&name][&q.key] = stat_json(&v, nested);
                }
            }
        }
        // Video stats never pass through the per-episode aggregation of data
        // columns (the writer sees no video pixels). Where the caller gave
        // nothing, what was there stays as it is. For an edit that is already
        // what it should be.
        for name in self.video_feature_names() {
            if self.prior.source_rows.is_some() {
                break;
            }
            let unchanged = self.prior.stats_json.contains_key(name)
                && !self.video_totals.get(name).is_some_and(|t| t.replaces)
                && !self
                    .episodes
                    .iter()
                    .any(|e| e.video_stats.contains_key(name));
            if !unchanged && let Some(stats) = self.video_stats(name) {
                set_stats(&mut out, name, &stats, true);
            }
        }
        out
    }

    // ---- internals ----

    /// Names of the declared image features (for stats-shape decisions).
    fn image_feature_names(&self) -> Vec<&str> {
        self.spec
            .features
            .iter()
            .filter(|f| f.is_image())
            .map(|f| f.name.as_str())
            .collect()
    }

    /// Names of the declared video features, in declaration order (the order
    /// their `meta/episodes` columns are appended in).
    fn video_feature_names(&self) -> Vec<&str> {
        self.spec
            .features
            .iter()
            .filter(|f| f.is_video())
            .map(|f| f.name.as_str())
            .collect()
    }

    /// Pre-finalize gate for `dtype: "video"` features: every one needs pixel
    /// stats, and every mp4 an episode row points at must actually be on disk.
    /// Both are things the bridge checked before it would register a video —
    /// a dataset that fails either loads as a broken LeRobotDataset (missing
    /// normalization stats, or a decode that throws on the first frame).
    fn check_videos_complete(&self) -> Result<(), Error> {
        if let Some(name) = self.pending_videos.keys().next() {
            return Err(Error::State(format!(
                "video feature '{name}' is registered for an episode that was never saved — its \
                 mp4 would be orphaned; call save_episode or discard_buffered first"
            )));
        }
        if self.episodes.is_empty() && (self.prior.resumed || self.published.is_some()) {
            return Ok(()); // nothing added: what is missing is not ours to give
        }
        for name in self.video_feature_names() {
            if self.prior.source_rows.is_some() {
                break; // an edit gives what the source had
            }
            // Every episode the caller's dataset-wide numbers do not cover
            // must have its own, or stats.json would leave it out unseen.
            let covered = self.video_totals.get(name).map_or(0, |t| t.upto);
            let mut rest = self.episodes.iter().skip(covered);
            let without = rest.find(|e| !e.video_stats.contains_key(name));
            if without.is_some() || self.video_stats(name).is_none() {
                let which = without.map_or(String::new(), |e| {
                    format!(" for episode {}", e.episode_index)
                });
                return Err(Error::State(format!(
                    "video feature '{name}' has no pixel stats{which}; call \
                     set_video_stats('{name}', …), over all episodes, before finalize, or \
                     set_episode_video_stats before each save_episode"
                )));
            }
        }
        for ep in &self.episodes {
            for (name, slot) in &ep.videos {
                let rel =
                    format_video_path(&self.video_path, name, slot.chunk_index, slot.file_index)?;
                if !self.root.join(&rel).is_file() {
                    return Err(Error::State(format!(
                        "episode {} references video '{name}' at {rel}, which does not exist \
                         under {} — the caller must write the mp4 before the dataset is closed",
                        ep.episode_index,
                        self.root.display()
                    )));
                }
            }
        }
        Ok(())
    }

    fn intern_task(&mut self, task: &str) -> i64 {
        if let Some(i) = self.tasks.iter().position(|t| t == task) {
            return i as i64;
        }
        self.tasks.push(task.to_string());
        (self.tasks.len() - 1) as i64
    }

    fn build_episode_batch(
        &self,
        episode_index: i64,
        frame_task_idx: &[i64],
    ) -> Result<RecordBatch, Error> {
        let len = self.buf_times.len();
        let mut fields: Vec<Field> = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        for (feat, buf) in self.spec.features.iter().zip(&self.buf) {
            let arr: ArrayRef = match buf {
                // A dtype-"video" key must have NO data-parquet column at all
                // — lerobot's `get_hf_features_from_features` skips it, and a
                // stray column makes the schema-checked load reject the
                // dataset.
                FeatureBuf::Video => continue,
                FeatureBuf::Vector(buf) => {
                    let FeatureKind::Vector { dim, .. } = &feat.kind else {
                        unreachable!("buffer kind matches spec kind by construction");
                    };
                    // LeRobot declares a shape-[1] feature as a plain number
                    // and cannot load a list of one in its place.
                    if *dim == 1 {
                        Arc::new(Float32Array::from(buf.clone()))
                    } else {
                        let mut b = FixedSizeListBuilder::new(Float32Builder::new(), *dim as i32);
                        for row in buf.chunks_exact(*dim) {
                            for &x in row {
                                b.values().append_value(x);
                            }
                            b.append(true);
                        }
                        Arc::new(b.finish())
                    }
                }
                // lerobot's `dtype: "image"` storage — the HF `datasets.Image`
                // arrow layout: `struct<bytes: binary, path: string>` (field
                // order bytes,path), `bytes` = one complete PNG file, `path` =
                // the per-episode frame basename lerobot's own writer embeds.
                FeatureBuf::Image(buf) => {
                    let mut bytes_b = BinaryBuilder::new();
                    let mut path_b = StringBuilder::new();
                    for (i, frame) in buf.iter().enumerate() {
                        bytes_b.append_value(&frame.png);
                        path_b.append_value(format!("frame-{i:06}.png"));
                    }
                    let struct_fields = Fields::from(vec![
                        Field::new("bytes", DataType::Binary, true),
                        Field::new("path", DataType::Utf8, true),
                    ]);
                    let arr = StructArray::try_new(
                        struct_fields,
                        vec![
                            Arc::new(bytes_b.finish()) as ArrayRef,
                            Arc::new(path_b.finish()) as ArrayRef,
                        ],
                        None,
                    )?;
                    Arc::new(arr)
                }
            };
            let arr = self.as_in_dataset(&feat.name, arr)?;
            fields.push(Field::new(&feat.name, arr.data_type().clone(), true));
            columns.push(arr);
        }
        let timestamp =
            Float32Array::from(self.buf_times.iter().map(|&t| t as f32).collect::<Vec<_>>());
        let frame_index = Int64Array::from((0..len as i64).collect::<Vec<_>>());
        let episode = Int64Array::from(vec![episode_index; len]);
        let index = Int64Array::from(
            (self.global_index..self.global_index + len as i64).collect::<Vec<_>>(),
        );
        let task = Int64Array::from(frame_task_idx.to_vec());
        for (name, arr) in [
            ("timestamp", Arc::new(timestamp) as ArrayRef),
            ("frame_index", Arc::new(frame_index) as ArrayRef),
            ("episode_index", Arc::new(episode) as ArrayRef),
            ("index", Arc::new(index) as ArrayRef),
            ("task_index", Arc::new(task) as ArrayRef),
        ] {
            let arr = self.as_in_dataset(name, arr)?;
            fields.push(Field::new(name, arr.data_type().clone(), true));
            columns.push(arr);
        }
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }

    /// `column` in the type the dataset's data files have it in.
    fn as_in_dataset(&self, name: &str, column: ArrayRef) -> Result<ArrayRef, Error> {
        let Some(schema) = &self.prior.data_schema else {
            return Ok(column);
        };
        let Ok(field) = schema.field_with_name(name) else {
            return Ok(column);
        };
        if field.data_type() == column.data_type() {
            return Ok(column);
        }
        cast(&column, field.data_type()).map_err(|e| {
            Error::Format(format!(
                "the data files hold '{name}' as {:?}, which new frames cannot be written as ({e})",
                field.data_type()
            ))
        })
    }

    /// lerobot's predictive roll: before writing an episode of `incoming`
    /// frames, if `current_size + avg_size_per_frame * incoming` would reach
    /// the target, close the current file and advance the (chunk, file) index.
    fn roll_data_file_if_needed(&mut self, incoming: u64) -> Result<(), Error> {
        let Some(data) = &self.data else {
            return Ok(());
        };
        // Size from the writer's own accounting, NOT fs::metadata: parquet's
        // TrackedWrite buffers through a BufWriter, so the on-disk length lags
        // the logical size (at tiny test targets it reads 0 and never rolls).
        let size_mb = data.writer.bytes_written() as f64 / (1024.0 * 1024.0);
        let avg = if data.frames > 0 {
            size_mb / data.frames as f64
        } else {
            0.0
        };
        if size_mb + avg * incoming as f64 >= self.spec.data_files_size_in_mb {
            self.close_data_file()?;
        }
        Ok(())
    }

    fn open_data_file(&mut self, schema: SchemaRef) -> Result<(), Error> {
        self.skip_taken_data_files()?;
        let rel = format_chunk_file_path(&self.data_path, self.next_chunk, self.next_file)?;
        let path = self.root.join(rel);
        create_dirs(fsops::parent(&path), &mut self.unflushed)?;
        let partial = partial_path(&path);
        // Never one that is there: what a failed save or a killed run left may
        // be the only copy of a take.
        let file = File::create_new(&partial)?;
        fsops::created(&partial)?;
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let writer = ArrowWriter::try_new(file, schema, Some(props))?;
        self.data = Some(OpenDataFile {
            writer,
            path,
            chunk_index: self.next_chunk,
            file_index: self.next_file,
            frames: 0,
        });
        Ok(())
    }

    /// Per-episode stats over the values **as stored** (after the f32 round),
    /// for every feature including the implicit scalar ones — exactly the
    /// entries lerobot's converter flattens into the episodes parquet — and,
    /// for a dataset that carries them, the quantiles of the same values.
    #[allow(clippy::type_complexity)]
    fn episode_stats(
        &self,
        episode_index: i64,
        frame_task_idx: &[i64],
    ) -> (
        BTreeMap<String, FeatureStats>,
        BTreeMap<String, Vec<Vec<f64>>>,
    ) {
        let len = self.buf_times.len();
        let wanted = &self.prior.quantiles;
        let mut stats = BTreeMap::new();
        let mut quantiles = BTreeMap::new();
        let mut add = |name: &str, rows: &[Vec<f64>], width: usize| {
            stats.insert(name.to_string(), FeatureStats::compute(rows, width));
            if !wanted.is_empty() {
                quantiles.insert(name.to_string(), quantiles_of(rows, width, wanted));
            }
        };
        let mut images = Vec::new();
        for (feat, buf) in self.spec.features.iter().zip(&self.buf) {
            match buf {
                FeatureBuf::Vector(buf) => {
                    let FeatureKind::Vector { dim, .. } = &feat.kind else {
                        unreachable!("buffer kind matches spec kind by construction");
                    };
                    let rows: Vec<Vec<f64>> = buf
                        .chunks_exact(*dim)
                        .map(|row| row.iter().map(|&x| f64::from(x)).collect())
                        .collect();
                    add(&feat.name, &rows, *dim);
                }
                FeatureBuf::Image(buf) => images.push((feat.name.clone(), buf)),
                // No pixels here to fold: the caller hands over a video's
                // stats, if any (`set_episode_video_stats`).
                FeatureBuf::Video => {}
            }
        }
        let mut scalar = |name: &str, vals: Vec<f64>| {
            let rows: Vec<Vec<f64>> = vals.into_iter().map(|v| vec![v]).collect();
            add(name, &rows, 1);
        };
        scalar(
            "timestamp",
            self.buf_times
                .iter()
                .map(|&t| f64::from(t as f32))
                .collect(),
        );
        scalar("frame_index", (0..len).map(|i| i as f64).collect());
        scalar("episode_index", vec![episode_index as f64; len]);
        scalar(
            "index",
            (self.global_index..self.global_index + len as i64)
                .map(|i| i as f64)
                .collect(),
        );
        scalar(
            "task_index",
            frame_task_idx.iter().map(|&t| t as f64).collect(),
        );
        for (name, frames) in images {
            if !wanted.is_empty() {
                quantiles.insert(name.clone(), image_quantiles(frames, wanted));
            }
            stats.insert(name, fold_image_stats(frames));
        }
        (stats, quantiles)
    }

    /// Stage this writer's `meta/episodes` file (all its rows in one file,
    /// like the converter's `write_episodes`); `None` if there is nothing to
    /// write. Added to an existing dataset, the rows get the columns its table
    /// has.
    fn stage_episodes(&mut self) -> Result<Option<PathBuf>, Error> {
        let (chunk, file) = self.episode_file;
        let path = self
            .root
            .join(format_chunk_file_path(DEFAULT_EPISODES_PATH, chunk, file)?);
        // No rows, but a file: a failed data file took back the episodes the
        // file on disk still names.
        if self.episodes.is_empty() && !path.exists() {
            return Ok(None);
        }
        let mut rows = self.episode_rows()?;
        if let Some(schema) = &self.prior.episode_schema {
            let source = match &self.prior.source_rows {
                Some(all) => {
                    let picked: UInt32Array = self
                        .episodes
                        .iter()
                        .map(|e| e.source_row.map(|r| r as u32))
                        .collect();
                    Some(take_record_batch(all, &picked)?)
                }
                None => None,
            };
            rows = conform(&rows, schema, source.as_ref())?;
        }
        if let Some(kept) = &self.prior.kept_rows {
            rows = stack(kept, &rows)?;
        }
        create_dirs(fsops::parent(&path), &mut self.unflushed)?;
        self.write_parquet(&path, &rows, None)?;
        Ok(Some(path))
    }

    /// Write `rows` to `<path>.partial`.
    fn write_parquet(
        &self,
        path: &Path,
        rows: &RecordBatch,
        key_values: Option<Vec<KeyValue>>,
    ) -> Result<(), Error> {
        let partial = partial_path(path);
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_key_value_metadata(key_values)
            .build();
        let mut writer = ArrowWriter::try_new(File::create(&partial)?, rows.schema(), Some(props))?;
        writer.write(rows)?;
        writer.close()?;
        Ok(fsops::wrote(&partial, self.commit_every_episode)?)
    }

    /// One row per episode of this writer — column set and order matching
    /// lerobot's converter output: offsets, `tasks`, flattened
    /// `stats/<feature>/<stat>` lists, then the metadata file indices.
    fn episode_rows(&self) -> Result<RecordBatch, Error> {
        let mut fields: Vec<Field> = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        let push_i64 =
            |name: &str, vals: Vec<i64>, fields: &mut Vec<Field>, cols: &mut Vec<ArrayRef>| {
                fields.push(Field::new(name, DataType::Int64, true));
                cols.push(Arc::new(Int64Array::from(vals)) as ArrayRef);
            };
        push_i64(
            "episode_index",
            self.episodes.iter().map(|e| e.episode_index).collect(),
            &mut fields,
            &mut columns,
        );
        push_i64(
            "data/chunk_index",
            self.episodes.iter().map(|e| e.chunk_index as i64).collect(),
            &mut fields,
            &mut columns,
        );
        push_i64(
            "data/file_index",
            self.episodes.iter().map(|e| e.file_index as i64).collect(),
            &mut fields,
            &mut columns,
        );
        push_i64(
            "dataset_from_index",
            self.episodes.iter().map(|e| e.from_index).collect(),
            &mut fields,
            &mut columns,
        );
        push_i64(
            "dataset_to_index",
            self.episodes.iter().map(|e| e.to_index).collect(),
            &mut fields,
            &mut columns,
        );
        push_i64(
            "length",
            self.episodes.iter().map(|e| e.length as i64).collect(),
            &mut fields,
            &mut columns,
        );

        let mut tasks_b = ListBuilder::new(StringBuilder::new());
        for e in &self.episodes {
            for t in &e.tasks {
                tasks_b.values().append_value(t);
            }
            tasks_b.append(true);
        }
        let tasks_arr = tasks_b.finish();
        fields.push(Field::new("tasks", tasks_arr.data_type().clone(), true));
        columns.push(Arc::new(tasks_arr));

        // stats/<feature>/<stat>: features sorted (BTreeMap order), stats in
        // the converter's alphabetical count/max/mean/min/std order. Image and
        // video features nest their value cells as (c, 1, 1) — the shape
        // lerobot's own episodes parquet carries — while `count` stays a flat
        // frame count for every feature. (lerobot drops all stats/ columns when
        // loading; the authoritative aggregate lives in meta/stats.json.)
        let nested = |name: &str| {
            self.spec
                .features
                .iter()
                .any(|f| f.name == name && !matches!(f.kind, FeatureKind::Vector { .. }))
        };
        let mut stat_features: Vec<&String> = self
            .episodes
            .iter()
            .flat_map(|e| e.stats.keys().chain(e.video_stats.keys()))
            .collect();
        stat_features.sort_unstable();
        stat_features.dedup();
        for name in stat_features {
            let of = |e: &EpisodeRecord| {
                e.stats
                    .get(name)
                    .or_else(|| e.video_stats.get(name))
                    .cloned()
            };
            let all: Vec<Option<FeatureStats>> = self.episodes.iter().map(of).collect();
            let mut counts = ListBuilder::new(Int64Builder::new());
            for s in &all {
                counts.append_option(
                    s.as_ref()
                        .map(|s| s.count.iter().map(|&c| Some(c as i64)).collect::<Vec<_>>()),
                );
            }
            let counts = counts.finish();
            fields.push(field(&format!("stats/{name}/count"), counts.data_type()));
            columns.push(Arc::new(counts));
            type Pick = fn(FeatureStats) -> Vec<f64>;
            let picks: [(&str, Pick); 4] = [
                ("max", |s| s.max),
                ("mean", |s| s.mean),
                ("min", |s| s.min),
                ("std", |s| s.std),
            ];
            for (stat, pick) in picks {
                let cells = all.iter().map(|s| s.clone().map(pick)).collect();
                let cells = number_lists(cells, nested(name));
                fields.push(field(&format!("stats/{name}/{stat}"), cells.data_type()));
                columns.push(cells);
            }
            for (i, q) in self.prior.quantiles.iter().enumerate() {
                let cells: Vec<Option<Vec<f64>>> = self
                    .episodes
                    .iter()
                    .map(|e| e.quantiles.get(name).map(|v| v[i].clone()))
                    .collect();
                if cells.iter().all(Option::is_none) {
                    continue; // a video; an edit has them from the source row
                }
                let cells = number_lists(cells, nested(name));
                fields.push(field(&format!("stats/{name}/{}", q.key), cells.data_type()));
                columns.push(cells);
            }
        }
        let n = self.episodes.len();
        push_i64(
            "meta/episodes/chunk_index",
            vec![self.episode_file.0 as i64; n],
            &mut fields,
            &mut columns,
        );
        push_i64(
            "meta/episodes/file_index",
            vec![self.episode_file.1 as i64; n],
            &mut fields,
            &mut columns,
        );

        // The four `videos/{key}/*` columns per video feature, last and in
        // declaration order — where lerobot's `_query_videos` looks up which
        // mp4 holds an episode and at what offset inside it.
        for key in self.video_feature_names() {
            let slots: Vec<VideoSpan> = self
                .episodes
                .iter()
                .map(|e| {
                    *e.videos
                        .get(key)
                        .expect("save_episode requires every video feature to be registered")
                })
                .collect();
            push_i64(
                &format!("videos/{key}/chunk_index"),
                slots.iter().map(|s| s.chunk_index as i64).collect(),
                &mut fields,
                &mut columns,
            );
            push_i64(
                &format!("videos/{key}/file_index"),
                slots.iter().map(|s| s.file_index as i64).collect(),
                &mut fields,
                &mut columns,
            );
            for (suffix, vals) in [
                (
                    "from_timestamp",
                    slots.iter().map(|s| s.from_timestamp).collect::<Vec<f64>>(),
                ),
                (
                    "to_timestamp",
                    slots.iter().map(|s| s.to_timestamp).collect::<Vec<f64>>(),
                ),
            ] {
                fields.push(Field::new(
                    format!("videos/{key}/{suffix}"),
                    DataType::Float64,
                    true,
                ));
                columns.push(Arc::new(Float64Array::from(vals)) as ArrayRef);
            }
        }

        Ok(RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(n)),
        )?)
    }

    /// `meta/tasks.parquet`: `task_index` + the task string as a pandas index
    /// column (`__index_level_0__`), with the `pandas` schema metadata lerobot
    /// needs to restore `DataFrame.index` on `pd.read_parquet`.
    ///
    /// Added to an existing dataset, new tasks follow its rows, in its columns
    /// (LeRobot versions name the string column differently).
    fn stage_tasks(&self) -> Result<PathBuf, Error> {
        let known = self.prior.task_table.as_ref().map_or(0, |t| t.num_rows());
        let task_index =
            Int64Array::from((known as i64..self.tasks.len() as i64).collect::<Vec<_>>());
        let names = LargeStringArray::from(self.tasks[known..].to_vec());
        let pandas_meta = serde_json::json!({
            "index_columns": ["__index_level_0__"],
            "column_indexes": [{
                "name": null, "field_name": null, "pandas_type": "unicode",
                "numpy_type": "str", "metadata": {"encoding": "UTF-8"},
            }],
            "columns": [
                {"name": "task_index", "field_name": "task_index", "pandas_type": "int64",
                 "numpy_type": "int64", "metadata": null},
                {"name": null, "field_name": "__index_level_0__", "pandas_type": "object",
                 "numpy_type": "str", "metadata": null},
            ],
            "attributes": {},
            "creator": {"library": "caliper-dataset", "version": env!("CARGO_PKG_VERSION")},
            "pandas_version": "2.0.0",
        });
        let metadata = HashMap::from([("pandas".to_string(), pandas_meta.to_string())]);
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("task_index", DataType::Int64, true),
                Field::new("__index_level_0__", DataType::LargeUtf8, true),
            ],
            metadata,
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(task_index) as ArrayRef,
                Arc::new(names) as ArrayRef,
            ],
        )?;
        let (rows, pandas_meta) = match &self.prior.task_table {
            None => (batch, Some(pandas_meta.to_string())),
            Some(old) => {
                let schema = old.schema();
                let text = append::task_column(old)?;
                let renamed = RecordBatch::try_from_iter([
                    ("task_index", batch.column(0).clone()),
                    (schema.field(text).name().as_str(), batch.column(1).clone()),
                ])?;
                (
                    stack(old, &renamed)?,
                    schema.metadata().get("pandas").cloned(),
                )
            }
        };
        // pandas restores `DataFrame.index` from a top-level `pandas` entry in
        // the parquet footer key-value metadata. parquet-rs only embeds arrow
        // schema metadata inside the base64 `ARROW:schema` blob, so write the
        // footer entry explicitly.
        let key_values = pandas_meta.map(|m| vec![KeyValue::new("pandas".to_string(), m)]);
        let path = self.root.join("meta/tasks.parquet");
        self.write_parquet(&path, &rows, key_values)?;
        Ok(path)
    }

    fn build_info(&self) -> Info {
        let mut features = BTreeMap::new();
        for f in &self.spec.features {
            let info = match &f.kind {
                FeatureKind::Vector { dim, names } => FeatureInfo {
                    dtype: "float32".into(),
                    shape: vec![*dim as u64],
                    names: match names {
                        Some(n) => serde_json::json!(n),
                        None => serde_json::Value::Null,
                    },
                    fps: Some(self.spec.fps),
                    info: None,
                },
                // Exactly the entry lerobot's own `LeRobotDataset.create`
                // writes for `dtype: "image"`: shape is (h, w, c) and names
                // MUST be this list — `dataset_to_policy_features` checks
                // `names[2] in ("channel", "channels")` to flip HWC→CHW.
                FeatureKind::Image {
                    height,
                    width,
                    channels,
                } => FeatureInfo {
                    dtype: "image".into(),
                    shape: vec![*height as u64, *width as u64, *channels as u64],
                    names: serde_json::json!(["height", "width", "channels"]),
                    fps: Some(self.spec.fps),
                    info: None,
                },
                // dtype "video": same shape/names contract as an image
                // feature, plus the `info` sub-dict lerobot's `get_video_info`
                // would read back off the file. `is_depth_map`/`has_audio` are
                // false by construction — this writer registers RGB, audioless
                // camera videos only.
                FeatureKind::Video {
                    height,
                    width,
                    channels,
                    codec,
                    pix_fmt,
                } => FeatureInfo {
                    dtype: "video".into(),
                    shape: vec![*height as u64, *width as u64, *channels as u64],
                    names: serde_json::json!(["height", "width", "channels"]),
                    fps: Some(self.spec.fps),
                    info: Some(serde_json::json!({
                        "video.height": height,
                        "video.width": width,
                        "video.codec": codec,
                        "video.pix_fmt": pix_fmt,
                        "video.is_depth_map": false,
                        "video.fps": self.spec.fps,
                        "video.channels": channels,
                        "has_audio": false,
                    })),
                },
            };
            features.insert(f.name.clone(), info);
        }
        for (name, dtype) in [
            ("timestamp", "float32"),
            ("frame_index", "int64"),
            ("episode_index", "int64"),
            ("index", "int64"),
            ("task_index", "int64"),
        ] {
            features.insert(
                name.to_string(),
                FeatureInfo {
                    dtype: dtype.into(),
                    shape: vec![1],
                    names: serde_json::Value::Null,
                    fps: Some(self.spec.fps),
                    info: None,
                },
            );
        }
        let mut splits = BTreeMap::new();
        if !self.episodes.is_empty() {
            splits.insert("train".to_string(), format!("0:{}", self.episodes.len()));
        }
        Info {
            codebase_version: CODEBASE_VERSION.into(),
            robot_type: Some(self.spec.robot_type.clone()),
            total_episodes: self.total_episodes() as u64,
            total_frames: self.global_index as u64,
            total_tasks: self.tasks.len() as u64,
            chunks_size: self.spec.chunks_size,
            data_files_size_in_mb: self.spec.data_files_size_in_mb,
            video_files_size_in_mb: DEFAULT_VIDEO_FILE_SIZE_IN_MB,
            fps: self.spec.fps,
            splits,
            data_path: self.data_path.clone(),
            // `video_path` doubles as lerobot's "this dataset has videos"
            // marker; it is the layout `register_episode_video` resolves mp4s
            // against.
            video_path: self
                .spec
                .features
                .iter()
                .any(|f| f.is_video())
                .then(|| self.video_path.clone()),
            features,
        }
    }
}

/// Decode-validate one PNG frame and compute its per-channel [`PixelStats`]
/// (normalized to lerobot's [0, 1] scale). The bytes themselves are stored
/// verbatim — this decode exists to reject wrong-shaped frames LOUDLY at
/// `add_frame` time and to feed the image stats lerobot expects.
fn decode_png_stats(
    name: &str,
    bytes: &[u8],
    [height, width, channels]: [usize; 3],
) -> Result<PixelStats, Error> {
    let err = |msg: String| Error::Format(format!("image feature '{name}': {msg}"));
    // png 0.18's Decoder wants Read + Seek — a Cursor over the slice provides both.
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    // Normalize palette / sub-8-bit images to plain 8-bit samples so the
    // channel check below sees real channels, whatever the encoder chose.
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder
        .read_info()
        .map_err(|e| err(format!("not a decodable PNG: {e}")))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| err("PNG output size overflows".into()))?;
    let mut buf = vec![0u8; size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| err(format!("PNG decode failed: {e}")))?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err(err(format!(
            "expected 8-bit samples, decoded {:?}",
            info.bit_depth
        )));
    }
    let got_c = info.color_type.samples();
    if (info.height as usize, info.width as usize, got_c) != (height, width, channels) {
        return Err(err(format!(
            "decoded {}x{}x{got_c} (h x w x channels), spec declares {height}x{width}x{channels}",
            info.height, info.width
        )));
    }
    let data = &buf[..info.buffer_size()];
    if data.len() != height * width * channels {
        return Err(err(format!(
            "decoded byte count {} != h*w*c = {}",
            data.len(),
            height * width * channels
        )));
    }
    let mut st = PixelStats {
        min: vec![f64::INFINITY; channels],
        max: vec![f64::NEG_INFINITY; channels],
        sum: vec![0.0; channels],
        sumsq: vec![0.0; channels],
        levels: vec![[0; 256]; channels],
        pixels: (height * width) as u64,
    };
    for px in data.chunks_exact(channels) {
        for (j, &b) in px.iter().enumerate() {
            let v = f64::from(b) / 255.0;
            if v < st.min[j] {
                st.min[j] = v;
            }
            if v > st.max[j] {
                st.max[j] = v;
            }
            st.sum[j] += v;
            st.sumsq[j] += v * v;
            st.levels[j][usize::from(b)] += 1;
        }
    }
    Ok(st)
}

/// Fold per-frame pixel stats into one episode-level [`FeatureStats`]:
/// per-channel population stats over EVERY pixel of every frame, with
/// lerobot's `count = [n_frames]` convention (pixels-per-frame is constant
/// per feature, so the frame-weighted aggregation in `aggregate_stats` stays
/// exact for images too).
fn fold_image_stats(frames: &[ImageFrame]) -> FeatureStats {
    let c = frames.first().map_or(0, |f| f.stats.min.len());
    let mut min = vec![f64::INFINITY; c];
    let mut max = vec![f64::NEG_INFINITY; c];
    let mut sum = vec![0.0; c];
    let mut sumsq = vec![0.0; c];
    let mut total_px = 0u64;
    for f in frames {
        for j in 0..c {
            if f.stats.min[j] < min[j] {
                min[j] = f.stats.min[j];
            }
            if f.stats.max[j] > max[j] {
                max[j] = f.stats.max[j];
            }
            sum[j] += f.stats.sum[j];
            sumsq[j] += f.stats.sumsq[j];
        }
        total_px += f.stats.pixels;
    }
    let denom = total_px.max(1) as f64;
    let mean: Vec<f64> = sum.iter().map(|s| s / denom).collect();
    let std: Vec<f64> = sumsq
        .iter()
        .zip(&mean)
        .map(|(sq, m)| (sq / denom - m * m).max(0.0).sqrt())
        .collect();
    FeatureStats {
        min,
        max,
        mean,
        std,
        count: vec![frames.len() as u64],
    }
}

/// Per wanted quantile, its value in each channel over every pixel of every
/// frame.
fn image_quantiles(frames: &[ImageFrame], wanted: &[Quantile]) -> Vec<Vec<f64>> {
    let channels = frames.first().map_or(0, |f| f.stats.levels.len());
    let mut per_channel = Vec::with_capacity(channels);
    for c in 0..channels {
        let mut levels = [0u64; 256];
        for f in frames {
            for (sum, &n) in levels.iter_mut().zip(&f.stats.levels[c]) {
                *sum += u64::from(n);
            }
        }
        per_channel.push(levels);
    }
    wanted
        .iter()
        .map(|q| per_channel.iter().map(|l| q.of_levels(l)).collect())
        .collect()
}

/// One list cell per episode, null where there is none. `nested` gives the
/// `(c, 1, 1)` shape of image stats, `[[[v]], …]`.
fn number_lists(cells: Vec<Option<Vec<f64>>>, nested: bool) -> ArrayRef {
    if !nested {
        let mut b = ListBuilder::new(Float64Builder::new());
        for cell in cells {
            b.append_option(cell.map(|c| c.into_iter().map(Some)));
        }
        return Arc::new(b.finish());
    }
    let mut b = ListBuilder::new(ListBuilder::new(ListBuilder::new(Float64Builder::new())));
    for cell in cells {
        for &v in cell.iter().flatten() {
            b.values().values().values().append_value(v);
            b.values().values().append(true);
            b.values().append(true);
        }
        b.append(cell.is_some());
    }
    Arc::new(b.finish())
}

/// A stats value as `meta/stats.json` has it: a flat list for vector features;
/// for image and video features each value nested as `(c, 1, 1)`, the shape
/// lerobot's normalization layers broadcast against CHW tensors.
fn stat_json(values: &[f64], nested: bool) -> Value {
    if nested {
        values.iter().map(|v| json!([[v]])).collect()
    } else {
        json!(values)
    }
}

/// The numbers of a stats value in either shape.
fn flat_json_numbers(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::Array(items) => {
            let parts: Option<Vec<Vec<f64>>> = items.iter().map(flat_json_numbers).collect();
            parts.map(|p| p.concat())
        }
        other => Some(vec![other.as_f64()?]),
    }
}

/// Bring `name`'s entry in a stats object up to date, keeping keys that are
/// not among the five.
fn set_stats(out: &mut Map<String, Value>, name: &str, stats: &FeatureStats, nested: bool) {
    let entry = out.entry(name).or_insert_with(|| json!({}));
    if !entry.is_object() {
        *entry = json!({});
    }
    for (key, values) in [
        ("min", &stats.min),
        ("max", &stats.max),
        ("mean", &stats.mean),
        ("std", &stats.std),
    ] {
        entry[key] = stat_json(values, nested);
    }
    entry["count"] = json!(stats.count);
}

/// `e` as a part of another message.
fn reason(e: Error) -> String {
    match e {
        Error::State(what) => what,
        other => other.to_string(),
    }
}

fn json_bytes(value: &impl serde::Serialize) -> Result<Vec<u8>, Error> {
    Ok(serde_json::to_string_pretty(value)?.into_bytes())
}

/// Read a JSON file that holds an object.
pub(crate) fn read_json_object(path: &Path) -> Result<Map<String, Value>, Error> {
    let raw = fs::read_to_string(path)
        .map_err(|e| Error::Format(format!("cannot read {}: {e}", path.display())))?;
    match serde_json::from_str(&raw)? {
        Value::Object(map) => Ok(map),
        _ => Err(Error::Format(format!(
            "{} does not hold a JSON object",
            path.display()
        ))),
    }
}

impl Drop for DatasetWriter {
    /// Auto-finalize: flush the parquet footer and write all buffered episode
    /// metadata, making the lerobot "forgot to finalize" footgun structurally
    /// impossible. Errors are unreportable in drop and are discarded; call
    /// [`finalize`](Self::finalize) explicitly to observe them.
    fn drop(&mut self) {
        let _ = self.finalize_impl();
    }
}
