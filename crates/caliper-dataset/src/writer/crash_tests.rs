//! Every state a kill or a power cut can leave behind, one by one.
//!
//! **Kill**: the dataset folder is copied after each single file operation of
//! a recording; what a killed process leaves is exactly one of those copies.
//!
//! **Power cut**: a file's contents and a folder's names count as being on the
//! disk only once they were synced ([`Disk`] keeps track), and the folder that
//! is left when everything else is gone is checked after each operation too.
//!
//! `CALIPER_CRASH_KEEP=<dir>` puts the folders there, and
//! `CALIPER_CRASH_MP4=<dir>` takes the episodes' videos from its `ep0.mp4`,
//! `ep1.mp4`, …: with both, `tests/lerobot/check.py cuts <dir>` has LeRobot
//! read every one of them.

use super::{DatasetSpec, DatasetWriter, FeatureSpec};
use crate::Error;
use crate::fsops::{Event, hook};
use crate::reader::DatasetReader;
use crate::stats::FeatureStats;
use crate::table::{episode_files, parquet_files, read_parquet};
use arrow::array::AsArray;
use arrow::datatypes::Int64Type;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::rc::Rc;

const CAM: &str = "observation.images.cam";
const FRAMES: usize = 6;
const FPS: u32 = 30;

/// A folder for one test. Hundreds of datasets go into it, so it is removed
/// when the test passes, unless they are to be kept.
struct Scratch(PathBuf);

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("CALIPER_CRASH_KEEP").is_none() && !std::thread::panicking() {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

fn tmpdir(tag: &str) -> Scratch {
    hook::no_flush();
    let base =
        std::env::var_os("CALIPER_CRASH_KEEP").map_or_else(std::env::temp_dir, PathBuf::from);
    let p = base.join(format!("caliper_crash_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    Scratch(p)
}

fn spec() -> DatasetSpec {
    DatasetSpec::new(
        FPS,
        "bot",
        vec![
            FeatureSpec::vector("observation.state", 2, None),
            FeatureSpec::video(CAM, 48, 64, 3, "h264", "yuv420p"),
        ],
    )
}

fn copy_tree(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap() {
        let e = e.unwrap();
        let to = dst.join(e.file_name());
        if e.path().is_dir() {
            copy_tree(&e.path(), &to);
        } else {
            fs::copy(e.path(), to).unwrap();
        }
    }
}

fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for e in fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                out.insert(p.strip_prefix(root).unwrap().into(), fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

fn video_level(episode: usize) -> f64 {
    0.1 * (episode % 10) as f64
}

/// The process is gone: nothing more is written, and the system takes the lock
/// back.
fn die(mut w: DatasetWriter) {
    w.finalized = true;
}

/// Record the next episode; its state values say which one it is.
fn record(w: &mut DatasetWriter) {
    record_as(w, &format!("task {}", w.total_episodes() % 2));
}

fn record_as(w: &mut DatasetWriter, task: &str) {
    film(w);
    w.save_episode(task).unwrap();
}

/// Everything about the next episode but the saving.
fn film(w: &mut DatasetWriter) {
    let ep = w.total_episodes();
    for i in 0..FRAMES {
        let s = [(100 * ep + i) as f64, -1.0];
        w.add_frame(&[("observation.state", &s)]).unwrap();
    }
    let (chunk, file) = w.next_video_file(CAM).unwrap();
    let mp4 = w
        .root
        .join(format!("videos/{CAM}/chunk-{chunk:03}/file-{file:03}.mp4"));
    fs::create_dir_all(mp4.parent().unwrap()).unwrap();
    match std::env::var_os("CALIPER_CRASH_MP4") {
        Some(dir) => {
            fs::copy(Path::new(&dir).join(format!("ep{ep}.mp4")), mp4).unwrap();
        }
        None => fs::write(mp4, format!("video of {ep}")).unwrap(),
    }
    let end = FRAMES as f64 / f64::from(FPS);
    w.register_episode_video(CAM, chunk, file, 0.0, end)
        .unwrap();
    let level = vec![video_level(ep); 3];
    let stats = FeatureStats {
        min: level.clone(),
        max: level.clone(),
        mean: level,
        std: vec![0.0; 3],
        count: vec![FRAMES as u64],
    };
    w.set_episode_video_stats(CAM, stats).unwrap();
}

/// All rows of an int64 column over `files`, in the order LeRobot loads them.
fn column(files: &[PathBuf], name: &str) -> Vec<i64> {
    let mut out = Vec::new();
    for f in files {
        let rows = read_parquet(f).unwrap();
        let c = rows.column_by_name(name).unwrap();
        out.extend(c.as_primitive::<Int64Type>().values());
    }
    out
}

/// The dataset opens with a number of episodes in `expected`, each with its own
/// frames and video, and LeRobot, which goes by position in the sorted files,
/// would see the same. Returns the number.
fn check_reads(dir: &Path, expected: RangeInclusive<usize>, what: &str) -> usize {
    let r = DatasetReader::open(dir).unwrap_or_else(|e| panic!("{what}: {e}"));
    let n = r.total_episodes();
    assert!(
        expected.contains(&n),
        "{what}: {n} episodes, not {expected:?}"
    );
    for (i, e) in r.episodes().iter().enumerate() {
        let d = r
            .read_episode(i)
            .unwrap_or_else(|e| panic!("{what}: episode {i}: {e}"));
        let firsts: Vec<f32> = d.features["observation.state"]
            .iter()
            .map(|v| v[0])
            .collect();
        let want: Vec<f32> = (0..FRAMES).map(|k| (100 * i + k) as f32).collect();
        assert_eq!(firsts, want, "{what}: episode {i}");
        let v = e.videos[CAM];
        let mp4 = dir.join(format!(
            "videos/{CAM}/chunk-{:03}/file-{:03}.mp4",
            v.chunk_index, v.file_index
        ));
        assert!(mp4.is_file(), "{what}: episode {i} has no video");
        if std::env::var_os("CALIPER_CRASH_MP4").is_none() {
            let video = fs::read_to_string(mp4).unwrap();
            assert_eq!(video, format!("video of {i}"), "{what}");
        }
    }
    // LeRobot's view: rows 0..total_frames of the sorted data files are the
    // frames of the first total_episodes rows of the sorted episode table.
    let info = r.info();
    assert!(info.total_episodes as usize <= n, "{what}");
    assert_eq!(
        info.total_frames,
        info.total_episodes * FRAMES as u64,
        "{what}"
    );
    let index = column(&parquet_files(&dir.join("data")).unwrap(), "index");
    let dense: Vec<i64> = (0..index.len() as i64).collect();
    assert_eq!(index, dense, "{what}: data files are not end to end");
    assert!(index.len() as u64 >= info.total_frames, "{what}");
    let rows = column(&episode_files(dir).unwrap(), "episode_index");
    let dense: Vec<i64> = (0..rows.len() as i64).collect();
    assert_eq!(rows, dense, "{what}: episode table has gaps or repeats");
    n
}

/// `meta/stats.json` is about exactly the first `n` episodes.
fn check_stats(dir: &Path, n: usize, what: &str) {
    let stats: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta/stats.json")).unwrap()).unwrap();
    for name in ["observation.state", "index", CAM] {
        assert_eq!(stats[name]["count"][0], n * FRAMES, "{what}: {name}");
    }
    let mean = (0..n).map(video_level).sum::<f64>() / n as f64;
    let got = stats[CAM]["mean"][0][0][0].as_f64().unwrap();
    assert!(
        (got - mean).abs() < 1e-9,
        "{what}: video mean {got}, not {mean}"
    );
    let last = (100 * (n - 1) + FRAMES - 1) as f64;
    assert_eq!(stats["observation.state"]["max"][0], last, "{what}");
}

/// Everything there is to ask of a folder a dead recorder left: the kept
/// episodes read, a recording can go on in it, and nothing of it is lost.
fn check_survives(dir: &Path, cut: &Cut) {
    let (what, expected) = (cut.what.as_str(), cut.expected.clone());
    if !dir.join("meta/info.json").exists() {
        assert_eq!(*expected.start(), 0, "{what}: the dataset is gone");
        if dir.exists() {
            // Nothing was recorded yet: starting over must work.
            let mut w = DatasetWriter::create(dir, spec())
                .unwrap_or_else(|e| panic!("{what}: starting over: {e}"));
            w.set_commit_every_episode(true);
            record(&mut w);
            drop(w);
            check_reads(dir, 1..=1, what);
        }
        return;
    }
    let n = check_reads(dir, expected, what);
    let counted = DatasetReader::open(dir).unwrap().info().total_episodes as usize;
    assert!(
        counted >= cut.counted,
        "{what}: LeRobot, which goes by info.json, would see only {counted} episodes"
    );
    let before = contents(dir);
    let w = DatasetWriter::append(dir, spec()).unwrap_or_else(|e| panic!("{what}: append: {e}"));
    assert_eq!(w.total_episodes(), n, "{what}");
    drop(w);
    let mut opened = contents(dir);
    if counted < n {
        // a commit that was cut off near its end is finished
        for name in ["meta/stats.json", "meta/info.json"] {
            for name in [name.to_string(), format!("{name}.partial")] {
                // (the staged ones have been used for it)
                match before.get(Path::new(&name)) {
                    Some(old) => opened.insert(name.into(), old.clone()),
                    None => opened.remove(Path::new(&name)),
                };
            }
        }
        check_reads(dir, n..=n, what);
        let info = DatasetReader::open(dir).unwrap().info().clone();
        assert_eq!(info.total_episodes as usize, n, "{what}");
        check_stats(dir, n, what);
    }
    assert_eq!(opened, before, "{what}: opening it changed it");

    let mut w = DatasetWriter::append(dir, spec()).unwrap();
    w.set_commit_every_episode(true);
    record(&mut w);
    die(w);
    let what = &format!("{what}, then one more episode");
    check_reads(dir, n + 1..=n + 1, what);
    let r = DatasetReader::open(dir).unwrap();
    assert_eq!(r.info().total_episodes as usize, n + 1, "{what}");
    assert_eq!(
        column(&parquet_files(&dir.join("data")).unwrap(), "index").len(),
        (n + 1) * FRAMES,
        "{what}: frames without an episode"
    );
    check_stats(dir, n + 1, what);

    let after = contents(dir);
    for (path, bytes) in before {
        if !path.starts_with("meta") {
            assert_eq!(after.get(&path), Some(&bytes), "{what}: {}", path.display());
        }
    }
}

/// What a power cut leaves of the folder at worst.
struct Disk {
    root: PathBuf,
    /// Synced contents of the files, by their present path.
    files: BTreeMap<PathBuf, Vec<u8>>,
    /// Synced names in each folder, by its present path.
    names: BTreeMap<PathBuf, BTreeMap<OsString, Entry>>,
}

enum Entry {
    /// With the contents it had on the disk at that moment, or since.
    File(Vec<u8>),
    /// Its present path, which may no longer match the name on the disk.
    Dir(PathBuf),
}

impl Disk {
    fn new(root: &Path) -> Self {
        let mut disk = Self {
            root: root.into(),
            files: BTreeMap::new(),
            names: BTreeMap::new(),
        };
        if root.exists() {
            disk.settle(root);
        }
        disk
    }

    /// Everything under `dir` has been on the disk for long.
    fn settle(&mut self, dir: &Path) {
        for e in fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                self.settle(&p);
            } else {
                self.files.insert(p.clone(), fs::read(&p).unwrap());
            }
        }
        self.sync_names(dir);
    }

    /// The file at `path` has not reached the disk yet.
    fn forget(&mut self, path: &Path) {
        self.files.remove(path).unwrap();
        let names = self.names.get_mut(path.parent().unwrap()).unwrap();
        names.remove(path.file_name().unwrap()).unwrap();
    }

    fn sync_names(&mut self, dir: &Path) {
        let mut names = BTreeMap::new();
        for e in fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            let p = e.path();
            let entry = if p.is_dir() {
                Entry::Dir(p)
            } else {
                // a name without its contents: what an unsynced file shows
                Entry::File(self.files.get(&p).cloned().unwrap_or_default())
            };
            names.insert(e.file_name(), entry);
        }
        self.names.insert(dir.into(), names);
    }

    fn see(&mut self, event: &Event) {
        match event {
            Event::Created(p) | Event::Wrote(p) => {
                self.files.remove(p);
            }
            Event::MadeDir(_) => {}
            Event::SyncedFile(p) => {
                let bytes = fs::read(p).unwrap();
                // under a name that is already on the disk
                let dir = self.names.get_mut(p.parent().unwrap());
                if let Some(Entry::File(old)) = dir.and_then(|d| d.get_mut(p.file_name().unwrap()))
                {
                    old.clone_from(&bytes);
                }
                self.files.insert(p.clone(), bytes);
            }
            Event::SyncedDir(d) => {
                if d.starts_with(&self.root) {
                    self.sync_names(d);
                }
            }
            Event::Renamed(from, to) => {
                // a folder takes everything under it along
                let moved = |p: PathBuf| match p.strip_prefix(from) {
                    Ok(rest) => under(to, rest),
                    Err(_) => p,
                };
                let files = std::mem::take(&mut self.files).into_iter();
                let (mine, others): (Vec<_>, Vec<_>) =
                    files.partition(|(p, _)| p.starts_with(from));
                self.files.extend(others);
                self.files.remove(to);
                self.files
                    .extend(mine.into_iter().map(|(p, bytes)| (moved(p), bytes)));
                let names = std::mem::take(&mut self.names).into_iter();
                self.names = names.map(|(d, entries)| (moved(d), entries)).collect();
                for entry in self.names.values_mut().flat_map(|d| d.values_mut()) {
                    if let Entry::Dir(at) = entry {
                        *at = moved(at.clone());
                    }
                }
            }
            Event::Linked(from, to) => {
                let bytes = self.files.get(from).cloned().unwrap_or_default();
                self.files.insert(to.clone(), bytes);
            }
        }
    }

    fn restore(&self, to: &Path) {
        self.restore_dir(&self.root, to);
    }

    fn restore_dir(&self, dir: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for (name, entry) in self.names.get(dir).into_iter().flatten() {
            let to = to.join(name);
            match entry {
                Entry::File(bytes) => fs::write(to, bytes).unwrap(),
                Entry::Dir(at) => self.restore_dir(at, &to),
            }
        }
    }
}

/// `join`, but an empty `rest` adds no trailing slash.
fn under(dir: &Path, rest: &Path) -> PathBuf {
    if rest.as_os_str().is_empty() {
        dir.into()
    } else {
        dir.join(rest)
    }
}

struct Cut {
    what: String,
    dir: PathBuf,
    /// Episodes that were saved for certain, and how many there may be.
    expected: RangeInclusive<usize>,
    /// The least info.json may count: what is saved, or, before the first
    /// save, what it counted at the start (one less after a cut-off commit).
    counted: usize,
}

/// Run `work` on the dataset at `root` and keep the folder as every kill and
/// every power cut on the way would leave it. `work` gets a cell to say how
/// many episodes are saved for certain and how many are being saved.
fn cuts(
    root: &Path,
    out: &Path,
    start: usize,
    work: impl FnOnce(&Cell<(usize, usize)>),
) -> Vec<Cut> {
    let found = DatasetReader::open(root).map_or(0, |r| r.info().total_episodes as usize);
    let counted = move |saved: usize| if saved > start { saved } else { found };
    let state = Rc::new(Cell::new((start, 1)));
    let cuts = Rc::new(RefCell::new(Vec::new()));
    let disk = Rc::new(RefCell::new(Disk::new(root)));
    {
        let (state, cuts, disk) = (state.clone(), cuts.clone(), disk.clone());
        let (root, out) = (root.to_path_buf(), out.to_path_buf());
        hook::seen(move |event| {
            let mut disk = disk.borrow_mut();
            disk.see(event);
            let (saved, saving) = state.get();
            let mut cuts = cuts.borrow_mut();
            for power in [false, true] {
                let kind = if power { "power" } else { "kill" };
                let dir = out.join(format!("{:03}-{kind}", cuts.len()));
                if power {
                    disk.restore(&dir);
                } else {
                    copy_tree(&root, &dir);
                }
                cuts.push(Cut {
                    what: format!("{kind} after {event:?} ({})", dir.display()),
                    dir,
                    expected: saved..=saved + saving,
                    counted: counted(saved),
                });
            }
        });
    }
    work(&state);
    hook::clear();
    // and once everything has returned, with nothing after it
    let (saved, _) = state.get();
    let dir = out.join("last-power");
    disk.borrow().restore(&dir);
    cuts.borrow_mut().push(Cut {
        what: format!("power cut after all was saved ({})", dir.display()),
        dir,
        expected: saved..=saved,
        counted: counted(saved),
    });
    Rc::try_unwrap(cuts)
        .ok()
        .expect("hook cleared")
        .into_inner()
}

/// Copies of the cut-off folders for the checks to record into.
fn check_all(cuts: &[Cut], work: &Path) {
    assert!(cuts.len() > 20, "only {} cut points", cuts.len());
    for (i, cut) in cuts.iter().enumerate() {
        let dir = work.join(format!("{i:03}"));
        copy_tree(&cut.dir, &dir);
        check_survives(&dir, cut);
    }
}

fn save_n(w: &mut DatasetWriter, n: usize, state: &Cell<(usize, usize)>) {
    for _ in 0..n {
        record(w);
        state.set((w.total_episodes(), 1));
    }
}

#[test]
fn a_new_recording_survives_a_cut_anywhere() {
    let base = tmpdir("new");
    let root = base.join("set");
    let cuts = cuts(&root, &base.join("cuts"), 0, |state| {
        let mut w = DatasetWriter::create(&root, spec()).unwrap();
        w.set_commit_every_episode(true);
        save_n(&mut w, 3, state);
        die(w);
    });
    check_all(&cuts, &base.join("checked"));
}

#[test]
fn a_resumed_recording_survives_a_cut_anywhere() {
    let base = tmpdir("resumed");
    let root = base.join("set");
    let mut w = DatasetWriter::create(&root, spec()).unwrap();
    record(&mut w);
    record(&mut w);
    w.finalize().unwrap();
    let cuts = cuts(&root, &base.join("cuts"), 2, |state| {
        let mut w = DatasetWriter::append(&root, spec()).unwrap();
        w.set_commit_every_episode(true);
        save_n(&mut w, 2, state);
        w.finalize().unwrap();
    });
    check_all(&cuts, &base.join("checked"));
}

/// The commit after a cut-off commit starts from what that one left, so it is
/// cut off everywhere as well.
#[test]
fn a_second_cut_after_the_first_is_survived_too() {
    let base = tmpdir("twice");
    let root = base.join("set");
    let mut w = DatasetWriter::create(&root, spec()).unwrap();
    w.set_commit_every_episode(true);
    record(&mut w);
    die(w);
    let first = cuts(&root, &base.join("cuts"), 1, |state| {
        let mut w = DatasetWriter::append(&root, spec()).unwrap();
        w.set_commit_every_episode(true);
        record_as(&mut w, "a new task");
        state.set((2, 0));
        die(w);
    });
    let mut tried = 0;
    for (i, cut) in first.iter().enumerate() {
        // The states in which files have already been renamed into place.
        if !cut.what.starts_with("kill after Renamed") {
            continue;
        }
        tried += 1;
        let root = base.join(format!("again-{i}"));
        copy_tree(&cut.dir, &root);
        let n = DatasetReader::open(&root).unwrap().total_episodes();
        let second = cuts(&root, &base.join(format!("cuts-{i}")), n, |state| {
            let mut w = DatasetWriter::append(&root, spec()).unwrap();
            w.set_commit_every_episode(true);
            record(&mut w);
            state.set((n + 1, 0));
            die(w);
        });
        check_all(&second, &base.join(format!("checked-{i}")));
    }
    assert_eq!(tried, 5, "tasks, episodes, data, stats, info");
}

/// Without a commit per episode, several data files wait for one commit at
/// the end; a kill during it keeps a run of them from the start.
#[test]
fn a_packed_append_survives_a_kill_while_it_is_closed() {
    let base = tmpdir("packed");
    let root = base.join("set");
    let mut spec = spec();
    spec.data_files_size_in_mb = 1e-6; // a file per episode
    let mut w = DatasetWriter::create(&root, spec.clone()).unwrap();
    record(&mut w);
    w.finalize().unwrap();
    let cuts = cuts(&root, &base.join("cuts"), 1, |state| {
        state.set((1, 3));
        let mut w = DatasetWriter::append(&root, spec).unwrap();
        for _ in 0..3 {
            record(&mut w);
        }
        w.finalize().unwrap();
    });
    let kills: Vec<Cut> = cuts
        .into_iter()
        .filter(|c| c.what.starts_with("kill"))
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    for (i, cut) in kills.iter().enumerate() {
        let dir = base.join(format!("checked/{i:03}"));
        copy_tree(&cut.dir, &dir);
        seen.insert(DatasetReader::open(&dir).unwrap().total_episodes());
        check_survives(&dir, cut);
    }
    assert_eq!(seen.into_iter().collect::<Vec<_>>(), [1, 2, 3, 4]);
}

/// Offline writers do not pay for durability.
#[test]
fn a_packed_recording_never_syncs() {
    let base = tmpdir("nosync");
    let synced = Rc::new(Cell::new(0));
    let count = synced.clone();
    hook::seen(move |e| {
        if matches!(e, Event::SyncedFile(_) | Event::SyncedDir(_)) {
            count.set(count.get() + 1);
        }
    });
    let mut w = DatasetWriter::create(base.join("set"), spec()).unwrap();
    record(&mut w);
    w.finalize().unwrap();
    let mut w = DatasetWriter::append(base.join("set"), spec()).unwrap();
    record(&mut w);
    w.finalize().unwrap();
    hook::clear();
    assert_eq!(synced.get(), 0);
}

/// A disk writes the names it was not told to flush in any order, or some and
/// not others. ([`Disk`] only knows the state in which none of them made it.)
/// So a file is only renamed once every name given before it is flushed.
#[test]
fn each_step_is_on_the_disk_before_the_next() {
    let base = tmpdir("order");
    let root = base.join("set");
    let renamed = Rc::new(RefCell::new(Vec::new()));
    let early = Rc::new(RefCell::new(Vec::new()));
    for append in [false, true] {
        let (names, at, early) = (renamed.clone(), root.clone(), early.clone());
        let mut waiting = BTreeSet::new();
        hook::seen(move |event| match event {
            Event::Renamed(_, to) => {
                let name = to.strip_prefix(&at).unwrap().display().to_string();
                if !waiting.is_empty() {
                    let what = format!("{name} before {waiting:?} was flushed");
                    early.borrow_mut().push(what);
                }
                waiting.insert(to.parent().unwrap().to_path_buf());
                names.borrow_mut().push(name);
            }
            Event::SyncedDir(dir) => {
                waiting.remove(dir);
            }
            _ => {}
        });
        let mut w = if append {
            DatasetWriter::append(&root, spec()).unwrap()
        } else {
            DatasetWriter::create(&root, spec()).unwrap()
        };
        w.set_commit_every_episode(true);
        record(&mut w);
        record(&mut w);
        w.finalize().unwrap();
        hook::clear();
    }
    assert_eq!(*early.borrow(), Vec::<String>::new());
    // (it was looking)
    let renamed = renamed.borrow();
    let count = |start: &str| renamed.iter().filter(|n| n.starts_with(start)).count();
    assert_eq!(count("data/"), 4);
    assert!(count("meta/episodes/") >= 4 && count("meta/stats.json") >= 4);
    assert!(count("meta/info.json") >= 4 && count("meta/tasks.parquet") >= 2);
}

/// A cut-off commit is finished by opening the dataset, and what that relies
/// on is on the disk when `append` returns, even if the recording that was cut
/// off never flushed anything.
#[test]
fn opening_after_a_cut_makes_the_last_episode_count_for_good() {
    let base = tmpdir("finish");
    let root = base.join("set");
    let mut w = DatasetWriter::create(&root, spec()).unwrap();
    record(&mut w);
    w.finalize().unwrap();
    let states = cuts(&root, &base.join("cuts"), 1, |_| {
        let mut w = DatasetWriter::append(&root, spec()).unwrap();
        record_as(&mut w, "a new task");
        w.finalize().unwrap();
    });
    let mut tried = 0;
    for (i, cut) in states.iter().enumerate() {
        let r = DatasetReader::open(&cut.dir).unwrap();
        if cut.what.starts_with("power") || r.info().total_episodes as usize == r.total_episodes() {
            continue;
        }
        tried += 1;
        let root = base.join(format!("again-{i}"));
        copy_tree(&cut.dir, &root);
        let mut disk = Disk::new(&root);
        for late in [
            "data/chunk-000/file-001.parquet".to_string(),
            "meta/episodes/chunk-000/file-001.parquet".into(),
            "meta/tasks.parquet".into(),
            format!("videos/{CAM}/chunk-000/file-001.mp4"),
        ] {
            disk.forget(&root.join(late));
        }
        let disk = Rc::new(RefCell::new(disk));
        let sees = disk.clone();
        hook::seen(move |e| sees.borrow_mut().see(e));
        let w = DatasetWriter::append(&root, spec()).unwrap();
        hook::clear();
        die(w);
        let dir = base.join(format!("power-{i}"));
        disk.borrow().restore(&dir);
        let what = &format!("opened after a {}, then a power cut", cut.what);
        check_reads(&dir, 2..=2, what);
        let r = DatasetReader::open(&dir).unwrap();
        assert_eq!(r.info().total_episodes, 2, "{what}");
        assert_eq!(r.tasks().len(), 2, "{what}");
        check_stats(&dir, 2, what);
    }
    assert_eq!(
        tried, 2,
        "after the data file's rename and that of stats.json"
    );
}

/// Fail the `at`th operation from now on, or all from there on (a full disk
/// stays full). Returns the count of operations.
fn fail(at: Option<usize>, and_all_after: bool) -> Rc<Cell<usize>> {
    let steps = Rc::new(Cell::new(0));
    let count = steps.clone();
    hook::refuse(move |_| {
        let n = count.replace(count.get() + 1);
        at.is_some_and(|at| n == at || and_all_after && n > at)
    });
    steps
}

/// Whatever fails in a commit, the caller knows whether the episode is in the
/// dataset, and that is what a reader finds: either it is not, and saving it
/// again is a plain save, or it is, and `publish` finishes it.
#[test]
fn a_failed_save_leaves_no_doubt() {
    let base = tmpdir("refused");
    a_failed_save(&base.join("first"), 0, |root| {
        DatasetWriter::create(root, spec()).unwrap()
    });
    a_failed_save(&base.join("second"), 1, |root| {
        let mut w = DatasetWriter::create(root, spec()).unwrap();
        w.set_commit_every_episode(true);
        record(&mut w);
        w
    });
    a_failed_save(&base.join("appended"), 1, |root| {
        let mut w = DatasetWriter::create(root, spec()).unwrap();
        record(&mut w);
        w.finalize().unwrap();
        DatasetWriter::append(root, spec()).unwrap()
    });
}

fn a_failed_save(base: &Path, before: usize, open: impl Fn(&Path) -> DatasetWriter) {
    let prepared = |root: &Path| {
        let mut w = open(root);
        w.set_commit_every_episode(true);
        film(&mut w);
        w
    };
    fs::create_dir(base).unwrap(); // or the first run would have more to do
    let mut w = prepared(&base.join("count"));
    let steps = fail(None, false);
    w.save_episode("new").unwrap();
    hook::clear();
    die(w);
    let steps = steps.get();
    assert!(steps > 20, "{steps}");
    let mut outcomes = [0, 0];
    for (at, stays) in (0..steps).flat_map(|at| [(at, false), (at, true)]) {
        let root = base.join(format!("{at:03}-{stays}"));
        let what = &format!("operation {at} failed, and all after it: {stays}");
        let mut w = prepared(&root);
        let disk = Rc::new(RefCell::new(Disk::new(&root)));
        let sees = disk.clone();
        hook::seen(move |e| sees.borrow_mut().see(e));
        fail(Some(at), stays);
        let result = w.save_episode("new");
        fail(None, false);
        // What a reader finds, and what is left if this is a kill.
        let killed = base.join(format!("{at:03}-{stays}-killed"));
        copy_tree(&root, &killed);
        let now = |w: &DatasetWriter| (w.total_episodes(), w.buffered_frames());
        match result {
            Ok(()) => panic!("{what}, and nobody was told"),
            Err(Error::Unpublished(e)) => {
                outcomes[0] += 1;
                let all = format!("all {} episodes are saved", before + 1);
                assert!(e.contains(&all), "{what}: {e}");
                assert_eq!(now(&w), (before + 1, 0), "{what}");
                check_reads(&killed, before + 1..=before + 1, what);
                // Still no space: neither publishing nor the next take works,
                // and both say which of the two they mean.
                fail(Some(0), true);
                let e = w.publish().unwrap_err();
                assert!(matches!(e, Error::Unpublished(_)), "{what}: {e}");
                film(&mut w);
                let e = w.save_episode("third").unwrap_err();
                assert!(matches!(e, Error::State(_)), "{what}: {e}");
                let e = e.to_string();
                assert!(e.contains("this episode was not saved"), "{what}: {e}");
                assert_eq!(now(&w), (before + 1, FRAMES), "{what}");
                fail(None, false);
                w.discard_buffered();
                w.publish().unwrap();
            }
            Err(e) => {
                outcomes[1] += 1;
                let e = e.to_string();
                let this = format!("episode {before} was not saved");
                assert!(e.contains(&this), "{what}: {e}");
                assert_eq!(now(&w), (before, FRAMES), "{what}");
                if before > 0 || killed.join("meta/info.json").exists() {
                    check_reads(&killed, before..=before, what);
                }
                w.publish().unwrap(); // nothing to finish
                assert_eq!(now(&w), (before, FRAMES), "{what}");
                w.save_episode("new").unwrap();
            }
        }
        // Either way it is there once, for good, and nothing is left to do.
        let steps = fail(None, false);
        w.publish().unwrap();
        assert_eq!((now(&w), steps.get()), ((before + 1, 0), 0), "{what}");
        hook::clear();
        let power = base.join(format!("{at:03}-{stays}-power"));
        disk.borrow().restore(&power);
        for dir in [&root, &power] {
            check_reads(dir, before + 1..=before + 1, what);
            let r = DatasetReader::open(dir).unwrap();
            assert_eq!(r.info().total_episodes as usize, before + 1, "{what}");
            assert_eq!(r.info().total_tasks as usize, before + 1, "{what}");
            assert_eq!(r.tasks()[before..], ["new"], "{what}");
            check_stats(dir, before + 1, what);
            assert_eq!(
                column(&parquet_files(&dir.join("data")).unwrap(), "index").len(),
                (before + 1) * FRAMES,
                "{what}: frames without an episode"
            );
        }
        // What the failed save had written of the take is still there, under
        // its name or, if it was the end that failed, under the real one.
        for (path, bytes) in contents(&killed.join("data")) {
            let path = root.join("data").join(path);
            let same = |p: &Path| fs::read(p).is_ok_and(|now| now == bytes);
            assert!(
                same(&path) || same(&path.with_extension("")),
                "{what}: {} was written over",
                path.display()
            );
        }
        // and the recording goes on
        record(&mut w);
        w.finalize().unwrap();
        check_reads(&root, before + 2..=before + 2, what);
    }
    assert!(outcomes[0] >= 8 && outcomes[1] >= 20, "{outcomes:?}");
}

/// A take that could not be saved and is given up leaves nothing in `meta/`.
#[test]
fn giving_up_a_failed_take_leaves_the_dataset_as_it_was() {
    let base = tmpdir("givenup");
    let mut at = 0;
    loop {
        let root = base.join(format!("{at:03}"));
        let mut w = DatasetWriter::create(&root, spec()).unwrap();
        w.set_commit_every_episode(true);
        record(&mut w);
        film(&mut w);
        fail(Some(at), false);
        let result = w.save_episode("new");
        hook::clear();
        match result {
            Ok(()) => break,
            Err(Error::Unpublished(_)) => die(w),
            Err(_) => {
                w.discard_buffered();
                w.finalize().unwrap();
                let what = &format!("operation {at} failed");
                check_reads(&root, 1..=1, what);
                assert_eq!(
                    column(&episode_files(&root).unwrap(), "episode_index"),
                    [0],
                    "{what}"
                );
                check_stats(&root, 1, what);
            }
        }
        at += 1;
    }
    assert!(at > 20);
}

/// Nor does its task: the next new one must not end up with the number that
/// the given-up take's has in a table that is on the disk already.
#[test]
fn the_take_after_one_given_up_has_its_own_task() {
    let base = tmpdir("nexttask");
    let mut seen = BTreeSet::new();
    for at in 0.. {
        let root = base.join(format!("{at:03}"));
        let what = &format!("operation {at} failed");
        let mut w = DatasetWriter::create(&root, spec()).unwrap();
        w.set_commit_every_episode(true);
        record(&mut w);
        film(&mut w);
        fail(Some(at), false);
        let result = w.save_episode("given up");
        hook::clear();
        match result {
            Ok(()) => break,
            Err(Error::Unpublished(_)) => {
                die(w);
                continue;
            }
            Err(_) => w.discard_buffered(),
        }
        let mut tasks = DatasetReader::open(&root).unwrap().tasks().to_vec();
        seen.insert(tasks.len());
        record_as(&mut w, "another");
        w.finalize().unwrap();
        tasks.push("another".into());
        let r = DatasetReader::open(&root).unwrap();
        assert_eq!(r.tasks(), tasks, "{what}");
        let of_frames = column(&parquet_files(&root.join("data")).unwrap(), "task_index");
        let last = usize::try_from(*of_frames.last().unwrap()).unwrap();
        assert_eq!(r.tasks()[last], "another", "{what}");
    }
    let both = "failures before and after the task table was in place";
    assert_eq!(seen.into_iter().collect::<Vec<_>>(), [1, 2], "{both}");
}

/// The first commit after packed episodes brings those to an end first, so an
/// error is never about them and the new one at once.
#[test]
fn committing_can_be_switched_on_later() {
    let base = tmpdir("switched");
    let prepared = |root: &Path| {
        let mut spec = spec();
        spec.data_files_size_in_mb = 1e-6; // one file sealed, one open
        let mut w = DatasetWriter::create(root, spec).unwrap();
        let disk = Rc::new(RefCell::new(Disk::new(root)));
        let sees = disk.clone();
        hook::seen(move |e| sees.borrow_mut().see(e));
        record(&mut w);
        record(&mut w);
        w.set_commit_every_episode(true);
        film(&mut w);
        (w, disk)
    };
    let (mut w, _) = prepared(&base.join("count"));
    let steps = fail(None, false);
    w.save_episode("new").unwrap();
    let steps = steps.get();
    die(w);
    let mut lost_some = 0;
    for at in 0..=steps {
        let root = base.join(format!("{at:03}"));
        let what = &format!("operation {at} failed");
        let (mut w, disk) = prepared(&root);
        fail(Some(at), false);
        let result = w.save_episode("new");
        fail(None, false);
        match result {
            Ok(()) => assert_eq!(at, steps, "{what}, and nobody was told"),
            Err(Error::Unpublished(_)) => {
                assert_eq!((w.total_episodes(), w.buffered_frames()), (3, 0), "{what}");
                w.publish().unwrap();
            }
            Err(e) => {
                let e = e.to_string();
                assert_eq!(w.buffered_frames(), FRAMES, "{what}");
                let lost = 2 - w.total_episodes();
                assert_eq!(e.contains(&format!(" {lost} of those are lost")), lost > 0);
                if lost > 0 {
                    // the numbers of the held take are for episode 2
                    lost_some += 1;
                    w.discard_buffered();
                    film(&mut w);
                }
                w.save_episode("new").unwrap();
            }
        }
        let n = w.total_episodes();
        die(w);
        let power = base.join(format!("{at:03}-power"));
        disk.borrow().restore(&power);
        for dir in [&root, &power] {
            check_reads(dir, n..=n, what);
            let r = DatasetReader::open(dir).unwrap();
            assert_eq!(r.info().total_episodes as usize, n, "{what}");
        }
    }
    hook::clear();
    assert!(lost_some > 0);
}

/// While an edit is at work nothing else gets at the dataset, not even the
/// tags, which it has already read.
#[test]
fn nothing_gets_between_an_edit_and_its_swap() {
    let base = tmpdir("between");
    let root = base.join("set");
    let mut w = DatasetWriter::create(&root, spec()).unwrap();
    for _ in 0..3 {
        record(&mut w);
    }
    w.finalize().unwrap();
    let tags = BTreeMap::from([(1, vec!["good".to_string()])]);
    let tried = Rc::new(Cell::new(0));
    let (n, at, new) = (tried.clone(), root.clone(), tags.clone());
    hook::seen(move |event| {
        // (between the two renames there is no folder of that name)
        if !at.exists() {
            return;
        }
        n.set(n.get() + 1);
        let refused = [
            DatasetWriter::append(&at, spec()).err(),
            DatasetWriter::create(&at, spec()).err(),
            crate::edit::delete_episodes(&at, &[0]).err(),
            crate::edit::split_episode(&at, 0, 1).err(),
            crate::edit::merge_episodes(&at, 0, 1).err(),
        ];
        for e in refused {
            assert!(matches!(e, Some(Error::Busy(_))), "{event:?}: {e:?}");
        }
        if at.with_file_name("set.caliper-edit-tmp").exists() {
            let e = crate::edit::write_tags(&at, &new).unwrap_err();
            assert!(matches!(e, Error::Busy(_)), "{event:?}: {e}");
        }
    });
    crate::edit::delete_episodes(&root, &[2]).unwrap();
    hook::clear();
    assert!(tried.get() > 20);
    crate::edit::write_tags(&root, &tags).unwrap();
    // A recorder is no edit: takes are tagged while it goes on.
    let w = DatasetWriter::append(&root, spec()).unwrap();
    crate::edit::write_tags(&root, &BTreeMap::new()).unwrap();
    crate::edit::write_tags(&root, &tags).unwrap();
    assert_eq!(crate::edit::read_tags(&root).unwrap(), tags);
    let e = crate::edit::delete_episodes(&root, &[0]).unwrap_err();
    assert!(matches!(e, Error::Busy(_)), "{e}");
    drop(w);
    crate::edit::delete_episodes(&root, &[1]).unwrap();
}

/// An edit swaps a whole folder; a power cut at any moment leaves the dataset
/// complete, before or after the edit, under its own name or the one the
/// documentation says to look under.
#[test]
fn an_edit_never_leaves_only_half_a_dataset() {
    let base = tmpdir("edit");
    let shelf = base.join("shelf");
    let root = fs::canonicalize({
        let root = shelf.join("set");
        let mut w = DatasetWriter::create(&root, spec()).unwrap();
        for _ in 0..3 {
            record(&mut w);
        }
        w.finalize().unwrap()
    })
    .unwrap();
    let shelf = root.parent().unwrap().to_path_buf();
    let disk = Rc::new(RefCell::new(Disk::new(&shelf)));
    let seen = Rc::new(RefCell::new(BTreeMap::<&str, usize>::new()));
    let (d, s, out) = (disk.clone(), seen.clone(), base.join("cuts"));
    let n = Cell::new(0);
    hook::seen(move |event| {
        d.borrow_mut().see(event);
        let dir = out.join(format!("{:03}", n.replace(n.get() + 1)));
        d.borrow().restore(&dir);
        let what = format!("power cut after {event:?}");
        let (name, old) = (dir.join("set"), dir.join("set.caliper-edit-old"));
        let (at, episodes, found) = if name.exists() {
            let n = DatasetReader::open(&name)
                .unwrap_or_else(|e| panic!("{what}: {e}"))
                .total_episodes();
            (name, n, if n == 3 { "before" } else { "after" })
        } else {
            assert!(old.exists(), "{what}: the dataset is gone");
            (old, 3, "set aside")
        };
        check_reads(&at, episodes..=episodes, &what);
        *s.borrow_mut().entry(found).or_default() += 1;
    });
    // the last episode: the others keep the numbers `check_reads` goes by
    crate::edit::delete_episodes(&root, &[2]).unwrap();
    hook::clear();
    check_reads(&root, 2..=2, "afterwards");
    let seen = seen.borrow();
    assert!(seen["before"] > 10 && seen["after"] == 1, "{seen:?}");
}
