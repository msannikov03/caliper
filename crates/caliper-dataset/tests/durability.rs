//! Crash safety of the v3.0 writer (`set_commit_every_episode`).
//!
//! A kill is simulated with `std::mem::forget` and a copy of the folder: the
//! writer's `Drop` auto-finalizes, so merely dropping it would hide exactly the
//! failure these tests are about, and a writer that is never dropped keeps the
//! dataset it was opened on.

use caliper_dataset::{
    DEFAULT_VIDEO_PATH, DatasetReader, DatasetSpec, DatasetWriter, Error, FeatureSpec,
    FeatureStats, format_video_path,
};
use std::fs;
use std::path::{Path, PathBuf};

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("caliper_dataset_dur_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn spec() -> DatasetSpec {
    DatasetSpec::new(
        30,
        "bot",
        vec![
            FeatureSpec::vector("observation.state", 2, None),
            FeatureSpec::vector("action", 2, None),
        ],
    )
}

/// `n` frames whose first state value is `base + i`, so episodes are told apart.
fn add(w: &mut DatasetWriter, n: usize, base: f64) {
    for i in 0..n {
        let s = [base + i as f64, 0.5];
        w.add_frame(&[("observation.state", &s), ("action", &s)])
            .unwrap();
    }
}

fn files_under(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files_under(&p, out);
        } else {
            out.push(p);
        }
    }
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

/// What `w` leaves of `dir` when it is killed now.
fn killed(w: DatasetWriter, dir: &Path) -> PathBuf {
    std::mem::forget(w);
    let left = dir.with_extension("killed");
    let _ = fs::remove_dir_all(&left);
    copy_tree(dir, &left);
    left
}

/// Every episode the reader lists must also read back in full.
fn assert_consistent(root: &Path) -> usize {
    let r = DatasetReader::open(root).unwrap();
    for (i, ep) in r.episodes().iter().enumerate() {
        let d = r.read_episode(i).unwrap();
        assert_eq!(d.len() as u64, ep.length, "{}: episode {i}", root.display());
    }
    r.total_episodes()
}

#[test]
fn a_killed_recorder_keeps_every_saved_episode() {
    let dir = tmpdir("kill");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    w.set_commit_every_episode(true);
    add(&mut w, 5, 0.0);
    w.save_episode("a").unwrap();
    add(&mut w, 7, 100.0);
    w.save_episode("b").unwrap();
    add(&mut w, 3, 200.0); // the take in progress when the process dies
    let dir = killed(w, &dir);

    let r = DatasetReader::open(&dir).unwrap();
    assert_eq!(r.total_episodes(), 2);
    assert_eq!(r.info().total_frames, 12);
    let e1 = r.read_episode(1).unwrap();
    assert_eq!(e1.len(), 7);
    assert_eq!(e1.tasks, vec!["b".to_string()]);
    assert_eq!(e1.features["observation.state"][0][0], 100.0);
    // One sealed data file per committed episode, nothing half-written.
    let mut files = Vec::new();
    files_under(&dir, &mut files);
    assert!(
        files
            .iter()
            .all(|p| p.extension().is_some_and(|x| x != "partial")),
        "{files:?}"
    );
    assert!(dir.join("data/chunk-000/file-001.parquet").is_file());
    // And the folder is never written over.
    let err = DatasetWriter::create(&dir, spec()).err().expect("refused");
    assert!(err.to_string().contains("refusing to overwrite"), "{err}");
}

#[test]
fn without_commit_a_crashed_folder_is_still_refused() {
    let dir = tmpdir("nocommit");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    add(&mut w, 5, 0.0);
    w.save_episode("a").unwrap();
    let dir = killed(w, &dir);
    // Default (packed) mode only writes meta/ at finalize: nothing to read,
    // but the data file on disk must not be overwritten by a new recording.
    assert!(DatasetReader::open(&dir).is_err());
    let err = DatasetWriter::create(&dir, spec()).err().expect("refused");
    assert!(err.to_string().contains("already holds files"), "{err}");
}

#[test]
fn an_empty_or_video_only_folder_is_accepted() {
    let dir = tmpdir("empty");
    fs::create_dir_all(dir.join("meta")).unwrap();
    fs::create_dir_all(dir.join("data/chunk-000")).unwrap();
    // A video recorder may set up its mp4s before the writer exists.
    fs::create_dir_all(dir.join("videos/cam")).unwrap();
    fs::write(dir.join("videos/cam/x.mp4"), b"x").unwrap();
    let w = DatasetWriter::create(&dir, spec()).unwrap();
    std::mem::forget(w);
}

#[test]
fn finalize_after_commits_keeps_one_file_per_episode() {
    let dir = tmpdir("final");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    w.set_commit_every_episode(true);
    for ep in 0..3 {
        add(&mut w, 4 + ep, 10.0 * ep as f64);
        w.save_episode(&format!("t{ep}")).unwrap();
    }
    let root = w.finalize().unwrap();
    let r = DatasetReader::open(&root).unwrap();
    assert_eq!(r.total_episodes(), 3);
    for (i, ep) in r.episodes().iter().enumerate() {
        assert_eq!((ep.data_chunk_index, ep.data_file_index), (0, i as u64));
        assert_eq!(ep.dataset_from_index, [0, 4, 9][i]);
    }
    assert_eq!(assert_consistent(&root), 3);
}

/// A kill can land between any two renames of a commit. Rebuild each such
/// on-disk state (meta files from commit E or E+1, data file E+1 sealed or
/// not) and check the reader sees a consistent E or E+1 episodes.
#[test]
fn every_kill_point_inside_a_commit_reads_consistently() {
    let dir = tmpdir("points");
    let old_meta = tmpdir("points_oldmeta");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    w.set_commit_every_episode(true);
    add(&mut w, 5, 0.0);
    w.save_episode("a").unwrap();
    add(&mut w, 6, 100.0);
    w.save_episode("b").unwrap();
    copy_tree(&dir.join("meta"), &old_meta); // commit E = 2
    add(&mut w, 7, 200.0);
    w.save_episode("c").unwrap(); // commit E+1 = 3, with a NEW task
    std::mem::forget(w);

    // write order: data seal -> tasks -> episodes -> stats -> info
    let meta_files = [
        "tasks.parquet",
        "episodes/chunk-000/file-000.parquet",
        "stats.json",
        "info.json",
    ];
    for new_count in 0..=meta_files.len() {
        let state = tmpdir(&format!("points_state{new_count}"));
        copy_tree(&dir, &state);
        for f in &meta_files[new_count..] {
            fs::copy(old_meta.join(f), state.join("meta").join(f)).unwrap();
        }
        let n = assert_consistent(&state);
        assert!(n == 2 || n == 3, "state {new_count}: {n} episodes");
        if new_count < 2 {
            assert_eq!(n, 2, "episodes table not yet renamed: still commit E");
        }
    }
}

#[test]
fn timestamps_must_strictly_increase_within_an_episode() {
    let dir = tmpdir("ts");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    let s = [0.0, 0.0];
    let v = [("observation.state", &s[..]), ("action", &s[..])];
    w.add_frame_at(&v, 0.0).unwrap();
    w.add_frame_at(&v, 0.1).unwrap();
    assert!(w.add_frame_at(&v, 0.1).is_err(), "repeated");
    assert!(w.add_frame_at(&v, 0.05).is_err(), "backwards");
    assert!(
        w.add_frame_at(&v, 0.1 + 1e-12).is_err(),
        "equal once stored as f32"
    );
    w.add_frame_at(&v, 0.2).unwrap();
    w.save_episode("a").unwrap();
    w.add_frame_at(&v, 0.0).unwrap(); // a new episode starts over
    w.discard_buffered();
    w.add_frame_at(&v, 0.0).unwrap(); // so does a discarded take
    w.save_episode("b").unwrap();
    let r = DatasetReader::open(w.finalize().unwrap()).unwrap();
    assert_eq!(r.read_episode(0).unwrap().len(), 3);
}

#[test]
fn video_datasets_commit_before_their_stats_exist() {
    const KEY: &str = "observation.images.cam";
    let dir = tmpdir("video");
    let spec = DatasetSpec::new(
        30,
        "cam_bot",
        vec![
            FeatureSpec::vector("observation.state", 2, None),
            FeatureSpec::video(KEY, 64, 48, 3, "av1", "yuv420p"),
        ],
    );
    let mut w = DatasetWriter::create(&dir, spec).unwrap();
    w.set_commit_every_episode(true);
    for ep in 0..2u64 {
        for i in 0..5 {
            let s = [i as f64, 0.0];
            w.add_frame(&[("observation.state", &s)]).unwrap();
        }
        let rel = format_video_path(DEFAULT_VIDEO_PATH, KEY, 0, ep).unwrap();
        fs::create_dir_all(dir.join(&rel).parent().unwrap()).unwrap();
        fs::write(dir.join(&rel), b"not really an mp4").unwrap();
        w.register_episode_video(KEY, 0, ep, 0.0, 5.0 / 30.0)
            .unwrap();
        // No set_video_stats yet: the per-episode commit must not demand it.
        w.save_episode("look").unwrap();
        assert_eq!(assert_consistent(&dir), ep as usize + 1);
    }
    w.set_video_stats(
        KEY,
        FeatureStats {
            min: vec![0.0; 3],
            max: vec![1.0; 3],
            mean: vec![0.5; 3],
            std: vec![0.2; 3],
            count: vec![10],
        },
    )
    .unwrap();
    let root = w.finalize().unwrap();
    let stats: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("meta/stats.json")).unwrap()).unwrap();
    assert!(stats.get(KEY).is_some(), "video stats land at finalize");
}

/// A directory squatting on a data file's path makes its seal (the rename into
/// place) fail — the stand-in for a full disk or an I/O error.
fn block_data_file(dir: &Path, file: usize) -> PathBuf {
    let blocker = dir.join(format!("data/chunk-000/file-{file:03}.parquet"));
    fs::create_dir_all(blocker.join("x")).unwrap();
    blocker
}

/// (Every single operation of a commit is failed in `src/writer/crash_tests.rs`;
/// these two are what a caller sees of it.)
#[test]
fn an_episode_that_could_not_be_saved_is_held() {
    let dir = tmpdir("held");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    w.set_commit_every_episode(true);
    add(&mut w, 5, 0.0);
    w.save_episode("a").unwrap();
    // A file where the task table is staged is as good as a full disk.
    let blocker = dir.join("meta/tasks.parquet.partial");
    fs::create_dir(&blocker).unwrap();
    add(&mut w, 6, 100.0);
    let err = w.save_episode("b").unwrap_err();
    assert!(matches!(err, Error::State(_)), "{err}");
    let err = err.to_string();
    assert!(
        err.contains("episode 1 was not saved") && err.contains("still held"),
        "{err}"
    );
    assert_eq!((w.total_episodes(), w.buffered_frames()), (1, 6));
    assert_eq!(assert_consistent(&dir), 1);
    // What it had written stays; the next try goes to a file of its own.
    fs::remove_dir(&blocker).unwrap();
    w.save_episode("b").unwrap();
    assert_eq!((w.total_episodes(), w.buffered_frames()), (2, 0));
    w.finalize().unwrap();
    assert_eq!(assert_consistent(&dir), 2);
    let data = dir.join("data/chunk-000");
    assert!(data.join("file-001.parquet.partial").is_file());
    assert!(!data.join("file-001.parquet").exists());
    assert!(data.join("file-002.parquet").is_file());
}

#[test]
fn an_episode_that_is_in_but_not_counted_yet_is_published_later() {
    let dir = tmpdir("uncounted");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    w.set_commit_every_episode(true);
    add(&mut w, 5, 0.0);
    w.save_episode("a").unwrap();
    w.publish().unwrap(); // nothing to do
    let stats = dir.join("meta/stats.json");
    let away = dir.with_extension("stats");
    fs::rename(&stats, &away).unwrap();
    fs::create_dir(&stats).unwrap();
    add(&mut w, 6, 100.0);
    let err = w.save_episode("b").unwrap_err();
    assert!(matches!(err, Error::Unpublished(_)), "{err}");
    assert_eq!((w.total_episodes(), w.buffered_frames()), (2, 0));
    let r = DatasetReader::open(&dir).unwrap();
    assert_eq!((r.total_episodes(), r.info().total_episodes), (2, 1));
    assert!(matches!(w.publish(), Err(Error::Unpublished(_))));
    // finalize says the same, and append can finish it
    let left = killed(w, &dir);
    assert!(DatasetWriter::append(&left, spec()).is_err());
    fs::remove_dir(left.join("meta/stats.json")).unwrap();
    let w = DatasetWriter::append(&left, spec()).unwrap();
    assert_eq!(w.total_episodes(), 2);
    let r = DatasetReader::open(&left).unwrap();
    assert_eq!((r.info().total_episodes, r.info().total_frames), (2, 11));
}

#[test]
fn a_failed_seal_at_finalize_keeps_the_episodes_already_sealed() {
    // packed mode (no per-episode commit): one open file holds both episodes
    let dir = tmpdir("sealfin");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    add(&mut w, 5, 0.0);
    w.save_episode("a").unwrap();
    add(&mut w, 6, 100.0);
    w.save_episode("b").unwrap();
    block_data_file(&dir, 0);
    let err = w.finalize().unwrap_err().to_string();
    assert!(err.contains("2 episode(s) from 0 on were lost"), "{err}");
    assert_eq!(assert_consistent(&dir), 0);
}

/// Not a simulation: a recorder in a process of its own, killed with SIGKILL
/// at moments that fall anywhere in its commits, then resumed and killed
/// again, over and over in one dataset.
#[cfg(unix)]
#[test]
fn a_recorder_killed_again_and_again_loses_nothing() {
    const ROOT: &str = "CALIPER_TEST_RECORD_INTO";
    if let Some(root) = std::env::var_os(ROOT) {
        // the child: record until killed, saying what is saved
        let root = PathBuf::from(root);
        let mut w = if root.join("meta/info.json").exists() {
            DatasetWriter::append(&root, spec()).unwrap()
        } else {
            DatasetWriter::create(&root, spec()).unwrap()
        };
        w.set_commit_every_episode(true);
        loop {
            let n = w.total_episodes();
            add(&mut w, 4, 100.0 * n as f64);
            w.save_episode("t").unwrap();
            let note = root.with_extension("note");
            fs::write(&note, (n + 1).to_string()).unwrap();
            fs::rename(note, root.with_extension("saved")).unwrap();
        }
    }

    let dir = tmpdir("sigkill");
    let saved_file = dir.with_extension("saved");
    fs::write(&saved_file, "0").unwrap();
    let saved = || -> usize { fs::read_to_string(&saved_file).unwrap().parse().unwrap() };
    let mut least = 0;
    for round in 0..12u64 {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "a_recorder_killed_again_and_again_loses_nothing"])
            .env(ROOT, &dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        while saved() <= least && start.elapsed().as_secs() < 60 {
            assert!(child.try_wait().unwrap().is_none(), "round {round}: died");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // It has the dataset, from another process, for as long as it lives.
        assert!(matches!(
            DatasetWriter::append(&dir, spec()),
            Err(Error::Busy(_))
        ));
        std::thread::sleep(std::time::Duration::from_micros(round * 3_700));
        child.kill().unwrap();
        child.wait().unwrap();

        let n = assert_consistent(&dir);
        // Killed between the commit and the note, the dataset has one more.
        let told = saved();
        assert!(told > least, "round {round}: nothing was recorded");
        assert!(n == told || n == told + 1, "round {round}: {n}, not {told}");
        let r = DatasetReader::open(&dir).unwrap();
        for i in 0..n {
            let d = r.read_episode(i).unwrap();
            assert_eq!(d.features["observation.state"][0][0], 100.0 * i as f32);
        }
        least = n;
    }
}
