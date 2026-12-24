//! Delete, split and merge on datasets with cameras stored as video: only the
//! spans in `meta/episodes` move, no mp4 is written. The files here are plain
//! text; `lerobot_opens.rs` does the same with real ones and decodes them.

use arrow::array::{Array, ArrayRef, AsArray, Float64Array, Int64Array};
use arrow::datatypes::Float64Type;
use arrow::record_batch::RecordBatch;
use caliper_dataset::edit::{
    delete_episodes, merge_episodes, read_tags, split_episode, write_tags,
};
use caliper_dataset::{
    DatasetReader, DatasetSpec, DatasetWriter, FeatureSpec, FeatureStats, VideoSpan,
};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const LEFT: &str = "observation.images.left";
const RIGHT: &str = "observation.images.right";
const FPS: u32 = 30;

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("caliper_vedit_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn mp4(root: &Path, cam: &str, file: u64) -> PathBuf {
    root.join(format!("videos/{cam}/chunk-000/file-{file:03}.mp4"))
}

fn secs(frames: usize) -> f64 {
    frames as f64 / f64::from(FPS)
}

fn grey(level: f64) -> FeatureStats {
    FeatureStats::compute(&[vec![level; 3]], 3)
}

/// Episodes of the given lengths. `layout` says, per episode, the mp4 number
/// for the left camera; the right one always has a file per episode. Episodes
/// that share a file lie end to end in it.
fn dataset(tag: &str, episodes: &[(usize, u64)]) -> PathBuf {
    let dir = tmpdir(tag);
    let camera = |name| FeatureSpec::video(name, 48, 64, 3, "h264", "yuv420p");
    let spec = DatasetSpec::new(
        FPS,
        "bot",
        vec![
            FeatureSpec::vector("observation.state", 1, None),
            camera(LEFT),
            camera(RIGHT),
        ],
    );
    let mut w = DatasetWriter::create(&dir, spec).unwrap();
    let mut end = BTreeMap::new();
    for (i, &(len, left)) in episodes.iter().enumerate() {
        for f in 0..len {
            w.add_frame(&[("observation.state", &[(100 * i + f) as f64])])
                .unwrap();
        }
        for (cam, file, from) in [
            (LEFT, left, *end.get(&left).unwrap_or(&0)),
            (RIGHT, i as u64, 0),
        ] {
            let path = mp4(&dir, cam, file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, format!("{cam} {file}")).unwrap();
            w.register_episode_video(cam, 0, file, secs(from), secs(from + len))
                .unwrap();
            w.set_episode_video_stats(cam, grey(0.1 * (i + 1) as f64))
                .unwrap();
        }
        *end.entry(left).or_insert(0) += len;
        w.save_episode(&format!("task {i}")).unwrap();
    }
    w.finalize().unwrap()
}

fn span(file: u64, from: usize, to: usize) -> VideoSpan {
    VideoSpan {
        chunk_index: 0,
        file_index: file,
        from_timestamp: secs(from),
        to_timestamp: secs(to),
    }
}

fn assert_spans(root: &Path, cam: &str, want: &[VideoSpan]) {
    let r = DatasetReader::open(root).unwrap();
    assert_eq!(r.total_episodes(), want.len());
    for (i, (e, w)) in r.episodes().iter().zip(want).enumerate() {
        let got = e.videos[cam];
        assert_eq!(
            (got.chunk_index, got.file_index),
            (w.chunk_index, w.file_index),
            "{cam} {i}"
        );
        assert!(
            (got.from_timestamp - w.from_timestamp).abs() < 1e-12
                && (got.to_timestamp - w.to_timestamp).abs() < 1e-12,
            "{cam} episode {i}: {got:?}, not {w:?}"
        );
    }
}

/// First state value and length of each episode.
fn shape(root: &Path) -> Vec<(f32, usize)> {
    let r = DatasetReader::open(root).unwrap();
    (0..r.total_episodes())
        .map(|i| {
            let d = r.read_episode(i).unwrap();
            (d.features["observation.state"][0][0], d.len())
        })
        .collect()
}

fn json_of(path: PathBuf) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn contents(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for e in fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else if !p.file_name().unwrap().to_str().unwrap().starts_with("._") {
                // (those are macOS's own, on filesystems without attributes)
                out.insert(p.clone(), fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, &mut out);
    out
}

/// The identity of a file on its filesystem, to tell a hard link from a copy.
#[cfg(unix)]
fn inode(path: &Path) -> u64 {
    std::os::unix::fs::MetadataExt::ino(&fs::metadata(path).unwrap())
}

#[test]
fn delete_keeps_the_spans_and_shared_files_of_the_others() {
    // left: episodes 0 and 1 in file 0, 2 and 3 in files of their own
    let root = dataset("delete", &[(5, 0), (4, 0), (6, 1), (3, 2)]);
    write_tags(&root, &BTreeMap::from([(3, vec!["good".to_string()])])).unwrap();
    let stats = json_of(root.join("meta/stats.json"));
    #[cfg(unix)]
    let before = inode(&mp4(&root, LEFT, 0));

    delete_episodes(&root, &[1, 2]).unwrap();

    assert_eq!(shape(&root), [(0.0, 5), (300.0, 3)]);
    assert_spans(&root, LEFT, &[span(0, 0, 5), span(2, 0, 3)]);
    assert_spans(&root, RIGHT, &[span(0, 0, 5), span(3, 0, 3)]);
    // Left file 0 still serves episode 0; what only the deleted ones used is
    // gone, and the numbers of the others have not moved.
    let there = |cam, file| mp4(&root, cam, file).exists();
    assert_eq!([0, 1, 2].map(|f| there(LEFT, f)), [true, false, true]);
    assert_eq!(
        [0, 1, 2, 3].map(|f| there(RIGHT, f)),
        [true, false, false, true]
    );
    assert_eq!(
        fs::read_to_string(mp4(&root, RIGHT, 3)).unwrap(),
        format!("{RIGHT} 3")
    );
    #[cfg(unix)]
    if fs::hard_link(root.join("meta/info.json"), root.join("link")).is_ok() {
        assert_eq!(inode(&mp4(&root, LEFT, 0)), before, "copied, not linked");
    }
    assert_eq!(read_tags(&root).unwrap()[&1], ["good"]);
    // Pixel stats stay as they were, frame stats are of what is left.
    let after = json_of(root.join("meta/stats.json"));
    assert_eq!(after[LEFT], stats[LEFT]);
    assert_eq!(after["observation.state"]["count"], json!([8]));

    // and it can be recorded into
    let r = DatasetReader::open(&root).unwrap();
    assert_eq!((r.info().total_episodes, r.info().total_frames), (2, 8));
}

#[test]
fn split_cuts_the_span_at_the_frame() {
    let root = dataset("split", &[(5, 0), (7, 0), (4, 1)]);
    let before = contents(&root.join("videos"));
    split_episode(&root, 1, 3).unwrap();
    assert_eq!(shape(&root), [(0.0, 5), (100.0, 3), (103.0, 4), (200.0, 4)]);
    assert_spans(
        &root,
        LEFT,
        &[span(0, 0, 5), span(0, 5, 8), span(0, 8, 12), span(1, 0, 4)],
    );
    assert_spans(
        &root,
        RIGHT,
        &[span(0, 0, 5), span(1, 0, 3), span(1, 3, 7), span(2, 0, 4)],
    );
    assert_eq!(contents(&root.join("videos")), before);
    let r = DatasetReader::open(&root).unwrap();
    let second = r.read_episode(2).unwrap();
    assert_eq!(second.timestamps[0], 0.0);
    // The end is the source's own, to the bit, not one computed again.
    let end = r.episodes()[2].videos[RIGHT].to_timestamp;
    assert_eq!(end.to_bits(), secs(7).to_bits());
}

#[test]
fn merge_joins_spans_that_touch() {
    let root = dataset("merge", &[(5, 0), (7, 0), (4, 1)]);
    split_episode(&root, 1, 3).unwrap();
    merge_episodes(&root, 1, 2).unwrap();
    assert_eq!(shape(&root), [(0.0, 5), (100.0, 7), (200.0, 4)]);
    assert_spans(&root, LEFT, &[span(0, 0, 5), span(0, 5, 12), span(1, 0, 4)]);
    assert_spans(&root, RIGHT, &[span(0, 0, 5), span(1, 0, 7), span(2, 0, 4)]);
}

#[test]
fn a_merge_that_needs_encoding_is_refused_with_the_reason() {
    // Left: one file, touching. Right: a file each.
    let root = dataset("refuse", &[(5, 0), (4, 0)]);
    let before = contents(&root);
    let err = merge_episodes(&root, 0, 1).unwrap_err().to_string();
    for word in [
        RIGHT,
        "different video files",
        "file-000.mp4",
        "file-001.mp4",
    ] {
        assert!(err.contains(word), "no {word:?} in: {err}");
    }
    assert!(!err.contains(LEFT), "{err}");
    assert_eq!(contents(&root), before);

    // Same file, but a deleted episode lay between them.
    let root = dataset("gap", &[(9, 0), (4, 1)]);
    split_episode(&root, 0, 6).unwrap();
    split_episode(&root, 0, 3).unwrap();
    delete_episodes(&root, &[1]).unwrap();
    let before = contents(&root);
    let err = merge_episodes(&root, 0, 1).unwrap_err().to_string();
    assert!(err.contains("ends at 0.1000 s"), "{err}");
    assert!(err.contains("starts at 0.2000 s"), "{err}");
    assert_eq!(contents(&root), before);
}

#[test]
fn a_dataset_without_its_videos_is_refused() {
    let root = dataset("missing", &[(5, 0), (4, 1)]);
    let away = root.with_extension("mp4");
    fs::rename(mp4(&root, LEFT, 1), away).unwrap();
    let before = contents(&root);
    for err in [
        delete_episodes(&root, &[0]).unwrap_err(),
        split_episode(&root, 0, 2).unwrap_err(),
    ] {
        let err = err.to_string();
        assert!(
            err.contains("file-001.mp4") && err.contains("download"),
            "{err}"
        );
    }
    assert_eq!(contents(&root), before);
    assert!(!root.with_extension("caliper-edit-tmp").exists());
}

#[test]
fn what_the_edit_does_not_know_survives_it() {
    let root = dataset("unknown", &[(5, 0), (4, 1), (3, 2)]);
    // files of other tools, and what killed recordings left
    let data = root.join("data/chunk-000");
    fs::write(root.join("README.md"), "hello").unwrap();
    fs::create_dir_all(root.join("meta/takes")).unwrap();
    fs::write(root.join("meta/takes/0.json"), "{}").unwrap();
    fs::write(root.join("meta/info.json.partial"), "stale").unwrap();
    fs::write(data.join("file-007.parquet.partial"), "half").unwrap();
    fs::copy(data.join("file-000.parquet"), data.join("file-008.parquet")).unwrap();
    fs::write(mp4(&root, LEFT, 9), "nobody's").unwrap();
    // keys and columns of other tools
    let info_path = root.join("meta/info.json");
    let mut info = json_of(info_path.clone());
    info["extra"] = json!([1, 2]);
    info["features"][LEFT]["info"]["video.g"] = json!(2);
    fs::write(&info_path, info.to_string()).unwrap();
    let table = root.join("meta/episodes/chunk-000/file-000.parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&table).unwrap()).unwrap();
    let rows = builder.build().unwrap().next().unwrap().unwrap();
    let mut columns: Vec<(String, ArrayRef)> = rows
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .zip(rows.columns().iter().cloned())
        .collect();
    let success: ArrayRef = Arc::new(Int64Array::from(vec![7, 8, 9]));
    columns.push(("episode_success".into(), success));
    let rows = RecordBatch::try_from_iter(columns).unwrap();
    let mut w = ArrowWriter::try_new(File::create(&table).unwrap(), rows.schema(), None).unwrap();
    w.write(&rows).unwrap();
    w.close().unwrap();
    let orphan = fs::read(data.join("file-008.parquet")).unwrap();

    delete_episodes(&root, &[1]).unwrap();

    let text = |p: PathBuf| fs::read_to_string(p).unwrap();
    assert_eq!(text(root.join("README.md")), "hello");
    assert_eq!(text(root.join("meta/takes/0.json")), "{}");
    assert_eq!(text(data.join("file-007.parquet.partial")), "half");
    assert_eq!(text(mp4(&root, LEFT, 9)), "nobody's");
    // LeRobot loads every parquet file there is: not this one any more
    assert!(!data.join("file-008.parquet").exists());
    assert_eq!(
        fs::read(data.join("file-008.parquet.orphan")).unwrap(),
        orphan
    );
    assert!(!root.join("meta/info.json.partial").exists());
    let after = json_of(info_path);
    assert_eq!(after["extra"], json!([1, 2]));
    assert_eq!(after["features"], info["features"]);
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&table).unwrap()).unwrap();
    let rows = builder.build().unwrap().next().unwrap().unwrap();
    let success = rows.column_by_name("episode_success").unwrap();
    assert_eq!(
        success
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[7, 9]
    );
    // the per-episode pixel stats stay with their episodes
    let mean = rows
        .column_by_name(&format!("stats/{LEFT}/mean"))
        .unwrap()
        .clone();
    let first = |row: usize| {
        let mut cell = mean.clone();
        let mut at = row;
        while let Some(list) = cell.clone().as_list_opt::<i32>() {
            cell = list.value(at);
            at = 0;
        }
        let numbers: &Float64Array = cell.as_primitive::<Float64Type>();
        assert!(!numbers.is_empty());
        numbers.value(0)
    };
    assert!((first(0) - 0.1).abs() < 1e-12 && (first(1) - 0.3).abs() < 1e-12);
}

/// A camera LeRobot recorded as depth (one channel) is carried along like any
/// other: nothing here looks inside.
#[test]
fn depth_videos_are_carried_along() {
    let root = dataset("depth", &[(5, 0), (4, 1)]);
    let info_path = root.join("meta/info.json");
    let mut info = json_of(info_path.clone());
    info["features"][LEFT]["shape"] = json!([48, 64, 1]);
    info["features"][LEFT]["info"] = json!({"video.is_depth_map": true});
    fs::write(&info_path, info.to_string()).unwrap();
    delete_episodes(&root, &[0]).unwrap();
    assert_eq!(json_of(info_path)["features"], info["features"]);
    assert_spans(&root, LEFT, &[span(1, 0, 4)]);
}
