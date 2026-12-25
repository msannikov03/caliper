//! Delete, split and merge on datasets with cameras stored as video: only the
//! spans in `meta/episodes` move, no mp4 is written. The files here are plain
//! text; `lerobot_opens.rs` does the same with real ones and decodes them.

use arrow::array::{
    Array, ArrayRef, AsArray, Float64Builder, Int64Array, Int64Builder, ListBuilder, UInt32Array,
};
use arrow::datatypes::{DataType, Float64Type};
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

/// What stats.json says of a camera: count, mean, min, max (of one channel,
/// to nine digits).
fn pixels(root: &Path, cam: &str) -> (u64, f64, f64, f64) {
    let stats = json_of(root.join("meta/stats.json"));
    let of = |key: &str| {
        let v = stats[cam][key][0][0][0].as_f64().unwrap();
        (v * 1e9).round() / 1e9
    };
    let count = stats[cam]["count"][0].as_u64().unwrap();
    (count, of("mean"), of("min"), of("max"))
}

/// The (only) table of episodes, with some of its columns made anew and others
/// added.
fn change_table(
    root: &Path,
    change: impl Fn(&str, &ArrayRef) -> Option<ArrayRef>,
    add: Vec<(String, ArrayRef)>,
) {
    let table = root.join("meta/episodes/chunk-000/file-000.parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&table).unwrap()).unwrap();
    let rows = builder.build().unwrap().next().unwrap().unwrap();
    let schema = rows.schema();
    let columns = schema.fields().iter().zip(rows.columns()).map(|(f, c)| {
        let c = change(f.name(), c).unwrap_or_else(|| c.clone());
        (f.name().clone(), c)
    });
    let rows = RecordBatch::try_from_iter(columns.chain(add)).unwrap();
    let mut w = ArrowWriter::try_new(File::create(&table).unwrap(), rows.schema(), None).unwrap();
    w.write(&rows).unwrap();
    w.close().unwrap();
}

/// The per-episode numbers `stats/{cam}/{stat}` in `meta/episodes`, one each.
fn per_episode(root: &Path, cam: &str, stat: &str) -> Vec<f64> {
    let table = root.join("meta/episodes/chunk-000/file-000.parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(table).unwrap()).unwrap();
    let rows = builder.build().unwrap().next().unwrap().unwrap();
    let column = rows.column_by_name(&format!("stats/{cam}/{stat}")).unwrap();
    (0..rows.num_rows())
        .map(|row| {
            let (mut cell, mut at) = (column.clone(), row);
            while let Some(list) = cell.clone().as_list_opt::<i32>() {
                (cell, at) = (list.value(at), 0);
            }
            let numbers = arrow::compute::cast(&cell, &DataType::Float64).unwrap();
            let v = numbers.as_primitive::<Float64Type>().value(0);
            (v * 1e9).round() / 1e9
        })
        .collect()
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
    // Stats, those of the pixels too, are of what is left.
    let after = json_of(root.join("meta/stats.json"));
    assert_eq!(stats[LEFT]["count"], json!([4]));
    assert_eq!(pixels(&root, LEFT), (2, 0.25, 0.1, 0.4));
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
    let success: ArrayRef = Arc::new(Int64Array::from(vec![7, 8, 9]));
    change_table(
        &root,
        |_, _| None,
        vec![("episode_success".into(), success)],
    );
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
    assert_eq!(per_episode(&root, LEFT, "mean"), [0.1, 0.3]);
}

/// What a killed or failed save left may be the only copy of a take. The new
/// folder shares its files with the old one, so writing over one in there
/// would destroy it in both, even if the edit then fails.
#[test]
fn an_edit_writes_over_no_leftover() {
    for fails in [true, false] {
        let root = dataset(&format!("leftover_{fails}"), &[(5, 0), (4, 1), (3, 2)]);
        let data = root.join("data/chunk-000");
        // where the edit's own first files would go
        let half = data.join("file-000.parquet.partial");
        fs::write(&half, "a take").unwrap();
        // two frames files that nothing points at, one set aside before
        let stray = fs::read(data.join("file-000.parquet")).unwrap();
        fs::write(data.join("file-008.parquet"), &stray).unwrap();
        fs::write(data.join("file-008.parquet.orphan"), "another take").unwrap();
        fs::write(data.join("file-008.parquet.orphan-2"), "a third").unwrap();
        // the same files by another name, to look at after the old folder went
        let kept = tmpdir(&format!("leftover_{fails}_kept"));
        fs::create_dir(&kept).unwrap();
        let linked = fs::hard_link(&half, kept.join("half")).is_ok()
            && fs::hard_link(data.join("file-008.parquet.orphan"), kept.join("orphan")).is_ok();
        if fails {
            // a task number that is in no table is found once the build is on
            let path = root.join("meta/tasks.parquet");
            let builder =
                ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap()).unwrap();
            let rows = builder.build().unwrap().next().unwrap().unwrap();
            let mut w =
                ArrowWriter::try_new(File::create(&path).unwrap(), rows.schema(), None).unwrap();
            w.write(&rows.slice(0, 2)).unwrap();
            w.close().unwrap();
        }
        let before = contents(&root);
        let result = delete_episodes(&root, &[1]);
        assert_eq!(result.is_err(), fails, "{result:?}");
        let text = |p: PathBuf| fs::read_to_string(p).unwrap();
        assert_eq!(text(half), "a take");
        assert_eq!(text(data.join("file-008.parquet.orphan")), "another take");
        assert_eq!(text(data.join("file-008.parquet.orphan-2")), "a third");
        if linked {
            assert_eq!(text(kept.join("half")), "a take");
            assert_eq!(text(kept.join("orphan")), "another take");
        }
        if fails {
            assert_eq!(contents(&root), before);
        } else {
            assert_eq!(
                fs::read(data.join("file-008.parquet.orphan-3")).unwrap(),
                stray
            );
            assert_eq!(shape(&root), [(0.0, 5), (200.0, 3)]);
        }
    }
}

/// Without a number for every remaining episode, the old ones stay: they are
/// still about most of the pixels, and nothing here can look at them.
#[test]
fn pixel_stats_stay_where_the_episodes_have_none() {
    let root = dataset("nostats", &[(5, 0), (4, 1), (3, 2)]);
    // the left camera's last episode has no mean, the right one's first
    let change = |name: &str, column: &ArrayRef| {
        let row = match name.strip_suffix("/mean")?.strip_prefix("stats/")? {
            LEFT => 2,
            RIGHT => 0,
            _ => return None,
        };
        let pick: UInt32Array = (0..3).map(|i| (i != row).then_some(i)).collect();
        Some(arrow::compute::take(column, &pick, None).unwrap())
    };
    change_table(&root, change, vec![]);
    delete_episodes(&root, &[0]).unwrap();
    assert_eq!(pixels(&root, LEFT), (3, 0.2, 0.1, 0.3), "as before");
    assert_eq!(pixels(&root, RIGHT), (2, 0.25, 0.2, 0.3), "of the two left");
}

/// Datasets by newer LeRobot versions have quantiles as well.
#[test]
fn pixel_quantiles_are_of_what_is_left_too() {
    let root = dataset("quantiles", &[(5, 0), (4, 1), (3, 2)]);
    let level = |v: f64| json!([[[v]], [[v]], [[v]]]);
    let path = root.join("meta/stats.json");
    let mut stats = json_of(path.clone());
    for cam in [LEFT, RIGHT] {
        stats[cam]["q10"] = level(0.01);
        stats[cam]["q90"] = level(0.99);
    }
    fs::write(&path, stats.to_string()).unwrap();
    // (the right camera's are not in the table)
    let column = |values: [f64; 3]| {
        let mut cells = ListBuilder::new(Float64Builder::new());
        for v in values {
            cells.append_value([Some(v); 3]);
        }
        Arc::new(cells.finish()) as ArrayRef
    };
    let add = vec![
        (format!("stats/{LEFT}/q10"), column([0.01, 0.2, 0.3])),
        (format!("stats/{LEFT}/q90"), column([0.99, 0.5, 0.4])),
    ];
    change_table(&root, |_, _| None, add);
    delete_episodes(&root, &[0]).unwrap();
    let after = json_of(path);
    assert_eq!(after[LEFT]["q10"], level(0.2));
    assert_eq!(after[LEFT]["q90"], level(0.5));
    assert_eq!(after[RIGHT]["q10"], level(0.01), "not known: as before");
    assert_eq!(per_episode(&root, LEFT, "q10"), [0.2, 0.3]);
}

/// The count of a split episode's pixels is shared out between the halves, so
/// that deleting one takes away its share only.
#[test]
fn pixel_stats_follow_a_split() {
    let root = dataset("splitstats", &[(8, 0), (4, 1)]);
    let stats = json_of(root.join("meta/stats.json"));
    // as many as frames, like a recorder counts them
    let change = |name: &str, _: &ArrayRef| {
        (*name == format!("stats/{LEFT}/count")).then(|| {
            let mut counts = ListBuilder::new(Int64Builder::new());
            counts.append_value([Some(8)]);
            counts.append_value([Some(4)]);
            Arc::new(counts.finish()) as ArrayRef
        })
    };
    change_table(&root, change, vec![]);

    split_episode(&root, 0, 3).unwrap();
    assert_eq!(per_episode(&root, LEFT, "count"), [3.0, 5.0, 4.0]);
    assert_eq!(per_episode(&root, LEFT, "mean"), [0.1, 0.1, 0.2]);
    let now = json_of(root.join("meta/stats.json"));
    assert_eq!(now[LEFT], stats[LEFT], "the same pixels as before");
    merge_episodes(&root, 0, 1).unwrap();
    assert_eq!(per_episode(&root, LEFT, "count"), [8.0, 4.0]);
    split_episode(&root, 0, 4).unwrap();
    delete_episodes(&root, &[0]).unwrap();
    assert_eq!(per_episode(&root, LEFT, "count"), [4.0, 4.0]);
    assert_eq!(pixels(&root, LEFT), (8, 0.15, 0.1, 0.2));
}

/// LeRobot refuses a video frame more than 0.1 ms from the time in the table.
/// The table holds f32, which 17 minutes in is good to 0.06 ms: one rounding
/// fits, two do not.
#[test]
fn a_long_recording_split_and_merged_again_keeps_its_times() {
    const CUT: usize = 30_728;
    let root = dataset("long", &[(CUT + 200, 0)]);
    let times = |episode: usize| {
        DatasetReader::open(&root)
            .unwrap()
            .read_episode(episode)
            .unwrap()
            .timestamps
    };
    let regular = |times: &[f64]| {
        for (i, t) in times.iter().enumerate() {
            assert_eq!(*t, f64::from(secs(i) as f32), "frame {i}");
        }
    };
    let before = times(0);
    regular(&before);
    split_episode(&root, 0, CUT).unwrap();
    regular(&times(0));
    regular(&times(1));
    merge_episodes(&root, 0, 1).unwrap();
    assert_eq!(times(0), before);
    // and the other way: the rest of a long one starts at zero
    split_episode(&root, 0, 100).unwrap();
    regular(&times(1));
}

/// Times that are not `frame / fps` are somebody's measurement: they keep
/// their distances.
#[test]
fn irregular_times_are_shifted_not_replaced() {
    let dir = tmpdir("irregular");
    let spec = DatasetSpec::new(FPS, "bot", vec![FeatureSpec::vector("x", 1, None)]);
    let mut w = DatasetWriter::create(&dir, spec).unwrap();
    let measured = [0.0, 0.03, 0.07, 0.1, 0.15];
    for t in measured {
        w.add_frame_at(&[("x", &[t])], t).unwrap();
    }
    w.save_episode("a").unwrap();
    let root = w.finalize().unwrap();
    let close = |episode: usize, want: &[f64]| {
        let r = DatasetReader::open(&root).unwrap();
        let got = r.read_episode(episode).unwrap().timestamps;
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}, not {want:?}");
        }
    };
    split_episode(&root, 0, 2).unwrap();
    close(0, &[0.0, 0.03]);
    close(1, &[0.0, 0.03, 0.08]);
    merge_episodes(&root, 0, 1).unwrap();
    let next = 0.03 + secs(1);
    close(0, &[0.0, 0.03, next, next + 0.03, next + 0.08]);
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
