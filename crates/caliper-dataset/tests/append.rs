//! `DatasetWriter::append`: going on with a dataset recorded earlier, by this
//! crate or by LeRobot. What a kill leaves behind is covered in
//! `src/writer/crash_tests.rs`; LeRobot's own view in `lerobot_opens.rs`.

use arrow::array::{Array, ArrayRef, AsArray, StringArray};
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use arrow::record_batch::RecordBatch;
use caliper_dataset::edit::delete_episodes;
use caliper_dataset::{
    DatasetReader, DatasetSpec, DatasetWriter, Error, FeatureKind, FeatureSpec, FeatureStats,
};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const CAM: &str = "observation.images.cam";

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("caliper_append_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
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

fn contents(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else if !p.file_name().unwrap().to_str().unwrap().starts_with("._") {
                // (those are macOS's own, on filesystems without attributes)
                let name = p.strip_prefix(root).unwrap().to_str().unwrap().to_string();
                out.insert(name, fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

/// A copy of a dataset made by LeRobot's own code.
fn fixture(name: &str, tag: &str) -> PathBuf {
    let dir = tmpdir(tag);
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures/datasets");
    copy_tree(&src.join(name), &dir);
    dir
}

fn joint_names(n: usize) -> Option<Vec<String>> {
    Some((1..=n).map(|i| format!("j{i}")).collect())
}

/// `ref_v30`: LeRobot's converter, three episodes in one file.
fn converter_spec() -> DatasetSpec {
    DatasetSpec::new(
        50,
        "showcase6",
        vec![
            FeatureSpec::vector("observation.state", 6, joint_names(6)),
            FeatureSpec::vector("action", 6, joint_names(6)),
        ],
    )
}

/// `img_v30`: LeRobot's writer, with pictures and quantiles.
fn image_spec() -> DatasetSpec {
    DatasetSpec::new(
        30,
        "caliper",
        vec![
            FeatureSpec::vector("observation.state", 2, joint_names(2)),
            FeatureSpec::vector("action", 2, joint_names(2)),
            FeatureSpec::image(CAM, 32, 32, 3),
        ],
    )
}

fn video_spec() -> DatasetSpec {
    DatasetSpec::new(
        30,
        "bot",
        vec![
            FeatureSpec::vector("observation.state", 2, joint_names(2)),
            FeatureSpec::video(CAM, 48, 64, 3, "h264", "yuv420p"),
        ],
    )
}

fn grey(level: f64) -> FeatureStats {
    FeatureStats::compute(&[vec![level; 3], vec![level; 3]], 3)
}

fn touch_video(root: &Path, file: u64, text: &str) {
    let dir = root.join(format!("videos/{CAM}/chunk-000"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(format!("file-{file:03}.mp4")), text).unwrap();
}

/// Three frames; the state says which episode it is.
fn record_video(w: &mut DatasetWriter, root: &Path, stats: Option<FeatureStats>) -> (u64, u64) {
    let n = w.total_episodes();
    for i in 0..3 {
        w.add_frame(&[("observation.state", &[(10 * n + i) as f64, 0.0])])
            .unwrap();
    }
    let at = w.next_video_file(CAM).unwrap();
    touch_video(root, at.1, &format!("video of {n}"));
    w.register_episode_video(CAM, at.0, at.1, 0.0, 0.1).unwrap();
    if let Some(stats) = stats {
        w.set_episode_video_stats(CAM, stats).unwrap();
    }
    w.save_episode("pick").unwrap();
    at
}

fn video_dataset(tag: &str, episodes: usize) -> PathBuf {
    let dir = tmpdir(tag);
    let mut w = DatasetWriter::create(&dir, video_spec()).unwrap();
    for _ in 0..episodes {
        record_video(&mut w, &dir, None);
    }
    w.set_video_stats(CAM, grey(0.5)).unwrap();
    w.finalize().unwrap()
}

fn json_of(path: PathBuf) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn edit_info(root: &Path, change: impl FnOnce(&mut Value)) {
    let path = root.join("meta/info.json");
    let mut info = json_of(path.clone());
    change(&mut info);
    fs::write(path, serde_json::to_string_pretty(&info).unwrap()).unwrap();
}

fn read_table(path: &Path) -> RecordBatch {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
    let schema = builder.schema().clone();
    let batches: Vec<_> = builder.build().unwrap().map(Result::unwrap).collect();
    arrow::compute::concat_batches(&schema, &batches).unwrap()
}

fn write_table(path: &Path, rows: &RecordBatch) {
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), rows.schema(), None).unwrap();
    w.write(rows).unwrap();
    w.close().unwrap();
}

fn refused(root: &Path, spec: DatasetSpec) -> String {
    let before = contents(root);
    let err = match DatasetWriter::append(root, spec) {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    };
    assert_eq!(contents(root), before, "a refusal changed the dataset");
    err
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} is not {b}");
}

/// What stats.json says about a vector feature is what its frames say.
fn assert_stats_cover_all_frames(root: &Path, feature: &str) {
    let r = DatasetReader::open(root).unwrap();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for i in 0..r.total_episodes() {
        for row in &r.read_episode(i).unwrap().features[feature] {
            rows.push(row.iter().map(|&x| f64::from(x)).collect());
        }
    }
    let want = FeatureStats::compute(&rows, rows[0].len());
    let got = &json_of(root.join("meta/stats.json"))[feature];
    assert_eq!(got["count"], json!([rows.len()]));
    for (key, want) in [
        ("min", &want.min),
        ("max", &want.max),
        ("mean", &want.mean),
        ("std", &want.std),
    ] {
        for (i, &w) in want.iter().enumerate() {
            close(got[key][i].as_f64().unwrap(), w);
        }
    }
}

// ===== datasets LeRobot wrote =====

#[test]
fn appends_to_a_converted_dataset_without_rewriting_it() {
    let dir = fixture("ref_v30", "converter");
    edit_info(&dir, |info| info["somebody_elses_key"] = json!({"a": 1}));
    fs::write(dir.join("meta/caliper_tags.json"), r#"{"1": ["bad"]}"#).unwrap();
    fs::write(dir.join("meta/notes.txt"), "keep me").unwrap();
    let before = contents(&dir);
    let old: Vec<_> = {
        let r = DatasetReader::open(&dir).unwrap();
        (0..3).map(|i| r.read_episode(i).unwrap()).collect()
    };
    let old_task = old[2].tasks[0].clone();

    let mut w = DatasetWriter::append(&dir, converter_spec()).unwrap();
    assert_eq!(w.total_episodes(), 3);
    for task in [old_task.as_str(), "a new task"] {
        for i in 0..4 {
            let v = [i as f64; 6];
            w.add_frame(&[("observation.state", &v), ("action", &v)])
                .unwrap();
        }
        w.save_episode(task).unwrap();
    }
    w.finalize().unwrap();

    let r = DatasetReader::open(&dir).unwrap();
    assert_eq!(r.total_episodes(), 5);
    assert_eq!((r.info().total_frames, r.info().total_tasks), (83, 3));
    assert_eq!(r.info().splits["train"], "0:5");
    for (i, old) in old.iter().enumerate() {
        let now = r.read_episode(i).unwrap();
        assert_eq!(now.features, old.features);
        assert_eq!(now.task_indices, old.task_indices);
    }
    let last = r.read_episode(4).unwrap();
    assert_eq!(last.global_indices, [79, 80, 81, 82]);
    assert_eq!(last.task_indices, [2; 4]);
    assert_eq!(r.tasks()[2], "a new task");
    let reused = r.read_episode(3).unwrap().task_indices[0] as usize;
    assert_eq!(r.tasks()[reused], old_task, "a known task got a new number");

    let after = contents(&dir);
    for (path, bytes) in &before {
        if !["meta/info.json", "meta/stats.json", "meta/tasks.parquet"].contains(&path.as_str()) {
            assert_eq!(after.get(path), Some(bytes), "{path} was rewritten");
        }
    }
    let info = json_of(dir.join("meta/info.json"));
    assert_eq!(info["somebody_elses_key"], json!({"a": 1}));
    // pandas still finds its index in the task table
    let tasks = read_table(&dir.join("meta/tasks.parquet"));
    assert!(tasks.column_by_name("__index_level_0__").is_some());
    let meta = ParquetRecordBatchReaderBuilder::try_new(
        File::open(dir.join("meta/tasks.parquet")).unwrap(),
    )
    .unwrap();
    let footer = meta
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .unwrap();
    assert!(footer.iter().any(|kv| kv.key == "pandas"));

    for f in ["observation.state", "action"] {
        assert_stats_cover_all_frames(&dir, f);
    }
}

#[test]
fn new_rows_have_the_columns_and_types_of_the_old_ones() {
    let dir = fixture("img_v30", "columns");
    let mut w = DatasetWriter::append(&dir, image_spec()).unwrap();
    record_image(&mut w, &[0.0, 1.0, 2.0, 3.0, 4.0], 51);
    w.finalize().unwrap();
    for table in ["data", "meta/episodes"] {
        let old = read_table(&dir.join(table).join("chunk-000/file-000.parquet"));
        let new = read_table(&dir.join(table).join("chunk-000/file-001.parquet"));
        let columns = |rows: &RecordBatch| -> Vec<(String, DataType)> {
            let schema = rows.schema();
            let fields = schema.fields().iter();
            let mut all: Vec<_> = fields
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect();
            all.sort_by(|a, b| a.0.cmp(&b.0));
            all
        };
        assert_eq!(columns(&new), columns(&old), "{table}");
        for c in new.columns() {
            assert_eq!(c.null_count(), 0, "{table}");
        }
    }
}

fn record_image(w: &mut DatasetWriter, state: &[f64], level: u8) {
    let mut png = Vec::new();
    let mut e = png::Encoder::new(&mut png, 32, 32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let mut pixels = e.write_header().unwrap();
    pixels.write_image_data(&vec![level; 32 * 32 * 3]).unwrap();
    drop(pixels);
    for &x in state {
        w.add_frame_with_images(
            &[("observation.state", &[x, 0.0]), ("action", &[x, 0.0])],
            &[(CAM, &png)],
        )
        .unwrap();
    }
    w.save_episode("look").unwrap();
}

/// Quantiles cannot be put together from per-episode ones exactly; LeRobot
/// takes the outermost, and so does an append.
#[test]
fn quantiles_go_on_where_the_dataset_has_them() {
    let dir = fixture("img_v30", "quantiles");
    let before = json_of(dir.join("meta/stats.json"));
    let mut w = DatasetWriter::append(&dir, image_spec()).unwrap();
    record_image(&mut w, &[-100.0, 0.0, 0.0, 0.0, 100.0], 255);
    w.finalize().unwrap();
    let after = json_of(dir.join("meta/stats.json"));
    let number = |v: &Value| v.as_f64().unwrap();
    // of five sorted values, q01 lies 0.04 of the way from the first to the
    // second (numpy.quantile gives -96 and 96)
    let state = "observation.state";
    assert!(number(&before[state]["q01"][0]) > -96.0);
    assert!(number(&before[state]["q99"][0]) < 96.0);
    close(number(&after[state]["q01"][0]), -96.0);
    close(number(&after[state]["q99"][0]), 96.0);
    close(
        number(&after[state]["q50"][0]),
        number(&before[state]["q50"][0]).min(0.0),
    );
    // the second element was 0 throughout
    close(
        number(&after[state]["q90"][1]),
        number(&before[state]["q90"][1]).max(0.0),
    );
    close(number(&after[CAM]["q99"][0][0][0]), 1.0);
    close(
        number(&after[CAM]["q01"][0][0][0]),
        number(&before[CAM]["q01"][0][0][0]),
    );
    let row = read_table(&dir.join("meta/episodes/chunk-000/file-001.parquet"));
    let q = row.column_by_name("stats/observation.state/q99").unwrap();
    let cell = q.as_list::<i32>().value(0);
    close(cell.as_primitive::<Float64Type>().value(0), 96.0);
    // and a dataset without quantiles does not start to have some
    let dir = fixture("ref_v30", "no_quantiles");
    let mut w = DatasetWriter::append(&dir, converter_spec()).unwrap();
    let v = [0.0; 6];
    w.add_frame(&[("observation.state", &v), ("action", &v)])
        .unwrap();
    w.save_episode("x").unwrap();
    w.finalize().unwrap();
    let stats = json_of(dir.join("meta/stats.json"));
    assert!(stats["action"].get("q01").is_none());
}

/// An episode table without statistics (older tools leave them out): they are
/// computed from the frames, not guessed.
#[test]
fn missing_episode_stats_are_computed_from_the_frames() {
    for (name, spec) in [("ref_v30", converter_spec()), ("img_v30", image_spec())] {
        let dir = fixture(name, &format!("nostats_{name}"));
        let whole = json_of(dir.join("meta/stats.json"));
        let path = dir.join("meta/episodes/chunk-000/file-000.parquet");
        let rows = read_table(&path);
        let keep: Vec<usize> = (0..rows.num_columns())
            .filter(|&i| !rows.schema().field(i).name().starts_with("stats/"))
            .collect();
        write_table(&path, &rows.project(&keep).unwrap());

        let mut w = DatasetWriter::append(&dir, spec).unwrap();
        if name == "img_v30" {
            record_image(&mut w, &[1.0], 0);
        } else {
            let v = [1.0; 6];
            w.add_frame(&[("observation.state", &v), ("action", &v)])
                .unwrap();
            w.save_episode("x").unwrap();
        }
        w.finalize().unwrap();
        assert_stats_cover_all_frames(&dir, "action");
        if name == "img_v30" {
            // six old pictures and a black one
            let stats = json_of(dir.join("meta/stats.json"));
            let mean = |v: &Value| v[CAM]["mean"][0][0][0].as_f64().unwrap();
            close(mean(&stats), mean(&whole) * 6.0 / 7.0);
        }
    }
}

#[test]
fn a_split_made_by_hand_is_left_alone() {
    let dir = fixture("ref_v30", "splits");
    edit_info(&dir, |i| {
        i["splits"] = json!({"train": "0:2", "val": "2:3"});
    });
    let mut w = DatasetWriter::append(&dir, converter_spec()).unwrap();
    let v = [0.0; 6];
    w.add_frame(&[("observation.state", &v), ("action", &v)])
        .unwrap();
    w.save_episode("x").unwrap();
    w.finalize().unwrap();
    let info = json_of(dir.join("meta/info.json"));
    assert_eq!(info["splits"], json!({"train": "0:2", "val": "2:3"}));
    assert_eq!(info["total_episodes"], 4);
}

// ===== refusals =====

/// Each difference is refused, with both values in the message.
#[test]
fn a_dataset_of_another_kind_is_refused_naming_both_values() {
    let dir = video_dataset("refuse", 2);
    let state = |dim, names| FeatureSpec::vector("observation.state", dim, names);
    let cam = |h, w, codec: &str, fmt: &str| FeatureSpec::video(CAM, h, w, 3, codec, fmt);
    let good = cam(48, 64, "h264", "yuv420p");
    let with = |features| DatasetSpec::new(30, "bot", features);
    let swapped = Some(vec!["j2".to_string(), "j1".to_string()]);
    let cases: Vec<(DatasetSpec, &[&str])> = vec![
        (
            DatasetSpec::new(25, "bot", video_spec().features),
            &["fps", "30", "25"],
        ),
        (
            DatasetSpec::new(30, "arm", video_spec().features),
            &["robot type", "'bot'", "'arm'"],
        ),
        (
            DatasetSpec::new(30, "", video_spec().features),
            &["robot type", "'bot'", "none"],
        ),
        (
            with(vec![state(2, swapped), good.clone()]),
            &["observation.state", "names", "[j1, j2]", "[j2, j1]"],
        ),
        (
            with(vec![state(2, None), good.clone()]),
            &["names", "[j1, j2]", "not given"],
        ),
        (
            with(vec![state(3, joint_names(3)), good.clone()]),
            &["the size", " 2 in the dataset", " 3 in the recording"],
        ),
        (
            with(vec![good.clone()]),
            &["'observation.state'", "the recording does not"],
        ),
        (
            with(vec![
                state(2, joint_names(2)),
                good.clone(),
                FeatureSpec::vector("action", 2, None),
            ]),
            &["'action'", "the dataset does not"],
        ),
        (
            with(vec![
                state(2, joint_names(2)),
                FeatureSpec::image(CAM, 48, 64, 3),
            ]),
            &["the kind", "video 48x64x3", "image 48x64x3"],
        ),
        (
            with(vec![
                state(2, joint_names(2)),
                cam(64, 48, "h264", "yuv420p"),
            ]),
            &["the size", "48x64x3", "64x48x3"],
        ),
        (
            with(vec![
                state(2, joint_names(2)),
                cam(48, 64, "av1", "yuv420p"),
            ]),
            &["codec", "'h264'", "'av1'"],
        ),
        (
            with(vec![
                state(2, joint_names(2)),
                cam(48, 64, "h264", "yuv444p"),
            ]),
            &["pixel format", "'yuv420p'", "'yuv444p'"],
        ),
    ];
    for (spec, words) in cases {
        let err = refused(&dir, spec);
        for word in words {
            assert!(err.contains(word), "no {word:?} in: {err}");
        }
        // a vector of another size has another list of names as well
        let lines = 1 + usize::from(words[0] == "the size" && err.contains("names"));
        assert_eq!(err.matches("\n  - ").count(), lines, "{err}");
    }
    // everything that differs is named at once
    let err = refused(
        &dir,
        DatasetSpec::new(10, "arm", vec![FeatureSpec::vector("action", 1, None)]),
    );
    assert_eq!(err.matches("\n  - ").count(), 5, "{err}");

    edit_info(&dir, |i| i["codebase_version"] = json!("v3.1"));
    let err = refused(&dir, video_spec());
    assert!(err.contains("v3.1") && err.contains("v3.0"), "{err}");
    edit_info(&dir, |i| {
        i["codebase_version"] = json!("v3.0");
        i["storage_format"] = json!("lance");
    });
    assert!(refused(&dir, video_spec()).contains("'lance'"));
    edit_info(&dir, |i| {
        i["storage_format"] = json!("lerobot");
        i["features"][CAM]["info"]["video.is_depth_map"] = json!(true);
    });
    assert!(refused(&dir, video_spec()).contains("depth"));
}

#[test]
fn the_same_thing_written_differently_is_not_a_difference() {
    let dir = video_dataset("same", 1);
    edit_info(&dir, |i| {
        i["features"]["observation.state"]["names"] = json!({"motors": ["j1", "j2"]});
        let cam = &mut i["features"][CAM];
        cam["shape"] = json!([3, 48, 64]);
        cam["names"] = json!(["channels", "height", "width"]);
        cam.as_object_mut().unwrap().remove("info");
        i["fps"] = json!(30.0);
    });
    DatasetWriter::append(&dir, video_spec()).unwrap();
    let mut spec = video_spec();
    spec.robot_type = String::new();
    edit_info(&dir, |i| i["robot_type"] = Value::Null);
    DatasetWriter::append(&dir, spec).unwrap();
}

#[test]
fn a_dataset_that_cannot_be_numbered_on_is_refused() {
    let dir = fixture("ref_v30", "incomplete");
    edit_info(&dir, |i| i["total_episodes"] = json!(5));
    let err = refused(&dir, converter_spec());
    assert!(err.contains('5') && err.contains('3'), "{err}");

    let dir = fixture("ref_v30", "gap");
    let path = dir.join("meta/episodes/chunk-000/file-000.parquet");
    let rows = read_table(&path);
    write_table(&path, &rows.slice(1, 2));
    edit_info(&dir, |i| i["total_episodes"] = json!(2));
    let err = refused(&dir, converter_spec());
    assert!(err.contains("gaps"), "{err}");

    assert!(DatasetWriter::append(tmpdir("nothing_there"), converter_spec()).is_err());
}

/// A dataset that is not all there (a download in progress, a lost file) says
/// so; only what a commit cut short left is passed over.
#[test]
fn a_missing_data_file_is_an_error_not_a_shorter_dataset() {
    let dir = video_dataset("lostdata", 1);
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    record_video(&mut w, &dir, Some(grey(0.5)));
    w.finalize().unwrap();
    let data = dir.join("data/chunk-000/file-001.parquet");
    fs::rename(&data, dir.join("elsewhere")).unwrap();
    let r = DatasetReader::open(&dir).unwrap();
    assert_eq!(r.total_episodes(), 2);
    let err = r.read_episode(1).unwrap_err().to_string();
    assert!(err.contains("file-001.parquet"), "{err}");
}

/// Copied to a USB stick on a Mac, every file gets a `._` companion.
#[test]
fn files_macos_adds_on_a_usb_stick_are_not_data() {
    let dir = fixture("ref_v30", "appledouble");
    for table in ["data", "meta/episodes"] {
        let path = dir.join(table).join("chunk-000/._file-000.parquet");
        fs::write(path, "Mac OS X").unwrap();
    }
    let mut w = DatasetWriter::append(&dir, converter_spec()).unwrap();
    assert!(w.set_aside_orphans().unwrap().is_empty());
    let v = [0.0; 6];
    w.add_frame(&[("observation.state", &v), ("action", &v)])
        .unwrap();
    w.save_episode("x").unwrap();
    w.finalize().unwrap();
    assert_eq!(DatasetReader::open(&dir).unwrap().total_episodes(), 4);
}

// ===== files =====

#[test]
fn leftovers_are_not_touched_and_their_numbers_not_reused() {
    let dir = video_dataset("leftovers", 2);
    let data = dir.join("data/chunk-000");
    // The packed file 000 holds both episodes. 001: a take cut off while
    // writing. 002: frames without an episode. 003: free.
    fs::write(data.join("file-001.parquet.partial"), "half").unwrap();
    fs::copy(data.join("file-000.parquet"), data.join("file-002.parquet")).unwrap();
    touch_video(&dir, 2, "nobody's");
    let videos = dir.join(format!("videos/{CAM}/chunk-000"));
    fs::write(videos.join("file-003.mp4.partial"), "half").unwrap();
    let before = contents(&dir);

    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    assert_eq!(contents(&dir), before);
    assert_eq!(record_video(&mut w, &dir, Some(grey(0.5))), (0, 4));
    assert_eq!(record_video(&mut w, &dir, Some(grey(0.5))), (0, 5));
    w.finalize().unwrap();
    let r = DatasetReader::open(&dir).unwrap();
    let files: Vec<u64> = r.episodes().iter().map(|e| e.data_file_index).collect();
    assert_eq!(files, [0, 0, 3, 3]);
    let spans: Vec<u64> = r
        .episodes()
        .iter()
        .map(|e| e.videos[CAM].file_index)
        .collect();
    assert_eq!(spans, [0, 1, 4, 5]);
    let after = contents(&dir);
    for (path, bytes) in &before {
        if !path.starts_with("meta") {
            assert_eq!(after.get(path), Some(bytes), "{path}");
        }
    }

    // On request the frames nobody points at get out of LeRobot's way.
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    let moved = w.set_aside_orphans().unwrap();
    assert_eq!(moved, [data.join("file-002.parquet.orphan")]);
    assert_eq!(
        fs::read(&moved[0]).unwrap(),
        before["data/chunk-000/file-002.parquet"]
    );
    assert!(!data.join("file-002.parquet").exists());
    assert!(w.set_aside_orphans().unwrap().is_empty());
    w.set_commit_every_episode(true);
    record_video(&mut w, &dir, Some(grey(0.5)));
    assert!(data.join("file-004.parquet").is_file());
    assert!(w.set_aside_orphans().unwrap().is_empty(), "its own episode");
    w.finalize().unwrap();
    let r = DatasetReader::open(&dir).unwrap();
    for i in 0..5 {
        let first = r.read_episode(i).unwrap().features["observation.state"][0][0];
        assert_eq!(first, (10 * i) as f32);
    }
}

#[test]
fn the_files_of_old_episodes_are_not_for_new_videos() {
    let dir = video_dataset("oldfile", 2);
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    assert_eq!(w.next_video_file(CAM).unwrap(), (0, 2));
    let err = w
        .register_episode_video(CAM, 0, 1, 0.1, 0.2)
        .unwrap_err()
        .to_string();
    assert!(err.contains("already in the dataset"), "{err}");
    w.register_episode_video(CAM, 0, 2, 0.0, 0.1).unwrap();
    assert_eq!(w.next_video_file(CAM).unwrap(), (0, 3), "2 is taken now");
    w.discard_buffered();
    assert_eq!(w.next_video_file(CAM).unwrap(), (0, 2));
    assert!(w.next_video_file("observation.state").is_err());
}

#[test]
fn chunks_fill_up_as_the_dataset_says() {
    let dir = tmpdir("chunks");
    let mut spec = video_spec();
    spec.chunks_size = 2;
    let mut w = DatasetWriter::create(&dir, spec).unwrap();
    w.set_commit_every_episode(true);
    record_video(&mut w, &dir, Some(grey(0.5)));
    w.finalize().unwrap();
    // not the spec's 1000
    for _ in 0..3 {
        let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
        let n = w.total_episodes();
        w.add_frame(&[("observation.state", &[(10 * n) as f64, 0.0])])
            .unwrap();
        let (chunk, file) = w.next_video_file(CAM).unwrap();
        assert_eq!((chunk, file), (n as u64 / 2, n as u64 % 2));
        let path = dir.join(format!("videos/{CAM}/chunk-{chunk:03}/file-{file:03}.mp4"));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "x").unwrap();
        w.register_episode_video(CAM, chunk, file, 0.0, 1.0 / 30.0)
            .unwrap();
        w.set_episode_video_stats(CAM, grey(0.5)).unwrap();
        w.save_episode("pick").unwrap();
        w.finalize().unwrap();
    }
    let r = DatasetReader::open(&dir).unwrap();
    let at: Vec<_> = r
        .episodes()
        .iter()
        .map(|e| (e.data_chunk_index, e.data_file_index))
        .collect();
    assert_eq!(at, [(0, 0), (0, 1), (1, 0), (1, 1)]);
    assert!(
        dir.join("meta/episodes/chunk-001/file-001.parquet")
            .is_file()
    );
    r.read_episode(3).unwrap();
}

// ===== video stats =====

#[test]
fn video_stats_grow_with_each_episode() {
    let dir = video_dataset("vstats", 2); // 2 pictures of 0.5 in the stats
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    assert_eq!(w.video_stats(CAM).unwrap(), grey(0.5));
    record_video(&mut w, &dir, Some(grey(0.9)));
    let now = w.video_stats(CAM).unwrap();
    assert_eq!(now.count, [4]);
    close(now.mean[0], 0.7);
    close(now.max[0], 0.9);
    close(now.std[0], 0.2);
    w.finalize().unwrap();
    let stats = json_of(dir.join("meta/stats.json"));
    assert_eq!(stats[CAM]["count"], json!([4]));
    close(stats[CAM]["mean"][2][0][0].as_f64().unwrap(), 0.7);

    // Another day; and stats for the whole dataset replace what was there,
    // later episodes go on top.
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    assert_eq!(w.video_stats(CAM).unwrap().count, [4]);
    w.set_video_stats(CAM, grey(0.1)).unwrap();
    record_video(&mut w, &dir, Some(grey(0.3)));
    close(w.video_stats(CAM).unwrap().mean[0], 0.2);
    w.finalize().unwrap();

    // A visit that adds nothing leaves them alone.
    let before = json_of(dir.join("meta/stats.json"))[CAM].clone();
    DatasetWriter::append(&dir, video_spec())
        .unwrap()
        .finalize()
        .unwrap();
    assert_eq!(json_of(dir.join("meta/stats.json"))[CAM], before);
}

/// The numbers for the whole dataset must not go on looking complete when a
/// new episode is not in them.
#[test]
fn an_episode_without_pixel_stats_is_noticed() {
    let dir = video_dataset("vmissing", 2);
    let before = json_of(dir.join("meta/stats.json"));
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    record_video(&mut w, &dir, Some(grey(0.9)));
    record_video(&mut w, &dir, None);
    record_video(&mut w, &dir, Some(grey(0.9)));
    let err = w.finalize().unwrap_err().to_string();
    assert!(
        err.contains("no pixel stats for episode 3") && err.contains(CAM),
        "{err}"
    );
    assert_eq!(json_of(dir.join("meta/stats.json")), before);

    // Numbers over everything so far cover it; those after it bring their own.
    let dir = video_dataset("vcovered", 2);
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    record_video(&mut w, &dir, None);
    w.set_video_stats(CAM, grey(0.1)).unwrap();
    record_video(&mut w, &dir, Some(grey(0.3)));
    w.finalize().unwrap();
    let mean = &json_of(dir.join("meta/stats.json"))[CAM]["mean"][0][0][0];
    close(mean.as_f64().unwrap(), 0.2);
}

/// LeRobot's merged datasets carry stats in which the highest episode number
/// is that of one of the parts. They are about all episodes all the same.
#[test]
fn the_stats_of_a_merged_dataset_are_taken_as_complete() {
    let dir = tmpdir("vmerged");
    let mut w = DatasetWriter::create(&dir, video_spec()).unwrap();
    for level in [0.1, 0.1, 0.5, 0.5] {
        record_video(&mut w, &dir, Some(grey(level)));
    }
    w.finalize().unwrap();
    let path = dir.join("meta/stats.json");
    let mut stats = json_of(path.clone());
    close(stats[CAM]["mean"][0][0][0].as_f64().unwrap(), 0.3);
    stats["episode_index"]["max"] = json!([1]);
    fs::write(&path, stats.to_string()).unwrap();

    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    assert_eq!(w.video_stats(CAM).unwrap().count, [8]);
    record_video(&mut w, &dir, Some(grey(0.8)));
    w.finalize().unwrap();
    let after = json_of(path);
    assert_eq!(after[CAM]["count"], json!([10]));
    close(after[CAM]["mean"][0][0][0].as_f64().unwrap(), 0.4);
}

#[test]
fn a_discarded_take_leaves_no_video_stats() {
    let dir = video_dataset("vdiscard", 1);
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    w.set_episode_video_stats(CAM, grey(0.0)).unwrap();
    w.discard_buffered();
    record_video(&mut w, &dir, None);
    assert_eq!(w.video_stats(CAM).unwrap(), grey(0.5));
    let bad = FeatureStats::compute(&[vec![1.0]], 1);
    assert!(matches!(
        w.set_episode_video_stats(CAM, bad),
        Err(Error::State(_) | Error::Shape { .. })
    ));
    assert!(
        w.set_episode_video_stats("observation.state", grey(0.0))
            .is_err()
    );
}

// ===== two at once =====

/// Recording and editing take turns, and a reader never has to.
#[test]
fn a_dataset_in_use_is_left_alone() {
    let dir = video_dataset("inuse", 3);
    let busy = |e: Option<Error>| match e {
        Some(Error::Busy(e)) => assert!(
            e.contains("recording into it or editing it") && e.contains("inuse"),
            "{e}"
        ),
        other => panic!("{other:?}"),
    };
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    let before = contents(&dir);
    busy(delete_episodes(&dir, &[0]).err());
    busy(DatasetWriter::append(&dir, video_spec()).err());
    busy(DatasetWriter::create(&dir, video_spec()).err());
    assert_eq!(contents(&dir), before);
    assert_eq!(DatasetReader::open(&dir).unwrap().total_episodes(), 3);
    record_video(&mut w, &dir, Some(grey(0.5)));
    w.finalize().unwrap();
    delete_episodes(&dir, &[0]).unwrap();
    // a refusal, too, lets go of it
    refused(&dir, converter_spec());
    drop(DatasetWriter::append(&dir, video_spec()).unwrap());

    // from the start, not from the first file on
    let new = tmpdir("inuse_new");
    let w = DatasetWriter::create(&new, video_spec()).unwrap();
    busy(DatasetWriter::create(&new, video_spec()).err());
    drop(w);
}

/// A program that does not know our lock (LeRobot's own tools) may still edit
/// under an open recorder, which must not write on as if nothing had happened.
#[test]
fn an_edit_by_another_tool_under_an_open_recorder_is_noticed() {
    for commit in [true, false] {
        let dir = video_dataset(&format!("guard_{commit}"), 3);
        let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
        w.set_commit_every_episode(commit);
        let edited = tmpdir(&format!("guard_{commit}_edited"));
        copy_tree(&dir, &edited);
        delete_episodes(&edited, &[0]).unwrap();
        fs::rename(&dir, tmpdir(&format!("guard_{commit}_old"))).unwrap();
        fs::rename(&edited, &dir).unwrap();
        let before = contents(&dir);
        for i in 0..3 {
            w.add_frame(&[("observation.state", &[f64::from(i), 0.0])])
                .unwrap();
        }
        touch_video(&dir, 7, "new");
        w.register_episode_video(CAM, 0, 7, 0.0, 0.1).unwrap();
        w.set_episode_video_stats(CAM, grey(0.5)).unwrap();
        let err = match w.save_episode("pick") {
            Err(e) => {
                assert!(commit);
                assert_eq!(w.buffered_frames(), 3, "the take is still held");
                std::mem::forget(w);
                e
            }
            Ok(()) => w.finalize().unwrap_err(),
        }
        .to_string();
        assert!(err.contains("held 3 episodes and now holds 2"), "{err}");
        let after = contents(&dir);
        for (path, bytes) in &before {
            assert_eq!(after.get(path), Some(bytes), "{path}");
        }
        assert_eq!(DatasetReader::open(&dir).unwrap().total_episodes(), 2);
    }
}

/// An error on the way to a writer must not leave half a writer behind, whose
/// `Drop` would write.
#[test]
fn a_table_that_cannot_be_numbered_after_is_refused() {
    let dir = fixture("ref_v30", "oddname");
    let table = dir.join("meta/episodes/chunk-000");
    fs::rename(table.join("file-000.parquet"), table.join("part-0.parquet")).unwrap();
    assert_eq!(DatasetReader::open(&dir).unwrap().total_episodes(), 3);
    let err = refused(&dir, converter_spec());
    assert!(err.contains("part-0.parquet"), "{err}");
}

#[test]
fn paths_with_no_room_for_new_files_are_refused() {
    let one_file = "data/chunk-000/file-000.parquet";
    let no_chunk = "data/chunk-000/file-{file_index:03d}.parquet";
    for template in [one_file, no_chunk] {
        let dir = fixture("ref_v30", "literal");
        edit_info(&dir, |i| i["data_path"] = json!(template));
        DatasetReader::open(&dir).unwrap().read_episode(2).unwrap();
        let err = refused(&dir, converter_spec());
        assert!(err.contains("data_path") && err.contains(template), "{err}");
    }
    let dir = video_dataset("literal_video", 1);
    let template = format!("videos/{CAM}/chunk-000/file-000.mp4");
    edit_info(&dir, |i| i["video_path"] = json!(template));
    let err = refused(&dir, video_spec());
    assert!(err.contains("video_path"), "{err}");
}

#[test]
fn an_episode_whose_video_is_not_there_is_not_committed() {
    let dir = video_dataset("novideo", 1);
    let before = contents(&dir);
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    w.set_commit_every_episode(true);
    for i in 0..3 {
        w.add_frame(&[("observation.state", &[f64::from(i), 0.0])])
            .unwrap();
    }
    w.register_episode_video(CAM, 0, 1, 0.0, 0.1).unwrap();
    let err = w.save_episode("pick").unwrap_err().to_string();
    assert!(err.contains("file-001.mp4"), "{err}");
    assert_eq!(contents(&dir), before);
    // The take is still held: with its video there, it saves.
    assert_eq!(w.buffered_frames(), 3);
    touch_video(&dir, 1, "late");
    w.save_episode("pick").unwrap();
    assert_eq!(DatasetReader::open(&dir).unwrap().total_episodes(), 2);
}

// ===== older files of our own =====

/// Up to 0.5 this crate stored a one-element feature as a list of one, which
/// LeRobot cannot load. New files follow the old ones, so the dataset stays
/// one table; an edit, which rewrites them all, puts it right.
#[test]
fn one_element_features_follow_the_dataset() {
    let spec = || DatasetSpec::new(30, "bot", vec![FeatureSpec::vector("grip", 1, None)]);
    let dir = tmpdir("dim1");
    let mut w = DatasetWriter::create(&dir, spec()).unwrap();
    for task in ["a", "b"] {
        w.add_frame(&[("grip", &[0.5])]).unwrap();
        w.save_episode(task).unwrap();
    }
    w.finalize().unwrap();
    let path = dir.join("data/chunk-000/file-000.parquet");
    let column = |path: &Path| read_table(path).column_by_name("grip").unwrap().clone();
    assert_eq!(column(&path).data_type(), &DataType::Float32);

    // the old layout
    let rows = read_table(&path);
    let item = Arc::new(arrow::datatypes::Field::new(
        "item",
        DataType::Float32,
        true,
    ));
    let list = DataType::FixedSizeList(item, 1);
    let columns: Vec<(String, ArrayRef)> = rows
        .schema()
        .fields()
        .iter()
        .zip(rows.columns())
        .map(|(f, c)| {
            let c = if f.name() == "grip" {
                arrow::compute::cast(c, &list).unwrap()
            } else {
                c.clone()
            };
            (f.name().clone(), c)
        })
        .collect();
    write_table(&path, &RecordBatch::try_from_iter(columns).unwrap());

    let mut w = DatasetWriter::append(&dir, spec()).unwrap();
    w.add_frame(&[("grip", &[0.25])]).unwrap();
    w.save_episode("a").unwrap();
    w.finalize().unwrap();
    assert_eq!(
        column(&dir.join("data/chunk-000/file-001.parquet")).data_type(),
        &list
    );
    let r = DatasetReader::open(&dir).unwrap();
    assert_eq!(r.read_episode(2).unwrap().features["grip"], [[0.25]]);
    delete_episodes(&dir, &[0]).unwrap();
    assert_eq!(column(&path).data_type(), &DataType::Float32);
    let r = DatasetReader::open(&dir).unwrap();
    assert_eq!(r.read_episode(1).unwrap().features["grip"], [[0.25]]);
}

/// LeRobot 0.5 and later name the column of the task table `task`.
#[test]
fn the_task_table_keeps_its_column_names() {
    let dir = fixture("ref_v30", "taskcol");
    let path = dir.join("meta/tasks.parquet");
    let rows = read_table(&path);
    let names = rows.column_by_name("__index_level_0__").unwrap().clone();
    let index = rows.column_by_name("task_index").unwrap().clone();
    let known: Vec<String> = arrow::compute::cast(&names, &DataType::Utf8)
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();
    write_table(
        &path,
        &RecordBatch::try_from_iter([("task_index", index), ("task", names)]).unwrap(),
    );
    let mut w = DatasetWriter::append(&dir, converter_spec()).unwrap();
    let v = [0.0; 6];
    w.add_frame(&[("observation.state", &v), ("action", &v)])
        .unwrap();
    w.save_episode("fresh").unwrap();
    w.finalize().unwrap();
    let rows = read_table(&path);
    assert_eq!(rows.num_columns(), 2);
    assert!(rows.column_by_name("task").is_some());
    let index = rows.column_by_name("task_index").unwrap();
    assert_eq!(index.as_primitive::<Int64Type>().values(), &[0, 1, 2]);
    let tasks = DatasetReader::open(&dir).unwrap().tasks().to_vec();
    assert_eq!(tasks[..2], known[..]);
    assert_eq!(tasks[2], "fresh");
}

#[test]
fn features_keep_what_lerobot_wrote_about_them() {
    let dir = video_dataset("verbatim", 1);
    edit_info(&dir, |i| {
        i["features"][CAM]["info"]["video.g"] = json!(2);
        i["features"][CAM]["info"]["video.crf"] = json!(30);
    });
    let before = json_of(dir.join("meta/info.json"));
    let mut w = DatasetWriter::append(&dir, video_spec()).unwrap();
    record_video(&mut w, &dir, Some(grey(0.5)));
    w.finalize().unwrap();
    assert_eq!(
        json_of(dir.join("meta/info.json"))["features"],
        before["features"]
    );
    let kinds = video_spec().features;
    assert!(matches!(kinds[1].kind, FeatureKind::Video { .. }));
}
