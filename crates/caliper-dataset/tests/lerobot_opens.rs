//! LeRobot itself reads what this crate appended to, edited, or was killed
//! while writing, every frame with its decoded picture. Needs ffmpeg and a
//! Python with LeRobot, so it runs only on request:
//!
//! ```text
//! CALIPER_LEROBOT_PYTHON=<venv>/bin/python \
//!     cargo test -p caliper-dataset --test lerobot_opens -- --ignored
//! ```

use caliper_dataset::edit::{delete_episodes, merge_episodes, split_episode};
use caliper_dataset::{DatasetReader, DatasetSpec, DatasetWriter, FeatureSpec, FeatureStats};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CAM: &str = "observation.images.cam";
const STILL: &str = "observation.images.still";
const FPS: u32 = 30;
const H: usize = 48;
const W: usize = 64;

/// The brightness of the frame with this code; `check.py` has the same rule.
fn level(code: usize) -> u8 {
    (20 + 8 * (code * 7 % 25)) as u8
}

fn python(args: &[&str]) {
    let python = std::env::var("CALIPER_LEROBOT_PYTHON").expect("set CALIPER_LEROBOT_PYTHON");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/lerobot/check.py");
    let out = Command::new(python)
        .arg(script)
        .args(args)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env(
            "HF_DATASETS_CACHE",
            std::env::temp_dir().join("caliper_lerobot_cache"),
        )
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    println!("{text}");
    assert!(
        out.status.success(),
        "check.py {args:?}\n{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("caliper_lerobot_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

/// `cameras`: with the picture features, as `check.py make` declares them.
fn spec() -> DatasetSpec {
    DatasetSpec::new(
        FPS,
        "bot",
        vec![
            FeatureSpec::vector("observation.state", 2, Some(vec!["a".into(), "b".into()])),
            FeatureSpec::vector("gripper", 1, None),
            FeatureSpec::video(CAM, H, W, 3, "h264", "yuv420p"),
            FeatureSpec::image(STILL, H, W, 3),
        ],
    )
}

fn encode(path: &Path, codes: &[usize]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut ffmpeg = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{W}x{H}"), "-r", &FPS.to_string(), "-i", "-"])
        .args([
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "2", "-crf", "10",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = ffmpeg.stdin.take().unwrap();
    for &code in codes {
        pipe.write_all(&vec![level(code); H * W * 3]).unwrap();
    }
    drop(pipe);
    assert!(ffmpeg.wait().unwrap().success());
}

fn png(grey: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, W as u32, H as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let mut w = e.write_header().unwrap();
    w.write_image_data(&vec![grey; H * W * 3]).unwrap();
    drop(w);
    out
}

/// Record one episode of `n` frames; its codes start at 100 * its number.
fn record(w: &mut DatasetWriter, root: &Path, n: usize) -> Episode {
    let number = w.total_episodes();
    let codes: Vec<usize> = (0..n).map(|i| 100 * number + i).collect();
    for &code in &codes {
        w.add_frame_with_images(
            &[
                ("observation.state", &[code as f64, -1.0]),
                ("gripper", &[code as f64 / 10.0]),
            ],
            &[(STILL, &png(level(code)))],
        )
        .unwrap();
    }
    let (chunk, file) = w.next_video_file(CAM).unwrap();
    let mp4 = root.join(format!("videos/{CAM}/chunk-{chunk:03}/file-{file:03}.mp4"));
    encode(&mp4, &codes);
    let end = n as f64 / f64::from(FPS);
    w.register_episode_video(CAM, chunk, file, 0.0, end)
        .unwrap();
    let levels: Vec<f64> = codes.iter().map(|&c| f64::from(level(c)) / 255.0).collect();
    w.set_episode_video_stats(CAM, grey_stats(&levels)).unwrap();
    let task = format!("task {}", number % 2);
    w.save_episode(&task).unwrap();
    Episode { task, codes }
}

fn grey_stats(levels: &[f64]) -> FeatureStats {
    let rows: Vec<Vec<f64>> = levels.iter().map(|&l| vec![l; 3]).collect();
    FeatureStats::compute(&rows, 3)
}

#[derive(Clone)]
struct Episode {
    task: String,
    codes: Vec<usize>,
}

/// What `check.py make`/`resume` records.
fn by_lerobot(lengths: &[usize], first: usize) -> Vec<Episode> {
    let episode = |(i, &n): (usize, &usize)| Episode {
        task: format!("task {}", (first + i) % 2),
        codes: (0..n).map(|k| 100 * (first + i) + k).collect(),
    };
    lengths.iter().enumerate().map(episode).collect()
}

struct Sets {
    base: PathBuf,
    expected: serde_json::Map<String, serde_json::Value>,
}

impl Sets {
    /// Keep the dataset as it is now, under `name`, to be checked at the end.
    fn keep(&mut self, root: &Path, name: &str, episodes: &[Episode]) -> PathBuf {
        let to = self.base.join(name);
        copy_tree(root, &to);
        let json = episodes
            .iter()
            .map(|e| serde_json::json!({"task": e.task, "codes": e.codes}))
            .collect();
        self.expected.insert(to.to_str().unwrap().into(), json);
        // this crate's own reader agrees with what LeRobot is about to be asked
        let r = DatasetReader::open(&to).unwrap();
        assert_eq!(r.total_episodes(), episodes.len(), "{name}");
        for (i, e) in episodes.iter().enumerate() {
            let d = r.read_episode(i).unwrap();
            let codes: Vec<usize> = d.features["observation.state"]
                .iter()
                .map(|v| v[0] as usize)
                .collect();
            assert_eq!(codes, e.codes, "{name}: episode {i}");
        }
        to
    }

    fn check(&self) {
        let path = self.base.join("expected.json");
        fs::write(&path, serde_json::to_string(&self.expected).unwrap()).unwrap();
        python(&["check", path.to_str().unwrap()]);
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

fn split(episodes: &mut Vec<Episode>, at: usize, frame: usize) {
    let tail = Episode {
        task: episodes[at].task.clone(),
        codes: episodes[at].codes.split_off(frame),
    };
    episodes.insert(at + 1, tail);
}

#[test]
#[ignore = "needs ffmpeg and CALIPER_LEROBOT_PYTHON"]
fn lerobot_reads_what_we_append_to_and_edit() {
    let base = tmpdir("sets");
    let mut sets = Sets {
        base: base.clone(),
        expected: serde_json::Map::new(),
    };

    // ===== our own dataset, over several sessions =====
    let root = base.join("ours");
    let mut w = DatasetWriter::create(&root, spec()).unwrap();
    w.set_commit_every_episode(true);
    let mut eps = vec![record(&mut w, &root, 6), record(&mut w, &root, 4)];
    std::mem::forget(w); // killed between two episodes
    let killed = sets.keep(&root, "ours-killed", &eps);
    let root = base.join("ours-resumed"); // (a writer never dropped keeps its own)
    copy_tree(&killed, &root);
    for session in 0..2 {
        let mut w = DatasetWriter::append(&root, spec()).unwrap();
        w.set_commit_every_episode(session == 0);
        eps.push(record(&mut w, &root, 5));
        eps.push(record(&mut w, &root, 3));
        w.finalize().unwrap();
        sets.keep(&root, &format!("ours-appended-{session}"), &eps);
    }

    // ===== edits =====
    // (what a failed save left has the first file's number, so the new files
    // begin at another)
    fs::write(root.join("data/chunk-000/file-000.parquet.partial"), "half").unwrap();
    delete_episodes(&root, &[1]).unwrap();
    assert!(!root.join("data/chunk-000/file-000.parquet").exists());
    eps.remove(1);
    sets.keep(&root, "ours-deleted", &eps);
    split_episode(&root, 1, 2).unwrap();
    split(&mut eps, 1, 2);
    sets.keep(&root, "ours-split", &eps);
    let mut w = DatasetWriter::append(&root, spec()).unwrap();
    eps.push(record(&mut w, &root, 4));
    w.finalize().unwrap();
    sets.keep(&root, "ours-split-appended", &eps);
    merge_episodes(&root, 1, 2).unwrap();
    let tail = eps.remove(2);
    eps[1].codes.extend(tail.codes);
    sets.keep(&root, "ours-merged", &eps);

    // ===== a dataset LeRobot wrote: many episodes per file =====
    let root = base.join("theirs");
    python(&["make", root.to_str().unwrap(), "6,4,5"]);
    let mut eps = by_lerobot(&[6, 4, 5], 0);
    sets.keep(&root, "theirs-untouched", &eps);
    let mut w = DatasetWriter::append(&root, spec()).unwrap();
    w.set_commit_every_episode(true);
    eps.push(record(&mut w, &root, 5));
    eps.push(record(&mut w, &root, 3));
    w.finalize().unwrap();
    sets.keep(&root, "theirs-appended", &eps);

    // LeRobot goes on where we stopped, and we where it stopped.
    let next = eps.len();
    python(&["resume", root.to_str().unwrap(), "4,3", &next.to_string()]);
    eps.extend(by_lerobot(&[4, 3], next));
    sets.keep(&root, "theirs-ours-theirs", &eps);
    let mut w = DatasetWriter::append(&root, spec()).unwrap();
    eps.push(record(&mut w, &root, 5));
    w.finalize().unwrap();
    sets.keep(&root, "theirs-ours-theirs-ours", &eps);

    delete_episodes(&root, &[1]).unwrap();
    eps.remove(1);
    sets.keep(&root, "theirs-deleted", &eps);
    split_episode(&root, 1, 3).unwrap();
    split(&mut eps, 1, 3);
    sets.keep(&root, "theirs-split", &eps);
    merge_episodes(&root, 1, 2).unwrap();
    let tail = eps.remove(2);
    eps[1].codes.extend(tail.codes);
    sets.keep(&root, "theirs-merged", &eps);

    sets.check();
}
