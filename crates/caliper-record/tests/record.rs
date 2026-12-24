//! The recorder from end to end: a made-up arm at 100 Hz and virtual cameras
//! whose pictures carry their own number, through a dataset on disk and back.

use caliper_camera::{Camera, Format, VirtualCamera, VirtualFault};
use caliper_dataset::{AnalyzeOptions, DatasetReader, Severity, analyze};
use caliper_record::{CameraSpec, Config, Error, Limits, Recorder, State, Take};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const JOINTS: [&str; 2] = ["shoulder_pan.pos", "gripper.pos"];

fn folder(name: &str) -> PathBuf {
    let id = std::process::id();
    let dir = std::env::temp_dir().join(format!("caliper-record-e2e-{id}-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(root: &Path, cameras: &[&str]) -> Config {
    Config {
        root: root.into(),
        fps: 30,
        robot_type: "so101_follower".into(),
        joints: JOINTS.map(String::from).to_vec(),
        cameras: cameras
            .iter()
            .map(|n| CameraSpec {
                name: (*n).into(),
                width: 160,
                height: 120,
                fps: 30,
            })
            .collect(),
        same: json!({"calibration": {"shoulder_pan": 2048}, "cameras": cameras}),
        notes: json!({"servos": {"p": 16}}),
        limits: Limits::default(),
    }
}

/// Threads that act as the arm and the cameras until dropped.
struct Rig {
    stop: Arc<AtomicBool>,
    /// The arm answers while this is set.
    arm_on: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Rig {
    fn new(recorder: &Recorder, faults: &[(&str, &[VirtualFault])]) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let arm_on = Arc::new(AtomicBool::new(true));
        let mut threads = Vec::new();
        let (arm, off, on) = (recorder.arm(), stop.clone(), arm_on.clone());
        threads.push(std::thread::spawn(move || {
            let begin = Instant::now();
            for k in 1.. {
                if off.load(Relaxed) {
                    return;
                }
                let asked = Instant::now();
                if on.load(Relaxed) {
                    // where the arm is; it is told to go a little further
                    let t = asked.duration_since(begin).as_secs_f32();
                    let q = [30.0 * (t * 2.0).sin(), 50.0 + 20.0 * (t * 3.0).cos()];
                    arm.reading(asked, Instant::now(), &q);
                    let goal = q.map(|v| v + 1.0);
                    arm.goal(Instant::now(), &goal, &goal.map(|v| v + 0.25));
                }
                let next = begin + Duration::from_millis(10 * k);
                std::thread::sleep(next.saturating_duration_since(Instant::now()));
            }
        }));
        for (i, c) in recorder.config().cameras.iter().enumerate() {
            let tap = recorder.camera(&c.name).unwrap();
            let faults = faults
                .iter()
                .find(|f| f.0 == c.name)
                .map_or(&[][..], |f| f.1);
            let format = Format {
                width: c.width,
                height: c.height,
                fps: c.fps,
            };
            let mut camera = VirtualCamera::open(&format!("virtual:{i}"), format, faults).unwrap();
            let off = stop.clone();
            threads.push(std::thread::spawn(move || {
                while !off.load(Relaxed) {
                    if let Ok(p) = camera.next(Duration::from_millis(100)) {
                        tap.picture(p.taken, p.seq, p.jpeg);
                    }
                }
            }));
        }
        let rig = Self {
            stop,
            arm_on,
            threads,
        };
        wait("every source to speak", || {
            let h = recorder.health();
            h.commanded && h.silent().next().is_none()
        });
        rig
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn wait(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "waited for {what}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn record(r: &Recorder, task: &str, seconds: f64) -> Take {
    r.start(task).unwrap();
    std::thread::sleep(Duration::from_secs_f64(seconds));
    r.stop().unwrap()
}

fn saved(r: &Recorder, id: u64) -> usize {
    let state = |r: &Recorder| r.takes().into_iter().find(|t| t.id == id).unwrap().state;
    wait("the take to be saved", || state(r) != State::Saving);
    match state(r) {
        State::Saved { episode } => episode,
        other => panic!("take {id}: {other:?}"),
    }
}

fn takes_on_disk(root: &Path) -> usize {
    let dir = root.with_file_name(format!("{}.takes", root.file_name().unwrap().display()));
    std::fs::read_dir(dir)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("take-")
        })
        .count()
}

#[test]
fn two_sittings_make_one_good_dataset() {
    let root = folder("sittings").join("pick-cube");
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    assert!(!root.exists(), "nothing recorded, nothing made");
    {
        let _rig = Rig::new(&r, &[]);
        for k in 0..2 {
            let take = record(&r, "pick the cube", 1.0);
            assert_eq!(take.faults, vec![]);
            assert!((27..=30).contains(&take.rows), "{take:?}");
            r.keep(take.id, false).unwrap();
            assert_eq!(saved(&r, take.id), k);
        }
        // one that is thrown away leaves nothing
        let bad = record(&r, "oops", 0.3);
        r.discard(bad.id).unwrap();
        assert!(matches!(r.keep(bad.id, true), Err(Error::Refused(_))));
    }
    r.close().unwrap();
    assert_eq!(takes_on_disk(&root), 0);

    // another day
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    assert_eq!(r.episodes(), 2);
    {
        let _rig = Rig::new(&r, &[]);
        let take = record(&r, "place the cube", 1.0);
        r.keep(take.id, false).unwrap();
        assert_eq!(saved(&r, take.id), 2);
    }
    r.close().unwrap();

    let d = DatasetReader::open(&root).unwrap();
    assert_eq!(d.total_episodes(), 3);
    assert_eq!(d.tasks(), ["pick the cube", "place the cube"]);
    for (e, session) in [(0, 0.0), (1, 0.0), (2, 1.0)] {
        let ep = d.read_episode(e).unwrap();
        let col = |name: &str| ep.features[name].clone();
        let (state, action) = (col("observation.state"), col("action"));
        let (requested, timing) = (col("caliper.requested"), col("caliper.timing"));
        for k in 0..ep.len() {
            for j in 0..2 {
                // the goal that answered this very reading, not the one before
                assert!((action[k][j] - state[k][j] - 1.0).abs() < 1e-4, "{e} {k}");
                assert!((requested[k][j] - action[k][j] - 0.25).abs() < 1e-4);
            }
            // session, state's age, goal's delay, one age per camera
            let t = &timing[k];
            assert_eq!((t[0], t.len()), (session, 5));
            assert!(
                (0.0..50.0).contains(&t[1]) && (0.0..10.0).contains(&t[2]),
                "{t:?}"
            );
            assert!(
                (0.0..80.0).contains(&t[3]) && (0.0..80.0).contains(&t[4]),
                "{t:?}"
            );
        }
    }
    let sessions = caliper_record::session::read(&root).unwrap();
    assert_eq!(sessions.len(), 2);
    assert_eq!(sessions[0].notes, json!({"servos": {"p": 16}}));
    for camera in ["front", "wrist"] {
        for file in 0..3 {
            let mp4 = format!("videos/observation.images.{camera}/chunk-000/file-00{file}.mp4");
            assert!(root.join(&mp4).is_file(), "{mp4}");
        }
    }
    // the doctor has nothing to say against it
    let report = analyze(&root, AnalyzeOptions::default()).unwrap();
    let bad: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.severity != Severity::Info)
        .collect();
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
fn a_camera_that_dies_spoils_the_take_by_name() {
    let root = folder("dies").join("set");
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    let _rig = Rig::new(&r, &[("wrist", &[VirtualFault::DieAfter { frames: 40 }])]);
    let id = r.start("pick").unwrap();
    wait("the fault to show while it is recorded", || {
        r.takes().iter().any(|t| t.id == id && !t.faults.is_empty())
    });
    let take = r.stop().unwrap();
    assert_eq!(take.faults.len(), 1, "{take:?}");
    assert_eq!(take.faults[0].source, "wrist");
    let e = r.keep(id, false).unwrap_err().to_string();
    assert!(e.contains("wrist"), "{e}");
    // and no new one starts without it
    let e = r.start("pick").unwrap_err().to_string();
    assert_eq!(e, "nothing is coming from wrist");
    // it can still be kept, by saying so
    r.keep(id, true).unwrap();
    assert_eq!(saved(&r, id), 0);
}

#[test]
fn an_arm_that_goes_silent_or_limp_spoils_the_take() {
    let root = folder("silent").join("set");
    let r = Recorder::open(config(&root, &[])).unwrap();
    let rig = Rig::new(&r, &[]);
    let id = r.start("pick").unwrap();
    std::thread::sleep(Duration::from_millis(300));
    rig.arm_on.store(false, Relaxed);
    std::thread::sleep(Duration::from_millis(300));
    rig.arm_on.store(true, Relaxed);
    std::thread::sleep(Duration::from_millis(200));
    let take = r.stop().unwrap();
    assert_eq!((take.id, take.faults.len()), (id, 1), "{take:?}");
    assert_eq!(take.faults[0].source, "arm");
    assert!(
        take.faults[0].what.starts_with("no reading for"),
        "{take:?}"
    );

    r.start("pick").unwrap();
    rig.arm_on.store(false, Relaxed);
    std::thread::sleep(Duration::from_millis(30));
    r.arm().released();
    let take = r.stop().unwrap();
    assert!(
        take.faults.iter().any(|f| f.what == "it was switched off"),
        "{take:?}"
    );
    // limp, it has no action to record
    let now = Instant::now();
    r.arm().reading(now, now, &[0.0, 0.0]);
    wait("the health to be renewed", || !r.health().commanded);
    let now = Instant::now();
    r.arm().reading(now, now, &[0.0, 0.0]);
    let e = r.start("pick").unwrap_err().to_string();
    assert!(
        e.contains("holds no goal") || e.contains("nothing is coming from arm"),
        "{e}"
    );
}

#[test]
fn another_arm_or_another_program_is_refused() {
    let root = folder("other").join("set");
    let r = Recorder::open(config(&root, &[])).unwrap();
    let again = Recorder::open(config(&root, &[]));
    assert!(matches!(again.err(), Some(Error::Busy(_))));
    {
        let _rig = Rig::new(&r, &[]);
        let take = record(&r, "pick", 0.3);
        r.keep(take.id, false).unwrap();
    }
    r.close().unwrap();
    assert_eq!(DatasetReader::open(&root).unwrap().total_episodes(), 1);

    let mut other = config(&root, &[]);
    other.same["calibration"]["shoulder_pan"] = json!(2100);
    let e = Recorder::open(other).err().unwrap().to_string();
    assert!(
        e.contains("calibration.shoulder_pan: was 2048, now 2100"),
        "{e}"
    );
    // another camera is another dataset, too
    assert!(Recorder::open(config(&root, &["front"])).is_err());
    // and a folder of something else is left alone
    let photos = folder("photos");
    std::fs::write(photos.join("cat.png"), "miaow").unwrap();
    assert!(matches!(
        Recorder::open(config(&photos, &[])).err(),
        Some(Error::Config(_))
    ));
    assert!(photos.join("cat.png").is_file());
}

#[test]
fn takes_left_behind_are_there_again() {
    let root = folder("left").join("set");
    let r = Recorder::open(config(&root, &["front"])).unwrap();
    let rig = Rig::new(&r, &[]);
    let good = record(&r, "pick", 0.5);
    r.start("place").unwrap();
    std::thread::sleep(Duration::from_millis(500));
    // the program ends in the middle of the second
    drop(r);
    drop(rig);

    let r = Recorder::open(config(&root, &["front"])).unwrap();
    let takes = r.takes();
    assert_eq!(takes.len(), 2);
    assert_eq!((&takes[0].faults, takes[0].rows), (&good.faults, good.rows));
    assert_eq!(takes[1].task, "place");
    assert!(takes[1].rows > 5, "{takes:?}");
    assert!(
        takes[1].faults[0].what.starts_with("it was cut off"),
        "{takes:?}"
    );
    assert!(r.keep(takes[1].id, false).is_err());
    r.keep(takes[1].id, true).unwrap();
    r.keep(takes[0].id, false).unwrap();
    assert_eq!((saved(&r, takes[1].id), saved(&r, takes[0].id)), (0, 1));
    r.close().unwrap();
    let d = DatasetReader::open(&root).unwrap();
    assert_eq!(d.read_episode(1).unwrap().len(), good.rows);
    assert_eq!(d.read_episode(0).unwrap().tasks, ["place"]);
}
