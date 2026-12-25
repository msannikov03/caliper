//! The recorder from end to end: a made-up arm at 100 Hz and virtual cameras
//! whose pictures carry their own number, through a dataset on disk and back.

use caliper_camera::{Camera, Format, VirtualCamera, VirtualFault, read_number};
use caliper_dataset::{AnalyzeOptions, DatasetReader, Severity, analyze};
use caliper_record::{CameraSpec, Config, Error, Limits, Recorder, State, Take, drivers};
use serde_json::{Value, json};
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const JOINTS: [&str; 2] = ["shoulder_pan.pos", "gripper.pos"];

/// The arm and the cameras here are threads, and a busy machine may not run one
/// for a fifth of a second (CI's macOS runners do that). The real limits are
/// tested where time is made up: `align.rs`, `live.rs`.
const PATIENT: Limits = Limits {
    reading: 1_000_000_000,
    picture_periods: 30.0,
};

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
        limits: PATIENT,
    }
}

/// What one source said, and when.
type Happened = Vec<(f64, Instant)>;

/// Threads that act as the arm and the cameras until dropped.
struct Rig {
    stop: Arc<AtomicBool>,
    /// The arm answers while this is set.
    arm_on: Arc<AtomicBool>,
    /// It is given new goals while this is set.
    goals_on: Arc<AtomicBool>,
    /// What really happened: each reading's first joint, each picture's number
    /// (one list per camera), and when.
    truth: Arc<Mutex<Vec<Happened>>>,
    threads: Vec<JoinHandle<()>>,
}

impl Rig {
    fn new(recorder: &Recorder, faults: &[(&str, &[VirtualFault])]) -> Self {
        Self::late(recorder, faults, Duration::ZERO)
    }

    /// Every picture arrives `late` after it was taken.
    fn late(recorder: &Recorder, faults: &[(&str, &[VirtualFault])], late: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let arm_on = Arc::new(AtomicBool::new(true));
        let goals_on = Arc::new(AtomicBool::new(true));
        let mut threads = Vec::new();
        let truth = Arc::new(Mutex::new(vec![
            Vec::new();
            1 + recorder.config().cameras.len()
        ]));
        let (arm, off, on) = (recorder.arm(), stop.clone(), arm_on.clone());
        let goals = goals_on.clone();
        let log = truth.clone();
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
                    let got = Instant::now();
                    arm.reading(asked, got, &q);
                    log.lock().unwrap()[0].push((f64::from(q[0]), got));
                    let goal = q.map(|v| v + 1.0);
                    if goals.load(Relaxed) {
                        arm.goal(Instant::now(), &goal, &goal.map(|v| v + 0.25));
                    }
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
            let (off, log) = (stop.clone(), truth.clone());
            let (out, on_their_way) = std::sync::mpsc::channel::<caliper_camera::Image>();
            threads.push(std::thread::spawn(move || {
                for p in on_their_way {
                    let wait = (p.taken + late).saturating_duration_since(Instant::now());
                    std::thread::sleep(wait);
                    tap.picture(p.taken, p.seq, p.jpeg);
                }
            }));
            threads.push(std::thread::spawn(move || {
                while !off.load(Relaxed) {
                    if let Ok(p) = camera.next(Duration::from_millis(100)) {
                        log.lock().unwrap()[i + 1].push((p.seq as f64, p.taken));
                        out.send(p).unwrap();
                    }
                }
            }));
        }
        let rig = Self {
            stop,
            arm_on,
            goals_on,
            truth,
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
            // (a second, or what the machine made of it)
            let rows = (take.seconds * 30.0).round() as usize;
            assert!(take.rows >= 27 && rows - take.rows <= 3, "{take:?}");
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

    // another day. A recorder that worked otherwise was killed here: its
    // frames would shift LeRobot's if they stayed where they are
    let stray = root.join("data/chunk-000/file-009.parquet");
    std::fs::copy(root.join("data/chunk-000/file-000.parquet"), &stray).unwrap();
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    assert_eq!(r.episodes(), 2);
    assert!(!stray.exists() && stray.with_extension("parquet.orphan").is_file());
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
    for (e, session, take) in [(0, 0.0, 1.0), (1, 0.0, 2.0), (2, 1.0, 1.0)] {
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
            // session, take, state's age, goal's delay, one age per camera
            let t = &timing[k];
            assert_eq!((t[0], t[1], t.len()), (session, take, 6));
            assert!(t[2..].iter().all(|ms| (0.0..1000.0).contains(ms)), "{t:?}");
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
        // (D011, the arm stood still at the end: so it did, if its thread was
        // not run then)
        .filter(|f| f.severity != Severity::Info && f.code != "D011")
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
    std::thread::sleep(Duration::from_millis(1500));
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
    // a Stop is no part of a demonstration, though the arm answers all along
    rig.arm_on.store(true, Relaxed);
    wait("the arm to be back", || {
        let h = r.health();
        h.commanded && h.silent().next().is_none()
    });
    r.start("pick").unwrap();
    std::thread::sleep(Duration::from_millis(100));
    r.arm().spoil("Stop was pressed");
    let take = r.stop().unwrap();
    assert_eq!(take.faults.len(), 1, "{take:?}");
    assert_eq!(take.faults[0].what, "Stop was pressed");
    rig.arm_on.store(false, Relaxed);
    std::thread::sleep(Duration::from_millis(30));
    r.arm().released();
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
fn an_arm_that_only_holds_records_the_goal_it_had_before_the_take() {
    let root = folder("holds").join("set");
    let r = Recorder::open(config(&root, &[])).unwrap();
    let rig = Rig::new(&r, &[]);
    rig.goals_on.store(false, Relaxed);
    std::thread::sleep(Duration::from_millis(50));
    let t = Instant::now();
    r.arm().goal(t, &[7.0, 8.0], &[7.5, 8.5]);
    let take = record(&r, "hold still", 0.3);
    assert_eq!(take.faults, vec![]);
    r.keep(take.id, false).unwrap();
    saved(&r, take.id);
    let ep = DatasetReader::open(&root).unwrap().read_episode(0).unwrap();
    assert!(ep.len() > 5);
    assert!(ep.features["action"].iter().all(|a| *a == [7.0, 8.0]));
}

#[test]
fn every_row_says_who_asked_for_its_action() {
    let root = folder("drivers").join("set");
    let r = Recorder::open(config(&root, &[])).unwrap();
    let rig = Rig::new(&r, &[]);
    rig.goals_on.store(false, Relaxed);
    std::thread::sleep(Duration::from_millis(50));
    let arm = r.arm();
    // each driver's goals are its own number
    let drive = |who: &Value, n: f32| {
        for _ in 0..20 {
            arm.driver(who);
            arm.goal(Instant::now(), &[n; 2], &[n; 2]);
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let (policy, leader) = (
        json!({"by": "policy", "print": "ab12"}),
        json!({"by": "leader"}),
    );
    // nobody said: nothing is written
    let plain = record(&r, "pick", 0.3);
    drive(&policy, 1.0);
    // it drove before the take began, and is taken over in it, twice
    let id = r.start("pick").unwrap();
    drive(&policy, 1.0);
    drive(&leader, 2.0);
    drive(&policy, 1.0);
    drive(&leader, 2.0);
    let take = r.stop().unwrap();
    assert_eq!((take.id, &take.faults), (id, &vec![]));
    for t in [plain.id, id] {
        r.keep(t, false).unwrap();
        saved(&r, t);
    }
    let all = drivers::read(&root).unwrap();
    assert_eq!(all.len(), 1, "{all:?}");
    let ep = DatasetReader::open(&root).unwrap().read_episode(1).unwrap();
    let timing = &ep.features["caliper.timing"][0];
    let named = (all[0].session as f32, all[0].take as f32);
    assert_eq!(named, (timing[0], timing[1]));
    let said = &all[0].drivers;
    let who: Vec<&Value> = said.iter().map(|f| &f.driver).collect();
    assert_eq!(who, [&policy, &leader, &policy, &leader]);
    assert_eq!(said[0].row, 0);
    for (row, action) in ep.features["action"].iter().enumerate() {
        let from = said.iter().rfind(|f| f.row <= row).unwrap();
        let is = if from.driver == policy { 1.0 } else { 2.0 };
        assert_eq!(action[0], is, "row {row} of {said:?}");
    }
}

#[test]
fn pictures_that_arrive_late_are_waited_for() {
    let root = folder("late").join("set");
    let r = Recorder::open(config(&root, &["front"])).unwrap();
    // still on their way when the take ends
    let rig = Rig::late(&r, &[], Duration::from_millis(70));
    for _ in 0..3 {
        let take = record(&r, "pick", 0.4);
        assert_eq!(take.faults, vec![]);
        r.keep(take.id, false).unwrap();
        let e = saved(&r, take.id);
        let ep = DatasetReader::open(&root).unwrap().read_episode(e).unwrap();
        // the newest there was: never older than from one picture to the next
        let taken: Vec<Instant> = rig.truth.lock().unwrap()[1].iter().map(|p| p.1).collect();
        let longest = taken.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        for t in &ep.features["caliper.timing"] {
            assert!(f64::from(t[4]) < longest.as_secs_f64() * 1e3 + 1.0, "{t:?}");
        }
    }
}

#[test]
fn a_take_is_not_kept_under_other_settings() {
    let root = folder("settings").join("set");
    let r = Recorder::open(config(&root, &[])).unwrap();
    let rig = Rig::new(&r, &[]);
    let good = record(&r, "pick", 0.3);
    drop((r, rig));
    let mut swapped = config(&root, &[]);
    swapped.joints.reverse();
    let mut faster = config(&root, &[]);
    faster.fps = 60;
    for other in [swapped, faster] {
        let r = Recorder::open(other).unwrap();
        let take = r.takes().remove(0);
        assert!(take.faults[0].what.contains("other settings"), "{take:?}");
        assert!(r.keep(take.id, true).is_err());
    }
    // tighter limits do not make a good take bad, nor looser a bad one good
    let mut tight = config(&root, &[]);
    tight.limits.reading = 1;
    let r = Recorder::open(tight).unwrap();
    assert_eq!(r.takes()[0].rows, good.rows);
    assert_eq!(r.takes()[0].faults, vec![]);
}

#[test]
fn cameras_named_in_another_order_are_the_same_cameras() {
    let root = folder("order").join("set");
    let both = ["front", "wrist"];
    let first = config(&root, &both);
    let mut other = first.clone();
    other.cameras.reverse();
    let mut numbers = Vec::new();
    for (sitting, config) in [first, other.clone(), other].into_iter().enumerate() {
        let r = Recorder::open(config).unwrap();
        // the take left from last time is as good as it was
        for take in r.takes() {
            assert_eq!((take.faults.len(), take.rows > 0), (0, true));
            r.keep(take.id, false).unwrap();
            numbers.push(saved(&r, take.id));
        }
        let rig = Rig::new(&r, &[("front", &[]), ("wrist", &[])]);
        assert_eq!(record(&r, "pick", 0.4).faults, vec![], "{sitting}");
        drop((r, rig));
    }
    // and with no take left to tell the order by
    let mut turned = config(&root, &both);
    turned.cameras.reverse();
    let r = Recorder::open(turned.clone()).unwrap();
    let last = r.takes().remove(0).id;
    r.keep(last, false).unwrap();
    numbers.push(saved(&r, last));
    r.close().unwrap();
    let r = Recorder::open(turned).unwrap();
    assert_eq!((r.episodes(), r.takes().len()), (3, 0));
    drop(r);
    assert_eq!(numbers, [0, 1, 2]);
    check_whole(&root);
}

#[test]
fn a_save_that_fails_leaves_no_video_behind() {
    let root = folder("failed-save").join("set");
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    let rig = Rig::new(&r, &[("front", &[]), ("wrist", &[])]);
    let take = record(&r, "pick", 0.4);
    drop(rig);
    // the second camera's pictures cannot be read
    let file = takes_folder(&root)
        .join(format!("take-{:04}", take.id))
        .join("wrist.mjpeg");
    let whole = std::fs::read(&file).unwrap();
    std::fs::write(&file, vec![0; whole.len()]).unwrap();
    r.keep(take.id, false).unwrap();
    wait("the save to fail", || {
        matches!(r.takes()[0].state, State::Failed { .. })
    });
    let videos = || {
        let mut out = Vec::new();
        let mut dirs = vec![root.join("videos")];
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(dir).unwrap() {
                let path = e.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else {
                    out.push(path);
                }
            }
        }
        out
    };
    assert_eq!(videos(), Vec::<PathBuf>::new());
    // the take is still there, to be tried again
    std::fs::write(&file, whole).unwrap();
    r.keep(take.id, false).unwrap();
    assert_eq!(saved(&r, take.id), 0);
    assert_eq!(videos().len(), 2);
    r.close().unwrap();
    check_whole(&root);
}

#[test]
fn a_dataset_that_does_not_say_what_it_was_recorded_with_is_refused() {
    let root = folder("unsaid").join("set");
    let r = Recorder::open(config(&root, &["front"])).unwrap();
    {
        let _rig = Rig::new(&r, &[]);
        let take = record(&r, "pick", 0.3);
        r.keep(take.id, false).unwrap();
    }
    r.close().unwrap();
    // the camera set to another rate
    let mut other = config(&root, &["front"]);
    other.cameras[0].fps = 60;
    let e = Recorder::open(other).err().unwrap().to_string();
    assert!(
        e.contains("front: was \"160x120 at 30\", now \"160x120 at 60\""),
        "{e}"
    );
    let sessions = root.join("meta/caliper_sessions.json");
    std::fs::rename(&sessions, sessions.with_extension("away")).unwrap();
    let e = Recorder::open(config(&root, &["front"]));
    assert!(e.err().unwrap().to_string().contains("is missing"));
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
    // killed once more, while it was being saved: that makes it no better
    drop(r);
    let file = takes_folder(&root).join("take-0002/take.json");
    let info = std::fs::read_to_string(&file).unwrap();
    assert!(info.contains("\"recording\""), "{info}");
    std::fs::write(&file, info.replace("\"recording\"", "\"saving\"")).unwrap();
    let r = Recorder::open(config(&root, &["front"])).unwrap();
    assert!(r.keep(takes[1].id, false).is_err());
    r.keep(takes[1].id, true).unwrap();
    r.keep(takes[0].id, false).unwrap();
    assert_eq!((saved(&r, takes[1].id), saved(&r, takes[0].id)), (0, 1));
    r.close().unwrap();
    let d = DatasetReader::open(&root).unwrap();
    assert_eq!(d.read_episode(1).unwrap().len(), good.rows);
    assert_eq!(d.read_episode(0).unwrap().tasks, ["place"]);
}

/// The numbers the pictures of a video show, by ffmpeg.
fn numbers(mp4: &Path) -> Vec<u32> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i", mp4.to_str().unwrap()])
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .unwrap();
    assert!(out.status.success() && out.stderr.is_empty(), "{mp4:?}");
    out.stdout
        .chunks(160 * 120 * 3)
        .map(|rgb| read_number(rgb, 160, 120).expect("a number"))
        .collect()
}

#[test]
fn every_row_shows_what_there_was_at_its_time() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("skipped: no ffmpeg here");
        return;
    }
    let root = folder("truth").join("set");
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    // one camera loses pictures, the other is late by a different time each
    let jitter = VirtualFault::Jitter {
        most: Duration::from_millis(9),
    };
    let rig = Rig::new(
        &r,
        &[
            ("front", &[VirtualFault::DropEvery { nth: 7 }]),
            ("wrist", &[jitter]),
        ],
    );
    let take = record(&r, "pick", 2.0);
    assert_eq!(take.faults, vec![]);
    r.keep(take.id, false).unwrap();
    saved(&r, take.id);
    let truth = rig.truth.lock().unwrap().clone();
    let ep = DatasetReader::open(&root).unwrap().read_episode(0).unwrap();
    let timing = &ep.features["caliper.timing"];
    // what each source shows in each row, from the dataset's own files
    let mut shown = vec![
        ep.features["observation.state"]
            .iter()
            .map(|q| f64::from(q[0]))
            .collect::<Vec<_>>(),
    ];
    for c in ["front", "wrist"] {
        let mp4 = format!("videos/observation.images.{c}/chunk-000/file-000.mp4");
        shown.push(
            numbers(&root.join(mp4))
                .into_iter()
                .map(f64::from)
                .collect(),
        );
    }
    // every picture that never came is counted, and no other (the count goes on
    // past the last row, to the end of the take)
    for (c, at_least) in [(0, 7), (1, 0)] {
        let (first, last) = (shown[c + 1][0], shown[c + 1][ep.len() - 1]);
        let came = truth[c + 1].iter().filter(|p| p.0 >= first && p.0 <= last);
        let lost = (last - first) as u64 + 1 - came.count() as u64;
        assert!(lost >= at_least, "{lost}");
        let all = &truth[c + 1];
        let in_all = (all[all.len() - 1].0 - all[0].0) as u64 + 1 - all.len() as u64;
        assert!(
            (lost..=in_all).contains(&take.missing[c]),
            "{lost} {take:?}"
        );
    }
    let begin = truth[0][0].1;
    // the arm's first row: every source has to be on this same grid
    let mut origin = None;
    for (source, column) in [(0, 2), (1, 4), (2, 5)] {
        assert_eq!(shown[source].len(), ep.len());
        // when what the row shows happened, plus the age it says that had, is
        // the row's own time: 1/30 s apart, all through the take
        let at = |k: usize| {
            let (_, when) = truth[source]
                .iter()
                .find(|(v, _)| *v == shown[source][k])
                .expect("something that happened");
            let since = when.duration_since(begin).as_secs_f64();
            let age = f64::from(timing[k][column]) / 1e3;
            // and there was nothing newer
            let row = since + age;
            let newer = |t: &Instant| {
                let t = t.duration_since(begin).as_secs_f64();
                t > since && t < row - 1e-5
            };
            assert!(
                !truth[source].iter().any(|(_, t)| newer(t)),
                "{source} row {k}"
            );
            row
        };
        let origin = *origin.get_or_insert_with(|| at(0));
        for k in 0..ep.len() {
            let gap = at(k) - origin - k as f64 / 30.0;
            assert!(gap.abs() < 2e-5, "source {source} row {k}: {gap}");
        }
    }
}

/// Not a test: what [`killed_at_any_moment`] starts and kills.
#[test]
#[ignore = "started by killed_at_any_moment"]
fn child() {
    let Some(root) = std::env::var_os("CALIPER_CHILD_ROOT") else {
        return;
    };
    let r = Recorder::open(config(Path::new(&root), &["front"])).unwrap();
    let _rig = Rig::new(&r, &[]);
    let life = std::env::var("CALIPER_CHILD_LIFE").unwrap();
    println!("ready");
    let mut k = 0;
    loop {
        let task = format!("life {life} take {k}");
        let take = record(&r, &task, 0.2);
        // it is on disk: from here on it may not be lost
        println!("done {task}");
        r.keep(take.id, true).unwrap();
        if k % 2 == 0 {
            saved(&r, take.id);
        }
        k += 1;
    }
}

#[test]
fn killed_at_any_moment() {
    let dir = folder("killed");
    let one = |n: u64| {
        let root = dir.join(format!("set-{n}"));
        // three lives, each ended without warning
        let mut done = Vec::new();
        for life in 0..3 {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "child", "--ignored", "--nocapture"])
                .env("CALIPER_CHILD_ROOT", &root)
                .env("CALIPER_CHILD_LIFE", life.to_string())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            let mut said = std::io::BufReader::new(child.stdout.take().unwrap());
            let mut line = String::new();
            // (the first one gets as far as a take, however slow the machine)
            let (until, more) = match life {
                0 => ("done", 0),
                _ => ("ready", 250 + life * 97),
            };
            while !line.contains(until) {
                line.clear();
                assert!(
                    said.read_line(&mut line).unwrap() > 0,
                    "the child ended early"
                );
            }
            std::thread::sleep(Duration::from_millis(more + n * 61));
            child.kill().unwrap();
            child.wait().unwrap();
            let first = line.trim_end().to_string();
            let said = std::iter::once(first).chain(said.lines().map_while(Result::ok));
            done.extend(said.filter_map(|l| Some(l.split_once("done ")?.1.to_string())));
            // whatever there is of the dataset opens, and is whole. Killed
            // between the last two files of a commit, the statistics count an
            // episode more than `info.json`, until it is opened to go on
            if root.join("meta/info.json").is_file() {
                check_but(&root, &["D002"]);
            }
        }
        let r = Recorder::open(config(&root, &["front"])).unwrap();
        let before = r.episodes();
        // what was left is there to keep, each once
        let left: Vec<Take> = r.takes().into_iter().filter(|t| t.rows > 0).collect();
        for t in &left {
            r.keep(t.id, true).unwrap();
        }
        for (k, t) in left.iter().enumerate() {
            assert_eq!(saved(&r, t.id), before + k);
        }
        r.close().unwrap();
        check_whole(&root);
        let d = DatasetReader::open(&root).unwrap();
        assert_eq!(d.total_episodes(), before + left.len());
        // every take that was ended is an episode now, and none is so twice
        // (the one each life was cut off in is here as well)
        let mut tasks: Vec<String> = d.episodes().iter().flat_map(|e| e.tasks.clone()).collect();
        tasks.sort();
        for t in &done {
            assert!(tasks.binary_search(t).is_ok(), "{t} is lost: {tasks:?}");
        }
        assert!(tasks.windows(2).all(|w| w[0] != w[1]), "twice: {tasks:?}");
        assert!(tasks.len() <= done.len() + 3, "{done:?} {tasks:?}");
    };
    std::thread::scope(|s| {
        for n in 0..6 {
            s.spawn(move || one(n));
        }
    });
}

/// Every episode reads, its video is there, and the doctor sees no error.
fn check_whole(root: &Path) {
    check_but(root, &[]);
}

/// The same, but for the errors in `known`.
fn check_but(root: &Path, known: &[&str]) {
    let d = DatasetReader::open(root).unwrap();
    for (e, m) in d.episodes().iter().enumerate() {
        assert_eq!(d.read_episode(e).unwrap().len() as u64, m.length);
        for (key, span) in &m.videos {
            let mp4 = root.join(format!(
                "videos/{key}/chunk-{:03}/file-{:03}.mp4",
                span.chunk_index, span.file_index
            ));
            // its boxes fill it to the last byte, the index among them
            let bytes = std::fs::read(&mp4).unwrap();
            let (mut at, mut names) = (0, Vec::new());
            while at < bytes.len() {
                let number = |from: usize, n: usize| {
                    let part = &bytes[from..from + n];
                    part.iter().fold(0, |a, b| a << 8 | usize::from(*b))
                };
                names.push(String::from_utf8_lossy(&bytes[at + 4..at + 8]).to_string());
                let size = number(at, 4);
                at += if size == 1 { number(at + 8, 8) } else { size };
            }
            assert_eq!(at, bytes.len(), "{mp4:?} is not whole");
            assert_eq!(names.last().unwrap(), "moov", "{mp4:?}: {names:?}");
        }
    }
    let report = analyze(root, AnalyzeOptions::default()).unwrap();
    let errors: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.severity == Severity::Error && !known.contains(&&*f.code))
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
}

fn takes_folder(root: &Path) -> PathBuf {
    root.with_file_name(format!("{}.takes", root.file_name().unwrap().display()))
}

fn copy_take(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for f in std::fs::read_dir(from).unwrap() {
        let f = f.unwrap();
        std::fs::copy(f.path(), to.join(f.file_name())).unwrap();
    }
}

#[test]
fn killed_between_the_episode_and_its_clean_up_it_is_not_saved_twice() {
    let root = folder("twice").join("set");
    let takes = takes_folder(&root);
    let aside = root.with_file_name("aside");
    let r = Recorder::open(config(&root, &[])).unwrap();
    {
        let _rig = Rig::new(&r, &[]);
        for k in 1..=2 {
            let take = record(&r, "pick", 0.3);
            copy_take(
                &takes.join(format!("take-000{k}")),
                &aside.join(k.to_string()),
            );
            r.keep(take.id, false).unwrap();
            saved(&r, take.id);
        }
    }
    r.close().unwrap();
    // as the kill leaves them: the first says truly which episode it became,
    // the second names one that is another demonstration
    for (k, episode) in [(1, 0), (2, 0)] {
        let dir = takes.join(format!("take-000{k}"));
        copy_take(&aside.join(k.to_string()), &dir);
        let info = std::fs::read_to_string(dir.join("take.json")).unwrap();
        let info = info
            .replace("\"recorded\"", "\"saving\"")
            .replace("\"episode\": null", &format!("\"episode\": {episode}"));
        assert!(info.contains("saving") && !info.contains("null"), "{info}");
        std::fs::write(dir.join("take.json"), info).unwrap();
    }
    let left = || {
        let r = Recorder::open(config(&root, &[])).unwrap();
        let left: Vec<u64> = r.takes().iter().map(|t| t.id).collect();
        (left, r.episodes())
    };
    assert_eq!(left(), (vec![2], 2));
    // the first take of another day has the first one's number, not its rows
    let dir = takes.join("take-0001");
    copy_take(&aside.join("1"), &dir);
    let info = std::fs::read(dir.join("take.json")).unwrap();
    let mut info: serde_json::Value = serde_json::from_slice(&info).unwrap();
    info["stage"] = json!("saving");
    info["episode"] = json!(0);
    let write = |info| std::fs::write(dir.join("take.json"), json!(info).to_string()).unwrap();
    info["session"]["started"] = json!(1);
    write(&info);
    let file = root.join("meta/caliper_sessions.json");
    let all = std::fs::read(&file).unwrap();
    let mut all: Vec<serde_json::Value> = serde_json::from_slice(&all).unwrap();
    all.push(info["session"].clone());
    std::fs::write(&file, json!(all).to_string()).unwrap();
    assert_eq!(left(), (vec![1, 2], 2));
}

/// `info.json` counts the episodes, and is written last. What happens when that
/// alone fails is shown with a file that must not be replaced.
#[cfg(target_os = "macos")]
#[test]
fn an_episode_that_is_saved_but_not_yet_counted_is_not_called_failed() {
    let root = folder("uncounted").join("set");
    let info = root.join("meta/info.json");
    let flag = |f: &str| {
        let done = std::process::Command::new("chflags")
            .arg(f)
            .arg(&info)
            .status();
        assert!(done.unwrap().success());
    };
    let r = Recorder::open(config(&root, &[])).unwrap();
    {
        let _rig = Rig::new(&r, &[]);
        let take = record(&r, "pick", 0.3);
        r.keep(take.id, false).unwrap();
        saved(&r, take.id);
        flag("uchg");
        let take = record(&r, "pick", 0.3);
        r.keep(take.id, false).unwrap();
        wait("the second", || {
            !r.takes().iter().any(|t| t.state == State::Saving)
        });
        flag("nouchg");
        assert_eq!(r.takes()[1].state, State::Saved { episode: 1 });
        assert_eq!((r.episodes(), takes_on_disk(&root)), (2, 1));
    }
    let behind = std::fs::read(&info).unwrap();
    r.close().unwrap();
    check_whole(&root);
    // the same, but killed there: the next opening counts it, once
    std::fs::write(&info, behind).unwrap();
    let r = Recorder::open(config(&root, &[])).unwrap();
    assert_eq!((r.takes().len(), r.episodes()), (0, 2));
    assert_eq!(takes_on_disk(&root), 0);
    r.close().unwrap();
    check_whole(&root);
}

/// A volume with next to no room: `CALIPER_SMALL_DISK` names its folder.
///
/// macOS: `hdiutil create -size 4m -fs HFS+ -volname small small.dmg &&
/// hdiutil attach small.dmg`, then `CALIPER_SMALL_DISK=/Volumes/small`.
#[test]
#[ignore = "needs a small disk"]
fn a_full_disk_spoils_the_take_and_nothing_else() {
    let disk = PathBuf::from(std::env::var_os("CALIPER_SMALL_DISK").expect("a small disk"));
    let ballast = disk.join("ballast");
    let root = disk.join(format!("set-{}", std::process::id()));
    let r = Recorder::open(config(&root, &["front", "wrist"])).unwrap();
    let _rig = Rig::new(&r, &[]);
    let good = record(&r, "pick", 0.5);
    assert_eq!(good.faults, vec![]);

    // the disk fills up while a take is recorded
    let id = r.start("pick").unwrap();
    fill(&ballast);
    wait("the fault to show", || {
        r.takes().iter().any(|t| t.id == id && !t.faults.is_empty())
    });
    // the arm's side goes on at once, whatever the disk does
    let t = Instant::now();
    r.arm().reading(t, t, &[0.0, 0.0]);
    assert!(t.elapsed() < Duration::from_millis(5));
    let bad = r.stop().unwrap();
    assert!(bad.faults.iter().any(|f| f.source == "disk"), "{bad:?}");
    assert!(r.keep(id, false).is_err());

    // no room to save the good one either: it says so, and stays
    r.keep(good.id, false).unwrap();
    let state = |id| r.takes().into_iter().find(|t| t.id == id).unwrap().state;
    wait("the save to end", || state(good.id) != State::Saving);
    assert!(
        matches!(state(good.id), State::Failed { .. }),
        "{:?}",
        state(good.id)
    );

    // room again: it is kept after all
    std::fs::remove_file(&ballast).unwrap();
    r.discard(id).unwrap();
    r.keep(good.id, false).unwrap();
    assert_eq!(saved(&r, good.id), 0);
    let next = record(&r, "pick", 0.3);
    assert_eq!(next.faults, vec![]);
    drop(r);
    check_whole(&root);
}

fn fill(ballast: &Path) {
    use std::io::Write;
    let mut f = std::fs::File::create(ballast).unwrap();
    for size in [1 << 16, 1 << 12, 1 << 9, 1] {
        while f.write_all(&vec![0; size]).is_ok() {}
    }
    let _ = f.sync_all();
}
