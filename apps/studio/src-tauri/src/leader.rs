//! The leader arm: a second SO-101, moved by hand, that the connected arm
//! follows.
//!
//! It has a thread and a port of its own, and is only ever read
//! ([`So101Leader`] cannot write). The thread leaves the newest reading where the
//! arm's session thread picks it up ([`LeaderFeed`]): the lock between them is
//! held for a copy and nothing else, so a leader that hangs never holds up the
//! arm, or a Stop.
//!
//! The thread ends when it is told to, when the leader is gone, or when nobody
//! holds its feed any more (the arm's session ended).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use caliper::hal::{calibrate_virtual, LeaderReading, So101Calibration, So101Leader, VirtualArm};
use serde::Serialize;
use serde_json::{json, Value};

/// The port name that stands for the virtual leader.
pub(crate) const VIRTUAL_LEADER: &str = "virtual-leader";

/// Time between reads: 100 Hz, if the bus keeps up.
const PERIOD: Duration = Duration::from_millis(10);

/// A leader not heard from for this long is not there: what it showed last is
/// not where the hand is now.
pub(crate) const SILENT: Duration = Duration::from_millis(150);

/// Reads failing in a row before the thread gives up.
const MAX_FAILED_READS: u32 = 10;

/// How fast the made-up hand gets to where it should be, °/s.
const HAND_DEG_PER_S: f64 = 60.0;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the thread leaves for whoever follows.
#[derive(Clone, Debug, Default)]
struct Newest {
    /// The newest reading, when it was asked for, and the reads a second.
    reading: Option<(Instant, LeaderReading, f64)>,
    /// Why there will be no more.
    lost: Option<Arc<str>>,
}

/// The leader as the arm's session has it.
#[derive(Clone)]
pub(crate) struct LeaderFeed {
    newest: Arc<Mutex<Newest>>,
    pub(crate) port: Arc<str>,
    /// What a dataset is told of it: its calibration and its servos' settings.
    pub(crate) facts: Arc<Value>,
    /// The thread goes on while somebody holds this.
    _wanted: Arc<()>,
}

impl LeaderFeed {
    /// Where the hand holds the leader now, or why nobody can say.
    pub(crate) fn newest(&self, now: Instant) -> Result<LeaderReading, String> {
        let n = lock(&self.newest).clone();
        if let Some(why) = n.lost {
            return Err(format!("it is gone ({why}): connect it again"));
        }
        let (at, reading, _) = n.reading.ok_or("nothing has come from it yet")?;
        let age = now.saturating_duration_since(at);
        if age > SILENT {
            return Err(format!(
                "nothing came from it for {:.2} s",
                age.as_secs_f64()
            ));
        }
        if let Some(on) = reading.held() {
            return Err(format!(
                "its torque is on ({on}), so it cannot be moved by hand: let go of it in the \
                 program that holds it, or unplug its power for a moment"
            ));
        }
        Ok(reading)
    }

    /// Reads a second.
    pub(crate) fn hz(&self) -> f64 {
        lock(&self.newest).reading.map_or(0.0, |r| r.2)
    }

    /// A feed nobody fills but the test.
    #[cfg(test)]
    pub(crate) fn by_hand() -> Self {
        Self {
            newest: Arc::default(),
            port: "by-hand".into(),
            facts: Arc::new(json!({})),
            _wanted: Arc::new(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn put(&self, at: Instant, reading: LeaderReading) {
        lock(&self.newest).reading = Some((at, reading, 100.0));
    }
}

/// The leader's thread. Dropped, it ends, and the port is free.
pub(crate) struct Leader {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Leader {
    /// The leader on the serial port at `path`, whose motors must hold `cal`.
    pub(crate) fn open(path: &str, cal: So101Calibration) -> Result<(Self, LeaderFeed), String> {
        let arm = So101Leader::open(path, cal).map_err(|e| e.to_string())?;
        Self::start(arm, path, None)
    }

    /// The virtual leader, and the hand that moves it.
    pub(crate) fn open_virtual(v: &VirtualLeader) -> Result<(Self, LeaderFeed), String> {
        let arm = So101Leader::virtual_so101(&v.arm, v.cal).map_err(|e| e.to_string())?;
        Self::start(arm, VIRTUAL_LEADER, Some(v.clone()))
    }

    fn start(
        mut arm: So101Leader,
        port: &str,
        hand: Option<VirtualLeader>,
    ) -> Result<(Self, LeaderFeed), String> {
        let calibration = arm.calibration().to_calibration().to_json();
        let calibration: Value = serde_json::from_str(&calibration).map_err(|e| e.to_string())?;
        let settings = arm.read_settings().map_err(|e| e.to_string())?;
        let feed = LeaderFeed {
            newest: Arc::default(),
            port: port.into(),
            facts: Arc::new(json!({"calibration": calibration, "servos": settings})),
            _wanted: Arc::new(()),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let (theirs, newest) = (stop.clone(), feed.newest.clone());
        let wanted = Arc::downgrade(&feed._wanted);
        let thread = std::thread::Builder::new()
            .name("caliper-leader".into())
            .spawn(move || run(arm, hand, &newest, &theirs, &wanted))
            .map_err(|e| format!("failed to start the leader's thread: {e}"))?;
        let thread = Some(thread);
        Ok((Self { stop, thread }, feed))
    }
}

impl Drop for Leader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(
    mut arm: So101Leader,
    hand: Option<VirtualLeader>,
    newest: &Mutex<Newest>,
    stop: &AtomicBool,
    wanted: &Weak<()>,
) {
    let begun = Instant::now();
    let mut last = begun;
    let mut failed = 0;
    let mut rate = crate::hw::RateMeter::default();
    while !stop.load(Ordering::Acquire) && wanted.strong_count() > 0 {
        let now = Instant::now();
        if let Some(hand) = &hand {
            let dt = now.duration_since(last).as_secs_f64().min(0.1);
            hand.step((now - begun).as_secs_f64(), dt);
        }
        last = now;
        match arm.read() {
            Ok(r) => {
                failed = 0;
                lock(newest).reading = Some((now, r, rate.tick(now)));
            }
            Err(e) => {
                failed += 1;
                if failed >= MAX_FAILED_READS {
                    lock(newest).lost = Some(e.to_string().into());
                    return;
                }
            }
        }
        std::thread::sleep(PERIOD.saturating_sub(now.elapsed()));
    }
}

/// The virtual leader, kept by the app: the same arm each time it is connected.
#[derive(Clone)]
pub(crate) struct VirtualLeader {
    pub(crate) arm: VirtualArm,
    pub(crate) cal: So101Calibration,
    /// Where a test holds it, degrees from each joint's middle; `None`: the
    /// made-up hand moves it.
    posed: Arc<Mutex<Option<[f64; 6]>>>,
}

impl VirtualLeader {
    pub(crate) fn new() -> Result<Self, String> {
        let arm = VirtualArm::so101_leader();
        let cal =
            calibrate_virtual(&arm).map_err(|e| format!("calibrating the virtual leader: {e}"))?;
        Ok(Self {
            arm,
            cal,
            posed: Arc::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn pose(&self, deg: [f64; 6]) {
        *lock(&self.posed) = Some(deg);
    }

    /// `dt` s with the hand on its way to where it is at `t`.
    fn step(&self, t: f64, dt: f64) {
        let to = lock(&self.posed).unwrap_or_else(|| hand_at(t));
        for (slot, deg) in to.into_iter().enumerate() {
            self.arm.hand_to(slot, deg, HAND_DEG_PER_S);
        }
        self.arm.step(dt);
    }
}

/// How long the made-up hand takes for its round, s.
const ROUND_S: f64 = 24.0;

/// Where the made-up hand is at `t` s: every joint swings about a pose with room
/// around it, the gripper opens and closes twice a round. Slow enough that an
/// arm at the default jog speed can catch up with it. Degrees from each joint's
/// middle.
fn hand_at(t: f64) -> [f64; 6] {
    // the middle of the swing, how far to each side, and swings a round
    const SWINGS: [(f64, f64, f64); 6] = [
        (0.0, 35.0, 1.0),
        (-20.0, 12.0, 2.0),
        (15.0, 15.0, 2.0),
        (25.0, 15.0, 3.0),
        (0.0, 30.0, 1.0),
        (6.0, 22.0, 2.0),
    ];
    SWINGS.map(|(mid, swing, times)| {
        mid + swing * (std::f64::consts::TAU * times * t / ROUND_S).sin()
    })
}

/// Where LeRobot keeps leaders' calibrations, and what is there.
#[derive(Serialize, Clone, Debug, Default, PartialEq)]
pub struct LeaderFilesDto {
    /// The folder to begin looking in, if there is one.
    pub(crate) folder: Option<PathBuf>,
    pub(crate) files: Vec<PathBuf>,
}

/// The leaders' calibration files in LeRobot's folders. `env` as LeRobot reads
/// it: its own two variables, then Hugging Face's, then the cache in `home`.
pub(crate) fn calibration_files(
    home: &Path,
    env: impl Fn(&str) -> Option<PathBuf>,
) -> LeaderFilesDto {
    let root = env("HF_LEROBOT_CALIBRATION").unwrap_or_else(|| {
        env("HF_LEROBOT_HOME")
            .unwrap_or_else(|| {
                env("HF_HOME")
                    .unwrap_or_else(|| home.join(".cache/huggingface"))
                    .join("lerobot")
            })
            .join("calibration")
    });
    let mut found = LeaderFilesDto::default();
    // (LeRobot's name for it now, and the one before)
    for kind in ["so_leader", "so101_leader"] {
        let folder = root.join("teleoperators").join(kind);
        let Ok(entries) = std::fs::read_dir(&folder) else {
            continue;
        };
        found.files.extend(
            entries
                .filter_map(|e| Some(e.ok()?.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "json")),
        );
        found.folder.get_or_insert(folder);
    }
    found.files.sort();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(torque: bool) -> LeaderReading {
        LeaderReading {
            units: [0.0; 6],
            torque_on: [false, false, torque, false, false, false],
        }
    }

    #[test]
    fn a_feed_says_why_there_is_nothing_to_follow() {
        let f = LeaderFeed::by_hand();
        let now = Instant::now() + Duration::from_secs(1);
        assert!(f.newest(now).unwrap_err().contains("nothing has come"));
        f.put(now - Duration::from_millis(140), reading(false));
        assert_eq!(f.newest(now), Ok(reading(false)));
        f.put(now - Duration::from_millis(160), reading(false));
        assert!(f.newest(now).unwrap_err().contains("for 0.16 s"));
        f.put(now, reading(true));
        let why = f.newest(now).unwrap_err();
        assert!(why.contains("torque is on (elbow_flex)"), "{why}");
        lock(&f.newest).lost = Some("no answer".into());
        assert!(f.newest(now).unwrap_err().contains("gone (no answer)"));
    }

    fn wait_for(what: &str, f: impl Fn() -> bool) {
        let begun = Instant::now();
        while !f() {
            assert!(begun.elapsed() < Duration::from_secs(8), "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    // The thread reads the leader and never writes; unplugged, it says so and
    // ends; with nobody left to follow, it ends too.
    #[test]
    fn the_thread_reads_until_the_leader_or_the_follower_is_gone() {
        let v = VirtualLeader::new().unwrap();
        let writes = v.arm.stats().writes;
        let (leader, feed) = Leader::open_virtual(&v).unwrap();
        wait_for("a reading", || feed.newest(Instant::now()).is_ok());
        let first = feed.newest(Instant::now()).unwrap();
        wait_for("the hand to move", || {
            feed.newest(Instant::now()).is_ok_and(|r| r != first)
        });
        let alive = |l: &Leader| !l.thread.as_ref().unwrap().is_finished();
        assert!(alive(&leader));
        drop(feed);
        wait_for("nobody wants it", || !alive(&leader));
        let (leader, feed) = Leader::open_virtual(&v).unwrap();
        v.arm.set_plugged(2, false);
        wait_for("it is lost", || {
            feed.newest(Instant::now())
                .is_err_and(|e| e.contains("connect it again"))
        });
        wait_for("it ends", || !alive(&leader));
        assert_eq!(v.arm.stats().writes, writes, "a leader is only read");
    }

    // The hand uses every joint, both ways, and takes the arm nowhere it would
    // hit itself or the table.
    #[test]
    fn the_made_up_hand_keeps_the_arm_clear() {
        let v = VirtualLeader::new().unwrap();
        let mut l = So101Leader::virtual_so101(&v.arm, v.cal).unwrap();
        let mut poses = Vec::new();
        for k in 0..=(ROUND_S * 10.0) as usize {
            *lock(&v.posed) = Some(hand_at(k as f64 / 10.0));
            v.step(0.0, if k == 0 { 5.0 } else { 0.1 });
            poses.push(l.read().unwrap().units);
        }
        for j in 0..6 {
            let (lo, hi) = poses.iter().fold((f64::MAX, f64::MIN), |(lo, hi), u| {
                (lo.min(u[j]), hi.max(u[j]))
            });
            assert!(hi - lo > 20.0, "joint {j}: {lo}..{hi}");
        }
        // as the follower takes them
        let q: Vec<Vec<f64>> = poses
            .iter()
            .map(|u| v.cal.lerobot_to_joint_rad(u).to_vec())
            .collect();
        for w in q.windows(2) {
            for (a, b) in w[0].iter().zip(&w[1]) {
                let speed = ((b - a) / 0.1).abs().to_degrees();
                assert!(speed < 30.0, "{speed}°/s: an arm could not catch up");
            }
        }
        let p = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../oracle/fixtures/robots/so101.urdf"
        ));
        let model = caliper::model::Model::from_urdf(&p).unwrap();
        // twice a second, touching neither itself nor the table (all of the round
        // passed `path_collision` once, its 10 mm of margin included: too slow
        // for every run)
        let rules = crate::ArmRules::new(&model).unwrap();
        for (k, q) in q.iter().step_by(5).enumerate() {
            rules
                .start(q)
                .unwrap_or_else(|e| panic!("{} s: {e}", k as f64 / 2.0));
        }
    }

    #[test]
    fn lerobots_folders_are_searched_for_calibrations() {
        let home = std::env::temp_dir().join(format!(
            "caliper-leader-files-{}-{:?}",
            std::process::id(),
            Instant::now()
        ));
        let none = |_: &str| None;
        assert_eq!(calibration_files(&home, none), LeaderFilesDto::default());
        let at = |root: &Path, kind: &str, name: &str| {
            let folder = root.join("teleoperators").join(kind);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join(name), "{}").unwrap();
            folder
        };
        let cache = home.join(".cache/huggingface/lerobot/calibration");
        let old = at(&cache, "so101_leader", "mine.json");
        at(&cache, "so101_leader", "notes.txt");
        let found = calibration_files(&home, none);
        assert_eq!(found.folder.as_deref(), Some(old.as_path()));
        assert_eq!(found.files, vec![old.join("mine.json")]);
        let new = at(&cache, "so_leader", "desk.json");
        let found = calibration_files(&home, none);
        assert_eq!(found.folder.as_deref(), Some(new.as_path()));
        assert_eq!(
            found.files,
            vec![old.join("mine.json"), new.join("desk.json")]
        );
        // moved by LeRobot's own variables
        let other = home.join("elsewhere");
        let there = at(&other.join("calibration"), "so_leader", "a.json");
        let env = |k: &str| (k == "HF_LEROBOT_HOME").then(|| other.clone());
        assert_eq!(
            calibration_files(&home, env).files,
            vec![there.join("a.json")]
        );
    }
}
