//! The hardware session (0.5): one SO-101, real or virtual, on a Feetech bus.
//!
//! One thread owns the backend, and with it the port. It reads the arm about 100
//! times a second, mirrors it onto the loaded model, and serves the commands'
//! requests between reads, so no lock is ever held across a bus transaction. The
//! frames come from the RAW joint values, unclamped: a joint past its limit shows
//! where it is.
//!
//! Nothing here moves the arm. The torque can be turned on (the arm holds where it
//! is) or off (limp), and Stop holds and latches; motion waits for the safety layer.
//! Disconnecting leaves the arm as it is: holding if the torque is on. Whether it
//! holds is read from the motors themselves (at connect, after every request, and
//! twice a second), not inferred: an arm a previous session left holding, an arm
//! held by Stop, a motor that reset on a voltage dip all show as they are.
//!
//! The virtual SO-101 runs in wall-clock time: the thread advances it by the time
//! that passed, so it takes the same path a real arm does. It lives in the app's
//! state, not the session, so it is the same arm across reconnects.
//!
//! The joint values are the calibration's (degrees about the middle of each
//! recorded range, as radians), fed to the model unchanged, as LeRobot feeds them
//! to its URDF kinematics. Each joint's sign on a real arm is a bring-up check.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use caliper::hal::{
    calibrate_virtual, check_so101_model, diagnose, diagnose_port, serial_ports, Calibration,
    FeetechBackend, FeetechBus, HwReport, HwSeverity, ServoReading, So101Calibration, VirtualArm,
    SO101_MOTORS,
};
use caliper::model::Model;
use std::path::PathBuf;

use crate::hw_link::{CalibDto, CheckDto, HandTo, JogDto, LeaderDto, Link, LinkState};
use crate::leader::{Leader, LeaderFeed, LeaderFilesDto, VirtualLeader, VIRTUAL_LEADER};
use crate::pilot::{PolicyDto, PolicyFeed};
use serde::{Deserialize, Serialize};
use tauri::Manager;

use crate::AppState;

/// The port name that stands for the virtual SO-101.
pub(crate) const VIRTUAL: &str = "virtual";

/// Time between reads: 100 Hz, if the bus keeps up.
const PERIOD: Duration = Duration::from_millis(10);
/// Every how many reads a state event goes out (about 33 Hz).
const EMIT_EVERY: u64 = 3;
/// Every how many reads the calibration's recording or check samples (about
/// 20 Hz): often enough that no hand turns a joint half a turn between two.
const SAMPLE_EVERY: u64 = 5;
/// Reads failing in a row before the session gives up: one is a glitch, ten
/// (about 0.1 s) is a motor gone.
const MAX_FAILED_READS: u32 = 10;
/// How often the motors' torque flags are read, besides right after a request.
const TORQUE_EVERY: Duration = Duration::from_millis(500);
/// How long a command waits for the thread; a doctor with motors missing searches
/// every baud rate.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

// ===== wire types =====

/// One motor's state, for the motors panel.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MotorDto {
    id: u8,
    name: String,
    /// Raw encoder position, steps.
    position: i64,
    /// Load, in the servo's own units (±1000 is its torque limit).
    load: i64,
    /// Supply voltage, V.
    voltage: f64,
    temperature_c: i64,
    /// The alarms the servo reports: "voltage", "encoder", "overheating", "overload".
    alarms: Vec<&'static str>,
    /// The motor's torque flag, as last read; `None` until it has been read.
    torque_on: Option<bool>,
}

impl From<&ServoReading> for MotorDto {
    fn from(r: &ServoReading) -> Self {
        let a = r.alarms;
        let alarms = [
            (a.voltage(), "voltage"),
            (a.encoder(), "encoder"),
            (a.overheating(), "overheating"),
            (a.overload(), "overload"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect();
        MotorDto {
            id: r.id,
            name: SO101_MOTORS
                .get(usize::from(r.id).wrapping_sub(1))
                .map_or_else(|| format!("id {}", r.id), |n| n.to_string()),
            position: r.position,
            load: r.load,
            voltage: r.voltage_dv as f64 / 10.0,
            temperature_c: r.temperature_c,
            alarms,
            torque_on: None,
        }
    }
}

/// A hardware doctor finding, as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HwFindingDto {
    code: String,
    /// "error" | "warn" | "info"
    severity: &'static str,
    motor: Option<String>,
    message: String,
    fix_hint: Option<String>,
}

/// A finding for a doctor that could not run at all.
pub(crate) fn finding_h001(message: String) -> HwFindingDto {
    HwFindingDto {
        code: "H001".into(),
        severity: "error",
        motor: None,
        message,
        fix_hint: None,
    }
}

pub(crate) fn findings_dto(r: HwReport) -> Vec<HwFindingDto> {
    r.findings
        .into_iter()
        .map(|f| HwFindingDto {
            code: f.code,
            severity: match f.severity {
                HwSeverity::Error => "error",
                HwSeverity::Warn => "warn",
                HwSeverity::Info => "info",
            },
            motor: f.motor,
            message: f.message,
            fix_hint: f.fix_hint,
        })
        .collect()
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwStateEvent {
    session_id: u64,
    tick: u64,
    t: f64,
    /// "arm" | "uncalibrated" | "calibrating": only a calibrated arm has a pose.
    link: &'static str,
    /// Joint values, rad, in the model's order (the SO-101's six); `None`
    /// without a calibration.
    pub(crate) q: Option<Vec<f64>>,
    qd: Option<Vec<f64>>,
    /// Column-major world matrices of the model's frames at `q`, unclamped.
    frames: Option<Vec<[f64; 16]>>,
    motors: Vec<MotorDto>,
    /// Some motor's torque is on, as the motors last said, or not known (a
    /// failed read): the arm (or part of it) holds, or may. Stop and an arm left
    /// holding by a previous session hold too.
    holding: bool,
    /// Torque on went through and Stop has not latched since: the state in which
    /// motion commands, when there are any, are accepted.
    pub(crate) enabled: bool,
    estopped: bool,
    /// Torque On now keeps the torque on: this app has held the arm since its
    /// own torque-on, this session or the one before (no limp window).
    keeps_hold: bool,
    /// Reads per second achieved over the last second.
    pub(crate) read_hz: f64,
    /// State reads that failed this session, retries and all: how good the link is.
    pub(crate) read_errors: u64,
    /// The recording, while calibrating.
    calib: Option<CalibDto>,
    /// The calibration check, while one runs.
    check: Option<CheckDto>,
    /// The file the session's calibration is in, once it is in one.
    file: Option<String>,
    /// The calibration is only in its autosave, not saved where the user chose.
    unsaved: bool,
    /// Something to know that is not the last request's error (the arm left
    /// uncalibrated, an autosave that failed).
    notice: Option<String>,
    /// The jog, once a calibrated arm has been read.
    jog: Option<JogDto>,
    /// The leader arm, if one is connected, and how following it goes.
    leader: Option<LeaderDto>,
    /// The policy, if one is loaded, and how running it goes.
    pub(crate) policy: Option<PolicyDto>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwEndedEvent {
    session_id: u64,
    /// "stopped" | "superseded" | "error: <detail>".
    reason: String,
    /// What the doctor found on the way out of a failed session; empty otherwise.
    findings: Vec<HwFindingDto>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwPortDto {
    /// The path to connect to, or "virtual".
    name: String,
    description: Option<String>,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwConnectReq {
    /// A serial port's path, or "virtual".
    port: String,
    /// The arm's LeRobot calibration file (ignored for the virtual arm).
    calibration: Option<String>,
}

/// A connect's outcome. A refused connect is not an error: it carries what the
/// doctor found, which is the point of trying.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwConnectDto {
    pub(crate) session_id: Option<u64>,
    error: Option<String>,
    findings: Vec<HwFindingDto>,
}

// ===== the session =====

/// Where state goes: Tauri events in the app, a collector in tests.
pub(crate) trait HwEmitter: Send + 'static {
    fn state(&self, ev: &HwStateEvent);
    fn ended(&self, ev: &HwEndedEvent);
}

struct TauriEmitter(tauri::AppHandle);
impl HwEmitter for TauriEmitter {
    fn state(&self, ev: &HwStateEvent) {
        let _ = tauri::Emitter::emit(&self.0, "hw://state", ev);
    }
    fn ended(&self, ev: &HwEndedEvent) {
        let _ = tauri::Emitter::emit(&self.0, "hw://ended", ev);
    }
}

/// Where the session sends a copy of a run's log: `None` unless it is the
/// plan loaded.
#[derive(Clone, Debug)]
pub(crate) struct LogOut(pub(crate) mpsc::Sender<Option<crate::jog::RunLog>>);

impl PartialEq for LogOut {
    // requests compare by what they ask (Stop is told apart so): where an
    // answer goes is no part of that
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Where the session sends the pose its gate last read: `None` before its
/// first read (no gate).
#[derive(Clone, Debug)]
pub(crate) struct PoseOut(pub(crate) mpsc::Sender<Option<Vec<f64>>>);

impl PartialEq for PoseOut {
    // as [`LogOut`]: where an answer goes is no part of what is asked
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Where the session sends its soft limits: `None` while it cannot jog (no
/// gate).
#[derive(Clone, Debug)]
pub(crate) struct LimitsOut(pub(crate) mpsc::Sender<Option<Vec<(f64, f64)>>>);

impl PartialEq for LimitsOut {
    // as [`PoseOut`]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Where the session sends its arm's calibration.
#[derive(Clone, Debug)]
pub(crate) struct CalibrationOut(pub(crate) mpsc::Sender<caliper::hal::So101Calibration>);

impl PartialEq for CalibrationOut {
    // as [`PoseOut`]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Where the session sends what a dataset has to know of its arm.
#[derive(Clone, Debug)]
pub(crate) struct FactsOut(pub(crate) mpsc::Sender<crate::rec::ArmFacts>);

impl PartialEq for FactsOut {
    // as [`PoseOut`]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The recorder's end of the arm, and the calibration its dataset is tied to.
#[derive(Clone)]
pub(crate) struct Tap(
    pub(crate) caliper_record::ArmTap,
    pub(crate) serde_json::Value,
);

impl PartialEq for Tap {
    // as [`PoseOut`]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for Tap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Tap")
    }
}

/// A policy, for the session to run.
#[derive(Clone)]
pub(crate) struct Driver(pub(crate) PolicyFeed);

impl PartialEq for Driver {
    // as a leader's
    fn eq(&self, _: &Self) -> bool {
        false
    }
}

impl std::fmt::Debug for Driver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Driver")
    }
}

/// The leader's newest reading, for the session to follow.
#[derive(Clone)]
pub(crate) struct Lead(pub(crate) LeaderFeed);

impl PartialEq for Lead {
    // a request is compared by tests, never by its feed
    fn eq(&self, _: &Self) -> bool {
        false
    }
}

impl std::fmt::Debug for Lead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lead({})", self.0.port)
    }
}

/// What a command asks of the session thread.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum HwRequest {
    /// The arm's calibration and its servos' settings, sent to `out`. Only
    /// reads.
    ArmFacts {
        out: FactsOut,
    },
    /// Report every reading and every goal to a recorder (`None`: no more).
    /// While one listens, the calibration cannot change.
    Record {
        tap: Option<Tap>,
    },
    /// Hold where the arm is.
    TorqueOn,
    /// Take over the hold this app keeps (the torque kept on): refused, with
    /// nothing written, when it is no longer there (never the torque cycle).
    TorqueKeep,
    /// Let go: the arm goes limp.
    TorqueOff,
    /// Hold and latch until cleared.
    Stop,
    ClearStop,
    /// Run the hardware doctor (the torque must be off).
    Doctor,
    /// Calibrate: the arm goes limp; what the motors held is kept to restore.
    CalibrateStart,
    /// Every joint held in the middle of its travel: recording starts (again).
    CalibrateMiddle,
    /// Every joint taken to both stops: the calibration is written, kept in a
    /// new file named with `stamp` (the UI's local time), and connected.
    CalibrateFinish {
        stamp: String,
    },
    /// Give up: the motors get back what they held.
    CalibrateCancel,
    /// Save the session's calibration where the user chose.
    CalibrationSave {
        path: PathBuf,
    },
    /// Write a calibration file to an uncalibrated arm's motors.
    CalibrationWrite {
        path: PathBuf,
    },
    /// The calibration check: the arm goes limp; each joint to both stops.
    CheckStart,
    /// Every joint has been to both stops: the rows are final.
    CheckDone,
    CheckEnd,
    /// The virtual arm's hand takes a joint to a stop or the middle.
    Hand {
        slot: usize,
        to: HandTo,
    },
    LetGo {
        slot: usize,
    },
    /// Hold-to-run: joint `joint` turns `dir` (±1) while presses of `hold`
    /// keep coming (a press not renewed within the heartbeat ends). Holds are
    /// numbered upward by the UI; one let go of, or ended, stays over.
    Jog {
        hold: u64,
        joint: usize,
        dir: i8,
    },
    /// Hold-to-run "go to": every arm joint heads for `target` (rad, one per
    /// joint; the gripper is left as it is) on one straight line while presses
    /// of `hold` keep coming. Released by [`JogRelease`](Self::JogRelease).
    MoveTo {
        hold: u64,
        target: Vec<f64>,
    },
    /// A plan to run on the arm; nothing moves. `samples`: one pose per `dt`
    /// s (rad, one per joint); `drive`: the joints it moves, the others kept.
    /// Replaces the plan loaded. Refused while anything is held.
    RunLoad {
        id: u64,
        samples: Vec<Vec<f64>>,
        dt: f64,
        drive: Vec<bool>,
        /// How far open the gripper may be held at each pose, rad
        /// ([`crate::gripper_room`]); empty when the plan does not drive it.
        room: Vec<f64>,
    },
    /// The pose the arm was last read at, sent to `out`.
    Measured {
        out: PoseOut,
    },
    /// The arm's calibration as the session has it, sent to `out`: nothing is
    /// read from the arm.
    Calibration {
        out: CalibrationOut,
    },
    /// Each joint's soft limits, rad, sent to `out`: where a plan's load holds
    /// the joints it drives.
    SoftLimits {
        out: LimitsOut,
    },
    /// A copy of what the run of plan `id` did while held, sent to `out`.
    RunReport {
        id: u64,
        out: LogOut,
    },
    /// Hold-to-run along the plan loaded as `id`, while presses of `hold` keep
    /// coming. Released by [`JogRelease`](Self::JogRelease).
    Run {
        hold: u64,
        id: u64,
    },
    /// The leader arm to follow from now on (`None`: none). Nothing moves; a
    /// following under way ends.
    Leader {
        feed: Option<Lead>,
    },
    /// Hold-to-run after the leader, while presses of `hold` keep coming: first
    /// to its pose at the jog speed, then with it. A press may change the speed
    /// (°/s). Released by [`JogRelease`](Self::JogRelease).
    Follow {
        hold: u64,
        speed_deg: f64,
    },
    /// The policy to run from now on (`None`: none). Nothing moves; a run of the one
    /// before ends.
    Policy {
        feed: Option<Driver>,
    },
    /// Hold-to-run where the policy wants the arm, while presses of `hold` keep coming,
    /// no joint faster than `speed_deg` °/s; first to where it starts, at the jog speed.
    /// Released by [`JogRelease`](Self::JogRelease).
    RunPolicy {
        hold: u64,
        speed_deg: f64,
    },
    /// Hold `hold` let go of: never refused.
    JogRelease {
        hold: u64,
    },
    /// The jog speed, °/s (the slider's range).
    JogSpeed {
        deg_per_s: f64,
    },
    /// How far past the measured gripper its goal may be when anything closes it,
    /// degrees (the slider's range). Holds for the whole session, and at once.
    Grip {
        deg: f64,
    },
    /// A joint that stopped following latched the jog: go on.
    JogClear,
}

pub(crate) type Reply = Result<Vec<HwFindingDto>, String>;
type Mailbox = mpsc::Sender<Envelope>;

/// A request on its way to the thread. Until the thread takes it the caller can
/// withdraw it, so a request whose caller gave up is never carried out late.
pub(crate) struct Envelope {
    req: HwRequest,
    /// QUEUED, then TAKEN by the thread or WITHDRAWN by the caller, never both
    state: Arc<AtomicU8>,
    reply: mpsc::Sender<Reply>,
}

const QUEUED: u8 = 0;
const TAKEN: u8 = 1;
const WITHDRAWN: u8 = 2;

impl Envelope {
    /// The thread's claim: false if the caller withdrew it first.
    fn take(&self) -> bool {
        self.state
            .compare_exchange(QUEUED, TAKEN, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

fn not_connected() -> String {
    "the arm is not connected".to_string()
}

pub(crate) struct HwSession {
    pub(crate) id: u64,
    /// The app's memory of a Stop on this session's kind of arm (see
    /// [`stop_memo_for`]): set by the Stop command itself, before the request
    /// is queued, so a Stop the session's last drain misses is still kept.
    stop_memo: Option<Arc<AtomicBool>>,
    /// The port it was connected on; empty in tests that made it by hand.
    port: String,
    mailbox: Mailbox,
    stop: Arc<AtomicBool>,
    superseded: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HwSession {
    /// Start reading `backend` on its own thread, mirrored onto `model`, which must
    /// be the SO-101's.
    #[cfg(test)]
    pub(crate) fn start<E: HwEmitter>(
        backend: FeetechBackend,
        model: Arc<Model>,
        emitter: E,
    ) -> Result<Self, String> {
        Self::start_watched(
            LinkState::new(Link::Arm(backend), None, None, None),
            model,
            None,
            emitter,
        )
    }

    /// As [`start`](Self::start), ending when `robot` (the app's robot
    /// generation, and the one `model` is) moves on: the arm is mirrored onto
    /// the robot it connected with, not onto a robot loaded since.
    pub(crate) fn start_watched<E: HwEmitter>(
        link: LinkState,
        model: Arc<Model>,
        robot: Option<RobotWatch>,
        emitter: E,
    ) -> Result<Self, String> {
        check_model(&model)?;
        let id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let (mailbox, inbox) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let superseded = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let flags = (stop.clone(), superseded.clone(), dead.clone());
        let join = std::thread::Builder::new()
            .name(format!("hw-{id}"))
            .spawn(move || {
                let _awake = crate::awake::Awake::new("an arm is connected");
                run(link, model, robot, id, inbox, flags, emitter)
            })
            .map_err(|e| format!("failed to start the hardware thread: {e}"))?;
        Ok(HwSession {
            id,
            stop_memo: None,
            port: String::new(),
            mailbox,
            stop,
            superseded,
            dead,
            join: Some(join),
        })
    }

    pub(crate) fn is_alive(&self) -> bool {
        !self.dead.load(Ordering::Acquire)
    }

    /// A handle for sending requests without holding the session.
    pub(crate) fn requester(&self) -> Requester {
        Requester(self.mailbox.clone())
    }

    /// End the session; the arm is left as it is.
    pub(crate) fn end(mut self, superseded: bool) {
        self.superseded.store(superseded, Ordering::Relaxed);
        // Release: the thread that sees `stop` sees `superseded` too
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for HwSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Sends one request to a session's thread and waits for its answer.
#[derive(Clone)]
pub(crate) struct Requester(Mailbox);

impl Requester {
    pub(crate) fn ask(&self, req: HwRequest) -> Reply {
        self.ask_within(req, REQUEST_TIMEOUT)
    }

    fn ask_within(&self, req: HwRequest, timeout: Duration) -> Reply {
        let is_stop = req == HwRequest::Stop;
        let (reply, rx) = mpsc::channel();
        let state = Arc::new(AtomicU8::new(QUEUED));
        self.0
            .send(Envelope {
                req,
                state: state.clone(),
                reply,
            })
            .map_err(|_| not_connected())?;
        match rx.recv_timeout(timeout) {
            Ok(r) => r,
            // the session ended with the request still queued
            Err(RecvTimeoutError::Disconnected) => Err(not_connected()),
            // a late Stop still holds the arm, as asked: it stays queued
            Err(RecvTimeoutError::Timeout) if is_stop => Err(
                "the arm did not answer in time; the Stop stays queued and holds the arm \
                 when it gets through"
                    .into(),
            ),
            Err(RecvTimeoutError::Timeout) => {
                let withdrawn = state
                    .compare_exchange(QUEUED, WITHDRAWN, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok();
                if withdrawn {
                    return Err("the arm did not answer in time; nothing was done".into());
                }
                // the thread has it: wait for what it did
                rx.recv().unwrap_or_else(|_| Err(not_connected()))
            }
        }
    }
}

fn check_model(model: &Model) -> Result<(), String> {
    check_so101_model(&model.joint_names).map_err(|e| {
        format!("the loaded robot is not the SO-101 this arm needs ({e}): load the SO-101 first")
    })
}

/// Reads per second over a sliding second.
#[derive(Default)]
pub(crate) struct RateMeter(std::collections::VecDeque<Instant>);

impl RateMeter {
    pub(crate) fn tick(&mut self, now: Instant) -> f64 {
        self.0.push_back(now);
        while self
            .0
            .front()
            .is_some_and(|&t| now.duration_since(t) > Duration::from_secs(1))
        {
            self.0.pop_front();
        }
        self.0.len() as f64
    }
}

/// The app's robot generation, and the one a session's model is.
pub(crate) type RobotWatch = (Arc<std::sync::atomic::AtomicU64>, u64);

fn run<E: HwEmitter>(
    mut link: LinkState,
    model: Arc<Model>,
    robot: Option<RobotWatch>,
    session_id: u64,
    inbox: mpsc::Receiver<Envelope>,
    (stop, superseded, dead): (Arc<AtomicBool>, Arc<AtomicBool>, Arc<AtomicBool>),
    emitter: E,
) {
    let origin = Instant::now();
    let mut last = origin;
    let mut rate = RateMeter::default();
    let mut reads = 0u64;
    let mut failed = 0u32;
    let mut read_errors = 0u64;
    let mut torque: Vec<Option<bool>> = vec![None; 6];
    // each motor's torque as last read off (a trip, or the arm limp): a
    // failed read does not forget it
    let mut off = vec![false; 6];
    let mut torque_due = Instant::now(); // read at once
                                         // the jog's clock: the time between two of its ticks, stalls and all
    let mut jog_at = Instant::now();
    link.set_model_limits(model.limits.clone());
    let reason = loop {
        if stop.load(Ordering::Acquire) {
            break if superseded.load(Ordering::Relaxed) {
                "superseded".to_string()
            } else {
                "stopped".to_string()
            };
        }
        // another robot was loaded: this arm is not mirrored onto it
        if robot
            .as_ref()
            .is_some_and(|(now, mine)| now.load(Ordering::Acquire) != *mine)
        {
            break "superseded".to_string();
        }
        let started = Instant::now();
        if torque_read_due(started, torque_due, link.moving()) {
            torque_due = next_torque_read(&mut link, &mut torque, &mut off);
        }
        serve_queued(&inbox, &stop, |req| {
            link.set_all_hold(all_hold(&off));
            let r = link.serve(req, holding(&torque));
            // what it did, read back before the answer: the next request (a
            // doctor right behind a torque on) and the next state both see it
            torque_due = next_torque_read(&mut link, &mut torque, &mut off);
            r
        });
        // the virtual arm: as much of its time as of ours
        let now = Instant::now();
        if !link.real_time() {
            let dt = now.duration_since(last).as_secs_f64().min(0.1);
            if let Err(e) = link.step(dt) {
                break format!("error: {e}");
            }
        }
        last = now;
        match link.read() {
            Ok(st) => {
                failed = 0;
                // ending (Stop's hold is still served after): no goal more
                let ending = stop.load(Ordering::Acquire)
                    || robot
                        .as_ref()
                        .is_some_and(|(now, mine)| now.load(Ordering::Acquire) != *mine);
                if let (Some(q), false, true) =
                    (&st.q, ending, jog_may_tick(link.moving(), &torque))
                {
                    let now = Instant::now();
                    // a motor known to have let go (an overload trip): no goal
                    // drives it on again
                    link.jog_tick(now.duration_since(jog_at).as_secs_f64(), q, all_hold(&off));
                    jog_at = now;
                }
                let hz = rate.tick(Instant::now());
                if reads.is_multiple_of(SAMPLE_EVERY) {
                    link.sample();
                }
                if reads.is_multiple_of(EMIT_EVERY) {
                    emitter.state(&HwStateEvent {
                        session_id,
                        tick: st.tick,
                        // a real arm's backend keeps no clock of its own
                        t: st.t.unwrap_or_else(|| origin.elapsed().as_secs_f64()),
                        link: link.link_name(),
                        frames: st.q.as_ref().map(|q| crate::frames_at(&model, q)),
                        qd: st
                            .q
                            .as_ref()
                            .map(|q| st.qd.clone().unwrap_or_else(|| vec![0.0; q.len()])),
                        q: st.q,
                        motors: st
                            .motors
                            .iter()
                            .zip(&torque)
                            .map(|(r, &t)| MotorDto {
                                torque_on: t,
                                ..MotorDto::from(r)
                            })
                            .collect(),
                        holding: holding(&torque),
                        enabled: link.is_enabled(),
                        estopped: link.is_estopped(),
                        keeps_hold: link.keeps_hold(),
                        read_hz: hz,
                        read_errors,
                        calib: link.calib(),
                        check: link.check(),
                        file: link.file(),
                        unsaved: link.unsaved(),
                        notice: link.notice(),
                        jog: link.jog(),
                        leader: link.leader(),
                        policy: link.policy(),
                    });
                }
                reads += 1;
            }
            Err(e) => {
                failed += 1;
                read_errors += 1;
                if failed >= MAX_FAILED_READS {
                    break format!("error: {e}");
                }
            }
        }
        std::thread::sleep(PERIOD.saturating_sub(started.elapsed()));
    };
    // gone for the commands now, not after the doctor: what is queued is
    // answered "not connected" at once, and nothing more can queue
    dead.store(true, Ordering::Release);
    // a Stop queued before the end is still carried out (and nothing else):
    // the loop may have seen `stop` before it got to the inbox
    serve_queued(&inbox, &AtomicBool::new(true), |req| {
        link.serve(req, holding(&torque))
    });
    drop(inbox);
    // a calibration under way is undone, whatever ended the session; one that
    // could not be undone makes this an error end, and says so in any case
    let reason = match link.close() {
        Some(left) if reason.starts_with("error") => format!("{reason}; {left}"),
        Some(left) => format!("error: {left}"),
        None => reason,
    };
    // a clean end leaves its hold for the next connect to take over (an error
    // end leaves none: the arm's state is not known)
    if !reason.starts_with("error") {
        link.leave_hold();
    }
    // a session that failed says why, as the doctor sees it
    let findings = if reason.starts_with("error") {
        link.doctor()
    } else {
        Vec::new()
    };
    emitter.ended(&HwEndedEvent {
        session_id,
        reason,
        findings,
    });
}

/// Serve what is queued. Once the session is ending only a Stop is still carried
/// out (a late hold is still the hold asked for): the rest are dropped, and
/// their callers told the arm is not connected. A request its caller withdrew
/// is passed over.
fn serve_queued(
    inbox: &mpsc::Receiver<Envelope>,
    stop: &AtomicBool,
    mut serve: impl FnMut(HwRequest) -> Reply,
) {
    while let Ok(env) = inbox.try_recv() {
        if stop.load(Ordering::Acquire) && env.req != HwRequest::Stop {
            continue;
        }
        if !env.take() {
            continue; // its caller gave up on it: not done late
        }
        let _ = env.reply.send(serve(env.req));
    }
}

/// Some motor's torque is on, or not known: what the doctor refuses, and what
/// the state shows as holding.
fn holding(torque: &[Option<bool>]) -> bool {
    torque.iter().any(|t| *t != Some(false))
}

/// No motor's torque read off: none let go by itself (an overload trip). On
/// what was last read off, not on the flags: after a trip, a failed read
/// leaves the flags unknown, and a goal written then would turn the tripped
/// motor's torque on again (in position mode, as the reverse-engineered
/// STS3215 firmware does; not yet checked on a real servo). Mid-jog the flags
/// are read every tick, before the goal ([`torque_read_due`]), so a motor that
/// let go is seen before the jog's next goal would turn it on again.
fn all_hold(off: &[bool]) -> bool {
    !off.contains(&true)
}

/// Whether to read the motors' torque flags this tick: when due, and every
/// tick while goals go out (a servo that reset on a voltage dip, or tripped,
/// is seen off before the next goal would turn it on again).
fn torque_read_due(now: Instant, due: Instant, moving: bool) -> bool {
    moving || now >= due
}

/// Whether the jog may take its step this tick: while goals go out, only on a
/// torque read that went through this tick (a failed one leaves the flags
/// unknown, and a goal would turn a servo that reset meanwhile on again). The
/// time skipped counts toward the press's heartbeat at the next step.
fn jog_may_tick(moving: bool, torque: &[Option<bool>]) -> bool {
    !moving || torque.iter().all(Option::is_some)
}

/// Read the motors' torque flags; say when to read them next. A failed read
/// leaves them unknown (which the doctor treats as holding) and is tried again
/// at the next tick, so a glitch never leaves a stale "limp" standing; `off`
/// keeps what the last good read saw off.
fn next_torque_read(b: &mut LinkState, torque: &mut [Option<bool>], off: &mut [bool]) -> Instant {
    match b.read_torque() {
        Ok(t) => {
            for ((slot, was_off), on) in torque.iter_mut().zip(off.iter_mut()).zip(t) {
                *slot = Some(on);
                *was_off = !on;
            }
            Instant::now() + TORQUE_EVERY
        }
        Err(_) => {
            torque.fill(None);
            Instant::now()
        }
    }
}

// ===== connecting =====

/// The virtual SO-101 and its calibration, made on first use and kept.
fn virtual_arm(state: &AppState) -> Result<(VirtualArm, So101Calibration), String> {
    let mut slot = state.hw_virtual.lock().map_err(|_| "state lock poisoned")?;
    if let Some(v) = slot.as_ref() {
        return Ok(v.clone());
    }
    let arm = VirtualArm::so101();
    let cal = calibrate_virtual(&arm).map_err(|e| format!("calibrating the virtual arm: {e}"))?;
    *slot = Some((arm.clone(), cal));
    Ok((arm, cal))
}

/// The arm's calibration file, checked. Read before anything is ended: a bad file
/// leaves a running session running.
fn load_calibration(path: &str) -> Result<So101Calibration, String> {
    Calibration::load(std::path::Path::new(path))
        .and_then(|c| So101Calibration::new(&c))
        .map_err(|e| format!("the calibration file {path}: {e}"))
}

/// Open the backend `req` names (a real port with `cal`), or say why not with
/// the doctor's findings.
fn open(
    req: &HwConnectReq,
    cal: Option<So101Calibration>,
    state: &AppState,
) -> Result<Result<LinkState, HwConnectDto>, String> {
    let calib_dir = state
        .calib_dir
        .lock()
        .map_err(|_| "state lock poisoned")?
        .clone();
    let refused = |error: String, findings: Vec<HwFindingDto>| {
        Ok(Err(HwConnectDto {
            session_id: None,
            error: Some(error),
            findings,
        }))
    };
    if req.port == VIRTUAL {
        let (arm, cal) = virtual_arm(state)?;
        let cache = state.hw_virtual.clone();
        let bus = FeetechBus::virtual_so101(&arm);
        return match FeetechBackend::on_bus(bus, cal, Some(&arm)) {
            Ok(b) => Ok(Ok(
                LinkState::new(Link::Arm(b), Some(arm), None, calib_dir).keeping(cache)
            )),
            // its motors hold another calibration (one cut off part-way that
            // could not be undone, say): connected uncalibrated, to calibrate
            Err((caliper::hal::Error::Calibration(_), bus)) => Ok(Ok(LinkState::new(
                Link::Uncalibrated(*bus),
                Some(arm),
                None,
                calib_dir,
            )
            .keeping(cache))),
            Err((e, bus)) => {
                let mut bus = *bus;
                let findings = diagnose(&mut bus, Some(&cal))
                    .map(findings_dto)
                    .unwrap_or_default();
                refused(e.to_string(), findings)
            }
        };
    }
    let Some(cal) = cal else {
        // no calibration: the motors' readings, to calibrate the arm or to
        // write its file to it
        return match open_uncalibrated(&req.port) {
            Ok(bus) => Ok(Ok(LinkState::new(
                Link::Uncalibrated(bus),
                None,
                None,
                calib_dir,
            ))),
            Err(e) => refused(e, findings_dto(diagnose_port(&req.port, None))),
        };
    };
    match FeetechBackend::open(&req.port, cal) {
        Ok(b) => Ok(Ok(LinkState::new(
            Link::Arm(b),
            None,
            req.calibration.as_ref().map(PathBuf::from),
            calib_dir,
        ))),
        Err(e) => refused(
            e.to_string(),
            findings_dto(diagnose_port(&req.port, Some(&cal))),
        ),
    }
}

/// The SO-101's six motors on a real port, each an STS3215, with no calibration
/// to check them against. The port is let go of again on a refusal.
fn open_uncalibrated(port: &str) -> Result<FeetechBus, String> {
    use caliper::hal::{SO101_IDS, STS3215_MODEL};
    let mut bus = FeetechBus::open(
        port,
        caliper::hal::backends::feetech::SO101_BAUD,
        &SO101_IDS,
    )
    .map_err(|e| e.to_string())?;
    let found = bus.scan(&SO101_IDS).map_err(|e| e.to_string())?;
    let problems: Vec<String> = SO101_IDS
        .into_iter()
        .zip(SO101_MOTORS)
        .filter_map(|(id, name)| match found.get(&id) {
            None => Some(format!("{name} (id {id}) did not answer")),
            Some(&m) if m != STS3215_MODEL => Some(format!(
                "{name} (id {id}) is model {m}, not an STS3215 ({STS3215_MODEL})"
            )),
            Some(_) => None,
        })
        .collect();
    if problems.is_empty() {
        Ok(bus)
    } else {
        Err(problems.join("; "))
    }
}

/// Raised for the length of a connect: the live simulation counts a connecting
/// arm as connected.
struct Connecting<'a>(&'a AtomicBool);

impl<'a> Connecting<'a> {
    fn raise(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Connecting(flag)
    }
}

impl Drop for Connecting<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Connect to the arm `req` names, ending any session before it. Refused while the
/// live simulation runs: both would drive the arm on screen.
///
/// Connects queue on their own gate, not on the session slot, which is only
/// locked for a moment to swap: opening a port, or the doctor after a refusal,
/// can take seconds, and Stop, the live simulation's check and quitting must not
/// wait for them.
pub(crate) fn connect_on<E: HwEmitter>(
    state: &AppState,
    req: HwConnectReq,
    emitter: E,
) -> Result<HwConnectDto, String> {
    let _gate = state.hw_gate.lock().map_err(|_| "state lock poisoned")?;
    // a disconnect from here on calls this connect off
    let epoch = state.hw_epoch.load(Ordering::Acquire);
    let _connecting = Connecting::raise(&state.hw_connecting);
    if crate::live::is_running(state) {
        return Err("stop the live simulation first: it drives the same arm on screen".into());
    }
    // the model and its generation together, under its lock
    let (model, robot_gen) = {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        let m = Arc::new(guard.as_ref().ok_or("no robot loaded")?.clone());
        (m, state.model_gen.load(Ordering::Acquire))
    };
    check_model(&model)?;
    let cal = match req.calibration.as_deref() {
        Some(path) if req.port != VIRTUAL => Some(load_calibration(path)?),
        _ => None,
    };
    {
        // after a disconnect still letting go of the port; and a disconnect
        // from here on returns only once the old session has let go of it
        let _ending = state.hw_ending.lock().map_err(|_| "state lock poisoned")?;
        // the port is free before the next one opens
        let old = state.hw.lock().map_err(|_| "state lock poisoned")?.take();
        if let Some(old) = old {
            old.end(true);
        }
        end_leader(state)?;
    }
    // called off already: the port is not opened at all
    if state.hw_epoch.load(Ordering::Acquire) != epoch {
        return Err(called_off());
    }
    let link = match open(&req, cal, state)? {
        // a Stop or a jog latch never cleared outlives the session it latched
        // on, and the hold
        // the session before kept on this arm is taken over
        Ok(l) => l
            .remembering_stop(stop_memo_for(state, &req.port))
            .remembering_latch(latch_memo_for(state, &req.port))
            .taking_over_hold(state.hw_left_held.clone(), &req.port),
        Err(refused) => return Ok(refused),
    };
    let watch = (state.model_gen.clone(), robot_gen);
    let mut session = HwSession::start_watched(link, model, Some(watch), emitter)?;
    session.stop_memo = Some(stop_memo_for(state, &req.port));
    session.port = req.port.clone();
    let id = session.id;
    // installed holding both slots, in the order live_start takes them, so a live
    // simulation cannot have started unseen while this one connected
    let live = state.live.lock().map_err(|_| "state lock poisoned")?;
    if live.as_ref().is_some_and(|l| !l.is_dead()) {
        drop(live);
        session.end(false);
        return Err("the live simulation started while the arm connected: stop it first".into());
    }
    let mut slot = state.hw.lock().map_err(|_| "state lock poisoned")?;
    if state.hw_epoch.load(Ordering::Acquire) != epoch {
        drop(slot);
        drop(live);
        session.end(false);
        return Err(called_off());
    }
    *slot = Some(session);
    drop(slot);
    drop(live);
    Ok(HwConnectDto {
        session_id: Some(id),
        error: None,
        findings: Vec::new(),
    })
}

/// Whether an arm is connected, or being connected (a session that failed is
/// not).
pub(crate) fn is_connected(state: &AppState) -> bool {
    state.hw_connecting.load(Ordering::Acquire)
        || state
            .hw
            .lock()
            .map(|s| s.as_ref().is_some_and(HwSession::is_alive))
            .unwrap_or(false)
}

fn called_off() -> String {
    "the arm was disconnected while it connected".to_string()
}

/// Send `req` to the session `session_id`: a command sent for a session that
/// has ended since is not carried out on the one after it. `None` (Stop only):
/// whichever session there is, so a Stop is never lost.
pub(crate) fn ask(state: &AppState, session_id: Option<u64>, req: HwRequest) -> Reply {
    // the request is sent with no lock held: the thread may take a while
    let requester = {
        let slot = state.hw.lock().map_err(|_| "state lock poisoned")?;
        match slot.as_ref() {
            Some(s) if !s.is_alive() => return Err(not_connected()),
            Some(s) if session_id.is_some_and(|id| id != s.id) => {
                return Err("that arm session has ended; nothing was done".into())
            }
            Some(s) => s.requester(),
            None => return Err(not_connected()),
        }
    };
    requester.ask(req)
}

/// End the session in the slot, if any, and call off a connect under way. The
/// arm is left as it is.
pub(crate) fn disconnect(state: &AppState) -> Result<(), String> {
    state.hw_epoch.fetch_add(1, Ordering::AcqRel);
    // a connect waits for this before it opens a port: the old thread lets go
    // of this one first
    let _ending = state.hw_ending.lock().map_err(|_| "state lock poisoned")?;
    let old = state.hw.lock().map_err(|_| "state lock poisoned")?.take();
    if let Some(s) = old {
        s.end(false);
    }
    end_leader(state)
}

// ===== the leader =====

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct LeaderConnectReq {
    /// A serial port's path, or "virtual-leader".
    port: String,
    /// Its LeRobot calibration file (ignored for the virtual one).
    calibration: Option<String>,
}

/// The leader's thread, if there is one, ends, and its port is free.
fn end_leader(state: &AppState) -> Result<(), String> {
    let old = state
        .hw_leader
        .lock()
        .map_err(|_| "state lock poisoned")?
        .take();
    drop(old); // (joins it, no lock held)
    Ok(())
}

/// Connect the leader arm for the session `session_id` to follow, in place of
/// the one before. Nothing moves. The leader is only read.
pub(crate) fn connect_leader(
    state: &AppState,
    session_id: u64,
    req: LeaderConnectReq,
) -> Result<(), String> {
    let _gate = state
        .hw_leader_gate
        .lock()
        .map_err(|_| "state lock poisoned")?;
    let own = {
        let slot = state.hw.lock().map_err(|_| "state lock poisoned")?;
        slot.as_ref()
            .filter(|s| s.id == session_id && s.is_alive())
            .map(|s| s.port.clone())
            .ok_or_else(not_connected)?
    };
    if req.port == own || req.port == VIRTUAL {
        return Err("that is the arm that follows: the leader is another one".into());
    }
    let is_virtual = req.port == VIRTUAL_LEADER;
    if is_virtual && own != VIRTUAL {
        return Err("the virtual leader leads the virtual arm only".into());
    }
    let cal = match req.calibration.as_deref() {
        _ if is_virtual => None,
        Some(path) => Some(load_calibration(path)?),
        None => return Err("choose the leader's calibration file first".into()),
    };
    // the one before lets go of its port first
    disconnect_leader(state, session_id)?;
    let (leader, feed) = match cal {
        Some(cal) => Leader::open(&req.port, cal)?,
        None => Leader::open_virtual(&virtual_leader(state)?)?,
    };
    let feed = Some(Lead(feed));
    // (refused, the leader is dropped, and lets go of its port)
    ask(state, Some(session_id), HwRequest::Leader { feed })?;
    *state.hw_leader.lock().map_err(|_| "state lock poisoned")? = Some(leader);
    Ok(())
}

pub(crate) fn disconnect_leader(state: &AppState, session_id: u64) -> Result<(), String> {
    // the arm stops following before there is nothing to follow
    ask(state, Some(session_id), HwRequest::Leader { feed: None })?;
    end_leader(state)
}

/// The virtual leader, made on first use and kept.
fn virtual_leader(state: &AppState) -> Result<VirtualLeader, String> {
    let mut slot = state
        .hw_virtual_leader
        .lock()
        .map_err(|_| "state lock poisoned")?;
    if slot.is_none() {
        *slot = Some(VirtualLeader::new()?);
    }
    Ok(slot.clone().expect("made above"))
}

// ===== commands =====
//
// Each waits on the arm (a port, a thread, a doctor), so each runs on a
// blocking thread: an `async` command's body would otherwise hold one of the
// runtime's few workers for as long as it waits.

pub(crate) async fn blocking<T: Send + 'static>(
    app: tauri::AppHandle,
    f: impl FnOnce(&AppState) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(move || f(&app.state::<AppState>()))
        .await
        .map_err(|e| format!("the hardware command did not finish: {e}"))?
}

/// The serial ports present, after the virtual SO-101.
fn ports() -> Result<Vec<HwPortDto>, String> {
    let mut ports = vec![HwPortDto {
        name: VIRTUAL.into(),
        description: Some("Virtual SO-101".into()),
    }];
    let real = serial_ports().map_err(|e| format!("the serial ports could not be listed: {e}"))?;
    ports.extend(real.into_iter().map(|p| HwPortDto {
        name: p.name,
        description: p.description,
    }));
    Ok(ports)
}

#[tauri::command]
pub async fn hw_ports(app: tauri::AppHandle) -> Result<Vec<HwPortDto>, String> {
    blocking(app, |_| crate::logged("hw_ports", ports())).await
}

#[tauri::command]
pub async fn hw_connect(req: HwConnectReq, app: tauri::AppHandle) -> Result<HwConnectDto, String> {
    let emitter = TauriEmitter(app.clone());
    blocking(app, move |st| {
        crate::logged("hw_connect", connect_on(st, req, emitter))
    })
    .await
}

/// End the session. The arm is left as it is: holding if the torque is on.
#[tauri::command]
pub async fn hw_disconnect(app: tauri::AppHandle) -> Result<(), String> {
    blocking(app, |st| crate::logged("hw_disconnect", disconnect(st))).await
}

/// Torque on: the arm holds where it is. Off: it goes limp.
#[tauri::command]
pub async fn hw_torque(
    session_id: u64,
    on: bool,
    keep: Option<bool>,
    app: tauri::AppHandle,
) -> Result<(), String> {
    let req = match (on, keep.unwrap_or(false)) {
        (true, true) => HwRequest::TorqueKeep,
        (true, false) => HwRequest::TorqueOn,
        (false, _) => HwRequest::TorqueOff,
    };
    blocking(app, move |st| {
        crate::logged("hw_torque", ask(st, Some(session_id), req).map(drop))
    })
    .await
}

/// Stop: hold and latch until cleared. Not tied to a session id: a Stop goes to
/// whichever session there is, so none is ever lost (latching a newer session is
/// safe; dropping a Stop is not).
#[tauri::command]
pub async fn hw_stop(app: tauri::AppHandle) -> Result<(), String> {
    blocking(app, |st| crate::logged("hw_stop", stop_on(st))).await
}

/// The app's memory of a Stop for an arm on `port`: the virtual arm's, or
/// every real port's (one cleared on the virtual arm leaves a real arm's).
fn stop_memo_for(st: &AppState, port: &str) -> Arc<AtomicBool> {
    if port == VIRTUAL {
        st.hw_stopped_virtual.clone()
    } else {
        st.hw_stopped_real.clone()
    }
}

/// The app's memory of a jog or run latch on this kind of arm, as
/// [`stop_memo_for`].
fn latch_memo_for(st: &AppState, port: &str) -> crate::hw_link::LatchMemo {
    if port == VIRTUAL {
        st.hw_latch_virtual.clone()
    } else {
        st.hw_latch_real.clone()
    }
}

/// [`hw_stop`]'s work: the Stop kept for the next connect first (a session
/// ending as it is pressed may never serve it), then sent.
fn stop_on(st: &AppState) -> Result<(), String> {
    {
        let slot = st.hw.lock().map_err(|_| "state lock poisoned")?;
        if let Some(memo) = slot.as_ref().and_then(|s| s.stop_memo.as_ref()) {
            memo.store(true, Ordering::Release);
        }
    }
    ask(st, None, HwRequest::Stop).map(drop)
}

#[tauri::command]
pub async fn hw_clear_stop(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    blocking(app, move |st| {
        crate::logged(
            "hw_clear_stop",
            ask(st, Some(session_id), HwRequest::ClearStop).map(drop),
        )
    })
    .await
}

/// A session request that answers nothing but whether it went through.
async fn send(
    app: tauri::AppHandle,
    name: &'static str,
    session_id: u64,
    req: HwRequest,
) -> Result<(), String> {
    blocking(app, move |st| {
        crate::logged(name, ask(st, Some(session_id), req).map(drop))
    })
    .await
}

/// Calibrate: the arm goes limp (support it); what its motors held is kept,
/// and written back on every way out but finishing.
#[tauri::command]
pub async fn hw_calibrate_start(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(
        app,
        "hw_calibrate_start",
        session_id,
        HwRequest::CalibrateStart,
    )
    .await
}

/// Every joint held in the middle of its travel: the recording starts (again).
#[tauri::command]
pub async fn hw_calibrate_middle(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(
        app,
        "hw_calibrate_middle",
        session_id,
        HwRequest::CalibrateMiddle,
    )
    .await
}

/// Every joint taken to both stops: the calibration is written to the motors,
/// kept at once in a new file (`stamp`: the UI's local time) and connected.
#[tauri::command]
pub async fn hw_calibrate_finish(
    session_id: u64,
    stamp: String,
    app: tauri::AppHandle,
) -> Result<(), String> {
    let req = HwRequest::CalibrateFinish { stamp };
    send(app, "hw_calibrate_finish", session_id, req).await
}

#[tauri::command]
pub async fn hw_calibrate_cancel(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(
        app,
        "hw_calibrate_cancel",
        session_id,
        HwRequest::CalibrateCancel,
    )
    .await
}

/// Save the session's calibration where the user chose (the dialog asked
/// about overwriting).
#[tauri::command]
pub async fn hw_calibration_save(
    session_id: u64,
    path: String,
    app: tauri::AppHandle,
) -> Result<(), String> {
    let req = HwRequest::CalibrationSave { path: path.into() };
    send(app, "hw_calibration_save", session_id, req).await
}

/// Write a calibration file to an uncalibrated arm's motors (limp).
#[tauri::command]
pub async fn hw_calibration_write(
    session_id: u64,
    path: String,
    app: tauri::AppHandle,
) -> Result<(), String> {
    let req = HwRequest::CalibrationWrite { path: path.into() };
    send(app, "hw_calibration_write", session_id, req).await
}

/// The calibration check: the arm goes limp; each joint is taken to both stops.
#[tauri::command]
pub async fn hw_check_start(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(app, "hw_check_start", session_id, HwRequest::CheckStart).await
}

#[tauri::command]
pub async fn hw_check_done(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(app, "hw_check_done", session_id, HwRequest::CheckDone).await
}

#[tauri::command]
pub async fn hw_check_end(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(app, "hw_check_end", session_id, HwRequest::CheckEnd).await
}

/// The virtual arm's hand: a joint to its low or high stop, or its middle.
#[tauri::command]
pub async fn hw_hand(
    session_id: u64,
    slot: usize,
    to: HandTo,
    app: tauri::AppHandle,
) -> Result<(), String> {
    send(app, "hw_hand", session_id, HwRequest::Hand { slot, to }).await
}

#[tauri::command]
pub async fn hw_let_go(session_id: u64, slot: usize, app: tauri::AppHandle) -> Result<(), String> {
    send(app, "hw_let_go", session_id, HwRequest::LetGo { slot }).await
}

/// A press of a hold-to-run jog, sent again every 0.1 s while held: true while
/// it jogs; false once that hold is over (let go of, timed out, stopped).
#[tauri::command]
pub async fn hw_jog(
    session_id: u64,
    hold: u64,
    joint: usize,
    dir: i8,
    app: tauri::AppHandle,
) -> Result<bool, String> {
    blocking(app, move |st| {
        let r = ask(st, Some(session_id), HwRequest::Jog { hold, joint, dir });
        match r {
            Ok(_) => Ok(true),
            Err(e) if e == crate::hw_link::HOLD_OVER => Ok(false),
            Err(e) => crate::logged("hw_jog", Err(e)),
        }
    })
    .await
}

/// Hold-to-run "go to" a pose (rad per joint): `true` while it moves or holds
/// there, `false` once that hold is over.
#[tauri::command]
pub async fn hw_move_to(
    session_id: u64,
    hold: u64,
    target: Vec<f64>,
    app: tauri::AppHandle,
) -> Result<bool, String> {
    blocking(app, move |st| {
        let r = ask(st, Some(session_id), HwRequest::MoveTo { hold, target });
        match r {
            Ok(_) => Ok(true),
            Err(e) if e == crate::hw_link::HOLD_OVER => Ok(false),
            Err(e) => crate::logged("hw_move_to", Err(e)),
        }
    })
    .await
}

/// A plan loaded to run on the arm, once its path is clear of collisions
/// (the arm with itself and the surface it stands on; see
/// [`crate::path_collision`]), with each joint it does not drive where the
/// arm holds it. Nothing moves.
#[tauri::command]
pub async fn hw_run_load(
    session_id: u64,
    id: u64,
    samples: Vec<Vec<f64>>,
    dt: f64,
    drive: Vec<bool>,
    app: tauri::AppHandle,
) -> Result<(), String> {
    blocking(app, move |st| {
        crate::logged(
            "hw_run_load",
            run_load_on(st, session_id, id, samples, dt, drive),
        )
    })
    .await
}

/// [`hw_run_load`]'s work: the path checked, then (only if clear) the plan
/// sent to the session.
fn run_load_on(
    st: &AppState,
    session_id: u64,
    id: u64,
    samples: Vec<Vec<f64>>,
    dt: f64,
    drive: Vec<bool>,
) -> Result<(), String> {
    // the check takes a while (a pose ~13 ms in a debug build): on a copy,
    // the model's lock let go
    let model = {
        let guard = st.model.lock().map_err(|_| "state lock poisoned")?;
        guard.clone().ok_or("no robot loaded")?
    };
    // only the session connected now: a late call from one ended meanwhile
    // (refused by `ask` below) does not reset the newest asked on this one.
    // Written with the slot held, so no reconnect falls between the two (the
    // only place that takes both, in this order)
    {
        let slot = st.hw.lock().map_err(|_| "state lock poisoned")?;
        if slot.as_ref().map(|s| s.id) == Some(session_id) {
            let mut asked = st.hw_run_asked.lock().map_err(|_| "state lock poisoned")?;
            *asked = if asked.0 == session_id {
                (session_id, asked.1.max(id))
            } else {
                (session_id, id)
            };
        }
    }
    // a joint the plan does not drive stays where the arm holds it: checked
    // there and loaded there (a press then checks it against that), not where
    // the plan has it
    let mut samples = samples;
    match measured_of(st, session_id) {
        Some(q) => hold_undriven(&mut samples, &drive, &q)?,
        // no reading to check them at (no gate yet, or no such session): not
        // left to the session's answer, which a gate made meanwhile would not
        // refuse
        None if drive.contains(&false) => {
            return Err(
                "the arm has no reading yet to check the joints this plan does not drive: plan again"
                    .into(),
            );
        }
        None => {}
    }
    crate::path_collision(&model, &samples)?;
    let grips = drive.get(crate::hw_link::GRIPPER) == Some(&true);
    let room = match samples.first() {
        Some(q) if grips && q.len() > crate::hw_link::GRIPPER => {
            crate::gripper_room(&model, &samples, crate::hw_link::GRIPPER)?
        }
        _ => Vec::new(),
    };
    // a newer plan was asked for while this one was checked (the session's
    // own check sees only plans that reach it: a newer one refused here never
    // does, and this one would replace the plan on the arm, and its report)
    let (asked_on, newest) = *st.hw_run_asked.lock().map_err(|_| "state lock poisoned")?;
    if asked_on == session_id && newest > id {
        return Err(format!("plan {id} came after a newer one: not loaded"));
    }
    ask(
        st,
        Some(session_id),
        HwRequest::RunLoad {
            id,
            samples,
            dt,
            drive,
            room,
        },
    )
    .map(|_| ())
}

/// The pose the arm was last read at: `None` before its first read, or with
/// no session to ask (the plan's load is then refused by the session's own
/// answer, after the check).
pub(crate) fn measured_of(st: &AppState, session_id: u64) -> Option<Vec<f64>> {
    let (tx, rx) = mpsc::channel();
    ask(
        st,
        Some(session_id),
        HwRequest::Measured { out: PoseOut(tx) },
    )
    .ok()?;
    // sent before the reply: here by now, or never
    rx.try_recv().ok().flatten()
}

/// What a dataset has to know of the arm of session `session_id`.
pub(crate) fn arm_facts_of(st: &AppState, session_id: u64) -> Result<crate::rec::ArmFacts, String> {
    let (tx, rx) = mpsc::channel();
    ask(
        st,
        Some(session_id),
        HwRequest::ArmFacts { out: FactsOut(tx) },
    )?;
    // sent before the reply: here by now, or never
    rx.try_recv().map_err(|_| "the arm gave no answer".into())
}

/// The calibration of the arm of session `session_id`.
pub(crate) fn calibration_of(
    st: &AppState,
    session_id: u64,
) -> Result<caliper::hal::So101Calibration, String> {
    let (tx, rx) = mpsc::channel();
    let out = CalibrationOut(tx);
    ask(st, Some(session_id), HwRequest::Calibration { out })?;
    // sent before the reply: here by now, or never
    rx.try_recv().map_err(|_| "the arm gave no answer".into())
}

/// The soft limits of session `session_id` (where its plans' driven joints
/// are held), or `None` with no such session or none it can jog with.
pub(crate) fn soft_limits_of(st: &AppState, session_id: u64) -> Option<Vec<(f64, f64)>> {
    let (tx, rx) = mpsc::channel();
    ask(
        st,
        Some(session_id),
        HwRequest::SoftLimits { out: LimitsOut(tx) },
    )
    .ok()?;
    // sent before the reply: here by now, or never
    rx.try_recv().ok().flatten()
}

/// Each joint `drive` leaves alone, in every sample, at its reading in `q`:
/// the arm keeps it there whatever the plan says. Refused first, as the
/// session would (so nothing it refuses is hidden): a pose that is not one,
/// a plan moving such a joint, or one more than [`crate::jog::RUN_TOL`] from
/// where the arm is (a run's start allows no more); and a reading that is no
/// angle. Samples of another length are left for the session to refuse.
fn hold_undriven(samples: &mut [Vec<f64>], drive: &[bool], q: &[f64]) -> Result<(), String> {
    if let Some((k, s)) = samples
        .iter()
        .enumerate()
        .find(|(_, s)| !s.iter().all(|x| x.is_finite()))
    {
        return Err(format!("not a pose: the plan's pose {k}, {s:?}"));
    }
    if let Some(e) = crate::jog::undriven_moves(samples, drive) {
        return Err(e);
    }
    if drive.len() != q.len() || samples.iter().any(|s| s.len() != q.len()) {
        return Ok(());
    }
    for j in (0..q.len()).filter(|&j| !drive[j]) {
        if !q[j].is_finite() {
            return Err(format!("joint {} reads no angle: try again", j + 1));
        }
        let off = samples.first().map_or(0.0, |s| (s[j] - q[j]).abs());
        if off > crate::jog::RUN_TOL {
            return Err(format!(
                "the arm is not at the plan's start (joint {} is {:.1}° off it): \
                 plan from where it is",
                j + 1,
                off.to_degrees()
            ));
        }
        for s in samples.iter_mut() {
            s[j] = q[j];
        }
    }
    Ok(())
}

/// Points a run's report draws its chart from: every row of a run held about
/// 20 s at 100 Hz, thinned past that.
const REPORT_POINTS: usize = 2_000;

/// The tracking report of plan `id`'s run: per joint, how far the arm was
/// from the goals it was sent (largest, RMS, when), and a series to chart.
/// The log is the run's until a new plan is loaded or the arm's gate goes
/// (a new calibration).
#[tauri::command]
pub async fn hw_run_report(
    session_id: u64,
    id: u64,
    app: tauri::AppHandle,
) -> Result<crate::run_report::RunReportDto, String> {
    blocking(app, move |st| {
        let log = run_log_of(st, session_id, id)?;
        Ok(crate::run_report::report(id, &log, REPORT_POINTS))
    })
    .await
}

/// Every row of plan `id`'s run to `path`: CSV (degrees) for a `.csv`, else
/// JSON (radians). Written beside it first, so a failed write leaves an
/// earlier file whole.
#[tauri::command]
pub async fn hw_run_export(
    session_id: u64,
    id: u64,
    path: String,
    app: tauri::AppHandle,
) -> Result<(), String> {
    blocking(app, move |st| {
        crate::logged("hw_run_export", run_export(st, session_id, id, &path))
    })
    .await
}

fn run_export(st: &AppState, session_id: u64, id: u64, path: &str) -> Result<(), String> {
    let log = run_log_of(st, session_id, id)?;
    let names = {
        let guard = st.model.lock().map_err(|_| "state lock poisoned")?;
        guard
            .as_ref()
            .map(|m| m.joint_names.clone())
            .unwrap_or_default()
    };
    let path = std::path::PathBuf::from(path);
    let csv = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("csv"));
    let text = if csv {
        crate::run_report::to_csv(&log, &names)
    } else {
        crate::run_report::to_json(id, &log, &names)?
    };
    crate::write_replacing(&path, text.as_bytes())
        .map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// A copy of the log of plan `id`'s run, from the session.
fn run_log_of(st: &AppState, session_id: u64, id: u64) -> Result<crate::jog::RunLog, String> {
    let (tx, rx) = mpsc::channel();
    ask(
        st,
        Some(session_id),
        HwRequest::RunReport {
            id,
            out: LogOut(tx),
        },
    )?;
    // sent before the reply: here by now, or never
    rx.try_recv()
        .ok()
        .flatten()
        .ok_or_else(|| "this plan is no longer on the arm: plan again".to_string())
}

/// A press of the run button of plan `id`; as [`hw_move_to`].
#[tauri::command]
pub async fn hw_run(
    session_id: u64,
    hold: u64,
    id: u64,
    app: tauri::AppHandle,
) -> Result<bool, String> {
    blocking(app, move |st| {
        let r = ask(st, Some(session_id), HwRequest::Run { hold, id });
        match r {
            Ok(_) => Ok(true),
            Err(e) if e == crate::hw_link::HOLD_OVER => Ok(false),
            Err(e) => crate::logged("hw_run", Err(e)),
        }
    })
    .await
}

/// Where LeRobot keeps the calibrations of leader arms, and which there are.
#[tauri::command]
pub async fn hw_leader_files(app: tauri::AppHandle) -> Result<LeaderFilesDto, String> {
    let home = app.path().home_dir().map_err(|e| e.to_string())?;
    blocking(app, move |_| {
        let env = |k: &str| {
            std::env::var_os(k)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        Ok(crate::leader::calibration_files(&home, env))
    })
    .await
}

/// Connect the leader arm: it is only read, and nothing moves.
#[tauri::command]
pub async fn hw_leader_connect(
    session_id: u64,
    req: LeaderConnectReq,
    app: tauri::AppHandle,
) -> Result<(), String> {
    blocking(app, move |st| {
        crate::logged("hw_leader_connect", connect_leader(st, session_id, req))
    })
    .await
}

#[tauri::command]
pub async fn hw_leader_disconnect(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    blocking(app, move |st| {
        crate::logged("hw_leader_disconnect", disconnect_leader(st, session_id))
    })
    .await
}

/// A press of Follow, sent again every 0.1 s while it is on; as [`hw_jog`].
#[tauri::command]
pub async fn hw_follow(
    session_id: u64,
    hold: u64,
    speed_deg: f64,
    app: tauri::AppHandle,
) -> Result<bool, String> {
    blocking(app, move |st| {
        let req = HwRequest::Follow { hold, speed_deg };
        match ask(st, Some(session_id), req) {
            Ok(_) => Ok(true),
            Err(e) if e == crate::hw_link::HOLD_OVER => Ok(false),
            Err(e) => crate::logged("hw_follow", Err(e)),
        }
    })
    .await
}

/// A hold let go of.
#[tauri::command]
pub async fn hw_jog_release(
    session_id: u64,
    hold: u64,
    app: tauri::AppHandle,
) -> Result<(), String> {
    send(
        app,
        "hw_jog_release",
        session_id,
        HwRequest::JogRelease { hold },
    )
    .await
}

#[tauri::command]
pub async fn hw_jog_speed(
    session_id: u64,
    deg_per_s: f64,
    app: tauri::AppHandle,
) -> Result<(), String> {
    send(
        app,
        "hw_jog_speed",
        session_id,
        HwRequest::JogSpeed { deg_per_s },
    )
    .await
}

/// How hard the gripper closes on things, whatever closes it.
#[tauri::command]
pub async fn hw_grip(session_id: u64, deg: f64, app: tauri::AppHandle) -> Result<(), String> {
    send(app, "hw_grip", session_id, HwRequest::Grip { deg }).await
}

/// Go on after a joint stopped following.
#[tauri::command]
pub async fn hw_jog_clear(session_id: u64, app: tauri::AppHandle) -> Result<(), String> {
    send(app, "hw_jog_clear", session_id, HwRequest::JogClear).await
}

/// Run the hardware doctor on the connected arm (the torque must be off).
#[tauri::command]
pub async fn hw_doctor(
    session_id: u64,
    app: tauri::AppHandle,
) -> Result<Vec<HwFindingDto>, String> {
    blocking(app, move |st| {
        crate::logged("hw_doctor", ask(st, Some(session_id), HwRequest::Doctor))
    })
    .await
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use super::*;

    #[derive(Clone, Default)]
    pub(crate) struct Collect {
        pub(crate) states: Arc<Mutex<Vec<HwStateEvent>>>,
        ended: Arc<Mutex<Vec<HwEndedEvent>>>,
    }
    impl HwEmitter for Collect {
        fn state(&self, ev: &HwStateEvent) {
            self.states.lock().unwrap().push(ev.clone());
        }
        fn ended(&self, ev: &HwEndedEvent) {
            self.ended.lock().unwrap().push(ev.clone());
        }
    }
    impl Collect {
        fn last(&self) -> HwStateEvent {
            self.states
                .lock()
                .unwrap()
                .last()
                .cloned()
                .expect("a state")
        }
        /// Wait (up to 5 s) until `f` holds for the latest state.
        pub(crate) fn until(&self, what: &str, f: impl Fn(&HwStateEvent) -> bool) -> HwStateEvent {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(s) = self.states.lock().unwrap().last().filter(|s| f(s)) {
                    return s.clone();
                }
                if Instant::now() > deadline {
                    let last = self.states.lock().unwrap().last().cloned();
                    let ended = self.ended.lock().unwrap().clone();
                    panic!("timed out waiting for {what}; last state {last:?}; ended {ended:?}");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        fn ended_with(&self) -> HwEndedEvent {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(e) = self.ended.lock().unwrap().last() {
                    return e.clone();
                }
                assert!(Instant::now() < deadline, "the session did not end");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    /// The SO-101, loaded once: its 34 meshes cost seconds of CPU, which the
    /// timing-sensitive live tests running alongside would feel.
    pub(crate) fn so101() -> Arc<Model> {
        static MODEL: std::sync::OnceLock<Arc<Model>> = std::sync::OnceLock::new();
        MODEL
            .get_or_init(|| {
                let p = PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../../oracle/fixtures/robots/so101.urdf"
                ));
                Arc::new(Model::from_urdf(&p).expect("the SO-101 loads"))
            })
            .clone()
    }

    /// A session reading `arm`, once it has said something.
    fn session_on(arm: &VirtualArm, cal: So101Calibration) -> (HwSession, Collect) {
        let backend = FeetechBackend::virtual_so101(arm, cal).unwrap();
        let out = Collect::default();
        let s = HwSession::start(backend, so101(), out.clone()).unwrap();
        out.until("a first state", |_| true);
        (s, out)
    }

    /// A calibrated virtual arm and a session reading it.
    fn session() -> (VirtualArm, HwSession, Collect) {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let (s, out) = session_on(&arm, cal);
        (arm, s, out)
    }

    // The mirror follows the arm: a joint moved by hand shows on screen, frames
    // included, at a read rate near 100 Hz.
    #[test]
    fn the_mirror_follows_a_joint_moved_by_hand() {
        let (arm, s, out) = session();
        arm.hand_to(0, 30.0, 120.0);
        let st = out.until("shoulder_pan at 30°", |s| {
            (s.q.as_ref().unwrap()[0].to_degrees() - 30.0).abs() < 1.0
        });
        assert_eq!(st.frames.as_ref().unwrap().len(), so101().frames.len());
        assert_eq!(st.motors.len(), 6);
        assert_eq!(st.motors[5].name, "gripper");
        assert!(!st.enabled && !st.estopped);
        // paced, never faster than 100 Hz (how much slower is the machine's business)
        let st = out.last();
        assert!(st.read_hz > 0.0 && st.read_hz <= 101.0, "{}", st.read_hz);
        s.end(false);
        assert_eq!(out.ended_with().reason, "stopped");
    }

    // A joint pushed past its limit is mirrored where it is, not clamped.
    #[test]
    fn the_mirror_is_not_clamped() {
        let (arm, s, out) = session();
        let st = out.last();
        let model = so101();
        arm.set_stops(2, -150.0, 150.0);
        arm.hand_to(2, 120.0, 300.0);
        let upper = model.limits[2].expect("elbow_flex has limits").1;
        let st2 = out.until("elbow_flex past its limit", |s| {
            s.q.as_ref().unwrap()[2] > upper + 0.1
        });
        assert!(st2.q.as_ref().unwrap()[2] > st.q.as_ref().unwrap()[2]);
        assert_eq!(
            st2.frames.clone().unwrap(),
            crate::frames_at(&model, st2.q.as_ref().unwrap())
        );
        s.end(false);
    }

    fn holds(s: &HwStateEvent) -> bool {
        s.holding && s.motors.iter().all(|m| m.torque_on == Some(true))
    }

    // What the screen says is what the motors do: Stop holds (though commands are
    // refused), clearing it leaves the arm holding, torque off lets it go.
    #[test]
    fn torque_on_holds_and_stop_latches() {
        let (arm, s, out) = session();
        let ask = s.requester();
        assert!(!out.last().holding);
        ask.ask(HwRequest::TorqueOn).unwrap();
        out.until("holding", |s| s.enabled && holds(s));
        assert!(arm.snapshot(0).torque_on);
        ask.ask(HwRequest::Stop).unwrap();
        out.until("stopped, holding", |s| s.estopped && !s.enabled && holds(s));
        let e = ask.ask(HwRequest::TorqueOn).unwrap_err();
        assert!(e.to_lowercase().contains("stop"), "{e}");
        ask.ask(HwRequest::ClearStop).unwrap();
        out.until("cleared, still holding", |s| !s.estopped && holds(s));
        ask.ask(HwRequest::TorqueOff).unwrap();
        out.until("limp", |s| !s.holding && !s.enabled);
        assert!(!arm.snapshot(0).torque_on);
        s.end(false);
    }

    // How far open the gripper may be held on a plan's way: as far as the whole way on
    // is clear with it so. Checked against the arm's own rules, pose by pose.
    #[test]
    fn the_room_for_a_held_gripper_is_what_the_way_on_is_clear_with() {
        let m = so101();
        let rules = crate::ArmRules::new(&m).unwrap();
        let clear = |q: &[f64]| {
            let mut near = rules.start(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
            rules.start(q).is_ok() && rules.check(q, &mut near, "").is_ok()
        };
        // low over the table: clear with the gripper closed, not with it open
        let (closed, open) = (0.0, 1.5);
        let pose = |lift: f64, elbow: f64, wrist: f64, roll: f64, grip: f64| {
            vec![0.0, lift, elbow, wrist, roll, grip]
        };
        let (l, e, w, roll) = (0.936, 0.021, -1.095, -2.464);
        assert!(clear(&pose(l, e, w, roll, closed)) && clear(&pose(l, e, w, roll, 0.5)));
        assert!(!clear(&pose(l, e, w, roll, open)));
        let up = |f: f64| (l * f, e * f, w * f, roll * f);
        let mut plan: Vec<Vec<f64>> = Vec::new();
        for k in 0..=20 {
            plan.push(pose(
                0.0,
                0.0,
                0.0,
                0.0,
                open + (closed - open) * f64::from(k) / 20.0,
            ));
        }
        for k in 1..=40 {
            let (l, e, w, r) = up(f64::from(k) / 40.0);
            plan.push(pose(l, e, w, r, closed));
        }
        let room = crate::gripper_room(&m, &plan, 5).unwrap();
        assert_eq!(room.len(), plan.len());
        // nowhere less than the plan has it, and less than wide open all the way
        assert!(room.iter().zip(&plan).all(|(r, q)| *r >= q[5]));
        let (first, last) = (room[20], room[room.len() - 1]);
        assert!(first < open && last < open, "{first} {last}");
        assert!(first >= 0.25, "{first}");
        for (k, q) in plan.iter().enumerate().skip(20) {
            let mut held = q.clone();
            held[5] = room[20];
            assert!(clear(&held), "pose {k} with the gripper at {}", room[20]);
        }
        // nothing in the way: as open as the plan has it anywhere
        let free = crate::gripper_room(&m, &plan[..21], 5).unwrap();
        assert!(free.iter().all(|r| (r - open).abs() < 1e-9), "{free:?}");
    }

    // The torque is read every tick while goals go out, before the goal: a
    // servo that reset (or tripped) mid-jog is seen before the jog's next goal
    // would turn it on again; otherwise every TORQUE_EVERY.
    #[test]
    fn a_moving_jog_takes_no_step_on_a_failed_torque_read() {
        assert!(jog_may_tick(true, &[Some(true); 6]));
        let mut t = [Some(true); 6];
        t[3] = None;
        assert!(!jog_may_tick(true, &t));
        assert!(
            jog_may_tick(false, &t),
            "idle: the alarm check and retries go on"
        );
    }

    #[test]
    fn the_torque_is_read_every_tick_while_the_arm_is_moved() {
        let now = Instant::now();
        let due = now + TORQUE_EVERY;
        assert!(torque_read_due(now, due, true));
        assert!(!torque_read_due(now, due, false));
        assert!(torque_read_due(due, due, false));
    }

    // A motor that loses its torque on its own (a reset on a voltage dip) shows it.
    #[test]
    fn a_motor_that_lets_go_on_its_own_shows_it() {
        let (arm, s, out) = session();
        s.requester().ask(HwRequest::TorqueOn).unwrap();
        out.until("holding", holds);
        arm.power_cycle();
        out.until("limp after the reset", |s| !s.holding);
        s.end(false);
    }

    // Disconnecting leaves a holding arm holding, and the next session says so.
    #[test]
    fn disconnecting_leaves_the_arm_holding() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let (s, _out) = session_on(&arm, cal);
        s.requester().ask(HwRequest::TorqueOn).unwrap();
        s.end(false);
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
        let (s, out) = session_on(&arm, cal);
        let first = out.states.lock().unwrap()[0].clone();
        assert!(holds(&first) && !first.enabled, "{first:?}");
        // and the doctor will not run on it
        let e = s.requester().ask(HwRequest::Doctor).unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        s.end(false);
    }

    #[test]
    fn the_doctor_runs_on_a_limp_arm_only() {
        let (_arm, s, _out) = session();
        let ask = s.requester();
        assert_eq!(ask.ask(HwRequest::Doctor).unwrap(), Vec::new());
        ask.ask(HwRequest::TorqueOn).unwrap();
        let e = ask.ask(HwRequest::Doctor).unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        // Stop: commands refused, the arm still holds
        ask.ask(HwRequest::Stop).unwrap();
        let e = ask.ask(HwRequest::Doctor).unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        ask.ask(HwRequest::TorqueOff).unwrap();
        assert_eq!(ask.ask(HwRequest::Doctor).unwrap(), Vec::new());
        s.end(false);
    }

    // A motor unplugged mid-session ends it, and the doctor says which.
    #[test]
    fn a_motor_lost_mid_session_ends_it_with_the_doctors_word() {
        let (arm, s, out) = session();
        arm.set_plugged(2, false);
        let ended = out.ended_with();
        assert!(ended.reason.starts_with("error"), "{}", ended.reason);
        assert!(
            ended
                .findings
                .iter()
                .any(|f| f.code == "H003" && f.motor.as_deref() == Some("elbow_flex (id 3)")),
            "{:?}",
            ended.findings
        );
        assert!(!s.is_alive());
        assert_eq!(
            s.requester().ask(HwRequest::TorqueOn).unwrap_err(),
            "the arm is not connected"
        );
    }

    // A doctor queued right behind a torque on sees the arm hold: each request's
    // effect is read back before the next is served.
    #[test]
    fn a_doctor_right_behind_a_torque_on_sees_the_arm_hold() {
        let (_arm, s, _out) = session();
        let envelope = |req, reply| Envelope {
            req,
            state: Arc::new(AtomicU8::new(QUEUED)),
            reply,
        };
        let (on_tx, on_rx) = mpsc::channel();
        let (doc_tx, doc_rx) = mpsc::channel();
        s.mailbox
            .send(envelope(HwRequest::TorqueOn, on_tx))
            .unwrap();
        s.mailbox.send(envelope(HwRequest::Doctor, doc_tx)).unwrap();
        on_rx.recv().unwrap().unwrap();
        let e = doc_rx.recv().unwrap().unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        s.end(false);
    }

    // A request whose caller gave up is withdrawn, never carried out late; a Stop
    // is the exception, as a late hold is still the hold asked for.
    #[test]
    fn a_request_its_caller_gave_up_on_is_not_carried_out() {
        let (tx, rx) = mpsc::channel();
        let r = Requester(tx);
        let e = r
            .ask_within(HwRequest::TorqueOn, Duration::from_millis(20))
            .unwrap_err();
        assert!(e.contains("nothing was done"), "{e}");
        assert!(!rx.try_recv().unwrap().take());
        let e = r
            .ask_within(HwRequest::Stop, Duration::from_millis(20))
            .unwrap_err();
        assert!(e.contains("stays queued"), "{e}");
        assert!(rx.try_recv().unwrap().take());
    }

    // ...and the session thread passes a withdrawn request over.
    #[test]
    fn the_session_passes_a_withdrawn_request_over() {
        let (arm, s, _out) = session();
        let (tx, _rx) = mpsc::channel();
        s.mailbox
            .send(Envelope {
                req: HwRequest::TorqueOn,
                state: Arc::new(AtomicU8::new(WITHDRAWN)),
                reply: tx,
            })
            .unwrap();
        // served after it, so the withdrawn one has been passed over by now
        s.requester().ask(HwRequest::ClearStop).unwrap();
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
        s.end(false);
    }

    #[test]
    fn a_request_queued_when_the_session_ends_is_told_so() {
        let (tx, rx) = mpsc::channel::<Envelope>();
        let r = Requester(tx);
        let gone = std::thread::spawn(move || drop(rx.recv().unwrap()));
        let e = r
            .ask_within(HwRequest::TorqueOn, Duration::from_secs(5))
            .unwrap_err();
        gone.join().unwrap();
        assert_eq!(e, "the arm is not connected");
    }

    // A torque read that fails leaves the flags unknown, not stale, and is due
    // again at once.
    #[test]
    fn a_failed_torque_read_leaves_the_flags_unknown_and_due() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let backend = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut b = LinkState::new(Link::Arm(backend), Some(arm.clone()), None, None);
        let mut t = vec![None; 6];
        let mut off = vec![false; 6];
        assert!(next_torque_read(&mut b, &mut t, &mut off) > Instant::now());
        assert_eq!(t, vec![Some(false); 6]);
        arm.corrupt_next(100);
        let due = next_torque_read(&mut b, &mut t, &mut off);
        assert_eq!(t, vec![None; 6]);
        assert!(due <= Instant::now());
    }

    // A motor that let go by itself (an overload trip) stays off for the jog
    // through a failed torque read: unknown flags would let a press through,
    // and its goal would turn the tripped motor on again. The doctor's view
    // (unknown: holding) is unchanged. A good read that sees it on again (a
    // torque on) is believed.
    #[test]
    fn a_failed_torque_read_does_not_forget_a_trip() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let backend = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut b = LinkState::new(Link::Arm(backend), Some(arm.clone()), None, None);
        b.serve(HwRequest::TorqueOn, false).unwrap();
        let (mut t, mut off) = (vec![None; 6], vec![false; 6]);
        next_torque_read(&mut b, &mut t, &mut off);
        assert!(all_hold(&off), "{t:?}");
        // elbow_flex trips
        let mut bus = FeetechBus::virtual_so101(&arm);
        bus.write_register(caliper::hal::SO101_IDS[2], "torque_enable", 0)
            .unwrap();
        next_torque_read(&mut b, &mut t, &mut off);
        assert!(!all_hold(&off));
        arm.corrupt_next(100);
        next_torque_read(&mut b, &mut t, &mut off);
        assert_eq!(t, vec![None; 6]);
        assert!(holding(&t), "the doctor's view");
        assert!(!all_hold(&off), "the trip was forgotten");
        arm.corrupt_next(0);
        b.serve(HwRequest::TorqueOn, false).unwrap();
        next_torque_read(&mut b, &mut t, &mut off);
        assert!(all_hold(&off), "{t:?}");
    }

    #[test]
    fn the_rate_meter_counts_the_last_second() {
        let t0 = Instant::now();
        let mut m = RateMeter::default();
        let mut hz = 0.0;
        for k in 0..=150 {
            hz = m.tick(t0 + Duration::from_millis(10 * k));
        }
        assert_eq!(hz, 101.0); // 0.5 s to 1.5 s, both ends
    }

    // A few failed reads are a glitch, not the end; the state counts them.
    #[test]
    fn a_few_failed_reads_do_not_end_the_session() {
        let (arm, s, out) = session();
        // a read is 3 tries of 6 answers: 54 bad answers fail 2 or 3 reads in a
        // row (a torque read may take some), well short of the 10 that end it
        arm.corrupt_next(54);
        let st = out.until("failed reads, then reads again", |s| s.read_errors >= 2);
        out.until("reads going on", |s| s.tick > st.tick + 15);
        assert!(out.last().read_errors <= 3, "{}", out.last().read_errors);
        assert!(s.is_alive());
        assert!(out.ended.lock().unwrap().is_empty());
        s.end(false);
    }

    #[test]
    fn a_robot_other_than_the_so101_is_refused() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let backend = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let p = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../oracle/fixtures/robots/dyn_pendulum2.urdf"
        ));
        let other = Arc::new(Model::from_urdf(&p).unwrap());
        let e = HwSession::start(backend, other, Collect::default())
            .err()
            .unwrap();
        assert!(e.contains("not the SO-101"), "{e}");
    }

    // A plan's path into the arm itself (here first below its table) is
    // refused before it reaches the session (here none: a clear one goes on
    // to be told so).
    #[test]
    fn a_plan_into_the_arm_itself_is_refused_before_the_session() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let home = vec![0.0; 6];
        let folded = vec![0.0, 0.0, 1.5, 1.5, 0.0, 0.0];
        let load = |samples| run_load_on(&state, 1, 1, samples, 0.02, vec![true; 6]);
        let e = load(vec![home.clone(), folded]).unwrap_err();
        assert!(e.contains("the plan takes"), "{e}");
        let near = vec![0.2, -0.2, 0.2, 0.2, 0.2, 0.0];
        assert_eq!(load(vec![home, near]).unwrap_err(), not_connected());
    }

    // A plan whose check ends after a newer plan was asked for is not loaded,
    // even when the newer one is refused (a collision): the plan on the arm,
    // and its report, stay.
    #[test]
    fn a_plan_asked_before_a_newer_one_is_not_loaded_after_it() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let home = vec![0.0; 6];
        let folded = vec![0.0, 0.0, 1.5, 1.5, 0.0, 0.0];
        let near = vec![0.2, -0.2, 0.2, 0.2, 0.2, 0.0];
        let old = connect_on(&state, virt(), Collect::default())
            .unwrap()
            .session_id
            .unwrap();
        disconnect(&state).unwrap();
        let sid = connect_on(&state, virt(), Collect::default())
            .unwrap()
            .session_id
            .unwrap();
        let load = |sid, id, samples| run_load_on(&state, sid, id, samples, 0.02, vec![true; 6]);
        let e = load(sid, 9, vec![home.clone(), folded]).unwrap_err();
        assert!(e.contains("the plan takes"), "{e}");
        // a late call from the session before: refused, and it does not reset
        // the newest asked on this one
        let e = load(old, 100, vec![home.clone(), near.clone()]).unwrap_err();
        assert!(e.contains("ended"), "{e}");
        let r = load(sid, 8, vec![home.clone(), near.clone()]);
        assert_eq!(r.unwrap_err(), "plan 8 came after a newer one: not loaded");
        // a newer one goes on to the session
        let r = load(sid, 10, vec![home.clone(), near.clone()]);
        assert!(
            r.as_ref().err().is_none_or(|e| !e.contains("came after")),
            "{r:?}"
        );
        // another session counts its own (a reloaded UI starts from 1 again)
        disconnect(&state).unwrap();
        let next = connect_on(&state, virt(), Collect::default())
            .unwrap()
            .session_id
            .unwrap();
        let r = load(next, 1, vec![home, near]);
        assert!(
            r.as_ref().err().is_none_or(|e| !e.contains("came after")),
            "{r:?}"
        );
        disconnect(&state).unwrap();
    }

    // A joint a plan does not drive (here the gripper) is checked and loaded
    // where the arm is, so the run's press checks it against that: 1.5° off
    // in the plan, it loads and runs. Refused before the check, as the
    // session would: a plan moving it, or one 0.5 rad off (a run's start
    // allows 2°).
    #[test]
    fn a_plan_not_driving_a_joint_is_refused_with_no_reading_to_check_it_at() {
        // Gemini 12 Dec: skipped, the check was left to the session's answer,
        // which a gate made meanwhile would not give
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let plan = vec![vec![0.0; 6], vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.0]];
        let e = run_load_on(
            &state,
            7,
            1,
            plan.clone(),
            0.02,
            vec![true, true, true, true, true, false],
        )
        .unwrap_err();
        assert_eq!(
            e,
            "the arm has no reading yet to check the joints this plan does not drive: plan again"
        );
        // every joint driven: nothing to hold, the session's answer says it
        let e = run_load_on(&state, 7, 1, plan, 0.02, vec![true; 6]).unwrap_err();
        assert!(!e.contains("no reading yet"), "{e}");
    }

    #[test]
    fn a_session_says_its_soft_limits_once_it_can_jog() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |s| s.enabled && s.jog.is_some());
        let soft = soft_limits_of(&state, sid).expect("soft limits");
        let m = so101();
        assert_eq!(soft.len(), m.ndof);
        // inside the model's limits, at least 3° in
        let margin = crate::hw_link::JOG_MARGIN_DEG.to_radians() - 1e-9;
        for (j, &(lo, hi)) in soft.iter().enumerate() {
            let (mlo, mhi) = m.limits[j].unwrap();
            assert!(
                lo < hi && lo >= mlo + margin && hi <= mhi - margin,
                "joint {j}: {lo} {hi}"
            );
        }
        // no such session: nothing to say
        assert_eq!(soft_limits_of(&state, sid + 1), None);
    }

    #[test]
    fn a_joint_a_plan_does_not_drive_is_checked_where_the_arm_is() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        let q0 = out
            .until("a jog ready", |s| s.enabled && s.jog.is_some())
            .q
            .unwrap();
        let plan = |grip: &dyn Fn(f64) -> f64| -> Vec<Vec<f64>> {
            (0..11)
                .map(|k| {
                    let f = k as f64 / 10.0;
                    let mut q = q0.clone();
                    q[0] += 0.1 * f;
                    q[5] = grip(f);
                    q
                })
                .collect()
        };
        let drive = vec![true, true, true, true, true, false];
        let e = run_load_on(
            &state,
            sid,
            1,
            plan(&|f| q0[5] + 0.5 * f),
            0.02,
            drive.clone(),
        )
        .unwrap_err();
        assert_eq!(e, "the plan moves joint 6, which it is not to drive");
        let e =
            run_load_on(&state, sid, 2, plan(&|_| q0[5] + 0.5), 0.02, drive.clone()).unwrap_err();
        assert!(
            e.starts_with("the arm is not at the plan's start (joint 6 is 28.6° off it)"),
            "{e}"
        );
        let near = 1.5f64.to_radians();
        run_load_on(&state, sid, 3, plan(&|_| q0[5] + near), 0.02, drive).unwrap();
        ask(&state, Some(sid), HwRequest::Run { hold: 1, id: 3 }).unwrap();
        ask(&state, Some(sid), HwRequest::JogRelease { hold: 1 }).unwrap();
        disconnect(&state).unwrap();
    }

    #[test]
    fn a_joint_not_driven_takes_the_reading() {
        let drive = [true, false, true];
        let mut s = vec![vec![0.0, 1.0, 0.0], vec![0.5, 1.0, 0.5]];
        hold_undriven(&mut s, &drive, &[9.0, 1.02, 9.0]).unwrap();
        assert_eq!(s, [vec![0.0, 1.02, 0.0], vec![0.5, 1.02, 0.5]]);
        let e = hold_undriven(&mut s, &drive, &[0.0, f64::NAN, 0.0]).unwrap_err();
        assert_eq!(e, "joint 2 reads no angle: try again");
        // a pose that is not one is refused, not overwritten
        let mut bad = vec![vec![0.0, f64::NAN, 0.0], vec![0.5, f64::NAN, 0.5]];
        let e = hold_undriven(&mut bad, &drive, &[9.0, 2.0, 9.0]).unwrap_err();
        assert!(e.starts_with("not a pose: the plan's pose 0"), "{e}");
        // more than a run's start allows from the reading: refused
        let mut far = vec![vec![0.0, 1.0, 0.0], vec![0.5, 1.0, 0.5]];
        let e = hold_undriven(&mut far, &drive, &[9.0, 1.0 + 0.04, 9.0]).unwrap_err();
        assert!(e.contains("joint 2 is 2.3° off it"), "{e}");
        // another length: left for the session to refuse
        let mut odd = vec![vec![0.0, 1.0], vec![0.5, 1.0]];
        hold_undriven(&mut odd, &drive, &[9.0, 2.0, 9.0]).unwrap();
        assert_eq!(odd, [vec![0.0, 1.0], vec![0.5, 1.0]]);
    }

    // A plan through the session thread as the commands run it: loaded (its
    // path checked), held to its end with a press every 0.1 s as the UI sends
    // them, then its report and its export (every row) read back.
    #[test]
    fn a_run_is_reported_and_exported_through_the_session() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let req = HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        let sid = connect_on(&state, req, out.clone())
            .unwrap()
            .session_id
            .unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        let q0 = out
            .until("a jog ready", |s| s.enabled && s.jog.is_some())
            .q
            .unwrap();
        // the pan 0.2 rad, eased, over 0.5 s of plan
        let samples: Vec<Vec<f64>> = (0..26)
            .map(|k| {
                let f = k as f64 / 25.0;
                let mut q = q0.clone();
                q[0] += 0.2 * f * f * (3.0 - 2.0 * f);
                q
            })
            .collect();
        let drive = vec![true, true, true, true, true, false];
        run_load_on(&state, sid, 7, samples, 0.02, drive).unwrap();
        let at_end = |s: &HwStateEvent| {
            let run = s.jog.as_ref().and_then(|j| j.run.as_ref());
            run.is_some_and(|r| r.t >= r.duration)
        };
        // pressed every 40 ms; a stall past the 0.3 s heartbeat ends the hold
        // (as it must: main's CI runner stalled so, three times) and the run
        // is held again, as the UI's next press would
        let mut hold = 1;
        for _ in 0..125 {
            if let Err(e) = ask(&state, Some(sid), HwRequest::Run { hold, id: 7 }) {
                assert_eq!(e, "that hold is over");
                hold += 1;
                ask(&state, Some(sid), HwRequest::Run { hold, id: 7 }).unwrap();
            }
            std::thread::sleep(Duration::from_millis(40));
            if out.states.lock().unwrap().last().is_some_and(at_end) {
                break;
            }
        }
        ask(&state, Some(sid), HwRequest::JogRelease { hold }).unwrap();
        out.until("the run at its end", at_end);
        let log = run_log_of(&state, sid, 7).unwrap();
        let r = crate::run_report::report(7, &log, REPORT_POINTS);
        // rows while held, one a read (100 Hz if the bus keeps up; a loaded CI
        // runner read 18 in 0.6 s), not the read rate
        assert!(
            r.rows >= 10 && r.held > 0.2 && !r.truncated,
            "{} rows, {} s",
            r.rows,
            r.held
        );
        // the pan lagged, never as far as the latch (10°)
        assert!(
            r.joints[0].max > 0.0 && r.joints[0].max < 10f64.to_radians(),
            "{:?}",
            r.joints[0]
        );
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("caliper-run-export-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("run.CSV");
        run_export(&state, sid, 7, csv.to_str().unwrap()).unwrap();
        let text = std::fs::read_to_string(&csv).unwrap();
        assert_eq!(
            text.lines().count(),
            log.rows() + 1,
            "a header and every row"
        );
        assert!(
            text.starts_with("held_s,t_s,hold_start,shoulder_pan_goal_deg"),
            "{}",
            &text[..80]
        );
        let json = dir.join("run.json");
        run_export(&state, sid, 7, json.to_str().unwrap()).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
        assert_eq!(doc["goal"].as_array().unwrap().len(), log.rows());
        // another plan's: none to report
        assert!(run_log_of(&state, sid, 8)
            .unwrap_err()
            .contains("no longer on the arm"));
        let s = state.hw.lock().unwrap().take().unwrap();
        s.end(false);
    }

    // A port that will not open: refused, with what the doctor found.
    #[test]
    fn a_refused_connect_carries_the_doctors_findings() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let req = HwConnectReq {
            port: "/dev/caliper-no-such-port".into(),
            calibration: None,
        };
        let r = connect_on(&state, req, Collect::default()).unwrap();
        assert_eq!(r.session_id, None);
        // with no calibration it would have connected uncalibrated: it is the
        // port that refuses
        assert!(r.error.is_some());
        assert_eq!(r.findings[0].code, "H001");
        assert!(!is_connected(&state));
    }

    struct NoLive;
    impl crate::live::LiveEmitter for NoLive {
        fn state(&self, _: &crate::live::LiveStateEvent) {}
        fn ended(&self, _: &crate::live::LiveEndedEvent) {}
    }

    // The live simulation and the arm both drive the arm on screen: one at a time.
    #[test]
    fn the_live_simulation_and_the_arm_exclude_each_other() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let virt = || HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        crate::live::test_start_builtin(&state, vec![0.0; 6], 20.0, 2.0, NoLive).unwrap();
        let e = connect_on(&state, virt(), Collect::default()).unwrap_err();
        assert!(e.contains("live simulation"), "{e}");
        assert!(!is_connected(&state));

        crate::live::live_stop_impl(&state).unwrap();
        connect_on(&state, virt(), Collect::default()).unwrap();
        let Err(e) = crate::live::test_start_builtin(&state, vec![0.0; 6], 20.0, 2.0, NoLive)
        else {
            panic!("the live simulation started with the arm connected");
        };
        assert!(e.contains("disconnect the arm"), "{e}");
        let s = state.hw.lock().unwrap().take().unwrap();
        s.end(false);
    }

    #[test]
    fn the_virtual_arm_connects_and_is_kept_across_reconnects() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let virt = || HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        let out = Collect::default();
        let r = connect_on(&state, virt(), out.clone()).unwrap();
        assert!(r.session_id.is_some(), "{r:?}");
        assert!(is_connected(&state));
        let (arm, _) = virtual_arm(&state).unwrap();
        arm.hand_to(4, -40.0, 200.0);
        out.until("wrist_roll at -40°", |s| {
            (s.q.as_ref().unwrap()[4].to_degrees() + 40.0).abs() < 1.0
        });

        // connecting again ends the first session and finds the arm where it was
        let out2 = Collect::default();
        connect_on(&state, virt(), out2.clone()).unwrap();
        assert_eq!(out.ended_with().reason, "superseded");
        out2.until("wrist_roll still at -40°", |s| {
            (s.q.as_ref().unwrap()[4].to_degrees() + 40.0).abs() < 1.0
        });
        let s = state.hw.lock().unwrap().take().unwrap();
        s.end(false);
    }

    // The whole way: the virtual arm and a camera, takes with the jog, into a
    // dataset on disk; what spoils a take, and what the open dataset forbids.
    #[test]
    fn the_connected_arm_and_a_camera_record_a_dataset() {
        use caliper_record::State;
        let dir = std::env::temp_dir().join(format!("caliper-studio-rec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root = dir.join("set");
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let connect = HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        let sid = connect_on(&state, connect, out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("a first state", |_| true);
        let camera = caliper_camera::list_virtual().remove(0);
        let format = camera.formats[0];
        crate::rec::start_camera(&state, camera.id.clone(), format).unwrap();
        let req = || crate::rec::RecOpenReq {
            session_id: sid,
            root: root.clone(),
            fps: 30,
            cameras: vec![crate::rec::PickedCamera {
                id: camera.id.clone(),
                name: "front".into(),
            }],
        };
        crate::rec::open_dataset(&state, req()).unwrap();
        let e = crate::rec::open_dataset(&state, req()).unwrap_err();
        assert!(e.contains("close it first"), "{e}");
        assert!(crate::rec::start_camera(&state, camera.id.clone(), format).is_err());
        assert!(crate::rec::stop_camera(&state, &camera.id).is_err());
        let first = crate::rec::status(&state.rec).dataset.unwrap().id;
        let wait = |what: &str, f: &dyn Fn(&crate::rec::RecStatusDto) -> bool| {
            let begun = Instant::now();
            while !f(&crate::rec::status(&state.rec)) {
                assert!(begun.elapsed() < Duration::from_secs(20), "{what}");
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        let json = |s: &crate::rec::RecStatusDto| serde_json::to_value(s).unwrap();
        wait("arm and camera to be heard", &|s| {
            let v = json(s);
            let sources = v["dataset"]["sources"].as_array().unwrap();
            sources.len() == 2 && sources.iter().all(|s| s["ok"] == true)
        });
        let rec = |f: &dyn Fn(
            &caliper_record::Recorder,
        )
            -> Result<Option<caliper_record::Take>, caliper_record::Error>| {
            let id = crate::rec::status(&state.rec).dataset.unwrap().id;
            crate::rec::with(&state, id, f)
        };

        // limp, there is no action to record; the calibration stays as it is
        let e = rec(&|r| r.start("wave").map(|_| None)).unwrap_err();
        assert!(e.contains("holds no goal"), "{e}");
        let e = ask(&state, Some(sid), HwRequest::CalibrateStart).unwrap_err();
        assert!(e.contains("close the dataset first"), "{e}");
        // nor is another one's tap taken: what is written would not be this arm's
        let mut other = arm_facts_of(&state, sid).unwrap().calibration;
        other["shoulder_pan"]["homing_offset"] = serde_json::json!(1234);
        let arm = crate::rec::with(&state, first, |r| Ok(r.arm())).unwrap();
        let tap = Some(Tap(arm, other));
        let e = ask(&state, Some(sid), HwRequest::Record { tap }).unwrap_err();
        assert!(e.contains("calibrated meanwhile"), "{e}");

        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |s| s.enabled && s.jog.is_some());
        begin(&state, "wave");
        for hold in 1..=12 {
            let dir = 1;
            let _ = ask(
                &state,
                Some(sid),
                HwRequest::Jog {
                    hold,
                    joint: 0,
                    dir,
                },
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        ask(&state, Some(sid), HwRequest::JogRelease { hold: 12 }).unwrap();
        let good = rec(&|r| r.stop().map(Some)).unwrap().unwrap();
        assert_eq!(good.faults, vec![]);
        rec(&|r| r.keep(good.id, false).map(|()| None)).unwrap();
        wait("the take to be saved and checked", &|s| {
            json(s)["dataset"]["checked"] == 1
        });

        // Stop is no part of a demonstration
        begin(&state, "wave");
        ask(&state, Some(sid), HwRequest::Stop).unwrap();
        let bad = rec(&|r| r.stop().map(Some)).unwrap().unwrap();
        assert_eq!(bad.faults[0].what, "Stop was pressed", "{bad:?}");
        assert!(rec(&|r| r.keep(bad.id, false).map(|()| None)).is_err());
        let takes = rec(&|r| Ok(r.takes().into_iter().next())).unwrap().unwrap();
        assert_eq!(takes.state, State::Saved { episode: 0 });

        // nor is a joint that ran into something
        ask(&state, Some(sid), HwRequest::ClearStop).unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |s| s.enabled && s.jog.is_some());
        begin(&state, "wave");
        let arm = state.hw_virtual.lock().unwrap().as_ref().unwrap().0.clone();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        let pan = HwRequest::Jog {
            hold: 20,
            joint: 0,
            dir: 1,
        };
        let begun = Instant::now();
        while ask(&state, Some(sid), pan.clone()).is_ok() {
            assert!(begun.elapsed() < Duration::from_secs(10), "never latched");
            std::thread::sleep(Duration::from_millis(50));
        }
        let bad = rec(&|r| r.stop().map(Some)).unwrap().unwrap();
        let what = &bad.faults[0].what;
        assert!(what.contains("held where it was: joint 1"), "{bad:?}");
        // kept all the same, and closed at once: whoever closes it (the button,
        // quitting) goes on only when it is saved
        rec(&|r| r.keep(bad.id, true).map(|()| None)).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| crate::rec::close_dataset(&state).unwrap());
            std::thread::sleep(Duration::from_millis(30));
            crate::rec::close_dataset(&state).unwrap();
            let set = caliper_dataset::DatasetReader::open(&root).unwrap();
            assert_eq!(set.info().total_episodes, 2);
        });

        // gone on with: what is in it is not news, and another camera under the
        // same name is another dataset
        crate::rec::open_dataset(&state, req()).unwrap();
        let v = json(&crate::rec::status(&state.rec));
        assert_eq!(
            (&v["dataset"]["checked"], &v["dataset"]["episodes"]),
            (&2.into(), &2.into())
        );
        // what was meant for the opening before does nothing to this one
        let e = crate::rec::with(&state, first, |r| r.start("wave")).unwrap_err();
        assert!(e.contains("not open any more"), "{e}");
        crate::rec::close_dataset(&state).unwrap();
        let another = caliper_camera::list_virtual().remove(1);
        crate::rec::start_camera(&state, another.id.clone(), another.formats[0]).unwrap();
        let mut other = req();
        other.cameras[0].id = another.id;
        let e = crate::rec::open_dataset(&state, other).unwrap_err();
        assert!(e.contains("cameras.front"), "{e}");
        // no dataset is open, so nothing is tied to this calibration
        ask(&state, Some(sid), HwRequest::TorqueOff).unwrap();
        ask(&state, Some(sid), HwRequest::CalibrateStart).unwrap();
        ask(&state, Some(sid), HwRequest::CalibrateCancel).unwrap();

        let set = caliper_dataset::DatasetReader::open(&root).unwrap();
        let ep = set.read_episode(0).unwrap();
        let col = |name: &str| ep.features[name].clone();
        let (q, a, asked) = (
            col("observation.state"),
            col("action"),
            col("caliper.requested"),
        );
        assert!(ep.len() > 12, "{}", ep.len());
        // in LeRobot's units: the pan turned some 15 degrees (more where the hold
        // was let go of late), led by its goal, which is a whole step of the servo
        // (360/4096 of a turn)
        let turned = q.last().unwrap()[0] - q[0][0];
        assert!((3.0..90.0).contains(&turned), "{turned}");
        let k = q.len() / 2;
        assert!(a[k][0] > q[k][0] && a[k][0] - q[k][0] < 10.0);
        for (a, r) in a.iter().zip(&asked) {
            assert!((a[0] - r[0]).abs() < 0.5, "{a:?} {r:?}");
            assert!((0.0..=100.0).contains(&a[5]), "the gripper: {a:?}");
        }
        let said = std::fs::read_to_string(root.join("meta/caliper_sessions.json")).unwrap();
        for word in ["homing_offset", "p_coefficient", "front", "shoulder_pan"] {
            assert!(said.contains(word), "{word}: {said}");
        }
        let s = state.hw.lock().unwrap().take().unwrap();
        s.end(false);
    }

    /// The app with the virtual arm connected and under torque, and a leader a
    /// test holds.
    fn led() -> (AppState, u64, Collect, VirtualLeader) {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |s| s.enabled && s.jog.is_some());
        let leader = VirtualLeader::new().unwrap();
        leader.pose([0.0; 6]);
        *state.hw_virtual_leader.lock().unwrap() = Some(leader.clone());
        (state, sid, out, leader)
    }

    fn lead_req(port: &str) -> LeaderConnectReq {
        LeaderConnectReq {
            port: port.into(),
            calibration: None,
        }
    }

    // The whole way: the arm follows the leader and the take says so. The state
    // is the arm's, the action what it was sent, what was asked for the
    // leader's own numbers; and the leader is written down with the dataset.
    #[test]
    fn a_take_of_a_following_arm_says_what_leader_and_arm_did() {
        let (state, sid, out, leader) = led();
        connect_leader(&state, sid, lead_req(VIRTUAL_LEADER)).unwrap();
        out.until("the leader", |s| {
            s.leader.as_ref().is_some_and(|l| l.problem.is_none())
        });
        let root = std::env::temp_dir().join(format!("caliper-led-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let root = root.join("set");
        let req = crate::rec::RecOpenReq {
            session_id: sid,
            root: root.clone(),
            fps: 30,
            cameras: vec![],
        };
        crate::rec::open_dataset(&state, req).unwrap();
        let rec = |f: &dyn Fn(&caliper_record::Recorder) -> Result<(), caliper_record::Error>| {
            in_set(&state, f).unwrap()
        };
        let done = AtomicBool::new(false);
        let take = std::thread::scope(|scope| {
            // Follow held, at a speed the leader's hand (60°/s) is faster than
            let state = &state;
            scope.spawn(|| {
                let mut hold = 1;
                while !done.load(Ordering::Relaxed) {
                    let speed_deg = 30.0;
                    let press = HwRequest::Follow { hold, speed_deg };
                    // over: the machine stalled, and the leader was silent (as it
                    // must be); switched on again
                    if ask(state, Some(sid), press).is_err() {
                        hold += 1;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                let _ = ask(state, Some(sid), HwRequest::JogRelease { hold });
            });
            // (said, not asserted, until the presses have ended)
            let steps = || -> Result<caliper_record::Take, String> {
                let matched = |s: &HwStateEvent| {
                    let f = s.leader.as_ref().and_then(|l| l.follow.as_ref());
                    f.is_some_and(|f| f.matched && f.to_go_deg < 0.5)
                };
                for _ in 0..5 {
                    leader.pose([0.0; 6]);
                    std::thread::sleep(Duration::from_millis(100));
                    let begun = Instant::now();
                    while !matched(&out.last()) {
                        if begun.elapsed() > Duration::from_secs(10) {
                            return Err(format!("no match: {:?}", out.last().leader));
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    rec(&|r| r.start("follow").map(drop));
                    leader.pose([40.0, 0.0, 0.0, 0.0, 0.0, 20.0]);
                    std::thread::sleep(Duration::from_millis(2200));
                    let take = in_set(state, |r| r.stop())?;
                    let stalled =
                        |f: &caliper_record::Fault| f.what.contains("nothing came from it");
                    if !take.faults.iter().any(stalled) {
                        return Ok(take);
                    }
                    rec(&|r| r.discard(take.id));
                }
                Err("the machine stalled in five takes".into())
            };
            let take = steps();
            done.store(true, Ordering::Relaxed);
            take
        })
        .unwrap();
        assert_eq!(take.faults, vec![]);
        rec(&|r| r.keep(take.id, false));
        crate::rec::close_dataset(&state).unwrap();

        let ep = caliper_dataset::DatasetReader::open(&root)
            .unwrap()
            .read_episode(0)
            .unwrap();
        let col = |name: &str| ep.features[name].clone();
        let (q, sent, asked) = (
            col("observation.state"),
            col("action"),
            col("caliper.requested"),
        );
        assert!(ep.len() > 55, "{}", ep.len());
        // the leader's own numbers, by its own calibration
        let mut there = caliper::hal::So101Leader::virtual_so101(&leader.arm, leader.cal).unwrap();
        let end = there.read().unwrap().units;
        assert!(
            (end[0] - 45.0).abs() < 1.0,
            "its middle is not its zero: {end:?}"
        );
        let last = ep.len() - 1;
        for j in 0..6 {
            let row = (q[last][j], sent[last][j], asked[last][j]);
            assert!(
                (f64::from(row.2) - end[j]).abs() < 0.3,
                "{j}: {row:?} {end:?}"
            );
            assert!((row.0 - row.2).abs() < 0.6, "{j}: {row:?}");
        }
        // on the way, the arm is sent less than is asked: 30°/s, a third of a
        // row's 30 Hz and a step's rounding at the most; the state is the arm's, a
        // servo's lag behind what it was sent (a machine that stands still for a
        // moment does the moment's work in the row after it: a few may be off)
        let (mut behind, mut late) = (0.0f32, vec![]);
        for k in 1..ep.len() {
            let (step, lag) = (sent[k][0] - sent[k - 1][0], q[k][0] - sent[k][0]);
            assert!(step.abs() < 5.0 && lag.abs() < 5.0, "row {k}: {step} {lag}");
            if step.abs() >= 2.0 || lag.abs() >= 2.5 {
                late.push((k, step, lag));
            }
            assert!(asked[k][0] >= sent[k][0] - 0.1, "row {k}");
            behind = behind.max(asked[k][0] - sent[k][0]);
        }
        assert!(late.len() <= 4, "{late:?}");
        assert!(behind > 10.0, "{behind}");
        let said = std::fs::read_to_string(root.join("meta/caliper_sessions.json")).unwrap();
        let said: serde_json::Value = serde_json::from_str(&said).unwrap();
        let text = said.to_string();
        assert!(text.contains("\"leader\""), "{text}");
        let offset = leader.cal.motors()[1].homing_offset;
        assert!(text.contains(&offset.to_string()), "{offset}: {text}");
        disconnect(&state).unwrap();
    }

    /// Keep pressing `press` for `secs`, then let go of `hold`.
    fn hold_down(state: &AppState, sid: u64, hold: u64, secs: f64, press: HwRequest) {
        let begun = Instant::now();
        while begun.elapsed().as_secs_f64() < secs {
            ask(state, Some(sid), press.clone()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
        }
        ask(state, Some(sid), HwRequest::JogRelease { hold }).unwrap();
    }

    /// A virtual arm holding itself, with a new dataset open.
    fn recording(name: &str) -> (AppState, u64, Collect, std::path::PathBuf) {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let r = connect_on(&state, virt(), out.clone()).unwrap();
        let sid = r.session_id.unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |s| s.enabled && s.jog.is_some());
        let dir = std::env::temp_dir().join(format!("caliper-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root = dir.join("set");
        open_again(&state, sid, &root);
        (state, sid, out, root)
    }

    fn open_again(state: &AppState, session_id: u64, root: &std::path::Path) {
        let req = crate::rec::RecOpenReq {
            session_id,
            root: root.to_path_buf(),
            fps: 30,
            cameras: vec![],
        };
        crate::rec::open_dataset(state, req).unwrap();
    }

    /// Begin a take, as soon as one can: a machine that stands still for a moment
    /// hears nothing from the arm in it, and none begins then.
    fn begin(state: &AppState, task: &str) {
        let begun = Instant::now();
        while let Err(e) = in_set(state, |r| r.start(task).map(drop)) {
            assert!(begun.elapsed() < Duration::from_secs(20), "{e}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Record what `moves` does as an episode, bad or not (a busy machine leaves
    /// gaps), and wait for it to be there.
    fn episode(state: &AppState, task: &str, moves: impl FnOnce()) {
        begin(state, task);
        let begun = Instant::now();
        moves();
        std::thread::sleep(Duration::from_millis(300));
        let before = in_set(state, |r| Ok(r.episodes())).unwrap();
        let take = in_set(state, |r| r.stop()).unwrap();
        in_set(state, |r| r.keep(take.id, true)).unwrap();
        while in_set(state, |r| Ok(r.episodes())).unwrap() == before {
            assert!(begun.elapsed() < Duration::from_secs(60), "not saved");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    // There and back: an episode recorded on the virtual arm, its start gone to, and
    // run from the plan made of it while that is recorded too. What the servos were
    // sent the second time is what they were sent the first, joint by joint, all the
    // way along.
    #[test]
    fn an_episode_replayed_sends_the_servos_what_was_recorded() {
        let (state, sid, out, root) = recording("replay");
        let jog = |hold, joint, dir| HwRequest::Jog { hold, joint, dir };
        hold_down(&state, sid, 1, 1.0, jog(1, 5, 1)); // open
        episode(&state, "pick it up", || {
            hold_down(&state, sid, 2, 0.6, jog(2, 0, 1));
            hold_down(&state, sid, 3, 0.7, jog(3, 5, -1));
            hold_down(&state, sid, 4, 0.5, jog(4, 2, -1));
            hold_down(&state, sid, 5, 0.3, jog(5, 0, -1));
        });
        let id = crate::rec::status(&state.rec).dataset.unwrap().id;
        let plan = crate::rec::replay(&state, id, 0).unwrap();
        let said = serde_json::to_value(&plan).unwrap();
        assert_eq!(said["kind"], "replay");
        assert_eq!(
            said["episode"],
            serde_json::json!({"index": 0, "task": "pick it up"})
        );
        assert_eq!(plan.frames.len(), plan.q.len());
        assert_eq!(plan.times.len(), plan.q.len());
        assert!((plan.duration - (plan.q.len() - 1) as f64 / 30.0).abs() < 1e-9);

        let run = |s: &HwStateEvent| s.jog.as_ref().and_then(|j| j.run.clone());
        let to_its_end = |id: u64, mut hold: u64| {
            let begun = Instant::now();
            while run(&out.last()).is_none_or(|r| r.id != id || r.t < r.duration) {
                // (pressed too late on a busy machine, that hold is over: once more)
                if let Err(e) = ask(&state, Some(sid), HwRequest::Run { hold, id }) {
                    assert_eq!(e, crate::hw_link::HOLD_OVER);
                    hold += 1;
                }
                assert!(
                    begun.elapsed() < Duration::from_secs(60),
                    "{:?}",
                    out.last().jog
                );
                std::thread::sleep(Duration::from_millis(30));
            }
            ask(&state, Some(sid), HwRequest::JogRelease { hold }).unwrap();
        };
        let load = |id: u64, plan: &crate::TrajectoryDto| {
            run_load_on(&state, sid, id, plan.q.clone(), plan.dt, vec![true; 6]).unwrap();
        };
        // off its start: the way there is a plan too, which opens the gripper again
        load(1, &plan);
        let there = |s: &HwStateEvent| run(s).is_some_and(|r| r.id == 1);
        let off = out.until("the plan loaded", there);
        assert!(run(&off).unwrap().off.is_some());
        let req = serde_json::json!({
            "qStart": out.last().q, "qGoal": plan.q[0], "drive": vec![true; 6], "sessionId": sid,
        });
        let soft = soft_limits_of(&state, sid);
        let way = serde_json::from_value(req).unwrap();
        let way = crate::plan_for_arm_on(&so101(), &way, soft.as_deref()).unwrap();
        assert!(way.q[0][5] < plan.q[0][5] - 0.2, "the gripper was closed");
        load(2, &way);
        to_its_end(2, 100);
        load(3, &plan);
        out.until("the plan at its start", |s| {
            run(s).is_some_and(|r| r.id == 3 && r.off.is_none())
        });
        episode(&state, "pick it up", || to_its_end(3, 200));
        crate::rec::close_dataset(&state).unwrap();
        disconnect(&state).unwrap();

        let set = caliper_dataset::DatasetReader::open(&root).unwrap();
        let sent = |k: usize| set.read_episode(k).unwrap().features["action"].clone();
        let (first, again) = (sent(0), sent(1));
        for j in [0, 2, 5] {
            let at = |r: &Vec<f32>| r[j];
            let most = first.iter().map(at).fold(f32::MIN, f32::max);
            let least = first.iter().map(at).fold(f32::MAX, f32::min);
            assert!(most - least > 5.0, "joint {j} moved: {least} to {most}");
        }
        // by the way along the path, not by time (a replay may be slower): each row is on
        // the other's, never before the row before it. Where a machine stood still, a take
        // lacks the rows of that time: the way is straight there, and may cut a corner.
        let off = |a: &[f32], b: &[f32]| {
            let d = a.iter().zip(b).map(|(x, y)| (x - y).abs());
            d.fold(0.0, f32::max)
        };
        let along = |a: &[Vec<f32>], b: &[Vec<f32>]| {
            let mut from = 0;
            for (k, row) in a.iter().enumerate() {
                let like = (from..b.len()).find(|&i| {
                    let (p, q) = (&b[i], &b[(i + 1).min(b.len() - 1)]);
                    let on = |f: f32| -> Vec<f32> {
                        p.iter().zip(q).map(|(p, q)| p + (q - p) * f).collect()
                    };
                    let far = (off(p, q) / 2.0).max(1.0);
                    (0..=10).any(|f| off(row, &on(f as f32 / 10.0)) < far)
                });
                from = like.unwrap_or_else(|| panic!("row {k} {row:?} has no like after {from}"));
            }
        };
        let begins = again
            .iter()
            .position(|r| off(r, &first[0]) < 0.5)
            .unwrap_or(0);
        along(&first, &again[begins..]);
        along(&again[begins..], &first);
    }

    // What is asked of a dataset that has gone, or of an episode that is not there or
    // cannot be read, is refused by name; so is one while a take is being recorded.
    #[test]
    fn only_an_episode_of_the_open_dataset_is_replayed() {
        let (state, sid, _, root) = recording("replay-no");
        let id = |state: &AppState| crate::rec::status(&state.rec).dataset.unwrap().id;
        let first = id(&state);
        let no = |dataset: u64, episode: usize, why: &str| {
            let e = crate::rec::replay(&state, dataset, episode)
                .err()
                .expect(why);
            assert!(e.contains(why), "{e}");
        };
        episode(&state, "wave", || {
            let press = HwRequest::Jog {
                hold: 1,
                joint: 0,
                dir: 1,
            };
            hold_down(&state, sid, 1, 0.4, press);
        });
        let plan = crate::rec::replay(&state, first, 0).unwrap();
        // it is what the arm was sent, not where it was (the two are near each other)
        let other = |root: &std::path::Path, column: &str| {
            let (mut ep, set) = crate::rec::read_episode(root, 0)?;
            ep.features
                .get_mut(column)
                .unwrap()
                .iter_mut()
                .for_each(|r| r[2] += 9.0);
            Ok((ep, set))
        };
        for (column, moved) in [("observation.state", 0.0), ("action", 9.0)] {
            let p = crate::rec::replay_read(&state, first, 0, |r| other(r, column)).unwrap();
            let by = (p.q[0][2] - plan.q[0][2]).to_degrees();
            assert!((by - moved).abs() < 0.01, "{column}: {by}");
        }
        no(first, 1, "episode 1: ");
        begin(&state, "by hand");
        no(first, 0, "a take is being recorded");
        let take = in_set(&state, |r| r.stop()).unwrap();
        in_set(&state, |r| r.discard(take.id)).unwrap();

        crate::rec::close_dataset(&state).unwrap();
        no(first, 0, "not open any more");
        // the same folder opened again is another opening
        open_again(&state, sid, &root);
        no(first, 0, "not open any more");
        let second = id(&state);
        crate::rec::replay(&state, second, 0).unwrap();
        // closed while it is read (which its lock does not keep from), or closed and
        // opened again: what was read is not wanted any more
        for again in [true, false] {
            let now = id(&state);
            let read = crate::rec::replay_read(&state, now, 0, |root| {
                crate::rec::close_dataset(&state).unwrap();
                if again {
                    open_again(&state, sid, root);
                }
                crate::rec::read_episode(root, 0)
            });
            let e = read.err().expect("not open any more");
            assert!(e.contains("not open any more"), "{again}: {e}");
        }
        open_again(&state, sid, &root);
        let second = id(&state);
        // the arm gone, its limits and its calibration are not known
        ask(&state, Some(sid), HwRequest::TorqueOff).unwrap();
        disconnect(&state).unwrap();
        assert!(crate::rec::replay(&state, second, 0).is_err());
        crate::rec::close_dataset(&state).unwrap();
    }

    // A take goes bad, by the leader's name, when the leader does.
    #[test]
    fn a_leader_unplugged_spoils_the_take() {
        let (state, sid, out, leader) = led();
        connect_leader(&state, sid, lead_req(VIRTUAL_LEADER)).unwrap();
        out.until("the leader", |s| {
            s.leader.as_ref().is_some_and(|l| l.problem.is_none())
        });
        let root = std::env::temp_dir().join(format!("caliper-unled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let req = crate::rec::RecOpenReq {
            session_id: sid,
            root: root.join("set"),
            fps: 30,
            cameras: vec![],
        };
        crate::rec::open_dataset(&state, req).unwrap();
        out.until("the recorder to hear the arm", |_| {
            in_set(&state, |r| Ok(r.health().commanded)).unwrap()
        });
        let press = |hold: u64| {
            let press = HwRequest::Follow {
                hold,
                speed_deg: 120.0,
            };
            ask(&state, Some(sid), press)
        };
        // (a machine that stands still for a moment ends a following by itself: begun
        // again then, with another take)
        let follows = |hold: u64| {
            press(hold).ok()?;
            let take = in_set(&state, |r| r.start("follow")).ok()?;
            std::thread::sleep(Duration::from_millis(100));
            if press(hold).is_ok() {
                return Some(hold);
            }
            in_set(&state, |r| r.stop()).unwrap();
            in_set(&state, |r| r.discard(take)).unwrap();
            None
        };
        let hold = (1..50).find_map(|hold| {
            let on = follows(hold);
            if on.is_none() {
                std::thread::sleep(Duration::from_millis(100));
            }
            on
        });
        let hold = hold.expect("it follows");
        leader.arm.set_plugged(0, false);
        let begun = Instant::now();
        while press(hold).is_ok() {
            assert!(begun.elapsed() < Duration::from_secs(5), "it goes on");
            std::thread::sleep(Duration::from_millis(50));
        }
        let ended = out.until("the reason", |s| {
            s.leader.as_ref().is_some_and(|l| l.ended.is_some())
        });
        let why = ended.leader.unwrap().ended.unwrap();
        // (whichever is known first: that it is silent, or that it is gone)
        let said = ["leader: nothing came from it", "leader: it is gone"];
        assert!(said.iter().any(|w| why.starts_with(w)), "{why}");
        let take = in_set(&state, |r| r.stop()).unwrap();
        assert!(take.faults.iter().any(|f| f.what == why), "{take:?}");
        crate::rec::close_dataset(&state).unwrap();
        disconnect(&state).unwrap();
    }

    // A motor's torque goes off by itself, the arm holding still or following a
    // press: the take says that, and what the motor reports if it does; switched
    // off by the user, it says that.
    #[test]
    fn a_take_says_why_the_torque_went_off() {
        type Off<'a> = (&'a str, &'a dyn Fn(&AppState, u64, &VirtualArm));
        let motor_off = |arm: &VirtualArm| {
            FeetechBus::virtual_so101(arm)
                .write_register(2, "torque_enable", 0)
                .unwrap()
        };
        // jogged until the arm refuses, `off` between the presses (a goal sent in
        // between turns a torque on again)
        let jogged = |state: &AppState, sid: u64, off: &dyn Fn()| {
            let begun = Instant::now();
            let press = HwRequest::Jog {
                hold: 1,
                joint: 0,
                dir: 1,
            };
            while ask(state, Some(sid), press.clone()).is_ok() {
                off();
                assert!(begun.elapsed() < Duration::from_secs(5), "it goes on");
            }
        };
        let cases: [Off; 5] = [
            ("a motor's torque went off", &|_, _, arm| motor_off(arm)),
            ("a motor's torque went off", &|state, sid, arm| {
                jogged(state, sid, &|| motor_off(arm));
            }),
            ("(shoulder_lift) reports overheating", &|_, _, arm| {
                arm.set_temperature(1, 90.0);
            }),
            ("(shoulder_lift) reports overheating", &|state, sid, arm| {
                jogged(state, sid, &|| arm.set_temperature(1, 90.0))
            }),
            ("it was switched off", &|state, sid, _| {
                ask(state, Some(sid), HwRequest::TorqueOff).unwrap();
            }),
        ];
        for (n, (what, off)) in cases.into_iter().enumerate() {
            let (state, sid, out, _) = recording(&format!("let-go-{n}"));
            let arm = virtual_arm(&state).unwrap().0;
            out.until("the recorder to hear the arm", |_| {
                in_set(&state, |r| Ok(r.health().commanded)).unwrap()
            });
            begin(&state, "hold still");
            std::thread::sleep(Duration::from_millis(100));
            off(&state, sid, &arm);
            out.until("the arm let go", |s| !s.enabled);
            std::thread::sleep(Duration::from_millis(50));
            let take = in_set(&state, |r| r.stop()).unwrap();
            let said = take.faults.iter().any(|f| f.what.contains(what));
            assert!(said, "{n}: {take:?}");
            crate::rec::close_dataset(&state).unwrap();
            disconnect(&state).unwrap();
        }
    }

    /// Something done in the open dataset.
    fn in_set<T>(
        state: &AppState,
        f: impl FnOnce(&caliper_record::Recorder) -> Result<T, caliper_record::Error>,
    ) -> Result<T, String> {
        let id = crate::rec::status(&state.rec).dataset.unwrap().id;
        crate::rec::with(state, id, f)
    }

    #[test]
    fn a_leader_is_another_arm_and_goes_with_the_session() {
        let (state, sid, out, leader) = led();
        let refused = |req| connect_leader(&state, sid, req).unwrap_err();
        assert!(refused(lead_req(VIRTUAL)).contains("another one"));
        assert!(refused(lead_req("/dev/none")).contains("calibration file"));
        let e = connect_leader(&state, sid + 1000, lead_req(VIRTUAL_LEADER)).unwrap_err();
        assert!(e.contains("not connected"), "{e}");
        // a real arm is not led by a made-up hand
        state.hw.lock().unwrap().as_mut().unwrap().port = "/dev/arm".into();
        assert!(refused(lead_req(VIRTUAL_LEADER)).contains("virtual arm only"));
        assert!(refused(lead_req("/dev/arm")).contains("another one"));
        state.hw.lock().unwrap().as_mut().unwrap().port = VIRTUAL.into();

        // its motors hold another calibration than the one given: refused
        let mut wrong = leader.clone();
        wrong.cal = calibrate_virtual(&VirtualArm::so101()).unwrap();
        *state.hw_virtual_leader.lock().unwrap() = Some(wrong);
        assert!(refused(lead_req(VIRTUAL_LEADER)).contains("different calibration"));
        *state.hw_virtual_leader.lock().unwrap() = Some(leader.clone());

        connect_leader(&state, sid, lead_req(VIRTUAL_LEADER)).unwrap();
        out.until("the leader", |s| s.leader.is_some());
        disconnect_leader(&state, sid).unwrap();
        out.until("no leader", |s| s.leader.is_none());
        connect_leader(&state, sid, lead_req(VIRTUAL_LEADER)).unwrap();
        disconnect(&state).unwrap();
        assert!(
            state.hw_leader.lock().unwrap().is_none(),
            "its port is free"
        );
    }

    // A leader that hangs holds up nothing: the session reads the arm and takes
    // a Stop as ever while the leader's thread is stuck in a read.
    #[test]
    fn a_leader_that_hangs_does_not_hold_up_the_arm() {
        let (arm, s, out) = session();
        let feed = LeaderFeed::by_hand();
        let feed = Some(Lead(feed));
        s.requester().ask(HwRequest::Leader { feed }).unwrap();
        s.requester().ask(HwRequest::TorqueOn).unwrap();
        let before = out.until("the leader", |s| s.leader.is_some()).tick;
        std::thread::sleep(Duration::from_millis(300));
        assert!(out.last().tick > before + 5, "the arm is read on");
        s.requester().ask(HwRequest::Stop).unwrap();
        assert!(out.until("the stop", |s| s.estopped).holding);
        assert!(arm.snapshot(0).torque_on);
        s.end(false);
    }

    /// The wire shapes the UI reads, pinned. `src/hw/wire.fixture.json` is what
    /// these serialize to, and the UI's tests run that same file through its
    /// handlers, so a renamed field fails on one side or the other. The connect
    /// request in it is what the UI sends; it must deserialize here. After a
    /// deliberate change: `CALIPER_UPDATE_FIXTURES=1 cargo test -p studio wire`.
    #[test]
    fn the_wire_shapes_are_the_ones_the_ui_reads() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../src/hw/wire.fixture.json");
        let finding = HwFindingDto {
            code: "H003".into(),
            severity: "error",
            motor: Some("elbow_flex (id 3)".into()),
            message: "elbow_flex (id 3) does not answer".into(),
            fix_hint: Some("check its cable".into()),
        };
        let motor = |id: u8, torque_on: Option<bool>| MotorDto {
            id,
            name: SO101_MOTORS[usize::from(id) - 1].into(),
            position: 2047,
            load: -120,
            voltage: 7.4,
            temperature_c: 31,
            alarms: if id == 3 { vec!["overload"] } else { vec![] },
            torque_on,
        };
        let state = HwStateEvent {
            session_id: 7,
            tick: 3,
            t: 0.03,
            q: Some(vec![0.1, -0.2, 0.3, -0.4, 0.5, 0.6]),
            qd: Some(vec![0.0; 6]),
            frames: Some(vec![std::array::from_fn(|i| {
                if i % 5 == 0 {
                    1.0
                } else {
                    0.0
                }
            })]),
            motors: (1..=6)
                .map(|id| motor(id, if id == 6 { None } else { Some(true) }))
                .collect(),
            holding: true,
            enabled: true,
            estopped: false,
            keeps_hold: true,
            read_hz: 99.5,
            read_errors: 1,
            link: "arm",
            calib: None,
            check: None,
            file: Some("/c/arm.json".into()),
            unsaved: false,
            notice: None,
            // jogging the elbow
            jog: Some(JogDto {
                speed_deg: 30.0,
                latched: None,
                held: true,
                joint: Some(2),
                target: None,
                run: None,
            }),
            leader: None,
            policy: None,
        };
        // going to a pose the shoulder lift cannot reach: it stops short
        use crate::hw_link::TargetDto;
        let moving = HwStateEvent {
            jog: Some(JogDto {
                speed_deg: 30.0,
                latched: None,
                held: true,
                joint: None,
                target: Some(TargetDto {
                    arrived: false,
                    short: vec![1],
                }),
                run: None,
            }),
            ..state.clone()
        };
        // a plan run on the arm, a quarter of the way along
        let running = HwStateEvent {
            jog: Some(JogDto {
                speed_deg: 30.0,
                latched: None,
                held: true,
                joint: None,
                target: None,
                run: Some(crate::hw_link::RunDto {
                    id: 5,
                    t: 0.25,
                    duration: 1.0,
                    running: true,
                    peak: 2.0,
                    off: None,
                }),
            }),
            ..state.clone()
        };
        // on its way to a leader's pose
        use crate::hw_link::FollowDto;
        let following = HwStateEvent {
            jog: Some(JogDto {
                speed_deg: 30.0,
                latched: None,
                held: true,
                joint: None,
                target: None,
                run: None,
            }),
            leader: Some(LeaderDto {
                port: VIRTUAL_LEADER.into(),
                read_hz: 99.0,
                problem: None,
                follow: Some(FollowDto {
                    matched: false,
                    joint: 2,
                    to_go_deg: 34.2,
                }),
                ended: None,
            }),
            policy: Some(PolicyDto {
                run: 2,
                running: true,
                thinking: false,
                approaching: false,
                blocked: Some("the policy takes gripper_link below the surface".into()),
                ended: None,
                report: Some(crate::pilot::ReportDto {
                    time: 4.5,
                    blocked: 1.0,
                    answers: 3,
                    slowest: 0.21,
                    ..Default::default()
                }),
            }),
            ..state.clone()
        };
        // calibrating: no pose, the recording's rows
        use crate::hw_link::{CalibDto, CheckDto, JointCheckDto, RangeRowDto, StopDto};
        let row = |min, present, max| RangeRowDto { min, present, max };
        let calibrating = HwStateEvent {
            link: "calibrating",
            q: None,
            qd: None,
            frames: None,
            holding: false,
            enabled: false,
            calib: Some(CalibDto {
                middle_set: true,
                rows: Some(vec![
                    row(1020, 2047, 3100),
                    row(2000, 2047, 2047),
                    row(900, 1500, 3000),
                    row(2047, 2047, 2047),
                    row(0, 2047, 4095),
                    row(2047, 2047, 2047),
                ]),
                error: None,
            }),
            file: None,
            unsaved: false,
            motors: (1..=6).map(|id| motor(id, Some(false))).collect(),
            jog: None,
            ..state.clone()
        };
        // the check: one stop reached, one still to go; a jog latched before it
        let stop = |reached: bool, deg: f64| StopDto {
            reached,
            error_deg: reached.then_some(deg),
            short_deg: (!reached).then_some(deg),
        };
        let checking = HwStateEvent {
            holding: false,
            enabled: false,
            check: Some(CheckDto {
                final_: false,
                rows: (0..6)
                    .map(|i| JointCheckDto {
                        low: stop(true, if i == 1 { 14.6 } else { 0.4 }),
                        high: stop(
                            i != 2,
                            match i {
                                1 => 14.2,
                                2 => 35.0,
                                _ => 0.2,
                            },
                        ),
                        shift_deg: (i == 1).then_some(14.4),
                    })
                    .collect(),
                error: None,
            }),
            motors: (1..=6).map(|id| motor(id, Some(false))).collect(),
            jog: Some(JogDto {
                speed_deg: 45.0,
                latched: Some("joint 2 is 12.0° from where it was sent".into()),
                held: true,
                joint: None,
                target: None,
                run: None,
            }),
            ..state.clone()
        };
        let uncalibrated = HwStateEvent {
            link: "uncalibrated",
            q: None,
            qd: None,
            frames: None,
            file: None,
            notice: Some(crate::hw_link::LEFT_UNCALIBRATED.into()),
            holding: false,
            enabled: false,
            motors: (1..=6).map(|id| motor(id, Some(false))).collect(),
            jog: None,
            ..state.clone()
        };
        let ended = HwEndedEvent {
            session_id: 7,
            reason: "error: elbow_flex (id 3) did not answer".into(),
            findings: vec![finding.clone()],
        };
        let refused = HwConnectDto {
            session_id: None,
            error: Some("elbow_flex (id 3) did not answer".into()),
            findings: vec![finding.clone()],
        };
        let connected = HwConnectDto {
            session_id: Some(7),
            error: None,
            findings: vec![],
        };
        let ports = vec![
            HwPortDto {
                name: VIRTUAL.into(),
                description: Some("Virtual SO-101".into()),
            },
            HwPortDto {
                name: "/dev/ttyACM0".into(),
                description: None,
            },
        ];
        // what the UI's connectHw sends, as its test checks
        let connect_req =
            serde_json::json!({ "port": "/dev/ttyACM0", "calibration": "/c/arm.json" });
        // what the UI's hwHand sends (hw_hand's arguments), as its test checks
        let hand_req = serde_json::json!({ "slot": 2, "to": "low", "sessionId": 7 });
        // what the UI's hwJogPress and hwSetJogSpeed send, as their tests check
        let jog_req = serde_json::json!({ "sessionId": 7, "hold": 3, "joint": 2, "dir": -1 });
        let jog_speed_req = serde_json::json!({ "sessionId": 7, "degPerS": 45 });
        // what the UI's hwMovePress sends, as its test checks
        let move_req = serde_json::json!({
            "sessionId": 7,
            "hold": 4,
            "target": [0.0, 0.5, -0.25, 0.0, 0.0, 0.0],
        });
        // what the UI's hwRunLoad and hwRunPress send, as their tests check
        let run_load_req = serde_json::json!({
            "sessionId": 7,
            "id": 2,
            "samples": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.1, 0.0, 0.0, 0.0, 0.0, 0.1]],
            "dt": 0.02,
            "drive": [true, true, true, true, true, false],
        });
        let run_req = serde_json::json!({ "sessionId": 7, "hold": 5, "id": 2 });
        // what the UI's connectLeader and hwFollowPress send, as their tests check
        let leader_connect_req =
            serde_json::json!({ "port": "/dev/ttyACM1", "calibration": "/c/leader.json" });
        let follow_req = serde_json::json!({ "sessionId": 7, "hold": 6, "speedDeg": 120 });
        let grip_req = serde_json::json!({ "sessionId": 7, "deg": 10 });
        let leader_files = LeaderFilesDto {
            folder: Some("/c".into()),
            files: vec!["/c/leader.json".into()],
        };
        // a run's report, from a log of two rows on two joints
        let run_log = crate::jog::RunLog {
            n: 2,
            held: vec![0.0, 0.01],
            t: vec![0.0, 0.004],
            starts: vec![0],
            goal: vec![0.0, 1.0, 0.5, 1.0],
            measured: vec![0.0, 1.0, 0.25, 1.0],
            truncated: false,
            drive: vec![true, false],
            gripped: None,
        };
        let run_report = crate::run_report::report(2, &run_log, REPORT_POINTS);
        let run_export_req =
            serde_json::json!({ "sessionId": 7, "id": 2, "path": "/tmp/run-2.csv" });
        let wire = serde_json::json!({
            "state": state,
            "moving": moving,
            "running": running,
            "following": following,
            "calibrating": calibrating,
            "checking": checking,
            "uncalibrated": uncalibrated,
            "ended": ended,
            "refused": refused,
            "connected": connected,
            "ports": ports,
            "doctor": [finding],
            "connectReq": connect_req,
            "handReq": hand_req,
            "jogReq": jog_req,
            "jogSpeedReq": jog_speed_req,
            "moveReq": move_req,
            "runLoadReq": run_load_req,
            "runReq": run_req,
            "leaderConnectReq": leader_connect_req,
            "leaderFiles": leader_files,
            "followReq": follow_req,
            "gripReq": grip_req,
            "runReport": run_report,
            "runExportReq": run_export_req,
        });
        let text = serde_json::to_string_pretty(&wire).unwrap() + "\n";
        if std::env::var_os("CALIPER_UPDATE_FIXTURES").is_some() {
            std::fs::write(&path, &text).unwrap();
        }
        let pinned = std::fs::read_to_string(&path).unwrap_or_default();
        assert_eq!(
            pinned, text,
            "the hw wire shapes changed: update the UI (src/hw/hw.ts), then the fixture"
        );
        let req: HwConnectReq = serde_json::from_value(connect_req).unwrap();
        assert_eq!(req.port, "/dev/ttyACM0");
        assert_eq!(req.calibration.as_deref(), Some("/c/arm.json"));
        let lead: LeaderConnectReq = serde_json::from_value(leader_connect_req).unwrap();
        assert_eq!(lead.port, "/dev/ttyACM1");
        assert_eq!(lead.calibration.as_deref(), Some("/c/leader.json"));
        let to: crate::hw_link::HandTo = serde_json::from_value(hand_req["to"].clone()).unwrap();
        assert_eq!(to, crate::hw_link::HandTo::Low);
        for to in ["low", "middle", "high"] {
            assert!(
                serde_json::from_value::<crate::hw_link::HandTo>(to.into()).is_ok(),
                "{to}"
            );
        }
    }

    // ===== calibrating through the session thread =====

    /// Wait (up to 8 s) until `f` holds.
    fn wait_for(what: &str, f: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(8);
        while !f() {
            assert!(Instant::now() < deadline, "never: {what}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// A calibrated virtual arm and a session holding it as the app's does: a
    /// hand, and a folder for finished calibrations.
    fn cal_session(dir: Option<PathBuf>) -> (VirtualArm, So101Calibration, HwSession, Collect) {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let backend = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let link = LinkState::new(Link::Arm(backend), Some(arm.clone()), None, dir);
        let out = Collect::default();
        let s = HwSession::start_watched(link, so101(), None, out.clone()).unwrap();
        out.until("a first state", |_| true);
        (arm, cal, s, out)
    }

    // The jog through the session thread, on its own clock: held (pressed
    // every 0.1 s, as the UI does), the arm turns and the state says which
    // joint, at what speed; let go, it stops.
    #[test]
    fn a_jog_runs_through_the_session_thread() {
        let (arm, _, s, out) = cal_session(None);
        let ask = |r| s.requester().ask(r);
        ask(HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |st| {
            st.enabled && st.jog.as_ref().is_some_and(|j| j.speed_deg == 30.0)
        });
        let d0 = arm.joint_deg(0);
        let pressed = Instant::now();
        // pressed every 40 ms; a stall past the heartbeat ends the hold (as it
        // must: main's CI runner stalled so, three times): held again, as the
        // UI's next press would be
        let mut hold = 1;
        for _ in 0..12 {
            let jog = |hold| HwRequest::Jog {
                hold,
                joint: 0,
                dir: 1,
            };
            if let Err(e) = ask(jog(hold)) {
                assert_eq!(e, "that hold is over");
                hold += 1;
                ask(jog(hold)).unwrap();
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        out.until("jogging the pan", |st| {
            st.jog.as_ref().is_some_and(|j| j.joint == Some(0))
        });
        ask(HwRequest::JogRelease { hold }).unwrap();
        let held = pressed.elapsed().as_secs_f64();
        out.until("let go", |st| {
            st.jog.as_ref().is_some_and(|j| j.joint.is_none())
        });
        // 30°/s for as long as it was held, never more (a slow runner holds
        // it longer: the bound is the time, not a number)
        let moved = arm.joint_deg(0) - d0;
        assert!(
            moved > 8.0 && moved < 30.0 * held + 1.0,
            "{moved}° in {held:.2} s, {hold} hold(s)"
        );
        s.end(false);
    }

    // A motor that let go by itself (an overload trip) is seen at the next
    // torque read: a press after it is refused, and no goal turns that motor
    // on again.
    #[test]
    fn a_press_after_a_trip_is_refused_and_the_motor_stays_off() {
        let (arm, _, s, out) = cal_session(None);
        let ask = |r| s.requester().ask(r);
        ask(HwRequest::TorqueOn).unwrap();
        out.until("a jog ready", |st| st.enabled && st.jog.is_some());
        let id = caliper::hal::SO101_IDS[2];
        let mut bus = FeetechBus::virtual_so101(&arm);
        bus.write_register(id, "torque_enable", 0).unwrap();
        // a torque read (every 0.5 s) sees it
        out.until("the trip seen", |st| {
            st.motors.get(2).is_some_and(|m| m.torque_on == Some(false))
        });
        let r = ask(HwRequest::Jog {
            hold: 1,
            joint: 0,
            dir: 1,
        });
        assert!(r.is_err(), "{r:?}");
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(bus.read_register(id, "torque_enable").unwrap(), 0);
        s.end(false);
    }

    fn rows(st: &HwStateEvent) -> Option<&Vec<crate::hw_link::RangeRowDto>> {
        st.calib.as_ref().and_then(|c| c.rows.as_ref())
    }

    const STOPS: [usize; 5] = [0, 1, 2, 3, 5];

    /// Start a calibration, set the middle, take every joint with stops to its
    /// low one: the motors hold the recording's calibration now, not their own.
    fn record_low(arm: &VirtualArm, ask: &dyn Fn(HwRequest) -> Reply, out: &Collect) {
        ask(HwRequest::CalibrateStart).unwrap();
        for slot in STOPS {
            ask(HwRequest::Hand {
                slot,
                to: HandTo::Middle,
            })
            .unwrap();
        }
        wait_for("every joint in its middle", || {
            STOPS.iter().all(|&i| arm.joint_deg(i).abs() < 0.5)
        });
        ask(HwRequest::CalibrateMiddle).unwrap();
        for slot in STOPS {
            ask(HwRequest::Hand {
                slot,
                to: HandTo::Low,
            })
            .unwrap();
        }
        out.until("every low stop recorded", |st| {
            rows(st).is_some_and(|r| STOPS.iter().all(|&i| r[i].min < 1500))
        });
    }

    fn motors_hold(arm: &VirtualArm, cal: &So101Calibration) -> bool {
        let mut bus = FeetechBus::virtual_so101(arm);
        cal.differences(&mut bus).unwrap().is_empty()
    }

    // The session calibrates the virtual arm by hand, saying so as it goes: no
    // pose while calibrating, the recording's rows growing, then the arm again,
    // kept in a file.
    #[test]
    fn a_session_calibrates_the_arm_and_says_so_as_it_goes() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("caliper-hw-session-{nanos}"));
        let (arm, old, s, out) = cal_session(Some(dir.clone()));
        let req = s.requester();
        let ask = |r| req.ask(r);
        req.ask(HwRequest::CalibrateStart).unwrap();
        let st = out.until("calibrating", |s| s.link == "calibrating");
        assert!(st.q.is_none() && st.qd.is_none() && st.frames.is_none());
        assert!(!st.calib.as_ref().unwrap().middle_set);
        assert!(rows(&st).is_none());
        req.ask(HwRequest::CalibrateCancel).unwrap();
        out.until("the arm again", |s| s.link == "arm");
        record_low(&arm, &ask, &out);
        let low = out.last();
        for slot in STOPS {
            req.ask(HwRequest::Hand {
                slot,
                to: HandTo::High,
            })
            .unwrap();
        }
        let st = out.until("every high stop recorded", |st| {
            rows(st).is_some_and(|r| STOPS.iter().all(|&i| r[i].max > 2600))
        });
        for i in STOPS {
            let (a, b) = (&rows(&low).unwrap()[i], &rows(&st).unwrap()[i]);
            assert!(b.max - b.min > a.max - a.min + 500, "{i}: the rows grow");
        }
        req.ask(HwRequest::CalibrateFinish {
            stamp: "20261207-2300".into(),
        })
        .unwrap();
        let st = out.until("the arm, calibrated", |s| s.link == "arm");
        assert!(st.q.is_some() && st.frames.is_some() && st.calib.is_none());
        assert!(st.unsaved);
        let file = dir.join("so101-20261207-2300.json");
        assert_eq!(st.file.as_deref(), Some(file.to_str().unwrap()));
        assert!(!motors_hold(&arm, &old));
        s.end(false);
        assert_eq!(out.ended_with().reason, "stopped");
    }

    // Disconnecting (or anything else that ends the session) mid-calibration
    // gives the motors back the calibration they held.
    #[test]
    fn a_session_ended_mid_calibration_gives_the_motors_their_calibration_back() {
        let (arm, old, s, out) = cal_session(None);
        record_low(&arm, &|r| s.requester().ask(r), &out);
        assert!(!motors_hold(&arm, &old));
        s.end(false);
        assert_eq!(out.ended_with().reason, "stopped");
        assert!(motors_hold(&arm, &old));
    }

    /// Queue `reqs` for a session's thread; their answers, in order.
    fn queued(tx: &mpsc::Sender<Envelope>, reqs: &[HwRequest]) -> Vec<mpsc::Receiver<Reply>> {
        reqs.iter()
            .map(|req| {
                let (reply, back) = mpsc::channel();
                tx.send(Envelope {
                    req: req.clone(),
                    state: Arc::new(AtomicU8::new(QUEUED)),
                    reply,
                })
                .unwrap();
                back
            })
            .collect()
    }

    /// The session's thread, run here: told to end before its first loop,
    /// with `reqs` already queued.
    fn run_ended(link: LinkState, reqs: &[HwRequest]) -> (Vec<mpsc::Receiver<Reply>>, Collect) {
        let (tx, rx) = mpsc::channel();
        let answers = queued(&tx, reqs);
        let flags = (
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let out = Collect::default();
        run(link, so101(), None, 1, rx, flags, out.clone());
        (answers, out)
    }

    // A Stop queued just before the session is told to end (a disconnect
    // right after it) is still carried out: the loop sees the end before the
    // inbox. Nothing else queued is: its caller hears the arm is not there.
    #[test]
    fn a_stop_queued_as_the_session_ends_is_carried_out() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let link = LinkState::new(
            Link::Arm(FeetechBackend::virtual_so101(&arm, cal).unwrap()),
            Some(arm.clone()),
            None,
            None,
        );
        let (answers, out) = run_ended(link, &[HwRequest::TorqueOn, HwRequest::Stop]);
        assert!(answers[0].recv().is_err(), "the torque on was carried out");
        assert!(answers[1].recv().unwrap().is_ok(), "the Stop was not");
        assert_eq!(out.ended_with().reason, "stopped");
        // the torque on was not done: the arm is still limp
        let mut bus = FeetechBus::virtual_so101(&arm);
        let torque = bus.sync_read_register("torque_enable").unwrap();
        assert!(torque.iter().all(|&t| t == 0), "{torque:?}");
    }

    // The same Stop mid-calibration undoes the calibration before the end
    // looks: the motors get theirs back and the end is plain, as without it.
    #[test]
    fn a_stop_queued_as_a_calibration_ends_gives_the_calibration_back() {
        let arm = VirtualArm::so101();
        let old = calibrate_virtual(&arm).unwrap();
        let mut link = LinkState::new(
            Link::Arm(FeetechBackend::virtual_so101(&arm, old).unwrap()),
            Some(arm.clone()),
            None,
            None,
        );
        link.serve(HwRequest::CalibrateStart, false).unwrap();
        assert!(!motors_hold(&arm, &old));
        let (answers, out) = run_ended(link, &[HwRequest::Stop]);
        assert!(answers[0].recv().unwrap().is_ok());
        assert_eq!(out.ended_with().reason, "stopped");
        assert!(motors_hold(&arm, &old));
    }

    // An arm lost mid-calibration cannot be given its calibration back: the
    // end says the arm is left uncalibrated, not only that it was lost.
    #[test]
    fn an_arm_lost_mid_calibration_is_said_to_be_left_uncalibrated() {
        let (arm, _, s, out) = cal_session(None);
        record_low(&arm, &|r| s.requester().ask(r), &out);
        arm.set_plugged(2, false);
        let end = out.ended_with();
        assert!(end.reason.starts_with("error: "), "{}", end.reason);
        assert!(end.reason.contains("left uncalibrated"), "{}", end.reason);
        s.end(false);
    }

    // The virtual arm calibrated anew connects again as the arm: the app knows
    // what its motors hold now.
    #[test]
    fn the_virtual_arm_calibrated_anew_connects_again_as_the_arm() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let req = || HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        let out = Collect::default();
        let id = connect_on(&state, req(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("a first state", |_| true);
        let arm = state.hw_virtual.lock().unwrap().as_ref().unwrap().0.clone();
        let ask = |r| ask(&state, Some(id), r);
        record_low(&arm, &ask, &out);
        for slot in STOPS {
            ask(HwRequest::Hand {
                slot,
                to: HandTo::High,
            })
            .unwrap();
        }
        out.until("every high stop recorded", |st| {
            rows(st).is_some_and(|r| STOPS.iter().all(|&i| r[i].max > 2600))
        });
        ask(HwRequest::CalibrateFinish { stamp: "x".into() }).unwrap();
        out.until("the arm, calibrated", |s| s.link == "arm");
        disconnect(&state).unwrap();
        let again = Collect::default();
        let r = connect_on(&state, req(), again.clone()).unwrap();
        assert!(r.session_id.is_some(), "{:?}", r.error);
        assert_eq!(again.until("a first state", |_| true).link, "arm");
        disconnect(&state).unwrap();
    }

    // A session that is ending carries out nothing more that is queued but a
    // Stop: a torque on queued behind a long request is not done late, and its
    // caller hears the arm is not connected.
    #[test]
    fn an_ending_session_serves_only_a_stop() {
        let (tx, rx) = mpsc::channel();
        let stop = AtomicBool::new(false);
        let mut answers = Vec::new();
        for req in [HwRequest::Doctor, HwRequest::TorqueOn, HwRequest::Stop] {
            let (reply, back) = mpsc::channel();
            tx.send(Envelope {
                req,
                state: Arc::new(AtomicU8::new(QUEUED)),
                reply,
            })
            .unwrap();
            answers.push(back);
        }
        let mut served = Vec::new();
        serve_queued(&rx, &stop, |req| {
            // told to end while the doctor runs
            if req == HwRequest::Doctor {
                stop.store(true, Ordering::Release);
            }
            served.push(req);
            Ok(Vec::new())
        });
        assert_eq!(served, [HwRequest::Doctor, HwRequest::Stop]);
        assert!(answers[1].recv().is_err(), "the torque on was answered");
        assert!(answers[2].recv().unwrap().is_ok());
    }

    // A torque flag not known (a failed read) counts as holding, in the state
    // as for the doctor: a limp arm is shown limp only when every motor says so.
    #[test]
    fn a_torque_not_known_counts_as_holding() {
        assert!(!holding(&[Some(false); 6]));
        assert!(holding(&[None; 6]));
        let mut one = [Some(false); 6];
        one[3] = None;
        assert!(holding(&one));
        one[3] = Some(true);
        assert!(holding(&one));
    }

    fn virt() -> HwConnectReq {
        HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        }
    }

    fn until_flag(flag: &AtomicBool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !flag.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "the flag never rose");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    // A disconnect while a connect is under way calls the connect off: nothing
    // is left connected, and the arm is left as it was.
    #[test]
    fn a_disconnect_calls_off_a_connect_under_way() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        // made now, so that the connect can be held up on it
        let (arm, _) = virtual_arm(&state).unwrap();
        let held = state.hw_virtual.lock().unwrap();
        std::thread::scope(|sc| {
            let c = sc.spawn(|| connect_on(&state, virt(), Collect::default()));
            until_flag(&state.hw_connecting);
            disconnect(&state).unwrap();
            drop(held);
            let e = c.join().unwrap().unwrap_err();
            assert!(e.contains("disconnected while it connected"), "{e}");
        });
        assert!(!is_connected(&state));
        assert!(state.hw.lock().unwrap().is_none());
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
    }

    // A connect does not open a port a disconnect has not let go of yet.
    #[test]
    fn a_connect_waits_for_a_disconnect_letting_go_of_the_port() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        virtual_arm(&state).unwrap();
        // a disconnect part-way: its session's thread not yet joined
        let ending = state.hw_ending.lock().unwrap();
        std::thread::scope(|sc| {
            let c = sc.spawn(|| connect_on(&state, virt(), Collect::default()));
            until_flag(&state.hw_connecting);
            std::thread::sleep(Duration::from_millis(150));
            assert!(!c.is_finished(), "the connect went ahead of the disconnect");
            drop(ending);
            assert!(c.join().unwrap().unwrap().session_id.is_some());
        });
        disconnect(&state).unwrap();
    }

    // The arm is mirrored onto the robot it connected with: loading another
    // one ends the session (the arm left as it is), without waiting on it.
    #[test]
    fn another_robot_ends_the_session() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let other = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../oracle/fixtures/robots/dyn_pendulum2.urdf"
        );
        let out = Collect::default();
        connect_on(&state, virt(), out.clone()).unwrap();
        let (arm, _) = virtual_arm(&state).unwrap();
        state
            .hw
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .requester()
            .ask(HwRequest::TorqueOn)
            .unwrap();
        assert!(crate::load_robot_into_state(other, &state).is_ok());
        assert_eq!(out.ended_with().reason, "superseded");
        assert!(!is_connected(&state));
        assert!(
            (0..6).all(|i| arm.snapshot(i).torque_on),
            "the arm is left holding"
        );
        disconnect(&state).unwrap();
    }

    // A Stop outlives its session: Stop, Disconnect, Connect starts stopped
    // (Torque on refused) until Clear stop; cleared, the next connect is free.
    #[test]
    fn a_stop_is_kept_across_a_reconnect_until_cleared() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        ask(&state, Some(sid), HwRequest::Stop).unwrap();
        disconnect(&state).unwrap();
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("stopped from the start", |s| s.estopped);
        let e = ask(&state, Some(sid), HwRequest::TorqueOn).unwrap_err();
        assert!(e.contains("Stop is latched"), "{e}");
        ask(&state, Some(sid), HwRequest::ClearStop).unwrap();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        disconnect(&state).unwrap();
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("free", |s| !s.estopped);
        ask(&state, Some(sid), HwRequest::TorqueOff).unwrap();
        disconnect(&state).unwrap();
    }

    // A jog latch not cleared is kept across a reconnect, a Stop with it: the
    // next session's jog starts latched, and Clear (after Clear stop) only
    // unlatches. The virtual arm's memory is its own.
    #[test]
    fn a_jog_latch_is_kept_across_a_reconnect_until_cleared() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("a first state", |_| true);
        let arm = state.hw_virtual.lock().unwrap().as_ref().unwrap().0.clone();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("jogging ready", |s| s.enabled && s.jog.is_some());
        // a stop just past the joint: pressed on, as the UI does, until the
        // joint cannot follow
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        // (a stall past the heartbeat ends the hold, as it must: held again, as the
        // UI's next press would)
        let press = |hold| HwRequest::Jog {
            hold,
            joint: 0,
            dir: 1,
        };
        let (mut k, mut hold) = (0, 1);
        let e = loop {
            match ask(&state, Some(sid), press(hold)) {
                Ok(_) => std::thread::sleep(Duration::from_millis(100)),
                Err(e) if e == crate::hw_link::HOLD_OVER => hold += 1,
                Err(e) => break e,
            }
            k += 1;
            assert!(k < 60, "never latched");
        };
        assert!(e.ends_with("clear it first"), "{e}");
        let latched = |s: &HwStateEvent| s.jog.as_ref().and_then(|j| j.latched.clone());
        let why = latched(&out.until("latched", |s| latched(s).is_some())).unwrap();
        ask(&state, Some(sid), HwRequest::Stop).unwrap();
        disconnect(&state).unwrap();
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        let st = out.until("stopped, the jog latched", |s| {
            s.estopped && latched(s).is_some()
        });
        assert_eq!(latched(&st).as_deref(), Some(why.as_str()));
        let e = ask(&state, Some(sid), HwRequest::JogClear).unwrap_err();
        assert!(e.contains("Stop is latched"), "{e}");
        ask(&state, Some(sid), HwRequest::ClearStop).unwrap();
        let e = ask(&state, Some(sid), press(1)).unwrap_err();
        assert!(e.ends_with("clear it first"), "{e}");
        ask(&state, Some(sid), HwRequest::JogClear).unwrap();
        let st = out.until("unlatched", |s| s.jog.is_some() && latched(s).is_none());
        assert!(!st.enabled, "Clear turned nothing on");
        disconnect(&state).unwrap();
        let out = Collect::default();
        connect_on(&state, virt(), out.clone()).unwrap();
        let st = out.until("a jog", |s| s.jog.is_some());
        assert_eq!(latched(&st), None, "cleared for good");
        disconnect(&state).unwrap();
        assert!(latch_memo_for(&state, "COM3").lock().unwrap().is_none());
        assert!(!Arc::ptr_eq(
            &latch_memo_for(&state, VIRTUAL),
            &latch_memo_for(&state, "/dev/ttyACM0")
        ));
    }

    // A Stop pressed as its session ends (its last drain past) is still kept:
    // the command keeps it before it is sent. The virtual arm's Stop is its own.
    #[test]
    fn a_stop_pressed_as_its_session_ends_is_still_kept() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        connect_on(&state, virt(), Collect::default()).unwrap();
        // the session past serving: the request is not carried out
        state
            .hw
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .dead
            .store(true, Ordering::Release);
        assert_eq!(stop_on(&state).unwrap_err(), not_connected());
        disconnect(&state).unwrap();
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("stopped from the start", |s| s.estopped);
        ask(&state, Some(sid), HwRequest::ClearStop).unwrap();
        disconnect(&state).unwrap();
        assert!(!Arc::ptr_eq(
            &stop_memo_for(&state, VIRTUAL),
            &stop_memo_for(&state, "/dev/ttyACM0")
        ));
        assert!(Arc::ptr_eq(
            &stop_memo_for(&state, "/dev/ttyACM0"),
            &stop_memo_for(&state, "COM3")
        ));
    }

    // The hold a session's clean end leaves is taken over by the next connect:
    // Torque On keeps the torque on (no limp window). Not after a power cut.
    #[test]
    fn a_reconnect_takes_over_the_hold_the_session_before_left() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("a first state", |_| true);
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("held", |s| s.enabled && s.keeps_hold);
        disconnect(&state).unwrap();
        let arm = state.hw_virtual.lock().unwrap().as_ref().unwrap().0.clone();
        let offs = || {
            (0..6)
                .map(|i| arm.snapshot(i).torque_offs)
                .collect::<Vec<_>>()
        };
        let out = Collect::default();
        let sid = connect_on(&state, virt(), out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("taken over", |s| s.holding && !s.enabled && s.keeps_hold);
        let o = offs();
        ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        assert_eq!(offs(), o, "kept on");
        disconnect(&state).unwrap();
        arm.power_cycle();
        let out = Collect::default();
        connect_on(&state, virt(), out.clone()).unwrap();
        out.until("limp, nothing taken over", |s| {
            s.motors.len() == 6 && !s.holding && !s.keeps_hold
        });
        disconnect(&state).unwrap();
    }

    // A connect waits out a disconnect before it takes the old session from the
    // slot: a disconnect returns only once that session has let go of the port.
    #[test]
    fn a_connect_takes_the_old_session_only_after_a_disconnect() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        connect_on(&state, virt(), Collect::default()).unwrap();
        let ending = state.hw_ending.lock().unwrap();
        std::thread::scope(|sc| {
            let c = sc.spawn(|| connect_on(&state, virt(), Collect::default()));
            until_flag(&state.hw_connecting);
            std::thread::sleep(Duration::from_millis(150));
            assert!(
                state.hw.lock().unwrap().is_some(),
                "the connect took the old session ahead of the disconnect"
            );
            drop(ending);
            assert!(c.join().unwrap().unwrap().session_id.is_some());
        });
        disconnect(&state).unwrap();
    }

    // A connect called off before it opens the port does not open it.
    #[test]
    fn a_connect_called_off_early_opens_nothing() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let ending = state.hw_ending.lock().unwrap();
        std::thread::scope(|sc| {
            let c = sc.spawn(|| connect_on(&state, virt(), Collect::default()));
            until_flag(&state.hw_connecting);
            // as a disconnect does first
            state.hw_epoch.fetch_add(1, Ordering::AcqRel);
            drop(ending);
            let e = c.join().unwrap().unwrap_err();
            assert!(e.contains("disconnected while it connected"), "{e}");
        });
        assert!(
            state.hw_virtual.lock().unwrap().is_none(),
            "the virtual arm was opened"
        );
    }

    // A command sent for a session that has ended is not carried out on the
    // next one; a Stop goes to whichever session there is.
    #[test]
    fn a_command_for_an_ended_session_is_not_carried_out_on_the_next() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let a = connect_on(&state, virt(), Collect::default())
            .unwrap()
            .session_id
            .unwrap();
        let b = connect_on(&state, virt(), Collect::default())
            .unwrap()
            .session_id
            .unwrap();
        let (arm, _) = virtual_arm(&state).unwrap();
        let e = ask(&state, Some(a), HwRequest::TorqueOn).unwrap_err();
        assert!(e.contains("has ended"), "{e}");
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
        ask(&state, Some(b), HwRequest::TorqueOn).unwrap();
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
        ask(&state, None, HwRequest::Stop).unwrap();
        let e = ask(&state, Some(b), HwRequest::TorqueOn).unwrap_err();
        assert!(e.to_lowercase().contains("stop"), "{e}");
        disconnect(&state).unwrap();
    }
}
