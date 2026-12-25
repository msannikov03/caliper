//! The hardware session's link to the arm (0.5, PR4b): what the session thread
//! holds, and what each request does with it.
//!
//! - `Arm`: a calibrated arm, the backend: mirrored, held, stopped. The
//!   calibration check runs on it, limp.
//! - `Uncalibrated`: a real arm connected without a calibration: the motors'
//!   readings, no pose.
//! - `Calibrating`: LeRobot's procedure, one step per request; the arm limp.
//!
//! Every way out of `Calibrating` but finishing (cancel, Stop, disconnect, a
//! superseding connect, quitting, a lost bus) writes back the calibration the
//! motors held before and clears the turn counts: a calibration cut off part-way
//! must not leave the motors holding half of one.
//!
//! The Stop latch is the session's, not the backend's: the backend is made anew
//! whenever the bus comes back from a calibration, and must not forget a latch.

use std::path::{Path, PathBuf};

use caliper::hal::{
    diagnose, CalibrationCheck, Calibrator, FeetechBackend, FeetechBus, JointCheck, OutsideLimits,
    RangeRow, RobotBackend, SafetyConfig, SafetyMonitor, ServoReading, So101Calibration, StopCheck,
    VirtualArm, WatchdogAction, SO101_MOTORS,
};
use serde::{Deserialize, Serialize};

use crate::follow::{Lead, LAG_S};
use crate::grip::Grip;
use crate::hw::{findings_dto, HwFindingDto, HwRequest, Reply};
use crate::jog::{Jog, JogParams, JogStep};
use crate::leader::LeaderFeed;
use crate::pilot::{PolicyDto, PolicyFeed, Seen};
use caliper_policy::play::Speeds;
use caliper_record::ArmTap;

/// The wrist roll's slot: it has no stops (LeRobot gives it the whole encoder).
const WRIST_ROLL: usize = 4;
/// Where the virtual hand takes a joint for "low"/"high", degrees from its
/// middle: past every stop the virtual SO-101 has, so the stop is what stops it.
const HAND_PAST_DEG: f64 = 150.0;
/// The virtual hand's speed, about a person's.
const HAND_DEG_PER_S: f64 = 150.0;

/// Jogging (0.5, PR5; decision 6): no goal within this of a joint's recorded
/// stops, or past the model's limits.
pub(crate) const JOG_MARGIN_DEG: f64 = 3.0;
/// The jog speed at connect, and the slider's range, °/s.
pub(crate) const JOG_SPEED_DEG: f64 = 30.0;
pub(crate) const JOG_SPEED_MIN_DEG: f64 = 5.0;
pub(crate) const JOG_SPEED_MAX_DEG: f64 = 90.0;
/// A press not renewed for this long ends (the UI renews it every 0.1 s).
const JOG_HEARTBEAT_S: f64 = 0.3;
/// The most one loop's step covers, and the gate's backstop per goal: a
/// stalled loop never turns into a jump.
const JOG_MAX_DT_S: f64 = 0.05;
/// A joint this far from where it was sent latches the jog. A placeholder
/// until a real arm's sag under load is measured (SO101-SESSION-PREP.md).
const JOG_LAG_LIMIT_DEG: f64 = 10.0;
/// A latch whose hold failed tries it again this often: often enough that a
/// servo left pushing at its last goal stops soon, seldom enough that a dead
/// bus does not hold up the loop that serves Stop.
const HOLD_RETRY_S: f64 = 0.3;

/// The most a joint turns while following a leader, °/s: the slider's range.
pub(crate) const FOLLOW_SPEED_DEG: std::ops::RangeInclusive<f64> = 30.0..=240.0;
/// How far past the measured gripper its goal may be when something closes it (a
/// leader, a run, its button), degrees: the slider's range. The more, the harder it
/// squeezes: a servo's torque grows with the way to its goal. The default, 5°, is a
/// guess until a real arm is measured. The gripper's `overload_torque` is 25, and
/// Feetech's tables read it as the load, in percent, above which 2 s make an alarm:
/// at the virtual arm's 4 per mille a step (itself a guess) 5° stays under that, 10°
/// does not. A small lead also slows the closing: a gripper 0.15 s late behind its
/// goal closes at 33°/s with 5°.
pub(crate) const GRIP_DEG: std::ops::RangeInclusive<f64> = 3.0..=30.0;
/// The grip of a session that was not told another.
const GRIP_DEFAULT_DEG: f64 = 5.0;

fn grip(deg: f64) -> Grip {
    Grip {
        joint: GRIPPER,
        lead: deg.to_radians(),
    }
}

/// What the latch did to the arm.
#[derive(Debug, Clone, PartialEq)]
enum LatchHold {
    /// Nothing held: no latch, or the torque changed since.
    No,
    /// Held where it is (goal = present, torque on): Clear puts it under torque
    /// on again.
    Held,
    /// The hold failed (a servo stalled on something can sag the bus): tried
    /// again every [`HOLD_RETRY_S`] until it holds. `why` is the latch's own
    /// text, given back when it holds. `resume`: Clear may put it under torque
    /// on again; off once a motor is read off (as for Held), the retry going on
    /// for the motors still on.
    Retry {
        in_s: f64,
        why: String,
        resume: bool,
    },
}

/// What a request that failed part-way still owes the arm, tried again every
/// [`HOLD_RETRY_S`] until it goes through.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Redo {
    /// Hold the motors still on where they are (a Stop's hold, a torque on
    /// that failed): goal = present, never Stop's latch again (a Stop cleared
    /// meanwhile stays cleared).
    Hold,
    /// Let the arm go (a Torque Off a motor missed): what was asked.
    Release,
}

/// Hold the arm where it is for the latch `why`: held, or a retry with the
/// failure said in the latch's text.
/// The next try is counted from when this one ended: a dead bus's timeouts
/// must not run the tries back to back (the loop serves Stop between them).
/// A take being recorded is told first: a demonstration in which a joint hit
/// something, or a servo raised an alarm, is no good one.
fn hold_for_latch(
    b: &mut FeetechBackend,
    jog: &mut Jog,
    recording: Option<&ArmTap>,
    why: String,
    resume: bool,
) -> LatchHold {
    if let Some(tap) = recording {
        tap.spoil(&format!("the arm was held where it was: {why}"));
    }
    let t0 = std::time::Instant::now();
    match b.disable() {
        Ok(()) => {
            if jog.latched() != Some(why.as_str()) {
                jog.fault(why);
            }
            if resume {
                LatchHold::Held
            } else {
                LatchHold::No
            }
        }
        Err(e) => {
            jog.fault(format!("{why}; holding it failed ({e}): trying again"));
            LatchHold::Retry {
                in_s: HOLD_RETRY_S + t0.elapsed().as_secs_f64(),
                why,
                resume,
            }
        }
    }
}

/// A servo reporting an overload or overheating, said as a latch: the jog's
/// next goal would turn a tripped servo's torque on again (in position mode),
/// so its alarm, not the torque read, is what stops it.
fn alarm_latch(readings: &[ServoReading]) -> Option<String> {
    readings.iter().find_map(|r| {
        let what = if r.alarms.overload() {
            "an overload"
        } else if r.alarms.overheating() {
            "overheating"
        } else {
            return None;
        };
        let name = SO101_MOTORS
            .get(usize::from(r.id).wrapping_sub(1))
            .copied()
            .unwrap_or("a motor");
        Some(format!("joint {} ({name}) reports {what}", r.id))
    })
}

/// What is said of a torque that went off by itself: what a motor reports, if one
/// does. (Read again if none did: the last reading may be from before it.)
fn let_go(b: &mut FeetechBackend) -> String {
    alarm_latch(b.readings())
        .or_else(|| {
            b.read_state().ok()?;
            alarm_latch(b.readings())
        })
        .unwrap_or_else(|| "a motor's torque went off".into())
}

/// The gripper's joint: a "go to" leaves it as it is (decision pending: it
/// would close the gripper on whatever it holds).
pub(crate) const GRIPPER: usize = 5;
/// A pose's joint held this far or more inside its soft limits stops short of
/// it, rad (0.1°).
const SHORT_RAD: f64 = 0.1 * std::f64::consts::PI / 180.0;
/// What a press of a hold that is over gets: not an error, the hold just ends.
pub(crate) const HOLD_OVER: &str = "that hold is over";

/// The virtual arm and the calibration its motors hold, as the app keeps them
/// across sessions.
pub(crate) type VirtualCache =
    std::sync::Arc<std::sync::Mutex<Option<(VirtualArm, So101Calibration)>>>;

pub(crate) const LEFT_UNCALIBRATED: &str =
    "the arm is left uncalibrated: calibrate it again, or write its file to the motors";

pub(crate) enum Link {
    Arm(FeetechBackend),
    Uncalibrated(FeetechBus),
    Calibrating {
        bus: FeetechBus,
        cal: Calibrator,
        /// What the motors held before: written back on every way out but finishing.
        prev: Option<So101Calibration>,
        middle_set: bool,
    },
}

/// What moves a calibrated arm: the jog, through a gate that keeps every goal
/// inside the soft limits and under the speed cap, from the last goal sent.
/// Made for each backend (a calibration makes a new one), at its first read.
struct ArmGate {
    monitor: SafetyMonitor,
    jog: Jog,
    /// Anchored at the pose measured when the arm last became able to jog
    /// (torque on, Stop cleared, a check ended): off whenever it cannot.
    armed: bool,
    /// What the latch did to the arm. No once anything else changes the
    /// torque (a retry too: a Torque Off is not undone).
    hold: LatchHold,
    /// Each joint's soft limits, rad: where a "go to" stops.
    soft: Vec<(f64, f64)>,
    /// The joints the "go to" held takes past its soft limits.
    short: Vec<usize>,
    /// The pose read at the last tick.
    measured: Vec<f64>,
    /// The gate and the servos may be at the follow speed, not the jog's.
    raised: bool,
    /// The last write of the servos' cap failed: some have it, some do not.
    unsure: bool,
    /// s since the gate's ceiling last came down.
    lowered: f64,
}

impl ArmGate {
    /// Where a hold of a run judges a driven joint from: the gate's last goal
    /// (left on the path by the run); not anchored yet, the pose read, which
    /// the gate anchors at. A press and the state's word on it alike.
    fn run_from(&self) -> &[f64] {
        if self.armed {
            self.monitor.last()
        } else {
            &self.measured
        }
    }

    fn new(
        b: &mut FeetechBackend,
        limits: &[Option<(f64, f64)>],
        speed: f64,
        grip: Grip,
        q: &[f64],
    ) -> Result<Self, String> {
        let cal = *b.calibration();
        let soft = cal
            .soft_limits(limits, JOG_MARGIN_DEG.to_radians())
            .map_err(err)?;
        let hard = cal.soft_limits(&[None; 6], 0.0).map_err(err)?;
        let cfg = SafetyConfig {
            pos: soft.iter().map(|&p| Some(p)).collect(),
            vmax: vec![None; 6],
            effort: vec![None; 6],
            watchdog_timeout: None,
            watchdog_action: WatchdogAction::Hold,
            outside: OutsideLimits::HoldOrInward,
        };
        let mut monitor = SafetyMonitor::anchored(cfg, q).map_err(err)?;
        monitor.set_ceiling(Some(speed)).map_err(err)?;
        // stored; written to the servos at every torque on
        b.set_speed_cap(Some(speed)).map_err(err)?;
        let params = JogParams {
            heartbeat: JOG_HEARTBEAT_S,
            max_dt: JOG_MAX_DT_S,
            lag_limit: vec![Some(JOG_LAG_LIMIT_DEG.to_radians()); 6],
        };
        let mut jog = Jog::new(params, hard.to_vec(), speed)?;
        jog.set_grip(grip)?;
        Ok(ArmGate {
            monitor,
            jog,
            armed: false,
            hold: LatchHold::No,
            soft: soft.to_vec(),
            short: Vec::new(),
            measured: q.to_vec(),
            raised: false,
            unsure: false,
            lowered: f64::INFINITY,
        })
    }

    /// The gate's ceiling and the servos' cap at the follow speed once the arm
    /// follows, and back at the jog speed after; `dt` s since the last goal went
    /// out (infinite: none is on its way). Up, the servos go first, down, last: no
    /// goal outruns them, and a joint still on its way to a goal sent before has the
    /// time to arrive. A write that fails is tried again at the next tick, the gate
    /// staying at the lower speed.
    fn set_speeds(&mut self, b: &mut FeetechBackend, dt: f64) {
        let follows = self.jog.follow_speed();
        if follows.is_none() && !self.raised {
            return;
        }
        self.raised = true;
        let v = follows.unwrap_or(self.jog.speed());
        if self.monitor.ceiling().is_none_or(|c| c > v) {
            let _ = self.monitor.set_ceiling(Some(v));
            self.lowered = 0.0;
        }
        self.lowered += dt;
        let has = b.speed_cap().filter(|_| !self.unsure);
        if has != Some(v) {
            if self.lowered < LAG_S && has.is_none_or(|cap| cap > v) {
                return;
            }
            self.unsure = b.set_speed_cap(Some(v)).is_err();
            if self.unsure {
                return;
            }
        }
        let _ = self.monitor.set_ceiling(Some(v));
        self.raised = follows.is_some();
    }
}

/// Whose pose a hold that follows goes after.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Leader,
    Policy,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Leader => "leader",
            Self::Policy => "policy",
        }
    }

    /// The control that is held.
    fn control(self) -> &'static str {
        match self {
            Self::Leader => "Follow",
            Self::Policy => "Run",
        }
    }
}

/// The leader and how following it goes, as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LeaderDto {
    pub(crate) port: String,
    /// Reads a second.
    pub(crate) read_hz: f64,
    /// Why it cannot be followed now; null when it can.
    pub(crate) problem: Option<String>,
    /// While Follow is held.
    pub(crate) follow: Option<FollowDto>,
    /// Why following ended by itself, until it begins again.
    pub(crate) ended: Option<String>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FollowDto {
    /// It follows; until then it is on its way to the leader's pose.
    pub(crate) matched: bool,
    /// The joint (0-based) farthest from the leader's pose, and how far.
    pub(crate) joint: usize,
    pub(crate) to_go_deg: f64,
}

/// The jog, as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JogDto {
    pub(crate) speed_deg: f64,
    /// Why jogging stopped and the arm is held where it is: Clear to go on.
    pub(crate) latched: Option<String>,
    /// The latch's hold went through and no motor is known off: the arm is
    /// held where it is (false while the hold is tried again, or a motor let
    /// go).
    pub(crate) held: bool,
    /// The joint being jogged, if one is.
    pub(crate) joint: Option<usize>,
    /// The pose a held "go to" heads for, if one is held.
    pub(crate) target: Option<TargetDto>,
    /// The plan loaded to run, if one is.
    pub(crate) run: Option<RunDto>,
}

/// A plan loaded to run on the arm, as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RunDto {
    pub(crate) id: u64,
    /// How far along, s of the plan's own timing.
    pub(crate) t: f64,
    /// s of the plan's own timing.
    pub(crate) duration: f64,
    /// Its button is held.
    pub(crate) running: bool,
    /// Its fastest driven joint, rad/s of its own timing.
    pub(crate) peak: f64,
    /// Why a new hold would be refused from where the arm is, in the words a
    /// press is refused with; null when it would run (or it is held, or done).
    pub(crate) off: Option<String>,
}

/// A held "go to", as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TargetDto {
    /// The arm's goals are at the pose (as far as it reaches).
    pub(crate) arrived: bool,
    /// The joints (0-based) the pose takes past their soft limits: they stop
    /// at the limit, short of it.
    pub(crate) short: Vec<usize>,
}

/// Where the virtual hand takes a joint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HandTo {
    Low,
    Middle,
    High,
}

/// One reading of the arm, whatever the link.
pub(crate) struct Reading {
    pub(crate) tick: u64,
    /// The virtual arm's own time, when the backend keeps it.
    pub(crate) t: Option<f64>,
    /// Joint values, rad; `None` without a calibration.
    pub(crate) q: Option<Vec<f64>>,
    pub(crate) qd: Option<Vec<f64>>,
    pub(crate) motors: Vec<ServoReading>,
}

// ===== wire types =====

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RangeRowDto {
    pub(crate) min: i64,
    pub(crate) present: i64,
    pub(crate) max: i64,
}

/// The recording, while calibrating.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CalibDto {
    pub(crate) middle_set: bool,
    /// Each motor's lowest, present and highest position so far, encoder steps;
    /// `None` until the middle is set.
    pub(crate) rows: Option<Vec<RangeRowDto>>,
    /// Why the recording stopped (a joint wrapped): set the middle again.
    pub(crate) error: Option<String>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StopDto {
    pub(crate) reached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) short_deg: Option<f64>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JointCheckDto {
    pub(crate) low: StopDto,
    pub(crate) high: StopDto,
    /// Both stops off alike: the whole joint shifted, degrees.
    pub(crate) shift_deg: Option<f64>,
}

/// The calibration check.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CheckDto {
    /// The user said every joint has been to both stops: the rows are the raw
    /// errors (`final_rows`), not the live window.
    #[serde(rename = "final")]
    pub(crate) final_: bool,
    pub(crate) rows: Vec<JointCheckDto>,
    /// Why the check ended (a reading jumped or failed): start it again.
    pub(crate) error: Option<String>,
}

fn stop_dto(s: StopCheck) -> StopDto {
    match s {
        StopCheck::Reached { error_deg } => StopDto {
            reached: true,
            error_deg: Some(error_deg),
            short_deg: None,
        },
        StopCheck::NotReached { short_deg } => StopDto {
            reached: false,
            error_deg: None,
            short_deg: Some(short_deg),
        },
    }
}

fn joint_dto(j: &JointCheck) -> JointCheckDto {
    JointCheckDto {
        low: stop_dto(j.low),
        high: stop_dto(j.high),
        shift_deg: j.shift_deg(),
    }
}

// ===== the state =====

struct Check {
    inner: CalibrationCheck,
    rows: [JointCheck; 6],
    final_: bool,
    error: Option<String>,
}

/// Torque on, promised to keep the hold, finding it gone: nothing was done.
const HOLD_LOST: &str = "the hold was not kept (a motor let go or reports an alarm): nothing was \
     changed; support the arm, then Torque off, then on";

/// The hold a session's backend kept on the arm when the session ended
/// cleanly, for the next connect to the same arm to take over (decision 18b).
#[derive(Clone)]
pub(crate) struct LeftHeld {
    port: String,
    cal: So101Calibration,
    raw: [i64; 6],
}

/// The app's memory of a [`LeftHeld`], taken by the next connect.
pub(crate) type HoldMemo = std::sync::Arc<std::sync::Mutex<Option<LeftHeld>>>;

/// The app's memory of a jog or run latch not cleared: its reason. It
/// outlives the gate and the session that latched it, until Clear.
pub(crate) type LatchMemo = std::sync::Arc<std::sync::Mutex<Option<String>>>;

pub(crate) struct LinkState {
    /// `None` only for the length of a move between links.
    link: Option<Link>,
    latched: bool,
    /// The app's memory of a Stop not cleared (see [`Self::remembering_stop`]).
    stop_memo: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Where this session leaves its hold, and the port it is on.
    hold_memo: Option<(HoldMemo, String)>,
    /// The app's memory of a jog or run latch (see [`Self::remembering_latch`]).
    latch_memo: Option<LatchMemo>,
    /// The hold at the session's end failed (a goal may be left ahead of a
    /// joint): no hold is left for the next session.
    end_hold_failed: bool,
    /// What a failed Stop, Torque Off or Torque On still owes the arm, and the
    /// seconds to its next try; ended by the next of them that goes through.
    redo: Option<(Redo, f64)>,
    check: Option<Check>,
    calib_rows: Option<[RangeRow; 6]>,
    calib_error: Option<String>,
    /// The file the session's calibration is in, once it is in one.
    file: Option<PathBuf>,
    /// The session's calibration is only in its autosave, not where the user chose.
    unsaved: bool,
    /// Something the user should know that is not an error of the last request.
    notice: Option<String>,
    /// This session left the motors without a calibration it connects to (an
    /// undo that failed, a calibration that would not connect): its end says
    /// so, whatever ends it.
    left_uncalibrated: bool,
    /// The app's record of what the virtual arm's motors hold: kept true on
    /// every calibration the session connects to, so the next connect checks
    /// the motors against what they hold now.
    virtual_cache: Option<VirtualCache>,
    /// The virtual arm behind a virtual bus.
    arm: Option<VirtualArm>,
    /// Where finished calibrations are kept; `None` keeps them nowhere.
    calib_dir: Option<PathBuf>,
    /// Readings without a backend's tick.
    tick: u64,
    /// The model's joint limits, rad: the soft limits' outer bounds.
    limits: Option<Vec<Option<(f64, f64)>>>,
    /// The calibrated arm's gate and jog; `None` until its first read, and
    /// again whenever the backend is made anew.
    gate: Option<ArmGate>,
    /// Why the arm has no gate (no jogging), when it could not be made.
    gate_error: Option<String>,
    /// The jog speed, °/s: kept across calibrations.
    jog_speed_deg: f64,
    /// The session's grip: see [`GRIP_DEG`].
    grip_deg: f64,
    /// The highest hold that is over, across gates: a new gate's jog starts
    /// with every hold up to it over (a late press of one is not a press).
    hold_over: u64,
    /// No motor's torque is known to be off (as last read): one that went off
    /// by itself (an overload) is not driven on again by a jog's goals.
    all_hold: bool,
    /// The recorder listening to the arm, if one is.
    recording: Option<ArmTap>,
    /// The leader arm to follow, if one is connected.
    leader: Option<LeaderFeed>,
    /// The policy to run, if one is loaded.
    policy: Option<PolicyFeed>,
    /// Which of them the hold that follows goes after, or the last one did.
    source: Source,
    /// Why following ended by itself (not: Follow let go of, a latch, which says
    /// it itself), until it begins again.
    follow_end: Option<String>,
    /// The leader's faults counted when the hold that follows began.
    follow_faults: u64,
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl LinkState {
    pub(crate) fn new(
        link: Link,
        arm: Option<VirtualArm>,
        file: Option<PathBuf>,
        calib_dir: Option<PathBuf>,
    ) -> Self {
        LinkState {
            link: Some(link),
            latched: false,
            stop_memo: None,
            hold_memo: None,
            latch_memo: None,
            end_hold_failed: false,
            redo: None,
            check: None,
            calib_rows: None,
            calib_error: None,
            file,
            unsaved: false,
            notice: None,
            left_uncalibrated: false,
            virtual_cache: None,
            arm,
            calib_dir,
            tick: 0,
            limits: None,
            gate: None,
            gate_error: None,
            jog_speed_deg: JOG_SPEED_DEG,
            grip_deg: GRIP_DEFAULT_DEG,
            hold_over: 0,
            all_hold: true,
            recording: None,
            leader: None,
            policy: None,
            source: Source::Leader,
            follow_end: None,
            follow_faults: 0,
        }
    }

    /// The model's joint limits, which jogging keeps inside.
    pub(crate) fn set_model_limits(&mut self, limits: Vec<Option<(f64, f64)>>) {
        self.limits = Some(limits);
        self.reset_gate();
    }

    /// A new backend, or none: its gate is made at its first read. The holds
    /// over stay over, the one held now with them.
    fn reset_gate(&mut self) {
        // a latch not cleared latches the next gate too
        self.keep_latch();
        self.policy_let_go();
        if let Some(mut g) = self.gate.take() {
            g.jog.stop();
            self.hold_over = self.hold_over.max(g.jog.over());
        }
        self.gate_error = None;
    }

    /// Hold `hold` is over, gate or none.
    fn end_hold(&mut self, hold: u64) {
        self.hold_over = self.hold_over.max(hold);
        if let Some(g) = &mut self.gate {
            g.jog.release(hold);
        }
    }

    /// A request changed the torque (on, off, Stop, a check): any press ends,
    /// and the gate re-anchors before its next goal, wherever the arm is then.
    fn stop_jog(&mut self) {
        if let Some(g) = &mut self.gate {
            // a hold tried again is over: the latch says its own words again
            if let LatchHold::Retry { why, .. } = &g.hold {
                let why = why.clone();
                g.jog.fault(why);
            }
            g.jog.stop();
            g.armed = false;
            g.hold = LatchHold::No;
        }
    }

    fn following(&self) -> bool {
        self.gate.as_ref().is_some_and(|g| g.jog.following())
    }

    fn follows(&self, source: Source) -> bool {
        self.source == source && self.following()
    }

    /// Why following `source` ended by itself.
    fn ended(&self, source: Source) -> Option<String> {
        self.follow_end.clone().filter(|_| self.source == source)
    }

    pub(crate) fn policy(&self) -> Option<PolicyDto> {
        Some(self.policy.as_ref()?.dto(self.ended(Source::Policy)))
    }

    pub(crate) fn leader(&self) -> Option<LeaderDto> {
        let l = self.leader.as_ref()?;
        let gate = self.gate.as_ref().filter(|_| self.source == Source::Leader);
        let state = gate.and_then(|g| g.jog.follow_state());
        Some(LeaderDto {
            port: l.port.to_string(),
            read_hz: l.hz(),
            problem: l.newest(std::time::Instant::now()).err(),
            follow: state.map(|s| FollowDto {
                matched: s.matched,
                joint: s.joint,
                to_go_deg: s.to_go.to_degrees(),
            }),
            ended: self.ended(Source::Leader),
        })
    }

    pub(crate) fn jog(&self) -> Option<JogDto> {
        let g = self.gate.as_ref()?;
        Some(JogDto {
            speed_deg: self.jog_speed_deg,
            latched: g.jog.latched().map(str::to_string),
            // a hold (or torque off) still owed is not a hold that went through
            held: self.all_hold
                && !matches!(g.hold, LatchHold::Retry { .. })
                && self.redo.is_none(),
            joint: g.jog.jogging().map(|(j, _)| j),
            target: g.jog.arrived(g.monitor.last()).map(|arrived| TargetDto {
                arrived,
                short: g.short.clone(),
            }),
            run: g.jog.run().map(|r| RunDto {
                id: r.id,
                t: r.t,
                duration: r.duration,
                running: r.running,
                peak: r.peak,
                // judged as a press is (run_press), from the same place
                off: g.jog.run_off(g.run_from(), &g.measured),
            }),
        })
    }

    /// A Stop outlives its session: `memo` is set by a Stop and cleared by
    /// Clear stop, and a link made while it is set starts stopped (Stop,
    /// Disconnect, Connect, Torque on held the arm with the Stop never
    /// cleared; decision 19.3).
    pub(crate) fn remembering_stop(
        mut self,
        memo: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        if memo.load(std::sync::atomic::Ordering::Acquire) {
            self.latched = true;
        }
        self.stop_memo = Some(memo);
        self
    }

    /// A jog or run latch outlives its gate: kept in `memo` until Clear, it
    /// latches the next gate made (a reconnect's, or a calibration's) again,
    /// and holds the arm where it is as any latch does (goal = present for the
    /// motors still on; none turned on). Clear then only unlatches: this gate
    /// never put the arm under torque on, so the torque on after it is the
    /// full cycle.
    pub(crate) fn remembering_latch(mut self, memo: LatchMemo) -> Self {
        self.latch_memo = Some(memo);
        self
    }

    /// The gate's latch into the memory: its own reason, not a retry's
    /// "trying again" (no hold is tried after the gate). Without a gate the
    /// memory stays as it is.
    fn keep_latch(&self) {
        let (Some(memo), Some(g)) = (&self.latch_memo, &self.gate) else {
            return;
        };
        let why = match &g.hold {
            LatchHold::Retry { why, .. } => Some(why.clone()),
            _ => g.jog.latched().map(str::to_string),
        };
        if let Ok(mut m) = memo.lock() {
            *m = why;
        }
    }

    fn remember_stop(&self, stopped: bool) {
        if let Some(m) = &self.stop_memo {
            m.store(stopped, std::sync::atomic::Ordering::Release);
        }
    }

    /// Take over the hold the session before kept on this arm (same port, same
    /// calibration, every motor still on and where it was left): Torque On then
    /// keeps the torque on, with no limp window. The memory is used up either
    /// way; this session leaves its own at a clean end ([`Self::leave_hold`]).
    pub(crate) fn taking_over_hold(mut self, memo: HoldMemo, port: &str) -> Self {
        let left = memo.lock().ok().and_then(|mut m| m.take());
        if let (Some(l), Some(Link::Arm(b))) = (left, self.link.as_mut()) {
            if l.port == port && l.cal == *b.calibration() {
                b.take_over_hold(l.raw);
            }
        }
        self.hold_memo = Some((memo, port.to_string()));
        self
    }

    /// At a clean session end: the hold this session's backend keeps since its
    /// own reset, if any, for the next connect to take over. None after a
    /// Stop or a latched jog or run: the next session's Torque On then runs
    /// the full cycle, as a clear here would have had to come first.
    pub(crate) fn leave_hold(&mut self) {
        let Some((memo, port)) = &self.hold_memo else {
            return;
        };
        // latched, a hold owed, or the end's hold failed: none left
        let latched = self.latched
            || self.redo.is_some()
            || self.end_hold_failed
            || self
                .gate
                .as_ref()
                .is_some_and(|g| g.jog.latched().is_some());
        let left = match self.link.as_mut() {
            Some(Link::Arm(b)) if !latched => b.held_raw().map(|raw| LeftHeld {
                port: port.clone(),
                cal: *b.calibration(),
                raw,
            }),
            _ => None,
        };
        if let Ok(mut m) = memo.lock() {
            *m = left;
        }
    }

    /// Torque On now would keep the torque on (no limp window).
    pub(crate) fn keeps_hold(&self) -> bool {
        matches!(&self.link, Some(Link::Arm(b)) if b.keeps_hold())
    }

    /// The virtual arm's: keep `cache` true to its motors.
    pub(crate) fn keeping(mut self, cache: VirtualCache) -> Self {
        self.virtual_cache = Some(cache);
        self
    }

    fn link(&mut self) -> &mut Link {
        self.link.as_mut().expect("a link between moves")
    }

    pub(crate) fn link_name(&self) -> &'static str {
        match self.link {
            Some(Link::Arm(_)) => "arm",
            Some(Link::Uncalibrated(_)) => "uncalibrated",
            Some(Link::Calibrating { .. }) => "calibrating",
            None => "uncalibrated",
        }
    }

    /// A real arm: nothing to step, its own time.
    pub(crate) fn real_time(&self) -> bool {
        match &self.link {
            Some(Link::Arm(b)) => b.real_time(),
            _ => self.arm.is_none(),
        }
    }

    pub(crate) fn is_estopped(&self) -> bool {
        self.latched
    }

    /// Torque on went through and Stop has not latched since.
    /// Whether a press is held, so goals go out every tick: the torque is
    /// then read every tick too, before the goal (a goal would turn a servo
    /// that reset, or tripped, on again unseen).
    pub(crate) fn moving(&self) -> bool {
        self.gate.as_ref().is_some_and(|g| g.jog.pressed())
    }

    pub(crate) fn is_enabled(&self) -> bool {
        matches!(&self.link, Some(Link::Arm(b)) if b.is_enabled())
    }

    pub(crate) fn unsaved(&self) -> bool {
        self.unsaved
    }

    pub(crate) fn file(&self) -> Option<String> {
        self.file.as_ref().map(|p| p.display().to_string())
    }

    pub(crate) fn notice(&self) -> Option<String> {
        self.notice.clone().or_else(|| self.gate_error.clone())
    }

    pub(crate) fn calib(&self) -> Option<CalibDto> {
        let Some(Link::Calibrating { middle_set, .. }) = &self.link else {
            return None;
        };
        Some(CalibDto {
            middle_set: *middle_set,
            rows: self.calib_rows.map(|rows| {
                rows.iter()
                    .map(|r| RangeRowDto {
                        min: r.min,
                        present: r.present,
                        max: r.max,
                    })
                    .collect()
            }),
            error: self.calib_error.clone(),
        })
    }

    pub(crate) fn check(&self) -> Option<CheckDto> {
        self.check.as_ref().map(|c| CheckDto {
            final_: c.final_,
            rows: c.rows.iter().map(joint_dto).collect(),
            error: c.error.clone(),
        })
    }

    // ===== every tick =====

    /// Advance the virtual arm by `dt`: through the backend when there is one
    /// (its clock keeps the time), else directly. Once, either way: the arm is
    /// shared.
    pub(crate) fn step(&mut self, dt: f64) -> Result<(), String> {
        match self.link() {
            Link::Arm(b) => b.step(dt).map_err(err),
            _ => {
                if let Some(a) = &self.arm {
                    a.step(dt);
                }
                Ok(())
            }
        }
    }

    pub(crate) fn read(&mut self) -> Result<Reading, String> {
        match self.link.as_mut().expect("a link between moves") {
            Link::Arm(b) => {
                let st = b.read_state().map_err(err)?;
                Ok(Reading {
                    tick: st.tick,
                    t: (!b.real_time()).then_some(st.t),
                    qd: st.qd,
                    q: Some(st.q),
                    motors: b.readings().to_vec(),
                })
            }
            Link::Uncalibrated(bus) | Link::Calibrating { bus, .. } => {
                let motors = bus.read().map_err(err)?;
                self.tick += 1;
                Ok(Reading {
                    tick: self.tick,
                    t: None,
                    q: None,
                    qd: None,
                    motors,
                })
            }
        }
    }

    /// Each motor's torque flag, from the motors.
    pub(crate) fn read_torque(&mut self) -> Result<Vec<bool>, String> {
        match self.link() {
            Link::Arm(b) => b.read_torque().map_err(err),
            Link::Uncalibrated(bus) | Link::Calibrating { bus, .. } => Ok(bus
                .sync_read_register("torque_enable")
                .map_err(err)?
                .into_iter()
                .map(|t| t != 0)
                .collect()),
        }
    }

    /// The jog's loop, after a read of a calibrated arm (`q`), `dt` after the
    /// last: the gate is made if it is new; it is armed (anchored at `q`)
    /// whenever the arm becomes able to jog, and disarmed (any press ended)
    /// whenever it cannot; armed, the jog's goal goes through it. A joint
    /// that stops following, or a goal that cannot be written, latches the
    /// jog, and the arm is held where it is.
    /// Whether no motor's torque is known off, read before each request and
    /// each tick. A motor that let go also ends what the latch held: Clear
    /// then takes nothing back (the torque on does, asked for).
    pub(crate) fn set_all_hold(&mut self, all_hold: bool) {
        self.all_hold = all_hold;
        if !all_hold {
            // it may have been turned while limp: the next torque on clears
            // the turn counts again
            if let Some(Link::Arm(b)) = self.link.as_mut() {
                // by itself: said to the take before it hears that the arm holds
                // no goal, which it takes for an arm switched off
                if let Some(tap) = self.recording.as_ref().filter(|_| b.is_enabled()) {
                    tap.spoil(&let_go(b));
                }
                b.torque_seen_off();
            }
            if let Some(g) = &mut self.gate {
                // a retry goes on (it holds only the motors still on), but
                // Clear no longer takes the arm back: the torque on does
                match &mut g.hold {
                    LatchHold::Held => g.hold = LatchHold::No,
                    LatchHold::Retry { resume, .. } => *resume = false,
                    LatchHold::No => {}
                }
            }
        }
    }

    pub(crate) fn jog_tick(&mut self, dt: f64, q: &[f64], all_hold: bool) {
        self.tell_policy(q);
        if let (Some(tap), Some(g)) = (&self.recording, &self.gate) {
            if !g.jog.pressed() {
                // (nor is a take that begins now the last one's who drove)
                tap.driver(&serde_json::Value::Null);
            }
        }
        let followed = self.following();
        self.move_tick(dt, q, all_hold);
        if !followed || self.following() {
            return;
        }
        self.policy_let_go();
        if self
            .gate
            .as_ref()
            .is_some_and(|g| g.jog.latched().is_some())
        {
            return; // the latch says why, here and to the recorder
        }
        let why = self.follow_end.take().unwrap_or_else(|| {
            if all_hold {
                format!("the window stopped pressing {}", self.source.control())
            } else {
                "a motor's torque went off".into()
            }
        });
        self.follow_ended(why);
    }

    /// The policy, if there is one, drives no arm now: it may be told anew how to.
    fn policy_let_go(&self) {
        if let Some(p) = &self.policy {
            p.end();
        }
    }

    /// The policy hears where the arm is, and whether it still drives it.
    fn tell_policy(&self, q: &[f64]) {
        let Some(p) = &self.policy else { return };
        if !self.follows(Source::Policy) {
            p.end();
        }
        if let (Some(Link::Arm(b)), Some(g)) = (&self.link, &self.gate) {
            let raw = b.readings().iter().map(|r| r.position).collect::<Vec<_>>();
            let Ok(raw) = raw.try_into() else { return };
            p.saw(Seen {
                at: std::time::Instant::now(),
                raw,
                cal: *b.calibration(),
                soft: g.soft.clone(),
                goal: if g.armed { g.monitor.last() } else { q }.to_vec(),
            });
        }
    }

    /// Following ended by itself: said, and no demonstration goes on past it.
    fn follow_ended(&mut self, why: String) {
        if let Some(tap) = &self.recording {
            tap.spoil(&why);
        }
        self.follow_end = Some(why);
    }

    fn move_tick(&mut self, dt: f64, q: &[f64], all_hold: bool) {
        self.set_all_hold(all_hold);
        let can = !self.latched
            && all_hold
            && self.check.is_none()
            && matches!(&self.link, Some(Link::Arm(b)) if b.is_enabled());
        let Some(Link::Arm(b)) = self.link.as_mut() else {
            return;
        };
        if let Some((redo, in_s)) = &mut self.redo {
            *in_s -= if dt.is_finite() { dt.max(0.0) } else { 0.0 };
            if *in_s <= 0.0 {
                let redo = *redo;
                let t0 = std::time::Instant::now();
                let r = match redo {
                    Redo::Hold => b.disable(),
                    Redo::Release => b.release_torque(),
                };
                self.redo = r
                    .err()
                    .map(|_| (redo, HOLD_RETRY_S + t0.elapsed().as_secs_f64()));
            }
        }
        if self.gate.is_none() && self.gate_error.is_none() {
            let made = match &self.limits {
                Some(limits) => {
                    let speed = self.jog_speed_deg.to_radians();
                    ArmGate::new(b, limits, speed, grip(self.grip_deg), q)
                }
                None => Err("the model's joint limits are not known".into()),
            };
            match made {
                Ok(mut g) => {
                    g.jog.release(self.hold_over);
                    // a latch not cleared, from before this gate: latched
                    // again, and the arm held where it is as a latch holds it
                    // (a servo left pushing at an old goal stops; a limp one
                    // stays limp). Clear only unlatches: this gate never put
                    // the arm under torque on
                    let kept = self
                        .latch_memo
                        .as_ref()
                        .and_then(|m| m.lock().ok()?.clone());
                    if let Some(why) = kept {
                        g.hold = hold_for_latch(b, &mut g.jog, self.recording.as_ref(), why, false);
                    }
                    self.gate = Some(g);
                }
                Err(e) => self.gate_error = Some(format!("jogging is off: {e}")),
            }
        }
        let Some(g) = self.gate.as_mut() else {
            return;
        };
        g.measured.clear();
        g.measured.extend_from_slice(q);
        if let LatchHold::Retry { in_s, why, resume } = &mut g.hold {
            *in_s -= if dt.is_finite() { dt.max(0.0) } else { 0.0 };
            if *in_s <= 0.0 {
                let (why, resume) = (std::mem::take(why), *resume);
                g.hold = hold_for_latch(b, &mut g.jog, self.recording.as_ref(), why, resume);
            }
        }
        // a servo's alarm latches whatever the jog does, and whether or not it
        // can move: pressed, its next goal would turn a tripped servo on
        // again; let go against something, or with another motor gone off,
        // its last goal keeps it pushing. The latch's hold stops it (the
        // motors still on, goal = present); Clear takes the arm back only if
        // no motor is known off.
        let alarm = if !self.latched && self.check.is_none() && g.jog.latched().is_none() {
            alarm_latch(b.readings())
        } else {
            None
        };
        if let Some(why) = alarm {
            // a run's report keeps the row its alarm latched it at
            g.jog.log_run_row(dt, g.monitor.last(), q);
            g.jog.fault(why.clone());
            g.armed = false;
            g.hold = hold_for_latch(b, &mut g.jog, self.recording.as_ref(), why, all_hold);
            return;
        }
        if !can {
            g.armed = false;
            g.jog.stop();
            g.set_speeds(b, f64::INFINITY);
            return;
        }
        if !g.armed {
            // the arm may have moved since the last goal (by hand, limp)
            if g.monitor.reanchor(q).is_err() {
                return;
            }
            g.armed = true;
        }
        if g.jog.following() {
            let asked = match self.source {
                // the leader's pose: its own calibration made it LeRobot's numbers,
                // this arm's makes them its angles
                Source::Leader => match &self.leader {
                    Some(l) => l
                        .since(std::time::Instant::now(), self.follow_faults)
                        .map(|r| Some(b.calibration().lerobot_to_joint_rad(&r.units).to_vec())),
                    None => Err("it was disconnected".into()),
                },
                Source::Policy => match &self.policy {
                    Some(p) => {
                        let play = g.jog.follows_at();
                        let speeds = Speeds {
                            approach: g.jog.speed().min(play),
                            play,
                        };
                        p.step(g.jog.counted(dt), speeds)
                    }
                    None => Err("it was taken off".into()),
                },
            };
            let led = asked.and_then(|asked| {
                // (a policy still thinking: the arm keeps its goal)
                let Some(asked) = asked else { return Ok(()) };
                let within = |(&q, &(lo, hi)): (&f64, &(f64, f64))| q.clamp(lo, hi);
                let aim = asked.iter().zip(&g.soft).map(within).collect();
                g.jog.lead(Lead { asked, aim })
            });
            if let Err(why) = led {
                g.jog.end_follow();
                self.follow_end = Some(format!("{}: {why}", self.source.name()));
            }
        }
        g.set_speeds(b, dt);
        // a servo's alarm latches whatever the jog does: pressed, its next goal
        // would turn a tripped servo on again; let go against something, its
        // last goal keeps it pushing
        let (goal, asked) = match g.jog.tick(dt, g.monitor.last(), q) {
            JogStep::Goal(goal) => (goal, None),
            JogStep::Lead { goal, asked } => (goal, Some(asked)),
            JogStep::Idle => return,
            // held where it is (goal = present): it stops pushing
            JogStep::Latch(why) => {
                g.armed = false;
                g.hold = hold_for_latch(b, &mut g.jog, self.recording.as_ref(), why, true);
                return;
            }
        };
        // the gate's own step: the cap over this tick's time, as the jog's (a
        // jog asking more, say its speed left higher by a speed change cut off
        // part-way, is held to the cap)
        let step = if dt.is_finite() {
            dt.clamp(0.0, JOG_MAX_DT_S)
        } else {
            0.0
        };
        let (safe, verdict) = g.monitor.propose(&goal, step);
        if let (Source::Policy, true, Some(p)) = (self.source, g.jog.following(), &self.policy) {
            let last = g.monitor.last().to_vec();
            if !p.may_go(&last, &safe, step) {
                // (nor is it gone to with the next tick)
                let (asked, aim) = (last.clone(), last);
                let _ = g.jog.lead(Lead { asked, aim });
                return;
            }
        }
        if let Some(tap) = &self.recording {
            // (the goal that follows is this one's)
            tap.driver(&match self.source {
                // (a grip that eases once let go of)
                _ if !g.jog.pressed() => serde_json::Value::Null,
                _ if !g.jog.following() => {
                    serde_json::json!({ "by": if g.jog.running() { "plan" } else { "jog" } })
                }
                Source::Leader => serde_json::json!({ "by": "leader" }),
                Source::Policy => self
                    .policy
                    .as_ref()
                    .map_or_else(Default::default, |p| p.who()),
            });
        }
        match b.command_limited(&safe, asked.as_ref().unwrap_or(&goal)) {
            Ok(()) => g.monitor.commit(&safe, &verdict),
            Err(e) => {
                let why = format!("a goal could not be sent ({e})");
                g.jog.fault(why.clone());
                g.armed = false;
                g.hold = hold_for_latch(b, &mut g.jog, self.recording.as_ref(), why, true);
            }
        }
    }

    /// The recording and the check sample the arm (every few ticks: often
    /// enough that no hand turns a joint half a turn between two).
    pub(crate) fn sample(&mut self) {
        let link = self.link.as_mut().expect("a link between moves");
        match link {
            Link::Calibrating {
                bus,
                cal,
                middle_set: true,
                ..
            } => match cal.sample(bus) {
                Ok(rows) => self.calib_rows = Some(rows),
                Err(e) => {
                    // the recording is over: the middle has to be set again
                    if let Link::Calibrating { middle_set, .. } = link {
                        *middle_set = false;
                    }
                    self.calib_rows = None;
                    self.calib_error = Some(e.to_string());
                }
            },
            Link::Arm(b) => {
                if let Some(c) = self
                    .check
                    .as_mut()
                    .filter(|c| !c.final_ && c.error.is_none())
                {
                    match c.inner.sample(b.bus_mut()) {
                        Ok(_) => c.rows = c.inner.rows(),
                        Err(e) => c.error = Some(e.to_string()),
                    }
                }
            }
            _ => {}
        }
    }

    // ===== requests =====

    /// One request, by the link it finds (PR4b-DESIGN.md's table). `holding`:
    /// some motor's torque may be on (on, or not yet read).
    pub(crate) fn serve(&mut self, req: HwRequest, holding: bool) -> Reply {
        // a notice stays until what it says stops being true (the arm is
        // calibrated again, the calibration saved): another request does not
        // clear it before the UI has seen it
        let latched = self.latched;
        let checking = self.check.is_some();
        let refuse_latched = || -> Reply { Err("Stop is latched: clear it first".to_string()) };
        match req {
            HwRequest::Stop => self.stop(),
            HwRequest::ArmFacts { out } => {
                if self.moving() {
                    return Err("let go of the arm's buttons (and Follow) first".into());
                }
                let leader = self.leader.as_ref().map(|l| (*l.facts).clone());
                match self.link() {
                    Link::Arm(b) => {
                        let mut facts = crate::rec::arm_facts(b)?;
                        facts.leader = leader;
                        // the asker may have given up: nothing to send to then
                        let _ = out.0.send(facts);
                        Ok(Vec::new())
                    }
                    _ => Err("calibrate the arm first".into()),
                }
            }
            HwRequest::Record { tap } => {
                let Link::Arm(b) = self.link() else {
                    self.recording = None;
                    return Err("calibrate the arm first".into());
                };
                match tap {
                    Some(tap) => {
                        // (between reading it and this, it can have been set anew)
                        if crate::rec::calibration_of(b)? != tap.1 {
                            return Err("the arm was calibrated meanwhile: open it again".into());
                        }
                        crate::rec::watch_arm(b, tap.0.clone());
                        self.recording = Some(tap.0);
                    }
                    None => {
                        b.watch(None);
                        self.recording = None;
                    }
                }
                Ok(Vec::new())
            }
            // the calibration is part of what is being recorded
            HwRequest::CalibrateStart
            | HwRequest::CalibrationWrite { .. }
            | HwRequest::CheckStart
                if self.recording.is_some() =>
            {
                Err("close the dataset first: it is tied to this calibration".into())
            }
            HwRequest::ClearStop => {
                self.latched = false;
                if let Link::Arm(b) = self.link() {
                    b.clear_estop().map_err(err)?;
                }
                // cleared: the next connect starts free too
                self.remember_stop(false);
                Ok(Vec::new())
            }
            HwRequest::TorqueKeep => match self.link() {
                _ if latched => refuse_latched(),
                Link::Arm(_) if checking => {
                    Err("end the calibration check first: it needs the arm limp".into())
                }
                Link::Arm(b) => {
                    let t0 = std::time::Instant::now();
                    match b.enable_kept() {
                        // nothing written, the jog's state (a hold it still
                        // owes) untouched: the arm is as it was
                        Ok(false) => Err(HOLD_LOST.to_string()),
                        r => {
                            // as Torque on: the gate re-anchors where it is held
                            self.stop_jog();
                            self.owe(r.map(drop), Redo::Hold, t0)
                        }
                    }
                }
                _ => Err("calibrate the arm first".into()),
            },
            HwRequest::TorqueOn => match self.link() {
                _ if latched => refuse_latched(),
                Link::Arm(_) if checking => {
                    Err("end the calibration check first: it needs the arm limp".into())
                }
                Link::Arm(_) => {
                    // any press ends; the gate re-anchors where the arm is held
                    self.stop_jog();
                    let Link::Arm(b) = self.link() else {
                        unreachable!("matched above");
                    };
                    // held, goal = present: anything owed is done; failed
                    // part-way, the motors left on are held
                    let t0 = std::time::Instant::now();
                    let r = b.enable();
                    self.owe(r, Redo::Hold, t0)
                }
                Link::Uncalibrated(_) => Err("calibrate the arm first".into()),
                Link::Calibrating { .. } => Err("finish or cancel the calibration first".into()),
            },
            HwRequest::TorqueOff => {
                self.stop_jog();
                match self.link() {
                    Link::Arm(b) => {
                        // a motor that missed it is let go at the next try
                        let t0 = std::time::Instant::now();
                        let r = b.release_torque();
                        self.owe(r, Redo::Release, t0)?;
                    }
                    Link::Uncalibrated(bus) => bus.set_torque(false).map_err(err)?,
                    // limp already
                    Link::Calibrating { .. } => {}
                }
                Ok(Vec::new())
            }
            HwRequest::Doctor if holding => {
                Err("turn the torque off first: the doctor checks a limp arm".to_string())
            }
            HwRequest::Doctor => match self.link() {
                Link::Calibrating { .. } => Err("finish or cancel the calibration first".into()),
                _ => Ok(self.doctor()),
            },
            HwRequest::CalibrateStart => {
                if latched {
                    return refuse_latched();
                }
                self.calibrate_start()
            }
            HwRequest::CalibrateMiddle => match self.link() {
                Link::Calibrating {
                    bus,
                    cal,
                    middle_set,
                    ..
                } => {
                    // whatever comes of it, the recording so far is over
                    *middle_set = false;
                    let set = cal.set_middle(bus);
                    self.calib_error = None;
                    self.calib_rows = None;
                    set.map_err(err)?;
                    if let Link::Calibrating { middle_set, .. } = self.link() {
                        *middle_set = true;
                    }
                    self.sample();
                    Ok(Vec::new())
                }
                _ => Err("start a calibration first".into()),
            },
            HwRequest::CalibrateFinish { stamp } => self.calibrate_finish(&stamp),
            HwRequest::CalibrateCancel => match self.link() {
                Link::Calibrating { .. } => {
                    self.abort_calibration();
                    Ok(Vec::new())
                }
                _ => Err("no calibration is under way".into()),
            },
            HwRequest::CalibrationSave { path } => {
                let Link::Arm(b) = self.link() else {
                    return Err("there is no calibration to save: calibrate first".into());
                };
                b.calibration()
                    .to_calibration()
                    .save(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                self.file = Some(path);
                self.unsaved = false;
                self.notice = None;
                Ok(Vec::new())
            }
            HwRequest::CalibrationWrite { path } => {
                if latched {
                    return refuse_latched();
                }
                self.calibration_write(path, holding)
            }
            HwRequest::CheckStart => {
                if latched {
                    return refuse_latched();
                }
                if self.check.is_some() {
                    return Err("the check is under way already".into());
                }
                if !matches!(self.link(), Link::Arm(_)) {
                    return Err("calibrate the arm first".into());
                }
                // the check lets the arm go limp: no press outlives it, even
                // a start that fails part-way; a latch's hold still tried goes
                // on until the check has started
                if let Some(g) = &mut self.gate {
                    g.jog.stop();
                    g.armed = false;
                }
                let Link::Arm(b) = self.link() else {
                    unreachable!("matched above");
                };
                let cal = *b.calibration();
                let inner = CalibrationCheck::start(b.bus_mut(), &cal).map_err(err)?;
                self.stop_jog();
                let rows = inner.rows();
                self.check = Some(Check {
                    inner,
                    rows,
                    final_: false,
                    error: None,
                });
                Ok(Vec::new())
            }
            HwRequest::CheckDone => match self.check.as_mut() {
                Some(c) if c.error.is_some() => {
                    Err("the check failed part-way: end it and start it again".into())
                }
                Some(c) => {
                    c.final_ = true;
                    c.rows = c.inner.final_rows();
                    Ok(Vec::new())
                }
                None => Err("no check is under way".into()),
            },
            HwRequest::CheckEnd => {
                self.check = None;
                Ok(Vec::new())
            }
            HwRequest::Hand { slot, to } => {
                let Some(arm) = &self.arm else {
                    return Err("only the virtual arm has a hand: move a real arm yourself".into());
                };
                if slot >= SO101_MOTORS.len() {
                    return Err(format!("there is no joint {slot}"));
                }
                let deg = match to {
                    HandTo::Middle => 0.0,
                    _ if slot == WRIST_ROLL => {
                        return Err("the wrist roll has no stops".into());
                    }
                    HandTo::Low => -HAND_PAST_DEG,
                    HandTo::High => HAND_PAST_DEG,
                };
                arm.hand_to(slot, deg, HAND_DEG_PER_S);
                Ok(Vec::new())
            }
            HwRequest::LetGo { slot } => {
                let Some(arm) = &self.arm else {
                    return Err("only the virtual arm has a hand".into());
                };
                if slot >= SO101_MOTORS.len() {
                    return Err(format!("there is no joint {slot}"));
                }
                arm.let_go(slot);
                Ok(Vec::new())
            }
            HwRequest::Leader { feed } => {
                if feed.is_some() && !matches!(self.link(), Link::Arm(_)) {
                    return Err("calibrate the arm first".into());
                }
                self.taken_off(Source::Leader, "it was disconnected");
                self.leader = feed.map(|f| f.0);
                Ok(Vec::new())
            }
            HwRequest::Policy { feed } => {
                if feed.is_some() && !matches!(self.link(), Link::Arm(_)) {
                    return Err("calibrate the arm first".into());
                }
                self.taken_off(Source::Policy, "it was taken off");
                self.policy = feed.map(|f| f.0);
                Ok(Vec::new())
            }
            HwRequest::Follow { hold, speed_deg } => {
                self.follow_press(Source::Leader, hold, speed_deg, holding)
            }
            HwRequest::RunPolicy { hold, speed_deg } => {
                self.follow_press(Source::Policy, hold, speed_deg, holding)
            }
            HwRequest::Jog { hold, joint, dir } => self.jog_press(hold, joint, dir, holding),
            HwRequest::MoveTo { hold, target } => self.move_press(hold, target, holding),
            HwRequest::RunLoad {
                id,
                samples,
                dt,
                drive,
                room,
            } => self.run_load(id, samples, dt, drive, room),
            HwRequest::Run { hold, id } => self.run_press(hold, id, holding),
            HwRequest::Measured { out } => {
                let q = self.gate.as_ref().map(|g| g.measured.clone());
                // the asker may have given up: nothing to send to then
                let _ = out.0.send(q.filter(|q| !q.is_empty()));
                Ok(Vec::new())
            }
            HwRequest::Calibration { out } => match self.link() {
                Link::Arm(b) => {
                    // the asker may have given up: nothing to send to then
                    let _ = out.0.send(*b.calibration());
                    Ok(Vec::new())
                }
                _ => Err("calibrate the arm first".into()),
            },
            HwRequest::SoftLimits { out } => {
                let soft = self.gate.as_ref().map(|g| g.soft.clone());
                // the asker may have given up: nothing to send to then
                let _ = out.0.send(soft.filter(|s| !s.is_empty()));
                Ok(Vec::new())
            }
            HwRequest::RunReport { id, out } => {
                let log = self.gate.as_ref().and_then(|g| g.jog.run_log(id)).cloned();
                // the asker may have given up: nothing to send to then
                let _ = out.0.send(log);
                Ok(Vec::new())
            }
            HwRequest::JogRelease { hold } => {
                self.end_hold(hold);
                Ok(Vec::new())
            }
            HwRequest::JogSpeed { deg_per_s } => self.jog_speed(deg_per_s),
            HwRequest::Grip { deg } => {
                if !GRIP_DEG.contains(&deg) {
                    let (lo, hi) = (GRIP_DEG.start(), GRIP_DEG.end());
                    return Err(format!("a grip is {lo} to {hi}°"));
                }
                if let Some(g) = &mut self.gate {
                    g.jog.set_grip(grip(deg))?;
                }
                self.grip_deg = deg;
                Ok(Vec::new())
            }
            HwRequest::JogClear => {
                if latched {
                    return refuse_latched();
                }
                // a motor that let go since the last torque read is seen before
                // Clear takes the arm back: then Clear only unlatches
                let resumable = matches!(
                    self.gate.as_ref().map(|g| &g.hold),
                    Some(LatchHold::Held | LatchHold::Retry { resume: true, .. })
                );
                if resumable {
                    if let Some(Link::Arm(b)) = self.link.as_mut() {
                        let on = b.read_torque().map_err(err)?;
                        if on.iter().any(|&t| !t) {
                            self.set_all_hold(false);
                        }
                    }
                }
                let Some(g) = self.gate.as_mut().filter(|g| g.jog.latched().is_some()) else {
                    return Ok(Vec::new());
                };
                // held since the latch, or still trying to (and nothing since
                // changed the torque): under torque on again, before the latch
                // goes, so a failure leaves it latched
                match g.hold {
                    LatchHold::Held | LatchHold::Retry { resume: true, .. } => {
                        if let Some(Link::Arm(b)) = self.link.as_mut() {
                            b.enable().map_err(err)?;
                        }
                    }
                    // a motor let go meanwhile: not taken back by a Clear, and
                    // the latch stays while its hold is still being tried
                    // (or the latch was kept from before this gate: then no
                    // motor need have let go)
                    LatchHold::Retry { resume: false, .. } => {
                        let what = if self.all_hold {
                            "its hold still fails"
                        } else {
                            "a motor let go while the hold still fails"
                        };
                        return Err(format!(
                            "{what}: turn the torque off (support the arm), or on again"
                        ));
                    }
                    LatchHold::No => {}
                }
                g.jog.clear();
                g.armed = false;
                g.hold = LatchHold::No;
                self.keep_latch();
                Ok(Vec::new())
            }
        }
    }

    /// A press of `hold`: refused (and the hold over) unless a calibrated arm
    /// holds under this session's torque on, with no Stop, check or latch.
    fn jog_press(&mut self, hold: u64, joint: usize, dir: i8, holding: bool) -> Reply {
        if let Some(why) = self.press_refused(holding) {
            // a heartbeat of a refused hold must not start it later
            self.end_hold(hold);
            return Err(why);
        }
        let Some(g) = self.gate.as_mut() else {
            unreachable!("refused without a gate");
        };
        let pressed = g.jog.press(hold, joint, dir);
        self.pressed(hold, pressed)
    }

    /// A "go to" pressed: the arm joints head for `target`, each held to its
    /// soft limits (the ones that stop short are said); the gripper stays.
    fn move_press(&mut self, hold: u64, target: Vec<f64>, holding: bool) -> Reply {
        if let Some(why) = self.press_refused(holding) {
            self.end_hold(hold);
            return Err(why);
        }
        let Some(g) = self.gate.as_mut() else {
            unreachable!("refused without a gate");
        };
        if target.len() != g.soft.len() {
            let why = format!("{} joints in a pose for {}", target.len(), g.soft.len());
            self.end_hold(hold);
            return Err(why);
        }
        // every value, the gripper's too, and before the clamp (which turns
        // an infinity into a limit)
        if !target.iter().all(|t| t.is_finite()) {
            let why = format!("not a pose: {target:?}");
            self.end_hold(hold);
            return Err(why);
        }
        let mut short = Vec::new();
        let aim = target
            .iter()
            .zip(&g.soft)
            .enumerate()
            .map(|(i, (&t, &(lo, hi)))| {
                if i == GRIPPER {
                    return None;
                }
                let held = t.clamp(lo, hi);
                if (held - t).abs() > SHORT_RAD {
                    short.push(i);
                }
                Some(held)
            })
            .collect();
        let pressed = g.jog.press_target(hold, aim);
        if pressed == Ok(true) {
            g.short = short;
        }
        self.pressed(hold, pressed)
    }

    /// A plan loaded to run (nothing moves): its driven joints held to the soft
    /// limits. Refused before the arm is read, and while anything is held.
    fn run_load(
        &mut self,
        id: u64,
        samples: Vec<Vec<f64>>,
        dt: f64,
        drive: Vec<bool>,
        room: Vec<f64>,
    ) -> Reply {
        if !matches!(self.link, Some(Link::Arm(_))) {
            return Err("calibrate the arm first".into());
        }
        let Some(g) = self.gate.as_mut() else {
            return Err(self
                .gate_error
                .clone()
                .unwrap_or_else(|| "the arm is not read yet: try again".into()));
        };
        g.jog.load(id, samples, dt, drive, &g.soft)?;
        g.jog.set_room(id, room);
        Ok(Vec::new())
    }

    /// The run of plan `id` pressed: refused as any press, and off the plan.
    fn run_press(&mut self, hold: u64, id: u64, holding: bool) -> Reply {
        if let Some(why) = self.press_refused(holding) {
            self.end_hold(hold);
            return Err(why);
        }
        let Some(g) = self.gate.as_mut() else {
            unreachable!("refused without a gate");
        };
        let start = g.run_from().to_vec();
        let pressed = g.jog.press_run(hold, id, &start, &g.measured);
        self.pressed(hold, pressed)
    }

    /// `source` goes: following it ends, and its last words with it.
    fn taken_off(&mut self, source: Source, why: &str) {
        if self.follows(source) {
            if let Some(g) = &mut self.gate {
                g.jog.end_follow();
            }
            self.follow_ended(format!("{}: {why}", source.name()));
        } else if self.source == source {
            self.follow_end = None;
        }
    }

    /// Follow pressed, or Run of a policy: refused as any press, and with no leader that
    /// a hand can move, or no policy. A new press of the one takes over from the other.
    fn follow_press(&mut self, source: Source, hold: u64, speed: f64, holding: bool) -> Reply {
        // first: a hold that ended by itself said why, and its late presses
        // have nothing to add
        let over = match &self.gate {
            Some(g) => g.jog.is_over(hold),
            None => hold <= self.hold_over,
        };
        if over {
            return Err(HOLD_OVER.into());
        }
        let held = self.gate.as_ref().and_then(|g| g.jog.held());
        // (a policy begins with each hold, also when the one before is not let go of yet)
        let begins = !self.follows(source) || source == Source::Policy && held != Some(hold);
        let refused = self.press_refused(holding).or_else(|| {
            if !FOLLOW_SPEED_DEG.contains(&speed) {
                let (lo, hi) = (FOLLOW_SPEED_DEG.start(), FOLLOW_SPEED_DEG.end());
                return Some(format!("following goes at {lo} to {hi}°/s"));
            }
            if !begins {
                return None; // (one that goes on is judged at every tick)
            }
            if held.is_some() && !self.following() {
                return Some("let go of the arm's buttons first".into());
            }
            let ready = match (source, &self.leader, &self.policy) {
                (Source::Leader, None, _) => return Some("connect the leader first".into()),
                (Source::Policy, _, None) => return Some("load a policy first".into()),
                (Source::Leader, Some(l), _) => l
                    .begin(std::time::Instant::now())
                    .map(|faults| self.follow_faults = faults),
                (Source::Policy, _, Some(p)) => p.begin(),
            };
            ready.err().map(|why| format!("{}: {why}", source.name()))
        });
        if let Some(why) = refused {
            self.end_hold(hold);
            return Err(why);
        }
        let Some(g) = self.gate.as_mut() else {
            unreachable!("refused without a gate");
        };
        let pressed = g.jog.press_follow(hold, speed.to_radians());
        if begins && pressed == Ok(true) {
            self.source = source;
            self.follow_end = None;
        }
        self.pressed(hold, pressed)
    }

    /// What a press came to: a refusal ends its hold.
    fn pressed(&mut self, hold: u64, pressed: Result<bool, String>) -> Reply {
        match pressed {
            Ok(true) => Ok(Vec::new()),
            Ok(false) => Err(HOLD_OVER.into()),
            Err(e) => {
                self.end_hold(hold);
                Err(e)
            }
        }
    }

    /// Why a press cannot move the arm now, if it cannot.
    /// The result of a Stop, Torque Off or Torque On: through, nothing is owed
    /// any more (a retry of the latch's hold neither); failed, `redo` is tried
    /// again from the next tick, and the error says so.
    fn owe(
        &mut self,
        r: Result<(), caliper::hal::Error>,
        redo: Redo,
        t0: std::time::Instant,
    ) -> Reply {
        match r {
            Ok(()) => {
                self.redo = None;
                Ok(Vec::new())
            }
            Err(e) => {
                self.redo = Some((redo, HOLD_RETRY_S + t0.elapsed().as_secs_f64()));
                Err(format!("{}; trying again", err(e)))
            }
        }
    }

    fn press_refused(&self, holding: bool) -> Option<String> {
        if self.latched {
            Some("Stop is latched: clear it first".to_string())
        } else if self.check.is_some() {
            Some("end the calibration check first".into())
        } else if let Some(why) = self.gate.as_ref().and_then(|g| g.jog.latched()) {
            // held since the latch, not under torque on: the latch is the news
            Some(format!("{why}; clear it first"))
        } else {
            match &self.link {
                Some(Link::Arm(_)) if !self.all_hold => {
                    Some("a motor's torque went off: turn the torque on again".into())
                }
                Some(Link::Arm(b)) if !(b.is_enabled() && holding) => {
                    Some("turn the torque on first".into())
                }
                Some(Link::Arm(_)) if self.gate.is_none() => Some(
                    self.gate_error
                        .clone()
                        .unwrap_or_else(|| "the arm is not read yet: try again".into()),
                ),
                Some(Link::Arm(_)) => None,
                Some(Link::Calibrating { .. }) => {
                    Some("finish or cancel the calibration first".into())
                }
                _ => Some("calibrate the arm first".into()),
            }
        }
    }

    /// The jog speed, °/s: the gate's ceiling, the servos' cap and the jog's
    /// own, set together (the gate's lowered first, raised last, so no goal
    /// outruns the servos meanwhile).
    fn jog_speed(&mut self, deg_per_s: f64) -> Reply {
        if !(JOG_SPEED_MIN_DEG..=JOG_SPEED_MAX_DEG).contains(&deg_per_s) {
            return Err(format!(
                "the jog speed goes from {JOG_SPEED_MIN_DEG} to {JOG_SPEED_MAX_DEG}°/s"
            ));
        }
        let Some(Link::Arm(b)) = self.link.as_mut() else {
            return Err("calibrate the arm first".into());
        };
        let v = deg_per_s.to_radians();
        if let Some(g) = self.gate.as_mut().filter(|g| g.raised) {
            // following: the gate and the servos come back to it after
            g.jog.set_speed(v)?;
        } else if let Some(g) = &mut self.gate {
            let lower = g.monitor.ceiling().map_or(v, |c| c.min(v));
            g.monitor.set_ceiling(Some(lower)).map_err(err)?;
            b.set_speed_cap(Some(v)).map_err(err)?;
            g.monitor.set_ceiling(Some(v)).map_err(err)?;
            g.jog.set_speed(v)?;
        }
        self.jog_speed_deg = deg_per_s;
        Ok(Vec::new())
    }

    fn stop(&mut self) -> Reply {
        if let Some(tap) = &self.recording {
            tap.spoil("Stop was pressed");
        }
        // latch first: whatever fails below, nothing is accepted after a Stop
        // (and the next connect starts stopped, until it is cleared)
        self.latched = true;
        self.remember_stop(true);
        self.stop_jog();
        self.check = None;
        if matches!(self.link(), Link::Calibrating { .. }) {
            self.abort_calibration();
        }
        match self.link() {
            // motors that hold keep holding where they are; a limp arm stays limp
            Link::Arm(b) => {
                let t0 = std::time::Instant::now();
                let r = b.estop();
                self.owe(r, Redo::Hold, t0)
            }
            // nothing drives an uncalibrated arm: it stays as it is
            _ => Ok(Vec::new()),
        }
    }

    fn calibrate_start(&mut self) -> Reply {
        let (mut bus, prev) = match self.link.take().expect("a link between moves") {
            l @ Link::Calibrating { .. } => {
                self.link = Some(l);
                return Err("a calibration is under way already".into());
            }
            Link::Arm(mut b) => {
                let prev = *b.calibration();
                // the servos' top speed back, for whatever drives them next
                uncap(&mut b);
                (b.into_bus(), Some(prev))
            }
            Link::Uncalibrated(bus) => (bus, None),
        };
        self.reset_gate();
        self.check = None;
        match Calibrator::start(&mut bus) {
            Ok(cal) => {
                self.calib_rows = None;
                self.calib_error = None;
                self.notice = None;
                self.link = Some(Link::Calibrating {
                    bus,
                    cal,
                    prev,
                    middle_set: false,
                });
                Ok(Vec::new())
            }
            Err(e) => {
                // part of it may have gone through (factory calibration): undo;
                // what the motors' torque is now is not known
                self.restore(bus, prev, false);
                Err(e.to_string())
            }
        }
    }

    fn calibrate_finish(&mut self, stamp: &str) -> Reply {
        let Link::Calibrating {
            bus,
            cal,
            middle_set,
            ..
        } = self.link()
        else {
            return Err("start a calibration first".into());
        };
        if !*middle_set {
            return Err("set the middle first".into());
        }
        // a failure leaves the recording as it was: finishing can be tried again
        let new = cal.finish(bus).map_err(err)?;
        let Some(Link::Calibrating { bus, .. }) = self.link.take() else {
            unreachable!("matched above");
        };
        self.calib_rows = None;
        self.calib_error = None;
        // kept at once in a file of its own: nothing after this can lose it
        let kept = match &self.calib_dir {
            Some(dir) => crate::calib_files::autosave(dir, stamp, &new).map(Some),
            None => Ok(None),
        };
        self.attach(bus, new);
        if matches!(self.link, Some(Link::Arm(_))) {
            self.unsaved = true;
            match kept {
                Ok(file) => self.file = file,
                Err(e) => {
                    self.file = None;
                    self.notice = Some(format!(
                        "the calibration could not be kept in a file ({e}): save it"
                    ));
                }
            }
        } else if let (Ok(Some(path)), Some(n)) = (&kept, &self.notice) {
            // the motors hold it but it would not connect: its file is the way back
            self.notice = Some(format!("{n}; it is kept in {}", path.display()));
        }
        Ok(Vec::new())
    }

    /// Write a saved calibration file to the motors: the way back from an arm
    /// left uncalibrated.
    fn calibration_write(&mut self, path: PathBuf, holding: bool) -> Reply {
        if !matches!(self.link(), Link::Uncalibrated(_)) {
            return Err("only an uncalibrated arm takes a file this way".into());
        }
        if holding {
            return Err(
                "turn the torque off first (support the arm): a new calibration under \
                        torque would move it"
                    .into(),
            );
        }
        let cal = load(&path)?;
        let Link::Uncalibrated(bus) = self.link() else {
            unreachable!("matched above");
        };
        cal.write_to(bus).map_err(err)?;
        bus.reset_turn_count().map_err(err)?;
        let Some(Link::Uncalibrated(bus)) = self.link.take() else {
            unreachable!("matched above");
        };
        self.attach(bus, cal);
        if matches!(self.link, Some(Link::Arm(_))) {
            self.file = Some(path);
            self.unsaved = false;
        }
        Ok(Vec::new())
    }

    /// Undo a calibration under way: the motors get back what they held, turn
    /// counts cleared, and the session goes back to the arm (or to an
    /// uncalibrated one, if there was nothing to go back to or it failed).
    fn abort_calibration(&mut self) {
        let Some(Link::Calibrating { bus, prev, .. }) = self.link.take() else {
            unreachable!("only while calibrating");
        };
        self.restore(bus, prev, true);
    }

    /// The motors get `prev` back, turn counts cleared, and the bus becomes the
    /// arm again; with nothing to give back, or a failure, an uncalibrated arm.
    /// `limp`: every motor is known to have let go (a calibration under way:
    /// `Calibrator::start` let them all go), so one that does not answer now
    /// is limp too.
    fn restore(&mut self, mut bus: FeetechBus, prev: Option<So101Calibration>, limp: bool) {
        self.calib_rows = None;
        self.calib_error = None;
        // limp first: a turn count is cleared only on a limp motor (one that
        // holds would drive a whole turn to its goal), and a calibration is
        // written only to a limp arm
        let limp = bus.set_torque(false).is_ok() || limp;
        let written = match &prev {
            Some(p) if limp => p.write_to(&mut bus).is_ok(),
            _ => false,
        };
        // a turn kept from a joint moved across its encoder's zero is cleared
        // on every motor, whatever else failed: another tool's first goal
        // would drive that joint a whole turn (#5324)
        let turns = limp && bus.reset_turn_count().is_ok();
        match prev {
            Some(prev) if written && turns => self.attach(bus, prev),
            _ => self.uncalibrated(bus, LEFT_UNCALIBRATED.into()),
        }
    }

    /// The bus becomes an uncalibrated arm, saying why: no calibration, so no
    /// file holds it and there is nothing to save.
    fn uncalibrated(&mut self, bus: FeetechBus, why: String) {
        self.link = Some(Link::Uncalibrated(bus));
        self.file = None;
        self.unsaved = false;
        self.notice = Some(why);
        self.left_uncalibrated = true;
    }

    /// The bus becomes the arm with `cal`; refused, it stays an uncalibrated
    /// arm, with the port kept.
    fn attach(&mut self, bus: FeetechBus, cal: So101Calibration) {
        match FeetechBackend::on_bus(bus, cal, self.arm.as_ref()) {
            // latched only inside `stop`, which latches the new backend itself
            Ok(b) => {
                if let Some(slot) = &self.virtual_cache {
                    if let Ok(mut slot) = slot.lock() {
                        if let Some((_, held)) = slot.as_mut() {
                            *held = cal;
                        }
                    }
                }
                self.link = Some(Link::Arm(b));
                // a new backend gets a gate of its own (leaving the arm reset
                // it already; this holds whatever else makes one)
                self.reset_gate();
                // calibrated: an earlier "left uncalibrated" is over
                self.notice = None;
                self.left_uncalibrated = false;
            }
            Err((e, bus)) => self.uncalibrated(*bus, format!("{LEFT_UNCALIBRATED} ({e})")),
        }
    }

    /// The hardware doctor on the session's own bus, against its calibration if
    /// it has one.
    pub(crate) fn doctor(&mut self) -> Vec<HwFindingDto> {
        let r = match self.link() {
            Link::Arm(b) => {
                let cal = *b.calibration();
                diagnose(b.bus_mut(), Some(&cal))
            }
            Link::Uncalibrated(bus) | Link::Calibrating { bus, .. } => diagnose(bus, None),
        };
        match r {
            Ok(r) => findings_dto(r),
            Err(e) => vec![crate::hw::finding_h001(e.to_string())],
        }
    }

    /// The session is ending: a calibration under way is undone. Says so if the
    /// arm is left uncalibrated.
    pub(crate) fn close(&mut self) -> Option<String> {
        // a latch not cleared is kept for the next connect, whatever the end
        self.keep_latch();
        // (it stays loaded, and the next session is told of it)
        self.policy_let_go();
        if matches!(self.link, Some(Link::Calibrating { .. })) {
            self.abort_calibration();
        }
        // the arm is left as it is: under torque on, held where it is (no
        // goal left ahead of it, jogged or lagging), and the servos at their
        // top speed again: a cap left in them would slow whatever drives them
        // next (LeRobot never writes it)
        if let Some(Link::Arm(b)) = self.link.as_mut() {
            self.end_hold_failed = !uncap(b);
        }
        // also when it happened earlier (a cancel, a Stop): the notice said it
        // then, the end says it again
        self.left_uncalibrated.then(|| {
            self.notice
                .clone()
                .unwrap_or_else(|| LEFT_UNCALIBRATED.to_string())
        })
    }
}

/// The servos' top speed back, once each holding one's goal is where it is: a
/// goal left ahead of a joint (a jog's, or one it lags) would be run to at full
/// speed. A hold that fails leaves the cap in.
/// Whether the hold went through.
fn uncap(b: &mut FeetechBackend) -> bool {
    let held = b.disable().is_ok();
    if held {
        let _ = b.release_speed_cap();
    }
    held
}

fn load(path: &Path) -> Result<So101Calibration, String> {
    caliper::hal::Calibration::load(path)
        .and_then(|c| So101Calibration::new(&c))
        .map_err(|e| format!("the calibration file {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use caliper::hal::calibrate_virtual;

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("caliper-hw-link-{tag}-{nanos}"))
    }

    /// A calibrated virtual arm's link, as a session holds it.
    fn arm_link(dir: Option<PathBuf>) -> (VirtualArm, So101Calibration, LinkState) {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let l = LinkState::new(Link::Arm(b), Some(arm.clone()), None, dir);
        (arm, cal, l)
    }

    /// The session thread's work for `secs`: the arm stepped every 10 ms and
    /// read, the recording or check sampled every 50 ms.
    fn run_for(l: &mut LinkState, secs: f64) {
        for k in 0..(secs / 0.01) as usize {
            l.step(0.01).unwrap();
            l.read().unwrap();
            if k % 5 == 0 {
                l.sample();
            }
        }
    }

    fn ok(l: &mut LinkState, req: HwRequest) {
        if let Err(e) = l.serve(req.clone(), false) {
            panic!("{req:?}: {e}");
        }
    }

    fn refused(l: &mut LinkState, req: HwRequest) -> String {
        l.serve(req, false).unwrap_err()
    }

    /// Every joint with stops taken to `to` by hand, and there.
    fn hand_all(l: &mut LinkState, to: HandTo) {
        for slot in (0..6).filter(|&s| s != WRIST_ROLL) {
            ok(l, HwRequest::Hand { slot, to });
        }
        run_for(l, 2.5);
    }

    fn holds(arm: &VirtualArm, cal: &So101Calibration) -> bool {
        let mut bus = FeetechBus::virtual_so101(arm);
        cal.differences(&mut bus).unwrap().is_empty()
    }

    /// A calibration no motor of `arm_link`'s arm holds: its pan's stops are
    /// elsewhere.
    fn another_calibration() -> So101Calibration {
        let other = VirtualArm::so101();
        other.set_stops(0, -90.0, 90.0);
        calibrate_virtual(&other).unwrap()
    }

    /// The calibration the link's arm is connected with.
    fn held(l: &LinkState) -> So101Calibration {
        match &l.link {
            Some(Link::Arm(b)) => *b.calibration(),
            _ => panic!("not an arm: {}", l.link_name()),
        }
    }

    fn limp(arm: &VirtualArm) -> bool {
        (0..6).all(|i| !arm.snapshot(i).torque_on)
    }

    fn start_recording(l: &mut LinkState) {
        ok(l, HwRequest::CalibrateStart);
        hand_all(l, HandTo::Middle);
        ok(l, HwRequest::CalibrateMiddle);
    }

    // ===== jogging =====

    fn so101_limits() -> Vec<Option<(f64, f64)>> {
        static LIMITS: std::sync::OnceLock<Vec<Option<(f64, f64)>>> = std::sync::OnceLock::new();
        LIMITS
            .get_or_init(|| {
                let p = PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../../oracle/fixtures/robots/so101.urdf"
                ));
                caliper::model::Model::from_urdf(&p)
                    .expect("the SO-101 loads")
                    .limits
            })
            .clone()
    }

    // A hold left on the arm is taken over on its own port with its own
    // calibration only; the next connect uses the memory up either way.
    #[test]
    fn a_hold_left_is_taken_over_on_its_port_and_calibration_only() {
        let (arm, cal, l) = arm_link(None);
        let memo: HoldMemo = Default::default();
        let mut l = l.taking_over_hold(memo.clone(), "COM3");
        // limp: nothing to leave
        l.leave_hold();
        assert!(memo.lock().unwrap().is_none());
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert!(l.keeps_hold());
        // stopped: the next session clears it first, so leaves nothing
        ok(&mut l, HwRequest::Stop);
        l.leave_hold();
        assert!(memo.lock().unwrap().is_none());
        ok(&mut l, HwRequest::ClearStop);
        l.leave_hold();
        let left = memo.lock().unwrap().clone().unwrap();
        drop(l);
        let next = |port: &str, left: LeftHeld| {
            *memo.lock().unwrap() = Some(left);
            let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
            let l = LinkState::new(Link::Arm(b), Some(arm.clone()), None, None)
                .taking_over_hold(memo.clone(), port);
            assert!(memo.lock().unwrap().is_none(), "used up");
            l.keeps_hold()
        };
        assert!(!next("COM4", left.clone()), "another port");
        let other = VirtualArm::so101();
        other.set_stops(0, -60.0, 60.0);
        let other = calibrate_virtual(&other).unwrap();
        assert!(other != cal);
        assert!(
            !next(
                "COM3",
                LeftHeld {
                    cal: other,
                    ..left.clone()
                }
            ),
            "another calibration"
        );
        assert!(next("COM3", left));
    }

    // An alarm of any kind (here the supply's) at the session's end leaves no
    // hold; one at the reconnect refuses the take-over, also once it clears.
    #[test]
    fn an_alarm_leaves_no_hold_and_refuses_the_take_over() {
        let (arm, cal, l) = arm_link(None);
        let memo: HoldMemo = Default::default();
        let mut l = l.taking_over_hold(memo.clone(), "COM3");
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        l.leave_hold();
        let left = memo.lock().unwrap().clone().unwrap();
        arm.set_voltage(2, 4.0);
        tick(&mut l, 1);
        l.leave_hold();
        assert!(memo.lock().unwrap().is_none(), "an alarm at the end");
        drop(l);
        *memo.lock().unwrap() = Some(left);
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut l = LinkState::new(Link::Arm(b), Some(arm.clone()), None, None)
            .taking_over_hold(memo.clone(), "COM3");
        arm.set_voltage(2, 7.4);
        tick(&mut l, 1);
        assert!(!l.keeps_hold(), "an alarm at the reconnect");
    }

    // Torque on promised to keep the hold: refused with nothing done when it
    // is not kept (limp, or an alarm), taken over when it is.
    #[test]
    fn torque_keep_takes_the_hold_over_or_does_nothing() {
        let (arm, _, mut l) = arm_link(None);
        let offs = || torque_offs(&arm);
        // limp: refused, and still limp
        let e = refused(&mut l, HwRequest::TorqueKeep);
        assert!(e.contains("the hold was not kept"), "{e}");
        assert!(!arm.snapshot(0).torque_on);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        ok(&mut l, HwRequest::Stop);
        ok(&mut l, HwRequest::ClearStop);
        tick(&mut l, 1);
        let o = offs();
        ok(&mut l, HwRequest::TorqueKeep);
        assert!(l.is_enabled());
        assert_eq!(offs(), o, "kept on");
        // an alarm of any kind (here the supply's): refused, nothing written
        // (no torque cycle)
        ok(&mut l, HwRequest::Stop);
        ok(&mut l, HwRequest::ClearStop);
        arm.set_voltage(2, 4.0);
        tick(&mut l, 1);
        assert!(!l.keeps_hold());
        let o = offs();
        let e = refused(&mut l, HwRequest::TorqueKeep);
        assert!(e.contains("the hold was not kept"), "{e}");
        assert_eq!(offs(), o, "no cycle");
    }

    // The hold at the session's end failed (a servo silent then): no hold is
    // left, even once the bus answers again.
    #[test]
    fn a_failed_end_hold_leaves_no_hold() {
        let (arm, _, l) = arm_link(None);
        let memo: HoldMemo = Default::default();
        let mut l = l.taking_over_hold(memo.clone(), "COM3");
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        arm.set_mute(2, true);
        l.close();
        arm.set_mute(2, false);
        l.leave_hold();
        assert!(memo.lock().unwrap().is_none());
    }

    // A hold owed (a Torque on that failed part-way, retried) leaves no hold,
    // even once the bus answers again.
    #[test]
    fn a_hold_owed_leaves_no_hold() {
        let (arm, _, l) = arm_link(None);
        let memo: HoldMemo = Default::default();
        let mut l = l.taking_over_hold(memo.clone(), "COM3");
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        arm.set_mute(2, true);
        assert!(l.serve(HwRequest::TorqueOn, true).is_err());
        arm.set_mute(2, false);
        l.leave_hold();
        assert!(memo.lock().unwrap().is_none());
    }

    // A jog latched (a joint that could not follow) leaves no hold: the next
    // session goes through the full cycle, as a clear here would have.
    #[test]
    fn a_latched_jog_leaves_no_hold() {
        let (arm, l) = jog_link();
        let memo: HoldMemo = Default::default();
        let mut l = l.taking_over_hold(memo.clone(), "COM3");
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        assert!(l.jog().unwrap().latched.is_some());
        l.leave_hold();
        assert!(memo.lock().unwrap().is_none());
    }

    /// A calibrated virtual arm under the session's torque on, read once (its
    /// jog made).
    fn jog_link() -> (VirtualArm, LinkState) {
        let (arm, _, mut l) = arm_link(None);
        l.set_model_limits(so101_limits());
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert!(l.jog().is_some(), "{:?}", l.gate_error);
        (arm, l)
    }

    /// `n` loops of the session thread: the arm stepped 10 ms, read, the jog's tick.
    fn tick(l: &mut LinkState, n: usize) {
        for _ in 0..n {
            l.step(0.01).unwrap();
            let q = l.read().unwrap().q.unwrap();
            l.jog_tick(0.01, &q, true);
        }
    }

    fn press(l: &mut LinkState, hold: u64, joint: usize, dir: i8) -> Reply {
        l.serve(HwRequest::Jog { hold, joint, dir }, true)
    }

    /// Hold `hold` for `secs`, pressed again every 0.1 s as the UI does; the
    /// first refusal ends it.
    fn hold_for(l: &mut LinkState, hold: u64, joint: usize, dir: i8, secs: f64) -> Reply {
        for k in 0..(secs / 0.01).round() as usize {
            if k % 10 == 0 {
                press(l, hold, joint, dir)?;
            }
            tick(l, 1);
        }
        Ok(Vec::new())
    }

    fn deg(arm: &VirtualArm) -> [f64; 6] {
        std::array::from_fn(|i| arm.joint_deg(i))
    }

    fn goal_speeds(arm: &VirtualArm) -> Vec<i64> {
        FeetechBus::virtual_so101(arm)
            .sync_read_register("goal_speed")
            .unwrap()
    }

    fn assert_still(before: [f64; 6], after: [f64; 6], but: Option<usize>, tol: f64) {
        for i in (0..6).filter(|&i| Some(i) != but) {
            assert!(
                (after[i] - before[i]).abs() < tol,
                "joint {i}: {before:?} -> {after:?}"
            );
        }
    }

    // Held, a joint turns at the jog speed and no other joint moves; let go,
    // it stops at once (within the servo's lag), and the hold stays over.
    #[test]
    fn a_held_jog_moves_at_the_speed_and_stops_when_let_go() {
        let (arm, mut l) = jog_link();
        let d0 = deg(&arm);
        hold_for(&mut l, 1, 0, 1, 1.0).unwrap();
        assert_eq!(l.jog().unwrap().joint, Some(0));
        let d1 = deg(&arm);
        let moved = d1[0] - d0[0];
        assert!((25.0..31.0).contains(&moved), "{moved}°");
        assert_still(d0, d1, Some(0), 0.3);
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        assert_eq!(l.jog().unwrap().joint, None);
        tick(&mut l, 100);
        let coasted = deg(&arm)[0] - d1[0];
        assert!((0.0..1.5).contains(&coasted), "{coasted}°");
        assert_eq!(press(&mut l, 1, 0, 1).unwrap_err(), HOLD_OVER);
        // and the other way
        let d2 = deg(&arm);
        hold_for(&mut l, 2, 0, -1, 0.5).unwrap();
        assert!(deg(&arm)[0] < d2[0] - 10.0);
    }

    // ===== a policy =====

    use crate::hw::Tap;
    use crate::pilot::{Asker, Brain, Terms};
    use caliper_policy::host::{Chunk, Moment};
    use std::sync::{Arc, Mutex};

    /// A stand-in for a policy: what it answers to a state, and the states it was asked at;
    /// an empty one where it was told to forget the last hold.
    struct StandIn<F> {
        answer: F,
        asked: Arc<Mutex<Vec<Vec<f64>>>>,
    }

    impl<F: FnMut(&[f64]) -> Result<Vec<[f64; 6]>, String> + Send> Brain for StandIn<F> {
        fn ask(
            &mut self,
            moments: &[Moment],
            _: &str,
            _: &std::sync::atomic::AtomicBool,
        ) -> Result<Chunk, String> {
            let state = &moments[moments.len() - 1].state;
            let all: Vec<f64> = moments.iter().flat_map(|m| m.state.clone()).collect();
            self.asked.lock().unwrap().push(all);
            Ok(Chunk {
                actions: (self.answer)(state)?.iter().map(|a| a.to_vec()).collect(),
                policy_ms: 1.0,
                total_ms: 1.0,
            })
        }

        fn reset(&mut self) -> Result<(), String> {
            self.asked.lock().unwrap().push(Vec::new());
            Ok(())
        }
    }

    type Asked = Arc<Mutex<Vec<Vec<f64>>>>;

    /// An arm under torque with a policy loaded that answers with `answer`: 30 actions a
    /// second, in degrees, down to 1 cm below the surface.
    fn policy_link(
        answer: impl FnMut(&[f64]) -> Result<Vec<[f64; 6]>, String> + Send + 'static,
    ) -> (VirtualArm, LinkState, Asker, Asked) {
        let (arm, mut l) = jog_link();
        let asked = Asked::default();
        let brain = StandIn {
            answer,
            asked: asked.clone(),
        };
        let (asker, feed) = Asker::new(Box::new(brain), 0.0);
        feed.set_terms(policy_terms()).unwrap();
        let feed = Some(crate::hw::Driver(feed));
        ok(&mut l, HwRequest::Policy { feed });
        (arm, l, asker, asked)
    }

    fn policy_terms() -> Terms {
        let model = crate::hw::tests::so101();
        Terms {
            body: caliper::hal::NormMode::Degrees,
            fps: 30.0,
            steps: usize::MAX,
            back: 0,
            task: "pick".into(),
            who: serde_json::json!({ "by": "policy", "fingerprint": "ab12" }),
            looks: Vec::new(),
            // (of the pan alone it is known)
            seen: vec![(-180.0, 40.0)],
            spread: vec![20.0; 6],
            rules: crate::ArmRules::with(&model, -0.01, "policy").unwrap(),
        }
    }

    fn run_policy(l: &mut LinkState, hold: u64) -> Reply {
        let speed_deg = 120.0;
        l.serve(HwRequest::RunPolicy { hold, speed_deg }, true)
    }

    /// Hold Run for `secs`, the policy answering at once.
    fn policy_for(l: &mut LinkState, asker: &mut Asker, hold: u64, secs: f64) -> Reply {
        for k in 0..(secs / 0.01).round() as usize {
            tick(l, 1);
            if k % 10 == 0 {
                run_policy(l, hold)?;
            }
            asker.turn();
        }
        Ok(Vec::new())
    }

    fn policy_dto(l: &LinkState) -> PolicyDto {
        l.policy().expect("a policy")
    }

    /// 31 actions from `from`, the pan turning `v` °/s.
    fn pans(from: &[f64], v: f64) -> Vec<[f64; 6]> {
        let at = |k: f64| {
            let mut a: [f64; 6] = from.try_into().unwrap();
            a[0] += v * k / 30.0;
            a
        };
        (0..=30).map(|k| at(f64::from(k))).collect()
    }

    // It is asked at the state LeRobot would read, and the arm goes where it says at the
    // rate it says; let go of Run, the arm stops.
    #[test]
    fn the_arm_does_what_the_policy_says() {
        let (arm, mut l, mut asker, asked) = policy_link(|s| Ok(pans(s, 40.0)));
        assert!(!policy_dto(&l).running);
        let (start, before) = (units(&mut l), deg(&arm));
        policy_for(&mut l, &mut asker, 1, 2.0).unwrap();
        let first = asked.lock().unwrap()[1].clone();
        for (a, b) in first.iter().zip(start) {
            assert!((a - b).abs() < 0.2, "{first:?} {start:?}");
        }
        let gone = deg(&arm)[0] - before[0];
        // (each look is behind the goal by the servo's lag, and is where it goes on from)
        assert!((55.0..80.5).contains(&gone), "{gone}");
        let p = policy_dto(&l);
        assert!(p.running && !p.thinking && p.blocked.is_none(), "{p:?}");
        let other = policy_terms();
        let e = l.policy.as_ref().unwrap().set_terms(other).unwrap_err();
        assert_eq!(e, "let go of Run first");
        let r = p.report.unwrap();
        assert!((2..=4).contains(&r.answers));
        // from 2° past what it knows on
        let past = (units(&mut l)[0] - 42.0) / 40.0;
        assert!(
            past > 0.2 && (r.outside[0] - past).abs() < 0.1,
            "{past} {r:?}"
        );
        assert_eq!(r.outside[1..], [0.0; 5]);
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 30);
        let stood = deg(&arm)[0];
        tick(&mut l, 30);
        assert!((deg(&arm)[0] - stood).abs() < 0.1);
        let p = policy_dto(&l);
        assert!(!p.running && p.ended.is_none(), "{p:?}");
        assert!((1.8..2.0).contains(&p.report.unwrap().time));
        // its hold is over: a late press starts nothing
        assert_eq!(run_policy(&mut l, 1), Err(HOLD_OVER.into()));
        // what a policy keeps from one answer to the next is not for another hold
        policy_for(&mut l, &mut asker, 2, 0.5).unwrap();
        let asked = asked.lock().unwrap();
        let forgot: Vec<_> = (0..asked.len()).filter(|&n| asked[n].is_empty()).collect();
        assert_eq!(forgot, [0, 1 + r.answers as usize], "{asked:?}");
    }

    // One that looks back is shown where the arm was an action before as well, and what it
    // answers counts from the later look. The arm and the policy each go at their own time.
    #[test]
    fn a_policy_that_looks_back_sees_two_moments() {
        let (arm, mut l) = jog_link();
        let asked = Asked::default();
        let brain = StandIn {
            answer: |s: &[f64]| Ok(pans(s, 40.0)),
            asked: asked.clone(),
        };
        let (_pilot, feed) = crate::pilot::Pilot::start(Box::new(brain), 0.0).unwrap();
        let mut terms = policy_terms();
        terms.back = 1;
        terms.steps = 5; // (a look every sixth of a second)
        feed.set_terms(terms).unwrap();
        let feed = Some(crate::hw::Driver(feed));
        ok(&mut l, HwRequest::Policy { feed });
        let (before, begun) = (deg(&arm)[0], std::time::Instant::now());
        let mut hold = 1;
        for k in 1..=200 {
            tick(&mut l, 1);
            // (a machine that stops for long loses the hold, and it is pressed again)
            if k % 10 == 1 && run_policy(&mut l, hold) == Err(HOLD_OVER.into()) {
                hold += 1;
                run_policy(&mut l, hold).unwrap();
            }
            let next = std::time::Duration::from_millis(10 * k);
            std::thread::sleep(next.saturating_sub(begun.elapsed()));
        }
        let gone = deg(&arm)[0] - before;
        let asked = asked.lock().unwrap();
        let apart: Vec<f64> = (asked.iter().filter(|a| !a.is_empty()))
            .map(|a| a[6] - a[0])
            .collect();
        assert!(
            asked.iter().all(|a| [0, 12].contains(&a.len())),
            "{asked:?}"
        );
        assert!(apart.len() >= 6 && apart[0].abs() < 0.2, "{apart:?}");
        // 40 °/s for a thirtieth of a second: without a wait it is nothing. (On a busy machine
        // the looks come later, or the arm stood: not every one is as it should be.)
        assert!(
            apart[1..].iter().any(|a| (0.6..2.0).contains(a)),
            "{apart:?}"
        );
        assert!((20.0..82.0).contains(&gone), "{gone}");
    }

    // A policy that has collapsed to one pose says nothing wrong, and the arm stands. That
    // is told apart from one that works by how far the arm goes, once it was watched.
    #[test]
    fn a_policy_that_only_stands_is_told_of() {
        let still = |sway: f64, secs: f64| {
            let mut sway = sway;
            let (_, mut l, mut asker, _) = policy_link(move |s| {
                sway = -sway;
                Ok(pans(s, sway))
            });
            policy_for(&mut l, &mut asker, 1, secs).unwrap();
            let r = policy_dto(&l).report.unwrap();
            // and it is in the last hold's report
            ok(&mut l, HwRequest::JogRelease { hold: 1 });
            assert_eq!(policy_dto(&l).report.unwrap().still, r.still);
            r.still
        };
        assert!(still(3.0, 11.0));
        assert!(!still(3.0, 9.0), "too soon to say");
        assert!(!still(25.0, 11.0));
    }

    // It asks for more than a joint's soft limit, far below the surface: the arm goes to
    // the limit, and what is beyond is nobody's reason to stop.
    #[test]
    fn a_policy_past_a_soft_limit_is_held_at_it() {
        let (arm, mut l, mut asker, _) = policy_link(|s| {
            let mut a: [f64; 6] = s.try_into().unwrap();
            a[1] = 95.0;
            Ok(vec![a; 31])
        });
        let end = deg(&arm)[1] + 10.0;
        let mut limits = so101_limits();
        limits[1] = limits[1].map(|(lo, _)| (lo, end.to_radians() + JOG_MARGIN_DEG.to_radians()));
        ok(&mut l, HwRequest::TorqueOff);
        l.set_model_limits(limits);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        policy_for(&mut l, &mut asker, 1, 4.0).unwrap();
        let (p, at) = (policy_dto(&l), deg(&arm)[1]);
        assert!((at - end).abs() < 0.5, "{at}, not {end}");
        let r = p.report.unwrap();
        assert!(p.blocked.is_none() && r.blocked == 0.0, "{:?}", p.blocked);
        assert!(r.held_back[1] > 1.0 && r.held_back[0] == 0.0, "{r:?}");
    }

    // An answer that comes after its hold was let go of and Run held anew was asked from
    // where the arm was then.
    #[test]
    fn an_answer_for_the_last_hold_is_not_played_in_the_next() {
        let feed = Arc::new(Mutex::new(None::<crate::pilot::PolicyFeed>));
        let (held, mut late) = (feed.clone(), true);
        let (_, mut l, mut asker, asked) = policy_link(move |s| {
            if std::mem::take(&mut late) {
                let feed = held.lock().unwrap();
                feed.as_ref().unwrap().end();
                feed.as_ref().unwrap().begin().unwrap();
            }
            Ok(pans(s, 40.0))
        });
        *feed.lock().unwrap() = l.policy.clone();
        tick(&mut l, 1);
        run_policy(&mut l, 1).unwrap();
        tick(&mut l, 1);
        asker.turn();
        assert_eq!(asked.lock().unwrap().len(), 2, "told to forget, and asked");
        let p = policy_dto(&l);
        assert!(p.run == 2 && p.thinking, "{p:?}");
        asker.turn();
        assert_eq!(policy_dto(&l).report.unwrap().answers, 1);
    }

    // The first answer starts 40° away: at the jog speed there, whatever it plays at. That
    // it was never where the arm comes from is no news.
    #[test]
    fn it_goes_slowly_to_where_the_policy_starts() {
        let (arm, mut l, mut asker, _) = policy_link(|s| {
            let mut a: [f64; 6] = s.try_into().unwrap();
            a[0] = 20.0;
            Ok(vec![a; 31])
        });
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 30);
        let before = deg(&arm)[0];
        assert!(units(&mut l)[0] > 55.0, "outside what it knows: {before}");
        policy_for(&mut l, &mut asker, 2, 0.5).unwrap();
        assert!(policy_dto(&l).approaching);
        let gone = before - deg(&arm)[0];
        assert!((12.0..15.1).contains(&gone), "at 30°/s: {gone}");
        policy_for(&mut l, &mut asker, 2, 1.5).unwrap();
        assert!((units(&mut l)[0] - 20.0).abs() < 0.5);
        let p = policy_dto(&l);
        assert!(!p.approaching);
        assert_eq!(p.report.unwrap().outside, [0.0; 6]);
    }

    // It folds the arm into the surface: up to where that is clear and no further, and
    // the reason stays to be read while Run is held.
    #[test]
    fn the_arm_stops_before_a_pose_that_is_not_clear() {
        let (_, mut l, mut asker, asked) = policy_link(|s| {
            let at = |k: f64| {
                let mut a: [f64; 6] = s.try_into().unwrap();
                a[1] += 2.0 * k;
                a
            };
            Ok((0..=45).map(|k| at(f64::from(k))).collect())
        });
        policy_for(&mut l, &mut asker, 1, 6.0).unwrap();
        let p = policy_dto(&l);
        let why = p.blocked.clone().unwrap_or_default();
        assert!(why.contains("the policy takes"), "{p:?}");
        assert!(
            p.running && p.report.clone().unwrap().blocked > 1.0,
            "{p:?}"
        );
        let stood = units(&mut l);
        assert!(stood[1] > 20.0, "it went as far as it could: {stood:?}");
        // it goes on asking
        let n = asked.lock().unwrap().len();
        policy_for(&mut l, &mut asker, 1, 0.5).unwrap();
        assert!(asked.lock().unwrap().len() > n);
        assert!((units(&mut l)[1] - stood[1]).abs() < 1.0);
    }

    // Stopped at the surface it can lift off again, whatever its answers take: where it was
    // stopped is a pose that was cleared.
    #[test]
    fn a_policy_stopped_at_the_surface_can_lift_off() {
        for ms in [6, 16] {
            let down = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let goes = down.clone();
            let (_, mut l, mut asker, _) = policy_link(move |s| {
                std::thread::sleep(std::time::Duration::from_millis(ms));
                let by = if goes.load(std::sync::atomic::Ordering::Relaxed) {
                    2.0
                } else {
                    -2.0
                };
                let at = |k: f64| {
                    let mut a: [f64; 6] = s.try_into().unwrap();
                    a[1] += by * k;
                    a
                };
                Ok((0..=20).map(|k| at(f64::from(k))).collect())
            });
            // (as long as it takes: the rest of the answer before is played first)
            let until = |l: &mut LinkState,
                         asker: &mut Asker,
                         hold,
                         done: &dyn Fn(f64, &PolicyDto) -> bool| {
                for _ in 0..60 {
                    policy_for(l, asker, hold, 0.1).unwrap();
                    let (at, p) = (units(l)[1], policy_dto(l));
                    if done(at, &p) {
                        return at;
                    }
                }
                panic!("{ms} ms, hold {hold}: {} {:?}", units(l)[1], policy_dto(l));
            };
            for (hold, let_go) in [(1, false), (2, true)] {
                down.store(true, std::sync::atomic::Ordering::Relaxed);
                let low = until(&mut l, &mut asker, hold, &|_, p| {
                    let why = p.blocked.as_deref().unwrap_or_default();
                    why.contains("the policy takes")
                });
                down.store(false, std::sync::atomic::Ordering::Relaxed);
                if let_go {
                    ok(&mut l, HwRequest::JogRelease { hold });
                    tick(&mut l, 20);
                }
                until(&mut l, &mut asker, hold + u64::from(let_go), &|at, _| {
                    at < low - 10.0
                });
            }
        }
    }

    #[test]
    fn a_policy_that_fails_ends_the_hold_and_says_why() {
        let (_, mut l, mut asker, _) = policy_link(|_| Err("cuda ran out of memory".into()));
        let e = policy_for(&mut l, &mut asker, 1, 1.0).unwrap_err();
        assert_eq!(e, HOLD_OVER);
        let p = policy_dto(&l);
        assert!(!p.running);
        assert_eq!(p.ended.unwrap(), "policy: cuda ran out of memory");
        assert!(l.leader().is_none());
    }

    // Answers that would throw the arm: too few numbers, or not numbers.
    #[test]
    fn an_answer_that_is_no_pose_ends_the_hold() {
        let (_, mut l, mut asker, _) = policy_link(|s| {
            let mut a: [f64; 6] = s.try_into().unwrap();
            a[2] = f64::NAN;
            Ok(vec![a; 5])
        });
        let before = units(&mut l);
        let _ = policy_for(&mut l, &mut asker, 1, 0.5);
        assert!(policy_dto(&l).ended.unwrap().contains("not a number"));
        assert!((units(&mut l)[2] - before[2]).abs() < 0.2);
    }

    // Follow, pressed while the policy runs: the leader has the arm, and the policy's Run
    // is over.
    #[test]
    fn a_leader_takes_over_from_the_policy() {
        let (_, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 40.0)));
        let feed = LeaderFeed::by_hand();
        let lead = Some(crate::hw::Lead(feed.clone()));
        ok(&mut l, HwRequest::Leader { feed: lead });
        policy_for(&mut l, &mut asker, 1, 0.5).unwrap();
        let here = units(&mut l);
        for k in 0..100 {
            feed.put(heard(), leads(here));
            if k % 10 == 0 {
                follow(&mut l, 2).unwrap();
            }
            tick(&mut l, 1);
            asker.turn();
        }
        assert!(follow_dto(&l).matched);
        assert!((units(&mut l)[0] - here[0]).abs() < 1.0);
        let p = policy_dto(&l);
        assert!(!p.running && p.ended.is_none(), "{p:?}");
        assert_eq!(run_policy(&mut l, 1), Err(HOLD_OVER.into()));
        assert!(
            follow_dto(&l).matched,
            "a late press of Run changes nothing"
        );
        let late = policy_dto(&l);
        assert!(!late.running && late.run == p.run, "{late:?}");
        assert_eq!(late.report.unwrap().answers, p.report.unwrap().answers);
    }

    // What is recorded of a policy that a person takes over from says whose each row is.
    #[test]
    fn a_take_says_where_the_leader_took_over() {
        let root = std::env::temp_dir().join(format!("caliper-took-over-{}", std::process::id()));
        let recorder = caliper_record::Recorder::open(caliper_record::Config {
            root: root.join("set"),
            fps: 30,
            robot_type: "arm".into(),
            joints: (0..6).map(|i| format!("j{i}")).collect(),
            cameras: Vec::new(),
            same: serde_json::json!({}),
            notes: serde_json::json!({}),
            limits: Default::default(),
        })
        .unwrap();
        let (_, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 20.0)));
        let feed = LeaderFeed::by_hand();
        let lead = Some(crate::hw::Lead(feed.clone()));
        ok(&mut l, HwRequest::Leader { feed: lead });
        let Link::Arm(b) = l.link() else {
            unreachable!()
        };
        let tap = Some(Tap(recorder.arm(), crate::rec::calibration_of(b).unwrap()));
        ok(&mut l, HwRequest::Record { tap });
        // (the recorder's clock is the real one)
        let mut hold = |l: &mut LinkState, who: u64, leader: bool| {
            let here = units(l);
            for k in 0..60 {
                feed.put(heard(), leads(here));
                tick(l, 1);
                if k % 10 == 0 {
                    let pressed = if leader {
                        follow(l, who)
                    } else {
                        run_policy(l, who)
                    };
                    pressed.unwrap();
                }
                asker.turn();
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
        };
        // (refused while a machine that is busy with something else has let the arm be silent)
        let id = (0..20).find_map(|_| {
            hold(&mut l, 1, false);
            recorder.start("pick").ok()
        });
        let id = id.expect("a take begins");
        let began = std::time::Instant::now();
        hold(&mut l, 1, false);
        let took = began.elapsed().as_secs_f64();
        hold(&mut l, 2, true);
        recorder.stop().unwrap();
        recorder.keep(id, true).unwrap();
        recorder.close().unwrap();
        let said = caliper_record::drivers::read(&root.join("set")).unwrap();
        let said: Vec<_> = said[0].drivers.iter().collect();
        assert_eq!(said.len(), 2, "{said:?}");
        assert_eq!(
            (said[0].row, &said[0].driver["fingerprint"]),
            (0, &"ab12".into())
        );
        assert_eq!(said[1].driver, serde_json::json!({ "by": "leader" }));
        // (a leader's first goal comes a tick after it is pressed)
        let row = said[1].row as f64;
        assert!((row - took * 30.0).abs() < 6.0, "{took} s: {said:?}");
        std::fs::remove_dir_all(root).unwrap();
    }

    // The arm stands with the leader's last goal when the next take begins, and nobody drives
    // it until the policy has thought: those rows are no person's correction.
    #[test]
    fn a_take_begins_with_nobody_driving() {
        let root = std::env::temp_dir().join(format!("caliper-nobody-{}", std::process::id()));
        let recorder = caliper_record::Recorder::open(caliper_record::Config {
            root: root.join("set"),
            fps: 30,
            robot_type: "arm".into(),
            joints: (0..6).map(|i| format!("j{i}")).collect(),
            cameras: Vec::new(),
            same: serde_json::json!({}),
            notes: serde_json::json!({}),
            limits: Default::default(),
        })
        .unwrap();
        let (_, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 20.0)));
        let feed = LeaderFeed::by_hand();
        let lead = Some(crate::hw::Lead(feed.clone()));
        ok(&mut l, HwRequest::Leader { feed: lead });
        let Link::Arm(b) = l.link() else {
            unreachable!()
        };
        let tap = Some(Tap(recorder.arm(), crate::rec::calibration_of(b).unwrap()));
        ok(&mut l, HwRequest::Record { tap });
        // (the recorder's clock is the real one)
        let on = |l: &mut LinkState| {
            tick(l, 1);
            std::thread::sleep(std::time::Duration::from_millis(8));
        };
        let here = units(&mut l);
        for k in 0..30 {
            feed.put(heard(), leads(here));
            if k % 10 == 0 {
                follow(&mut l, 1).unwrap();
            }
            on(&mut l);
        }
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        // (refused while a machine that is busy with something else has let the arm be silent)
        let id = (0..20).find_map(|_| {
            (0..5).for_each(|_| on(&mut l));
            recorder.start("pick").ok()
        });
        let id = id.expect("a take begins");
        for k in 0..80 {
            tick(&mut l, 1);
            // (right after the arm is read: a machine may stop between any two)
            if k % 10 == 0 {
                run_policy(&mut l, 2).unwrap();
            }
            if k > 40 {
                asker.turn(); // it has thought
            }
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
        recorder.stop().unwrap();
        recorder.keep(id, true).unwrap();
        recorder.close().unwrap();
        let said = caliper_record::drivers::read(&root.join("set")).unwrap();
        let by = said[0].drivers.iter().map(|d| d.driver["by"].as_str());
        assert_eq!(by.collect::<Vec<_>>(), [None, Some("policy")], "{said:?}");
        std::fs::remove_dir_all(root).unwrap();
    }

    // The policy stays loaded when its arm goes, or is calibrated anew: it can be told how to
    // run at the next one, whatever was held when the session ended.
    #[test]
    fn a_policy_is_let_go_of_with_its_session() {
        for calibrates in [false, true] {
            let (_, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 20.0)));
            let feed = l.policy.clone().unwrap();
            policy_for(&mut l, &mut asker, 1, 0.3).unwrap();
            assert!(feed.set_terms(policy_terms()).is_err());
            if calibrates {
                ok(&mut l, HwRequest::TorqueOff);
                ok(&mut l, HwRequest::CalibrateStart);
            } else {
                l.close();
            }
            feed.set_terms(policy_terms()).unwrap();
            let p = feed.dto(None);
            assert!(!p.running && p.report.unwrap().time > 0.1);
        }
    }

    // Refused for another button that is held, it has not run: that is no try, and the last
    // hold's report stays.
    #[test]
    fn a_refused_run_is_none() {
        let (_, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 20.0)));
        policy_for(&mut l, &mut asker, 1, 0.5).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 1);
        let before = policy_dto(&l);
        let (hold, joint, dir) = (2, 0, 1);
        l.serve(HwRequest::Jog { hold, joint, dir }, true).unwrap();
        let why = run_policy(&mut l, 3).unwrap_err();
        assert!(why.contains("let go of the arm's buttons first"), "{why}");
        assert_eq!(policy_dto(&l), before);
        assert_eq!(before.run, 1);
    }

    // Run let go of and pressed again, and the new press overtakes the release on its way: it
    // is another hold, which looks before it moves.
    #[test]
    fn a_new_hold_begins_anew_before_the_last_is_let_go_of() {
        let (_, mut l, mut asker, asked) = policy_link(|s| Ok(pans(s, 20.0)));
        policy_for(&mut l, &mut asker, 1, 0.5).unwrap();
        assert_eq!(policy_dto(&l).run, 1);
        run_policy(&mut l, 2).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        let p = policy_dto(&l);
        assert!(p.running && p.thinking && p.run == 2, "{p:?}");
        let so_far = asked.lock().unwrap().len();
        policy_for(&mut l, &mut asker, 2, 0.5).unwrap();
        assert!(asked.lock().unwrap().len() > so_far);
        assert_eq!(policy_dto(&l).run, 2);
    }

    // Past its soft limit a joint stays there, and the next answer begins where the arm is:
    // the other joints do not wait for a way back that nobody goes.
    #[test]
    fn a_joint_past_its_limit_does_not_hold_the_others_up() {
        let (arm, mut l, mut asker, _) = policy_link(|s| {
            let mut all = pans(s, 20.0);
            for (k, a) in all.iter_mut().enumerate() {
                a[1] += 2.0 * k as f64;
            }
            Ok(all)
        });
        let end = deg(&arm)[1] + 5.0;
        let mut limits = so101_limits();
        limits[1] = limits[1].map(|(lo, _)| (lo, end.to_radians() + JOG_MARGIN_DEG.to_radians()));
        ok(&mut l, HwRequest::TorqueOff);
        l.set_model_limits(limits);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        policy_for(&mut l, &mut asker, 1, 4.0).unwrap();
        let r = policy_dto(&l).report.unwrap();
        assert!(r.answers >= 3 && r.held_back[1] > 1.0, "{r:?}");
        assert!(r.slowed < 0.1, "{r:?}");
    }

    // Standing between two answers says nothing of what the policy does.
    #[test]
    fn a_slow_policy_is_not_said_to_stand_still() {
        for (every, still) in [(300, false), (1, true)] {
            let (_, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 0.0)));
            for k in 0..1300 {
                tick(&mut l, 1);
                if k % 10 == 0 {
                    run_policy(&mut l, 1).unwrap();
                }
                if k % every == 0 {
                    asker.turn();
                }
            }
            assert_eq!(policy_dto(&l).report.unwrap().still, still, "{every}");
        }
    }

    // A thing keeps the gripper open that the policy has closed. The way of the closed one is
    // clear to its end; the open jaw would go into the surface: the arm stops above it.
    #[test]
    fn a_jaw_held_open_by_a_thing_is_kept_off_the_surface() {
        const SHUT: f64 = 2.0;
        let way = |s: &[f64]| {
            let end = [s[0], 30.0, 30.0, -30.0, -135.0, SHUT];
            let at = |k: i32| {
                let mut a = std::array::from_fn(|j| s[j] + (end[j] - s[j]) * f64::from(k) / 120.0);
                a[5] = SHUT;
                a
            };
            (1..=120).map(at).collect::<Vec<[f64; 6]>>()
        };
        for thing in [false, true] {
            // (one answer, played to its end; then it stays there)
            let mut end = None;
            let (arm, mut l, mut asker, _) = policy_link(move |s| {
                if let Some(end) = end {
                    return Ok(vec![end; 5]);
                }
                let all = way(s);
                end = all.last().copied();
                Ok(all)
            });
            if thing {
                arm.put_in_the_way(GRIPPER, Some(arm.joint_deg(GRIPPER)));
            }
            let rules = policy_terms().rules;
            for _ in 0..80 {
                policy_for(&mut l, &mut asker, 1, 0.1).unwrap();
                let goal = l.gate.as_ref().unwrap().monitor.last().to_vec();
                rules.touches(&goal, "what was sent").unwrap();
            }
            let (at, p) = (units(&mut l), policy_dto(&l));
            assert!(p.running, "{p:?}");
            if thing {
                let why = p.blocked.unwrap_or_default();
                assert!(
                    why.contains("moving_jaw") && why.contains("surface"),
                    "{why}"
                );
                assert!(
                    at[4] < -90.0 && at[4] > -134.0,
                    "it went as far as it could: {at:?}"
                );
            } else {
                assert!(
                    p.blocked.is_none() && (at[4] + 135.0).abs() < 2.0,
                    "{at:?} {p:?}"
                );
            }
        }
    }

    // Two poses that are clear, and the straight way from one to the other is not (the jaw
    // swings through the surface): it is not sent across, however far apart two goals are.
    #[test]
    fn a_goal_is_not_sent_across_the_surface() {
        let (_, mut l, _, _) = policy_link(|s| Ok(pans(s, 0.0)));
        tick(&mut l, 1);
        run_policy(&mut l, 1).unwrap();
        let Link::Arm(b) = l.link() else {
            unreachable!()
        };
        let cal = *b.calibration();
        let turned = |roll: f64| {
            let q = cal.lerobot_to_joint_rad(&[0.0, 32.0, 30.0, -30.0, roll, 60.0]);
            q.to_vec()
        };
        let (from, over, to) = (turned(-90.0), turned(-40.0), turned(95.0));
        let rules = policy_terms().rules;
        assert!(rules.touches(&from, "").is_ok() && rules.touches(&to, "").is_ok());
        assert!(rules.touches(&over, "").is_err());
        let p = l.policy.clone().unwrap();
        assert!(p.may_go(&from, &turned(-80.0), 0.01));
        assert_eq!(policy_dto(&l).blocked, None);
        assert!(!p.may_go(&from, &to, 0.01));
        assert!(policy_dto(&l)
            .blocked
            .unwrap()
            .contains("below the surface"));
    }

    // The picture it looks at is there, and then the camera goes: the hold ends, and not
    // only when the answer that is played is over (here after 3 s).
    #[test]
    fn a_camera_that_goes_ends_the_hold() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let there = Arc::new(AtomicBool::new(true));
        let sees = |there: &Arc<AtomicBool>| {
            let there = there.clone();
            let look: crate::pilot::Look = Box::new(move || {
                let jpeg = Arc::from([0]);
                let (key, width, height) = ("front".into(), 1, 1);
                let picture = caliper_policy::host::Picture {
                    key,
                    width,
                    height,
                    jpeg,
                };
                let gone = || "its front camera: unplugged".to_string();
                there.load(Relaxed).then_some(picture).ok_or_else(gone)
            });
            let looks = vec![look];
            Terms {
                looks,
                ..policy_terms()
            }
        };
        let slow = |s: &[f64]| (0..3).flat_map(|_| pans(s, 0.0)).collect::<Vec<_>>();
        let (_, mut l, mut asker, _) = policy_link(move |s| Ok(slow(s)));
        l.policy.as_ref().unwrap().set_terms(sees(&there)).unwrap();
        policy_for(&mut l, &mut asker, 1, 0.5).unwrap();
        assert_eq!(policy_dto(&l).report.unwrap().answers, 1);
        there.store(false, Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(110));
        assert_eq!(
            policy_for(&mut l, &mut asker, 1, 0.3),
            Err(HOLD_OVER.into())
        );
        let why = "policy: its front camera: unplugged";
        assert_eq!(policy_dto(&l).ended.as_deref(), Some(why));
        assert!(!policy_dto(&l).running);

        // (said with the state in which the hold ends, not with the next one)
        there.store(true, Relaxed);
        l.policy.as_ref().unwrap().set_terms(sees(&there)).unwrap();
        policy_for(&mut l, &mut asker, 2, 0.3).unwrap();
        there.store(false, Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(110));
        asker.turn();
        assert!(policy_dto(&l).running && policy_dto(&l).ended.is_none());
        tick(&mut l, 1);
        assert!(!policy_dto(&l).running && policy_dto(&l).ended.is_some());

        // gone while it thinks: that answer is not played
        there.store(true, Relaxed);
        let goes = there.clone();
        let (_, mut l, mut asker, _) = policy_link(move |s| {
            goes.store(false, Relaxed);
            Ok(pans(s, 40.0))
        });
        l.policy.as_ref().unwrap().set_terms(sees(&there)).unwrap();
        let before = units(&mut l)[0];
        let _ = policy_for(&mut l, &mut asker, 1, 0.5);
        let p = policy_dto(&l);
        assert_eq!(p.ended.as_deref(), Some(why));
        assert_eq!(p.report.unwrap().answers, 0);
        assert!((units(&mut l)[0] - before).abs() < 0.2);
    }

    // Run, pressed while the arm still follows a leader: it does not go on to where the
    // leader was while the policy thinks.
    #[test]
    fn a_policy_that_takes_over_from_a_leader_starts_where_the_arm_is() {
        let (_, mut l, _, _) = policy_link(|s| Ok(pans(s, 40.0)));
        let feed = LeaderFeed::by_hand();
        let lead = Some(crate::hw::Lead(feed.clone()));
        ok(&mut l, HwRequest::Leader { feed: lead });
        let mut there = units(&mut l);
        there[0] += 60.0;
        for k in 0..60 {
            feed.put(heard(), leads(there));
            if k % 10 == 0 {
                follow(&mut l, 1).unwrap();
            }
            tick(&mut l, 1);
        }
        run_policy(&mut l, 2).unwrap();
        let goal = |l: &LinkState| l.gate.as_ref().unwrap().monitor.last().to_vec();
        let here = goal(&l);
        for k in 0..60 {
            if k % 10 == 0 {
                run_policy(&mut l, 2).unwrap();
            }
            tick(&mut l, 1);
        }
        assert!(policy_dto(&l).thinking);
        assert_eq!(goal(&l), here);
    }

    #[test]
    fn a_preview_moves_nothing() {
        let (arm, mut l, mut asker, _) = policy_link(|s| Ok(pans(s, 60.0)));
        tick(&mut l, 5);
        let before = deg(&arm);
        let feed = l.policy.clone().unwrap();
        let asks = std::thread::spawn(move || feed.preview(std::time::Duration::from_secs(20)));
        while !asks.is_finished() {
            tick(&mut l, 1);
            asker.turn();
            std::thread::yield_now();
        }
        let p = asks.join().unwrap().unwrap();
        assert_eq!((p.rows.len(), p.cut), (32, None));
        assert!((p.rows[31][0] - p.rows[0][0] - 60f64.to_radians()).abs() < 0.01);
        assert_eq!(deg(&arm), before);
    }

    // ===== following a leader =====

    use caliper::hal::LeaderReading;

    fn leads(units: [f64; 6]) -> LeaderReading {
        LeaderReading {
            units,
            raw: [2048; 6],
            torque_on: [false; 6],
        }
    }

    /// An arm under torque with a leader connected, the gripper half open.
    fn follow_link() -> (VirtualArm, LinkState, LeaderFeed) {
        let (arm, mut l) = jog_link();
        let feed = LeaderFeed::by_hand();
        let lead = Some(crate::hw::Lead(feed.clone()));
        ok(&mut l, HwRequest::Leader { feed: lead });
        (arm, l, feed)
    }

    fn follow(l: &mut LinkState, hold: u64) -> Reply {
        follow_at(l, hold, 120.0)
    }

    fn follow_at(l: &mut LinkState, hold: u64, speed_deg: f64) -> Reply {
        l.serve(HwRequest::Follow { hold, speed_deg }, true)
    }

    /// When a leader put by hand was heard from: just now, however slowly the
    /// test runs (a busy machine is no silence).
    fn heard() -> std::time::Instant {
        std::time::Instant::now() + std::time::Duration::from_secs(3_600)
    }

    /// Hold Follow for `secs`, the leader at `at(t)` in LeRobot's units.
    fn follow_for(
        l: &mut LinkState,
        feed: &LeaderFeed,
        secs: f64,
        at: impl Fn(f64) -> [f64; 6],
    ) -> Reply {
        for k in 0..(secs / 0.01).round() as usize {
            feed.put(heard(), leads(at(k as f64 * 0.01)));
            if k % 10 == 0 {
                follow(l, 1)?;
            }
            tick(l, 1);
        }
        Ok(Vec::new())
    }

    /// The arm's pose in LeRobot's units.
    fn units(l: &mut LinkState) -> [f64; 6] {
        let Some(Link::Arm(b)) = l.link.as_mut() else {
            panic!("no arm");
        };
        b.read_state().unwrap();
        let raw = std::array::from_fn(|i| b.readings()[i].position);
        let cal = b.calibration();
        cal.to_lerobot(&raw, caliper::hal::NormMode::Degrees)
            .unwrap()
    }

    fn follow_dto(l: &LinkState) -> FollowDto {
        l.leader().unwrap().follow.expect("following")
    }

    // The arm comes to the leader's numbers, whatever the calibrations: first at
    // the jog speed with every cap there, then the caps go up to the follow
    // speed; let go, it stops, and they come back down.
    #[test]
    fn the_arm_matches_the_leader_then_follows_it() {
        let (arm, mut l, feed) = follow_link();
        let jog_caps = goal_speeds(&arm);
        let pose = [20.0, -15.0, 40.0, 10.0, -30.0, 80.0];
        let before = deg(&arm);
        follow_for(&mut l, &feed, 0.5, |_| pose).unwrap();
        let f = follow_dto(&l);
        assert!(!f.matched && f.joint == 2, "{f:?}");
        let gone = deg(&arm)[2] - before[2];
        assert!((13.0..15.1).contains(&gone), "at 30°/s: {gone}");
        assert_eq!(goal_speeds(&arm), jog_caps);
        follow_for(&mut l, &feed, 1.5, |_| pose).unwrap();
        assert!(follow_dto(&l).matched);
        for (u, p) in units(&mut l).iter().zip(pose) {
            assert!((u - p).abs() < 0.3, "{u} for {p}");
        }
        // a servo's cap is in steps, rounded down
        for (up, jog) in goal_speeds(&arm).into_iter().zip(&jog_caps) {
            assert!((up - 4 * jog).abs() <= 4, "{up} {jog}");
        }
        // the leader turns its pan at 100°/s: with it, a servo's lag behind
        let mut to = pose;
        follow_for(&mut l, &feed, 0.5, |t| {
            [pose[0] - 100.0 * t, to[1], to[2], to[3], to[4], to[5]]
        })
        .unwrap();
        to[0] -= 49.0;
        let u = units(&mut l);
        assert!((u[0] - to[0]).abs() < 4.5, "{} for {}", u[0], to[0]);
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        assert_eq!(l.leader().unwrap().follow, None);
        assert_eq!(l.leader().unwrap().ended, None, "let go of, not ended");
        tick(&mut l, 30);
        assert_eq!(goal_speeds(&arm), jog_caps);
        let d = deg(&arm);
        follow(&mut l, 1).unwrap_err();
        tick(&mut l, 30);
        assert_still(d, deg(&arm), None, 0.3);
    }

    // The follow speed changed while it follows. Lowered, the gate has it at once
    // and the servos once a joint on its way has had the time to arrive; and
    // servos that a failed write left at two speeds all get the one they should
    // have, though it is the one they had before.
    #[test]
    fn a_follow_speed_lowered_reaches_the_servos() {
        let (arm, mut l, feed) = follow_link();
        let jog = goal_speeds(&arm); // at 30°/s
        let hold = |l: &mut LinkState, speed: f64, n: usize| {
            for k in 0..n {
                feed.put(heard(), leads([0.0, 0.0, 0.0, 0.0, 0.0, 50.0]));
                if k % 10 == 0 {
                    follow_at(l, 1, speed).unwrap();
                }
                tick(l, 1);
            }
        };
        let are = |deg_per_s: i64| {
            goal_speeds(&arm)
                .iter()
                .zip(&jog)
                .all(|(v, jog)| (v - jog * deg_per_s / 30).abs() <= deg_per_s / 30)
        };
        let ceiling = |l: &LinkState| {
            let c = l.gate.as_ref().unwrap().monitor.ceiling().unwrap();
            c.to_degrees().round()
        };
        hold(&mut l, 240.0, 200);
        assert!(
            follow_dto(&l).matched && are(240),
            "{:?}",
            goal_speeds(&arm)
        );
        hold(&mut l, 60.0, 1);
        assert!(ceiling(&l) == 60.0 && are(240), "{:?}", goal_speeds(&arm));
        hold(&mut l, 60.0, 16);
        assert!(are(60), "{:?}", goal_speeds(&arm));
        // up again, and the write fails part-way: the gate stays down
        follow_at(&mut l, 1, 240.0).unwrap();
        l.step(0.01).unwrap();
        let q = l.read().unwrap().q.unwrap();
        arm.corrupt_after(6 + 2, 1_000);
        l.jog_tick(0.01, &q, true);
        arm.corrupt_after(0, 0);
        assert!(!are(60) && !are(240), "{:?}", goal_speeds(&arm));
        assert_eq!(ceiling(&l), 60.0);
        hold(&mut l, 60.0, 17);
        assert!(are(60), "{:?}", goal_speeds(&arm));
        // up, with nothing in the way, at once
        hold(&mut l, 120.0, 1);
        assert!(ceiling(&l) == 120.0 && are(120), "{:?}", goal_speeds(&arm));
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 1);
        assert!(ceiling(&l) == 30.0 && are(120), "{:?}", goal_speeds(&arm));
        tick(&mut l, 16);
        assert_eq!(goal_speeds(&arm), jog);
        assert_eq!(l.jog().unwrap().latched, None);
    }

    // The leader past this arm's range: it stops at its soft limits, matched as
    // far as it goes, and the recorder is told where the leader was.
    #[test]
    fn a_leader_past_the_soft_limits_is_followed_up_to_them() {
        let (arm, mut l, feed) = follow_link();
        let pose = [0.0, 0.0, 130.0, 0.0, 0.0, 50.0];
        follow_for(&mut l, &feed, 4.0, |_| pose).unwrap();
        assert!(follow_dto(&l).matched, "{:?}", l.leader());
        let hi = l.gate.as_ref().unwrap().soft[2].1;
        let q = q_now(&mut l);
        assert!((q[2] - hi).abs() < 0.01, "{q:?} {hi}");
        assert_eq!(l.jog().unwrap().latched, None);
        assert!(deg(&arm)[2] < 100.0);
    }

    // A joint of the follower something is in the way of: it latches, at any
    // speed of the leader's, and following is over.
    #[test]
    fn a_blocked_joint_latches_the_following() {
        for speed in [5.0, 60.0, 120.0] {
            let (arm, mut l, feed) = follow_link();
            arm.set_stops(0, -115.0, 8.0);
            let e = follow_for(&mut l, &feed, 6.0, |t| {
                [(speed * t).min(90.0), 0.0, 0.0, 0.0, 0.0, 50.0]
            })
            .unwrap_err();
            // the hold ended with the latch: its next press is late
            assert!(e == HOLD_OVER || e.contains("clear it"), "{e}");
            let why = l.jog().unwrap().latched.expect("latched");
            assert!(why.contains("joint 1"), "{speed}: {why}");
            let s = arm.snapshot(0);
            assert!((s.goal - s.present).abs() <= 2, "held where it is: {s:?}");
            let d = l.leader().unwrap();
            assert_eq!((d.follow, d.ended), (None, None), "the latch says it");
        }
    }

    // The gripper closes on a thing and holds it for a minute: no overload, no
    // latch, and Follow let go of, it holds it still.
    #[test]
    fn the_gripper_holds_a_thing_without_an_alarm() {
        let (arm, mut l, feed) = follow_link();
        follow_for(&mut l, &feed, 2.0, |_| [0.0, 0.0, 0.0, 0.0, 0.0, 80.0]).unwrap();
        // a thing between the jaws: no further closed than this
        let open = arm.joint_deg(GRIPPER);
        arm.put_in_the_way(GRIPPER, Some(open - 30.0));
        let held = follow_for(&mut l, &feed, 60.0, |_| [0.0; 6]);
        let s = arm.snapshot(GRIPPER);
        assert_eq!(held, Ok(vec![]), "{:?} {:?} {s:?}", l.jog(), l.leader());
        assert!(!s.overloaded && s.load.abs() > 150.0, "it squeezes: {s:?}");
        // under the servo's own line for an alarm, by the stricter reading of its
        // register (the virtual arm alarms later, at its cap)
        let mut probe = FeetechBus::virtual_so101(&arm);
        let line = probe.read_register(6, "overload_torque").unwrap() * 10;
        assert!(s.load.abs() < f64::from(line as i32), "{line}: {s:?}");
        assert!(follow_dto(&l).matched);
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 500);
        assert_eq!(l.jog().unwrap().latched, None);
        assert!(
            arm.snapshot(GRIPPER).load.abs() > 150.0,
            "it holds it still"
        );
    }

    // Should the gripper's servo alarm all the same (here it pushes at its cap),
    // the arm latches and says so, instead of being followed on.
    #[test]
    fn a_gripper_that_alarms_latches_the_following() {
        let (arm, mut l, feed) = follow_link();
        follow_for(&mut l, &feed, 2.0, |_| [0.0, 0.0, 0.0, 0.0, 0.0, 80.0]).unwrap();
        let open = arm.joint_deg(GRIPPER);
        arm.set_stops(GRIPPER, open - 30.0, 55.0);
        follow_for(&mut l, &feed, 10.0, |_| [0.0; 6]).unwrap_err();
        assert!(!l.following());
        let why = l.jog().unwrap().latched.unwrap();
        assert!(why.contains("(gripper) reports an overload"), "{why}");
    }

    // The leader silent, held by its own torque, or disconnected: following ends,
    // says why, the arm stays where it was sent, and it does not begin again.
    #[test]
    fn a_leader_that_is_not_there_ends_the_following() {
        type Gone = fn(&mut LinkState, &LeaderFeed);
        let cases: [(&str, Gone); 3] = [
            ("nothing came from it", |l, f| {
                let old = std::time::Instant::now() - std::time::Duration::from_millis(200);
                f.put(old, leads([30.0; 6]));
                tick(l, 1);
            }),
            ("torque is on (shoulder_pan)", |l, f| {
                let mut r = leads([30.0; 6]);
                r.torque_on[0] = true;
                f.put(std::time::Instant::now(), r);
                tick(l, 1);
            }),
            ("disconnected", |l, _| {
                ok(l, HwRequest::Leader { feed: None });
            }),
        ];
        for (what, gone) in cases {
            let (arm, mut l, feed) = follow_link();
            follow_for(&mut l, &feed, 0.5, |_| [30.0; 6]).unwrap();
            let goal = arm.snapshot(0).goal;
            gone(&mut l, &feed);
            assert!(!l.following(), "{what}");
            let said = l.follow_end.clone().unwrap();
            assert!(
                said.starts_with("leader: ") && said.contains(what),
                "{said}"
            );
            // back again: a late press of the old hold starts nothing
            feed.put(heard(), leads([30.0; 6]));
            assert_eq!(follow(&mut l, 1).unwrap_err(), HOLD_OVER);
            tick(&mut l, 20);
            assert_eq!(arm.snapshot(0).goal, goal, "{what}: its last goal");
            assert_eq!(l.jog().unwrap().latched, None);
        }
    }

    // The arm's thread was held up while something happened to the leader, and by
    // the time it looks the leader is fine: following ends all the same, says why,
    // and only a new hold follows it.
    #[test]
    fn what_happened_between_two_ticks_ends_the_following() {
        let ms = std::time::Duration::from_millis;
        let rest = || leads([0.0, 0.0, 0.0, 0.0, 0.0, 50.0]);
        let mut round = rest();
        round.raw[4] = 0;
        round.units[4] = -170.0;
        let mut on = rest();
        on.torque_on[0] = true;
        let mut near = rest();
        near.raw[4] = 4095;
        let cases = [
            ("wrist_roll jumped", vec![(0, near), (10, round)]),
            ("for 0.17 s", vec![(0, rest()), (170, rest())]),
            (
                "torque is on (shoulder_pan)",
                vec![(0, rest()), (10, on), (20, rest())],
            ),
        ];
        for (what, came) in cases {
            let (arm, mut l, feed) = follow_link();
            let t = heard();
            feed.hear(t, came[0].1);
            follow(&mut l, 1).unwrap();
            tick(&mut l, 5);
            assert!(l.following());
            let before = deg(&arm);
            for &(at, r) in &came[1..] {
                feed.hear(t + ms(at), r);
            }
            assert_eq!(l.leader().unwrap().problem, None, "{what}: fine again");
            tick(&mut l, 1);
            assert!(!l.following(), "{what}");
            let said = l.follow_end.clone().unwrap();
            assert!(
                said.starts_with("leader: ") && said.contains(what),
                "{said}"
            );
            assert_eq!(follow(&mut l, 1).unwrap_err(), HOLD_OVER);
            tick(&mut l, 30);
            assert_still(before, deg(&arm), None, 1.0);
            follow(&mut l, 2).unwrap();
            tick(&mut l, 5);
            assert!(l.following(), "{what}: a new hold");
        }
    }

    // Follow needs a leader a hand can move, and ends as any hold: Stop, torque
    // off, a motor that let go, the window gone.
    #[test]
    fn follow_begins_and_ends_as_any_hold() {
        let (_, mut l, feed) = follow_link();
        let e = follow(&mut l, 1).unwrap_err();
        assert!(e.contains("nothing has come from it"), "{e}");
        let mut held = leads([0.0; 6]);
        held.torque_on[2] = true;
        feed.put(heard(), held);
        let e = follow(&mut l, 2).unwrap_err();
        assert!(e.contains("torque is on (elbow_flex)"), "{e}");
        for speed in [20.0, 250.0, f64::NAN] {
            feed.put(heard(), leads([0.0; 6]));
            assert!(follow_at(&mut l, 3, speed).is_err(), "{speed}");
        }
        // Stop
        feed.put(heard(), leads([0.0; 6]));
        follow(&mut l, 4).unwrap();
        tick(&mut l, 5);
        ok(&mut l, HwRequest::Stop);
        assert!(!l.following());
        assert!(follow(&mut l, 5).unwrap_err().contains("Stop"));
        ok(&mut l, HwRequest::ClearStop);
        // the torque off
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        follow(&mut l, 6).unwrap();
        ok(&mut l, HwRequest::TorqueOff);
        assert!(!l.following());
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        // the window gone: no press for more than the heartbeat
        follow(&mut l, 7).unwrap();
        for _ in 0..32 {
            feed.put(heard(), leads([0.0; 6]));
            tick(&mut l, 1);
        }
        assert!(!l.following());
        assert!(l.follow_end.as_ref().unwrap().contains("window"));
        // a motor let go by itself
        follow(&mut l, 8).unwrap();
        assert_eq!(l.follow_end, None, "it follows again");
        let q = q_now(&mut l);
        l.jog_tick(0.01, &q, false);
        assert!(!l.following());
        assert!(l.follow_end.as_ref().unwrap().contains("torque went off"));
        // no leader at all
        ok(&mut l, HwRequest::Leader { feed: None });
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert!(follow(&mut l, 9)
            .unwrap_err()
            .contains("connect the leader"));
    }

    // While it follows, a jog, a Go and a plan are refused with the reason, and
    // it goes on following.
    #[test]
    fn nothing_else_moves_the_arm_while_it_follows() {
        let (_, mut l, feed) = follow_link();
        let rest = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0];
        follow_for(&mut l, &feed, 0.2, |_| rest).unwrap();
        let why = crate::jog::FOLLOWING;
        assert_eq!(press(&mut l, 2, 0, 1).unwrap_err(), why);
        ok(&mut l, HwRequest::JogRelease { hold: 2 });
        assert_eq!(move_to(&mut l, 3, &[0.0; 6]).unwrap_err(), why);
        assert_eq!(run(&mut l, 4, 1).unwrap_err(), why);
        let q = q_now(&mut l);
        let e = load_plan(&mut l, 1, eased(&q, [0.1; 5], 20)).unwrap_err();
        assert!(e.contains("let go first"), "{e}");
        assert!(l.following());
        follow_for(&mut l, &feed, 1.0, |_| rest).unwrap();
        // the jog speed changed meanwhile is the jog's again afterwards
        assert!(follow_dto(&l).matched);
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 60.0 });
        tick(&mut l, 1);
        let ceiling = |l: &LinkState| l.gate.as_ref().unwrap().monitor.ceiling().unwrap();
        assert!((ceiling(&l).to_degrees() - 120.0).abs() < 1e-9);
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 30);
        assert!((ceiling(&l).to_degrees() - 60.0).abs() < 1e-9);
        press(&mut l, 5, 0, 1).unwrap();
    }

    #[test]
    fn the_settings_are_not_read_while_the_arm_moves() {
        let (_arm, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 5);
        let (tx, rx) = std::sync::mpsc::channel();
        let facts = || HwRequest::ArmFacts {
            out: crate::hw::FactsOut(tx.clone()),
        };
        let e = l.serve(facts(), true).unwrap_err();
        assert!(e.contains("let go"), "{e}");
        l.serve(HwRequest::JogRelease { hold: 1 }, true).unwrap();
        l.serve(facts(), true).unwrap();
        assert!(rx.try_recv().is_ok());
    }

    // A press not renewed (the UI gone, a lost release) ends after the
    // heartbeat; its hold is over.
    #[test]
    fn a_press_not_renewed_ends_after_the_heartbeat() {
        let (arm, mut l) = jog_link();
        press(&mut l, 1, 2, 1).unwrap();
        tick(&mut l, 25);
        assert_eq!(l.jog().unwrap().joint, Some(2));
        tick(&mut l, 10);
        assert_eq!(l.jog().unwrap().joint, None, "0.35 s without a press");
        let d = deg(&arm);
        tick(&mut l, 100);
        assert!((deg(&arm)[2] - d[2]).abs() < 1.5);
        assert_eq!(press(&mut l, 1, 2, 1).unwrap_err(), HOLD_OVER);
    }

    // Stop mid-jog: no goal after it, and presses are refused until cleared.
    #[test]
    fn stop_mid_jog_sends_no_further_goal() {
        let (arm, mut l) = jog_link();
        hold_for(&mut l, 1, 1, 1, 0.3).unwrap();
        ok(&mut l, HwRequest::Stop);
        assert_eq!(l.jog().unwrap().joint, None, "ended by the Stop itself");
        let goal = arm.snapshot(1).goal;
        press(&mut l, 1, 1, 1).unwrap_err();
        tick(&mut l, 30);
        assert_eq!(arm.snapshot(1).goal, goal);
        let e = press(&mut l, 2, 1, 1).unwrap_err();
        assert!(e.contains("Stop"), "{e}");
    }

    // A joint moved by hand while the arm was limp is not pulled back when
    // the torque comes on and another joint jogs: the jog anchors where the
    // arm is, not at its last goal.
    #[test]
    fn a_joint_moved_by_hand_while_limp_is_not_pulled_back() {
        let (arm, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 20);
        assert_eq!(l.jog().unwrap().joint, Some(0));
        ok(&mut l, HwRequest::TorqueOff);
        assert_eq!(
            l.jog().unwrap().joint,
            None,
            "ended by the torque off itself"
        );
        let e0 = arm.joint_deg(2);
        arm.hand_to(2, e0 + 30.0, 150.0);
        tick(&mut l, 100);
        arm.let_go(2);
        let e1 = arm.joint_deg(2);
        assert!(e1 > e0 + 25.0, "moved by hand: {e0} -> {e1}");
        ok(&mut l, HwRequest::TorqueOn);
        let d = deg(&arm);
        hold_for(&mut l, 2, 0, -1, 0.5).unwrap();
        assert_still(d, deg(&arm), Some(0), 0.5);
        assert_eq!(l.jog().unwrap().latched, None);
    }

    // Holding still, nothing latches (the lag is measured against the
    // anchor, not a stale goal).
    #[test]
    fn holding_still_never_latches() {
        let (arm, mut l) = jog_link();
        let d = deg(&arm);
        tick(&mut l, 500);
        assert_eq!(l.jog().unwrap().latched, None);
        assert_still(d, deg(&arm), None, 0.3);
    }

    // A joint that cannot follow (an obstacle) latches the jog: the arm is
    // held where it is (no goal ahead to strain at), presses are refused, and
    // a hold refused is over. Clear: nothing moves until a new press, which
    // then works.
    #[test]
    fn a_blocked_joint_latches_and_is_held_where_it_is() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        let e = hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        assert!(e.contains("clear it first"), "{e}");
        let why = l.jog().unwrap().latched.unwrap();
        assert!(why.contains("joint 1"), "{why}");
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held where it is: {s:?}");
        assert!(!l.is_enabled());
        let e = press(&mut l, 2, 3, 1).unwrap_err();
        assert!(e.contains("clear it first"), "{e}");
        // the arm holds (the latch held it): Clear puts it under torque on again
        l.serve(HwRequest::JogClear, true).unwrap();
        assert_eq!(press(&mut l, 2, 3, 1).unwrap_err(), HOLD_OVER);
        assert!(l.is_enabled(), "Clear holds it under torque again");
        tick(&mut l, 1);
        let d = deg(&arm);
        tick(&mut l, 50);
        assert_still(d, deg(&arm), None, 0.3);
        hold_for(&mut l, 3, 0, -1, 0.5).unwrap();
        let d1 = deg(&arm);
        assert!(
            d1[0] < d[0] - 10.0,
            "back off the obstacle: {} -> {}",
            d[0],
            d1[0]
        );
        assert_still(d, d1, Some(0), 0.5);
        assert_eq!(l.jog().unwrap().latched, None);
    }

    fn torque_offs(arm: &VirtualArm) -> Vec<u64> {
        (0..6).map(|i| arm.snapshot(i).torque_offs).collect()
    }

    /// One loop of the session thread with servo `slot` deaf for the jog's
    /// tick only: the read goes through, its goals and holds do not.
    fn tick_deaf(l: &mut LinkState, arm: &VirtualArm, slot: usize) {
        l.step(0.01).unwrap();
        let q = l.read().unwrap().q.unwrap();
        arm.set_mute(slot, true);
        l.jog_tick(0.01, &q, true);
        arm.set_mute(slot, false);
    }

    // A latch whose hold fails (a servo stalled on something can sag the
    // bus) tries it again until it holds, and says so: the servo is not left
    // pushing at its last goal with nothing to stop it.
    #[test]
    fn a_latch_whose_hold_fails_tries_it_again() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        // into the stop until its goal is well past it, short of the latch
        let mut k = 0;
        while arm.snapshot(0).goal - arm.snapshot(0).present < 50 {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick(&mut l, 1);
            k += 1;
            assert!(k < 100, "{:?}", arm.snapshot(0));
        }
        assert!(l.jog().unwrap().latched.is_none());
        // deaf from here: its goals and the latch's hold miss it
        k = 0;
        while l.jog().unwrap().latched.is_none() {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick_deaf(&mut l, &arm, 0);
            k += 1;
            assert!(k < 100);
        }
        let why = l.jog().unwrap().latched.unwrap();
        let (own, _) = why.split_once("; holding it failed").expect(&why);
        assert!(own.starts_with("joint 1 is "), "{why}");
        assert!(why.ends_with(": trying again"), "{why}");
        assert!(!l.jog().unwrap().held, "not held while tried again");
        // kept for the next gate in its own words: no hold is tried there
        let memo: LatchMemo = Default::default();
        l.latch_memo = Some(memo.clone());
        l.keep_latch();
        assert_eq!(memo.lock().unwrap().as_deref(), Some(own));
        let s = arm.snapshot(0);
        assert!(s.goal - s.present > 40, "left pushing: {s:?}");
        // still deaf at the next try: still trying, still said; a motor
        // read off meanwhile does not end it (it holds the motors still on)
        for _ in 0..40 {
            tick_deaf(&mut l, &arm, 0);
        }
        l.step(0.01).unwrap();
        let q = l.read().unwrap().q.unwrap();
        arm.set_mute(0, true);
        l.jog_tick(0.01, &q, false);
        arm.set_mute(0, false);
        assert!(l
            .jog()
            .unwrap()
            .latched
            .unwrap()
            .contains("holding it failed"));
        // a motor read off meanwhile: Clear does not take the arm back while
        // the hold still fails
        let e = l.serve(HwRequest::JogClear, true).unwrap_err();
        assert!(
            e.starts_with("a motor let go while the hold still fails"),
            "{e}"
        );
        // it answers again: held at the next try, the latch's own words back
        tick(&mut l, 300);
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held: {s:?}");
        assert_eq!(l.jog().unwrap().latched.as_deref(), Some(own));
        // Clear then unlatches only (a motor let go): the torque on takes it back
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(!l.is_enabled());
        assert_eq!(l.jog().unwrap().latched, None);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(l.is_enabled());
    }

    // Clear while the hold is still failing takes the arm back under torque
    // on (goal = present): the latch does not go with a servo left pushing.
    #[test]
    fn clear_while_a_hold_still_fails_takes_the_arm_back() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        let mut k = 0;
        while arm.snapshot(0).goal - arm.snapshot(0).present < 50 {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick(&mut l, 1);
            k += 1;
            assert!(k < 100);
        }
        k = 0;
        while l.jog().unwrap().latched.is_none() {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick_deaf(&mut l, &arm, 0);
            k += 1;
            assert!(k < 100);
        }
        let why = l.jog().unwrap().latched.unwrap();
        assert!(why.contains("holding it failed"), "{why}");
        // answering again, Clear before the next try
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(l.is_enabled());
        assert_eq!(l.jog().unwrap().latched, None);
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held: {s:?}");
    }

    /// One loop of the session thread with the torque flags read, as the
    /// session reads them: a motor read off is seen.
    fn tick_seen(l: &mut LinkState, n: usize) {
        for _ in 0..n {
            l.step(0.01).unwrap();
            let q = l.read().unwrap().q.unwrap();
            let all = l.read_torque().unwrap().iter().all(|&on| on);
            l.jog_tick(0.01, &q, all);
        }
    }

    // A Stop whose hold fails is tried again until it holds: a servo is not
    // left pushing under a latched Stop.
    #[test]
    fn a_stop_whose_hold_fails_tries_it_again() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        let mut k = 0;
        while arm.snapshot(0).goal - arm.snapshot(0).present < 50 {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick(&mut l, 1);
            k += 1;
            assert!(k < 100);
        }
        arm.set_mute(0, true);
        let e = l.serve(HwRequest::Stop, true).unwrap_err();
        arm.set_mute(0, false);
        assert!(e.ends_with("; trying again"), "{e}");
        assert!(arm.snapshot(0).goal - arm.snapshot(0).present > 40);
        for _ in 0..40 {
            tick_deaf(&mut l, &arm, 0);
        }
        assert!(arm.snapshot(0).goal - arm.snapshot(0).present > 40);
        tick(&mut l, 300);
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held: {s:?}");
        let e = press(&mut l, 2, 0, -1).unwrap_err();
        assert!(e.contains("Stop is latched"), "{e}");
    }

    // A joint let go against something it was sent past pushes at its cap:
    // its overload latches the jog though nothing is pressed, and the latch's
    // hold stops it pushing.
    #[test]
    fn a_joint_let_go_against_something_latches_on_its_overload() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap();
        let at = arm.joint_deg(0);
        arm.set_stops(0, -115.0, at - 3.0);
        tick(&mut l, 50);
        assert_eq!(l.jog().unwrap().joint, None, "let go");
        assert!(l.jog().unwrap().latched.is_none());
        assert!(
            arm.snapshot(0).goal - arm.snapshot(0).present > 20,
            "pushing"
        );
        tick(&mut l, 250);
        assert_eq!(
            l.jog().unwrap().latched.as_deref(),
            Some("joint 1 (shoulder_pan) reports an overload")
        );
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held, not pushing: {s:?}");
    }

    // A motor read off may have been turned while limp: the next Torque On
    // clears the turn counts again (the full cycle), though every motor reads
    // on again by then.
    #[test]
    fn a_motor_seen_off_gets_the_full_torque_on() {
        let (arm, mut l) = jog_link();
        let mut probe = FeetechBus::virtual_so101(&arm);
        probe.set_torque(false).unwrap();
        tick_seen(&mut l, 1);
        // turned on again by something else
        probe.set_torque(true).unwrap();
        tick_seen(&mut l, 1);
        let offs = torque_offs(&arm);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(torque_offs(&arm).iter().zip(&offs).all(|(a, b)| a > b));
    }

    // A motor that let go after the last torque read but before Clear is seen
    // by Clear: it unlatches only, the motor stays limp, and the torque on is
    // what takes the arm back.
    #[test]
    fn clear_sees_a_motor_that_let_go_since_the_last_read() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        assert!(l.jog().unwrap().latched.is_some());
        assert!(l.jog().unwrap().held, "the latch's hold went through");
        let mut probe = FeetechBus::virtual_so101(&arm);
        probe.write_register(4, "torque_enable", 0).unwrap();
        l.serve(HwRequest::JogClear, true).unwrap();
        assert_eq!(l.jog().unwrap().latched, None);
        assert!(!l.is_enabled());
        assert!(!arm.snapshot(3).torque_on, "left limp");
        let e = press(&mut l, 2, 0, -1).unwrap_err();
        assert!(e.contains("torque went off"), "{e}");
    }

    // Another motor gone off stops the jog, but not the alarm check: a joint
    // left pushing against something still latches on its overload, and the
    // latch holds it (Clear then does not take the arm back).
    #[test]
    fn an_overload_latches_with_another_motor_gone_off() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap();
        let at = arm.joint_deg(0);
        arm.set_stops(0, -115.0, at - 3.0);
        let mut probe = FeetechBus::virtual_so101(&arm);
        probe.write_register(4, "torque_enable", 0).unwrap();
        tick_seen(&mut l, 50);
        assert!(l.jog().unwrap().latched.is_none());
        assert!(
            arm.snapshot(0).goal - arm.snapshot(0).present > 20,
            "pushing"
        );
        tick_seen(&mut l, 250);
        assert_eq!(
            l.jog().unwrap().latched.as_deref(),
            Some("joint 1 (shoulder_pan) reports an overload")
        );
        assert!(!l.jog().unwrap().held, "a motor let go: not all of it held");
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held: {s:?}");
        l.serve(HwRequest::JogClear, false).unwrap();
        assert!(!l.is_enabled());
        assert!(!arm.snapshot(3).torque_on);
    }

    // A Torque Off a motor missed is tried again: when it answers, it is let
    // go too (not left at its last goal).
    #[test]
    fn a_torque_off_a_motor_missed_is_tried_again() {
        let (arm, mut l) = jog_link();
        arm.set_mute(0, true);
        let e = l.serve(HwRequest::TorqueOff, true).unwrap_err();
        arm.set_mute(0, false);
        assert!(e.ends_with("; trying again"), "{e}");
        assert!(arm.snapshot(0).torque_on, "missed it");
        tick(&mut l, 300);
        assert!(limp(&arm), "let go at the next try");
    }

    // A motor read off, then on again by something else: nothing moves until
    // the torque is turned on (the full cycle, turn counts cleared).
    #[test]
    fn a_motor_seen_off_and_back_on_needs_the_torque_on() {
        let (arm, mut l) = jog_link();
        let mut probe = FeetechBus::virtual_so101(&arm);
        probe.write_register(4, "torque_enable", 0).unwrap();
        tick_seen(&mut l, 1);
        probe.write_register(4, "torque_enable", 1).unwrap();
        tick_seen(&mut l, 1);
        let d = deg(&arm);
        let e = press(&mut l, 1, 0, 1).unwrap_err();
        assert!(e.contains("turn the torque on"), "{e}");
        tick_seen(&mut l, 20);
        assert_still(d, deg(&arm), None, 0.1);
        ok(&mut l, HwRequest::TorqueOn);
        tick_seen(&mut l, 1);
        hold_for(&mut l, 2, 0, 1, 0.3).unwrap();
        assert!(deg(&arm)[0] > d[0] + 3.0);
    }

    // A Stop whose hold is still being tried, cleared meanwhile: the next try
    // holds without latching the Stop again, and the torque on then works.
    #[test]
    fn a_stop_cleared_while_its_hold_is_tried_stays_cleared() {
        let (arm, mut l) = jog_link();
        arm.set_mute(0, true);
        l.serve(HwRequest::Stop, true).unwrap_err();
        arm.set_mute(0, false);
        ok(&mut l, HwRequest::ClearStop);
        tick(&mut l, 300);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(l.is_enabled());
    }

    // A Torque Off ends the retry: the arm let go on purpose stays limp.
    #[test]
    fn a_torque_off_ends_a_hold_still_trying() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        let mut k = 0;
        while l.jog().unwrap().latched.is_none() {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick_deaf(&mut l, &arm, 0);
            k += 1;
            assert!(k < 200);
        }
        assert!(l
            .jog()
            .unwrap()
            .latched
            .unwrap()
            .contains("holding it failed"));
        ok(&mut l, HwRequest::TorqueOff);
        tick(&mut l, 100);
        assert!(limp(&arm), "nothing held it again");
        // and Clear does not take it back: it was let go
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(limp(&arm));
        assert!(!l.is_enabled());
    }

    // A servo's alarm stops the jog at once (its next goal would turn a
    // tripped servo on again): said by name, held, and Clear takes the arm
    // back through the torque cycle once it has cooled.
    #[test]
    fn an_overheating_servo_latches_the_jog_at_once() {
        let (arm, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 10);
        let before = deg(&arm);
        arm.set_temperature(0, 90.0);
        tick(&mut l, 3);
        assert_eq!(
            l.jog().unwrap().latched.as_deref(),
            Some("joint 1 (shoulder_pan) reports overheating")
        );
        assert_still(before, deg(&arm), None, 0.5);
        assert!(!l.is_enabled());
        // cooled; the torque read sees the tripped motor off: Clear unlatches
        // only, the torque on takes the arm back through the full cycle
        arm.set_temperature(0, 25.0);
        tick_seen(&mut l, 2);
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(!l.is_enabled());
        assert_eq!(l.jog().unwrap().latched, None);
        let offs = torque_offs(&arm);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(l.is_enabled());
        assert!(torque_offs(&arm)[1] > offs[1], "the torque cycle");
        tick(&mut l, 1);
        hold_for(&mut l, 2, 0, 1, 0.3).unwrap();
        assert!(deg(&arm)[0] > before[0] + 3.0, "jogs again");
    }

    // A joint held against something at its cap for the protection time
    // reports an overload (the lag under the latch's): the jog latches on
    // it, and Clear goes through the torque cycle, which clears it.
    #[test]
    fn an_overloaded_servo_latches_the_jog_and_clear_clears_it() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        // to its soft limit, where the jog's goal stays
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap();
        let at = arm.joint_deg(0);
        hold_for(&mut l, 2, 0, 1, 0.2).unwrap();
        assert!((arm.joint_deg(0) - at).abs() < 0.5, "pinned: {at}");
        // something 3° short of it: pushed at the cap, lag 3°
        arm.set_stops(0, -115.0, at - 3.0);
        let e = hold_for(&mut l, 3, 0, 1, 3.0).unwrap_err();
        assert!(e.contains("clear it first"), "{e}");
        assert_eq!(
            l.jog().unwrap().latched.as_deref(),
            Some("joint 1 (shoulder_pan) reports an overload")
        );
        assert!(arm.snapshot(0).overloaded);
        let offs = torque_offs(&arm);
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(l.is_enabled());
        assert!(torque_offs(&arm)[0] > offs[0], "the torque cycle");
        assert!(!arm.snapshot(0).overloaded);
        tick(&mut l, 1);
        hold_for(&mut l, 4, 0, -1, 0.3).unwrap();
        assert_eq!(l.jog().unwrap().latched, None);
    }

    // Clear after a latch, and Torque On after a Stop, keep the torque on:
    // the arm was held all along, so it never goes limp (a loaded joint would
    // sag). What let go (a Torque Off, a power cut) gets the torque cycle,
    // turn counts cleared.
    #[test]
    fn a_held_arm_is_taken_back_without_going_limp() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        assert!(l.jog().unwrap().latched.is_some());
        let offs = torque_offs(&arm);
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(l.is_enabled());
        assert_eq!(torque_offs(&arm), offs, "Clear: never limp");
        ok(&mut l, HwRequest::Stop);
        ok(&mut l, HwRequest::ClearStop);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(l.is_enabled());
        assert_eq!(
            torque_offs(&arm),
            offs,
            "Torque On after a Stop: never limp"
        );
        tick(&mut l, 2);
        let d = deg(&arm);
        hold_for(&mut l, 2, 0, -1, 0.3).unwrap();
        assert!(deg(&arm)[0] < d[0] - 3.0, "jogs");
        // let go on purpose: the torque cycle again
        ok(&mut l, HwRequest::TorqueOff);
        let offs = torque_offs(&arm);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(torque_offs(&arm).iter().zip(&offs).all(|(a, b)| a > b));
        // a power cut: the same
        tick(&mut l, 1);
        arm.power_cycle();
        tick(&mut l, 1);
        let offs = torque_offs(&arm);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(torque_offs(&arm).iter().zip(&offs).all(|(a, b)| a > b));
        assert!(l.is_enabled());
    }

    // A press refused before the jog sees it (torque off, a check) ends its
    // hold too: a heartbeat of it coming late does not start it.
    #[test]
    fn a_refused_press_is_over() {
        let (_, mut l) = jog_link();
        ok(&mut l, HwRequest::TorqueOff);
        let e = press(&mut l, 5, 0, 1).unwrap_err();
        assert!(e.contains("torque on"), "{e}");
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert_eq!(press(&mut l, 5, 0, 1).unwrap_err(), HOLD_OVER);
        ok(&mut l, HwRequest::CheckStart);
        let e = press(&mut l, 6, 0, 1).unwrap_err();
        assert!(e.contains("check"), "{e}");
        ok(&mut l, HwRequest::CheckEnd);
        // the check left it limp: torque on again
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert_eq!(press(&mut l, 6, 0, 1).unwrap_err(), HOLD_OVER);
        press(&mut l, 7, 0, 1).unwrap();
    }

    // The speed: the servos' cap and the jog's own together; out of range,
    // refused and kept as it was.
    #[test]
    fn the_jog_speed_sets_the_servos_cap_and_the_jog() {
        let (arm, mut l) = jog_link();
        // 30°/s, in encoder steps (2π per 4096)
        assert!(
            (340..=342).contains(&goal_speeds(&arm)[0]),
            "{:?}",
            goal_speeds(&arm)
        );
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 60.0 });
        assert!(
            (681..=683).contains(&goal_speeds(&arm)[0]),
            "{:?}",
            goal_speeds(&arm)
        );
        for bad in [4.0, 91.0, f64::NAN] {
            refused(&mut l, HwRequest::JogSpeed { deg_per_s: bad });
        }
        assert_eq!(l.jog().unwrap().speed_deg, 60.0);
        let d = deg(&arm);
        hold_for(&mut l, 1, 0, -1, 1.0).unwrap();
        let moved = d[0] - deg(&arm)[0];
        assert!((52.0..61.0).contains(&moved), "{moved}°");
    }

    // At the slowest speed a whole joint's travel never latches (the servos'
    // cap is floored to whole steps, a little under the jog's), and the jog
    // stops at the soft limit: 3° inside the recorded stop and the model's.
    #[test]
    fn the_slowest_jog_crosses_a_whole_joint_and_stops_at_the_soft_limit() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 5.0 });
        let hi = so101_limits()[0].unwrap().1.to_degrees();
        let secs = (hi - arm.joint_deg(0)) / 5.0 + 3.0;
        hold_for(&mut l, 1, 0, 1, secs).unwrap();
        assert_eq!(l.jog().unwrap().latched, None);
        let end = arm.joint_deg(0);
        assert!(
            end <= hi - 2.5 && end > hi - 4.0,
            "{end}° (model limit {hi}°)"
        );
    }

    fn move_to(l: &mut LinkState, hold: u64, target: &[f64]) -> Reply {
        l.serve(
            HwRequest::MoveTo {
                hold,
                target: target.to_vec(),
            },
            true,
        )
    }

    /// Hold a "go to" `target` for `secs`, pressed again every 0.1 s.
    fn go_for(l: &mut LinkState, hold: u64, target: &[f64], secs: f64) -> Reply {
        for k in 0..(secs / 0.01).round() as usize {
            if k % 10 == 0 {
                move_to(l, hold, target)?;
            }
            tick(l, 1);
        }
        Ok(Vec::new())
    }

    fn q_now(l: &mut LinkState) -> Vec<f64> {
        l.read().unwrap().q.unwrap()
    }

    // Held, Go to takes the arm joints to the pose on one straight line at the
    // jog speed (the farthest joint at it, the others in proportion); the
    // gripper stays as it is; the deck is told it is there.
    #[test]
    fn a_held_go_to_reaches_the_pose_on_one_line_and_leaves_the_gripper() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        let mut target = q0.clone();
        target[0] += 0.5;
        target[2] -= 0.25;
        target[5] += 0.3;
        go_for(&mut l, 1, &target, 0.5).unwrap();
        let q = q_now(&mut l);
        let (pan, elbow) = (q[0] - q0[0], q[2] - q0[2]);
        // 30°/s for 0.5 s, less the servo's lag
        assert!(pan > 0.2 && pan <= 0.5 * 30f64.to_radians() + 0.01, "{pan}");
        assert!(
            (elbow + 0.5 * pan).abs() < 1f64.to_radians(),
            "{pan} {elbow}"
        );
        assert!(!l.jog().unwrap().target.unwrap().arrived);
        go_for(&mut l, 1, &target, 1.0).unwrap();
        let q = q_now(&mut l);
        for i in 0..5 {
            assert!(
                (q[i] - target[i]).abs() < 0.5f64.to_radians(),
                "joint {i}: {q:?} {target:?}"
            );
        }
        assert!(
            (q[5] - q0[5]).abs() < 0.3f64.to_radians(),
            "the gripper moved: {q:?}"
        );
        assert_eq!(
            l.jog().unwrap().target,
            Some(TargetDto {
                arrived: true,
                short: vec![]
            })
        );
        assert_eq!(l.jog().unwrap().joint, None);
    }

    // A tip drag is ONE hold whose target moves: its first press is where the
    // arm is (there at once), the next ones new targets on the same hold. An
    // arrived target must not end the hold: each new one moves the arm again.
    #[test]
    fn one_hold_retargeted_follows_each_new_target() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        go_for(&mut l, 7, &q0, 0.2).unwrap();
        assert!(l.jog().unwrap().target.unwrap().arrived);
        let mut want = q0.clone();
        for k in 1..=3 {
            want[1] = q0[1] + 0.05 * f64::from(k);
            want[3] = q0[3] - 0.03 * f64::from(k);
            move_to(&mut l, 7, &want).unwrap();
            tick(&mut l, 1);
            assert!(!l.jog().unwrap().target.unwrap().arrived, "target {k}");
            // moved after a pause: paced over at most 1.5 heartbeats (jog.rs)
            go_for(&mut l, 7, &want, 0.7).unwrap();
            let q = q_now(&mut l);
            assert!(
                (q[1] - want[1]).abs() < 0.5f64.to_radians()
                    && (q[3] - want[3]).abs() < 0.5f64.to_radians(),
                "target {k}: {q:?} {want:?}"
            );
        }
        // and a target back where it started, same hold
        go_for(&mut l, 7, &q0, 0.9).unwrap();
        assert!((q_now(&mut l)[1] - q0[1]).abs() < 0.5f64.to_radians());
        assert!(l.jog().unwrap().target.unwrap().arrived);
    }

    // A pose past a joint's soft limit: that joint stops at the limit, and
    // the deck is told which joint stops short.
    #[test]
    fn a_pose_past_the_soft_limits_stops_at_them_and_says_which() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        let hi = so101_limits()[0].unwrap().1;
        let mut target = q_now(&mut l);
        target[0] = hi + 0.2;
        let secs = (hi.to_degrees() - arm.joint_deg(0)) / 90.0 + 1.0;
        go_for(&mut l, 1, &target, secs).unwrap();
        let end = arm.joint_deg(0);
        let hi = hi.to_degrees();
        assert!(
            end <= hi - 2.5 && end > hi - 4.0,
            "{end}° (model limit {hi}°)"
        );
        assert_eq!(
            l.jog().unwrap().target,
            Some(TargetDto {
                arrived: true,
                short: vec![0]
            })
        );
    }

    // Let go on the way: the arm stops there, and that hold is over.
    #[test]
    fn a_go_to_let_go_stops_where_it_is() {
        let (arm, mut l) = jog_link();
        let mut target = q_now(&mut l);
        target[0] += 0.5;
        go_for(&mut l, 1, &target, 0.3).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        assert_eq!(l.jog().unwrap().target, None);
        tick(&mut l, 10);
        let d = deg(&arm);
        tick(&mut l, 50);
        assert_still(d, deg(&arm), None, 0.1);
        assert_eq!(move_to(&mut l, 1, &target).unwrap_err(), HOLD_OVER);
    }

    // A late press of a hold that is over changes nothing the deck is told:
    // the go-to held keeps its own short joints.
    #[test]
    fn a_late_go_to_does_not_change_what_the_held_one_says() {
        let (_, mut l) = jog_link();
        let here = q_now(&mut l);
        let mut far = here.clone();
        far[0] = 10.0;
        move_to(&mut l, 1, &far).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        move_to(&mut l, 2, &here).unwrap();
        tick(&mut l, 1);
        assert_eq!(move_to(&mut l, 1, &far).unwrap_err(), HOLD_OVER);
        assert_eq!(l.jog().unwrap().target.unwrap().short, Vec::<usize>::new());
    }

    // ===== a plan run on the arm =====

    /// A plan from `q0`, the arm joints eased along `delta` (rad) over `n`
    /// poses 20 ms apart, the gripper still: a moveJ's shape.
    fn eased(q0: &[f64], delta: [f64; 5], n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|k| {
                let x = k as f64 / (n - 1) as f64;
                let s = x * x * (3.0 - 2.0 * x);
                let mut q = q0.to_vec();
                for (i, d) in delta.iter().enumerate() {
                    q[i] += d * s;
                }
                q
            })
            .collect()
    }

    const ARM_ONLY: [bool; 6] = [true, true, true, true, true, false];

    fn load_plan(l: &mut LinkState, id: u64, samples: Vec<Vec<f64>>) -> Reply {
        l.serve(
            HwRequest::RunLoad {
                id,
                samples,
                dt: 0.02,
                drive: ARM_ONLY.to_vec(),
                room: Vec::new(),
            },
            true,
        )
    }

    fn run(l: &mut LinkState, hold: u64, id: u64) -> Reply {
        l.serve(HwRequest::Run { hold, id }, true)
    }

    /// Hold run `id` for `secs`, pressed again every 0.1 s; the first refusal
    /// ends it. The largest lag of the arm behind its goal on the way, rad.
    fn run_plan_for(l: &mut LinkState, hold: u64, id: u64, secs: f64) -> Result<f64, String> {
        let mut lag = 0.0f64;
        for k in 0..(secs / 0.01).round() as usize {
            if k % 10 == 0 {
                run(l, hold, id)?;
            }
            tick(l, 1);
            let q = q_now(l);
            let last = l.gate.as_ref().unwrap().monitor.last().to_vec();
            lag = lag.max(
                q.iter()
                    .zip(&last)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max),
            );
        }
        Ok(lag)
    }

    // A servo's alarm that latches a held run is in the run's log: the row it
    // was seen at is written before the latch ends the hold.
    #[test]
    fn a_run_latched_by_an_alarm_logs_the_row_it_was_seen_at() {
        let (arm, mut l) = jog_link();
        let q0 = q_now(&mut l);
        load_plan(&mut l, 3, eased(&q0, [0.4, -0.2, 0.25, 0.2, 0.3], 25)).unwrap();
        run(&mut l, 1, 3).unwrap();
        tick(&mut l, 5);
        let rows = |l: &LinkState| l.gate.as_ref().unwrap().jog.run_log(3).unwrap().rows();
        let before = rows(&l);
        assert!(before > 0);
        arm.set_temperature(0, 90.0);
        let mut k = 0;
        while l.jog().unwrap().latched.is_none() {
            tick(&mut l, 1);
            k += 1;
            assert!(k < 5);
        }
        assert_eq!(
            l.jog().unwrap().latched.as_deref(),
            Some("joint 1 (shoulder_pan) reports overheating")
        );
        assert_eq!(
            rows(&l),
            before + k,
            "one row per tick held, the latch's too"
        );
    }

    // A latch whose hold failed, then a Torque Off that failed too: nothing
    // held the arm, and it is not said to be held.
    #[test]
    fn a_latch_is_not_said_held_while_a_torque_off_is_owed() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        let mut k = 0;
        while arm.snapshot(0).goal - arm.snapshot(0).present < 50 {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick(&mut l, 1);
            k += 1;
            assert!(k < 100, "{:?}", arm.snapshot(0));
        }
        k = 0;
        while l.jog().unwrap().latched.is_none() {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick_deaf(&mut l, &arm, 0);
            k += 1;
            assert!(k < 100);
        }
        assert!(!l.jog().unwrap().held);
        arm.set_mute(0, true);
        l.serve(HwRequest::TorqueOff, true).unwrap_err();
        arm.set_mute(0, false);
        assert!(l.jog().unwrap().latched.is_some());
        assert!(
            !l.jog().unwrap().held,
            "neither the hold nor the torque off went through"
        );
    }

    // A run's report, asked of the session: its largest error is the arm's
    // lag behind the goal it was last sent, measured here on the way from
    // the link's own state (no code shared with the report: the goal before
    // each tick against the reading the tick took). Another plan's: none.
    #[test]
    fn a_runs_report_is_its_lag_on_the_way() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        load_plan(&mut l, 3, eased(&q0, [0.4, -0.2, 0.25, 0.2, 0.3], 25)).unwrap();
        let mut lag = 0.0f64;
        for k in 0..150 {
            if k % 10 == 0 {
                run(&mut l, 1, 3).unwrap();
            }
            let sent = l.gate.as_ref().unwrap().monitor.last().to_vec();
            tick(&mut l, 1);
            let read = l.gate.as_ref().unwrap().measured.clone();
            let off = sent.iter().zip(&read).map(|(a, b)| (a - b).abs());
            lag = lag.max(off.fold(0.0, f64::max));
        }
        let ask = |l: &mut LinkState, id: u64| {
            let (tx, rx) = std::sync::mpsc::channel();
            let out = crate::hw::LogOut(tx);
            l.serve(HwRequest::RunReport { id, out }, true).unwrap();
            rx.try_recv().unwrap()
        };
        let log = ask(&mut l, 3).expect("the plan loaded has its log");
        assert!(log.rows() > 100, "{}", log.rows());
        let r = crate::run_report::report(3, &log, 2_000);
        let max = r.joints.iter().map(|e| e.max).fold(0.0, f64::max);
        assert!(
            max > 0.0 && (max - lag).abs() < 1e-9,
            "report {max} vs measured {lag}"
        );
        assert!(ask(&mut l, 4).is_none());
    }

    // Held, a plan runs on the virtual arm to its end at the jog speed (30°/s
    // on its fastest joint): the arm follows within a few degrees, nothing
    // latches, the gripper stays, and the deck is told how far along it is.
    #[test]
    fn a_plan_runs_on_the_arm_to_its_end() {
        let (arm, mut l) = jog_link();
        let q0 = q_now(&mut l);
        let plan = eased(&q0, [0.4, -0.2, 0.25, 0.2, 0.3], 25);
        let end = plan[24].clone();
        load_plan(&mut l, 3, plan).unwrap();
        let r = l.jog().unwrap().run.unwrap();
        assert!(r.id == 3 && r.t == 0.0 && !r.running && (r.duration - 0.48).abs() < 1e-12);
        // at its start: nothing to say before a press
        assert_eq!(r.off, None);
        let grip = arm.joint_deg(5);
        // 0.4 rad eased over 0.48 s peaks near 1.25 rad/s: at 30°/s, ~1 s
        let lag = run_plan_for(&mut l, 1, 3, 1.5).unwrap();
        assert!(lag < 3f64.to_radians(), "lag {:.2}°", lag.to_degrees());
        let r = l.jog().unwrap().run.unwrap();
        assert!(r.running && r.t == r.duration, "{r:?}");
        assert_eq!(l.jog().unwrap().latched, None);
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 50);
        let q = q_now(&mut l);
        for i in 0..5 {
            assert!(
                (q[i] - end[i]).abs() < 1f64.to_radians(),
                "joint {i}: {q:?} vs {end:?}"
            );
        }
        assert!((arm.joint_deg(5) - grip).abs() < 0.5);
    }

    // Let go mid-run at 90°/s, the reading more than 2° behind its goal, and
    // held again at once: it goes on (the check is the gate's goal, on the
    // path, not the reading lagging behind it); the arm then reaches the end.
    #[test]
    fn a_run_held_again_at_once_goes_on() {
        let (_, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        let q0 = q_now(&mut l);
        let plan = eased(&q0, [0.8, -0.4, 0.5, 0.4, 0.6], 25);
        load_plan(&mut l, 3, plan).unwrap();
        run_plan_for(&mut l, 1, 3, 0.4).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        let r = l.jog().unwrap().run.unwrap();
        assert!(!r.running && r.t > 0.0 && r.t < r.duration);
        let q = q_now(&mut l);
        let last = l.gate.as_ref().unwrap().monitor.last().to_vec();
        let behind = q
            .iter()
            .zip(&last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            behind > 2f64.to_radians(),
            "only {:.2}° behind",
            behind.to_degrees()
        );
        run_plan_for(&mut l, 2, 3, 2.0).unwrap();
        let r = l.jog().unwrap().run.unwrap();
        assert_eq!(r.t, r.duration);
    }

    // The flow the deck has: jog the shoulder lift, let go, the arm settles;
    // plan from the pose read, and run it. Whatever the servo rests short of
    // its goal, the start is checked by the reading, which the plan is from.
    #[test]
    fn a_plan_from_the_reading_runs_after_a_jog() {
        let (_, mut l) = jog_link();
        hold_for(&mut l, 1, 1, -1, 0.6).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 100);
        let q0 = q_now(&mut l);
        load_plan(&mut l, 4, eased(&q0, [0.2, 0.2, -0.2, 0.0, 0.0], 12)).unwrap();
        run_plan_for(&mut l, 2, 4, 1.5).unwrap();
        let r = l.jog().unwrap().run.unwrap();
        assert_eq!(r.t, r.duration);
    }

    // A plan run after the gripper was jogged: the gripper (not driven) is
    // checked by its reading, the one read last, not one from before.
    #[test]
    fn a_plan_runs_after_the_gripper_moved() {
        let (_, mut l) = jog_link();
        hold_for(&mut l, 1, 5, 1, 0.5).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 50);
        let q0 = q_now(&mut l);
        load_plan(&mut l, 2, eased(&q0, [0.2, 0.0, 0.0, 0.0, 0.0], 10)).unwrap();
        run_plan_for(&mut l, 2, 2, 1.0).unwrap();
        let r = l.jog().unwrap().run.unwrap();
        assert_eq!(r.t, r.duration);
    }

    // A graph program that opens the gripper as the arm pans, driving it
    // (Motion loads a program's gripper when it moves): loads, runs to its
    // end on the virtual arm, the gripper where the program left it; the same
    // samples with the gripper not driven are refused at load, joint 6 named.
    #[test]
    fn a_program_driving_the_gripper_runs_it() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        let mut samples = eased(&q0, [0.15, 0.0, 0.0, 0.0, 0.0], 12);
        let n = samples.len();
        for (k, q) in samples.iter_mut().enumerate() {
            q[5] = q0[5] + 0.2 * k as f64 / (n - 1) as f64;
        }
        let load = |l: &mut LinkState, id: u64, drive: Vec<bool>| {
            l.serve(
                HwRequest::RunLoad {
                    id,
                    samples: samples.clone(),
                    dt: 0.02,
                    drive,
                    room: Vec::new(),
                },
                true,
            )
        };
        let e = load(&mut l, 1, ARM_ONLY.to_vec()).unwrap_err();
        assert!(e.contains("joint 6"), "{e}");
        load(&mut l, 2, vec![true; 6]).unwrap();
        run_plan_for(&mut l, 2, 2, 1.5).unwrap();
        let r = l.jog().unwrap().run.unwrap();
        assert_eq!(r.t, r.duration);
        tick(&mut l, 50);
        let q = q_now(&mut l);
        let end = samples.last().unwrap();
        assert!(
            (q[5] - end[5]).abs() < 2f64.to_radians(),
            "{q:?} vs {end:?}"
        );
        assert!(
            (q[0] - end[0]).abs() < 2f64.to_radians(),
            "{q:?} vs {end:?}"
        );
    }

    /// Load a plan that drives every joint: from where the arm is, the gripper
    /// closes by `close_deg` over 1 s, then the elbow goes up by `elbow_deg`.
    fn load_pick(l: &mut LinkState, id: u64, close_deg: f64, elbow_deg: f64) {
        let q0 = q_now(l);
        let at = |grip: f64, elbow: f64| {
            let mut q = q0.clone();
            q[GRIPPER] -= (close_deg * grip).to_radians();
            q[2] -= (elbow_deg * elbow).to_radians();
            q
        };
        let mut samples: Vec<_> = (0..=50).map(|k| at(f64::from(k) / 50.0, 0.0)).collect();
        samples.extend((1..=50).map(|k| at(1.0, f64::from(k) / 50.0)));
        let drive = vec![true; 6];
        let dt = 0.02;
        ok(
            l,
            HwRequest::RunLoad {
                id,
                samples,
                dt,
                drive,
                room: Vec::new(),
            },
        );
    }

    // On the arm: a run closes the gripper on a thing, goes on to its end, is let
    // go of on the way and held again; it holds the thing for a minute after,
    // with no alarm and no latch, its goal never past the lead.
    #[test]
    fn a_run_picks_a_thing_up_on_the_arm() {
        let (arm, mut l) = jog_link();
        hold_for(&mut l, 1, GRIPPER, 1, 1.0).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 50);
        load_pick(&mut l, 1, 35.0, 30.0);
        arm.put_in_the_way(GRIPPER, Some(arm.joint_deg(GRIPPER) - 15.0));
        let run_t = |l: &LinkState| l.jog().unwrap().run.unwrap();
        let (mut hold, mut k) = (2, 0);
        while run_t(&l).t < run_t(&l).duration {
            if k == 200 {
                // let go of on the way up, for a while
                assert!(run_t(&l).t > 1.0, "{:?}", run_t(&l));
                ok(&mut l, HwRequest::JogRelease { hold });
                hold = 3;
                tick(&mut l, 300);
                assert_eq!(run_t(&l).off, None);
            }
            if k % 10 == 0 {
                run(&mut l, hold, 1).unwrap();
            }
            let read = q_now(&mut l)[GRIPPER];
            tick(&mut l, 1);
            let past = read - l.gate.as_ref().unwrap().monitor.last()[GRIPPER];
            assert!(past <= 5.1f64.to_radians(), "{}", past.to_degrees());
            k += 1;
            assert!(k < 3_000, "{:?} {:?}", l.jog(), arm.snapshot(GRIPPER));
        }
        ok(&mut l, HwRequest::JogRelease { hold });
        tick(&mut l, 6_000);
        let s = arm.snapshot(GRIPPER);
        assert!(!s.overloaded && s.load.abs() > 150.0, "it holds it: {s:?}");
        assert_eq!(l.jog().unwrap().latched, None);
        let log = l.gate.as_ref().unwrap().jog.run_log(1).unwrap();
        assert_eq!(log.gripped, Some(GRIPPER));
    }

    // The same run with the elbow blocked on the way up: it latches, by name.
    #[test]
    fn a_blocked_elbow_latches_a_run_that_grips() {
        let (arm, mut l) = jog_link();
        hold_for(&mut l, 1, GRIPPER, 1, 1.0).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 50);
        load_pick(&mut l, 1, 35.0, 30.0);
        arm.put_in_the_way(GRIPPER, Some(arm.joint_deg(GRIPPER) - 15.0));
        arm.set_stops(2, arm.joint_deg(2) - 5.0, 97.0);
        run_plan_for(&mut l, 2, 1, 10.0).unwrap_err();
        let why = l.jog().unwrap().latched.unwrap();
        assert!(why.contains("joint 3"), "{why}");
    }

    // How hard it squeezes is the session's grip, changed while it does too.
    #[test]
    fn a_run_squeezes_as_hard_as_the_session_says() {
        let (arm, mut l) = jog_link();
        hold_for(&mut l, 1, GRIPPER, 1, 1.0).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 50);
        load_pick(&mut l, 1, 35.0, 30.0);
        arm.put_in_the_way(GRIPPER, Some(arm.joint_deg(GRIPPER) - 15.0));
        for (deg, ticks) in [(3.0, 180), (8.0, 60)] {
            ok(&mut l, HwRequest::Grip { deg });
            for k in 0..ticks {
                if k % 10 == 0 {
                    run(&mut l, 2, 1).unwrap();
                }
                tick(&mut l, 1);
            }
            let read = q_now(&mut l)[GRIPPER];
            let past = read - l.gate.as_ref().unwrap().monitor.last()[GRIPPER];
            assert!((past.to_degrees() - deg).abs() < 0.3, "{deg}: {past}");
        }
    }

    // One grip for the session: 5° until it is told another, which is one of the
    // slider's, and it outlives a gate (a new calibration's, here a new model's).
    // With it the gripper's own button closes on a thing and holds it: no latch,
    // no alarm.
    #[test]
    fn the_sessions_grip_holds_for_the_grippers_button_too() {
        let (arm, mut l) = jog_link();
        hold_for(&mut l, 1, GRIPPER, 1, 1.0).unwrap();
        arm.put_in_the_way(GRIPPER, Some(arm.joint_deg(GRIPPER) - 15.0));
        let past = |l: &mut LinkState| {
            let read = q_now(l)[GRIPPER];
            (read - l.gate.as_ref().unwrap().monitor.last()[GRIPPER]).to_degrees()
        };
        hold_for(&mut l, 2, GRIPPER, -1, 5.0).unwrap();
        assert!((past(&mut l) - 5.0).abs() < 0.3, "{}", past(&mut l));
        for bad in [2.9, 31.0, f64::NAN] {
            let e = refused(&mut l, HwRequest::Grip { deg: bad });
            assert_eq!(e, "a grip is 3 to 30°");
        }
        ok(&mut l, HwRequest::Grip { deg: 8.0 });
        let limits = l.limits.clone().unwrap();
        l.set_model_limits(limits);
        tick(&mut l, 1);
        hold_for(&mut l, 3, GRIPPER, -1, 5.0).unwrap();
        assert!((past(&mut l) - 8.0).abs() < 0.3, "{}", past(&mut l));
        ok(&mut l, HwRequest::JogRelease { hold: 3 });
        tick(&mut l, 1_000);
        assert_eq!(l.jog().unwrap().latched, None);
        assert!(!arm.snapshot(GRIPPER).overloaded);
    }

    // A program that starts elsewhere (a graph's, from its own start): off
    // it, the session says so before a press; the arm taken there (held, on
    // the virtual arm), the start is no longer off and the program runs to its end.
    #[test]
    fn a_program_off_its_start_runs_once_the_arm_is_there() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        let mut start = q0.clone();
        start[0] += 15f64.to_radians();
        start[1] -= 10f64.to_radians();
        load_plan(&mut l, 1, eased(&start, [0.2, 0.0, 0.0, 0.0, 0.0], 10)).unwrap();
        let off = l.jog().unwrap().run.unwrap().off.unwrap();
        assert!(
            off.starts_with("the arm is not at the plan's start (joint 1 "),
            "{off}"
        );
        assert!(off.ends_with(": plan from where it is"), "{off}");
        go_for(&mut l, 7, &start, 3.0).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 7 });
        tick(&mut l, 50);
        assert_eq!(
            l.jog().unwrap().run.unwrap().off,
            None,
            "{:?}",
            q_now(&mut l)
        );
        run_plan_for(&mut l, 8, 1, 1.5).unwrap();
        let r = l.jog().unwrap().run.unwrap();
        assert_eq!(r.t, r.duration);
    }

    // Off the plan's start, a run is refused and its hold is over; a plan
    // past the soft limits is refused at load, the joint named.
    #[test]
    fn a_run_off_its_start_or_past_the_limits_is_refused() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        let mut away = q0.clone();
        away[1] += 5f64.to_radians();
        load_plan(&mut l, 1, eased(&away, [0.2, 0.0, 0.0, 0.0, 0.0], 10)).unwrap();
        // said before a press, in the words a press is then refused with
        let said = l.jog().unwrap().run.unwrap().off.unwrap();
        let e = run(&mut l, 1, 1).unwrap_err();
        assert_eq!(said, e);
        assert!(
            e.contains("not at the plan's start") && e.contains("joint 2"),
            "{e}"
        );
        assert_eq!(run(&mut l, 1, 1).unwrap_err(), HOLD_OVER);
        let hi = so101_limits()[0].unwrap().1;
        let e = load_plan(&mut l, 2, eased(&q0, [hi - q0[0], 0.0, 0.0, 0.0, 0.0], 10)).unwrap_err();
        assert!(e.contains("joint 1") && e.contains("past its limit"), "{e}");
    }

    // Nothing loads while anything is held; a new gate (new limits) drops
    // the plan loaded; the torque off, a run is refused.
    #[test]
    fn a_plan_loads_only_when_nothing_is_held_and_goes_with_its_gate() {
        let (_, mut l) = jog_link();
        let q0 = q_now(&mut l);
        let plan = eased(&q0, [0.2, 0.0, 0.0, 0.0, 0.0], 10);
        press(&mut l, 1, 0, 1).unwrap();
        assert!(load_plan(&mut l, 1, plan.clone())
            .unwrap_err()
            .contains("let go first"));
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        tick(&mut l, 20);
        let q0 = q_now(&mut l);
        load_plan(&mut l, 1, eased(&q0, [0.2, 0.0, 0.0, 0.0, 0.0], 10)).unwrap();
        ok(&mut l, HwRequest::TorqueOff);
        assert!(run(&mut l, 2, 1).unwrap_err().contains("torque on"));
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert!(l.jog().unwrap().run.is_some());
        l.set_model_limits(so101_limits());
        tick(&mut l, 1);
        assert_eq!(l.jog().unwrap().run, None);
        assert!(run(&mut l, 3, 1).unwrap_err().contains("not loaded"));
    }

    // A refused go-to (torque off, not a pose) ends its hold: its heartbeats
    // start nothing once it could go.
    #[test]
    fn a_refused_go_to_is_over() {
        let (_, mut l) = jog_link();
        let target = q_now(&mut l);
        ok(&mut l, HwRequest::TorqueOff);
        let e = move_to(&mut l, 1, &target).unwrap_err();
        assert!(e.contains("torque on"), "{e}");
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert_eq!(move_to(&mut l, 1, &target).unwrap_err(), HOLD_OVER);
        move_to(&mut l, 2, &target[..5]).unwrap_err();
        assert_eq!(move_to(&mut l, 2, &target).unwrap_err(), HOLD_OVER);
        move_to(&mut l, 3, &[f64::NAN; 6]).unwrap_err();
        assert_eq!(move_to(&mut l, 3, &target).unwrap_err(), HOLD_OVER);
        // an infinity (the clamp would make it a limit), a NaN the gripper
        // would never use: not poses either
        let mut inf = target.clone();
        inf[0] = f64::INFINITY;
        move_to(&mut l, 4, &inf).unwrap_err();
        let mut nan = target.clone();
        nan[5] = f64::NAN;
        move_to(&mut l, 5, &nan).unwrap_err();
        assert_eq!(l.jog().unwrap().target, None, "nothing held");
        move_to(&mut l, 6, &target).unwrap();
    }

    // A joint that does not follow latches a go-to as it does a jog: held
    // where it is, the go-to over.
    #[test]
    fn a_blocked_joint_latches_a_go_to() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        let mut target = q_now(&mut l);
        target[0] += 0.6;
        let e = go_for(&mut l, 1, &target, 2.0).unwrap_err();
        assert!(e.contains("clear it first"), "{e}");
        let jog = l.jog().unwrap();
        assert!(jog.latched.is_some());
        assert_eq!(jog.target, None);
        assert!(!l.is_enabled(), "held by the latch, not under torque on");
    }

    /// The gate's last goal against the pose read now, degrees, per joint.
    fn anchor_gap(l: &mut LinkState) -> f64 {
        let q = l.read().unwrap().q.unwrap();
        let last = l.gate.as_ref().unwrap().monitor.last().to_vec();
        last.iter()
            .zip(&q)
            .map(|(a, b)| (a - b).abs().to_degrees())
            .fold(0.0, f64::max)
    }

    // Requests are served several per loop: torque off and on again, or a
    // check started and ended, between two ticks still end the press and
    // re-anchor the gate where the arm is (a jog's last goal is ahead of the
    // arm by its lag; a check leaves it limp).
    #[test]
    fn a_torque_change_between_two_ticks_ends_the_press_and_re_anchors() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        hold_for(&mut l, 1, 0, 1, 0.4).unwrap();
        assert!(
            anchor_gap(&mut l) > 1.0,
            "a lag to lose: {}",
            anchor_gap(&mut l)
        );
        ok(&mut l, HwRequest::TorqueOff);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert!(anchor_gap(&mut l) < 0.2, "{}", anchor_gap(&mut l));
        // a check started and ended in one batch
        press(&mut l, 2, 0, 1).unwrap();
        tick(&mut l, 5);
        ok(&mut l, HwRequest::CheckStart);
        assert_eq!(l.jog().unwrap().joint, None, "ended by the check itself");
        ok(&mut l, HwRequest::CheckEnd);
        ok(&mut l, HwRequest::TorqueOn);
        let d = deg(&arm);
        tick(&mut l, 20);
        assert_eq!(l.jog().unwrap().joint, None);
        assert_still(d, deg(&arm), None, 0.3);
        assert_eq!(press(&mut l, 2, 0, 1).unwrap_err(), HOLD_OVER);
        // torque on again while jogging: the press ends there too
        press(&mut l, 3, 0, 1).unwrap();
        tick(&mut l, 5);
        ok(&mut l, HwRequest::TorqueOn);
        assert_eq!(l.jog().unwrap().joint, None);
    }

    // Ending the session right after letting go: the arm is held where it
    // is, not left to finish its lag at the servos' top speed.
    #[test]
    fn the_session_ending_just_after_a_jog_holds_the_arm_where_it_is() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        hold_for(&mut l, 1, 0, 1, 0.4).unwrap();
        ok(&mut l, HwRequest::JogRelease { hold: 1 });
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() > 10, "a lag to lose: {s:?}");
        assert_eq!(l.close(), None);
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "{s:?}");
        assert_eq!(goal_speeds(&arm), [0; 6]);
    }

    // The gate holds every goal to its own cap over the tick's time: a jog
    // asking more (its speed left higher by a speed change cut off part-way)
    // goes no faster than the cap.
    #[test]
    fn the_gate_holds_a_faster_jog_to_its_cap() {
        let (arm, mut l) = jog_link();
        ok(&mut l, HwRequest::JogSpeed { deg_per_s: 90.0 });
        let g = l.gate.as_mut().unwrap();
        g.monitor.set_ceiling(Some(10f64.to_radians())).unwrap();
        let d = deg(&arm);
        hold_for(&mut l, 1, 0, 1, 1.0).unwrap();
        let moved = deg(&arm)[0] - d[0];
        assert!((8.0..11.0).contains(&moved), "{moved}°");
    }

    // A hold refused or let go of while there is no gate (calibrating), or
    // before a calibration made a new one, stays over with the new gate.
    #[test]
    fn a_hold_over_stays_over_across_calibrations() {
        let (_, mut l) = jog_link();
        // ended by the heartbeat: only the jog knew it
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 35);
        assert_eq!(l.jog().unwrap().joint, None);
        ok(&mut l, HwRequest::CalibrateStart);
        ok(&mut l, HwRequest::CalibrateCancel);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert_eq!(press(&mut l, 1, 0, 1).unwrap_err(), HOLD_OVER);
        // refused, and let go of, with no gate at all
        ok(&mut l, HwRequest::CalibrateStart);
        press(&mut l, 2, 0, 1).unwrap_err();
        ok(&mut l, HwRequest::JogRelease { hold: 3 });
        ok(&mut l, HwRequest::CalibrateCancel);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        for hold in 1..=3 {
            assert_eq!(press(&mut l, hold, 0, 1).unwrap_err(), HOLD_OVER, "{hold}");
        }
        press(&mut l, 4, 0, 1).unwrap();
    }

    // A jog latch outlives its gate and its session until Clear: the next gate
    // (a calibration's, a reconnect's) is latched again, holding nothing, so
    // Clear only unlatches and turns nothing on or off.
    #[test]
    fn a_jog_latch_is_kept_for_the_next_gate_until_cleared() {
        let memo: LatchMemo = Default::default();
        let (arm, cal, l) = arm_link(None);
        let mut l = l.remembering_latch(memo.clone());
        l.set_model_limits(so101_limits());
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        let why = l.jog().unwrap().latched.unwrap();
        // a new gate in the session, as a calibration makes: latched again
        l.reset_gate();
        tick(&mut l, 1);
        assert_eq!(l.jog().unwrap().latched.as_deref(), Some(why.as_str()));
        assert_eq!(l.close(), None);
        assert_eq!(memo.lock().unwrap().as_deref(), Some(why.as_str()));
        drop(l);
        // the next session: latched from its first gate, presses refused
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut l = LinkState::new(Link::Arm(b), Some(arm.clone()), None, None)
            .remembering_latch(memo.clone());
        l.set_model_limits(so101_limits());
        tick(&mut l, 1);
        assert_eq!(l.jog().unwrap().latched.as_deref(), Some(why.as_str()));
        let e = press(&mut l, 2, 0, -1).unwrap_err();
        assert!(e.ends_with("clear it first"), "{e}");
        let offs = || {
            (0..6)
                .map(|i| arm.snapshot(i).torque_offs)
                .collect::<Vec<_>>()
        };
        let before = (offs(), limp(&arm));
        l.serve(HwRequest::JogClear, true).unwrap();
        assert_eq!(l.jog().unwrap().latched, None);
        assert!(!l.is_enabled());
        assert_eq!((offs(), limp(&arm)), before, "nothing turned on or off");
        assert_eq!(*memo.lock().unwrap(), None, "cleared for good");
        // without a gate the memory stays as it is
        l.reset_gate();
        *memo.lock().unwrap() = Some(why.clone());
        assert_eq!(l.close(), None);
        assert_eq!(memo.lock().unwrap().as_deref(), Some(why.as_str()));
    }

    // A latch kept for the next session holds the arm there first, as a latch
    // does: a servo left pushing at its last goal (its own hold failed as the
    // session before ended) stops, and nothing is turned on. A failed hold is
    // tried again, and Clear then only unlatches.
    #[test]
    fn a_kept_latch_holds_the_arm_at_the_next_gate() {
        let memo: LatchMemo = Default::default();
        let (arm, cal, l) = arm_link(None);
        let mut l = l.remembering_latch(memo.clone());
        l.set_model_limits(so101_limits());
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        let mut k = 0;
        while arm.snapshot(0).goal - arm.snapshot(0).present < 50 {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick(&mut l, 1);
            k += 1;
            assert!(k < 100, "{:?}", arm.snapshot(0));
        }
        // deaf from here: its goals and the latch's hold miss it
        k = 0;
        while l.jog().unwrap().latched.is_none() {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick_deaf(&mut l, &arm, 0);
            k += 1;
            assert!(k < 100);
        }
        let why = l.jog().unwrap().latched.unwrap();
        let own = why
            .split_once("; holding it failed")
            .expect(&why)
            .0
            .to_string();
        // the session ends with it still deaf: left pushing
        arm.set_mute(0, true);
        l.close();
        drop(l);
        arm.set_mute(0, false);
        assert_eq!(memo.lock().unwrap().as_deref(), Some(own.as_str()));
        let s = arm.snapshot(0);
        assert!(s.goal - s.present > 40, "left pushing: {s:?}");
        // the next session: its first gate's hold misses it too, then holds
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut l = LinkState::new(Link::Arm(b), Some(arm.clone()), None, None)
            .remembering_latch(memo.clone());
        l.set_model_limits(so101_limits());
        tick_deaf(&mut l, &arm, 0);
        let j = l.jog().unwrap();
        assert!(j.latched.unwrap().ends_with(": trying again"));
        assert!(!j.held);
        // Clear waits for the hold, and no motor is said to have let go
        let e = l.serve(HwRequest::JogClear, true).unwrap_err();
        assert!(e.starts_with("its hold still fails: "), "{e}");
        // a check that cannot start leaves the hold still tried
        arm.set_mute(0, true);
        l.serve(HwRequest::CheckStart, true).unwrap_err();
        arm.set_mute(0, false);
        assert!(l.check.is_none());
        tick(&mut l, 40);
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held: {s:?}");
        let j = l.jog().unwrap();
        assert_eq!(j.latched.as_deref(), Some(own.as_str()));
        assert!(j.held);
        assert!(!l.is_enabled());
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(!l.is_enabled(), "Clear turned nothing on");
        assert_eq!(l.jog().unwrap().latched, None);
    }

    // A kept latch's hold at a connect to an arm another program holds, a
    // turn kept in one servo pushing it into its stop (#67's take-over
    // refuses this arm): goal = present moves nothing, and stops the push.
    #[test]
    fn a_kept_latch_holds_an_arm_held_by_another_program_without_moving_it() {
        let memo: LatchMemo = Default::default();
        let (arm, cal, l) = arm_link(None);
        drop(l);
        *memo.lock().unwrap() = Some("joint 1 is 12.0° from where it was sent".into());
        let at = arm.snapshot(1);
        let mut p = caliper::hal::FeetechBus::virtual_so101(&arm);
        p.set_torque(false).unwrap();
        let off = p.read_register(2, "homing_offset").unwrap();
        p.write_register(2, "homing_offset", 0).unwrap();
        arm.hand_to(1, 0.0, 60.0);
        arm.step(1.0);
        p.write_register(2, "homing_offset", off).unwrap();
        arm.hand_to(1, at.joint_deg, 60.0);
        arm.step(1.0);
        arm.let_go(1);
        p.set_torque(true).unwrap();
        arm.step(1.0);
        let before = arm.snapshot(1);
        assert!(before.goal - before.present > 500, "pushing: {before:?}");
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut l = LinkState::new(Link::Arm(b), Some(arm.clone()), None, None)
            .remembering_latch(memo.clone());
        l.set_model_limits(so101_limits());
        tick(&mut l, 1);
        arm.step(2.0);
        let after = arm.snapshot(1);
        assert!(
            (after.joint_deg - before.joint_deg).abs() < 0.5,
            "moved: {before:?} {after:?}"
        );
        assert_eq!(after.goal, after.present, "no longer pushing");
        assert!(after.torque_on, "nothing turned off");
        assert!(l.jog().unwrap().latched.is_some());
    }

    // A torque change while a latch's hold is tried again ends the retry, and
    // its "trying again" with it: the latch says (and keeps) its own words.
    #[test]
    fn a_retry_ended_by_a_torque_change_leaves_the_latch_its_own_words() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 2.0);
        let mut k = 0;
        while arm.snapshot(0).goal - arm.snapshot(0).present < 50 {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick(&mut l, 1);
            k += 1;
            assert!(k < 100, "{:?}", arm.snapshot(0));
        }
        k = 0;
        while l.jog().unwrap().latched.is_none() {
            if k % 10 == 0 {
                press(&mut l, 1, 0, 1).unwrap();
            }
            tick_deaf(&mut l, &arm, 0);
            k += 1;
            assert!(k < 100);
        }
        let why = l.jog().unwrap().latched.unwrap();
        let own = why
            .split_once("; holding it failed")
            .expect(&why)
            .0
            .to_string();
        ok(&mut l, HwRequest::TorqueOff);
        assert_eq!(l.jog().unwrap().latched.as_deref(), Some(own.as_str()));
        let memo: LatchMemo = Default::default();
        l.latch_memo = Some(memo.clone());
        l.close();
        assert_eq!(memo.lock().unwrap().as_deref(), Some(own.as_str()));
    }

    // Clear after a latch: the torque goes on again only if the latch still
    // holds the arm (not after a torque off, whatever the flags read), and a
    // torque on that fails leaves it latched.
    #[test]
    fn clear_takes_the_arm_back_only_from_the_latch() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        assert!(l.jog().unwrap().latched.is_some());
        ok(&mut l, HwRequest::TorqueOff);
        // torque flags not known count as holding: still no torque on
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(limp(&arm));
        assert!(!l.is_enabled());
        assert_eq!(l.jog().unwrap().latched, None);
        // latched again, then a motor gone when Clear tries
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        hold_for(&mut l, 2, 0, 1, 2.0).unwrap_err();
        assert!(l.jog().unwrap().latched.is_some());
        arm.set_mute(3, true);
        l.serve(HwRequest::JogClear, true).unwrap_err();
        assert!(
            l.jog().unwrap().latched.is_some(),
            "kept: the arm was not taken back"
        );
        arm.set_mute(3, false);
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(l.is_enabled());
    }

    // A motor whose torque went off by itself (an overload trip) stops the
    // jog, and presses are refused: no goal drives it on again.
    #[test]
    fn a_motor_that_let_go_stops_the_jog() {
        let (_, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 5);
        l.step(0.01).unwrap();
        let q = l.read().unwrap().q.unwrap();
        l.jog_tick(0.01, &q, false);
        assert_eq!(l.jog().unwrap().joint, None);
        let e = press(&mut l, 2, 0, 1).unwrap_err();
        assert!(e.contains("torque went off"), "{e}");
    }

    // A press still held when its gate goes (a calibration started, a new
    // backend) is over with it: its heartbeats move nothing afterwards.
    #[test]
    fn a_press_held_when_its_gate_goes_stays_over() {
        let (_, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 5);
        ok(&mut l, HwRequest::CalibrateStart);
        ok(&mut l, HwRequest::CalibrateCancel);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert_eq!(press(&mut l, 1, 0, 1).unwrap_err(), HOLD_OVER);
        press(&mut l, 2, 0, 1).unwrap();
    }

    // The torque flags are read again after every request: a torque on counts
    // for the press right behind it, before the next tick.
    #[test]
    fn a_torque_on_counts_for_the_press_right_behind_it() {
        let (_, mut l) = jog_link();
        ok(&mut l, HwRequest::TorqueOff);
        l.step(0.01).unwrap();
        let q = l.read().unwrap().q.unwrap();
        l.jog_tick(0.01, &q, false);
        ok(&mut l, HwRequest::TorqueOn);
        l.set_all_hold(true);
        press(&mut l, 1, 0, 1).unwrap();
    }

    // A motor that lets go while the jog is latched (an overload trip): Clear
    // takes nothing back, the tripped motor stays off, the latch goes.
    #[test]
    fn clear_does_not_take_back_a_motor_that_let_go() {
        let (arm, mut l) = jog_link();
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 5.0);
        hold_for(&mut l, 1, 0, 1, 2.0).unwrap_err();
        assert!(l.jog().unwrap().latched.is_some());
        // motor 4 trips: it boots again with its torque off
        arm.set_plugged(3, false);
        arm.set_plugged(3, true);
        assert!(!arm.snapshot(3).torque_on);
        l.set_all_hold(false);
        l.serve(HwRequest::JogClear, true).unwrap();
        assert!(!arm.snapshot(3).torque_on, "taken back by Clear");
        assert!(!l.is_enabled());
        assert_eq!(l.jog().unwrap().latched, None);
    }

    // Limits that leave a joint no range: no gate, said in the notice and to
    // every press.
    #[test]
    fn a_gate_that_cannot_be_made_says_why() {
        let (_, _, mut l) = arm_link(None);
        l.set_model_limits(vec![Some((0.0, 0.01)); 6]);
        ok(&mut l, HwRequest::TorqueOn);
        tick(&mut l, 1);
        assert!(l.jog().is_none());
        let n = l.notice().unwrap();
        assert!(n.contains("jogging is off"), "{n}");
        let e = press(&mut l, 1, 0, 1).unwrap_err();
        assert!(e.contains("jogging is off"), "{e}");
    }

    // Torque off, a calibration and the end of the session give the servos
    // their top speed back (a cap left in them would slow whatever drives
    // them next); torque on writes the cap again.
    #[test]
    fn the_servos_get_their_top_speed_back() {
        let (arm, mut l) = jog_link();
        assert!(goal_speeds(&arm).iter().all(|&s| s > 0));
        ok(&mut l, HwRequest::TorqueOff);
        assert_eq!(goal_speeds(&arm), [0; 6]);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(goal_speeds(&arm).iter().all(|&s| s > 0));
        ok(&mut l, HwRequest::CalibrateStart);
        assert_eq!(goal_speeds(&arm), [0; 6]);
        ok(&mut l, HwRequest::CalibrateCancel);
        tick(&mut l, 1);
        assert_eq!(l.jog().unwrap().latched, None);
        ok(&mut l, HwRequest::TorqueOn);
        assert!(goal_speeds(&arm).iter().all(|&s| s > 0));
        // the session ending mid-jog: held where it is, at top speed
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 20);
        assert_eq!(l.close(), None);
        assert_eq!(goal_speeds(&arm), [0; 6]);
        let s = arm.snapshot(0);
        assert!((s.goal - s.present).abs() <= 2, "held where it is: {s:?}");
    }

    // A calibration started mid-jog: the jogged joint's goal is brought to
    // where it is before the servos get their top speed back (a goal left
    // ahead of it would be run to at full speed until the torque goes off).
    #[test]
    fn a_calibration_started_mid_jog_holds_before_it_uncaps() {
        let (arm, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 20);
        let at = arm.snapshot(0);
        assert!(at.goal - at.present > 5, "the goal leads: {at:?}");
        ok(&mut l, HwRequest::CalibrateStart);
        assert_eq!(goal_speeds(&arm), [0; 6]);
        // the goal register as the hold left it (the calibration then moves
        // the homing offset, so the present reads otherwise)
        let s = arm.snapshot(0);
        assert!(
            (s.goal - at.present).abs() <= 2,
            "held at {} before the cap went: {s:?}",
            at.present
        );
    }

    // A hold that fails as the session ends leaves the cap in: the goal left
    // ahead of the jogged joint is not run to at full speed.
    #[test]
    fn a_failed_hold_at_the_end_leaves_the_cap_in() {
        // the answers a failing hold uses up, counted on a twin
        let used = {
            let (arm, mut l) = jog_link();
            press(&mut l, 1, 0, 1).unwrap();
            tick(&mut l, 20);
            let before = arm.stats().corrupted;
            arm.corrupt_next(100_000);
            let Some(Link::Arm(b)) = l.link.as_mut() else {
                panic!("an arm")
            };
            assert!(b.disable().is_err());
            arm.corrupt_next(0);
            (arm.stats().corrupted - before) as u32
        };
        let (arm, mut l) = jog_link();
        press(&mut l, 1, 0, 1).unwrap();
        tick(&mut l, 20);
        arm.corrupt_next(used);
        l.close();
        assert!(
            goal_speeds(&arm).iter().all(|&s| s > 0),
            "{:?}",
            goal_speeds(&arm)
        );
    }

    #[test]
    fn a_calibration_runs_through_and_is_kept_in_a_file_at_once() {
        let dir = temp_dir("finish");
        let (arm, old, l) = arm_link(Some(dir.clone()));
        // the app's record starts out wrong: only the session can make it right
        let wrong = another_calibration();
        assert_ne!(wrong, old);
        let cache: VirtualCache =
            std::sync::Arc::new(std::sync::Mutex::new(Some((arm.clone(), wrong))));
        let mut l = l.keeping(cache.clone());
        ok(&mut l, HwRequest::CalibrateStart);
        assert_eq!(l.link_name(), "calibrating");
        assert!(limp(&arm));
        assert!(l.read().unwrap().q.is_none(), "no pose while calibrating");
        assert!(!l.calib().unwrap().middle_set);
        hand_all(&mut l, HandTo::Middle);
        ok(&mut l, HwRequest::CalibrateMiddle);
        assert!(l.calib().unwrap().middle_set);
        let e = refused(&mut l, HwRequest::CalibrateFinish { stamp: "x".into() });
        assert!(e.contains("did not move"), "{e}");
        hand_all(&mut l, HandTo::Low);
        hand_all(&mut l, HandTo::High);
        let rows = l.calib().unwrap().rows.unwrap();
        for (i, r) in rows.iter().enumerate().filter(|(i, _)| *i != WRIST_ROLL) {
            assert!(r.max - r.min > 1000, "{i}: {r:?}");
        }
        ok(
            &mut l,
            HwRequest::CalibrateFinish {
                stamp: "20261207-2300".into(),
            },
        );
        assert_eq!(l.link_name(), "arm");
        assert!(l.calib().is_none());
        assert!(l.unsaved());
        let file = PathBuf::from(l.file().unwrap());
        assert_eq!(file, dir.join("so101-20261207-2300.json"));
        let new = held(&l);
        assert!(holds(&arm, &new));
        assert_eq!(
            cache.lock().unwrap().as_ref().unwrap().1,
            new,
            "the app knows"
        );
        assert_eq!(load(&file).unwrap(), new);
        // the arm it became holds
        ok(&mut l, HwRequest::TorqueOn);
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
        // saved where the user chose: no longer unsaved
        let chosen = dir.join("mine.json");
        ok(
            &mut l,
            HwRequest::CalibrationSave {
                path: chosen.clone(),
            },
        );
        assert!(!l.unsaved());
        assert_eq!(l.file().unwrap(), chosen.display().to_string());
        assert_eq!(load(&chosen).unwrap(), new);
    }

    // Stop while calibrating: the motors get their calibration back, their
    // turn counts cleared (the shoulder lift was moved across its encoder's
    // zero), the arm stays limp and latched; cleared, it holds where it is.
    #[test]
    fn stop_mid_calibration_gives_the_motors_back_their_calibration() {
        let (arm, old, mut l) = arm_link(None);
        start_recording(&mut l);
        ok(
            &mut l,
            HwRequest::Hand {
                slot: 1,
                to: HandTo::High,
            },
        );
        run_for(&mut l, 1.5);
        assert_ne!(
            arm.snapshot(1).turns,
            0,
            "the lift crossed its encoder's zero"
        );
        ok(&mut l, HwRequest::Stop);
        assert_eq!(l.link_name(), "arm");
        assert!(l.is_estopped());
        assert!(
            matches!(&l.link, Some(Link::Arm(b)) if b.is_estopped()),
            "the backend made anew keeps the latch"
        );
        assert!(holds(&arm, &old));
        assert_eq!(arm.snapshot(1).turns, 0, "the retained turn was cleared");
        assert!(limp(&arm), "a limp arm stays limp");
        let e = refused(&mut l, HwRequest::TorqueOn);
        assert!(e.contains("Stop"), "{e}");
        let e = refused(&mut l, HwRequest::CalibrateStart);
        assert!(e.contains("Stop"), "{e}");
        let e = refused(&mut l, HwRequest::CheckStart);
        assert!(e.contains("Stop"), "{e}");
        ok(&mut l, HwRequest::LetGo { slot: 1 });
        ok(&mut l, HwRequest::ClearStop);
        let at = arm.joint_deg(1);
        ok(&mut l, HwRequest::TorqueOn);
        run_for(&mut l, 1.0);
        let now = arm.joint_deg(1);
        assert!(
            (now - at).abs() < 1.0,
            "the lift ran from {at:.1}° to {now:.1}°"
        );
    }

    #[test]
    fn cancel_and_the_session_ending_give_the_old_calibration_back() {
        for cancel in [true, false] {
            let (arm, old, mut l) = arm_link(None);
            start_recording(&mut l);
            hand_all(&mut l, HandTo::Low);
            assert!(!holds(&arm, &old), "the recording changed the motors");
            if cancel {
                ok(&mut l, HwRequest::CalibrateCancel);
                assert_eq!(l.link_name(), "arm");
                assert!(l.notice().is_none());
            } else {
                assert_eq!(l.close(), None);
            }
            assert!(holds(&arm, &old), "cancel: {cancel}");
            assert!(limp(&arm));
            assert_eq!(held(&l), old);
        }
    }

    // A restore that fails leaves an uncalibrated arm and says so; writing the
    // saved file to the motors makes it the arm again.
    #[test]
    fn a_failed_restore_leaves_it_uncalibrated_until_its_file_is_written() {
        let dir = temp_dir("write");
        std::fs::create_dir_all(&dir).unwrap();
        let (arm, old, mut l) = arm_link(None);
        start_recording(&mut l);
        arm.set_mute(3, true);
        ok(&mut l, HwRequest::CalibrateCancel);
        assert_eq!(l.link_name(), "uncalibrated");
        assert!(l.notice().unwrap().contains("uncalibrated"));
        arm.set_mute(3, false);
        let e = refused(&mut l, HwRequest::TorqueOn);
        assert!(e.contains("calibrate"), "{e}");
        let file = dir.join("arm.json");
        old.to_calibration().save(&file).unwrap();
        let e = l
            .serve(HwRequest::CalibrationWrite { path: file.clone() }, true)
            .unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        let cache: VirtualCache =
            std::sync::Arc::new(std::sync::Mutex::new(Some((arm.clone(), old))));
        // what the app held before is long gone from the motors
        let mut l = l.keeping(cache.clone());
        cache.lock().unwrap().as_mut().unwrap().1 = another_calibration();
        assert_ne!(cache.lock().unwrap().as_ref().unwrap().1, old);
        ok(&mut l, HwRequest::CalibrationWrite { path: file.clone() });
        assert_eq!(l.link_name(), "arm");
        assert_eq!(
            cache.lock().unwrap().as_ref().unwrap().1,
            old,
            "the app knows"
        );
        assert!(holds(&arm, &old));
        assert_eq!(l.file().unwrap(), file.display().to_string());
        assert!(!l.unsaved());
        ok(&mut l, HwRequest::TorqueOn);
    }

    // A start that fails part-way (the first motor's factory calibration
    // written, the second's write never answered) is undone: the arm again,
    // holding what it held.
    #[test]
    fn a_start_that_fails_part_way_is_undone() {
        let (arm, old, mut l) = arm_link(None);
        // the hold and the speed cap read (18 answers), torque off and the
        // operating mode (12), the first motor's three factory writes; then
        // the second's homing write, three tries
        arm.corrupt_after(33, 3);
        refused(&mut l, HwRequest::CalibrateStart);
        assert_eq!(l.link_name(), "arm");
        assert!(holds(&arm, &old));
        assert!(l.notice().is_none());
    }

    // A start that fails and cannot be undone leaves an uncalibrated arm,
    // saying so; the link is never lost.
    #[test]
    fn a_start_that_cannot_be_undone_leaves_it_uncalibrated() {
        let (arm, _, mut l) = arm_link(None);
        arm.set_mute(2, true);
        refused(&mut l, HwRequest::CalibrateStart);
        assert_eq!(l.link_name(), "uncalibrated");
        assert!(l.notice().unwrap().contains("uncalibrated"));
        arm.set_mute(2, false);
        l.read().unwrap();
    }

    // A notice stays until what it says stops being true: another request
    // does not clear it before the UI has seen it.
    #[test]
    fn a_notice_stays_until_it_no_longer_holds() {
        let dir = temp_dir("notice");
        std::fs::create_dir_all(&dir).unwrap();
        let (arm, old, mut l) = arm_link(None);
        start_recording(&mut l);
        arm.set_mute(3, true);
        ok(&mut l, HwRequest::CalibrateCancel);
        arm.set_mute(3, false);
        ok(&mut l, HwRequest::LetGo { slot: 1 });
        refused(&mut l, HwRequest::TorqueOn);
        assert!(l.notice().unwrap().contains("uncalibrated"));
        let file = dir.join("arm.json");
        old.to_calibration().save(&file).unwrap();
        ok(&mut l, HwRequest::CalibrationWrite { path: file });
        assert!(l.notice().is_none(), "calibrated again");
    }

    // Leaving a calibration with nothing to give back (the arm came
    // uncalibrated), or with the give-back failing, still clears the turn a
    // joint kept from crossing its encoder's zero: another tool's first goal
    // would drive it a whole turn (#5324).
    // An undo that fails mid-session (a cancel here) is said again when the
    // session ends, whatever ends it; an arm that connected uncalibrated and
    // stayed so ends plainly; a calibration given back ends plainly.
    #[test]
    fn a_failed_undo_is_said_again_at_the_end() {
        let (arm, _, mut l) = arm_link(None);
        start_recording(&mut l);
        arm.corrupt_next(100);
        let _ = l.serve(HwRequest::CalibrateCancel, false);
        assert_eq!(l.link_name(), "uncalibrated");
        let end = l.close().expect("said at the end");
        assert!(end.starts_with(LEFT_UNCALIBRATED), "{end}");
        // calibrated again in the same session: the end is plain
        arm.corrupt_next(0);
        start_recording(&mut l);
        hand_all(&mut l, HandTo::Low);
        hand_all(&mut l, HandTo::High);
        ok(&mut l, HwRequest::CalibrateFinish { stamp: "x".into() });
        assert_eq!(l.link_name(), "arm");
        assert_eq!(l.close(), None);

        let arm = VirtualArm::so101();
        let mut l = LinkState::new(
            Link::Uncalibrated(FeetechBus::virtual_so101(&arm)),
            Some(arm.clone()),
            None,
            None,
        );
        assert_eq!(l.close(), None);

        let (_, _, mut l) = arm_link(None);
        start_recording(&mut l);
        ok(&mut l, HwRequest::CalibrateCancel);
        assert_eq!(l.link_name(), "arm");
        assert_eq!(l.close(), None);
    }

    #[test]
    fn leaving_a_calibration_clears_the_turns_whatever_else_fails() {
        for mute in [None, Some(3)] {
            let arm = VirtualArm::so101();
            let cal = calibrate_virtual(&arm).unwrap();
            let link = match mute {
                // nothing to give back
                None => Link::Uncalibrated(FeetechBus::virtual_so101(&arm)),
                Some(_) => Link::Arm(FeetechBackend::virtual_so101(&arm, cal).unwrap()),
            };
            let mut l = LinkState::new(link, Some(arm.clone()), None, None);
            start_recording(&mut l);
            ok(
                &mut l,
                HwRequest::Hand {
                    slot: 1,
                    to: HandTo::High,
                },
            );
            run_for(&mut l, 1.5);
            assert_ne!(
                arm.snapshot(1).turns,
                0,
                "the lift crossed its encoder's zero"
            );
            if let Some(m) = mute {
                arm.set_mute(m, true);
            }
            ok(&mut l, HwRequest::CalibrateCancel);
            assert_eq!(l.link_name(), "uncalibrated", "{mute:?}");
            assert_eq!(
                arm.snapshot(1).turns,
                0,
                "{mute:?}: the lift's turn was cleared"
            );
        }
    }

    // Dropping to uncalibrated leaves no file and nothing to save.
    #[test]
    fn an_arm_left_uncalibrated_has_no_file_and_nothing_unsaved() {
        let dir = temp_dir("stale");
        let (arm, _, mut l) = arm_link(Some(dir));
        start_recording(&mut l);
        hand_all(&mut l, HandTo::Low);
        hand_all(&mut l, HandTo::High);
        ok(&mut l, HwRequest::CalibrateFinish { stamp: "x".into() });
        assert!(l.unsaved() && l.file().is_some());
        start_recording(&mut l);
        arm.set_mute(3, true);
        ok(&mut l, HwRequest::CalibrateCancel);
        assert_eq!(l.link_name(), "uncalibrated");
        assert!(!l.unsaved());
        assert!(l.file().is_none());
    }

    // A middle that cannot be set ends the recording: no rows from before.
    #[test]
    fn a_middle_that_fails_leaves_no_rows_behind() {
        let (arm, _, mut l) = arm_link(None);
        start_recording(&mut l);
        hand_all(&mut l, HandTo::Low);
        assert!(l.calib().unwrap().rows.is_some());
        arm.set_mute(2, true);
        refused(&mut l, HwRequest::CalibrateMiddle);
        let c = l.calib().unwrap();
        assert!(!c.middle_set);
        assert!(c.rows.is_none());
    }

    // A check that failed part-way cannot be made final.
    #[test]
    fn a_failed_check_cannot_be_made_final() {
        let (arm, _, mut l) = arm_link(None);
        ok(&mut l, HwRequest::CheckStart);
        arm.set_mute(2, true);
        l.sample();
        arm.set_mute(2, false);
        assert!(l.check().unwrap().error.is_some());
        let e = refused(&mut l, HwRequest::CheckDone);
        assert!(e.contains("start it again"), "{e}");
        assert!(!l.check().unwrap().final_);
        ok(&mut l, HwRequest::CheckEnd);
    }

    // The session ending with a calibration it cannot undo says so.
    #[test]
    fn ending_with_a_calibration_it_cannot_undo_says_so() {
        let (arm, _, mut l) = arm_link(None);
        start_recording(&mut l);
        arm.set_mute(0, true);
        assert!(l.close().unwrap().contains("uncalibrated"));
    }

    #[test]
    fn the_check_runs_on_a_limp_arm_and_ends() {
        let (arm, _, mut l) = arm_link(None);
        ok(&mut l, HwRequest::TorqueOn);
        ok(&mut l, HwRequest::CheckStart);
        assert!(limp(&arm));
        let e = refused(&mut l, HwRequest::TorqueOn);
        assert!(e.contains("check"), "{e}");
        let e = refused(&mut l, HwRequest::CheckStart);
        assert!(e.contains("under way"), "{e}");
        hand_all(&mut l, HandTo::Low);
        hand_all(&mut l, HandTo::High);
        let live = l.check().unwrap();
        assert!(!live.final_);
        for (i, r) in live.rows.iter().enumerate() {
            assert!(r.low.reached && r.high.reached, "{i}: {r:?}");
        }
        ok(&mut l, HwRequest::CheckDone);
        let fin = l.check().unwrap();
        assert!(fin.final_);
        for (i, r) in fin
            .rows
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != WRIST_ROLL)
        {
            for s in [&r.low, &r.high] {
                assert!(s.error_deg.unwrap().abs() < 3.0, "{i}: {r:?}");
            }
        }
        // final: the arm moving on, or a reading failing, no longer changes it
        hand_all(&mut l, HandTo::Middle);
        arm.set_mute(2, true);
        for _ in 0..3 {
            l.sample();
        }
        arm.set_mute(2, false);
        assert_eq!(l.check().unwrap(), fin);
        ok(&mut l, HwRequest::CheckEnd);
        assert!(l.check().is_none());
        ok(&mut l, HwRequest::TorqueOn);
    }

    // A joint that wraps while recording ends the recording: set the middle
    // again.
    #[test]
    fn a_wrap_while_recording_asks_for_the_middle_again() {
        let (_, _, mut l) = arm_link(None);
        ok(&mut l, HwRequest::CalibrateStart);
        // the "middle" set with the pan at its low stop: its travel to the high
        // one is more than half a turn
        hand_all(&mut l, HandTo::Low);
        ok(&mut l, HwRequest::CalibrateMiddle);
        ok(
            &mut l,
            HwRequest::Hand {
                slot: 0,
                to: HandTo::High,
            },
        );
        run_for(&mut l, 2.5);
        let c = l.calib().unwrap();
        assert!(!c.middle_set);
        assert!(c.error.unwrap().contains("wrapped"));
        assert!(c.rows.is_none());
        let e = refused(&mut l, HwRequest::CalibrateFinish { stamp: "x".into() });
        assert!(e.contains("middle"), "{e}");
    }

    #[test]
    fn a_failed_autosave_says_so_and_leaves_it_unsaved() {
        // a file where the folder should be
        let dir = temp_dir("blocked");
        std::fs::write(&dir, b"").unwrap();
        let (_, _, mut l) = arm_link(Some(dir));
        start_recording(&mut l);
        hand_all(&mut l, HandTo::Low);
        hand_all(&mut l, HandTo::High);
        ok(&mut l, HwRequest::CalibrateFinish { stamp: "x".into() });
        assert_eq!(l.link_name(), "arm");
        assert!(l.file().is_none());
        assert!(l.unsaved());
        assert!(l.notice().unwrap().contains("save it"));
    }

    #[test]
    fn what_each_link_refuses() {
        let (_, _, mut l) = arm_link(None);
        for (req, why) in [
            (HwRequest::CalibrateMiddle, "start a calibration"),
            (HwRequest::CalibrateCancel, "no calibration"),
            (HwRequest::CheckDone, "no check"),
            (
                HwRequest::CalibrationWrite {
                    path: "/x.json".into(),
                },
                "uncalibrated",
            ),
            (
                HwRequest::Hand {
                    slot: 4,
                    to: HandTo::Low,
                },
                "no stops",
            ),
            (
                HwRequest::Hand {
                    slot: 6,
                    to: HandTo::Middle,
                },
                "no joint 6",
            ),
        ] {
            let e = refused(&mut l, req.clone());
            assert!(e.contains(why), "{req:?}: {e}");
        }
        ok(&mut l, HwRequest::CalibrateStart);
        for (req, why) in [
            (HwRequest::TorqueOn, "calibration first"),
            (HwRequest::Doctor, "calibration first"),
            (HwRequest::CalibrateStart, "under way"),
            (HwRequest::CheckStart, "calibrate"),
            (
                HwRequest::CalibrationSave {
                    path: "/x.json".into(),
                },
                "calibrate first",
            ),
        ] {
            let e = refused(&mut l, req.clone());
            assert!(e.contains(why), "{req:?}: {e}");
        }
        // a real arm has no hand
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let mut real = LinkState::new(Link::Arm(b), None, None, None);
        let e = refused(
            &mut real,
            HwRequest::Hand {
                slot: 0,
                to: HandTo::Low,
            },
        );
        assert!(e.contains("yourself"), "{e}");
    }
}
