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
    diagnose, CalibrationCheck, Calibrator, FeetechBackend, FeetechBus, JointCheck, RangeRow,
    RobotBackend, ServoReading, So101Calibration, StopCheck, VirtualArm, SO101_MOTORS,
};
use serde::{Deserialize, Serialize};

use crate::hw::{findings_dto, HwFindingDto, HwRequest, Reply};

/// The wrist roll's slot: it has no stops (LeRobot gives it the whole encoder).
const WRIST_ROLL: usize = 4;
/// Where the virtual hand takes a joint for "low"/"high", degrees from its
/// middle: past every stop the virtual SO-101 has, so the stop is what stops it.
const HAND_PAST_DEG: f64 = 150.0;
/// The virtual hand's speed, about a person's.
const HAND_DEG_PER_S: f64 = 150.0;

/// Said when a calibration cut off part-way could not be undone.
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

pub(crate) struct LinkState {
    /// `None` only for the length of a move between links.
    link: Option<Link>,
    latched: bool,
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
        }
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
        self.notice.clone()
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
            HwRequest::ClearStop => {
                self.latched = false;
                if let Link::Arm(b) = self.link() {
                    b.clear_estop().map_err(err)?;
                }
                Ok(Vec::new())
            }
            HwRequest::TorqueOn => match self.link() {
                _ if latched => refuse_latched(),
                Link::Arm(_) if checking => {
                    Err("end the calibration check first: it needs the arm limp".into())
                }
                Link::Arm(b) => b.enable().map(|()| Vec::new()).map_err(err),
                Link::Uncalibrated(_) => Err("calibrate the arm first".into()),
                Link::Calibrating { .. } => Err("finish or cancel the calibration first".into()),
            },
            HwRequest::TorqueOff => {
                match self.link() {
                    Link::Arm(b) => b.release_torque().map_err(err)?,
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
                let Link::Arm(b) = self.link() else {
                    return Err("calibrate the arm first".into());
                };
                let cal = *b.calibration();
                let inner = CalibrationCheck::start(b.bus_mut(), &cal).map_err(err)?;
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
        }
    }

    fn stop(&mut self) -> Reply {
        // latch first: whatever fails below, nothing is accepted after a Stop
        self.latched = true;
        self.check = None;
        if matches!(self.link(), Link::Calibrating { .. }) {
            self.abort_calibration();
        }
        match self.link() {
            // motors that hold keep holding where they are; a limp arm stays limp
            Link::Arm(b) => b.estop().map(|()| Vec::new()).map_err(err),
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
            Link::Arm(b) => {
                let prev = *b.calibration();
                (b.into_bus(), Some(prev))
            }
            Link::Uncalibrated(bus) => (bus, None),
        };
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
        if matches!(self.link, Some(Link::Calibrating { .. })) {
            self.abort_calibration();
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
        // torque off and the operating mode (12 answers), the first motor's
        // three factory writes; then the second's homing write, three tries
        arm.corrupt_after(15, 3);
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
