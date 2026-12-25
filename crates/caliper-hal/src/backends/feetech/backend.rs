//! The SO-101 as a [`RobotBackend`].

use std::collections::BTreeMap;
use std::time::Instant;

use super::watch::Watched;
use super::{
    ArmEvent, FeetechBus, SO101_IDS, SO101_MOTORS, STS3215_MODEL, ServoReading, So101Calibration,
    VirtualArm,
};
use crate::{Error, JointState, RobotBackend, SafetyBackend, check_finite, check_len};

/// The baud rate LeRobot's motor setup leaves an SO-101 at.
pub const SO101_BAUD: u32 = 1_000_000;

/// The acceleration LeRobot sets on every motor (in units of 100 steps/s²).
const ACCELERATION: i64 = 254;

/// The registers that change how a servo follows its goals.
pub(super) const SETTINGS: [&str; 10] = [
    "p_coefficient",
    "d_coefficient",
    "i_coefficient",
    "minimum_startup_force",
    "cw_dead_zone",
    "ccw_dead_zone",
    "max_torque_limit",
    "torque_limit",
    "acceleration",
    "goal_speed",
];

/// The largest goal speed the register holds (sign and magnitude, 15 bits).
const MAX_GOAL_SPEED: i64 = 32_767;

/// How far outside its calibrated range a joint may rest and still be enabled,
/// raw steps (about 4°). The servo's limits clamp its goal, so enabling a joint
/// outside them moves it to the nearer limit: a few steps, not across the arm.
const RANGE_SLACK: i64 = 45;

/// Steps a held joint may be found from where another backend left it (a
/// loaded joint's sag, the servo's deadband) for its hold to be taken over.
const TAKE_OVER_SLACK: i64 = 20;

/// An SO-101 (six STS3215 servos) as a [`RobotBackend`]. Positions are the SO-101
/// model's joint angles in radians, in joint order ([`SO101_MOTORS`]), through a
/// checked [`So101Calibration`] (its angle rule is provisional until checked on a
/// real arm).
///
/// - **Connecting only reads.** It checks that the six motors answer as STS3215s
///   and hold the calibration given. It never writes their EEPROM, never moves the
///   arm and never changes its torque.
/// - **[`enable`](RobotBackend::enable)** refuses a joint resting well outside its
///   calibrated range. It turns the torque off and clears the turn counts (RESET,
///   the fix for LeRobot issue #5324), then sets every goal to where the joint is,
///   checks every servo took it, and turns the torque on: the arm holds where it
///   is. If the torque was on, the arm is limp for the few milliseconds this takes
///   (a holding servo cannot prove it held throughout: an overheated one stops
///   driving with its torque flag still set).
/// - **[`estop`](RobotBackend::estop) and [`disable`](RobotBackend::disable) hold.**
///   Each holding servo's goal becomes where its joint is, checked, and its torque
///   stays on, so a holding arm does not fall; a limp servo stays limp (on an
///   STS3215 a goal turns the torque on). If the state read fails, it goes servo
///   by servo, holds those that answer and names the rest. Commands are refused
///   until [`enable`](RobotBackend::enable); after an e-stop,
///   [`clear_estop`](RobotBackend::clear_estop) is needed first.
/// - **[`release_torque`](Self::release_torque)** is the one way to let the arm go
///   limp. Dropping the backend leaves the motors as they are.
/// - **Commands** are clamped into each motor's calibrated range, the servos'
///   own position limits. Speed and workspace limits belong to the safety layer in
///   front of the backend ([`SafetyMonitor`](crate::SafetyMonitor)).
pub struct FeetechBackend {
    bus: FeetechBus,
    cal: So101Calibration,
    /// The virtual arm behind the bus, if it is one: stepped by `step(dt)`.
    arm: Option<VirtualArm>,
    enabled: bool,
    estopped: bool,
    q: [f64; 6],
    qd: [f64; 6],
    readings: Vec<ServoReading>,
    t: f64,
    tick: u64,
    /// The fastest a joint may turn, rad/s, as the servos' goal speed.
    speed_cap: Option<f64>,
    /// This backend's last enable cleared the turn counts, and nothing it did
    /// since let a motor go: an enable then keeps the torque on (fast path).
    held_since_reset: bool,
    /// The goal the arm holds, and who is told what it does.
    watched: Watched,
}

impl std::fmt::Debug for FeetechBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeetechBackend")
            .field("virtual", &self.arm.is_some())
            .field("enabled", &self.enabled)
            .field("estopped", &self.estopped)
            .field("q", &self.q)
            .finish()
    }
}

impl FeetechBackend {
    /// The SO-101 on the serial port at `path` (e.g. `/dev/ttyACM0`,
    /// `/dev/cu.usbmodem…`), at 1 Mbaud.
    pub fn open(path: &str, cal: So101Calibration) -> Result<Self, Error> {
        Self::connect(FeetechBus::open(path, SO101_BAUD, &SO101_IDS)?, cal, None)
    }

    /// A virtual SO-101. Its time advances with [`step`](RobotBackend::step), so it
    /// runs in model time, not wall time.
    pub fn virtual_so101(arm: &VirtualArm, cal: So101Calibration) -> Result<Self, Error> {
        Self::connect(FeetechBus::virtual_so101(arm), cal, Some(arm.clone()))
    }

    /// The SO-101 on a bus already open: one a calibration just finished on, say,
    /// so that the port is not let go of between the two. `arm` is the virtual
    /// arm behind a virtual bus (its time advances with
    /// [`step`](RobotBackend::step)), `None` for a real one. Checks the motors as
    /// [`open`](Self::open) does. Refused, the bus comes back with the reason,
    /// still open: the port is not let go of then either.
    pub fn on_bus(
        bus: FeetechBus,
        cal: So101Calibration,
        arm: Option<&VirtualArm>,
    ) -> Result<Self, (Error, Box<FeetechBus>)> {
        Self::connect_on(bus, cal, arm.cloned())
    }

    /// The bus back, to calibrate again, say. The motors are left as they are:
    /// holding, if the torque is on.
    pub fn into_bus(self) -> FeetechBus {
        self.bus
    }

    fn connect(
        bus: FeetechBus,
        cal: So101Calibration,
        arm: Option<VirtualArm>,
    ) -> Result<Self, Error> {
        Self::connect_on(bus, cal, arm).map_err(|(e, _)| e)
    }

    fn connect_on(
        mut bus: FeetechBus,
        cal: So101Calibration,
        arm: Option<VirtualArm>,
    ) -> Result<Self, (Error, Box<FeetechBus>)> {
        if let Err(e) = check_motors(&mut bus, &cal) {
            return Err((e, Box::new(bus)));
        }
        let mut b = FeetechBackend {
            bus,
            cal,
            arm,
            enabled: false,
            estopped: false,
            q: [0.0; 6],
            qd: [0.0; 6],
            readings: Vec::new(),
            t: 0.0,
            tick: 0,
            speed_cap: None,
            held_since_reset: false,
            watched: Watched::default(),
        };
        match b.read_raw() {
            Ok(_) => Ok(b),
            Err(e) => Err((e, Box::new(b.bus))),
        }
    }

    pub fn calibration(&self) -> &So101Calibration {
        &self.cal
    }

    /// Each servo's last reading: raw position and speed, load, voltage,
    /// temperature, alarms.
    pub fn readings(&self) -> &[ServoReading] {
        &self.readings
    }

    /// Tell `watch` everything the arm does from now on, whoever makes it do so:
    /// each reading, each goal that went out (a jog's, a program's, a hold's, a
    /// Stop's) and when it holds none. It begins with the goal held now. Called
    /// on the thread that drives the arm, so it must return at once. `None` ends
    /// it.
    pub fn watch(&mut self, watch: Option<Box<dyn FnMut(ArmEvent) + Send>>) {
        self.watched.set(watch);
    }

    /// [`command_joint_positions`](RobotBackend::command_joint_positions) for a
    /// goal that something in front of the backend has already limited:
    /// `requested` is what was asked for before that, for
    /// [`watch`](Self::watch).
    pub fn command_limited(&mut self, q: &[f64], requested: &[f64]) -> Result<(), Error> {
        check_len(q.len(), 6)?;
        check_len(requested.len(), 6)?;
        check_finite("q", q)?;
        if self.estopped {
            return Err(Error::EStopActive);
        }
        if !self.enabled {
            return Err(Error::NotEnabled);
        }
        let steps = |q: &[f64]| self.cal.from_joint_rad(&std::array::from_fn(|i| q[i]));
        let raw = self.cal.clamp_to_range(&steps(q)?);
        let requested = steps(requested).unwrap_or(raw);
        self.bus.write_goals(&raw)?;
        self.watched.goal(raw, requested);
        Ok(())
    }

    /// What each servo is set to: the registers that change how it follows a
    /// goal, each in joint order. Only reads; the arm goes on holding.
    pub fn read_settings(&mut self) -> Result<BTreeMap<&'static str, Vec<i64>>, Error> {
        SETTINGS
            .iter()
            .map(|&name| Ok((name, self.bus.sync_read_register(name)?)))
            .collect()
    }

    /// Each motor's torque flag, read from the motors: true where it holds. Unlike
    /// [`is_enabled`](RobotBackend::is_enabled), which says whether commands are
    /// accepted, this is what the motors do: Stop holds, and a motor that resets on
    /// a voltage dip lets go. Read-only, so the backend stays enabled.
    pub fn read_torque(&mut self) -> Result<Vec<bool>, Error> {
        let t = self.bus.sync_read_register("torque_enable")?;
        Ok(t.into_iter().map(|t| t != 0).collect())
    }

    /// Every motor's torque reads on, and the last reading shows none
    /// overloaded or overheating. A torque read that fails is an error, not a
    /// no: a held arm is not let go on a flag not known.
    fn holding_quietly(&mut self) -> Result<bool, Error> {
        let quiet = self.readings.len() == 6
            && self
                .readings
                .iter()
                .all(|r| !r.alarms.overload() && !r.alarms.overheating());
        let t = self.read_torque()?;
        Ok(quiet && t.len() == 6 && t.iter().all(|&on| on))
    }

    /// [`enable`](RobotBackend::enable)'s work. `kept_only`: by the fast path
    /// alone (the torque kept on), with no motor alarmed at all; otherwise
    /// nothing is written and `Ok(false)` says so. `Ok(true)`: enabled.
    fn enable_inner(&mut self, kept_only: bool) -> Result<bool, Error> {
        // disabled until every step below has gone through
        self.enabled = false;
        if self.estopped {
            return Err(Error::EStopActive);
        }
        check_position_mode(&mut self.bus)?;
        let raw = self.read_raw()?;
        if let Some(out) = self.out_of_range(&raw) {
            return Err(Error::Backend(format!(
                "{out}: move it back by hand, or calibrate again"
            )));
        }
        // held all along since this backend's own RESET (Clear after a latch,
        // Torque On after a Stop): no turn count to clear, so the torque stays
        // on and the arm never goes limp (a loaded joint would sag, and an
        // error part-way would drop it). Not after an alarm: the torque cycle
        // below is what clears an overload.
        let kept =
            self.held_since_reset && self.holding_quietly()? && (!kept_only || self.alarm_free());
        if kept {
            self.set_acceleration()?;
            self.write_speed_cap(self.speed_cap)?;
            self.hold()?;
            self.enabled = true;
            return Ok(true);
        }
        if kept_only {
            return Ok(false);
        }
        self.held_since_reset = false;
        self.watched.no_goal();
        // RESET drops the torque anyway (the firmware clears torque_enable), so
        // off first, on purpose; then goal = present, checked, before the torque
        // comes back, so nothing moves (the goal itself turns the torque on)
        self.bus.set_torque(false)?;
        self.bus.reset_turn_count()?;
        self.set_acceleration()?;
        self.write_speed_cap(self.speed_cap)?;
        let raw = self.read_raw()?;
        let goals: Vec<(u8, i64)> = SO101_IDS.into_iter().zip(raw).collect();
        self.set_goals_checked(&goals)?;
        self.bus.set_torque(true)?;
        self.watched.goal(self.cal.clamp_to_range(&raw), raw);
        self.enabled = true;
        self.held_since_reset = true;
        Ok(true)
    }

    /// Enable by the fast path only (the torque kept on: the hold this backend
    /// keeps since its reset, every motor on, none alarmed). Refused with
    /// nothing written (`Ok(false)`) otherwise: a press promised to keep the
    /// arm held never lets it go limp.
    pub fn enable_kept(&mut self) -> Result<bool, Error> {
        self.enable_inner(true)
    }

    /// The last reading shows no motor alarmed at all (voltage, encoder,
    /// overheating, overload).
    fn alarm_free(&self) -> bool {
        self.readings.len() == 6 && self.readings.iter().all(|r| !r.alarms.any())
    }

    /// The hold this backend keeps since its own reset (see `enable`), as the
    /// raw positions now: what a later backend on this arm takes over with
    /// [`take_over_hold`](Self::take_over_hold). `None` when it keeps none (a
    /// motor let go, the bus was used, an alarm, a read failed).
    pub fn held_raw(&mut self) -> Option<[i64; 6]> {
        if !self.held_since_reset {
            return None;
        }
        let raw = self.read_raw().ok()?;
        (self.holding_quietly().unwrap_or(false) && self.alarm_free()).then_some(raw)
    }

    /// Take over the hold a backend before this one kept on the arm (`left`,
    /// its [`held_raw`](Self::held_raw)): when every motor still reads torque
    /// on, within a few steps of where it was left, the arm counts as held
    /// since a reset and an enable keeps the torque on. Anything else (a power
    /// cut, a motor let go or moved, a read that fails) leaves the full torque
    /// cycle. Whether it was taken over.
    pub fn take_over_hold(&mut self, left: [i64; 6]) -> bool {
        let mut still = || -> Result<bool, Error> {
            let on = self.read_torque()?;
            let raw = self.read_raw()?;
            Ok(on.len() == 6
                && self.alarm_free()
                && on.iter().all(|&on| on)
                && raw
                    .iter()
                    .zip(left)
                    .all(|(r, l)| (r - l).abs() <= TAKE_OVER_SLACK))
        };
        let held = still().unwrap_or(false);
        self.held_since_reset = held;
        held
    }

    /// An enable now would keep the torque on (no limp window): this backend
    /// has held the arm since its reset, and the last reading shows no alarm.
    pub fn keeps_hold(&self) -> bool {
        self.held_since_reset && self.alarm_free()
    }

    /// A motor's torque was read off: it may have been turned while limp, so
    /// nothing is commanded until an enable, and that enable clears the turn
    /// counts again (the full cycle), though the motor reads on by then.
    pub fn torque_seen_off(&mut self) {
        self.watched.no_goal();
        self.held_since_reset = false;
        self.enabled = false;
    }

    /// The bus, for what the backend does not cover (diagnostics). Writes through
    /// it bypass the backend's state, so the backend counts itself disabled:
    /// commands are refused until [`enable`](RobotBackend::enable).
    pub fn bus_mut(&mut self) -> &mut FeetechBus {
        self.watched.no_goal();
        self.enabled = false;
        self.held_since_reset = false;
        &mut self.bus
    }

    /// Torque off on every motor: **the arm goes limp, so support it.** Commands
    /// are refused until [`enable`](RobotBackend::enable). The servos then go
    /// back to their top speed ([`release_speed_cap`](Self::release_speed_cap)).
    pub fn release_torque(&mut self) -> Result<(), Error> {
        self.watched.no_goal();
        self.enabled = false;
        self.held_since_reset = false;
        self.bus.set_torque(false)?;
        self.release_speed_cap()
    }

    /// The servos back to their top speed (goal speed 0), the cap kept for the
    /// next enable: for when Caliper lets go of the arm, so whatever drives it
    /// next is not slowed until a power cycle (LeRobot never writes the goal
    /// speed). A holding servo does not move for it (its goal is where it is),
    /// and a goal-speed write does not turn the torque on.
    pub fn release_speed_cap(&mut self) -> Result<(), Error> {
        self.write_speed_cap(None)
    }

    /// Read every servo; update the readings, positions and velocities. Returns the
    /// raw positions.
    fn read_raw(&mut self) -> Result<[i64; 6], Error> {
        let asked = Instant::now();
        let r = self.bus.read()?;
        check_len(r.len(), 6)?;
        let raw: [i64; 6] = std::array::from_fn(|i| r[i].position);
        let speed: [i64; 6] = std::array::from_fn(|i| r[i].speed);
        self.q = self.cal.to_joint_rad(&raw)?;
        let per_step = self.cal.joint_rad_per_step();
        self.qd = std::array::from_fn(|i| speed[i] as f64 * per_step[i]);
        self.readings = r;
        self.watched.reading(asked, raw);
        Ok(raw)
    }

    /// Each holding servo's goal to where its joint is, checked; a limp servo is
    /// left limp (a goal would turn its torque on). If the state read fails, servo
    /// by servo: those that answer are held, and the error names the others.
    fn hold(&mut self) -> Result<(), Error> {
        // until it has gone through, nobody knows what the arm holds
        self.watched.no_goal();
        let state = self
            .bus
            .sync_read_register("torque_enable")
            .and_then(|t| Ok((t, self.read_raw()?)));
        let Ok((torque, raw)) = state else {
            return self.hold_one_by_one();
        };
        let goals: Vec<(u8, i64)> = SO101_IDS
            .into_iter()
            .zip(raw)
            .zip(torque)
            .filter(|&(_, t)| t != 0)
            .map(|(g, _)| g)
            .collect();
        // a servo can fall silent after the read: then servo by servo
        if self.set_goals_checked(&goals).is_err() {
            return self.hold_one_by_one();
        }
        if goals.len() == raw.len() {
            // (outside its limits a servo keeps the goal clamped into them)
            self.watched.goal(self.cal.clamp_to_range(&raw), raw);
        }
        Ok(())
    }

    /// Hold servo by servo: one try each first, so a dead motor does not hold up
    /// the live ones, then the failures once more.
    fn hold_one_by_one(&mut self) -> Result<(), Error> {
        let retries = self.bus.retries();
        self.bus.set_retries(0);
        let mut failed: Vec<(usize, Error)> = (0..6)
            .filter_map(|i| self.hold_servo(i).err().map(|e| (i, e)))
            .collect();
        self.bus.set_retries(retries);
        failed.retain_mut(|(i, e)| match self.hold_servo(*i) {
            Ok(()) => false,
            Err(again) => {
                *e = again;
                true
            }
        });
        if failed.is_empty() {
            return Ok(());
        }
        let names: Vec<String> = failed
            .iter()
            .map(|(i, e)| format!("{} (id {}): {e}", SO101_MOTORS[*i], SO101_IDS[*i]))
            .collect();
        let others = if failed.len() < 6 {
            "; the others answered and hold (or stay limp)"
        } else {
            ""
        };
        Err(Error::Backend(format!(
            "could not hold {}{others}",
            names.join("; ")
        )))
    }

    fn hold_servo(&mut self, i: usize) -> Result<(), Error> {
        let id = SO101_IDS[i];
        if self.bus.read_register(id, "torque_enable")? == 0 {
            return Ok(());
        }
        let present = self.bus.read_register(id, "present_position")?;
        // answered: the servo has it
        self.bus.write_register(id, "goal_position", present)
    }

    /// The fastest any joint may turn, rad/s, as the servos' own goal speed: a
    /// ceiling under every goal, whatever sends it (a far goal included). `None`
    /// leaves the servos at their top speed. In RAM, as the acceleration: written
    /// at every enable, and at once while enabled (kept only if that write went
    /// through). The servos' floor is 1 step/s (about 0.09°/s on a body joint):
    /// a cap below it runs there.
    pub fn set_speed_cap(&mut self, cap: Option<f64>) -> Result<(), Error> {
        if let Some(c) = cap
            && !(c.is_finite() && c > 0.0)
        {
            return Err(Error::Backend(format!(
                "a speed cap of {c} rad/s is not one"
            )));
        }
        if self.enabled {
            self.write_speed_cap(cap)?;
        }
        self.speed_cap = cap;
        Ok(())
    }

    pub fn speed_cap(&self) -> Option<f64> {
        self.speed_cap
    }

    /// The cap as each servo's goal speed, steps/s, rounded down so no joint
    /// exceeds it (at least 1: 0 is the servo's top speed); 0 for no cap.
    fn speed_steps(&self, cap: Option<f64>) -> [i64; 6] {
        let Some(cap) = cap else {
            return [0; 6];
        };
        self.cal
            .joint_rad_per_step()
            .map(|r| ((cap / r.abs()).floor() as i64).clamp(1, MAX_GOAL_SPEED))
    }

    /// Only motors whose goal speed differs are written, each acknowledged.
    fn write_speed_cap(&mut self, cap: Option<f64>) -> Result<(), Error> {
        let want = self.speed_steps(cap);
        let now = self.bus.sync_read_register("goal_speed")?;
        for (i, v) in now.into_iter().enumerate() {
            if v != want[i] {
                self.bus
                    .write_register(SO101_IDS[i], "goal_speed", want[i])?;
            }
        }
        Ok(())
    }

    /// LeRobot's acceleration settings, as its follower writes them at every
    /// connect: both live in RAM, so a power cycle loses them. Only motors whose
    /// value differs are written, each acknowledged.
    fn set_acceleration(&mut self) -> Result<(), Error> {
        for name in ["acceleration", "maximum_acceleration"] {
            let now = self.bus.sync_read_register(name)?;
            for (i, v) in now.into_iter().enumerate() {
                if v != ACCELERATION {
                    self.bus.write_register(SO101_IDS[i], name, ACCELERATION)?;
                }
            }
        }
        Ok(())
    }

    /// Set the goals of some servos in one sync write, read them back, and write
    /// any a servo missed again, one by one and answered. A sync write is not
    /// answered, so a servo that missed it would otherwise keep its old goal and,
    /// with the torque on, drive there.
    fn set_goals_checked(&mut self, goals: &[(u8, i64)]) -> Result<(), Error> {
        if goals.is_empty() {
            return Ok(());
        }
        let (ids, values): (Vec<u8>, Vec<i64>) = goals.iter().copied().unzip();
        self.bus.sync_write_to(&ids, "goal_position", &values)?;
        let now = self.bus.sync_read_register("goal_position")?;
        for &(id, want) in goals {
            let i = usize::from(id - 1);
            let m = self.cal.motors()[i];
            // a servo may keep a goal clamped into its limits
            if now[i] != want && now[i] != want.clamp(m.range_min, m.range_max) {
                self.bus.write_register(id, "goal_position", want)?;
            }
        }
        Ok(())
    }

    /// Joints resting more than [`RANGE_SLACK`] outside their calibrated range,
    /// named, or `None`.
    fn out_of_range(&self, raw: &[i64; 6]) -> Option<String> {
        let out: Vec<String> = (0..6)
            .filter_map(|i| {
                let m = self.cal.motors()[i];
                let by = (m.range_min - raw[i]).max(raw[i] - m.range_max);
                (by > RANGE_SLACK).then(|| {
                    format!(
                        "{} is {:.0}° outside its calibrated range",
                        SO101_MOTORS[i],
                        by as f64 * 360.0 / 4096.0
                    )
                })
            })
            .collect();
        (!out.is_empty()).then(|| out.join("; "))
    }
}

/// Every motor in position mode (0) with one-turn positions, or an error naming
/// those that are not: in another mode a goal does not hold, and the torque drives
/// at the mode's speed or PWM; with Phase bit 4 set, positions are multi-turn and
/// the calibration's ranges mean nothing. Both live in EEPROM, which the backend
/// does not write.
fn check_position_mode(bus: &mut FeetechBus) -> Result<(), Error> {
    let modes = bus.sync_read_register("operating_mode")?;
    let phases = bus.sync_read_register("phase")?;
    let wrong: Vec<String> = (0..6)
        .filter_map(|i| {
            let who = format!("{} (id {})", SO101_MOTORS[i], SO101_IDS[i]);
            if modes[i] != 0 {
                Some(format!("{who} is in mode {}", modes[i]))
            } else if phases[i] & 0x10 != 0 {
                Some(format!("{who} reports multi-turn positions (Phase bit 4)"))
            } else {
                None
            }
        })
        .collect();
    if wrong.is_empty() {
        return Ok(());
    }
    Err(Error::Backend(format!(
        "{}: not set up for one-turn position control, run configure (motor setup)",
        wrong.join("; ")
    )))
}

/// Check that a model's joints are the SO-101's in the backend's order: joint `i`
/// named after motor `i` (`shoulder_pan` … `gripper`, TheRobotStudio's current
/// URDF) or numbered after its id (`"1"` … `"6"`, the older one Caliper's zoo
/// carries). The backend does not reorder joints: a model listing them otherwise
/// is refused here, not driven wrong.
pub fn check_so101_model(joint_names: &[String]) -> Result<(), Error> {
    check_len(joint_names.len(), 6)?;
    for (i, name) in joint_names.iter().enumerate() {
        if *name != SO101_MOTORS[i] && *name != SO101_IDS[i].to_string() {
            return Err(Error::Backend(format!(
                "model joint {i} is {name:?}; the SO-101's joint {i} is {:?} (id {})",
                SO101_MOTORS[i], SO101_IDS[i]
            )));
        }
    }
    Ok(())
}

/// The SO-101's six motors on `bus`, each an STS3215 in position mode, holding
/// `cal`: what connecting checks. Reads only.
pub(super) fn check_motors(bus: &mut FeetechBus, cal: &So101Calibration) -> Result<(), Error> {
    if bus.ids() != SO101_IDS {
        return Err(Error::Backend(format!(
            "the bus holds motors {:?}, not the SO-101's 1-6",
            bus.ids()
        )));
    }
    let found = bus.scan(&SO101_IDS)?;
    let mut problems = Vec::new();
    for (id, name) in SO101_IDS.into_iter().zip(SO101_MOTORS) {
        match found.get(&id) {
            None => problems.push(format!("{name} (id {id}) did not answer")),
            Some(&m) if m != STS3215_MODEL => problems.push(format!(
                "{name} (id {id}) is model {m}, not an STS3215 ({STS3215_MODEL})"
            )),
            Some(_) => {}
        }
    }
    if !problems.is_empty() {
        return Err(Error::Backend(problems.join("; ")));
    }
    check_position_mode(bus)?;
    let differ = cal.differences(bus)?;
    if !differ.is_empty() {
        return Err(Error::Calibration(format!(
            "the motors hold a different calibration ({}). Calibrate, or load the file \
                 made for this arm",
            differ.join("; ")
        )));
    }
    Ok(())
}

impl SafetyBackend<FeetechBackend> {
    /// One speed cap, rad/s, for both limiters: the servos' own goal speed (a
    /// ceiling under any goal) and the gate's rate limit (so the commands do not
    /// run ahead of servos that cannot follow). The gate is lowered first, so a
    /// failed servo write never leaves it faster than the servos.
    pub fn set_speed_cap(&mut self, cap: Option<f64>) -> Result<(), Error> {
        let lower = match (self.monitor().ceiling(), cap) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, None) => a,
            (None, b) => b,
        };
        // a cap that is not one is refused here or by the servos' own setter,
        // before anything changes
        self.monitor_mut().set_ceiling(lower)?;
        self.inner_mut().set_speed_cap(cap)?;
        self.monitor_mut().set_ceiling(cap)
    }
}

impl RobotBackend for FeetechBackend {
    fn dof(&self) -> usize {
        6
    }

    fn joint_names(&self) -> Vec<String> {
        SO101_MOTORS.iter().map(|s| s.to_string()).collect()
    }

    fn enable(&mut self) -> Result<(), Error> {
        self.enable_inner(false).map(drop)
    }

    fn disable(&mut self) -> Result<(), Error> {
        self.enabled = false;
        self.hold()
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn estop(&mut self) -> Result<(), Error> {
        // latch first: a bus error below must not leave commands accepted
        self.estopped = true;
        self.enabled = false;
        self.hold()
    }

    fn clear_estop(&mut self) -> Result<(), Error> {
        self.estopped = false;
        Ok(())
    }

    fn is_estopped(&self) -> bool {
        self.estopped
    }

    fn command_joint_positions(&mut self, q: &[f64]) -> Result<(), Error> {
        self.command_limited(q, q)
    }

    fn read_state(&mut self) -> Result<JointState, Error> {
        self.read_raw()?;
        self.tick += 1;
        Ok(JointState {
            tick: self.tick,
            t: self.t,
            q: self.q.to_vec(),
            qd: Some(self.qd.to_vec()),
            tau: None,
        })
    }

    fn joint_positions(&self) -> Vec<f64> {
        self.q.to_vec()
    }

    fn real_time(&self) -> bool {
        self.arm.is_none()
    }

    fn step(&mut self, dt: f64) -> Result<(), Error> {
        if let Some(arm) = &self.arm {
            arm.step(dt);
        }
        self.t += dt;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use super::super::SO101_GRIPPER_LIMITS_RAD;
    use super::super::calibration::testkit::{calibrate, pose};
    use super::*;
    use crate::{ControlLoop, HoldSetpoint};

    /// A virtual SO-101, calibrated by hand, and its backend (not enabled).
    fn arm() -> (VirtualArm, FeetechBackend) {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        let b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        (arm, b)
    }

    fn deg(b: &FeetechBackend) -> Vec<f64> {
        b.joint_positions()[..5]
            .iter()
            .map(|q| q.to_degrees())
            .collect()
    }

    #[test]
    fn connecting_only_reads() {
        let (arm, b) = arm();
        let before: Vec<_> = (0..6).map(|i| arm.snapshot(i)).collect();
        let stats = arm.stats();
        let _b2 = FeetechBackend::virtual_so101(&arm, *b.calibration()).unwrap();
        let after: Vec<_> = (0..6).map(|i| arm.snapshot(i)).collect();
        assert_eq!(before, after, "no register changed");
        assert!(arm.stats().instructions > stats.instructions);
        assert!(!b.is_enabled() && !b.is_estopped() && !b.real_time());
        assert_eq!(b.joint_names(), SO101_MOTORS);
    }

    #[test]
    fn the_settings_are_read_without_letting_go() {
        let (_arm, mut b) = arm();
        b.set_speed_cap(Some(0.5)).unwrap();
        b.enable().unwrap();
        let s = b.read_settings().unwrap();
        assert_eq!(s.len(), SETTINGS.len());
        assert!(s.values().all(|v| v.len() == 6), "{s:?}");
        assert_eq!(s["acceleration"], [254; 6]);
        assert!(s["goal_speed"].iter().all(|v| *v > 0), "{s:?}");
        assert!(b.is_enabled() && b.keeps_hold());
    }

    #[test]
    fn a_watcher_sees_every_reading_and_every_goal_the_arm_holds() {
        let (arm, mut b) = arm();
        let seen: Arc<Mutex<Vec<ArmEvent>>> = Arc::default();
        let log = seen.clone();
        b.watch(Some(Box::new(move |e| log.lock().unwrap().push(e))));
        let take = || std::mem::take(&mut *seen.lock().unwrap());
        // what the goal registers hold, against what the watcher was told last
        let goals = || std::array::from_fn::<i64, 6, _>(|i| arm.snapshot(i).goal);
        let last = |events: &[ArmEvent]| {
            let goal = events.iter().rev().find_map(|e| match *e {
                ArmEvent::Goal { raw, requested, .. } => Some(Some((raw, requested))),
                ArmEvent::NoGoal => Some(None),
                ArmEvent::Reading { .. } => None,
            });
            goal.expect("a word about the goal")
        };
        assert_eq!(take(), [ArmEvent::NoGoal], "limp to begin with");

        b.enable().unwrap();
        assert_eq!(
            last(&take()),
            Some((goals(), goals())),
            "held by the enable"
        );

        // past the calibrated range: what is sent is cut, what was asked stays
        let mut far = b.joint_positions();
        far[1] = 3.0;
        b.command_joint_positions(&far).unwrap();
        let (sent, asked) = last(&take()).unwrap();
        assert_eq!(sent, goals());
        assert_eq!(sent[1], b.calibration().motors()[1].range_max);
        assert!(
            asked[1] > sent[1] && asked[0] == sent[0],
            "{asked:?} {sent:?}"
        );

        // cut by something in front of the backend
        let near = b.joint_positions();
        b.command_limited(&near, &far).unwrap();
        let (sent, asked) = last(&take()).unwrap();
        assert!(sent == goals() && asked[1] > sent[1], "{asked:?} {sent:?}");

        let before = Instant::now();
        b.read_state().unwrap();
        match take()[..] {
            [ArmEvent::Reading { asked, got, raw }] => {
                assert!(before <= asked && asked <= got && got <= Instant::now());
                assert_eq!(
                    b.calibration().to_joint_rad(&raw).unwrap()[..],
                    b.joint_positions()
                );
            }
            ref other => panic!("{other:?}"),
        }

        // a refused goal is none; a Stop holds where the arm is
        assert!(b.command_joint_positions(&[f64::NAN; 6]).is_err());
        assert_eq!(take(), []);
        arm.step(0.05);
        b.estop().unwrap();
        assert_eq!(last(&take()), Some((goals(), goals())));

        // one that watches from now on hears of the goal held already
        let log = seen.clone();
        b.watch(Some(Box::new(move |e| log.lock().unwrap().push(e))));
        assert_eq!(last(&take()), Some((goals(), goals())));

        b.release_torque().unwrap();
        assert_eq!(last(&take()), None);
        b.clear_estop().unwrap();
        b.enable().unwrap();
        assert!(last(&take()).is_some());
        b.torque_seen_off();
        assert_eq!(last(&take()), None);
        b.enable().unwrap();
        // a servo that lets go: the others hold, the arm as a whole does not
        arm.set_plugged(3, false);
        assert!(b.disable().is_err());
        assert_eq!(last(&take()), None);
    }

    #[test]
    fn a_missing_motor_or_another_calibration_is_refused() {
        let (arm, b) = arm();
        let cal = *b.calibration();
        arm.set_plugged(2, false);
        let e = FeetechBackend::virtual_so101(&arm, cal)
            .unwrap_err()
            .to_string();
        assert!(e.contains("elbow_flex (id 3) did not answer"), "{e}");
        arm.set_plugged(2, true);

        let fresh = VirtualArm::so101();
        let e = FeetechBackend::virtual_so101(&fresh, cal)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("different calibration") && e.contains("shoulder_pan"),
            "{e}"
        );
        assert!(!fresh.snapshot(0).torque_on, "and nothing was written");
    }

    #[test]
    fn commands_are_refused_until_enabled() {
        let (_arm, mut b) = arm();
        assert!(matches!(
            b.command_joint_positions(&[0.0; 6]),
            Err(Error::NotEnabled)
        ));
        b.enable().unwrap();
        assert!(matches!(
            b.command_joint_positions(&[0.0; 5]),
            Err(Error::DofMismatch { .. })
        ));
        assert!(matches!(
            b.command_joint_positions(&[0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0]),
            Err(Error::NonFinite { .. })
        ));
    }

    // The acceleration lives in RAM: every enable sets it again, as LeRobot's
    // connect does, and writes nothing when it is already set.
    #[test]
    fn read_torque_says_what_the_motors_do_and_leaves_the_backend_enabled() {
        let (arm, mut b) = arm();
        assert_eq!(b.read_torque().unwrap(), vec![false; 6]);
        b.enable().unwrap();
        assert_eq!(b.read_torque().unwrap(), vec![true; 6]);
        assert!(b.is_enabled());
        b.estop().unwrap();
        assert_eq!(b.read_torque().unwrap(), vec![true; 6]); // Stop holds
        arm.power_cycle();
        assert_eq!(b.read_torque().unwrap(), vec![false; 6]);
    }

    #[test]
    fn enable_sets_the_acceleration_a_power_cycle_lost() {
        let (arm, mut b) = arm();
        let mut probe = FeetechBus::virtual_so101(&arm);
        b.enable().unwrap();
        for name in ["acceleration", "maximum_acceleration"] {
            assert_eq!(probe.sync_read_register(name).unwrap(), [254; 6], "{name}");
        }
        arm.power_cycle();
        assert_eq!(probe.sync_read_register("acceleration").unwrap(), [0; 6]);
        b.enable().unwrap();
        assert_eq!(probe.sync_read_register("acceleration").unwrap(), [254; 6]);

        // held since its own enable: the goals only, the torque kept on and
        // nothing for the acceleration
        let before = arm.stats().writes;
        b.enable().unwrap();
        assert_eq!(arm.stats().writes - before, 1);
        // let go first: torque and lock off (12), the goal sync write (1),
        // torque and lock on (12): still nothing for the acceleration
        b.release_torque().unwrap();
        let before = arm.stats().writes;
        b.enable().unwrap();
        assert_eq!(arm.stats().writes - before, 25);
    }

    // the Studio's calibration: the bus the calibration ran on becomes the
    // backend, and goes back to a bus to calibrate again, the port never let go
    #[test]
    fn a_bus_a_calibration_finished_on_becomes_the_backend_and_back() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        let mut b = FeetechBackend::on_bus(bus, cal, Some(&arm)).unwrap();
        pose(&arm, [25.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        arm.let_go(0);
        b.read_state().unwrap();
        assert!((deg(&b)[0] - 25.0).abs() < 0.3, "{:?}", deg(&b));
        // stepping the backend steps the virtual arm behind it: a hand on the
        // elbow gets there only in the arm's time
        arm.hand_to(2, 30.0, 120.0);
        b.step(1.0).unwrap();
        assert!(
            (arm.joint_deg(2) - 30.0).abs() < 0.5,
            "{}",
            arm.joint_deg(2)
        );
        arm.let_go(2);
        b.enable().unwrap();
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
        // back to a bus: the motors still hold, and a calibration starts on it
        let mut bus = b.into_bus();
        assert_eq!(bus.sync_read_register("torque_enable").unwrap(), vec![1; 6]);
        super::super::Calibrator::start(&mut bus).unwrap();
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
    }

    #[test]
    fn on_bus_checks_the_motors_as_open_does() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        arm.set_plugged(2, false);
        let (e, bus) = FeetechBackend::on_bus(bus, cal, Some(&arm)).unwrap_err();
        assert!(
            e.to_string().contains("elbow_flex (id 3) did not answer"),
            "{e}"
        );
        // refused, the bus comes back still open: the port is not let go of, and
        // with the motor back it connects
        arm.set_plugged(2, true);
        let mut b = FeetechBackend::on_bus(*bus, cal, Some(&arm)).unwrap();
        b.read_state().unwrap();
    }

    #[test]
    fn on_bus_refusing_a_calibration_gives_the_bus_back() {
        let (_, b) = arm();
        let cal = *b.calibration();
        // another arm's calibration, on a fresh arm's bus
        let fresh = VirtualArm::so101();
        let bus = FeetechBus::virtual_so101(&fresh);
        let (e, mut bus) = FeetechBackend::on_bus(bus, cal, Some(&fresh)).unwrap_err();
        assert!(e.to_string().contains("different calibration"), "{e}");
        // the bus that came back still answers
        assert_eq!(bus.sync_read_register("torque_enable").unwrap(), vec![0; 6]);
    }

    #[test]
    fn enable_holds_where_the_arm_is() {
        let (arm, mut b) = arm();
        pose(&arm, [20.0, -30.0, 40.0, 10.0, -60.0, 15.0]);
        for slot in 0..6 {
            arm.let_go(slot);
        }
        b.enable().unwrap();
        b.step(1.0).unwrap();
        let held = b.read_state().unwrap();
        for (i, want) in [20.0, -30.0, 40.0, 10.0, -60.0].into_iter().enumerate() {
            assert!(
                (held.q[i].to_degrees() - want).abs() < 0.3,
                "{i}: {:?}",
                deg(&b)
            );
        }
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
    }

    // LeRobot issue #5324 on an arm calibrated without the fix: the calibration is
    // right, but a turn is retained (reproduced as the issue did: homing 0, the
    // joint moved across its encoder's zero, the original homing written back).
    // enable() clears it, so the joint holds instead of running a turn.
    #[test]
    fn enable_clears_a_retained_turn() {
        let (arm, mut b) = arm();
        let h = b.calibration().motors()[1].homing_offset;
        pose(&arm, [0.0; 6]); // below the shoulder's encoder zero (raw 3900)
        let bus = b.bus_mut();
        bus.set_torque(false).unwrap();
        bus.write_register(2, "homing_offset", 0).unwrap();
        arm.hand_to(1, 30.0, 60.0); // across raw 4095 -> 0
        arm.step(1.0);
        arm.let_go(1);
        bus.write_register(2, "homing_offset", h).unwrap();
        assert_eq!(arm.snapshot(1).turns, 1, "retained");

        b.enable().unwrap();
        assert_eq!(arm.snapshot(1).turns, 0);
        b.step(1.0).unwrap();
        assert!(
            (arm.joint_deg(1) - 30.0).abs() < 0.2,
            "held: {}",
            arm.joint_deg(1)
        );
    }

    /// The SO-101 model's joint limits.
    fn so101_limits() -> Vec<Option<(f64, f64)>> {
        let urdf = format!(
            "{}/../../oracle/fixtures/robots/so101.urdf",
            env!("CARGO_MANIFEST_DIR")
        );
        caliper_model::Model::from_urdf(Path::new(&urdf))
            .unwrap()
            .limits
    }

    /// The stack a session holds: goals kept 3° clear of the stops and inside
    /// the model, a joint resting outside free to hold or come in, the gate
    /// over the servos, one speed cap for both.
    fn gated(
        arm: &VirtualArm,
        cal: So101Calibration,
        cap_deg: f64,
    ) -> SafetyBackend<FeetechBackend> {
        let soft = cal.soft_limits(&so101_limits(), 3f64.to_radians()).unwrap();
        let mut b = FeetechBackend::virtual_so101(arm, cal).unwrap();
        let q = b.read_state().unwrap().q;
        let cfg = crate::SafetyConfig {
            pos: soft.iter().map(|&p| Some(p)).collect(),
            vmax: vec![None; 6],
            effort: vec![None; 6],
            watchdog_timeout: None,
            watchdog_action: crate::WatchdogAction::Hold,
            outside: crate::OutsideLimits::HoldOrInward,
        };
        let m = crate::SafetyMonitor::anchored(cfg, &q).unwrap();
        let mut g = SafetyBackend::new(b, m, 0.02);
        g.set_speed_cap(Some(cap_deg.to_radians())).unwrap();
        g
    }

    fn lag_of(g: &mut SafetyBackend<FeetechBackend>) -> (usize, f64) {
        let q = g.read_state().unwrap().q;
        g.monitor().lag(&q).unwrap()
    }

    /// Jog joint `j` at `deg_per_s` for `secs`, 20 ms ticks, the other joints
    /// held at their last goals; the largest lag on the way, degrees.
    fn jog(g: &mut SafetyBackend<FeetechBackend>, j: usize, deg_per_s: f64, secs: f64) -> f64 {
        let mut worst: f64 = 0.0;
        for _ in 0..(secs / 0.02).round() as usize {
            let mut q = g.monitor().last().to_vec();
            q[j] += deg_per_s.to_radians() * 0.02;
            g.command_joint_positions(&q).unwrap();
            g.step(0.02).unwrap();
            let lag = lag_of(g).1;
            worst = worst.max(lag.to_degrees());
        }
        worst
    }

    fn calibrated(arm: &VirtualArm) -> So101Calibration {
        let mut bus = FeetechBus::virtual_so101(arm);
        calibrate(arm, &mut bus)
    }

    // The lift resting on its stop (inside the 3° soft margin) while the pan
    // jogs: the lift's goal does not change, it may come in but not go out.
    #[test]
    fn the_gated_arm_holds_a_joint_on_its_stop_while_another_jogs() {
        let arm = VirtualArm::so101();
        let cal = calibrated(&arm);
        arm.hand_to(1, 105.0, 120.0);
        arm.step(2.0);
        arm.let_go(1);
        let mut g = gated(&arm, cal, 30.0);
        g.enable().unwrap();
        g.step(0.5).unwrap();
        assert!(lag_of(&mut g).1 < 1e-3, "holding where it rests");
        let goal = arm.snapshot(1).goal;
        let pan = arm.joint_deg(0);
        let worst = jog(&mut g, 0, 30.0, 1.0);
        let moved = arm.joint_deg(0) - pan;
        assert!((25.0..=30.5).contains(&moved), "{moved}° in 1 s at 30°/s");
        assert!(worst < 1.0, "{worst}°");
        assert_eq!(arm.snapshot(1).goal, goal, "the lift's goal is left alone");
        assert!((arm.joint_deg(1) - 105.0).abs() < 0.3);
        // further out: refused by the gate (the servo's own range would hide
        // it at the stop), the goal stays
        let held = g.monitor().last()[1];
        let mut q = g.monitor().last().to_vec();
        q[1] += 0.05;
        g.command_joint_positions(&q).unwrap();
        g.step(0.2).unwrap();
        assert_eq!(g.monitor().last()[1], held);
        assert_eq!(arm.snapshot(1).goal, goal);
        // inward: it comes in, at the cap
        jog(&mut g, 1, -30.0, 0.5);
        assert!(
            (88.0..92.0).contains(&arm.joint_deg(1)),
            "{}",
            arm.joint_deg(1)
        );
    }

    // With the gate's limit equal to the servos' cap the servos keep up: the
    // lag on the way is the controller's own (about v/40 here), and the joint
    // stops at its soft limit, 3° inside the model's.
    #[test]
    fn jogging_at_the_cap_the_servos_keep_up_and_stop_at_the_soft_limit() {
        let arm = VirtualArm::so101();
        let mut g = gated(&arm, calibrated(&arm), 30.0);
        g.enable().unwrap();
        assert!(jog(&mut g, 2, -30.0, 2.0) < 1.0);
        g.set_speed_cap(Some(90f64.to_radians())).unwrap();
        assert!(jog(&mut g, 2, -90.0, 2.0) < 2.5);
        let soft_lo = (-1.69f64).to_degrees() + 3.0;
        assert!(
            (arm.joint_deg(2) - soft_lo).abs() < 0.3,
            "{}",
            arm.joint_deg(2)
        );
    }

    // A joint that cannot follow (an obstacle at +10°) shows as a lag that
    // grows at the jog's speed: what a following-error latch watches.
    #[test]
    fn a_blocked_joint_shows_as_a_growing_lag() {
        let arm = VirtualArm::so101();
        let cal = calibrated(&arm);
        arm.set_stops(0, -115.0, arm.joint_deg(0) + 10.0);
        let mut g = gated(&arm, cal, 30.0);
        g.enable().unwrap();
        assert!(jog(&mut g, 0, 30.0, 0.5) < 6.0, "not blocked yet");
        let w = jog(&mut g, 0, 30.0, 1.0);
        assert!(w > 30.0, "{w}°");
    }

    // A joint resting past its calibrated range (inside the enable slack) is
    // pulled to the edge by the servo: the raw lag then reads the gap while
    // only holding, the lag against the command clamped to the calibrated
    // range does not. A latch must use the latter.
    #[test]
    fn a_joint_past_its_range_lags_only_against_the_unclamped_command() {
        let arm = VirtualArm::so101();
        let cal = calibrated(&arm);
        arm.set_stops(1, -108.0, 108.0);
        arm.hand_to(1, 108.0, 120.0);
        arm.step(2.0);
        arm.let_go(1);
        let hard = cal.soft_limits(&[None; 6], 0.0).unwrap();
        let mut g = gated(&arm, cal, 30.0);
        g.enable().unwrap();
        g.step(1.0).unwrap();
        let (j, raw) = lag_of(&mut g);
        assert_eq!(j, 1);
        assert!(
            (2.5..4.0).contains(&raw.to_degrees()),
            "{}",
            raw.to_degrees()
        );
        let q = g.read_state().unwrap().q;
        let cmd = g.monitor().last()[1].clamp(hard[1].0, hard[1].1);
        assert!((cmd - q[1]).abs().to_degrees() < 0.1);
    }

    #[test]
    fn one_speed_cap_sets_both_limiters() {
        let arm = VirtualArm::so101();
        let mut g = gated(&arm, calibrated(&arm), 30.0);
        assert_eq!(g.monitor().ceiling(), Some(30f64.to_radians()));
        assert_eq!(g.inner().speed_cap(), Some(30f64.to_radians()));
        // refused before anything changes
        assert!(g.set_speed_cap(Some(f64::NAN)).is_err());
        assert!(g.set_speed_cap(Some(0.0)).is_err());
        assert_eq!(g.monitor().ceiling(), Some(30f64.to_radians()));
        assert_eq!(g.inner().speed_cap(), Some(30f64.to_radians()));
        g.set_speed_cap(None).unwrap();
        assert_eq!((g.monitor().ceiling(), g.inner().speed_cap()), (None, None));
    }

    // A backend takes over the hold the one before it kept on the arm (a
    // session ending and the next starting): its enable keeps the torque on.
    // Not after a power cut, nor once a motor let go and was moved.
    // Someone else, between two sessions, lets the arm go, homes the shoulder
    // lift across its encoder's zero, restores the calibration and the pose
    // (a turn retained, the reading as left), and turns the torque on again:
    // in this firmware model the torque drives the joint a turn away, into its
    // stop, so the hold is not taken over. Unverified on a real STS3215: it
    // rests on the torque driving to the goal register.
    #[test]
    fn a_retained_turn_under_someone_elses_torque_is_not_taken_over() {
        let (arm, mut a) = arm();
        a.enable().unwrap();
        let left = a.held_raw().unwrap();
        let cal = *a.calibration();
        drop(a);
        let at = arm.snapshot(1);
        let mut p = FeetechBus::virtual_so101(&arm);
        p.set_torque(false).unwrap();
        let off = p.read_register(2, "homing_offset").unwrap();
        p.write_register(2, "homing_offset", 0).unwrap();
        arm.hand_to(1, 0.0, 60.0);
        arm.step(1.0);
        p.write_register(2, "homing_offset", off).unwrap();
        arm.hand_to(1, at.joint_deg, 60.0);
        arm.step(1.0);
        arm.let_go(1);
        let s = arm.snapshot(1);
        assert_eq!(
            (s.present, s.turns),
            (at.present, -1),
            "reads as left, a turn kept"
        );
        p.set_torque(true).unwrap();
        arm.step(1.0);
        let mut b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        assert!(!b.take_over_hold(left));
        assert!(!b.enable_kept().unwrap());
    }

    #[test]
    fn a_hold_kept_by_the_backend_before_is_taken_over() {
        let offs = |arm: &VirtualArm| -> Vec<u64> {
            (0..6).map(|i| arm.snapshot(i).torque_offs).collect()
        };
        let (arm, mut a) = arm();
        // not held since a reset: nothing to leave
        assert_eq!(a.held_raw(), None);
        a.enable().unwrap();
        let left = a.held_raw().unwrap();
        let cal = *a.calibration();
        drop(a);
        let mut b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        assert!(!b.keeps_hold());
        assert!(b.take_over_hold(left));
        assert!(b.keeps_hold());
        let o = offs(&arm);
        b.enable().unwrap();
        assert_eq!(offs(&arm), o, "kept on");
        // a power cut: the torque reads off, so the full cycle
        let left = b.held_raw().unwrap();
        drop(b);
        arm.power_cycle();
        let mut c = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        assert!(!c.take_over_hold(left));
        let o = offs(&arm);
        c.enable().unwrap();
        assert!(offs(&arm).iter().zip(&o).all(|(a, b)| a > b), "the cycle");
        // let go, moved by hand, held again by someone else: the full cycle
        let left = c.held_raw().unwrap();
        c.release_torque().unwrap();
        drop(c);
        let mut probe = FeetechBus::virtual_so101(&arm);
        let mut at = [0.0; 6];
        at[1] = 10.0;
        pose(&arm, at);
        probe.set_torque(true).unwrap();
        let mut d = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        assert!(!d.take_over_hold(left));
        assert!(!d.keeps_hold());
        // an alarm: an enable would cycle the torque (that is what clears it),
        // so the hold is neither kept nor left
        let (arm, mut e) = super::tests::arm();
        e.enable().unwrap();
        assert!(e.keeps_hold());
        arm.set_temperature(2, 80.0);
        assert_eq!(e.held_raw(), None);
        assert!(!e.keeps_hold());
    }

    // An enable keeps the torque on only for an arm this backend has held
    // since its own RESET: a torque someone else turned on (another tool, a
    // session before this one) still gets the torque cycle and its turn
    // counts cleared, and so does one that let go.
    #[test]
    fn an_enable_keeps_the_torque_on_only_for_an_arm_it_held_since_its_reset() {
        let offs = |arm: &VirtualArm| -> Vec<u64> {
            (0..6).map(|i| arm.snapshot(i).torque_offs).collect()
        };
        let more = |a: &[u64], b: &[u64]| a.iter().zip(b).all(|(a, b)| a > b);
        let (arm, mut b) = arm();
        let mut probe = FeetechBus::virtual_so101(&arm);
        // on from before this backend: the cycle
        probe.set_torque(true).unwrap();
        let o = offs(&arm);
        b.enable().unwrap();
        assert!(more(&offs(&arm), &o));
        // held since (a latch, a Stop): kept on
        b.disable().unwrap();
        let o = offs(&arm);
        b.enable().unwrap();
        assert_eq!(offs(&arm), o);
        b.estop().unwrap();
        b.clear_estop().unwrap();
        b.enable().unwrap();
        assert_eq!(offs(&arm), o);
        assert!(b.is_enabled());
        // let go, then on again by someone else: the cycle
        b.release_torque().unwrap();
        probe.set_torque(true).unwrap();
        let o = offs(&arm);
        b.enable().unwrap();
        assert!(more(&offs(&arm), &o));
        // written to through the bus (diagnostics): the cycle
        b.bus_mut();
        let o = offs(&arm);
        b.enable().unwrap();
        assert!(more(&offs(&arm), &o));
        // and that cycle is what clears a turn retained meanwhile (#5324),
        // though every motor reads on again by the enable
        let h = b.calibration().motors()[1].homing_offset;
        b.release_torque().unwrap();
        // RESET with the torque off: the shoulder starts from no turn
        let bus = b.bus_mut();
        bus.reset_turn_count().unwrap();
        pose(&arm, [0.0; 6]);
        bus.write_register(2, "homing_offset", 0).unwrap();
        arm.hand_to(1, 30.0, 60.0);
        arm.step(1.0);
        arm.let_go(1);
        bus.write_register(2, "homing_offset", h).unwrap();
        assert_eq!(arm.snapshot(1).turns, 1, "retained");
        probe.set_torque(true).unwrap();
        b.enable().unwrap();
        assert_eq!(arm.snapshot(1).turns, 0);
    }

    // Held since its reset, a torque read that fails refuses the enable: the
    // arm is not let go on a flag not known (a full cycle starts limp).
    #[test]
    fn an_enable_that_cannot_read_a_held_arms_torque_keeps_it_held() {
        let offs = |arm: &VirtualArm| -> Vec<u64> {
            (0..6).map(|i| arm.snapshot(i).torque_offs).collect()
        };
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.disable().unwrap();
        // what enable reads before the torque flags, answered
        let a0 = arm.stats().answers;
        check_position_mode(&mut b.bus).unwrap();
        b.read_raw().unwrap();
        let skip = u32::try_from(arm.stats().answers - a0).unwrap();
        let o = offs(&arm);
        arm.corrupt_after(skip, 1000);
        b.enable().unwrap_err();
        arm.corrupt_next(0);
        assert_eq!(offs(&arm), o, "never limp");
        assert!(!b.is_enabled());
        let mut probe = FeetechBus::virtual_so101(&arm);
        assert_eq!(probe.sync_read_register("torque_enable").unwrap(), [1; 6]);
        // the bus back: kept on, enabled
        b.enable().unwrap();
        assert_eq!(offs(&arm), o);
        assert!(b.is_enabled());
    }

    // Letting go of the arm leaves its servos at their top speed for whatever
    // drives them next; the next enable caps them again. Holding, the cap can
    // go too (a disconnect) without anything moving.
    #[test]
    fn letting_go_puts_the_servos_back_to_their_top_speed() {
        let (arm, mut b) = arm();
        b.set_speed_cap(Some(1.0)).unwrap();
        b.enable().unwrap();
        let mut probe = FeetechBus::virtual_so101(&arm);
        assert_eq!(probe.sync_read_register("goal_speed").unwrap()[0], 651);
        b.release_torque().unwrap();
        assert_eq!(probe.sync_read_register("goal_speed").unwrap(), [0; 6]);
        assert_eq!(probe.sync_read_register("torque_enable").unwrap(), [0; 6]);
        assert_eq!(b.speed_cap(), Some(1.0));
        b.enable().unwrap();
        assert_eq!(probe.sync_read_register("goal_speed").unwrap()[0], 651);
        let before = arm.joint_deg(0);
        b.release_speed_cap().unwrap();
        assert_eq!(probe.sync_read_register("goal_speed").unwrap(), [0; 6]);
        assert_eq!(probe.sync_read_register("torque_enable").unwrap(), [1; 6]);
        b.step(0.5).unwrap();
        assert!((arm.joint_deg(0) - before).abs() < 0.2);
    }

    // A cap the servos could not take is not kept: the bare backend's and the
    // gated stack's both stay as they were.
    #[test]
    fn a_speed_cap_that_was_not_written_is_not_kept() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        arm.set_mute(3, true);
        assert!(b.set_speed_cap(Some(1.0)).is_err());
        assert_eq!(b.speed_cap(), None);
        arm.set_mute(3, false);
        let arm = VirtualArm::so101();
        let mut g = gated(&arm, calibrated(&arm), 30.0);
        g.enable().unwrap();
        arm.set_mute(3, true);
        assert!(g.set_speed_cap(Some(90f64.to_radians())).is_err());
        let thirty = Some(30f64.to_radians());
        assert_eq!(
            (g.monitor().ceiling(), g.inner().speed_cap()),
            (thirty, thirty)
        );
    }

    // A tiny cap is the slowest the servo goes, 1 step/s: never 0, which is
    // its top speed.
    #[test]
    fn a_tiny_speed_cap_is_never_the_top_speed() {
        let (arm, mut b) = arm();
        b.set_speed_cap(Some(1e-4)).unwrap();
        b.enable().unwrap();
        let mut probe = FeetechBus::virtual_so101(&arm);
        assert_eq!(probe.sync_read_register("goal_speed").unwrap(), [1; 6]);
    }

    // A speed cap holds under a far goal sent straight to the backend: the
    // servos' own goal speed, not the stream of goals, keeps it.
    #[test]
    fn a_speed_cap_holds_under_a_far_goal() {
        let (arm, mut b) = arm();
        let cap = 30f64.to_radians();
        b.set_speed_cap(Some(cap)).unwrap();
        b.enable().unwrap();
        let start = arm.joint_deg(0);
        b.command_joint_positions(&[1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(1.0).unwrap();
        let moved = arm.joint_deg(0) - start;
        assert!(moved <= 30.0 + 0.5, "{moved}° in 1 s");
        assert!(moved >= 25.0, "it does move at about the cap: {moved}°");
        // lifted at once, while enabled: it hurries on
        b.set_speed_cap(None).unwrap();
        b.step(0.3).unwrap();
        assert!(
            arm.joint_deg(0) - start > 50.0,
            "{}",
            arm.joint_deg(0) - start
        );
        // refused: not a speed
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(b.set_speed_cap(Some(bad)).is_err(), "{bad}");
        }
        assert_eq!(b.speed_cap(), None);
    }

    // Set while limp, the cap waits for the enable: nothing is written to a
    // servo meant to stay limp.
    #[test]
    fn a_speed_cap_set_while_limp_is_written_at_enable() {
        // a gripper narrower than the model's range: its own scale shows
        let arm = VirtualArm::so101();
        arm.set_stops(5, -40.0, 40.0);
        let mut b = FeetechBackend::virtual_so101(&arm, calibrated(&arm)).unwrap();
        b.set_speed_cap(Some(1.0)).unwrap();
        let mut probe = FeetechBus::virtual_so101(&arm);
        assert_eq!(probe.sync_read_register("goal_speed").unwrap(), [0; 6]);
        b.enable().unwrap();
        let steps = probe.sync_read_register("goal_speed").unwrap();
        // 1 rad/s at 4096 steps a turn: 651 steps/s on the body joints; the
        // gripper by its own scale, whichever way it turns
        assert_eq!(steps[..5], [651; 5]);
        let g = b.calibration().joint_rad_per_step()[5];
        assert_eq!(steps[5], (1.0 / g.abs()).floor() as i64);
        assert!(steps[5] > 1 && steps[5] != 651, "{}", steps[5]);
        // inverted (drive mode 1) it turns the other way: the same speed
        let mut c = calibrated(&arm).to_calibration();
        let mut gm = *c.get("gripper").unwrap();
        gm.drive_mode = 1;
        c.insert("gripper", gm);
        let inv = So101Calibration::new(&c).unwrap();
        let r = inv.joint_rad_per_step()[5];
        assert!(r < 0.0);
        let b = FeetechBackend::virtual_so101(&arm, inv).unwrap();
        assert_eq!(b.speed_steps(Some(1.0))[5], (1.0 / r.abs()).floor() as i64);
    }

    #[test]
    fn a_command_moves_the_joints_there() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        let target = [0.4, -0.3, 0.6, -0.5, 1.0, 0.8];
        b.command_joint_positions(&target).unwrap();
        b.step(0.05).unwrap();
        let moving = b.read_state().unwrap();
        assert!(moving.qd.as_ref().unwrap()[0] > 0.1, "{:?}", moving.qd);
        assert!(moving.qd.as_ref().unwrap()[1] < -0.1, "{:?}", moving.qd);
        b.step(2.0).unwrap();
        let s = b.read_state().unwrap();
        for (i, (q, want)) in s.q.iter().zip(target).enumerate() {
            assert!((q - want).abs() < 0.01, "{i}: {q} vs {want}");
        }
        assert!((arm.joint_deg(0) - 0.4f64.to_degrees()).abs() < 0.3);
    }

    #[test]
    fn a_command_beyond_the_calibrated_range_stops_at_its_edge() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.command_joint_positions(&[3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        // the goal written is the range's edge (the servo's own limits would clamp
        // it too, so look at what was sent), both ways
        assert_eq!(arm.snapshot(0).goal, b.calibration().motors()[0].range_max);
        b.command_joint_positions(&[-3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(arm.snapshot(0).goal, b.calibration().motors()[0].range_min);
        b.command_joint_positions(&[3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(3.0).unwrap();
        // the recorded range ends at the stop (115°): the servo is not driven into it
        assert!(
            (arm.joint_deg(0) - 115.0).abs() < 0.5,
            "{}",
            arm.joint_deg(0)
        );
        assert!(
            arm.snapshot(0).load.abs() < 500.0,
            "{}",
            arm.snapshot(0).load
        );
    }

    #[test]
    fn estop_holds_and_latches() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.command_joint_positions(&[1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(0.2).unwrap();
        b.estop().unwrap();
        let at = arm.joint_deg(0);
        b.step(1.0).unwrap();
        assert!(
            (arm.joint_deg(0) - at).abs() < 2.0,
            "held near {at}: {}",
            arm.joint_deg(0)
        );
        assert!(arm.snapshot(0).torque_on, "holding, not limp");
        assert!(matches!(
            b.command_joint_positions(&[0.0; 6]),
            Err(Error::EStopActive)
        ));
        assert!(matches!(b.enable(), Err(Error::EStopActive)));
        b.clear_estop().unwrap();
        assert!(matches!(
            b.command_joint_positions(&[0.0; 6]),
            Err(Error::NotEnabled)
        ));
        b.enable().unwrap();
        b.command_joint_positions(&[0.0; 6]).unwrap();
    }

    #[test]
    fn disable_holds_and_release_torque_lets_go() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.command_joint_positions(&[1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(0.2).unwrap();
        b.disable().unwrap(); // mid-move
        let at = arm.joint_deg(0);
        b.step(1.0).unwrap();
        assert!(
            (arm.joint_deg(0) - at).abs() < 2.0,
            "held near {at}: {}",
            arm.joint_deg(0)
        );
        assert!(arm.snapshot(0).torque_on);
        assert!(matches!(
            b.command_joint_positions(&[0.0; 6]),
            Err(Error::NotEnabled)
        ));
        b.release_torque().unwrap();
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
        arm.hand_to(0, -20.0, 90.0);
        b.step(1.0).unwrap();
        assert!((b.read_state().unwrap().q[0].to_degrees() + 20.0).abs() < 0.3);
    }

    #[test]
    fn a_silent_motor_fails_the_read_naming_it() {
        let (arm, mut b) = arm();
        arm.set_mute(4, true);
        let e = b.read_state().unwrap_err().to_string();
        assert!(e.contains("motor 5"), "{e}");
    }

    // The backend inside Caliper's control loop: the loop enables it and anchors
    // its safety monitor (limits by model index) at the measured pose. Stepped
    // tick by tick: the loop advances a backend's own dynamics in torque mode only.
    #[test]
    fn runs_in_the_control_loop_with_the_so101_model() {
        let urdf =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../caliper-cli/zoo/so101_new_calib.urdf");
        let model = Arc::new(caliper_model::Model::from_urdf(&urdf).unwrap());
        check_so101_model(&model.joint_names).unwrap();
        // the limits the monitor applies line up with the motors: the gripper last
        assert_eq!(model.limits[5], Some((-0.174533, 1.74533)));
        assert_eq!(model.limits[0], Some((-1.91986, 1.91986)));
        let (arm, b) = arm();
        let mut cl = ControlLoop::new(b, model, 0.01).unwrap();
        let target = vec![0.3, -0.4, 0.5, 0.2, -0.6, 0.5];
        let mut sp = HoldSetpoint::new(target.clone());
        for _ in 0..400 {
            cl.step(&mut sp, None).unwrap();
            cl.backend_mut().step(0.01).unwrap();
        }
        let q = cl.backend().joint_positions();
        for (i, (q, want)) in q.iter().zip(&target).enumerate() {
            assert!((q - want).abs() < 0.02, "{i}: {q} vs {want}");
        }
        assert!((arm.joint_deg(2) - 0.5f64.to_degrees()).abs() < 1.0);
    }

    // The Studio's SO-101 (TheRobotStudio's current URDF, joints named after the
    // motors) lists its joints in the backend's order, with the gripper last.
    #[test]
    fn the_studios_so101_model_matches() {
        let urdf =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures/robots/so101.urdf");
        let model = caliper_model::Model::from_urdf(&urdf).unwrap();
        assert_eq!(model.joint_names, SO101_MOTORS);
        check_so101_model(&model.joint_names).unwrap();
        assert_eq!(model.limits[5], Some(SO101_GRIPPER_LIMITS_RAD));
    }

    #[test]
    fn a_model_in_another_order_is_refused() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        check_so101_model(&names(&SO101_MOTORS)).unwrap();
        check_so101_model(&names(&["1", "2", "3", "4", "5", "6"])).unwrap();
        let e = check_so101_model(&names(&["6", "5", "4", "3", "2", "1"])).unwrap_err();
        assert!(e.to_string().contains("shoulder_pan"), "{e}");
        assert!(check_so101_model(&names(&["1", "2"])).is_err());
    }

    // A sync write goes unanswered: a servo that missed the goals would keep its
    // old one and, with the torque on, drive there. Read back and written again.
    #[test]
    fn a_goal_a_servo_missed_is_written_again() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.command_joint_positions(&[0.0, 0.0, 1.2, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(2.0).unwrap();
        b.release_torque().unwrap();
        arm.hand_to(2, 0.0, 120.0); // the elbow's old goal is now 1.2 rad away
        b.step(1.0).unwrap();
        arm.let_go(2);
        arm.miss_sync_writes(2, 1);
        b.enable().unwrap();
        b.step(1.0).unwrap();
        assert!(arm.joint_deg(2).abs() < 0.3, "held: {}", arm.joint_deg(2));

        // the same for a hold: an e-stop mid-move
        b.command_joint_positions(&[0.0, 0.0, 1.2, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(0.2).unwrap();
        arm.miss_sync_writes(2, 1);
        b.estop().unwrap();
        let at = arm.joint_deg(2);
        b.step(1.0).unwrap();
        assert!(
            (arm.joint_deg(2) - at).abs() < 2.0,
            "held near {at}: {}",
            arm.joint_deg(2)
        );
    }

    // The goals read back fail (the line goes bad after the state read): the hold
    // falls back to servo by servo, so a servo that missed its goal still holds.
    #[test]
    fn a_hold_whose_check_fails_goes_servo_by_servo() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.command_joint_positions(&[0.0, 0.0, 1.2, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(0.2).unwrap();
        arm.miss_sync_writes(2, 1);
        // the torque and state reads (12 answers) pass; every try of the read-back fails
        arm.corrupt_after(12, 18);
        b.estop().unwrap();
        let at = arm.joint_deg(2);
        b.step(1.0).unwrap();
        assert!(
            (arm.joint_deg(2) - at).abs() < 2.0,
            "held near {at}: {}",
            arm.joint_deg(2)
        );
    }

    // An e-stop with one motor silent still holds the five that answer, and names
    // the silent one.
    #[test]
    fn estop_holds_the_motors_that_answer() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.command_joint_positions(&[1.0, -0.8, 1.0, -0.8, 1.5, 0.8])
            .unwrap();
        b.step(0.15).unwrap();
        arm.set_mute(3, true);
        let e = b.estop().unwrap_err().to_string();
        assert!(e.contains("wrist_flex (id 4)"), "{e}");
        assert!(b.is_estopped() && !b.is_enabled());
        let at: Vec<f64> = (0..6).map(|i| arm.joint_deg(i)).collect();
        b.step(1.0).unwrap();
        for i in [0, 1, 2, 4, 5] {
            assert!(
                (arm.joint_deg(i) - at[i]).abs() < 2.0,
                "{i} held near {}: {}",
                at[i],
                arm.joint_deg(i)
            );
        }
    }

    // A motor not in position mode: refused at connect, and at enable if it got
    // there after (through the raw bus). Nothing is written.
    #[test]
    fn a_motor_not_in_position_mode_is_refused() {
        let (arm, mut b) = arm();
        let cal = *b.calibration();
        b.bus_mut().set_torque(false).unwrap();
        b.bus_mut().write_register(3, "operating_mode", 1).unwrap();
        let e = b.enable().unwrap_err().to_string();
        assert!(e.contains("elbow_flex (id 3) is in mode 1"), "{e}");
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
        let e = FeetechBackend::virtual_so101(&arm, cal)
            .unwrap_err()
            .to_string();
        assert!(e.contains("elbow_flex (id 3) is in mode 1"), "{e}");
    }

    // A limp arm stays limp: on an STS3215 a goal turns the torque on, so a hold
    // writes none to a servo that is not holding.
    #[test]
    fn disable_and_estop_leave_a_limp_arm_limp() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.release_torque().unwrap();
        b.disable().unwrap();
        b.estop().unwrap();
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
    }

    #[test]
    fn enabling_again_after_a_failure_or_the_raw_bus_starts_disabled() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        arm.set_mute(3, true);
        assert!(b.enable().is_err());
        assert!(!b.is_enabled(), "a failed enable leaves it disabled");
        arm.set_mute(3, false);
        b.enable().unwrap();
        let _ = b.bus_mut();
        assert!(!b.is_enabled(), "the raw bus disables it");
        assert!(matches!(
            b.command_joint_positions(&[0.0; 6]),
            Err(Error::NotEnabled)
        ));
    }

    // A joint resting well outside its calibrated range would be driven to the
    // range's edge: enable refuses, names it, and changes nothing.
    #[test]
    fn enable_refuses_a_joint_well_outside_its_range() {
        let (arm, mut b) = arm();
        arm.set_stops(2, -150.0, 150.0);
        arm.hand_to(2, arm.joint_deg(2) + 1000.0, 120.0); // up to the new stop
        b.step(3.0).unwrap();
        arm.let_go(2);
        let e = b.enable().unwrap_err().to_string();
        assert!(e.contains("elbow_flex is") && e.contains("outside"), "{e}");
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
    }

    #[test]
    fn a_failed_enable_leaves_it_disabled() {
        let (arm, mut b) = arm();
        arm.set_mute(3, true);
        assert!(b.enable().is_err());
        assert!(!b.is_enabled());
        assert!(matches!(
            b.command_joint_positions(&[0.0; 6]),
            Err(Error::NotEnabled)
        ));
        arm.set_mute(3, false);
        arm.corrupt_next(1); // a corrupted answer on the way: retried
        b.enable().unwrap();
        b.command_joint_positions(&[0.1; 6]).unwrap();
    }
}
