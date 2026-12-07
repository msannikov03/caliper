//! The SO-101 as a [`RobotBackend`].

use super::{
    FeetechBus, SO101_IDS, SO101_MOTORS, STS3215_MODEL, ServoReading, So101Calibration, VirtualArm,
};
use crate::{Error, JointState, RobotBackend, check_finite, check_len};

/// The baud rate LeRobot's motor setup leaves an SO-101 at.
pub const SO101_BAUD: u32 = 1_000_000;

/// An SO-101 (six STS3215 servos) as a [`RobotBackend`]. Positions are the SO-101
/// model's joint angles in radians, in joint order ([`SO101_MOTORS`]), through a
/// checked [`So101Calibration`] (its angle rule is provisional until checked on a
/// real arm).
///
/// - **Connecting only reads.** It checks that the six motors answer as STS3215s
///   and hold the calibration given. It never writes their EEPROM, never moves the
///   arm and never changes its torque.
/// - **[`enable`](RobotBackend::enable)** turns the torque off and clears the turn
///   counts (RESET, the fix for LeRobot issue #5324). It then sets every goal to
///   where the joint is and turns the torque on, so the arm holds where it is. If
///   the torque was on, the arm is limp for the few milliseconds this takes. When
///   every servo has held since the backend's own RESET (after an e-stop or
///   `disable`), no turn can have been added, so it only holds, without letting go.
/// - **[`estop`](RobotBackend::estop) and [`disable`](RobotBackend::disable) hold.**
///   Every goal becomes where the joint is and the torque stays on, so a holding
///   arm does not fall. Commands are refused until [`enable`](RobotBackend::enable);
///   after an e-stop, [`clear_estop`](RobotBackend::clear_estop) is needed first.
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
    /// Torque on since our own RESET, as far as the backend knows.
    held_since_reset: bool,
    q: [f64; 6],
    qd: [f64; 6],
    readings: Vec<ServoReading>,
    t: f64,
    tick: u64,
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

    fn connect(
        mut bus: FeetechBus,
        cal: So101Calibration,
        arm: Option<VirtualArm>,
    ) -> Result<Self, Error> {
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
        let differ = cal.differences(&mut bus)?;
        if !differ.is_empty() {
            return Err(Error::Calibration(format!(
                "the motors hold a different calibration ({}). Calibrate, or load the file \
                 made for this arm",
                differ.join("; ")
            )));
        }
        let mut b = FeetechBackend {
            bus,
            cal,
            arm,
            enabled: false,
            estopped: false,
            held_since_reset: false,
            q: [0.0; 6],
            qd: [0.0; 6],
            readings: Vec::new(),
            t: 0.0,
            tick: 0,
        };
        b.read_raw()?;
        Ok(b)
    }

    pub fn calibration(&self) -> &So101Calibration {
        &self.cal
    }

    /// Each servo's last reading: raw position and speed, load, voltage,
    /// temperature, alarms.
    pub fn readings(&self) -> &[ServoReading] {
        &self.readings
    }

    /// The bus, for what the backend does not cover (diagnostics). Writes through
    /// it bypass the backend's state, so the next `enable` lets go and clears the
    /// turn counts whatever the torque shows.
    pub fn bus_mut(&mut self) -> &mut FeetechBus {
        self.held_since_reset = false;
        &mut self.bus
    }

    /// Torque off on every motor: **the arm goes limp, so support it.** Commands
    /// are refused until [`enable`](RobotBackend::enable).
    pub fn release_torque(&mut self) -> Result<(), Error> {
        self.enabled = false;
        self.held_since_reset = false;
        self.bus.set_torque(false)
    }

    /// Read every servo; update the readings, positions and velocities. Returns the
    /// raw positions.
    fn read_raw(&mut self) -> Result<[i64; 6], Error> {
        let r = self.bus.read()?;
        check_len(r.len(), 6)?;
        let raw: [i64; 6] = std::array::from_fn(|i| r[i].position);
        let speed: [i64; 6] = std::array::from_fn(|i| r[i].speed);
        self.q = self.cal.to_joint_rad(&raw)?;
        let per_step = self.cal.joint_rad_per_step();
        self.qd = std::array::from_fn(|i| speed[i] as f64 * per_step[i]);
        self.readings = r;
        Ok(raw)
    }

    /// Every goal to where its joint is. The torque is left as it is.
    fn hold(&mut self) -> Result<(), Error> {
        let raw = self.read_raw()?;
        self.bus.write_goals(&raw)
    }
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

impl RobotBackend for FeetechBackend {
    fn dof(&self) -> usize {
        6
    }

    fn joint_names(&self) -> Vec<String> {
        SO101_MOTORS.iter().map(|s| s.to_string()).collect()
    }

    fn enable(&mut self) -> Result<(), Error> {
        if self.estopped {
            return Err(Error::EStopActive);
        }
        if self.held_since_reset {
            // holding since our RESET: no turn can have been added; hold, don't
            // let go. A servo that let go (overload or heat protection) starts over.
            let torque = self.bus.sync_read_register("torque_enable")?;
            if torque.iter().all(|&t| t != 0) {
                self.hold()?;
                self.enabled = true;
                return Ok(());
            }
            self.held_since_reset = false;
        }
        // RESET drops the torque anyway (the firmware clears torque_enable), so
        // off first, on purpose; then goal = present before the torque comes back,
        // so nothing moves
        self.bus.set_torque(false)?;
        self.bus.reset_turn_count()?;
        let raw = self.read_raw()?;
        self.bus.write_goals(&raw)?;
        self.bus.set_torque(true)?;
        self.held_since_reset = true;
        self.enabled = true;
        Ok(())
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
        check_len(q.len(), 6)?;
        check_finite("q", q)?;
        if self.estopped {
            return Err(Error::EStopActive);
        }
        if !self.enabled {
            return Err(Error::NotEnabled);
        }
        let q: [f64; 6] = std::array::from_fn(|i| q[i]);
        let raw = self.cal.clamp_to_range(&self.cal.from_joint_rad(&q)?);
        self.bus.write_goals(&raw)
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
    use std::sync::Arc;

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
        for i in 0..6 {
            assert!(
                (s.q[i] - target[i]).abs() < 0.01,
                "{i}: {} vs {}",
                s.q[i],
                target[i]
            );
        }
        assert!((arm.joint_deg(0) - 0.4f64.to_degrees()).abs() < 0.3);
    }

    #[test]
    fn a_command_beyond_the_calibrated_range_stops_at_its_edge() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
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
        b.command_joint_positions(&[0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        b.step(2.0).unwrap();
        b.disable().unwrap();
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
        for i in 0..6 {
            assert!(
                (q[i] - target[i]).abs() < 0.02,
                "{i}: {} vs {}",
                q[i],
                target[i]
            );
        }
        assert!((arm.joint_deg(2) - 0.5f64.to_degrees()).abs() < 1.0);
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

    #[test]
    fn enable_after_an_estop_holds_without_letting_go() {
        let (arm, mut b) = arm();
        b.enable().unwrap();
        b.estop().unwrap();
        b.clear_estop().unwrap();
        let before = arm.stats().instructions;
        b.enable().unwrap();
        // a torque read, a state read, the goals: no torque-off, no RESET
        assert_eq!(arm.stats().instructions - before, 3);
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));

        // a servo that let go (here, through the raw bus) means the full cycle
        b.disable().unwrap();
        b.bus_mut().write_register(4, "torque_enable", 0).unwrap();
        let before = arm.stats().instructions;
        b.enable().unwrap();
        assert!(arm.stats().instructions - before > 10);
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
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
