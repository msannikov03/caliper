//! The leader arm: a second SO-101, moved by a person's hand.

use std::collections::BTreeMap;

use super::backend::{SETTINGS, SO101_BAUD, check_motors};
use super::{FeetechBus, NormMode, SO101_IDS, SO101_MOTORS, So101Calibration, VirtualArm};
use crate::{Error, check_len};

/// A leader arm: where the hand holds it, in LeRobot's units.
///
/// **It is only ever read.** The bus is kept private and no method writes: no
/// torque, no setting, no calibration. An arm in somebody's hand must not start
/// to pull, and its calibration belongs to whoever made it.
pub struct So101Leader {
    bus: FeetechBus,
    cal: So101Calibration,
}

/// One reading of a leader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeaderReading {
    /// The body in degrees, the gripper 0 to 100.
    pub units: [f64; 6],
    /// Each motor's torque: one that is on holds its joint against the hand.
    pub torque_on: [bool; 6],
}

impl LeaderReading {
    /// The motors that hold against the hand, named, or `None`.
    pub fn held(&self) -> Option<String> {
        let on: Vec<&str> = SO101_MOTORS
            .into_iter()
            .zip(self.torque_on)
            .filter_map(|(name, on)| on.then_some(name))
            .collect();
        (!on.is_empty()).then(|| on.join(", "))
    }
}

impl So101Leader {
    /// The leader on the serial port at `path`. Refused unless its six motors
    /// answer and hold `cal`, as the follower's
    /// ([`FeetechBackend::open`](super::FeetechBackend::open)).
    pub fn open(path: &str, cal: So101Calibration) -> Result<Self, Error> {
        Self::on_bus(FeetechBus::open(path, SO101_BAUD, &SO101_IDS)?, cal)
    }

    /// A virtual leader: `arm`, which something else moves and steps.
    pub fn virtual_so101(arm: &VirtualArm, cal: So101Calibration) -> Result<Self, Error> {
        Self::on_bus(FeetechBus::virtual_so101(arm), cal)
    }

    fn on_bus(mut bus: FeetechBus, cal: So101Calibration) -> Result<Self, Error> {
        check_motors(&mut bus, &cal)?;
        Ok(Self { bus, cal })
    }

    pub fn calibration(&self) -> &So101Calibration {
        &self.cal
    }

    /// Where the hand holds it now, and whether it can.
    pub fn read(&mut self) -> Result<LeaderReading, Error> {
        // the torque first: a pose is never newer than what is known of it
        let torque = self.bus.sync_read_register("torque_enable")?;
        let raw = self.bus.sync_read_register("present_position")?;
        check_len(torque.len(), 6)?;
        check_len(raw.len(), 6)?;
        let raw: [i64; 6] = std::array::from_fn(|i| raw[i]);
        Ok(LeaderReading {
            units: self.cal.to_lerobot(&raw, NormMode::Degrees)?,
            torque_on: std::array::from_fn(|i| torque[i] != 0),
        })
    }

    /// What each servo is set to, as
    /// [`FeetechBackend::read_settings`](super::FeetechBackend::read_settings).
    pub fn read_settings(&mut self) -> Result<BTreeMap<&'static str, Vec<i64>>, Error> {
        SETTINGS
            .iter()
            .map(|&name| Ok((name, self.bus.sync_read_register(name)?)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::calibrate_virtual;
    use super::*;

    fn leader() -> (VirtualArm, So101Calibration) {
        let arm = VirtualArm::so101_leader();
        let cal = calibrate_virtual(&arm).unwrap();
        (arm, cal)
    }

    // Connecting, reading and asking for the settings write nothing at all, and
    // the arm stays limp in the hand.
    #[test]
    fn a_leader_is_never_written_to() {
        let (arm, cal) = leader();
        let writes = arm.stats().writes;
        let mut l = So101Leader::virtual_so101(&arm, cal).unwrap();
        for k in 0..50 {
            arm.hand_to(k % 6, 10.0, 60.0);
            arm.step(0.01);
            assert_eq!(l.read().unwrap().held(), None);
        }
        assert_eq!(l.read_settings().unwrap()["p_coefficient"].len(), 6);
        assert_eq!(arm.stats().writes, writes);
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
    }

    // In the units its own calibration gives: a joint in the middle of its
    // recorded travel is 0, the gripper open is 100, whatever the encoder says.
    #[test]
    fn it_reads_in_lerobots_units() {
        let (arm, cal) = leader();
        let mut l = So101Leader::virtual_so101(&arm, cal).unwrap();
        // the pan's stops are at -110 and 100: its middle is at -5
        arm.hand_to(0, -5.0, 200.0);
        arm.hand_to(5, 90.0, 200.0);
        arm.step(3.0);
        let u = l.read().unwrap().units;
        assert!(u[0].abs() < 0.2, "{u:?}");
        assert!(u[5] > 99.5, "{u:?}");
    }

    #[test]
    fn a_leader_with_another_calibration_is_refused() {
        let (arm, _) = leader();
        let other = calibrate_virtual(&VirtualArm::so101()).unwrap();
        let Err(e) = So101Leader::virtual_so101(&arm, other) else {
            panic!("connected");
        };
        assert!(e.to_string().contains("different calibration"), "{e}");
    }

    #[test]
    fn a_motor_that_holds_is_named() {
        let (arm, cal) = leader();
        let mut l = So101Leader::virtual_so101(&arm, cal).unwrap();
        FeetechBus::virtual_so101(&arm)
            .write_register(3, "torque_enable", 1)
            .unwrap();
        assert_eq!(l.read().unwrap().held().as_deref(), Some("elbow_flex"));
    }
}
