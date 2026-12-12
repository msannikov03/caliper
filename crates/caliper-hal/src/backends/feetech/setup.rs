//! Setting the SO-101's motors up, as LeRobot's `setup_motors` and its follower's
//! `configure` do. Unlike the rest of the backend, these write EEPROM.
//!
//! - [`setup_motor`]: the one motor on the bus becomes joint `slot`'s: id `slot + 1`
//!   at 1 Mbaud. Motors leave the factory all as id 1, so each is set up alone.
//! - [`configure`]: LeRobot's settings, written to all six motors of the assembled arm.

use super::{FeetechBus, Probe, SO101_BAUD, SO101_IDS, SO101_MOTORS, STS3215_MODEL};
use crate::Error;

/// What [`setup_motor`] found, and whether it wrote anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotorSetup {
    /// The baud rate the motor answered at.
    pub was_baud: u32,
    /// The id it answered as.
    pub was_id: u8,
    /// False when it already was the joint's motor: nothing was written.
    pub changed: bool,
}

/// Clean answers required of the motor before anything is written, and after.
const CLEAN_PINGS: usize = 3;

/// Set up the one motor on the bus as the SO-101's joint `slot` (0 = shoulder_pan
/// … 5 = gripper): id `slot + 1` at 1 Mbaud, kept in its EEPROM.
///
/// Plug in only that motor: software cannot prove it is alone, and two motors at
/// one id and rate would both take every write. What is checked: every baud rate is
/// searched first (about 8 s) and exactly one motor must answer; it must be an
/// STS3215 and answer cleanly, its model and its position, before and after (two
/// motors answering as one garble each other, their positions differing). A motor
/// already set up is left as it is: nothing is written but its EEPROM lock, closed
/// if open. One set up here is left with its torque off (writing the EEPROM turns it
/// off) and its lock closed. The bus's retries and baud rate are put back afterwards.
///
/// A failure part-way (the id changed, the rate not yet) says so, and leaves a
/// motor that a second run, with it still alone, finds and finishes.
pub fn setup_motor(bus: &mut FeetechBus, slot: usize) -> Result<MotorSetup, Error> {
    if slot >= SO101_IDS.len() {
        return Err(Error::Backend(format!(
            "the SO-101 has joints 0-5, not {slot}"
        )));
    }
    let (retries, baud) = (bus.retries(), bus.baud());
    bus.set_retries(0);
    let done = set_up(bus, slot);
    bus.set_retries(retries);
    let back = if bus.baud() == baud {
        Ok(())
    } else {
        bus.set_baud(baud)
    };
    match (done, back) {
        (done, Ok(())) => done,
        (Ok(_), Err(e)) => Err(Error::Backend(format!(
            "the motor is set up, but the port could not be put back at {baud} baud: {e}"
        ))),
        (Err(e), Err(e2)) => Err(Error::Backend(format!(
            "{e}; and the port could not be put back at {baud} baud: {e2}"
        ))),
    }
}

fn set_up(bus: &mut FeetechBus, slot: usize) -> Result<MotorSetup, Error> {
    let (name, target) = (SO101_MOTORS[slot], SO101_IDS[slot]);
    let (found, shared) = find_motors(bus)?;
    if let Some((b, id)) = shared {
        return Err(Error::Backend(format!(
            "several motors answer as id {id} at {b} baud: plug in only the {name}'s motor"
        )));
    }
    let (b, id, model) = match found[..] {
        [one] => one,
        [] => {
            return Err(Error::Backend(format!(
                "no motor answers at any baud rate: plug in the {name}'s motor alone, and \
                 check that the power supply is on"
            )));
        }
        _ => {
            let list: Vec<String> = found
                .iter()
                .map(|(b, id, _)| format!("id {id} at {b} baud"))
                .collect();
            return Err(Error::Backend(format!(
                "{} motors answer ({}): plug in only the {name}'s motor",
                found.len(),
                list.join(", ")
            )));
        }
    };
    if model != STS3215_MODEL {
        return Err(Error::Backend(format!(
            "the motor is model {model}, not an STS3215 ({STS3215_MODEL}): the SO-101 is \
             built from STS3215 servos"
        )));
    }
    bus.set_baud(b)?;
    clean(bus, id, "before setup")?;
    let changed = (b, id) != (SO101_BAUD, target);
    let rest = if changed {
        write_id_and_rate(bus, b, id, target)
    } else {
        Ok(())
    }
    .and_then(|()| close_lock(bus, target));
    rest.map_err(|e| {
        Error::Backend(format!(
            "setup stopped part-way: {e}. The motor may now be id {id} or {target}, at \
             {b} or {SO101_BAUD} baud: with it still alone on the bus, run setup again, \
             which finds it wherever it is"
        ))
    })?;
    Ok(MotorSetup {
        was_baud: b,
        was_id: id,
        changed,
    })
}

/// Motor `id` at `b` becomes `target` at 1 Mbaud, and answers cleanly there.
fn write_id_and_rate(bus: &mut FeetechBus, b: u32, id: u8, target: u8) -> Result<(), Error> {
    if id != target {
        bus.change_id(id, target)?;
    }
    if b != SO101_BAUD {
        bus.change_baud(target, SO101_BAUD)?;
        bus.set_baud(SO101_BAUD)?;
    }
    clean(bus, target, "after setup")
}

/// Close motor `id`'s EEPROM lock, which writing the EEPROM opens, unless it is
/// closed already.
fn close_lock(bus: &mut FeetechBus, id: u8) -> Result<(), Error> {
    if bus.read_register(id, "lock")? != 1 {
        bus.write_register(id, "lock", 1)?;
    }
    Ok(())
}

/// A motor answering: (baud, id, model).
type Found = (u32, u8, u16);

/// What the search found: every motor answering, and the first (rate, id) whose
/// answers came back garbled.
type Search = (Vec<Found>, Option<(u32, u8)>);

/// Every motor answering, as (baud, id, model), over every baud rate the STS3215
/// knows, and the first (rate, id) (if any) whose answers come back garbled:
/// several motors answering as one id, such as fresh ones all at id 1. At each rate
/// one broadcast ping finds any id, and each of the SO-101's ids is also asked on
/// its own, so a collision the broadcast loses is still seen. A rate the port cannot
/// take is skipped (no write reaches a motor there either); a search that fails is
/// an error, as a motor could hide behind it.
fn find_motors(bus: &mut FeetechBus) -> Result<Search, Error> {
    let mut found = Vec::new();
    let mut shared = None;
    for b in FeetechBus::bauds() {
        if bus.set_baud(b).is_err() {
            continue;
        }
        let ids = bus
            .broadcast_scan()
            .map_err(|e| Error::Backend(format!("the search at {b} baud failed: {e}")))?;
        for id in SO101_IDS {
            match bus.probe(id) {
                Probe::Garbled if shared.is_none() => shared = Some((b, id)),
                Probe::Answers(m) if !ids.contains_key(&id) => found.push((b, id, m)),
                _ => {}
            }
        }
        found.extend(ids.into_iter().map(|(id, m)| (b, id, m)));
    }
    Ok((found, shared))
}

/// `CLEAN_PINGS` clean answers from motor `id`: its model, an STS3215's, and its
/// position, each read once, not retried.
fn clean(bus: &mut FeetechBus, id: u8, when: &str) -> Result<(), Error> {
    for _ in 0..CLEAN_PINGS {
        let model = bus.probe(id);
        let position = bus.read_register(id, "present_position");
        if model != Probe::Answers(STS3215_MODEL) || position.is_err() {
            return Err(Error::Backend(format!(
                "the motor did not answer cleanly as id {id} {when}: check its cable, and \
                 that it is the only motor plugged in"
            )));
        }
    }
    Ok(())
}

/// LeRobot's settings for every motor: (register, value).
const SETTINGS: [(&str, i64); 5] = [
    ("operating_mode", 0),
    ("return_delay_time", 0),
    ("p_coefficient", 16),
    ("i_coefficient", 0),
    ("d_coefficient", 32),
];

/// The gripper's caps, so it can squeeze without burning: (register, value).
pub(crate) const GRIPPER_SETTINGS: [(&str, i64); 3] = [
    ("max_torque_limit", 500),
    ("protection_current", 250),
    ("overload_torque", 25),
];

/// Write LeRobot's settings to the SO-101's six motors, as its follower does at
/// every connect: position mode, one-turn positions (Phase bit 4 clear), return
/// delay 0, P 16, I 0, D 32, and the gripper's caps (torque limit 500, protection
/// current 250, overload torque 25). These live in EEPROM; the acceleration, which
/// lives in RAM, is set at every enable instead.
///
/// The torque goes off first and stays off (LeRobot turns it back on; here enabling
/// is a separate, deliberate step), and the EEPROM lock it opens is closed again.
/// Only settings that differ are written, to spare the EEPROM, and each is read
/// back. Every motor must answer as an STS3215 first, or nothing is written.
pub fn configure(bus: &mut FeetechBus) -> Result<(), Error> {
    if bus.ids() != SO101_IDS {
        return Err(Error::Backend(format!(
            "the bus holds motors {:?}, not the SO-101's 1-6",
            bus.ids()
        )));
    }
    let models = bus.scan(&SO101_IDS)?;
    let wrong: Vec<String> = (0..6)
        .filter_map(|i| {
            let who = format!("{} (id {})", SO101_MOTORS[i], SO101_IDS[i]);
            match models.get(&SO101_IDS[i]) {
                None => Some(format!("{who} does not answer")),
                Some(&m) if m != STS3215_MODEL => Some(format!("{who} is model {m}")),
                Some(_) => None,
            }
        })
        .collect();
    if !wrong.is_empty() {
        return Err(Error::Backend(format!(
            "{}: nothing was written",
            wrong.join("; ")
        )));
    }
    let written = write_settings(bus);
    // the locks the torque-off opened are closed on every path, each tried
    let unclosed: Vec<String> = SO101_IDS
        .into_iter()
        .zip(SO101_MOTORS)
        .filter(|&(id, _)| bus.write_register(id, "lock", 1).is_err())
        .map(|(id, name)| format!("{name} (id {id})"))
        .collect();
    match (written, unclosed.is_empty()) {
        (Ok(()), true) => Ok(()),
        (Ok(()), false) => Err(Error::Backend(format!(
            "the settings are written, but the EEPROM lock of {} could not be closed",
            unclosed.join(", ")
        ))),
        (Err(e), true) => Err(e),
        (Err(e), false) => Err(Error::Backend(format!(
            "{e}; and the EEPROM lock of {} could not be closed",
            unclosed.join(", ")
        ))),
    }
}

/// The torque off, then LeRobot's settings, only those that differ, each read back.
fn write_settings(bus: &mut FeetechBus) -> Result<(), Error> {
    bus.set_torque(false)?;
    for i in 0..6 {
        let id = SO101_IDS[i];
        let phase = bus.read_register(id, "phase")?;
        let mut want: Vec<(&str, i64)> = SETTINGS.to_vec();
        want.push(("phase", phase & !0x10));
        if i == 5 {
            want.extend(GRIPPER_SETTINGS);
        }
        for (name, value) in want {
            if bus.read_register(id, name)? == value {
                continue;
            }
            bus.write_register(id, name, value)?;
            let now = bus.read_register(id, name)?;
            if now != value {
                return Err(Error::Backend(format!(
                    "{} (id {id}): {name} reads {now} after writing {value}",
                    SO101_MOTORS[i]
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::calibration::testkit::calibrate;
    use super::super::{FeetechBackend, HwSeverity, VirtualArm, diagnose, hw_codes};
    use super::*;
    use crate::RobotBackend;

    /// A fresh kit's bus, with only servo `slot` plugged in.
    fn alone(kit: &VirtualArm, slot: usize) {
        for s in 0..kit.servo_count() {
            kit.set_plugged(s, s == slot);
        }
    }

    fn snapshots(arm: &VirtualArm) -> Vec<super::super::ServoSnapshot> {
        (0..arm.servo_count()).map(|i| arm.snapshot(i)).collect()
    }

    #[test]
    fn a_new_motor_becomes_the_joint_asked_and_keeps_it() {
        let kit = VirtualArm::fresh_kit(1);
        kit.set_plugged(0, true);
        let mut bus = FeetechBus::virtual_so101(&kit);
        let done = setup_motor(&mut bus, 2).unwrap();
        let s = kit.snapshot(0);
        assert_eq!((s.torque_on, s.lock), (false, true), "{s:?}");
        assert_eq!(
            done,
            MotorSetup {
                was_baud: 1_000_000,
                was_id: 1,
                changed: true
            }
        );
        kit.power_cycle();
        assert_eq!(kit.snapshot(0).id, 3);
        assert_eq!(bus.scan(&[3]).unwrap().get(&3), Some(&STS3215_MODEL));
        assert_eq!((bus.retries(), bus.baud()), (2, 1_000_000));

        // again: found where it belongs, nothing written
        let before = (snapshots(&kit), kit.stats());
        let again = setup_motor(&mut bus, 2).unwrap();
        assert!(!again.changed);
        assert_eq!(snapshots(&kit), before.0);
        assert_eq!(kit.stats().writes, before.1.writes);
    }

    #[test]
    fn a_motor_at_another_rate_is_brought_to_1_mbaud() {
        let kit = VirtualArm::fresh_kit(1);
        kit.set_plugged(0, true);
        let mut bus = FeetechBus::virtual_so101(&kit);
        bus.change_baud(1, 57_600).unwrap();
        let done = setup_motor(&mut bus, 4).unwrap();
        assert_eq!((done.was_baud, done.was_id), (57_600, 1));
        kit.power_cycle();
        assert_eq!(bus.baud(), 1_000_000);
        assert_eq!(bus.scan(&[5]).unwrap().get(&5), Some(&STS3215_MODEL));
    }

    // Two motors on the bus: a write could reach both, so none is made.
    #[test]
    fn two_motors_are_refused_and_nothing_is_written() {
        // two new motors, both id 1: their answers collide
        let kit = VirtualArm::fresh_kit(2);
        kit.set_plugged(0, true);
        kit.set_plugged(1, true);
        let mut bus = FeetechBus::virtual_so101(&kit);
        let before = snapshots(&kit);
        let e = setup_motor(&mut bus, 0).unwrap_err().to_string();
        assert!(e.contains("several motors answer as id 1"), "{e}");
        assert_eq!(snapshots(&kit), before);

        // one already set up, one new: both answer, at their own ids
        alone(&kit, 0);
        setup_motor(&mut bus, 3).unwrap();
        kit.set_plugged(1, true);
        let before = snapshots(&kit);
        let e = setup_motor(&mut bus, 0).unwrap_err().to_string();
        assert!(
            e.contains("2 motors answer (id 1 at 1000000 baud, id 4"),
            "{e}"
        );
        assert_eq!(snapshots(&kit), before);
        assert_eq!(bus.baud(), 1_000_000);
    }

    #[test]
    fn no_motor_or_another_model_is_refused() {
        let kit = VirtualArm::fresh_kit(1);
        let mut bus = FeetechBus::virtual_so101(&kit);
        let e = setup_motor(&mut bus, 0).unwrap_err().to_string();
        assert!(e.contains("no motor answers"), "{e}");

        kit.set_plugged(0, true);
        kit.set_model(0, 1060);
        let e = setup_motor(&mut bus, 0).unwrap_err().to_string();
        assert!(e.contains("model 1060"), "{e}");
        assert!(setup_motor(&mut bus, 6).is_err());
    }

    // A whole kit, one motor at a time, then configured: the arm a LeRobot user has,
    // and the doctor finds nothing but the missing calibration.
    #[test]
    fn a_kit_set_up_one_motor_at_a_time_then_configured() {
        let kit = VirtualArm::fresh_kit(6);
        let mut bus = FeetechBus::virtual_so101(&kit);
        for slot in 0..6 {
            alone(&kit, slot);
            setup_motor(&mut bus, slot).unwrap();
        }
        for slot in 0..6 {
            kit.set_plugged(slot, true);
        }
        let r = diagnose(&mut bus, None).unwrap();
        assert!(!r.with_code(hw_codes::SETTINGS).is_empty(), "{r:?}");

        configure(&mut bus).unwrap();
        for slot in 0..6 {
            let s = kit.snapshot(slot);
            assert_eq!((s.torque_on, s.lock), (false, true), "{slot}: {s:?}");
        }
        kit.power_cycle();
        let r = diagnose(&mut bus, None).unwrap();
        let left: Vec<(&str, HwSeverity)> = r
            .findings
            .iter()
            .map(|f| (f.code.as_str(), f.severity))
            .collect();
        assert_eq!(left, [(hw_codes::CALIBRATION, HwSeverity::Info)]);
        let grip = kit.snapshot(5);
        assert!(!grip.torque_on);
        assert_eq!(bus.read_register(6, "max_torque_limit").unwrap(), 500);
        assert_eq!(bus.read_register(1, "max_torque_limit").unwrap(), 1000);
    }

    #[test]
    fn configure_sets_position_mode_and_one_turn_positions() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        bus.set_torque(false).unwrap();
        bus.write_register(3, "operating_mode", 1).unwrap();
        bus.write_register(2, "phase", 12 | 0x10).unwrap();
        arm.power_cycle();
        assert!(FeetechBackend::virtual_so101(&arm, cal).is_err());

        configure(&mut bus).unwrap();
        arm.power_cycle();
        assert_eq!(bus.read_register(2, "phase").unwrap(), 12);
        let mut b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        b.enable().unwrap();
    }

    #[test]
    fn configure_writes_nothing_unless_all_six_answer() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        bus.set_torque(false).unwrap();
        bus.write_register(1, "p_coefficient", 32).unwrap();
        arm.set_plugged(4, false);
        let before = arm.stats().writes;
        let e = configure(&mut bus).unwrap_err().to_string();
        assert!(e.contains("wrist_roll (id 5) does not answer"), "{e}");
        assert_eq!(arm.stats().writes, before);
        assert_eq!(bus.read_register(1, "p_coefficient").unwrap(), 32);
    }

    // Only what differs is written: a configured arm costs the EEPROM nothing.
    #[test]
    fn configuring_a_configured_arm_writes_only_the_torque() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        configure(&mut bus).unwrap();
        let before = arm.stats().writes;
        bus.set_torque(false).unwrap();
        let torque_off = arm.stats().writes - before;
        configure(&mut bus).unwrap();
        // the torque off, and the lock closed again on each motor
        assert_eq!(arm.stats().writes - before, 2 * torque_off + 6);
    }

    // Cut off after the rate was written but before its answer came back: the motor
    // is id 5 at 1 Mbaud, the error says what to do, and a second run finishes.
    #[test]
    fn a_setup_cut_off_part_way_is_finished_by_a_second_run() {
        let kit = VirtualArm::fresh_kit(1);
        kit.set_plugged(0, true);
        let mut bus = FeetechBus::virtual_so101(&kit);
        bus.change_baud(1, 57_600).unwrap();
        // answers before the rate's: the search (ping, model, probe of id 1; at
        // 57600, where it is), the clean check (3 × model and position), the id
        // change (torque, lock, id) and the rate change's torque and lock
        kit.corrupt_after(3 + 6 + 3 + 2, 1);
        let e = setup_motor(&mut bus, 4).unwrap_err().to_string();
        assert!(e.contains("setup stopped part-way"), "{e}");
        assert!(e.contains("run setup again"), "{e}");
        assert_eq!(bus.baud(), 1_000_000);
        assert_eq!(bus.scan(&[5]).unwrap().get(&5), Some(&STS3215_MODEL));

        let done = setup_motor(&mut bus, 4).unwrap();
        assert_eq!(
            (done.was_baud, done.was_id, done.changed),
            (1_000_000, 5, false)
        );
        assert!(kit.snapshot(0).lock);
    }

    // Two motors sharing an id other than the factory's, beside a third: the
    // collision is seen, and nothing is written.
    #[test]
    fn a_collision_at_any_so101_id_is_refused() {
        let kit = VirtualArm::fresh_kit(3);
        let mut bus = FeetechBus::virtual_so101(&kit);
        for slot in [0, 1] {
            alone(&kit, slot);
            bus.change_id(1, 3).unwrap();
        }
        for slot in 0..3 {
            kit.set_plugged(slot, true);
        }
        let before = snapshots(&kit);
        let e = setup_motor(&mut bus, 1).unwrap_err().to_string();
        assert!(e.contains("several motors answer as id 3"), "{e}");
        assert_eq!(snapshots(&kit), before);
    }

    // A configure that fails part-way still closes every lock it opened.
    #[test]
    fn a_failed_configure_closes_the_locks() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        bus.set_torque(false).unwrap();
        bus.write_register(3, "p_coefficient", 32).unwrap();
        bus.set_torque(true).unwrap();
        bus.set_retries(0);
        // the presence scan (6) and the torque off (12) go through; then elbow_flex
        // and the rest are read: corrupt from the first read of a setting on
        let before = arm.stats().answers;
        arm.corrupt_after(6 + 12 + 1, 1);
        let e = configure(&mut bus).unwrap_err().to_string();
        assert!(arm.stats().answers > before, "{e}");
        for slot in 0..6 {
            assert!(arm.snapshot(slot).lock, "{slot}: {e}");
        }
    }
}
