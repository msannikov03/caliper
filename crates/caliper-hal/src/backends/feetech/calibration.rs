//! LeRobot-compatible calibration of Feetech arms, the SO-101 first.
//!
//! - [`MotorCalibration`] and [`Calibration`]: LeRobot's calibration file
//!   (`~/.cache/huggingface/lerobot/calibration/robots/so101_follower/<id>.json`),
//!   read and written in its own format, so a calibration made in either tool works in
//!   the other.
//! - [`NormMode`], [`MotorCalibration::normalize`] and [`MotorCalibration::unnormalize`]:
//!   LeRobot's units, computed operation for operation as LeRobot computes them
//!   (`SerialMotorsBus._normalize` / `_unnormalize`), so the floats are the same.
//! - [`So101Calibration`]: a checked SO-101 calibration, and the joint angles of the
//!   SO-101 model it gives.
//! - [`Calibrator`]: LeRobot's calibration procedure (`record_calibration`) as steps a
//!   UI drives, plus what LeRobot leaves out: a joint that wraps around while its range
//!   is recorded is an error, and the turn counts are cleared at the end (#5324).

use std::fmt;
use std::path::Path;

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{FeetechBus, SO101_IDS};
use crate::{Error, check_finite};

/// The highest raw position of a 12-bit encoder (the STS3215's: 4096 steps a turn).
/// LeRobot's degrees are 360° per this many steps, not per 4096.
pub const MAX_RAW: i64 = 4095;

/// The largest homing offset an STS3215 holds (sign-magnitude, sign bit 11).
pub const MAX_HOMING: i64 = 2047;

/// Where half-turn homing puts the middle of every joint's travel.
const HALF_TURN: i64 = MAX_RAW / 2;

fn calib_err(msg: impl Into<String>) -> Error {
    Error::Calibration(msg.into())
}

/// One motor's calibration: LeRobot's `MotorCalibration`, field for field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotorCalibration {
    pub id: u8,
    /// 1 inverts the motor's direction. A Feetech servo has no drive-mode register:
    /// the inversion is applied in software, in the conversions below.
    pub drive_mode: u8,
    /// Subtracted from the encoder by the servo itself: `present = encoder - offset`.
    pub homing_offset: i64,
    pub range_min: i64,
    pub range_max: i64,
}

/// How LeRobot expresses a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormMode {
    /// 0 at `range_min`, 100 at `range_max` (the SO-101's gripper).
    Range0To100,
    /// −100 at `range_min`, 100 at `range_max` (the SO-101's body when
    /// `use_degrees` is off).
    RangeM100To100,
    /// Degrees from the middle of the range (the SO-101's body by default).
    Degrees,
}

impl MotorCalibration {
    fn span(&self) -> Result<(i64, i64), Error> {
        if self.range_min == self.range_max {
            return Err(calib_err(format!(
                "motor {}: range_min and range_max are equal ({})",
                self.id, self.range_min
            )));
        }
        Ok((self.range_min, self.range_max))
    }

    /// A raw position in LeRobot's units. Range modes clamp to the range first;
    /// degrees are neither clamped nor inverted (as in LeRobot).
    pub fn normalize(&self, mode: NormMode, raw: i64) -> Result<f64, Error> {
        let (lo, hi) = self.span()?;
        let inverted = self.drive_mode != 0;
        // LeRobot's `min(max_, max(min_, val))`: no panic if min > max
        let bounded = raw.max(lo).min(hi);
        // integer differences, as Python takes them, in i128: an unchecked
        // calibration's extreme values must not overflow
        let span = (i128::from(hi) - i128::from(lo)) as f64;
        let from_lo = (i128::from(bounded) - i128::from(lo)) as f64;
        Ok(match mode {
            NormMode::RangeM100To100 => {
                let n = from_lo / span * 200.0 - 100.0;
                if inverted { -n } else { n }
            }
            NormMode::Range0To100 => {
                let n = from_lo / span * 100.0;
                if inverted { 100.0 - n } else { n }
            }
            NormMode::Degrees => (raw as f64 - mid(lo, hi)) * 360.0 / MAX_RAW as f64,
        })
    }

    /// A position in LeRobot's units as a raw position, truncated toward zero as
    /// Python's `int()` does. Range modes clamp to −100/0…100 first; degrees are not
    /// clamped (see [`So101Calibration::clamp_to_range`]). A non-finite value is an
    /// error: LeRobot's range modes would clamp ±inf (and NaN) to an end of the
    /// range, but an end of the range is no answer to a NaN.
    pub fn unnormalize(&self, mode: NormMode, value: f64) -> Result<i64, Error> {
        if !value.is_finite() {
            return Err(Error::NonFinite {
                what: "position in LeRobot units",
            });
        }
        let (lo, hi) = self.span()?;
        let inverted = self.drive_mode != 0;
        let span = (i128::from(hi) - i128::from(lo)) as f64;
        let raw = match mode {
            NormMode::RangeM100To100 => {
                let v = if inverted { -value } else { value };
                let b = v.clamp(-100.0, 100.0); // finite: as Python's min(max())
                (b + 100.0) / 200.0 * span + lo as f64
            }
            NormMode::Range0To100 => {
                let v = if inverted { 100.0 - value } else { value };
                let b = v.clamp(0.0, 100.0);
                b / 100.0 * span + lo as f64
            }
            NormMode::Degrees => value * MAX_RAW as f64 / 360.0 + mid(lo, hi),
        };
        raw_from(raw, "position in LeRobot units")
    }
}

fn mid(lo: i64, hi: i64) -> f64 {
    (i128::from(lo) + i128::from(hi)) as f64 / 2.0
}

/// `x` truncated toward zero (Python's `int()`), or an error if no raw position
/// could be that far out (`as i64` would quietly saturate).
fn raw_from(x: f64, what: &'static str) -> Result<i64, Error> {
    if !x.is_finite() {
        return Err(Error::NonFinite { what });
    }
    if x.abs() >= 2f64.powi(52) {
        return Err(calib_err(format!("{what}: {x} is no position")));
    }
    Ok(x as i64)
}

/// A calibration file: each motor's calibration by name, in the order of the file
/// (LeRobot writes the bus order).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Calibration {
    motors: Vec<(String, MotorCalibration)>,
}

impl Calibration {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a motor, or replace the one of that name in place.
    pub fn insert(&mut self, name: impl Into<String>, cal: MotorCalibration) {
        let name = name.into();
        match self.motors.iter_mut().find(|(n, _)| *n == name) {
            Some((_, c)) => *c = cal,
            None => self.motors.push((name, cal)),
        }
    }

    pub fn get(&self, name: &str) -> Option<&MotorCalibration> {
        self.motors.iter().find(|(n, _)| n == name).map(|(_, c)| c)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &MotorCalibration)> {
        self.motors.iter().map(|(n, c)| (n.as_str(), c))
    }

    pub fn len(&self) -> usize {
        self.motors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.motors.is_empty()
    }

    /// Parse a LeRobot calibration file.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        serde_json::from_str(text)
            .map_err(|e| calib_err(format!("not a LeRobot calibration file: {e}")))
    }

    /// The file LeRobot writes: JSON indented by four spaces, motors in order.
    pub fn to_json(&self) -> String {
        let mut buf = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(b"    ");
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
        // names are strings and values integers: serialising to memory cannot fail
        if self.serialize(&mut ser).is_err() {
            unreachable!("a calibration always serialises");
        }
        String::from_utf8(buf).unwrap_or_default()
    }

    pub fn load(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| calib_err(format!("{}: {e}", path.display())))?;
        Self::from_json(&text).map_err(|e| calib_err(format!("{}: {e}", path.display())))
    }

    /// Write the file, creating its folder. The write is atomic (a temporary file,
    /// flushed to disk, renamed over the old one), and a file it replaces is kept
    /// beside it as `<name>.prev` (written the same way).
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let io = |e: std::io::Error| calib_err(format!("{}: {e}", path.display()));
        if path.file_name().is_none() {
            return Err(calib_err(format!("{}: not a file name", path.display())));
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(io)?;
        }
        let with = |ext: &str| {
            let mut p = path.as_os_str().to_owned();
            p.push(ext);
            std::path::PathBuf::from(p)
        };
        let write_synced = |to: &Path, bytes: &[u8]| -> std::io::Result<()> {
            use std::io::Write;
            let mut f = std::fs::File::create(to)?;
            f.write_all(bytes)?;
            f.sync_all()
        };
        if path.exists() {
            let old = std::fs::read(path).map_err(io)?;
            write_synced(&with(".prev.tmp"), &old).map_err(io)?;
            std::fs::rename(with(".prev.tmp"), with(".prev")).map_err(io)?;
        }
        write_synced(&with(".tmp"), self.to_json().as_bytes()).map_err(io)?;
        std::fs::rename(with(".tmp"), path).map_err(io)
    }
}

impl Serialize for Calibration {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(self.motors.len()))?;
        for (name, cal) in &self.motors {
            m.serialize_entry(name, cal)?;
        }
        m.end()
    }
}

impl<'de> Deserialize<'de> for Calibration {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Motors;
        impl<'de> Visitor<'de> for Motors {
            type Value = Calibration;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object of motor name to calibration")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Calibration, A::Error> {
                let mut motors: Vec<(String, MotorCalibration)> = Vec::new();
                while let Some((name, cal)) = m.next_entry::<String, MotorCalibration>()? {
                    if motors.iter().any(|(n, _)| *n == name) {
                        return Err(de::Error::custom(format!("motor {name:?} appears twice")));
                    }
                    motors.push((name, cal));
                }
                Ok(Calibration { motors })
            }
        }
        d.deserialize_map(Motors)
    }
}

/// The SO-101's motors in joint order, LeRobot's names (ids 1–6).
pub const SO101_MOTORS: [&str; 6] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
];

/// The joint given the whole encoder instead of a recorded range (it turns freely).
const WRIST_ROLL: usize = 4;
const GRIPPER: usize = 5;

/// The SO-101 model's gripper joint limits, radians (`so101_new_calib.urdf`, the
/// same in TheRobotStudio's current file and in Caliper's zoo copy).
pub const SO101_GRIPPER_LIMITS_RAD: (f64, f64) = (-0.174533, 1.74533);

/// A checked SO-101 calibration: the six motors, ids 1–6, ranges inside the encoder,
/// homing offsets the servos can hold.
///
/// **Joint angles are provisional until checked on a real arm.** The rule: a body
/// joint's model angle is LeRobot's degrees in radians, plus a per-joint zero offset
/// (0 by default). That is what LeRobot's end-effector examples feed the model, and
/// TheRobotStudio's README says the model's zero is the middle of the range. The
/// gripper's 0–100 maps linearly onto the model's gripper limits, 0 = lower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct So101Calibration {
    motors: [MotorCalibration; 6],
    /// Added to each body joint's angle: where the middle of its recorded travel
    /// sits in the model. 0 when the travel is symmetric about the model's zero.
    pub joint_zero_rad: [f64; 5],
}

impl So101Calibration {
    /// Check a calibration file's contents for the SO-101.
    pub fn new(cal: &Calibration) -> Result<Self, Error> {
        if let Some((name, _)) = cal.iter().find(|(n, _)| !SO101_MOTORS.contains(n)) {
            return Err(calib_err(format!("not an SO-101 motor: {name:?}")));
        }
        let mut motors = [MotorCalibration {
            id: 0,
            drive_mode: 0,
            homing_offset: 0,
            range_min: 0,
            range_max: MAX_RAW,
        }; 6];
        for (i, name) in SO101_MOTORS.iter().enumerate() {
            let m = cal
                .get(name)
                .ok_or_else(|| calib_err(format!("missing motor {name:?}")))?;
            check_motor(name, SO101_IDS[i], m)?;
            motors[i] = *m;
        }
        Ok(Self {
            motors,
            joint_zero_rad: [0.0; 5],
        })
    }

    pub fn motors(&self) -> &[MotorCalibration; 6] {
        &self.motors
    }

    /// As a calibration file's contents, in joint order.
    pub fn to_calibration(&self) -> Calibration {
        let mut c = Calibration::new();
        for (name, m) in SO101_MOTORS.iter().zip(self.motors) {
            c.insert(*name, m);
        }
        c
    }

    /// Raw positions in LeRobot's units: the body in `body` (LeRobot's default is
    /// degrees), the gripper 0–100.
    pub fn to_lerobot(&self, raw: &[i64; 6], body: NormMode) -> Result<[f64; 6], Error> {
        let mut out = [0.0; 6];
        for i in 0..6 {
            out[i] = self.motors[i].normalize(mode_of(i, body), raw[i])?;
        }
        Ok(out)
    }

    pub fn from_lerobot(&self, v: &[f64; 6], body: NormMode) -> Result<[i64; 6], Error> {
        let mut out = [0; 6];
        for i in 0..6 {
            out[i] = self.motors[i].unnormalize(mode_of(i, body), v[i])?;
        }
        Ok(out)
    }

    /// Values in LeRobot's units, the body in `body`, with the body in degrees. Unlike
    /// [`from_lerobot`](Self::from_lerobot), neither rounded to a step nor clamped.
    pub fn lerobot_in_degrees(&self, v: &[f64; 6], body: NormMode) -> [f64; 6] {
        std::array::from_fn(|i| {
            if i == GRIPPER || body != NormMode::RangeM100To100 {
                return v[i];
            }
            let m = &self.motors[i];
            let half = (m.range_max - m.range_min) as f64 / 2.0 * 360.0 / MAX_RAW as f64;
            // (LeRobot's degrees take no notice of the drive mode, its -100 to 100 do)
            let sign = if m.drive_mode != 0 { -1.0 } else { 1.0 };
            sign * v[i] / 100.0 * half
        })
    }

    /// Values in LeRobot's units (the body in degrees, the gripper 0 to 100) as
    /// this arm's joint angles, radians: how a follower takes a leader's pose.
    /// The angle [`to_joint_rad`](Self::to_joint_rad) gives the raw position
    /// they stand for, without LeRobot's rounding to a step on the way. Not
    /// clamped.
    pub fn lerobot_to_joint_rad(&self, v: &[f64; 6]) -> [f64; 6] {
        let (lo, hi) = SO101_GRIPPER_LIMITS_RAD;
        std::array::from_fn(|i| {
            if i == GRIPPER {
                // (a drive mode is in the 0 to 100 already)
                lo + v[i] / 100.0 * (hi - lo)
            } else {
                v[i].to_radians() + self.joint_zero_rad[i]
            }
        })
    }

    /// The other way: joint angles, radians, in LeRobot's units with the body in `body`.
    pub fn joint_rad_to_lerobot(&self, q: &[f64; 6], body: NormMode) -> [f64; 6] {
        let (lo, hi) = SO101_GRIPPER_LIMITS_RAD;
        // what 100 stands for, in degrees
        let full = self.lerobot_in_degrees(&[100.0; 6], body);
        std::array::from_fn(|i| {
            if i == GRIPPER {
                (q[i] - lo) / (hi - lo) * 100.0
            } else {
                (q[i] - self.joint_zero_rad[i]).to_degrees() / full[i] * 100.0
            }
        })
    }

    /// Raw positions as the SO-101 model's joint angles, radians (provisional rule,
    /// see the type).
    pub fn to_joint_rad(&self, raw: &[i64; 6]) -> Result<[f64; 6], Error> {
        let mut q = [0.0; 6];
        for i in 0..5 {
            let deg = self.motors[i].normalize(NormMode::Degrees, raw[i])?;
            q[i] = deg.to_radians() + self.joint_zero_rad[i];
        }
        // the gripper linearly onto the model's limits, not clamped (as the body
        // joints): a reading past the range stays past it
        let g = &self.motors[GRIPPER];
        let (lo, hi) = g.span()?;
        let mut frac = (i128::from(raw[GRIPPER]) - i128::from(lo)) as f64 / (hi - lo) as f64;
        if g.drive_mode != 0 {
            frac = 1.0 - frac;
        }
        let (glo, ghi) = SO101_GRIPPER_LIMITS_RAD;
        q[GRIPPER] = glo + frac * (ghi - glo);
        Ok(q)
    }

    /// Model joint angles as raw goals, each to the nearest step: the inverse of
    /// [`to_joint_rad`](Self::to_joint_rad), so a position read and sent back is the
    /// same step (LeRobot's `unnormalize` truncates, which can lose a step on the
    /// way round). Not clamped, the gripper included: see
    /// [`clamp_to_range`](Self::clamp_to_range).
    pub fn from_joint_rad(&self, q: &[f64; 6]) -> Result<[i64; 6], Error> {
        check_finite("q", q)?;
        let mut raw = [0; 6];
        for i in 0..5 {
            let m = &self.motors[i];
            let deg = (q[i] - self.joint_zero_rad[i]).to_degrees();
            let x = deg * MAX_RAW as f64 / 360.0 + mid(m.range_min, m.range_max);
            raw[i] = raw_from(x.round(), "joint angle")?;
        }
        let g = &self.motors[GRIPPER];
        let (lo, hi) = SO101_GRIPPER_LIMITS_RAD;
        let mut frac = (q[GRIPPER] - lo) / (hi - lo);
        if g.drive_mode != 0 {
            frac = 1.0 - frac;
        }
        let x = frac * (g.range_max as f64 - g.range_min as f64) + g.range_min as f64;
        raw[GRIPPER] = raw_from(x.round(), "gripper angle")?;
        Ok(raw)
    }

    /// How far one raw step turns each joint of the model, radians: a servo's
    /// speed in steps/s times this is the joint's velocity. Signed: a gripper
    /// inverted in software turns the other way.
    pub fn joint_rad_per_step(&self) -> [f64; 6] {
        let mut out = [std::f64::consts::TAU / MAX_RAW as f64; 6];
        let g = self.motors[GRIPPER];
        let (lo, hi) = SO101_GRIPPER_LIMITS_RAD;
        let sign = if g.drive_mode != 0 { -1.0 } else { 1.0 };
        out[GRIPPER] = sign * (hi - lo) / (g.range_max - g.range_min) as f64;
        out
    }

    /// The joint ranges goals may span, model joint angles in radians: each
    /// motor's calibrated range (its stops, as recorded) intersected with the
    /// model's limit where it has one, then shrunk by `margin` at both ends, so
    /// no goal drives a joint into a mechanical stop (where the servo stalls,
    /// heats and trips its overload). Refused when a joint keeps no range.
    pub fn soft_limits(
        &self,
        model: &[Option<(f64, f64)>],
        margin: f64,
    ) -> Result<[(f64, f64); 6], Error> {
        if !(margin.is_finite() && margin >= 0.0) {
            return Err(calib_err(format!("a margin of {margin} rad is not one")));
        }
        crate::check_len(model.len(), 6)?;
        let lows = self.to_joint_rad(&self.motors.map(|m| m.range_min))?;
        let highs = self.to_joint_rad(&self.motors.map(|m| m.range_max))?;
        let mut out = [(0.0, 0.0); 6];
        for i in 0..6 {
            // an inverted motor (drive mode) maps its range the other way round
            let (mut lo, mut hi) = (lows[i].min(highs[i]), lows[i].max(highs[i]));
            if let Some((mlo, mhi)) = model[i] {
                // f64::max and min drop a NaN: refuse it here instead
                if mlo.is_nan() || mhi.is_nan() {
                    return Err(calib_err(format!(
                        "{}: the model's limits [{mlo}, {mhi}] are not a range",
                        SO101_MOTORS[i]
                    )));
                }
                lo = lo.max(mlo);
                hi = hi.min(mhi);
            }
            let (lo, hi) = (lo + margin, hi - margin);
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(calib_err(format!(
                    "{}: no range left between its stops and the model's limits, {:.1}° kept clear of each",
                    SO101_MOTORS[i],
                    margin.to_degrees()
                )));
            }
            out[i] = (lo, hi);
        }
        Ok(out)
    }

    /// Raw positions clamped into each motor's calibrated range.
    pub fn clamp_to_range(&self, raw: &[i64; 6]) -> [i64; 6] {
        let mut out = *raw;
        for (r, m) in out.iter_mut().zip(&self.motors) {
            *r = (*r).clamp(m.range_min, m.range_max);
        }
        out
    }

    /// Write the homing offsets and position limits into the motors' EEPROM, then
    /// read them back. The torque must already be off (the arm limp): with it on on
    /// any motor this fails and writes nothing.
    pub fn write_to(&self, bus: &mut FeetechBus) -> Result<(), Error> {
        check_bus(bus)?;
        let torque = bus.sync_read_register("torque_enable")?;
        if let Some(i) = torque.iter().position(|&t| t != 0) {
            return Err(calib_err(format!(
                "{}: torque is on; turn it off (support the arm) before writing a calibration",
                SO101_MOTORS[i]
            )));
        }
        // torque is off already; this also opens the EEPROM lock
        bus.set_torque(false)?;
        for m in &self.motors {
            bus.write_register(m.id, "homing_offset", m.homing_offset)?;
            bus.write_register(m.id, "min_position_limit", m.range_min)?;
            bus.write_register(m.id, "max_position_limit", m.range_max)?;
        }
        let differ = self.differences(bus)?;
        if differ.is_empty() {
            Ok(())
        } else {
            Err(calib_err(format!(
                "written but read back different: {}",
                differ.join("; ")
            )))
        }
    }

    /// Where the motors' homing offsets and position limits differ from this
    /// calibration, one line per motor; empty when they hold it (LeRobot's
    /// `is_calibrated`, which compares the same three registers).
    pub fn differences(&self, bus: &mut FeetechBus) -> Result<Vec<String>, Error> {
        check_bus(bus)?;
        let homing = bus.sync_read_register("homing_offset")?;
        let mins = bus.sync_read_register("min_position_limit")?;
        let maxes = bus.sync_read_register("max_position_limit")?;
        let mut out = Vec::new();
        for (i, m) in self.motors.iter().enumerate() {
            let held = (homing[i], mins[i], maxes[i]);
            if held != (m.homing_offset, m.range_min, m.range_max) {
                out.push(format!(
                    "{}: motor holds offset {} range {}..{}, calibration has {} {}..{}",
                    SO101_MOTORS[i],
                    held.0,
                    held.1,
                    held.2,
                    m.homing_offset,
                    m.range_min,
                    m.range_max
                ));
            }
        }
        Ok(out)
    }
}

fn mode_of(i: usize, body: NormMode) -> NormMode {
    if i == GRIPPER {
        NormMode::Range0To100
    } else {
        body
    }
}

fn check_motor(name: &str, id: u8, m: &MotorCalibration) -> Result<(), Error> {
    if m.id != id {
        return Err(calib_err(format!(
            "{name}: id {}, the SO-101's is {id}",
            m.id
        )));
    }
    if m.drive_mode > 1 {
        return Err(calib_err(format!(
            "{name}: drive_mode {} (0 or 1)",
            m.drive_mode
        )));
    }
    if !(0 <= m.range_min && m.range_min < m.range_max && m.range_max <= MAX_RAW) {
        return Err(calib_err(format!(
            "{name}: range {}..{} (needs 0 <= min < max <= {MAX_RAW})",
            m.range_min, m.range_max
        )));
    }
    if !(-MAX_HOMING..=MAX_HOMING).contains(&m.homing_offset) {
        return Err(calib_err(format!(
            "{name}: homing offset {} (an STS3215 holds -{MAX_HOMING}..{MAX_HOMING})",
            m.homing_offset
        )));
    }
    Ok(())
}

fn check_bus(bus: &FeetechBus) -> Result<(), Error> {
    if bus.ids() != SO101_IDS {
        return Err(calib_err(format!(
            "the bus holds motors {:?}, not the SO-101's 1-6",
            bus.ids()
        )));
    }
    Ok(())
}

fn read_present(bus: &mut FeetechBus) -> Result<[i64; 6], Error> {
    let v = bus.sync_read_register("present_position")?;
    v.try_into().map_err(|v: Vec<i64>| Error::DofMismatch {
        expected: 6,
        got: v.len(),
    })
}

/// LeRobot's factory calibration (`reset_calibration`): homing offset 0, limits over
/// the whole encoder.
fn reset_factory(bus: &mut FeetechBus) -> Result<(), Error> {
    for id in SO101_IDS {
        bus.write_register(id, "homing_offset", 0)?;
        bus.write_register(id, "min_position_limit", 0)?;
        bus.write_register(id, "max_position_limit", MAX_RAW)?;
    }
    Ok(())
}

/// The homing offset that makes `present` (read with offset 0) a half turn, 2047.
/// LeRobot's `_get_half_turn_homings` for a Feetech (`present = encoder - offset`),
/// clamped to what the register holds: an encoder at 4095 ends one step off, at 2048.
pub(crate) fn half_turn_homing(present: i64) -> i64 {
    (present - HALF_TURN).clamp(-MAX_HOMING, MAX_HOMING)
}

/// One motor's row while its range is recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeRow {
    pub min: i64,
    pub present: i64,
    pub max: i64,
}

/// LeRobot's SO-101 calibration (`record_calibration`), as steps a UI drives:
///
/// 1. [`start`](Self::start): the arm goes limp. Support it.
/// 2. [`set_middle`](Self::set_middle) with every joint held in the middle of its
///    travel: that pose becomes a half turn on every motor, so no joint's travel
///    crosses its encoder's wrap.
/// 3. [`sample`](Self::sample), as often as the UI likes, while each joint is moved
///    through its whole travel (the wrist roll is not recorded: it gets the whole
///    encoder).
/// 4. [`finish`](Self::finish): the ranges are written to the motors, and the turn
///    counts cleared.
///
/// Nothing here sleeps or waits; the caller paces the samples.
#[derive(Debug)]
pub struct Calibrator {
    homing: Option<[i64; 6]>,
    min: [i64; 6],
    max: [i64; 6],
    last: [i64; 6],
}

impl Calibrator {
    /// Torque off on every motor (**the arm goes limp: support it first**), position
    /// mode, factory calibration.
    pub fn start(bus: &mut FeetechBus) -> Result<Self, Error> {
        check_bus(bus)?;
        bus.set_torque(false)?;
        for id in SO101_IDS {
            bus.write_register(id, "operating_mode", 0)?;
        }
        reset_factory(bus)?;
        Ok(Self {
            homing: None,
            min: [0; 6],
            max: [0; 6],
            last: [0; 6],
        })
    }

    /// With every joint held in the middle of its travel: the homing offsets that
    /// make that pose 2047 on every motor (LeRobot's `set_half_turn_homings`). Can be
    /// called again to start the recording over. Returns the offsets.
    pub fn set_middle(&mut self, bus: &mut FeetechBus) -> Result<[i64; 6], Error> {
        check_bus(bus)?;
        // whatever happens below, the old middle no longer holds
        self.homing = None;
        // limp (and the EEPROM open): a new offset under torque would jerk the arm
        bus.set_torque(false)?;
        reset_factory(bus)?;
        let offsets = read_present(bus)?.map(half_turn_homing);
        for (id, off) in SO101_IDS.into_iter().zip(offsets) {
            bus.write_register(id, "homing_offset", off)?;
        }
        let now = read_present(bus)?;
        self.min = now;
        self.max = now;
        self.last = now;
        self.homing = Some(offsets);
        Ok(offsets)
    }

    /// One reading while the joints are moved through their travel. Returns each
    /// motor's lowest, present and highest position so far. A joint that jumps more
    /// than half a turn between two readings has wrapped around its encoder: the
    /// middle was set too far from the middle of its travel, and this fails; the
    /// recording is then over (set the middle again). Sample often (every 50 ms or
    /// so): no hand turns a joint half a turn in that time, so a jump that large
    /// can only be a wrap.
    pub fn sample(&mut self, bus: &mut FeetechBus) -> Result<[RangeRow; 6], Error> {
        check_bus(bus)?;
        if self.homing.is_none() {
            return Err(calib_err("set the middle pose first"));
        }
        // a joint could wrap and come back while reads fail, unseen: the
        // recording is over
        let now = read_present(bus).inspect_err(|_| self.homing = None)?;
        for i in (0..6).filter(|&i| i != WRIST_ROLL) {
            if (now[i] - self.last[i]).abs() > HALF_TURN {
                self.homing = None;
                return Err(calib_err(format!(
                    "{} jumped from {} to {}: it wrapped around its encoder. Set the \
                     middle again with the joint nearer the middle of its travel",
                    SO101_MOTORS[i], self.last[i], now[i]
                )));
            }
        }
        for ((lo, hi), &n) in self.min.iter_mut().zip(&mut self.max).zip(&now) {
            *lo = (*lo).min(n);
            *hi = (*hi).max(n);
        }
        self.last = now;
        Ok(std::array::from_fn(|i| RangeRow {
            min: self.min[i],
            present: now[i],
            max: self.max[i],
        }))
    }

    /// The calibration: each joint's recorded travel, the wrist roll the whole
    /// encoder. Writes it to the motors, clears their turn counts (RESET: a joint
    /// moved across its encoder's zero while limp would otherwise keep a turn, and
    /// run a full turn into its stop at the first goal, LeRobot #5324) and leaves
    /// the torque off. Fails, naming them, if joints did not move. Can be called
    /// again after a failure part-way (a bus error): it writes everything again.
    pub fn finish(&mut self, bus: &mut FeetechBus) -> Result<So101Calibration, Error> {
        let Some(homing) = self.homing else {
            return Err(calib_err("set the middle pose first"));
        };
        // every SO-101 joint travels 90° or more: under MIN_TRAVEL_DEG, it was
        // jostled, not taken to its stops
        let still: Vec<String> = (0..6)
            .filter(|&i| i != WRIST_ROLL)
            .filter_map(|i| {
                let travel = (self.max[i] - self.min[i]) as f64 / STEPS_PER_DEG;
                (travel < MIN_TRAVEL_DEG).then(|| match self.max[i] == self.min[i] {
                    true => SO101_MOTORS[i].to_string(),
                    false => format!("{} (only {travel:.1}°)", SO101_MOTORS[i]),
                })
            })
            .collect();
        if !still.is_empty() {
            return Err(calib_err(format!("did not move: {}", still.join(", "))));
        }
        let mut file = Calibration::new();
        for i in 0..6 {
            let (range_min, range_max) = if i == WRIST_ROLL {
                (0, MAX_RAW)
            } else {
                (self.min[i], self.max[i])
            };
            file.insert(
                SO101_MOTORS[i],
                MotorCalibration {
                    id: SO101_IDS[i],
                    drive_mode: 0,
                    homing_offset: homing[i],
                    range_min,
                    range_max,
                },
            );
        }
        let cal = So101Calibration::new(&file)?;
        cal.write_to(bus)?;
        bus.reset_turn_count()?;
        Ok(cal)
    }
}

/// Encoder steps per degree of motor rotation.
const STEPS_PER_DEG: f64 = (MAX_RAW + 1) as f64 / 360.0;

/// The least travel a calibration records for a joint, degrees: every SO-101
/// joint travels 90° or more, so less is a joint jostled, not taken to its stops.
const MIN_TRAVEL_DEG: f64 = 10.0;

/// How near a recorded stop a reading must come for that stop to count as
/// touched again, degrees. Farther short of it, the joint was not taken there.
/// Wider than a tooth of the STS3215's 25-tooth horn spline (14.4°), the usual
/// slip, so a slipped horn reads as an error, not as a stop not reached.
pub const STOP_REACHED_DEG: f64 = 20.0;

/// One stop of one joint in a [`CalibrationCheck`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StopCheck {
    /// Not taken near its recorded stop yet: `short_deg` to go.
    NotReached { short_deg: f64 },
    /// Taken to it: where the stop reads now less where it was recorded,
    /// degrees, positive the way the joint's reading grows. About zero: they
    /// agree. Both stops off the same way by the same amount: the joint shifted
    /// (a slipped horn). One stop off outward: the recording did not reach it.
    Reached { error_deg: f64 },
}

/// One joint's row in a [`CalibrationCheck`]: its two stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointCheck {
    pub low: StopCheck,
    pub high: StopCheck,
}

impl JointCheck {
    /// How far the whole joint shifted, degrees, when both stops were reached
    /// and are off the same way by about the same amount (within 2°), beyond
    /// 1°: a horn that slipped on its spline, or a motor swapped and given the
    /// old calibration. `None` otherwise.
    pub fn shift_deg(&self) -> Option<f64> {
        let (StopCheck::Reached { error_deg: lo }, StopCheck::Reached { error_deg: hi }) =
            (self.low, self.high)
        else {
            return None;
        };
        shifted(lo, hi).then_some((lo + hi) / 2.0)
    }
}

/// Both stops off alike: within 2° of each other and on average beyond 1° (so
/// the same way, then: opposite errors within 2° average under 1°).
fn shifted(lo: f64, hi: f64) -> bool {
    (lo - hi).abs() <= 2.0 && ((lo + hi) / 2.0).abs() > 1.0
}

/// The calibration check: with the calibration written and the arm limp, each
/// joint is taken to both of its stops again, and each stop's reading is
/// compared with the one recorded. The error per stop is in degrees of motor
/// rotation. It catches a horn that slipped on its spline (both stops off by the
/// same amount, the same way), a stop the recording did not quite reach (that
/// stop off, past it), and a joint whose reading jumps. A motor swapped since
/// holds its own calibration, so the check refuses to start; given the old one,
/// it shows as a shift.
/// It cannot see the firmware's turn count (#5324): that lives in the position
/// controller, not in the position read; the backend clears it and sets every
/// goal to the present position before the torque goes on.
///
/// The wrist roll has no stops (its calibration is the whole encoder): it is not
/// checked. Nothing here sleeps; the caller paces the samples, as for
/// [`Calibrator`].
#[derive(Debug)]
pub struct CalibrationCheck {
    cal: So101Calibration,
    min: [i64; 6],
    max: [i64; 6],
    last: [i64; 6],
    /// Why the check failed, once it has: a reading that jumped, or a read that
    /// failed (a joint could wrap and come back unseen meanwhile). Kept: the
    /// check is over, and passes no more.
    failed: Option<String>,
}

impl CalibrationCheck {
    /// The motors must hold `cal` (a check of a calibration the motors do not
    /// hold would measure nothing; refused, nothing is written and the torque is
    /// left as it was), then the torque goes off: **the arm goes limp, support
    /// it first**.
    pub fn start(bus: &mut FeetechBus, cal: &So101Calibration) -> Result<Self, Error> {
        check_bus(bus)?;
        // a file can hold a joint jostled rather than taken to its stops (the
        // calibration here refuses one; LeRobot's does not)
        let short: Vec<String> = (0..6)
            .filter(|&i| i != WRIST_ROLL)
            .filter_map(|i| {
                let m = &cal.motors()[i];
                let travel = (m.range_max - m.range_min) as f64 / STEPS_PER_DEG;
                (travel < MIN_TRAVEL_DEG).then(|| format!("{} ({travel:.1}°)", SO101_MOTORS[i]))
            })
            .collect();
        if !short.is_empty() {
            return Err(calib_err(format!(
                "this calibration records almost no travel for {}: calibrate again",
                short.join(", ")
            )));
        }
        let differ = cal.differences(bus)?;
        if !differ.is_empty() {
            return Err(calib_err(format!(
                "the motors hold a different calibration ({})",
                differ.join("; ")
            )));
        }
        // read while the arm still holds: a refusal leaves it as it was
        let now = read_present(bus)?;
        bus.set_torque(false).map_err(|e| {
            calib_err(format!(
                "turning the torque off failed ({e}): some joints may be limp and \
                 others holding. Support the arm, turn the torque off and start again"
            ))
        })?;
        Ok(Self {
            cal: *cal,
            min: now,
            max: now,
            last: now,
            failed: None,
        })
    }

    /// One reading while the joints are taken to their stops. A joint whose
    /// reading jumps half a turn or more between two readings (which way it
    /// went is then unknown) fails the check
    /// (sample every 50 ms or so, as for the calibration: no hand turns a joint
    /// that far in that time).
    pub fn sample(&mut self, bus: &mut FeetechBus) -> Result<[JointCheck; 6], Error> {
        check_bus(bus)?;
        if let Some(why) = &self.failed {
            return Err(calib_err(why.clone()));
        }
        let now = match read_present(bus) {
            Ok(now) => now,
            Err(e) => {
                self.failed = Some(format!("a reading failed ({e}): start the check again"));
                return Err(e);
            }
        };
        for i in (0..6).filter(|&i| i != WRIST_ROLL) {
            if (now[i] - self.last[i]).abs() > HALF_TURN {
                let why = format!(
                    "{} jumped from {} to {}: its reading wrapped around the encoder. \
                     Calibrate again",
                    SO101_MOTORS[i], self.last[i], now[i]
                );
                self.failed = Some(why.clone());
                return Err(calib_err(why));
            }
        }
        for ((lo, hi), &n) in self.min.iter_mut().zip(&mut self.max).zip(&now) {
            *lo = (*lo).min(n);
            *hi = (*hi).max(n);
        }
        self.last = now;
        Ok(self.rows())
    }

    /// Each joint's two stops so far, while the joints are being moved. A stop
    /// is reached once the joint has come within the window of it (20°, at most
    /// a third of the travel), and stays reached. The wrist roll's are always
    /// [`StopCheck::Reached`] with no error: it has none to check.
    ///
    /// A joint shifted by more than the window (two teeth, say) never reaches
    /// one of its stops here: mid-sweep, it reads the same as a recording that
    /// fell short of a stop. Once every joint has been to both stops,
    /// [`final_rows`](Self::final_rows) tells the two apart.
    pub fn rows(&self) -> [JointCheck; 6] {
        std::array::from_fn(|i| {
            if i == WRIST_ROLL {
                let none = StopCheck::Reached { error_deg: 0.0 };
                return JointCheck {
                    low: none,
                    high: none,
                };
            }
            let m = &self.cal.motors()[i];
            let deg = |steps: i64| steps as f64 / STEPS_PER_DEG;
            let low = deg(self.min[i] - m.range_min);
            let high = deg(self.max[i] - m.range_max);
            // under a third of the travel, so a joint at rest can never be near
            // both of its stops at once (a calibration records 10° at least)
            let window = STOP_REACHED_DEG.min(deg(m.range_max - m.range_min) / 3.0);
            JointCheck {
                // the low stop lies below: a reading still far above it has not got there
                low: if low > window {
                    StopCheck::NotReached { short_deg: low }
                } else {
                    StopCheck::Reached { error_deg: low }
                },
                high: if high < -window {
                    StopCheck::NotReached { short_deg: -high }
                } else {
                    StopCheck::Reached { error_deg: high }
                },
            }
        })
    }

    /// Each joint's two stops, once every joint has been taken to both of them
    /// (the person checking says so): every stop reached, its error however far.
    /// A joint shifted wider than the window shows here as both stops off alike
    /// ([`JointCheck::shift_deg`]); a recording that fell short of a stop shows
    /// as that stop alone.
    pub fn final_rows(&self) -> [JointCheck; 6] {
        std::array::from_fn(|i| {
            if i == WRIST_ROLL {
                let none = StopCheck::Reached { error_deg: 0.0 };
                return JointCheck {
                    low: none,
                    high: none,
                };
            }
            let m = &self.cal.motors()[i];
            let deg = |steps: i64| steps as f64 / STEPS_PER_DEG;
            JointCheck {
                low: StopCheck::Reached {
                    error_deg: deg(self.min[i] - m.range_min),
                },
                high: StopCheck::Reached {
                    error_deg: deg(self.max[i] - m.range_max),
                },
            }
        })
    }

    /// Not failed, every stop taken near, and each within `tolerance_deg` of its
    /// recording.
    pub fn passes(&self, tolerance_deg: f64) -> bool {
        self.failed.is_none()
            && self.rows().iter().all(|r| {
                [r.low, r.high].iter().all(|s| {
                matches!(s, StopCheck::Reached { error_deg } if error_deg.abs() <= tolerance_deg)
            })
            })
    }
}

/// Calibrate the virtual arm as a person would calibrate the real one, by LeRobot's
/// procedure: hold the middle, move each joint by hand to both stops (wrist_roll,
/// a full turn, stays put), finish. It runs in the arm's own time (about a minute of
/// it, a moment of ours) and leaves the arm let go. This is the calibration the
/// Studio's Virtual SO-101 connects with.
pub fn calibrate_virtual(arm: &super::VirtualArm) -> Result<So101Calibration, Error> {
    let mut bus = FeetechBus::virtual_so101(arm);
    by_hand::calibrate(arm, &mut bus)
}

/// Calibrating the virtual arm by hand.
pub(crate) mod by_hand {
    use super::super::VirtualArm;
    use super::*;

    /// Hold each joint at `deg` by hand, for 3 s.
    pub(crate) fn pose(arm: &VirtualArm, deg: [f64; 6]) {
        for (slot, d) in deg.into_iter().enumerate() {
            arm.hand_to(slot, d, 120.0);
        }
        arm.step(3.0);
    }

    /// Move one joint by hand to `deg`, sampling every 20 ms.
    pub(crate) fn sweep(
        arm: &VirtualArm,
        bus: &mut FeetechBus,
        cal: &mut Calibrator,
        slot: usize,
        deg: f64,
    ) -> Result<(), Error> {
        arm.hand_to(slot, deg, 150.0);
        for _ in 0..150 {
            arm.step(0.02);
            cal.sample(bus)?;
        }
        Ok(())
    }

    /// LeRobot's procedure, by hand, on the virtual arm: start from wherever the
    /// arm lies, hold the middle, move each joint to both stops, finish.
    pub(crate) fn calibrate(
        arm: &VirtualArm,
        bus: &mut FeetechBus,
    ) -> Result<So101Calibration, Error> {
        let mut cal = Calibrator::start(bus)?;
        pose(arm, [0.0; 6]);
        cal.set_middle(bus)?;
        for slot in [0, 1, 2, 3, 5] {
            sweep(arm, bus, &mut cal, slot, 200.0)?; // into the stop
            sweep(arm, bus, &mut cal, slot, -200.0)?;
            sweep(arm, bus, &mut cal, slot, 0.0)?;
        }
        sweep(arm, bus, &mut cal, 1, 20.0)?; // past the raw encoder's zero: homed, no turn
        for slot in 0..6 {
            arm.let_go(slot);
        }
        cal.finish(bus)
    }
}

/// Calibrating the virtual arm by hand, for tests here and in the backend.
#[cfg(test)]
pub(crate) mod testkit {
    use super::super::VirtualArm;
    pub(crate) use super::by_hand::{pose, sweep};
    use super::*;

    /// [`calibrate_virtual`] on a bus the test holds.
    pub(crate) fn calibrate(arm: &VirtualArm, bus: &mut FeetechBus) -> So101Calibration {
        super::by_hand::calibrate(arm, bus).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::super::VirtualArm;
    use super::testkit::{calibrate, pose, sweep};
    use super::*;

    const GOLDEN: &str = include_str!("../../../testdata/feetech/lerobot_norm_golden.txt");
    const ISSUE_3942: &str =
        include_str!("../../../testdata/feetech/so101_follower_issue3942.json");

    fn mode(s: &str) -> NormMode {
        match s {
            "range_0_100" => NormMode::Range0To100,
            "range_m100_100" => NormMode::RangeM100To100,
            "degrees" => NormMode::Degrees,
            _ => panic!("{s}"),
        }
    }

    // LeRobot's numbers for a raw position give the angle the raw position has,
    // a gripper inverted in software included.
    #[test]
    fn lerobots_units_and_the_raw_position_give_the_same_angle() {
        for inverted in [false, true] {
            let mut cal = calibrate_virtual(&VirtualArm::so101_leader()).unwrap();
            cal.motors[GRIPPER].drive_mode = u8::from(inverted);
            cal.joint_zero_rad[1] = 0.2;
            for part in [0.0, 0.3, 1.0] {
                let raw: [i64; 6] = std::array::from_fn(|i| {
                    let m = cal.motors[i];
                    m.range_min + ((m.range_max - m.range_min) as f64 * part) as i64
                });
                let units = cal.to_lerobot(&raw, NormMode::Degrees).unwrap();
                let (a, b) = (
                    cal.lerobot_to_joint_rad(&units),
                    cal.to_joint_rad(&raw).unwrap(),
                );
                for i in 0..6 {
                    assert!((a[i] - b[i]).abs() < 1e-12, "{inverted} {i}: {a:?} {b:?}");
                }
            }
        }
    }

    // One raw position, in LeRobot's two ways: the same degrees.
    #[test]
    fn its_hundreds_are_its_degrees() {
        for inverted in [false, true] {
            let mut cal = calibrate_virtual(&VirtualArm::so101_leader()).unwrap();
            for m in &mut cal.motors {
                m.drive_mode = u8::from(inverted);
            }
            for part in [0.0, 0.3, 1.0] {
                let raw: [i64; 6] = std::array::from_fn(|i| {
                    let m = cal.motors[i];
                    m.range_min + ((m.range_max - m.range_min) as f64 * part) as i64
                });
                let [hundreds, degrees] = [NormMode::RangeM100To100, NormMode::Degrees]
                    .map(|m| (cal.to_lerobot(&raw, m).unwrap(), m))
                    .map(|(v, m)| cal.lerobot_in_degrees(&v, m));
                for i in 0..6 {
                    let (a, b) = (hundreds[i], degrees[i]);
                    assert!((a - b).abs() < 1e-9, "{inverted} {part} {i}: {a} {b}");
                }
                // and back again from the angles
                let q = cal.lerobot_to_joint_rad(&degrees);
                for mode in [NormMode::RangeM100To100, NormMode::Degrees] {
                    let (back, was) = (
                        cal.joint_rad_to_lerobot(&q, mode),
                        cal.to_lerobot(&raw, mode).unwrap(),
                    );
                    for i in 0..6 {
                        assert!((back[i] - was[i]).abs() < 1e-9, "{back:?} {was:?}");
                    }
                }
            }
        }
    }

    fn motor(drive_mode: u8, range_min: i64, range_max: i64) -> MotorCalibration {
        MotorCalibration {
            id: 1,
            drive_mode,
            homing_offset: 0,
            range_min,
            range_max,
        }
    }

    // Computed by LeRobot's two functions, transcribed line for line and run
    // under CPython (testdata/feetech/gen_lerobot_norm_golden.py), so Python's own
    // float arithmetic and int() truncation produce them. Equal to the bit.
    #[test]
    fn conversions_match_lerobots_to_the_bit() {
        let mut n = 0;
        for line in GOLDEN.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.split(' ').collect();
            let m = motor(
                f[3].parse().unwrap(),
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
            );
            let mode = mode(f[0]);
            match f[4] {
                "n" => {
                    let got = m.normalize(mode, f[5].parse().unwrap()).unwrap();
                    let want: f64 = f[6].parse().unwrap();
                    assert_eq!(got.to_bits(), want.to_bits(), "{line}: got {got}");
                }
                "u" => {
                    let got = m.unnormalize(mode, f[5].parse().unwrap()).unwrap();
                    assert_eq!(got, f[6].parse::<i64>().unwrap(), "{line}");
                }
                d => panic!("{d}"),
            }
            n += 1;
        }
        assert_eq!(n, 468);
    }

    // LeRobot's own test expectations (tests/motors/test_feetech.py @ 6a0137d2ef):
    // a Feetech inverts in software.
    #[test]
    fn lerobots_own_feetech_expectations() {
        let m = MotorCalibration {
            id: 2,
            drive_mode: 1,
            homing_offset: 0,
            range_min: 27,
            range_max: 3608,
        };
        assert_eq!(m.normalize(NormMode::RangeM100To100, 27).unwrap(), 100.0);
        assert_eq!(
            m.unnormalize(NormMode::RangeM100To100, -100.0).unwrap(),
            3608
        );
    }

    #[test]
    fn non_finite_and_degenerate_inputs_are_errors() {
        let m = motor(0, 1000, 3000);
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(m.unnormalize(NormMode::Degrees, v).is_err());
        }
        assert!(
            motor(0, 2000, 2000)
                .normalize(NormMode::Degrees, 2000)
                .is_err()
        );
        // min > max (a bad file): no panic, as LeRobot's min/max chain
        assert_eq!(
            motor(0, 3000, 1000)
                .normalize(NormMode::Range0To100, 0)
                .unwrap(),
            100.0
        );
    }

    // A real SO-101 follower calibration, made by LeRobot's calibration script and
    // posted in LeRobot issue #3942 (written out by Python's json.dumps, indent 4).
    #[test]
    fn reads_and_writes_a_real_lerobot_file() {
        let c = Calibration::from_json(ISSUE_3942).unwrap();
        let names: Vec<&str> = c.iter().map(|(n, _)| n).collect();
        assert_eq!(names, SO101_MOTORS);
        assert_eq!(
            *c.get("elbow_flex").unwrap(),
            MotorCalibration {
                id: 3,
                drive_mode: 0,
                homing_offset: 1030,
                range_min: 743,
                range_max: 3028
            }
        );
        assert_eq!(c.to_json(), ISSUE_3942);
        let so = So101Calibration::new(&c).unwrap();
        assert_eq!(so.to_calibration(), c);
    }

    #[test]
    fn a_bad_file_is_refused_naming_the_motor() {
        let good = Calibration::from_json(ISSUE_3942).unwrap();
        let edit = |name: &str, f: &dyn Fn(&mut MotorCalibration)| {
            let mut c = good.clone();
            let mut m = *c.get(name).unwrap();
            f(&mut m);
            c.insert(name, m);
            So101Calibration::new(&c).unwrap_err().to_string()
        };
        assert!(edit("wrist_flex", &|m| m.id = 9).contains("wrist_flex: id 9"));
        assert!(edit("gripper", &|m| m.range_max = 4096).contains("gripper: range"));
        assert!(edit("elbow_flex", &|m| m.range_min = 3028).contains("elbow_flex: range"));
        assert!(
            edit("shoulder_pan", &|m| m.homing_offset = -2048).contains("shoulder_pan: homing")
        );
        assert!(edit("shoulder_lift", &|m| m.drive_mode = 2).contains("shoulder_lift: drive_mode"));

        let mut extra = good.clone();
        extra.insert("elbow", *good.get("elbow_flex").unwrap());
        assert!(
            So101Calibration::new(&extra)
                .unwrap_err()
                .to_string()
                .contains("\"elbow\"")
        );
        let mut missing = Calibration::new();
        for (name, m) in good.iter().filter(|(n, _)| *n != "gripper") {
            missing.insert(name, *m);
        }
        let e = So101Calibration::new(&missing).unwrap_err().to_string();
        assert!(e.contains("missing motor \"gripper\""), "{e}");
        // the most negative offset: no overflow, refused
        assert!(edit("wrist_flex", &|m| m.homing_offset = i64::MIN).contains("wrist_flex: homing"));

        let twice = r#"{"gripper": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 1, "range_max": 2},
                        "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 1, "range_max": 2}}"#;
        assert!(
            Calibration::from_json(twice)
                .unwrap_err()
                .to_string()
                .contains("twice")
        );
        assert!(Calibration::from_json(r#"{"gripper": {"id": 6}}"#).is_err());
        assert!(Calibration::from_json("[]").is_err());
    }

    #[test]
    fn save_is_atomic_and_keeps_the_previous_file() {
        let dir = std::env::temp_dir().join(format!("caliper-calib-{}", std::process::id()));
        let path = dir.join("robots/so101_follower/arm.json");
        let c = Calibration::from_json(ISSUE_3942).unwrap();
        c.save(&path).unwrap();
        assert_eq!(Calibration::load(&path).unwrap(), c);
        let mut c2 = c.clone();
        c2.insert(
            "gripper",
            MotorCalibration {
                range_max: 3500,
                ..*c.get("gripper").unwrap()
            },
        );
        c2.save(&path).unwrap();
        assert_eq!(Calibration::load(&path).unwrap(), c2);
        let prev = path.with_file_name("arm.json.prev");
        assert_eq!(Calibration::load(&prev).unwrap(), c);
        assert!(!path.with_file_name("arm.json.tmp").exists());
        let _ = std::fs::remove_dir_all(&dir); // the test's own temp dir
    }

    #[test]
    fn half_turn_homing_clamps_like_lerobot() {
        assert_eq!(half_turn_homing(2047), 0);
        assert_eq!(half_turn_homing(3900), 1853);
        assert_eq!(half_turn_homing(0), -2047);
        assert_eq!(
            half_turn_homing(4095),
            2047,
            "2048 does not fit: one step off"
        );
    }

    #[test]
    fn model_angles_round_trip_and_the_gripper_spans_its_limits() {
        let so = So101Calibration::new(&Calibration::from_json(ISSUE_3942).unwrap()).unwrap();
        let mid: [i64; 6] = std::array::from_fn(|i| {
            let m = so.motors()[i];
            (m.range_min + m.range_max) / 2
        });
        let q = so.to_joint_rad(&mid).unwrap();
        for (i, qi) in q.iter().enumerate().take(5) {
            assert!(qi.abs() < 0.002, "joint {i}: {qi}");
        }
        let g = so.motors()[GRIPPER];
        let mut raw = mid;
        raw[GRIPPER] = g.range_min;
        assert_eq!(
            so.to_joint_rad(&raw).unwrap()[GRIPPER],
            SO101_GRIPPER_LIMITS_RAD.0
        );
        raw[GRIPPER] = g.range_max;
        assert!(
            (so.to_joint_rad(&raw).unwrap()[GRIPPER] - SO101_GRIPPER_LIMITS_RAD.1).abs() < 1e-12
        );
        // every step of every range, the gripper both ways round, comes back as
        // itself (truncating, as LeRobot's unnormalize does, loses some)
        let mut inverted = Calibration::from_json(ISSUE_3942).unwrap();
        let mut g = *inverted.get("gripper").unwrap();
        g.drive_mode = 1;
        inverted.insert("gripper", g);
        let inverted = So101Calibration::new(&inverted).unwrap();
        // past the range too: nothing is clamped on the way
        for so in [&so, &inverted] {
            for i in 0..6 {
                let m = so.motors()[i];
                for r in m.range_min - 60..=m.range_max + 60 {
                    let mut raw = mid;
                    raw[i] = r;
                    let back = so.from_joint_rad(&so.to_joint_rad(&raw).unwrap()).unwrap();
                    assert_eq!(back, raw, "joint {i}, step {r}");
                }
            }
        }
        let e = so.from_joint_rad(&[0.0, 0.0, f64::NAN, 0.0, 0.0, 0.0]);
        assert!(matches!(e, Err(Error::NonFinite { .. })));
        assert!(
            so.from_joint_rad(&[1e300, 0.0, 0.0, 0.0, 0.0, 0.0])
                .is_err()
        );
    }

    // MotorCalibration's fields are public, so its conversions see unchecked values:
    // no overflow panic, and no position quietly saturated.
    #[test]
    fn extreme_unchecked_values_do_not_panic() {
        let m = MotorCalibration {
            id: 1,
            drive_mode: 0,
            homing_offset: 0,
            range_min: i64::MIN,
            range_max: i64::MAX,
        };
        for mode in [
            NormMode::Range0To100,
            NormMode::RangeM100To100,
            NormMode::Degrees,
        ] {
            assert!(m.normalize(mode, 0).unwrap().is_finite());
        }
        let m = MotorCalibration {
            range_min: 0,
            range_max: 4095,
            ..m
        };
        // integer differences as Python takes them, even past 2^53
        let big = MotorCalibration {
            range_min: 1 << 53,
            range_max: (1 << 53) + 3,
            ..m
        };
        assert_eq!(
            big.normalize(NormMode::Range0To100, (1 << 53) + 1).unwrap(),
            33.33333333333333
        );
        assert!(m.unnormalize(NormMode::Degrees, 1e308).is_err());
        assert!(m.unnormalize(NormMode::Degrees, 1e20).is_err());
        assert_eq!(m.unnormalize(NormMode::Degrees, 0.0).unwrap(), 2047);
    }

    #[test]
    fn the_gripper_limits_are_the_models() {
        let urdf = include_str!("../../../../caliper-cli/zoo/so101_new_calib.urdf");
        assert!(urdf.contains(r#"lower="-0.174533" upper="1.74533""#));
        assert_eq!(SO101_GRIPPER_LIMITS_RAD, (-0.174533, 1.74533));
    }

    #[test]
    fn calibrating_the_virtual_arm_gives_its_true_angles() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        pose(&arm, [40.0, -60.0, 70.0, 30.0, 100.0, 20.0]); // as someone left it
        let so = calibrate(&arm, &mut bus);

        let stops = [115.0, 105.0, 100.0, 100.0, 170.0, 55.0];
        for (i, m) in so.motors().iter().enumerate() {
            let s = arm.snapshot(i);
            assert_eq!(s.turns, 0, "{}: turn count cleared", SO101_MOTORS[i]);
            assert!(!s.torque_on);
            if i == WRIST_ROLL {
                assert_eq!((m.range_min, m.range_max), (0, MAX_RAW));
                continue;
            }
            let half = stops[i] * 4096.0 / 360.0;
            assert!(
                ((m.range_min as f64) - (2047.0 - half)).abs() <= 2.0,
                "{i}: {m:?}"
            );
            assert!(
                ((m.range_max as f64) - (2047.0 + half)).abs() <= 2.0,
                "{i}: {m:?}"
            );
        }
        assert!(so.differences(&mut bus).unwrap().is_empty());

        // the model angles follow the joints' true angles (to LeRobot's 4095/4096)
        pose(&arm, [30.0, 20.0, -45.0, 60.0, -90.0, 0.0]);
        let raw = bus
            .read()
            .unwrap()
            .iter()
            .map(|r| r.position)
            .collect::<Vec<_>>();
        let q = so.to_joint_rad(&raw.try_into().unwrap()).unwrap();
        for (i, qi) in q.iter().enumerate().take(5) {
            let truth = arm.joint_deg(i);
            assert!(
                (qi.to_degrees() - truth).abs() < 0.2,
                "{i}: {} vs {truth}",
                qi.to_degrees()
            );
        }

        // saved in EEPROM: survives a power cycle
        arm.power_cycle();
        assert!(so.differences(&mut bus).unwrap().is_empty());
    }

    #[test]
    fn calibrating_twice_gives_the_same_calibration() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let a = calibrate(&arm, &mut bus);
        let b = calibrate(&arm, &mut bus);
        for (x, y) in a.motors().iter().zip(b.motors()) {
            assert!(
                (x.homing_offset - y.homing_offset).abs() <= 1,
                "{x:?} {y:?}"
            );
            assert!(
                (x.range_min - y.range_min).abs() <= 2 && (x.range_max - y.range_max).abs() <= 2
            );
        }
    }

    // A joint whose travel is not symmetric about the model's zero reads off by
    // half the asymmetry: why `joint_zero_rad` exists (the zoo's elbow, -100..90°).
    #[test]
    fn an_asymmetric_joint_reads_off_by_half_its_asymmetry() {
        let arm = VirtualArm::so101();
        arm.set_stops(2, -100.0, 90.0);
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut so = calibrate(&arm, &mut bus);
        pose(&arm, [0.0, 0.0, 30.0, 0.0, 0.0, 0.0]);
        let raw: [i64; 6] = bus
            .read()
            .unwrap()
            .iter()
            .map(|r| r.position)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let deg = so.to_joint_rad(&raw).unwrap()[2].to_degrees();
        assert!((deg - 35.0).abs() < 0.3, "{deg}");
        so.joint_zero_rad[2] = (-5.0f64).to_radians();
        let deg = so.to_joint_rad(&raw).unwrap()[2].to_degrees();
        assert!((deg - 30.0).abs() < 0.3, "{deg}");
    }

    #[test]
    fn a_joint_that_wraps_while_recording_is_an_error() {
        let arm = VirtualArm::so101();
        arm.set_stops(0, -179.0, 179.0);
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        pose(&arm, [-150.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // "middle" far from the middle
        cal.set_middle(&mut bus).unwrap();
        let e = sweep(&arm, &mut bus, &mut cal, 0, 170.0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("shoulder_pan") && e.contains("wrapped"), "{e}");
        // the recording is over: nothing more is recorded or written
        assert!(cal.sample(&mut bus).is_err());
        assert!(
            cal.finish(&mut bus)
                .unwrap_err()
                .to_string()
                .contains("middle")
        );
    }

    // Setting the middle again starts over, limp, even if the torque came on.
    #[test]
    fn set_middle_again_starts_over_limp() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        pose(&arm, [0.0; 6]);
        cal.set_middle(&mut bus).unwrap();
        bus.set_torque(true).unwrap();
        arm.set_mute(2, true);
        assert!(cal.set_middle(&mut bus).is_err());
        arm.set_mute(2, false);
        let e = cal.sample(&mut bus).unwrap_err().to_string();
        assert!(e.contains("middle"), "the old middle is gone: {e}");
        cal.set_middle(&mut bus).unwrap();
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
        cal.sample(&mut bus).unwrap();

        // a failed read ends the recording too: a wrap could hide behind it
        arm.set_mute(4, true);
        assert!(cal.sample(&mut bus).is_err());
        arm.set_mute(4, false);
        assert!(
            cal.sample(&mut bus)
                .unwrap_err()
                .to_string()
                .contains("middle")
        );
    }

    // finish after a bus error part-way: called again, it writes everything again.
    #[test]
    fn finish_can_be_tried_again() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        pose(&arm, [0.0; 6]);
        cal.set_middle(&mut bus).unwrap();
        for slot in 0..6 {
            if slot != WRIST_ROLL {
                sweep(&arm, &mut bus, &mut cal, slot, 20.0).unwrap();
            }
        }
        arm.set_mute(5, true);
        assert!(cal.finish(&mut bus).is_err());
        arm.set_mute(5, false);
        let so = cal.finish(&mut bus).unwrap();
        assert!(so.differences(&mut bus).unwrap().is_empty());
    }

    #[test]
    fn a_joint_that_did_not_move_is_named() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        cal.set_middle(&mut bus).unwrap();
        for slot in [0, 1, 3, 5] {
            sweep(&arm, &mut bus, &mut cal, slot, 30.0).unwrap();
        }
        let e = cal.finish(&mut bus).unwrap_err().to_string();
        assert!(e.ends_with("did not move: elbow_flex"), "{e}");
    }

    #[test]
    fn steps_out_of_order_and_foreign_buses_are_refused() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        assert!(cal.sample(&mut bus).is_err());
        assert!(cal.finish(&mut bus).is_err());
        let mut other = FeetechBus::with_port(Box::new(arm.port()), &[1, 2, 3]);
        assert!(Calibrator::start(&mut other).is_err());
    }

    #[test]
    fn writing_with_the_torque_on_is_refused() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let so = So101Calibration::new(&Calibration::from_json(ISSUE_3942).unwrap()).unwrap();
        let present: Vec<i64> = bus.read().unwrap().iter().map(|r| r.position).collect();
        bus.write_goals(&present).unwrap();
        bus.set_torque(true).unwrap();
        let e = so.write_to(&mut bus).unwrap_err().to_string();
        assert!(e.contains("torque is on"), "{e}");
        assert_eq!(arm.snapshot(0).homing_offset, 0, "nothing written");
        bus.set_torque(false).unwrap();
        so.write_to(&mut bus).unwrap();
        assert!(so.differences(&mut bus).unwrap().is_empty());
        bus.write_register(3, "homing_offset", 0).unwrap();
        let d = so.differences(&mut bus).unwrap();
        assert!(d.len() == 1 && d[0].starts_with("elbow_flex"), "{d:?}");
    }

    // #5324's path: the arm powered up with the shoulder past its encoder's zero,
    // then moved to the middle by hand before homing. The turn that leaves would
    // run the joint a full turn at the first goal; finish() clears it.
    #[test]
    fn finish_clears_the_turn_left_by_moving_to_the_middle() {
        let arm = VirtualArm::so101();
        arm.hand_to(1, 40.0, 120.0);
        arm.step(1.0);
        arm.let_go(1);
        arm.power_cycle(); // powered up past the zero: no turn yet
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        pose(&arm, [0.0; 6]); // back across the zero, homing 0
        cal.set_middle(&mut bus).unwrap();
        assert_eq!(arm.snapshot(1).turns, -1, "the retained turn");
        for slot in [0, 1, 2, 3, 5] {
            sweep(&arm, &mut bus, &mut cal, slot, 200.0).unwrap();
            sweep(&arm, &mut bus, &mut cal, slot, -200.0).unwrap();
            sweep(&arm, &mut bus, &mut cal, slot, 0.0).unwrap();
        }
        for slot in 0..6 {
            arm.let_go(slot);
        }
        cal.finish(&mut bus).unwrap();
        assert_eq!(arm.snapshot(1).turns, 0);
        let present: Vec<i64> = bus.read().unwrap().iter().map(|r| r.position).collect();
        bus.write_goals(&present).unwrap();
        bus.set_torque(true).unwrap();
        arm.step(1.0);
        assert!(arm.joint_deg(1).abs() < 0.2, "held: {}", arm.joint_deg(1));
    }

    // ----- the calibration check -----

    /// A calibrated virtual arm, limp, and a check started on it.
    fn checking() -> (VirtualArm, FeetechBus, So101Calibration, CalibrationCheck) {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        let chk = CalibrationCheck::start(&mut bus, &cal).unwrap();
        (arm, bus, cal, chk)
    }

    /// Take one joint by hand toward `deg`, sampling every 20 ms.
    fn touch(
        arm: &VirtualArm,
        bus: &mut FeetechBus,
        chk: &mut CalibrationCheck,
        slot: usize,
        deg: f64,
    ) {
        arm.hand_to(slot, deg, 150.0);
        for _ in 0..150 {
            arm.step(0.02);
            chk.sample(bus).unwrap();
        }
    }

    /// Every stopped joint to both stops and back to the middle.
    fn touch_all(arm: &VirtualArm, bus: &mut FeetechBus, chk: &mut CalibrationCheck) {
        for slot in [0, 1, 2, 3, 5] {
            touch(arm, bus, chk, slot, -200.0);
            touch(arm, bus, chk, slot, 200.0);
            touch(arm, bus, chk, slot, 0.0);
        }
    }

    fn reached(s: StopCheck) -> f64 {
        match s {
            StopCheck::Reached { error_deg } => error_deg,
            other => panic!("not reached: {other:?}"),
        }
    }

    #[test]
    fn a_good_calibration_checks_clean_once_every_stop_is_touched() {
        let (arm, mut bus, _cal, mut chk) = checking();
        // the arm lies near its middle: no stop touched yet, the check is not passed
        assert!(!chk.passes(1.0));
        for i in [0, 1, 2, 3, 5] {
            let r = chk.rows()[i];
            assert!(matches!(r.low, StopCheck::NotReached { .. }), "{i}: {r:?}");
            assert!(matches!(r.high, StopCheck::NotReached { .. }), "{i}: {r:?}");
        }
        touch_all(&arm, &mut bus, &mut chk);
        for (i, r) in chk.rows().iter().enumerate() {
            assert!(reached(r.low).abs() < 0.5, "{i}: {r:?}");
            assert!(reached(r.high).abs() < 0.5, "{i}: {r:?}");
            assert_eq!(r.shift_deg(), None, "{i}");
        }
        assert!(chk.passes(1.0));
    }

    #[test]
    fn a_slipped_horn_shows_as_both_stops_shifted_one_tooth() {
        let (arm, mut bus, _cal, mut chk) = checking();
        // the elbow's horn slips one tooth of its 25-tooth spline: both stops
        // move 14.4° the way its reading grows
        let tooth = 360.0 / 25.0;
        arm.set_stops(2, -100.0 + tooth, 100.0 + tooth);
        touch_all(&arm, &mut bus, &mut chk);
        let r = chk.rows()[2];
        assert!((reached(r.low) - tooth).abs() < 0.5, "{r:?}");
        assert!((reached(r.high) - tooth).abs() < 0.5, "{r:?}");
        assert!((r.shift_deg().unwrap() - tooth).abs() < 0.5, "{r:?}");
        assert!(!chk.passes(3.0));
        // the others agree
        for i in [0, 1, 3, 5] {
            assert_eq!(chk.rows()[i].shift_deg(), None, "{i}");
        }
    }

    #[test]
    fn a_shift_wider_than_the_window_still_reads_as_a_shift() {
        let (arm, mut bus, _cal, mut chk) = checking();
        // two teeth (28.8°), or a motor swapped: the low stop can never be
        // taken within 20° of where it was recorded
        let two = 2.0 * 360.0 / 25.0;
        arm.set_stops(3, -100.0 + two, 100.0 + two);
        touch_all(&arm, &mut bus, &mut chk);
        // while moving, the low stop is never reached: no more is known yet
        let r = chk.rows()[3];
        assert!(matches!(r.low, StopCheck::NotReached { .. }), "{r:?}");
        assert!(r.shift_deg().is_none());
        assert!(!chk.passes(3.0));
        // every joint taken to both stops: the whole joint shifted
        let r = chk.final_rows()[3];
        assert!((reached(r.low) - two).abs() < 0.5, "{r:?}");
        assert!((reached(r.high) - two).abs() < 0.5, "{r:?}");
        assert!((r.shift_deg().unwrap() - two).abs() < 0.5, "{r:?}");
    }

    // the recording fell 35° short of both stops: mid-sweep, the joint passes
    // where a shifted joint's stop would be, and must not read as one
    #[test]
    fn a_recording_short_of_both_stops_never_reads_as_a_shift() {
        let (arm, mut bus, _cal, mut chk) = checking();
        arm.set_stops(2, -135.0, 135.0);
        touch(&arm, &mut bus, &mut chk, 2, 200.0);
        arm.hand_to(2, -200.0, 150.0);
        let mut was_reached = false;
        for _ in 0..150 {
            arm.step(0.02);
            let r = chk.sample(&mut bus).unwrap()[2];
            assert!(r.shift_deg().is_none(), "{r:?}");
            let now = matches!(r.low, StopCheck::Reached { .. });
            assert!(now || !was_reached, "reached, then not: {r:?}");
            was_reached = now;
        }
        assert!(was_reached);
        let r = chk.final_rows()[2];
        assert!((reached(r.low) + 35.0).abs() < 0.5, "{r:?}");
        assert!((reached(r.high) - 35.0).abs() < 0.5, "{r:?}");
        assert!(r.shift_deg().is_none(), "opposite ways: not a shift");
    }

    #[test]
    fn a_calibration_with_almost_no_travel_is_not_checked() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        let mut file = cal.to_calibration();
        let mut g = *file.get("gripper").unwrap();
        g.range_max = g.range_min + 10;
        file.insert("gripper", g);
        let tiny = So101Calibration::new(&file).unwrap();
        tiny.write_to(&mut bus).unwrap();
        bus.set_torque(true).unwrap();
        let e = CalibrationCheck::start(&mut bus, &tiny)
            .unwrap_err()
            .to_string();
        assert!(e.contains("almost no travel for gripper (0.9°)"), "{e}");
        assert_eq!(bus.sync_read_register("torque_enable").unwrap(), vec![1; 6]);
    }

    #[test]
    fn a_stop_the_recording_fell_short_of_shows_on_that_stop_alone() {
        let (arm, mut bus, _cal, mut chk) = checking();
        // the pan's low stop lies 6° beyond where the recording got to
        arm.set_stops(0, -121.0, 115.0);
        touch_all(&arm, &mut bus, &mut chk);
        let r = chk.rows()[0];
        assert!((reached(r.low) + 6.0).abs() < 0.5, "{r:?}");
        assert!(reached(r.high).abs() < 0.5, "{r:?}");
        assert_eq!(r.shift_deg(), None);
        assert!(!chk.passes(3.0));
    }

    #[test]
    fn a_stop_far_short_is_not_reached_rather_than_wrong() {
        let (arm, mut bus, _cal, mut chk) = checking();
        touch_all(&arm, &mut bus, &mut chk);
        // a fresh check, and the lift only taken 70° up from its middle: its
        // high stop (105°) is 35° on, beyond the window
        let cal = chk.cal;
        let mut chk = CalibrationCheck::start(&mut bus, &cal).unwrap();
        touch(&arm, &mut bus, &mut chk, 1, 70.0);
        match chk.rows()[1].high {
            StopCheck::NotReached { short_deg } => {
                assert!((short_deg - 35.0).abs() < 1.0, "{short_deg}")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_check_is_of_the_calibration_the_motors_hold() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        let off = bus.read_register(3, "homing_offset").unwrap();
        bus.write_register(3, "homing_offset", off + 100).unwrap();
        bus.set_torque(true).unwrap();
        let e = CalibrationCheck::start(&mut bus, &cal)
            .unwrap_err()
            .to_string();
        assert!(e.contains("different calibration"), "{e}");
        // refused: the arm is not dropped
        assert_eq!(bus.sync_read_register("torque_enable").unwrap(), vec![1; 6]);
    }

    #[test]
    fn a_gap_long_enough_to_hide_a_wrap_fails_the_check() {
        let (arm, mut bus, _cal, mut chk) = checking();
        touch_all(&arm, &mut bus, &mut chk);
        assert!(chk.passes(1.0));
        touch(&arm, &mut bus, &mut chk, 0, -200.0);
        // the pan crosses its whole travel (230°) between two readings
        arm.hand_to(0, 200.0, 150.0);
        arm.step(2.5);
        let e = chk.sample(&mut bus).unwrap_err().to_string();
        assert!(e.contains("shoulder_pan jumped"), "{e}");
        // and the check stays failed: taken back, sampled on, it never passes
        arm.hand_to(0, -200.0, 150.0);
        arm.step(3.0);
        let e = chk.sample(&mut bus).unwrap_err().to_string();
        assert!(e.contains("shoulder_pan jumped"), "{e}");
        assert!(!chk.passes(180.0));
    }

    #[test]
    fn a_failed_read_ends_the_check() {
        let (arm, mut bus, _cal, mut chk) = checking();
        touch_all(&arm, &mut bus, &mut chk);
        assert!(chk.passes(1.0));
        // a read fails: a joint could have wrapped and come back meanwhile
        arm.set_mute(2, true);
        assert!(chk.sample(&mut bus).is_err());
        arm.set_mute(2, false);
        let e = chk.sample(&mut bus).unwrap_err().to_string();
        assert!(e.contains("start the check again"), "{e}");
        assert!(!chk.passes(180.0));
    }

    #[test]
    fn a_short_travel_is_never_near_both_stops_at_once() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        cal.set_middle(&mut bus).unwrap();
        for slot in [0, 1, 2, 3] {
            sweep(&arm, &mut bus, &mut cal, slot, 200.0).unwrap();
            sweep(&arm, &mut bus, &mut cal, slot, -200.0).unwrap();
            sweep(&arm, &mut bus, &mut cal, slot, 0.0).unwrap();
        }
        // the gripper only 12° each way: a short recorded travel
        sweep(&arm, &mut bus, &mut cal, 5, 12.0).unwrap();
        sweep(&arm, &mut bus, &mut cal, 5, -12.0).unwrap();
        sweep(&arm, &mut bus, &mut cal, 5, 0.0).unwrap();
        let so = cal.finish(&mut bus).unwrap();
        let chk = CalibrationCheck::start(&mut bus, &so).unwrap();
        // at rest in the middle of its 24°, it has touched neither stop
        let r = chk.rows()[5];
        assert!(matches!(r.low, StopCheck::NotReached { .. }), "{r:?}");
        assert!(matches!(r.high, StopCheck::NotReached { .. }), "{r:?}");
    }

    #[test]
    fn a_joint_jostled_rather_than_moved_is_refused_by_the_calibration() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let mut cal = Calibrator::start(&mut bus).unwrap();
        cal.set_middle(&mut bus).unwrap();
        for slot in [0, 1, 2, 3] {
            sweep(&arm, &mut bus, &mut cal, slot, 30.0).unwrap();
        }
        sweep(&arm, &mut bus, &mut cal, 5, 4.0).unwrap(); // the gripper, barely
        let e = cal.finish(&mut bus).unwrap_err().to_string();
        assert!(e.ends_with("did not move: gripper (only 4.0°)"), "{e}");
    }

    #[test]
    fn a_shift_is_both_stops_off_alike() {
        let row = |lo: f64, hi: f64| JointCheck {
            low: StopCheck::Reached { error_deg: lo },
            high: StopCheck::Reached { error_deg: hi },
        };
        assert_eq!(row(14.0, 15.0).shift_deg(), Some(14.5));
        assert_eq!(row(-3.0, -2.0).shift_deg(), Some(-2.5));
        assert_eq!(
            row(2.0, 8.0).shift_deg(),
            None,
            "off unequally: not one shift"
        );
        assert_eq!(row(0.5, 0.9).shift_deg(), None, "within a degree: agrees");
        assert_eq!(row(-0.9, 0.9).shift_deg(), None);
        let half = JointCheck {
            low: StopCheck::NotReached { short_deg: 30.0 },
            high: StopCheck::Reached { error_deg: 14.0 },
        };
        assert_eq!(
            half.shift_deg(),
            None,
            "a stop not reached says nothing yet"
        );
    }

    #[test]
    fn the_check_lets_the_arm_go_first() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        bus.set_torque(true).unwrap();
        CalibrationCheck::start(&mut bus, &cal).unwrap();
        assert_eq!(bus.sync_read_register("torque_enable").unwrap(), vec![0; 6]);
    }

    // A start refused (here: its first reading fails) leaves the arm holding.
    #[test]
    fn a_check_that_cannot_start_leaves_the_arm_holding() {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        bus.set_torque(true).unwrap();
        // the calibration's three registers answer; everything after does not
        arm.corrupt_after(18, 1000);
        assert!(CalibrationCheck::start(&mut bus, &cal).is_err());
        arm.corrupt_next(0);
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
    }

    /// The SO-101 model's limits (oracle/fixtures/robots/so101.urdf).
    const SO101_MODEL_LIMITS: [Option<(f64, f64)>; 6] = [
        Some((-1.91986, 1.91986)),
        Some((-1.74533, 1.74533)),
        Some((-1.69, 1.69)),
        Some((-1.65806, 1.65806)),
        Some((-2.74385, 2.84121)),
        Some((-0.174533, 1.74533)),
    ];

    // Goals stay `margin` clear of each recorded stop and inside the model.
    #[test]
    fn soft_limits_keep_clear_of_the_stops_and_inside_the_model() {
        let arm = super::super::VirtualArm::so101();
        // the pan's stops well inside the model's, the elbow's beyond it
        arm.set_stops(0, -60.0, 70.0);
        arm.set_stops(2, -120.0, 120.0);
        let cal = calibrate_virtual(&arm).unwrap();
        let m = 3f64.to_radians();
        let soft = cal.soft_limits(&SO101_MODEL_LIMITS, m).unwrap();
        let stops = |i: usize| {
            let r = cal.motors()[i];
            let mut lo = [0; 6];
            let mut hi = [0; 6];
            lo[i] = r.range_min;
            hi[i] = r.range_max;
            let (a, b) = (
                cal.to_joint_rad(&lo).unwrap()[i],
                cal.to_joint_rad(&hi).unwrap()[i],
            );
            (a.min(b), a.max(b))
        };
        // the pan: the stops decide, 3° in from each
        let (lo, hi) = stops(0);
        assert!((soft[0].0 - (lo + m)).abs() < 1e-9 && (soft[0].1 - (hi - m)).abs() < 1e-9);
        // the elbow: the model decides
        assert!((soft[2].0 - (-1.69 + m)).abs() < 1e-9 && (soft[2].1 - (1.69 - m)).abs() < 1e-9);
        for (i, (lo, hi)) in soft.iter().enumerate() {
            let (mlo, mhi) = SO101_MODEL_LIMITS[i].unwrap();
            assert!(*lo >= mlo + m - 1e-9 && *hi <= mhi - m + 1e-9, "joint {i}");
            let (slo, shi) = stops(i);
            assert!(*lo >= slo + m - 1e-9 && *hi <= shi - m + 1e-9, "joint {i}");
        }
        // no margin: the gripper spans the model's limits exactly
        let soft0 = cal.soft_limits(&SO101_MODEL_LIMITS, 0.0).unwrap();
        assert!((soft0[5].0 - -0.174533).abs() < 1e-6 && (soft0[5].1 - 1.74533).abs() < 1e-6);
    }

    #[test]
    fn soft_limits_refuse_what_leaves_no_range() {
        let cal = calibrate_virtual(&super::super::VirtualArm::so101()).unwrap();
        let e = cal
            .soft_limits(&SO101_MODEL_LIMITS, 2.0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("no range left"), "{e}");
        assert!(cal.soft_limits(&SO101_MODEL_LIMITS, f64::NAN).is_err());
        assert!(cal.soft_limits(&SO101_MODEL_LIMITS, -0.1).is_err());
        assert!(cal.soft_limits(&SO101_MODEL_LIMITS[..5], 0.0).is_err());
        for bad in [(f64::NAN, 1.0), (-1.0, f64::NAN)] {
            let mut model = SO101_MODEL_LIMITS;
            model[2] = Some(bad);
            let e = cal.soft_limits(&model, 0.0).unwrap_err().to_string();
            assert!(e.contains("not a range"), "{e}");
        }
    }
}
