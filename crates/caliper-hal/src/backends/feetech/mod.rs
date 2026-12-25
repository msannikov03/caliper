//! Feetech STS3215 servo arms, the SO-101 first (feature `feetech`).
//!
//! **Status: exercised against the virtual arm only. It has never driven a
//! physical arm.** Unlike the CAN/Dynamixel skeletons this one really talks: the
//! serial protocol and the control table come from [`rustypot`], the bus layer
//! LeRobot itself uses, and the servo behaviour the virtual arm reproduces comes
//! from register-level measurements published in LeRobot issue #5324.
//!
//! - [`FeetechBackend`]: the SO-101 as a [`RobotBackend`](crate::RobotBackend):
//!   connecting only reads, enabling clears the turn counts and holds, stop holds.
//! - [`setup_motor`] / [`configure`]: motor setup and LeRobot's settings, the only
//!   parts that write EEPROM.
//! - [`diagnose`] / [`diagnose_port`]: the hardware doctor, read-only, with stable
//!   codes H001-H014 for what is wrong and how to fix it.
//! - [`FeetechBus`]: the bus. Scan, read every servo's state in one transaction,
//!   write goals, torque, turn-count reset.
//! - [`Calibration`], [`So101Calibration`], [`Calibrator`]: LeRobot-compatible
//!   calibration files, LeRobot's units, the SO-101 model's joint angles
//!   (provisional until checked on a real arm), and the calibration procedure.
//! - [`So101Leader`]: a second SO-101 moved by hand, for the first to follow. Only
//!   ever read.
//! - [`VirtualArm`] / [`VirtualPort`]: a virtual SO-101, six emulated STS3215
//!   servos that answer on the wire as real ones do, for development, CI and trying
//!   the app without hardware.

mod backend;
mod bus;
mod calibration;
mod doctor;
mod leader;
mod setup;
mod virtual_arm;
mod watch;

pub use backend::{FeetechBackend, SO101_BAUD, check_so101_model};
pub use bus::{
    Alarms, FeetechBus, PortInfo, Probe, SO101_IDS, STS3215_MODEL, ServoReading, serial_ports,
};
pub use calibration::{
    Calibration, CalibrationCheck, Calibrator, JointCheck, MAX_HOMING, MAX_RAW, MotorCalibration,
    NormMode, RangeRow, SO101_GRIPPER_LIMITS_RAD, SO101_MOTORS, STOP_REACHED_DEG, So101Calibration,
    StopCheck, calibrate_virtual,
};
pub use doctor::{HwFinding, HwReport, HwSeverity, diagnose, diagnose_port, hw_codes};
pub use leader::{LeaderReading, So101Leader};
pub use setup::{MotorSetup, configure, setup_motor};
pub use virtual_arm::{ServoSnapshot, VirtualArm, VirtualPort, WireStats};
pub use watch::ArmEvent;
