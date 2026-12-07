//! Feetech STS3215 servo arms, the SO-101 first (feature `feetech`).
//!
//! **Status: exercised against the virtual arm only. It has never driven a
//! physical arm.** Unlike the CAN/Dynamixel skeletons this one really talks: the
//! serial protocol and the control table come from [`rustypot`], the bus layer
//! LeRobot itself uses, and the servo behaviour the virtual arm reproduces comes
//! from register-level measurements published in LeRobot issue #5324.
//!
//! - [`FeetechBus`]: the bus. Scan, read every servo's state in one transaction,
//!   write goals, torque, turn-count reset.
//! - [`VirtualArm`] / [`VirtualPort`]: a virtual SO-101, six emulated STS3215
//!   servos that answer on the wire as real ones do, for development, CI and trying
//!   the app without hardware.

mod bus;
mod virtual_arm;

pub use bus::{Alarms, FeetechBus, SO101_IDS, STS3215_MODEL, ServoReading};
pub use virtual_arm::{ServoSnapshot, VirtualArm, VirtualPort, WireStats};
