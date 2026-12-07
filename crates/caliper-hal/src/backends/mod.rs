//! Real-hardware backends. Each is behind its own cargo feature and OFF by
//! default, so the lean core never pulls a transport dependency.
//!
//! - `can`, `dynamixel`, `remote`: skeletons. The wire-protocol codecs are real
//!   and unit-tested; every bus operation returns
//!   [`Error::HardwareRequired`](crate::Error::HardwareRequired) (or
//!   [`Error::NotConnected`](crate::Error::NotConnected) for the remote
//!   transport). They encode correct frames but cannot be claimed working
//!   without the robot.
//! - `feetech`: a working serial bus for STS3215 servos (the SO-101), plus a
//!   virtual SO-101 that answers on the wire like the real servos. Exercised
//!   against that virtual arm only: it has not driven a physical arm yet.

#[cfg(feature = "can")]
pub mod can_mks;

#[cfg(feature = "dynamixel")]
pub mod dynamixel;

#[cfg(feature = "remote")]
pub mod remote;

#[cfg(feature = "feetech")]
pub mod feetech;
