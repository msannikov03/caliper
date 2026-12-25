//! Trained LeRobot policies, before and while they drive an arm.
//!
//! - [`checkpoint`]: what a checkpoint directory says of itself, read without Python and
//!   without running anything in it (JSON and safetensors; never pickle).
//! - [`data`]: the dataset it was trained on, where that is at hand.
//! - [`fit`]: whether it fits this arm, its cameras and where the arm is now.
//! - [`host`]: the process that runs it, in the Python that has LeRobot.
//! - [`play`]: its chunks of actions on a clock.
//!
//! Nothing here moves anything: the arm's own session does, through its limits.

pub mod checkpoint;
pub mod data;
pub mod fit;
#[cfg(any(test, feature = "fixture"))]
#[doc(hidden)]
pub mod fixture;
pub mod host;
pub mod picture;
pub mod play;
