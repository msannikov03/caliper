//! Records demonstrations into LeRobotDataset v3.0.
//!
//! What a recording has to get right, and what is known to go wrong:
//!
//! - **One clock.** The arm, its commands and each camera run at their own
//!   rates; every event keeps the time it happened, and a row is made from what
//!   there was at that moment ([`align`]).
//! - **Honest actions.** `action` is what the arm was *sent*, after every limit
//!   and the servos' own rounding; what was asked for is kept beside it (LeRobot
//!   issue #4679).
//! - **No silent holes.** A camera or an arm that stops answering makes the
//!   take bad, by its name, instead of repeating the last picture (#5712).
//! - **Nothing lost.** A take is on disk while it is recorded, and an episode
//!   only once it is whole; whatever is killed when, every saved episode opens
//!   and the unfinished take is set aside.
//! - **The arm never waits** for a disk, an encoder or a camera.
//!
//! The front door is [`Recorder`]: `open`, hand its taps to the arm's and the
//! cameras' threads, then `start`, `stop`, `keep` or `discard`.

pub mod align;
pub mod drivers;
pub mod encode;
pub mod live;
mod mp4;
pub mod recorder;
pub mod session;
pub mod take;

pub use align::{Fault, Limits};
pub use live::{ArmTap, CameraTap, Health, SourceHealth};
pub use recorder::{CameraSpec, Config, Recorder, State, Take};

use std::path::PathBuf;

/// What can go wrong, in words for the person recording.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("this cannot be recorded: {0}")]
    Config(String),
    #[error("{0}")]
    Refused(String),
    #[error("{} is being recorded by another program", .0.display())]
    Busy(PathBuf),
    /// The dataset was recorded with something else: what, was and is.
    #[error("this dataset was recorded differently, and mixing the two would spoil it: {}. Start a new dataset, or go back to what it was", .0.join("; "))]
    Different(Vec<String>),
    #[error("video: {0}")]
    Video(String),
    #[error("the recorder is stuck: the disk does not answer")]
    Stuck,
    #[error(transparent)]
    Dataset(#[from] caliper_dataset::Error),
    #[error("disk: {0}")]
    Io(#[from] std::io::Error),
    #[error("a file of the recording is damaged: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    /// An empty folder of this test's own.
    pub(crate) fn folder(name: &str) -> PathBuf {
        let id = std::process::id();
        let dir = std::env::temp_dir().join(format!("caliper-record-{id}-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}
