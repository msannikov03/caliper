//! Crate error type.

use std::time::Duration;

use crate::Format;

/// What went wrong, always with the camera's name: a recorder with three cameras has to say which
/// one to look at.
///
/// Non-exhaustive: a `match` outside this crate needs a `_` arm. To decide between "ask again" and
/// "this take is over", use [`CameraError::can_go_on`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CameraError {
    /// No frame came in time. The camera may still be there, only slow or stuck: how long to put
    /// up with that is the caller's decision.
    #[error("{camera}: no frame within {} ms", .waited.as_millis())]
    Timeout { camera: String, waited: Duration },
    /// The camera is not connected (any more). `open` with the same id works again once it is back.
    #[error("{camera}: not connected. Check its cable, then open it again")]
    Gone { camera: String },
    /// Another program is using it. `by` names the program when the system lets us see it.
    #[error("{camera} ({device}) is in use by {}. Close that program, then try again",
        .by.as_deref().unwrap_or("another program"))]
    Busy {
        camera: String,
        device: String,
        by: Option<String>,
    },
    /// The system does not let this program use the camera; `fix` says where to allow it.
    #[error("{camera}: not allowed to use this camera. {fix}")]
    NotAllowed { camera: String, fix: String },
    /// The camera does not give the format asked for. `gives` says what it does give.
    #[error("{camera} does not give {asked}: {gives}")]
    Format {
        camera: String,
        asked: Format,
        gives: String,
    },
    /// This one frame arrived damaged or cut off and was thrown away. The camera goes on: call
    /// `next` again.
    #[error("{camera}: frame {seq} was thrown away: {what}")]
    BadFrame {
        camera: String,
        seq: u64,
        what: String,
    },
    /// Anything else, in the system's words.
    #[error("{camera}: {what}")]
    Other { camera: String, what: String },
}

impl CameraError {
    /// True when the camera is still open and `next` may be called again (a late or a damaged
    /// frame). False: this `Camera` is finished, and only a new `open` can help.
    pub fn can_go_on(&self) -> bool {
        matches!(self, Self::Timeout { .. } | Self::BadFrame { .. })
    }
}
