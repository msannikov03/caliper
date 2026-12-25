//! Cameras for recording robot demonstrations.
//!
//! A dataset is only as good as its worst camera, and cameras fail quietly: the reading thread
//! dies and the program still says "connected" (LeRobot issue #5712), or two cameras of one model
//! swap places after a replug. So this crate promises little, and keeps it:
//!
//! - every [`Image`] is a whole JPEG that decodes on its own; a cut-off frame is an error;
//! - [`Image::taken`] is when the driver got the frame, on [`Instant`]'s clock, not when it was read,
//!   and never earlier than for the frame before;
//! - [`Image::seq`] counts what the camera sent, so a lost frame shows as a gap;
//! - the format asked for is the format delivered, or `open` fails and says what there is instead;
//! - [`Camera::next`] comes back by its timeout (0.2 s later at most, when the camera has just
//!   broken off), whatever the camera does;
//! - every error names the camera.
//!
//! Linux (V4L2) and macOS (AVFoundation); elsewhere [`list`] is empty. [`VirtualCamera`] works
//! everywhere: each of its frames shows its own number, and it can fail on request.
//!
//! ```
//! use std::time::Duration;
//!
//! let mut camera = caliper_camera::open("virtual:0", "640x480@30".parse().unwrap())?;
//! let image = camera.next(Duration::from_secs(1))?;
//! assert_eq!((image.width, image.height), (640, 480));
//! # Ok::<(), caliper_camera::CameraError>(())
//! ```

mod error;
mod jpeg;
#[cfg(any(target_os = "linux", all(test, unix)))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod nodes;
mod number;
#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), allow(dead_code))]
mod times;
mod virtual_camera;

// One backend for this system. The V4L2 structs in `linux/sys.rs` are written for these processors.
#[cfg_attr(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    path = "linux/mod.rs"
)]
#[cfg_attr(target_os = "macos", path = "macos.rs")]
#[cfg_attr(
    not(any(
        target_os = "macos",
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )),
    path = "elsewhere.rs"
)]
mod system;

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use error::CameraError;
pub use number::read_number;
pub use virtual_camera::{VirtualCamera, VirtualFault, list_virtual};

/// What a camera can do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraInfo {
    /// Stays the same across replugs and reboots as far as the system allows, so a recorded
    /// dataset can check that it has the same camera.
    pub id: String,
    /// For people; two cameras may have the same one.
    pub name: String,
    /// Smallest first. Rates that are not a whole number of frames per second are left out: a
    /// [`Format`] could not say them truthfully.
    pub formats: Vec<Format>,
}

impl CameraInfo {
    fn gone(&self) -> CameraError {
        CameraError::Gone {
            camera: self.name.clone(),
        }
    }

    fn other(&self, what: impl Into<String>) -> CameraError {
        CameraError::Other {
            camera: self.name.clone(),
            what: what.into(),
        }
    }

    /// Fails when the camera does not have this format, and says what comes closest.
    fn check(&self, asked: Format) -> Result<(), CameraError> {
        if self.formats.contains(&asked) {
            return Ok(());
        }
        let list = |mut items: Vec<String>| {
            items.dedup();
            items.join(", ")
        };
        let same_size = self
            .formats
            .iter()
            .filter(|f| (f.width, f.height) == (asked.width, asked.height));
        let rates = list(same_size.map(|f| f.fps.to_string()).collect());
        let gives = if !rates.is_empty() {
            format!("at this size it gives {rates} frames per second")
        } else if self.formats.is_empty() {
            "it gives no colour pictures in a form Caliper can read".to_owned()
        } else {
            let sizes = self
                .formats
                .iter()
                .map(|f| format!("{}x{}", f.width, f.height));
            format!("its sizes are {}", list(sizes.collect()))
        };
        Err(CameraError::Format {
            camera: self.name.clone(),
            asked,
            gives,
        })
    }
}

/// Frames per second when `rate` is a whole number. 30000/1001 (NTSC's 29.97) counts as 30: over a
/// minute that is two frames.
#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), allow(dead_code))]
fn whole_rate(rate: f64) -> Option<u32> {
    let whole = rate.round();
    ((1.0..10_000.0).contains(&whole) && (rate - whole).abs() / whole < 0.002)
        .then_some(whole as u32)
}

/// Picture size and rate. Written and parsed as `640x480@30`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Format {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}@{}", self.width, self.height, self.fps)
    }
}

impl FromStr for Format {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let parse = || {
            let (size, fps) = s.split_once('@')?;
            let (width, height) = size.split_once('x')?;
            let format = Self {
                width: width.parse().ok()?,
                height: height.parse().ok()?,
                fps: fps.parse().ok()?,
            };
            (format.width > 0 && format.height > 0 && format.fps > 0).then_some(format)
        };
        parse().ok_or_else(|| format!("\"{s}\" is not a camera format; write it as 640x480@30"))
    }
}

/// One frame.
#[derive(Clone)]
pub struct Image {
    /// When the driver got the frame, on [`Instant`]'s clock. The light was caught a little
    /// earlier: by the exposure and the camera's own delay, which no driver reports. Never earlier
    /// than for the frame before.
    pub taken: Instant,
    /// The driver's counter. It starts anew with each `open`; a jump means frames were lost.
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    /// A whole baseline JPEG with its own tables.
    pub jpeg: Arc<[u8]>,
}

impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image")
            .field("taken", &self.taken)
            .field("seq", &self.seq)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("jpeg", &format_args!("{} bytes", self.jpeg.len()))
            .finish()
    }
}

/// An open camera. Dropping it lets the camera go.
pub trait Camera: Send {
    fn info(&self) -> &CameraInfo;

    fn format(&self) -> Format;

    /// The next frame, oldest first. Waits no longer than `timeout` for it (compressing a frame
    /// that the camera gave raw comes on top: a few ms).
    ///
    /// The system holds only a few frames for a caller that is late. After that new ones are lost,
    /// which `seq` shows, and the first ones handed out are old, which `taken` shows: read a camera
    /// from a thread that does nothing else.
    ///
    /// When the stream breaks off, the answer may come 0.2 s after `timeout`: on an unplug the
    /// stream fails a moment before the camera is gone, and whether to look at the cable
    /// ([`CameraError::Gone`]) or elsewhere is worth that wait.
    fn next(&mut self, timeout: Duration) -> Result<Image, CameraError>;
}

/// The cameras connected now, without the virtual ones ([`list_virtual`]).
///
/// One entry per camera that gives colour pictures: metadata, depth and infrared nodes are left
/// out. A camera in use by another program is listed too.
pub fn list() -> Result<Vec<CameraInfo>, CameraError> {
    system::list()
}

/// The USB socket the camera `id` is in now. `None` when that is not known: it is not there, it is
/// a virtual one, or not on Linux. An id by serial number says which camera only as long as no
/// other one with that number is plugged in, and cheap cameras of one make often share it.
pub fn socket(id: &str) -> Option<String> {
    system::socket(id)
}

/// Opens a camera by the id from [`list`] or [`list_virtual`] and starts it.
pub fn open(id: &str, format: Format) -> Result<Box<dyn Camera>, CameraError> {
    if virtual_camera::is_virtual(id) {
        return Ok(Box::new(VirtualCamera::open(id, format, &[])?));
    }
    system::open(id, format)
}
