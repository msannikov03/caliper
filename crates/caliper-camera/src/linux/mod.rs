//! Video4Linux2.

mod sys;

use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use sys::{Mapping, Ready, call};

use crate::nodes::{self, Node};
use crate::times::Times;
use crate::{Camera, CameraError, CameraInfo, Format, Image, jpeg, whole_rate};

/// Frame buffers asked for: 133 ms at 30 frames per second for a caller that is late.
const BUFFERS: u32 = 4;

const MJPG: u32 = u32::from_le_bytes(*b"MJPG");
const YUYV: u32 = u32::from_le_bytes(*b"YUYV");
/// USB numbers the entries of a camera's lists with one byte. A driver whose list has no end must
/// not keep [`list`] for ever.
const LISTED: u32 = 256;

/// Those we can hand on, best first: MJPG needs a tenth of the USB bandwidth and no work here.
const ENCODINGS: [u32; 2] = [MJPG, YUYV];

pub(crate) fn list() -> Result<Vec<CameraInfo>, CameraError> {
    let nodes = nodes::nodes(Path::new("/sys"));
    let (mut cameras, mut refused) = (Vec::new(), None);
    for node in &nodes {
        let info = CameraInfo {
            id: nodes::id(node, &nodes),
            name: node.name.clone(),
            formats: Vec::new(),
        };
        match open_node(node, &info).and_then(|fd| formats(&fd).map_err(|e| failed(node, &info, e)))
        {
            // Metadata, depth and infrared nodes.
            Ok(formats) if formats.is_empty() => {}
            Ok(found) => cameras.push(CameraInfo {
                formats: formats_of(&found),
                ..info
            }),
            Err(error @ CameraError::NotAllowed { .. }) => refused = Some(error),
            // Just unplugged, or a device that is no camera: not worth hiding the others for.
            Err(_) => {}
        }
    }
    match refused {
        Some(error) if cameras.is_empty() => Err(error),
        _ => Ok(cameras),
    }
}

pub(crate) fn socket(id: &str) -> Option<String> {
    match nodes::find(&nodes::nodes(Path::new("/sys")), id)[..] {
        [node] => Some(node.by_port.clone()),
        _ => None,
    }
}

pub(crate) fn open(id: &str, format: Format) -> Result<Box<dyn Camera>, CameraError> {
    let nodes = nodes::nodes(Path::new("/sys"));
    let node = match nodes::find(&nodes, id)[..] {
        [node] => node,
        [] => {
            return Err(CameraError::Gone {
                camera: id.to_owned(),
            });
        }
        ref several => {
            let ports: Vec<_> = several.iter().map(|node| nodes::id(node, &nodes)).collect();
            return Err(CameraError::Other {
                camera: several[0].name.clone(),
                what: format!(
                    "{} cameras with the same serial number are connected. Choose one by its USB \
                     port: {}",
                    several.len(),
                    ports.join(" or ")
                ),
            });
        }
    };
    let info = CameraInfo {
        id: id.to_owned(),
        name: node.name.clone(),
        formats: Vec::new(),
    };
    Ok(Box::new(V4l2Camera::start(node, info, format)?))
}

/// Opens the node; whether it is a camera is not looked at.
fn open_node(node: &Node, info: &CameraInfo) -> Result<OwnedFd, CameraError> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(&node.device);
    file.map(File::into)
        .map_err(|error| failed(node, info, error))
}

/// Encoding and format of everything we can use, as the driver lists it.
fn formats(fd: &OwnedFd) -> io::Result<Vec<(u32, Format)>> {
    let mut capability = sys::Capability::default();
    call(fd, sys::QUERYCAP, &mut capability)?;
    // What this node can do; `capabilities` is what all nodes of the device can do together.
    let can = match capability.capabilities & sys::CAP_DEVICE_CAPS {
        0 => capability.capabilities,
        _ => capability.device_caps,
    };
    let needed = sys::CAP_VIDEO_CAPTURE | sys::CAP_STREAMING;
    if can & needed != needed {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    for index in 0..LISTED {
        let mut encoding = sys::FmtDesc {
            index,
            kind: sys::CAPTURE,
            ..Default::default()
        };
        if !listed(call(fd, sys::ENUM_FMT, &mut encoding))? {
            break;
        }
        let pixel_format = encoding.pixelformat;
        if !ENCODINGS.contains(&pixel_format) {
            continue;
        }
        for index in 0..LISTED {
            let mut size = sys::FrameSize {
                index,
                pixel_format,
                ..Default::default()
            };
            // No USB camera has sizes to choose freely (stepwise); such drivers are not supported.
            if !listed(call(fd, sys::ENUM_FRAMESIZES, &mut size))? || size.kind != sys::DISCRETE {
                break;
            }
            let (width, height) = (size.width, size.height);
            for index in 0..LISTED {
                let mut step = sys::FrameInterval {
                    index,
                    pixel_format,
                    width,
                    height,
                    ..Default::default()
                };
                if !listed(call(fd, sys::ENUM_FRAMEINTERVALS, &mut step))?
                    || step.kind != sys::DISCRETE
                {
                    break;
                }
                if let Some(fps) = whole_rate(rate(step.interval)) {
                    found.push((pixel_format, Format { width, height, fps }));
                }
            }
        }
    }
    Ok(found)
}

/// V4L2 ends a list with EINVAL; ENOTTY: the driver has no such list.
fn listed(answer: io::Result<()>) -> io::Result<bool> {
    match answer {
        Ok(()) => Ok(true),
        Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTTY)) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Frames per second, from the seconds per frame that V4L2 speaks of.
fn rate(interval: sys::Fraction) -> f64 {
    f64::from(interval.denominator) / f64::from(interval.numerator)
}

fn formats_of(found: &[(u32, Format)]) -> Vec<Format> {
    // Some cameras list a size twice, and most have it in both encodings.
    let mut formats: Vec<_> = found.iter().map(|&(_, format)| format).collect();
    formats.sort();
    formats.dedup();
    formats
}

/// A system error in our terms.
fn failed(node: &Node, info: &CameraInfo, error: io::Error) -> CameraError {
    match error.raw_os_error() {
        Some(libc::ENODEV | libc::ENXIO | libc::ENOENT) => info.gone(),
        Some(libc::EBUSY) => CameraError::Busy {
            camera: info.name.clone(),
            device: node.device.display().to_string(),
            by: users_of(&node.device),
        },
        Some(libc::EACCES | libc::EPERM) => CameraError::NotAllowed {
            camera: info.name.clone(),
            fix: format!(
                "Your user may not open {}: run `sudo usermod -aG video $USER`, then log out and in",
                node.device.display()
            ),
        },
        Some(libc::ENOSPC) => info.other(
            "not enough USB bandwidth for this format next to what else is connected there. Plug \
             the cameras into different USB controllers, or choose a smaller size or rate",
        ),
        _ => info.other(format!("{}: {error}", node.device.display())),
    }
}

/// The programs that have `device` open, as far as we may see: those of the same user.
fn users_of(device: &Path) -> Option<String> {
    let mut users = Vec::new();
    for process in fs::read_dir("/proc").ok()?.flatten() {
        let id = process.file_name();
        let Some(id) = id.to_str().and_then(|id| id.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(files) = fs::read_dir(process.path().join("fd")) else {
            continue;
        };
        let open = files
            .flatten()
            .filter(|file| fs::read_link(file.path()).is_ok_and(|to| to == device))
            .count();
        if id == std::process::id() {
            // One of them is the attempt that has just failed.
            if open > 1 {
                users.push("this program".to_owned());
            }
        } else if open > 0 {
            let name = fs::read_to_string(process.path().join("comm")).unwrap_or_default();
            users.push(format!("{} (process {id})", name.trim()));
        }
    }
    (!users.is_empty()).then(|| users.join(" and "))
}

/// What comes out of the camera, and as what it is handed on.
struct Stream {
    info: CameraInfo,
    format: Format,
    encoding: u32,
    /// Of a raw picture.
    stride: usize,
    meaning: jpeg::Meaning,
}

struct V4l2Camera {
    stream: Stream,
    times: Times,
    node: Node,
    /// Before `fd`: the mappings go first when this is dropped.
    buffers: Vec<Mapping>,
    streaming: bool,
    /// Why the last buffer could not go back to the driver.
    broken: Option<io::Error>,
    /// The camera's own setting, changed by us, to put back.
    dynamic_rate: Option<i32>,
    fd: OwnedFd,
}

impl V4l2Camera {
    fn start(node: &Node, mut info: CameraInfo, format: Format) -> Result<Self, CameraError> {
        let fail = |info: &CameraInfo, error| failed(node, info, error);
        let fd = open_node(node, &info)?;
        let found = formats(&fd).map_err(|e| fail(&info, e))?;
        info.formats = formats_of(&found);
        info.check(format)?;
        let encoding = ENCODINGS
            .into_iter()
            .find(|&e| found.contains(&(e, format)));
        let encoding = encoding.expect("check() found it");

        // The driver answers with what it will really do, which is not always what it listed.
        let mut picture = sys::PixFormat {
            kind: sys::CAPTURE,
            pad: 0,
            width: format.width,
            height: format.height,
            pixelformat: encoding,
            field: 0,
            bytesperline: 0,
            sizeimage: 0,
            colorspace: 0,
            private: 0,
            flags: 0,
            ycbcr_enc: 0,
            quantization: 0,
            xfer_func: 0,
            rest: [0; 38],
        };
        call(&fd, sys::S_FMT, &mut picture).map_err(|e| fail(&info, e))?;
        let mut parameters = sys::StreamParm {
            kind: sys::CAPTURE,
            capability: 0,
            capturemode: 0,
            timeperframe: sys::Fraction {
                numerator: 1,
                denominator: format.fps,
            },
            extendedmode: 0,
            readbuffers: 0,
            rest: [0; 44],
        };
        call(&fd, sys::S_PARM, &mut parameters).map_err(|e| fail(&info, e))?;
        call(&fd, sys::G_PARM, &mut parameters).map_err(|e| fail(&info, e))?;
        let fps = rate(parameters.timeperframe);
        let got = (
            picture.width,
            picture.height,
            picture.pixelformat,
            whole_rate(fps),
        );
        if got != (format.width, format.height, encoding, Some(format.fps)) {
            return Err(CameraError::Format {
                camera: info.name,
                asked: format,
                gives: format!(
                    "it lists that, but gives {}x{} at {fps:.2} frames per second ({}) instead",
                    picture.width,
                    picture.height,
                    picture.pixelformat.to_le_bytes().escape_ascii()
                ),
            });
        }

        let stride = match encoding {
            MJPG => 0,
            _ => stride(format.width, picture.bytesperline).ok_or_else(|| CameraError::Format {
                camera: info.name.clone(),
                asked: format,
                gives: format!(
                    "it lists that, but its driver speaks of {} bytes per row, which cannot be",
                    picture.bytesperline
                ),
            })?,
        };
        let stream = Stream {
            info,
            format,
            encoding,
            stride,
            meaning: meaning(picture.colorspace, picture.ycbcr_enc, picture.quantization),
        };
        let mut camera = Self {
            stream,
            times: Times::new(sys::monotonic),
            node: node.clone(),
            buffers: Vec::new(),
            streaming: false,
            broken: None,
            dynamic_rate: None,
            fd,
        };
        camera
            .run()
            .map_err(|e| failed(node, &camera.stream.info, e))?;
        Ok(camera)
    }

    fn run(&mut self) -> io::Result<()> {
        // With this on, a camera in a dim room exposes longer and quietly gives 15 frames per
        // second or fewer. The rate asked for is the rate promised, so off; not every camera has it.
        let mut dynamic = sys::Control {
            id: sys::CID_EXPOSURE_DYNAMIC_FRAMERATE,
            value: 0,
        };
        if call(&self.fd, sys::G_CTRL, &mut dynamic).is_ok() && dynamic.value != 0 {
            let mut off = sys::Control {
                value: 0,
                ..dynamic
            };
            if call(&self.fd, sys::S_CTRL, &mut off).is_ok() {
                self.dynamic_rate = Some(dynamic.value);
            }
        }

        let mut request = sys::RequestBuffers {
            count: BUFFERS,
            kind: sys::CAPTURE,
            memory: sys::MMAP,
            ..Default::default()
        };
        call(&self.fd, sys::REQBUFS, &mut request)?;
        if request.count == 0 {
            return Err(io::Error::other("the driver has no memory for its frames"));
        }
        for index in 0..request.count {
            let mut buffer = sys::Buffer {
                index,
                ..empty_buffer()
            };
            call(&self.fd, sys::QUERYBUF, &mut buffer)?;
            self.buffers
                .push(Mapping::new(&self.fd, buffer.offset, buffer.length)?);
            self.queue(index)?;
        }
        call(&self.fd, sys::STREAMON, &mut { sys::CAPTURE })?;
        self.streaming = true;
        Ok(())
    }

    /// Gives a buffer to the driver, to be filled.
    fn queue(&self, index: u32) -> io::Result<()> {
        call(
            &self.fd,
            sys::QBUF,
            &mut sys::Buffer {
                index,
                ..empty_buffer()
            },
        )
    }

    /// The stream broke off with `error`: is the camera gone, or only broken? On an unplug the
    /// queue fails first, and the device goes away a moment later.
    fn ended(&self, error: io::Error) -> CameraError {
        let deadline = Instant::now() + Duration::from_millis(200);
        loop {
            match call(&self.fd, sys::QUERYCAP, &mut sys::Capability::default()) {
                Ok(()) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
                Ok(()) => return failed(&self.node, &self.stream.info, error),
                Err(error) => return failed(&self.node, &self.stream.info, error),
            }
        }
    }
}

impl Stream {
    /// One frame out of its buffer. `data` is `None` when the driver speaks of more than fits there.
    fn image(
        &self,
        buffer: &sys::Buffer,
        data: Option<&[u8]>,
        taken: Instant,
    ) -> Result<Image, CameraError> {
        let Format { width, height, .. } = self.format;
        let seq = u64::from(buffer.sequence);
        let bad = |what| CameraError::BadFrame {
            camera: self.info.name.clone(),
            seq,
            what,
        };
        if buffer.flags & sys::BUF_FLAG_ERROR != 0 {
            return Err(bad("the driver says its data is damaged".to_owned()));
        }
        let data = data.ok_or_else(|| bad("it is longer than its buffer".to_owned()))?;
        let jpeg = match self.encoding {
            MJPG => jpeg::whole(data, width, height).map_err(bad)?.into(),
            _ => jpeg::from_yuyv(data, self.stride, width, height, self.meaning)
                .map_err(bad)?
                .into(),
        };
        Ok(Image {
            taken,
            seq,
            width,
            height,
            jpeg,
        })
    }
}

impl Camera for V4l2Camera {
    fn info(&self) -> &CameraInfo {
        &self.stream.info
    }

    fn format(&self) -> Format {
        self.stream.format
    }

    fn next(&mut self, timeout: Duration) -> Result<Image, CameraError> {
        if let Some(error) = self.broken.take() {
            return Err(self.ended(error));
        }
        let frame = fetch(
            timeout,
            |left| sys::wait(self.fd.as_fd(), left),
            || {
                let mut buffer = empty_buffer();
                call(&self.fd, sys::DQBUF, &mut buffer).map(|()| buffer)
            },
        );
        let now = Instant::now();
        let buffer = match frame {
            Ok(buffer) => buffer,
            Err(NoFrame::Late(waited)) => {
                let camera = self.stream.info.name.clone();
                return Err(CameraError::Timeout { camera, waited });
            }
            Err(NoFrame::HungUp) => return Err(self.stream.info.gone()),
            Err(NoFrame::Broken(error)) => return Err(self.ended(error)),
        };
        let Some(memory) = self.buffers.get(buffer.index as usize) else {
            let what = "its driver speaks of a frame buffer that does not exist";
            return Err(self.stream.info.other(what));
        };
        // SAFETY: the buffer is dequeued, and is queued again only after the last use of `data`.
        let data = unsafe { memory.bytes(buffer.bytesused as usize) };
        let taken = self.times.taken(stamp(&buffer), now);
        let image = self.stream.image(&buffer, data, taken);
        // This frame is good even when the camera has just gone: the next call says so.
        self.broken = self.queue(buffer.index).err();
        image
    }
}

impl Drop for V4l2Camera {
    fn drop(&mut self) {
        // Nobody left to tell when these fail, and closing the file ends the stream anyway.
        if self.streaming {
            let _ = call(&self.fd, sys::STREAMOFF, &mut { sys::CAPTURE });
        }
        if let Some(value) = self.dynamic_rate {
            let id = sys::CID_EXPOSURE_DYNAMIC_FRAMERATE;
            let _ = call(&self.fd, sys::S_CTRL, &mut sys::Control { id, value });
        }
    }
}

fn empty_buffer() -> sys::Buffer {
    sys::Buffer {
        kind: sys::CAPTURE,
        memory: sys::MMAP,
        ..Default::default()
    }
}

/// Why [`fetch`] has no frame.
#[derive(Debug)]
enum NoFrame {
    /// None came in time; this long it waited.
    Late(Duration),
    HungUp,
    Broken(io::Error),
}

/// Waits for a frame and takes it, for `timeout` at most. `wait` returns when there may be one, or
/// after the time given to it; `take` fails with `WouldBlock` when there is none after all.
fn fetch<T>(
    timeout: Duration,
    mut wait: impl FnMut(Duration) -> io::Result<Ready>,
    mut take: impl FnMut() -> io::Result<T>,
) -> Result<T, NoFrame> {
    let asked = Instant::now();
    let left = || timeout.saturating_sub(asked.elapsed());
    loop {
        let ready = wait(left()).map_err(NoFrame::Broken)?;
        match ready {
            Ready::No => {}
            Ready::HungUp => return Err(NoFrame::HungUp),
            Ready::Yes | Ready::Failed => match take() {
                Ok(frame) => return Ok(frame),
                Err(error) if error.kind() != io::ErrorKind::WouldBlock => {
                    return Err(NoFrame::Broken(error));
                }
                // It would fail the same way however often it is asked.
                Err(_) if matches!(ready, Ready::Failed) => {
                    let what = "the driver has stopped the stream and does not say why";
                    return Err(NoFrame::Broken(io::Error::other(what)));
                }
                // `wait` may come back at once again: do not keep a core busy with that.
                Err(_) => thread::sleep(left().min(Duration::from_millis(1))),
            },
        }
        let waited = asked.elapsed();
        if waited >= timeout {
            return Err(NoFrame::Late(waited));
        }
    }
}

/// When the driver got the frame, on the clock of [`sys::monotonic`]; `None` when it uses another
/// clock, or says nothing.
fn stamp(buffer: &sys::Buffer) -> Option<Duration> {
    let monotonic =
        buffer.flags & sys::BUF_FLAG_TIMESTAMP_MASK == sys::BUF_FLAG_TIMESTAMP_MONOTONIC;
    let seconds = u64::try_from(buffer.seconds).ok()?;
    let microseconds = u64::try_from(buffer.microseconds).ok()?;
    let stamp = Duration::from_secs(seconds).checked_add(Duration::from_micros(microseconds))?;
    monotonic.then_some(stamp)
}

/// Bytes from one YUYV row to the next, by what the driver says (0: nothing, so there is no gap).
/// `None`: a picture this wide cannot have such rows.
fn stride(width: u32, said: u32) -> Option<usize> {
    let row = width as usize * 2;
    let stride = if said == 0 { row } else { said as usize };
    (width.is_multiple_of(2) && stride >= row).then_some(stride)
}

/// What the driver's YCbCr numbers mean. Where it leaves that to the colour space, as the kernel's
/// `V4L2_MAP_YCBCR_ENC_DEFAULT` and `V4L2_MAP_QUANTIZATION_DEFAULT` have it.
fn meaning(colorspace: u32, encoding: u32, quantization: u32) -> jpeg::Meaning {
    jpeg::Meaning {
        bt709: match encoding {
            sys::YCBCR_ENC_DEFAULT => {
                matches!(colorspace, sys::COLORSPACE_REC709 | sys::COLORSPACE_DCI_P3)
            }
            encoding => encoding == sys::YCBCR_ENC_709,
        },
        full_range: match quantization {
            sys::QUANTIZATION_DEFAULT => colorspace == sys::COLORSPACE_JPEG,
            quantization => quantization == sys::QUANTIZATION_FULL_RANGE,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(encoding: u32) -> Stream {
        Stream {
            info: CameraInfo {
                id: "id".into(),
                name: "Test camera".into(),
                formats: vec![],
            },
            format: Format {
                width: 16,
                height: 16,
                fps: 30,
            },
            encoding,
            stride: 32,
            meaning: jpeg::Meaning {
                bt709: false,
                full_range: false,
            },
        }
    }

    #[test]
    fn frames_are_handed_on_whole_or_not_at_all() {
        let now = Instant::now();
        let buffer = sys::Buffer {
            sequence: 7,
            ..empty_buffer()
        };
        let damaged = sys::Buffer {
            flags: sys::BUF_FLAG_ERROR,
            ..buffer
        };
        let jpeg = jpeg::from_rgb(&[90; 16 * 16 * 3], 16, 16).unwrap();
        for (encoding, data) in [(MJPG, &jpeg[..]), (YUYV, &[128; 16 * 32][..])] {
            let stream = stream(encoding);
            let image = stream.image(&buffer, Some(data), now).unwrap();
            assert_eq!((image.seq, image.width, image.height), (7, 16, 16));
            assert_eq!(image.taken, now);
            assert!(jpeg::whole(&image.jpeg, 16, 16).is_ok());
            for bad in [
                stream.image(&damaged, Some(data), now),
                stream.image(&buffer, Some(&data[..data.len() - 2]), now),
                stream.image(&buffer, Some(&[]), now),
                stream.image(&buffer, None, now),
            ] {
                assert!(
                    matches!(bad, Err(CameraError::BadFrame { seq: 7, .. })),
                    "{bad:?}"
                );
            }
        }
        // MJPG is not compressed a second time.
        let image = stream(MJPG).image(&buffer, Some(&jpeg), now).unwrap();
        assert_eq!(*image.jpeg, jpeg);
    }

    #[test]
    fn system_errors_say_what_to_do() {
        // A file of our own stands in for the device, so that nobody else has it open.
        let device = std::env::temp_dir().join(format!("caliper-video-{}", std::process::id()));
        let _first = File::create(&device).unwrap();
        let node = Node::at(&device);
        let info = stream(MJPG).info;
        let error = |code| failed(&node, &info, io::Error::from_raw_os_error(code));
        assert!(matches!(error(libc::ENODEV), CameraError::Gone { .. }));
        assert!(matches!(error(libc::ENOENT), CameraError::Gone { .. }));
        assert!(
            matches!(error(libc::EACCES), CameraError::NotAllowed { fix, .. } if fix.contains("video"))
        );
        assert!(
            matches!(error(libc::ENOSPC), CameraError::Other { what, .. } if what.contains("bandwidth"))
        );
        assert!(error(libc::EIO).to_string().contains("Input/output error"));

        // Open once is the attempt that has just failed, twice is this program itself.
        let busy = || match error(libc::EBUSY) {
            CameraError::Busy { camera, device, by } => (camera, device, by),
            other => panic!("{other}"),
        };
        let (camera, name) = ("Test camera".to_owned(), device.display().to_string());
        assert_eq!(busy(), (camera.clone(), name.clone(), None));
        let _second = File::open(&device).unwrap();
        assert_eq!(busy(), (camera, name, Some("this program".to_owned())));
        fs::remove_file(&device).unwrap();
    }

    fn would_block() -> io::Result<u32> {
        Err(io::ErrorKind::WouldBlock.into())
    }

    const TIMEOUT: Duration = Duration::from_millis(30);

    /// The device says "there is a frame" at once, every time, and has none.
    #[test]
    fn a_frame_that_never_comes_ends_with_the_timeout() {
        let mut asked = 0;
        let error = fetch(
            TIMEOUT,
            |_| Ok(Ready::Yes),
            || {
                asked += 1;
                // Fails instead of hanging when nothing ends this.
                assert!(asked < 1000, "it is asked all the time");
                would_block()
            },
        );
        assert!(
            matches!(error, Err(NoFrame::Late(waited)) if waited >= TIMEOUT),
            "{error:?}"
        );
        // No time at all to wait: asked once all the same.
        let there = fetch(Duration::ZERO, |_| Ok(Ready::Yes), || Ok(5));
        assert!(matches!(there, Ok(5)));
        let none = fetch(Duration::ZERO, |_| Ok(Ready::No), would_block);
        assert!(matches!(none, Err(NoFrame::Late(_))));
    }

    #[test]
    fn a_wait_that_ends_early_goes_on() {
        // A signal, then a frame that is not there after all, then one that is.
        let mut waits = [Ready::No, Ready::Yes, Ready::Yes].into_iter();
        let mut frames = [would_block(), Ok(7)].into_iter();
        let minute = Duration::from_secs(60);
        let frame = fetch(
            minute,
            |left| {
                assert!(left <= minute);
                Ok(waits.next().unwrap())
            },
            || frames.next().unwrap(),
        );
        assert!(matches!(frame, Ok(7)), "{frame:?}");
    }

    #[test]
    fn a_stream_that_has_ended_is_an_error_at_once() {
        let minute = Duration::from_secs(60);
        let mut waits = 0;
        // The driver reports an error and does not name it.
        let error = fetch(
            minute,
            |_| {
                waits += 1;
                assert!(waits < 1000, "it waits for ever");
                Ok(Ready::Failed)
            },
            would_block,
        );
        let Err(NoFrame::Broken(error)) = error else {
            panic!("{error:?}");
        };
        assert!(error.to_string().contains("stopped the stream"), "{error}");
        assert_eq!(waits, 1);

        // It names it; it has one more frame before that; the device is not there any more.
        let broken = || Err::<u32, _>(io::Error::from_raw_os_error(libc::EIO));
        let error = fetch(minute, |_| Ok(Ready::Failed), broken);
        assert!(
            matches!(&error, Err(NoFrame::Broken(e)) if e.raw_os_error() == Some(libc::EIO)),
            "{error:?}"
        );
        assert!(matches!(
            fetch(minute, |_| Ok(Ready::Failed), || Ok(1)),
            Ok(1)
        ));
        let gone = fetch(minute, |_| Ok(Ready::HungUp), would_block);
        assert!(matches!(gone, Err(NoFrame::HungUp)));
    }

    #[test]
    fn only_a_time_on_our_clock_is_used() {
        let stamped = |flags, seconds, microseconds| {
            stamp(&sys::Buffer {
                flags,
                seconds,
                microseconds,
                ..empty_buffer()
            })
        };
        let monotonic = sys::BUF_FLAG_TIMESTAMP_MONOTONIC;
        let expected = Some(Duration::from_millis(99_950));
        assert_eq!(stamped(monotonic, 99, 950_000), expected);
        assert_eq!(
            stamped(monotonic | sys::BUF_FLAG_ERROR, 99, 950_000),
            expected
        );
        assert_eq!(stamped(0, 99, 950_000), None);
        assert_eq!(stamped(monotonic, -1, 0), None);
    }

    #[test]
    fn rows_that_cannot_be_are_refused() {
        assert_eq!(stride(640, 1280), Some(1280));
        assert_eq!(stride(640, 1344), Some(1344));
        assert_eq!(stride(640, 0), Some(1280));
        assert_eq!(stride(640, 640), None);
        assert_eq!(stride(641, 1282), None);
        assert_eq!(stride(641, 0), None);
    }

    /// What the driver says itself; what follows from the colour space is compared with the
    /// kernel's own header in `sys`.
    #[test]
    fn the_driver_may_say_what_its_colours_mean() {
        let jpeg = sys::COLORSPACE_JPEG;
        assert!(meaning(jpeg, 0, 0).full_range);
        assert!(!meaning(jpeg, 0, 2).full_range);
        assert!(meaning(sys::COLORSPACE_REC709, 0, 1).full_range);
        assert!(meaning(jpeg, sys::YCBCR_ENC_709, 0).bt709);
        assert!(!meaning(sys::COLORSPACE_REC709, 1, 0).bt709);
    }

    #[test]
    fn only_whole_rates_are_listed() {
        let fps = |numerator, denominator| {
            whole_rate(rate(sys::Fraction {
                numerator,
                denominator,
            }))
        };
        assert_eq!(fps(1, 30), Some(30));
        assert_eq!(fps(333_333, 10_000_000), Some(30));
        assert_eq!(fps(1001, 30_000), Some(30));
        assert_eq!(fps(2, 15), None);
        assert_eq!(fps(1, 0), None);
        assert_eq!(fps(0, 1), None);
        assert_eq!(fps(0, 0), None);
    }
}
