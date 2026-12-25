//! The few V4L2 calls this crate needs, straight from `linux/videodev2.h`.
//!
//! The `v4l` crate would do, but it generates its bindings at build time (needs libclang), has had
//! no release since 2023, and hides the timestamp's clock flag. Layouts are those of 64-bit
//! systems; `tests::the_kernel_agrees` checks them against the header of the machine it runs on.

use std::ffi::c_ulong;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::ptr;
use std::time::Duration;

pub(super) const CAPTURE: u32 = 1; // V4L2_BUF_TYPE_VIDEO_CAPTURE
pub(super) const MMAP: u32 = 1; // V4L2_MEMORY_MMAP

pub(super) const CAP_VIDEO_CAPTURE: u32 = 0x0000_0001;
pub(super) const CAP_STREAMING: u32 = 0x0400_0000;
pub(super) const CAP_DEVICE_CAPS: u32 = 0x8000_0000;

pub(super) const BUF_FLAG_ERROR: u32 = 0x40;
pub(super) const BUF_FLAG_TIMESTAMP_MASK: u32 = 0xE000;
pub(super) const BUF_FLAG_TIMESTAMP_MONOTONIC: u32 = 0x2000;

pub(super) const DISCRETE: u32 = 1; // V4L2_FRMSIZE_TYPE_DISCRETE and V4L2_FRMIVAL_TYPE_DISCRETE

/// "The camera may take longer per frame than the rate allows, when it is dark."
pub(super) const CID_EXPOSURE_DYNAMIC_FRAMERATE: u32 = 0x009A_0903;

pub(super) const COLORSPACE_REC709: u32 = 3;
pub(super) const COLORSPACE_JPEG: u32 = 7;
pub(super) const COLORSPACE_DCI_P3: u32 = 12;
pub(super) const YCBCR_ENC_DEFAULT: u32 = 0;
pub(super) const YCBCR_ENC_709: u32 = 2;
pub(super) const QUANTIZATION_DEFAULT: u32 = 0;
pub(super) const QUANTIZATION_FULL_RANGE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Capability {
    pub driver: [u8; 16],
    pub card: [u8; 32],
    pub bus_info: [u8; 32],
    pub version: u32,
    pub capabilities: u32,
    pub device_caps: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct FmtDesc {
    pub index: u32,
    pub kind: u32,
    pub flags: u32,
    pub description: [u8; 32],
    pub pixelformat: u32,
    pub mbus_code: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Fraction {
    pub numerator: u32,
    pub denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct FrameSize {
    pub index: u32,
    pub pixel_format: u32,
    pub kind: u32,
    /// Of a discrete size. The other kinds use the space behind them too.
    pub width: u32,
    pub height: u32,
    pub rest: [u32; 4],
    pub reserved: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct FrameInterval {
    pub index: u32,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub kind: u32,
    /// Of a discrete interval.
    pub interval: Fraction,
    pub rest: [u32; 4],
    pub reserved: [u32; 2],
}

/// `v4l2_format` with its `v4l2_pix_format` member; the union is 200 bytes and 8-aligned.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(super) struct PixFormat {
    pub kind: u32,
    pub pad: u32,
    pub width: u32,
    pub height: u32,
    pub pixelformat: u32,
    pub field: u32,
    pub bytesperline: u32,
    pub sizeimage: u32,
    pub colorspace: u32,
    pub private: u32,
    pub flags: u32,
    pub ycbcr_enc: u32,
    pub quantization: u32,
    pub xfer_func: u32,
    pub rest: [u32; 38],
}

/// `v4l2_streamparm` with its `v4l2_captureparm` member; the union is 200 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct StreamParm {
    pub kind: u32,
    pub capability: u32,
    pub capturemode: u32,
    pub timeperframe: Fraction,
    pub extendedmode: u32,
    pub readbuffers: u32,
    pub rest: [u32; 44],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct RequestBuffers {
    pub count: u32,
    pub kind: u32,
    pub memory: u32,
    pub capabilities: u32,
    pub flags: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Buffer {
    pub index: u32,
    pub kind: u32,
    pub bytesused: u32,
    pub flags: u32,
    pub field: u32,
    pub pad: u32,
    pub seconds: i64,
    pub microseconds: i64,
    pub timecode: [u32; 4],
    pub sequence: u32,
    pub memory: u32,
    /// `m.offset`: a union of 8 bytes.
    pub offset: u32,
    pub offset_rest: u32,
    pub length: u32,
    pub reserved: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Control {
    pub id: u32,
    pub value: i32,
}

/// A request with the type of its argument. Only the constants below exist, and each pairs a code
/// with the struct the kernel expects for it: that is what makes [`call`] sound.
pub(super) struct Request<T>(c_ulong, std::marker::PhantomData<fn(&mut T)>);

const fn request<T>(direction: c_ulong, number: c_ulong) -> Request<T> {
    let size = size_of::<T>() as c_ulong;
    let code = direction << 30 | size << 16 | (b'V' as c_ulong) << 8 | number;
    Request(code, std::marker::PhantomData)
}

const WRITE: c_ulong = 1;
const READ: c_ulong = 2;

pub(super) const QUERYCAP: Request<Capability> = request(READ, 0);
pub(super) const ENUM_FMT: Request<FmtDesc> = request(READ | WRITE, 2);
pub(super) const S_FMT: Request<PixFormat> = request(READ | WRITE, 5);
pub(super) const REQBUFS: Request<RequestBuffers> = request(READ | WRITE, 8);
pub(super) const QUERYBUF: Request<Buffer> = request(READ | WRITE, 9);
pub(super) const QBUF: Request<Buffer> = request(READ | WRITE, 15);
pub(super) const DQBUF: Request<Buffer> = request(READ | WRITE, 17);
pub(super) const STREAMON: Request<u32> = request(WRITE, 18);
pub(super) const STREAMOFF: Request<u32> = request(WRITE, 19);
pub(super) const G_PARM: Request<StreamParm> = request(READ | WRITE, 21);
pub(super) const S_PARM: Request<StreamParm> = request(READ | WRITE, 22);
pub(super) const G_CTRL: Request<Control> = request(READ | WRITE, 27);
pub(super) const S_CTRL: Request<Control> = request(READ | WRITE, 28);
pub(super) const ENUM_FRAMESIZES: Request<FrameSize> = request(READ | WRITE, 74);
pub(super) const ENUM_FRAMEINTERVALS: Request<FrameInterval> = request(READ | WRITE, 75);

pub(super) fn call<T>(fd: &OwnedFd, request: Request<T>, argument: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: the fd is open, and `argument` is a live, writable T of the size the code states.
        // The kernel keeps no pointer to it.
        if unsafe { libc::ioctl(fd.as_raw_fd(), request.0 as _, ptr::from_mut(argument)) } != -1 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// Memory shared with the driver: one frame buffer.
pub(super) struct Mapping {
    start: ptr::NonNull<libc::c_void>,
    length: usize,
}

// SAFETY: plain memory, owned by this value alone; nothing about it belongs to a thread.
unsafe impl Send for Mapping {}

impl Mapping {
    pub(super) fn new(fd: &OwnedFd, offset: u32, length: u32) -> io::Result<Self> {
        let length = length as usize;
        // SAFETY: a new mapping at an address the kernel chooses; it touches nothing of ours.
        let start = unsafe {
            libc::mmap(
                ptr::null_mut(),
                length,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                libc::off_t::from(offset),
            )
        };
        if start == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let start = ptr::NonNull::new(start).ok_or(io::ErrorKind::InvalidData)?;
        Ok(Self { start, length })
    }

    /// The first `length` bytes; `None` when there are not that many.
    ///
    /// # Safety
    /// The buffer must be ours (dequeued, not queued again) while the slice is alive: the driver
    /// writes to it otherwise.
    pub(super) unsafe fn bytes(&self, length: usize) -> Option<&[u8]> {
        if length > self.length {
            return None;
        }
        // SAFETY: mapped readable for `self.length` bytes until drop; not written to, see above.
        Some(unsafe { std::slice::from_raw_parts(self.start.as_ptr().cast(), length) })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: exactly what `new` mapped, and no slice of it outlives `self`.
        unsafe { libc::munmap(self.start.as_ptr(), self.length) };
    }
}

/// What `poll` saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ready {
    /// A frame.
    Yes,
    No,
    /// An error and no frame. `DQBUF` may say which error; waiting again would not help.
    Failed,
    /// The device is not there any more.
    HungUp,
}

/// Waits until there is a frame, for `timeout` at most (a signal may end it earlier).
pub(super) fn wait(fd: BorrowedFd<'_>, timeout: Duration) -> io::Result<Ready> {
    let mut poll = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let timeout = libc::timespec {
        // An hour is as good as any longer wait: the caller asks again.
        tv_sec: timeout.as_secs().min(3600) as libc::time_t,
        tv_nsec: timeout.subsec_nanos().into(),
    };
    // SAFETY: one pollfd and one timespec, both alive for the call; no signal mask.
    match unsafe { libc::ppoll(&mut poll, 1, &timeout, ptr::null()) } {
        -1 => match io::Error::last_os_error() {
            error if error.kind() == io::ErrorKind::Interrupted => Ok(Ready::No),
            error => Err(error),
        },
        0 => Ok(Ready::No),
        _ => Ok(seen(poll.revents)),
    }
}

/// What the events mean that ended a `poll`.
fn seen(events: libc::c_short) -> Ready {
    if events & libc::POLLHUP != 0 {
        Ready::HungUp
    } else if events & libc::POLLIN != 0 {
        Ready::Yes
    } else {
        Ready::Failed
    }
}

/// Time since some fixed moment on the clock that both V4L2 and [`std::time::Instant`] use.
pub(super) fn monotonic() -> Duration {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: writes one timespec. It cannot fail for CLOCK_MONOTONIC.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
    Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;
    use std::process::Command;

    #[test]
    fn an_error_alone_is_not_a_frame() {
        assert_eq!(seen(libc::POLLIN), Ready::Yes);
        assert_eq!(seen(libc::POLLIN | libc::POLLERR), Ready::Yes);
        assert_eq!(seen(libc::POLLERR), Ready::Failed);
        assert_eq!(seen(libc::POLLNVAL), Ready::Failed);
        // An unplugged camera.
        assert_eq!(seen(libc::POLLERR | libc::POLLHUP), Ready::HungUp);
    }

    #[test]
    fn no_more_is_read_than_is_mapped() {
        // A file stands in for the device.
        let path = std::env::temp_dir().join(format!("caliper-map-{}", std::process::id()));
        std::fs::write(&path, [7; 100]).unwrap();
        let file = OwnedFd::from(std::fs::File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();
        let mapping = Mapping::new(&file, 0, 100).unwrap();
        // SAFETY: nobody writes to the file.
        let bytes = |length| unsafe { mapping.bytes(length) };
        assert_eq!(bytes(100), Some(&[7; 100][..]));
        assert_eq!(bytes(101), None);
    }

    /// Compiles a few lines of C against the system's own header. Skipped where there is no C
    /// compiler or no header.
    #[test]
    fn the_kernel_agrees() {
        if !std::path::Path::new("/usr/include/linux/videodev2.h").exists() {
            eprintln!("skipped: no linux/videodev2.h");
            return;
        }
        let expected: Vec<(&str, u64)> = vec![
            ("VIDIOC_QUERYCAP", QUERYCAP.0),
            ("VIDIOC_ENUM_FMT", ENUM_FMT.0),
            ("VIDIOC_S_FMT", S_FMT.0),
            ("VIDIOC_REQBUFS", REQBUFS.0),
            ("VIDIOC_QUERYBUF", QUERYBUF.0),
            ("VIDIOC_QBUF", QBUF.0),
            ("VIDIOC_DQBUF", DQBUF.0),
            ("VIDIOC_STREAMON", STREAMON.0),
            ("VIDIOC_STREAMOFF", STREAMOFF.0),
            ("VIDIOC_G_PARM", G_PARM.0),
            ("VIDIOC_S_PARM", S_PARM.0),
            ("VIDIOC_G_CTRL", G_CTRL.0),
            ("VIDIOC_S_CTRL", S_CTRL.0),
            ("VIDIOC_ENUM_FRAMESIZES", ENUM_FRAMESIZES.0),
            ("VIDIOC_ENUM_FRAMEINTERVALS", ENUM_FRAMEINTERVALS.0),
            (
                "offsetof(struct v4l2_capability, device_caps)",
                offset_of!(Capability, device_caps) as u64,
            ),
            (
                "offsetof(struct v4l2_fmtdesc, pixelformat)",
                offset_of!(FmtDesc, pixelformat) as u64,
            ),
            (
                "offsetof(struct v4l2_format, fmt.pix.width)",
                offset_of!(PixFormat, width) as u64,
            ),
            (
                "offsetof(struct v4l2_format, fmt.pix.xfer_func)",
                offset_of!(PixFormat, xfer_func) as u64,
            ),
            (
                "offsetof(struct v4l2_streamparm, parm.capture.timeperframe)",
                offset_of!(StreamParm, timeperframe) as u64,
            ),
            (
                "offsetof(struct v4l2_frmsizeenum, discrete.width)",
                offset_of!(FrameSize, width) as u64,
            ),
            (
                "offsetof(struct v4l2_frmivalenum, discrete)",
                offset_of!(FrameInterval, interval) as u64,
            ),
            (
                "offsetof(struct v4l2_buffer, timestamp.tv_sec)",
                offset_of!(Buffer, seconds) as u64,
            ),
            (
                "offsetof(struct v4l2_buffer, timestamp.tv_usec)",
                offset_of!(Buffer, microseconds) as u64,
            ),
            (
                "offsetof(struct v4l2_buffer, sequence)",
                offset_of!(Buffer, sequence) as u64,
            ),
            (
                "offsetof(struct v4l2_buffer, m.offset)",
                offset_of!(Buffer, offset) as u64,
            ),
            (
                "offsetof(struct v4l2_buffer, length)",
                offset_of!(Buffer, length) as u64,
            ),
            ("V4L2_BUF_TYPE_VIDEO_CAPTURE", CAPTURE.into()),
            ("V4L2_MEMORY_MMAP", MMAP.into()),
            ("V4L2_CAP_VIDEO_CAPTURE", CAP_VIDEO_CAPTURE.into()),
            ("V4L2_CAP_STREAMING", CAP_STREAMING.into()),
            ("V4L2_CAP_DEVICE_CAPS", CAP_DEVICE_CAPS.into()),
            ("V4L2_BUF_FLAG_ERROR", BUF_FLAG_ERROR.into()),
            (
                "V4L2_BUF_FLAG_TIMESTAMP_MASK",
                BUF_FLAG_TIMESTAMP_MASK.into(),
            ),
            (
                "V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC",
                BUF_FLAG_TIMESTAMP_MONOTONIC.into(),
            ),
            ("V4L2_FRMSIZE_TYPE_DISCRETE", DISCRETE.into()),
            ("V4L2_FRMIVAL_TYPE_DISCRETE", DISCRETE.into()),
            (
                "V4L2_CID_EXPOSURE_AUTO_PRIORITY",
                CID_EXPOSURE_DYNAMIC_FRAMERATE.into(),
            ),
            ("V4L2_COLORSPACE_REC709", COLORSPACE_REC709.into()),
            ("V4L2_COLORSPACE_JPEG", COLORSPACE_JPEG.into()),
            ("V4L2_COLORSPACE_DCI_P3", COLORSPACE_DCI_P3.into()),
            ("V4L2_YCBCR_ENC_DEFAULT", YCBCR_ENC_DEFAULT.into()),
            ("V4L2_YCBCR_ENC_709", YCBCR_ENC_709.into()),
            ("V4L2_QUANTIZATION_DEFAULT", QUANTIZATION_DEFAULT.into()),
            (
                "V4L2_QUANTIZATION_FULL_RANGE",
                QUANTIZATION_FULL_RANGE.into(),
            ),
        ];
        // What a colour space means when the driver says nothing more.
        let defaults = (0..=COLORSPACE_DCI_P3).flat_map(|colorspace| {
            let ours = super::super::meaning(colorspace, 0, 0);
            [
                (
                    format!("V4L2_MAP_YCBCR_ENC_DEFAULT({colorspace}) == V4L2_YCBCR_ENC_709"),
                    ours.bt709.into(),
                ),
                (
                    format!(
                        "V4L2_MAP_QUANTIZATION_DEFAULT(0, {colorspace}, 0) == \
                         V4L2_QUANTIZATION_FULL_RANGE"
                    ),
                    ours.full_range.into(),
                ),
            ]
        });
        let expected = expected
            .into_iter()
            .map(|(name, value)| (name.to_owned(), value));
        let checks: String = expected
            .chain(defaults)
            .map(|(name, value)| {
                format!("_Static_assert((unsigned long)({name}) == {value}ul, \"{name}\");\n")
            })
            .collect();
        let source = format!(
            "#include <stddef.h>\n#include <sys/time.h>\n#include <linux/videodev2.h>\n{checks}"
        );
        let file = std::env::temp_dir().join(format!("caliper-v4l2-{}.c", std::process::id()));
        std::fs::write(&file, source).unwrap();
        let output = Command::new("cc").arg("-fsyntax-only").arg(&file).output();
        std::fs::remove_file(&file).unwrap();
        match output {
            Ok(output) => assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            ),
            Err(error) => eprintln!("skipped: no C compiler ({error})"),
        }
    }
}
