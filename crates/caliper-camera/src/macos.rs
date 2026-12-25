//! AVFoundation.
//!
//! macOS decodes what a USB camera sends and hands out pixels, so every frame is compressed here,
//! on the queue that AVFoundation calls us on. It lets several programs share one camera, and any
//! of them can change the camera's format under the others: therefore the size of every frame is
//! checked, not only the format at the start.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::exception;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_av_foundation::{
    AVAuthorizationStatus, AVCaptureConnection, AVCaptureDevice, AVCaptureDeviceFormat,
    AVCaptureDeviceInput, AVCaptureOutput, AVCaptureSession, AVCaptureVideoDataOutput,
    AVCaptureVideoDataOutputSampleBufferDelegate, AVError, AVMediaType, AVMediaTypeVideo,
};
use objc2_core_media::{
    CMClock, CMClockOrTimebase, CMSampleBuffer, CMSyncConvertTime, CMTime,
    CMVideoFormatDescriptionGetDimensions,
};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow,
    CVPixelBufferGetHeight, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_32BGRA,
};
use objc2_foundation::{
    NSBundle, NSDictionary, NSError, NSNumber, NSObject, NSObjectProtocol, NSString, ns_string,
};

use crate::times::Times;
use crate::{Camera, CameraError, CameraInfo, Format, Image, jpeg, whole_rate};

/// Frames held for a caller that is late, as on Linux.
const HELD: usize = 4;
/// How often a waiting `next` looks whether the camera is still connected.
const LOOK: Duration = Duration::from_millis(100);
/// Offered where a camera takes any rate within a range.
const RATES: [u32; 12] = [5, 10, 15, 20, 24, 25, 30, 50, 60, 90, 120, 240];

/// Needs no permission, and does not ask for it.
pub(crate) fn list() -> Result<Vec<CameraInfo>, CameraError> {
    autoreleasepool(|_| {
        // Deprecated in favour of a "discovery session", which must be told each kind of camera to
        // look for; the constant for USB cameras does not exist before macOS 14.
        #[allow(deprecated)]
        // SAFETY: a plain query.
        let devices = unsafe { AVCaptureDevice::devicesWithMediaType(video()) };
        let cameras = devices.iter().map(|device| info(&device));
        Ok(cameras.filter(|info| !info.formats.is_empty()).collect())
    })
}

pub(crate) fn socket(_: &str) -> Option<String> {
    None
}

pub(crate) fn open(id: &str, format: Format) -> Result<Box<dyn Camera>, CameraError> {
    let camera = catching(id, || MacCamera::start(id, format))?;
    Ok(Box::new(camera))
}

/// AVFoundation answers a wrong call with an Objective-C exception, which would end the program,
/// perhaps while it moves an arm. We know of none that it raises here, but it is asked for formats
/// and rates that depend on the camera, and no two are alike.
fn catching<T>(
    camera: &str,
    work: impl FnOnce() -> Result<T, CameraError>,
) -> Result<T, CameraError> {
    // What the exception leaves half-done is dropped here: nobody sees it.
    autoreleasepool(|_| exception::catch(AssertUnwindSafe(work))).unwrap_or_else(|exception| {
        Err(CameraError::Other {
            camera: camera.to_owned(),
            what: match exception {
                Some(exception) => format!("macOS refused to start it: {exception}"),
                None => "macOS refused to start it".to_owned(),
            },
        })
    })
}

/// Does its work when it goes out of scope, also when an exception cuts short what comes before.
struct Finally<F: FnMut()>(F);

impl<F: FnMut()> Drop for Finally<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

fn video() -> &'static AVMediaType {
    // SAFETY: a constant of the framework.
    unsafe { AVMediaTypeVideo }.expect("AVFoundation has had this constant since macOS 10.7")
}

fn info(device: &AVCaptureDevice) -> CameraInfo {
    // SAFETY (all of it): queries of a live device.
    unsafe {
        let mut formats: Vec<Format> = device
            .formats()
            .iter()
            .flat_map(|native| {
                let (width, height) = size(&native);
                let ranges = native.videoSupportedFrameRateRanges();
                let rates = ranges
                    .iter()
                    .flat_map(|r| rates(r.minFrameRate(), r.maxFrameRate()));
                rates
                    .map(|fps| Format { width, height, fps })
                    .collect::<Vec<_>>()
            })
            .collect();
        formats.sort();
        formats.dedup();
        CameraInfo {
            // Apple: "persists on one system across device connections and disconnections,
            // application restarts, and reboots". For a USB camera without a serial number it is
            // made from the port.
            id: device.uniqueID().to_string(),
            name: device.localizedName().to_string(),
            formats,
        }
    }
}

fn size(native: &AVCaptureDeviceFormat) -> (u32, u32) {
    // SAFETY: queries of a live object; the description of a video device's format is a video one.
    let size = unsafe { CMVideoFormatDescriptionGetDimensions(&native.formatDescription()) };
    (size.width.max(0) as u32, size.height.max(0) as u32)
}

/// The whole rates between two.
fn rates(min: f64, max: f64) -> Vec<u32> {
    // The bounds themselves come rounded: 30.00003 for 30.
    let within = |fps: &u32| f64::from(*fps) > min * 0.998 && f64::from(*fps) < max * 1.002;
    let mut rates: Vec<u32> = RATES
        .into_iter()
        .filter(within)
        .chain(whole_rate(max))
        .collect();
    rates.sort();
    rates.dedup();
    rates
}

/// Fails unless this program may use cameras. The first time, macOS asks the user, and this does
/// not wait for the answer.
fn permission(info: &CameraInfo) -> Result<(), CameraError> {
    let not_allowed = |fix: &str| {
        Err(CameraError::NotAllowed {
            camera: info.name.clone(),
            fix: fix.to_owned(),
        })
    };
    // SAFETY: a plain query.
    match unsafe { AVCaptureDevice::authorizationStatusForMediaType(video()) } {
        AVAuthorizationStatus::Authorized => Ok(()),
        AVAuthorizationStatus::NotDetermined => {
            let bundle = NSBundle::mainBundle();
            let explained =
                bundle.objectForInfoDictionaryKey(ns_string!("NSCameraUsageDescription"));
            if bundle.bundlePath().to_string().ends_with(".app") && explained.is_none() {
                // macOS ends an app that asks without this text.
                return not_allowed(
                    "This app was built without NSCameraUsageDescription in its \
                    Info.plist, so macOS will not let it ask. Please report that",
                );
            }
            // SAFETY: the block takes what the method hands it, may run on any thread, does nothing.
            unsafe {
                AVCaptureDevice::requestAccessForMediaType_completionHandler(
                    video(),
                    &RcBlock::new(|_: Bool| {}),
                );
            }
            not_allowed("macOS is asking you now: choose Allow, then open the camera again")
        }
        _ => not_allowed(
            "Turn it on in System Settings > Privacy & Security > Camera, then start \
            this program again",
        ),
    }
}

/// An error of AVFoundation in our terms.
fn failed(info: &CameraInfo, error: &NSError) -> CameraError {
    match AVError(error.code()) {
        AVError::DeviceNotConnected | AVError::DeviceWasDisconnected => info.gone(),
        AVError::DeviceAlreadyUsedByAnotherSession
        | AVError::DeviceInUseByAnotherApplication
        | AVError::DeviceLockedForConfigurationByAnotherProcess => CameraError::Busy {
            camera: info.name.clone(),
            device: info.id.clone(),
            by: None,
        },
        _ => info.other(error.localizedDescription().to_string()),
    }
}

struct MacCamera {
    info: CameraInfo,
    format: Format,
    device: Retained<AVCaptureDevice>,
    session: Retained<AVCaptureSession>,
    output: Retained<AVCaptureVideoDataOutput>,
    /// The output holds its delegate weakly.
    _receiver: Retained<Receiver>,
    _queue: DispatchRetained<DispatchQueue>,
    arrivals: Arc<Arrivals>,
}

// SAFETY: a capture session is not bound to a thread, it must only not be used from two at once
// (Apple: "do it on a serial queue"), and this value has one owner. What the delegate shares with it
// is behind a mutex.
unsafe impl Send for MacCamera {}

impl MacCamera {
    fn start(id: &str, format: Format) -> Result<Self, CameraError> {
        // SAFETY (the calls below): the arguments come from the same device and session, in the order
        // that the headers ask for; what would raise an exception is asked about first (`can...`)
        // or taken from the device's own lists (format, frame duration).
        let device = unsafe { AVCaptureDevice::deviceWithUniqueID(&NSString::from_str(id)) };
        let Some(device) = device.filter(|device| unsafe { device.hasMediaType(video()) }) else {
            return Err(CameraError::Gone {
                camera: id.to_owned(),
            });
        };
        let info = info(&device);
        info.check(format)?;
        permission(&info)?;

        let input = unsafe { AVCaptureDeviceInput::deviceInputWithDevice_error(&device) }
            .map_err(|error| failed(&info, &error))?;
        let session = unsafe { AVCaptureSession::new() };
        let output = unsafe { AVCaptureVideoDataOutput::new() };
        let arrivals = Arc::new(Arrivals::default());
        let receiver = Receiver::new(Listener {
            info: info.clone(),
            format,
            arrivals: arrivals.clone(),
            times: Mutex::new(Times::new(host_time)),
        });
        let queue = DispatchQueue::new("caliper-camera", None);
        unsafe {
            if !session.canAddInput(&input) || !session.canAddOutput(&output) {
                return Err(info.other("macOS does not let it be read"));
            }
            session.beginConfiguration();
            session.addInput(&input);
            session.addOutput(&output);
            output.setVideoSettings(Some(&bgra()));
            output.setAlwaysDiscardsLateVideoFrames(true);
            output.setSampleBufferDelegate_queue(
                Some(ProtocolObject::from_ref(&*receiver)),
                Some(&queue),
            );
            session.commitConfiguration();
        }
        // From here on dropping it cleans up.
        let camera = Self {
            info,
            format,
            device,
            session,
            output,
            _receiver: receiver,
            _queue: queue,
            arrivals,
        };
        camera.run()?;
        Ok(camera)
    }

    fn run(&self) -> Result<(), CameraError> {
        let Format { width, height, fps } = self.format;
        let (native, duration) = native_format(&self.device, self.format).ok_or_else(|| {
            self.info
                .other("its formats have just changed: open it again")
        })?;
        // SAFETY: see `start`. The device stays locked until the session runs: starting it would
        // otherwise put its own choice of format back.
        let got = unsafe {
            self.device
                .lockForConfiguration()
                .map_err(|error| failed(&self.info, &error))?;
            // Left locked, no program could set up this camera until ours ends.
            let _unlock = Finally(|| self.device.unlockForConfiguration());
            self.device.setActiveFormat(&native);
            self.device.setActiveVideoMinFrameDuration(duration);
            self.device.setActiveVideoMaxFrameDuration(duration);
            self.session.startRunning();
            (
                size(&self.device.activeFormat()),
                self.device.activeVideoMinFrameDuration().seconds(),
            )
        };
        self.still_there()?;
        // Its successor `synchronizationClock` is the same clock, but only since macOS 12.3.
        #[allow(deprecated)]
        // SAFETY: a plain query.
        let clock = unsafe { self.session.masterClock() };
        self.arrivals.start(clock);
        let ((got_width, got_height), step) = got;
        if (got_width, got_height, whole_rate(1.0 / step)) != (width, height, Some(fps)) {
            return Err(CameraError::Format {
                camera: self.info.name.clone(),
                asked: self.format,
                gives: format!(
                    "it lists that, but gives {got_width}x{got_height} at {:.2} frames per second \
                     instead",
                    1.0 / step
                ),
            });
        }
        Ok(())
    }

    fn still_there(&self) -> Result<(), CameraError> {
        // SAFETY: plain queries.
        unsafe {
            if !self.device.isConnected() {
                return Err(self.info.gone());
            }
            if !self.session.isRunning() {
                return Err(self.info.other("macOS has stopped it. Open it again"));
            }
        }
        Ok(())
    }
}

impl Camera for MacCamera {
    fn info(&self) -> &CameraInfo {
        &self.info
    }

    fn format(&self) -> Format {
        self.format
    }

    fn next(&mut self, timeout: Duration) -> Result<Image, CameraError> {
        autoreleasepool(|_| {
            self.arrivals
                .next(&self.info.name, timeout, || self.still_there())
        })
    }
}

impl Drop for MacCamera {
    fn drop(&mut self) {
        autoreleasepool(|_| {
            // SAFETY: nothing is being configured. Returns when no more frames come.
            unsafe {
                self.session.stopRunning();
                self.output.setSampleBufferDelegate_queue(None, None);
            }
        });
    }
}

/// The device's own format and frame duration for `format`.
fn native_format(
    device: &AVCaptureDevice,
    format: Format,
) -> Option<(Retained<AVCaptureDeviceFormat>, CMTime)> {
    let fps = f64::from(format.fps);
    let near = |rate: f64| (rate - fps).abs() / fps < 0.002;
    // SAFETY: queries of a live device.
    unsafe {
        device.formats().iter().find_map(|native| {
            if size(&native) != (format.width, format.height) {
                return None;
            }
            let duration = native
                .videoSupportedFrameRateRanges()
                .iter()
                .find_map(|range| {
                    // At the ends exactly the camera's own number (333333/10000000, say): anything
                    // outside the range, however little, raises an exception.
                    if near(range.maxFrameRate()) {
                        Some(range.minFrameDuration())
                    } else if near(range.minFrameRate()) {
                        Some(range.maxFrameDuration())
                    } else if range.minFrameRate() < fps && fps < range.maxFrameRate() {
                        Some(CMTime::new(1, format.fps as i32))
                    } else {
                        None
                    }
                })?;
            Some((native, duration))
        })
    }
}

/// Output settings: 8-bit BGRA. The system converts from the camera's own form and knows what its
/// colours mean.
fn bgra() -> Retained<NSDictionary<NSString, AnyObject>> {
    // SAFETY: CFString and NSString are the same object ("toll-free bridged").
    let key = unsafe { &*ptr::from_ref(kCVPixelBufferPixelFormatTypeKey).cast::<NSString>() };
    let value: Retained<AnyObject> = NSNumber::new_u32(kCVPixelFormatType_32BGRA).into();
    NSDictionary::from_retained_objects(&[key], &[value])
}

/// Frames on their way from AVFoundation's queue to the caller of `next`.
#[derive(Default)]
struct Arrivals {
    state: Mutex<State>,
    news: Condvar,
    /// Which clock the session's times are on; `None` inside = the computer's own. The session
    /// chooses it when it starts, so frames that come before this is known are left out.
    clock: OnceLock<Option<Retained<CMClock>>>,
}

#[derive(Default)]
struct State {
    held: VecDeque<Result<Image, CameraError>>,
    /// Frames the camera has sent so far, lost ones included.
    sent: u64,
}

impl Arrivals {
    /// A panic elsewhere leaves nothing half-done in here.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn start(&self, clock: Option<Retained<CMClock>>) {
        let _ = self.clock.set(clock);
    }

    fn lost(&self) {
        if self.clock.get().is_some() {
            self.state().sent += 1;
        }
    }

    fn arrived(&self, image: impl FnOnce(u64) -> Result<Image, CameraError>) {
        let seq = {
            let mut state = self.state();
            state.sent += 1;
            if state.held.len() == HELD {
                return; // as a driver does with every buffer full
            }
            state.sent - 1
        };
        // Without the lock: compressing takes a few ms.
        let image = image(seq);
        self.state().held.push_back(image);
        self.news.notify_one();
    }

    fn next(
        &self,
        camera: &str,
        timeout: Duration,
        still_there: impl Fn() -> Result<(), CameraError>,
    ) -> Result<Image, CameraError> {
        let asked = Instant::now();
        loop {
            {
                let left = timeout.saturating_sub(asked.elapsed()).min(LOOK);
                let empty = |state: &mut State| state.held.is_empty();
                let (mut state, _) = self
                    .news
                    .wait_timeout_while(self.state(), left, empty)
                    .unwrap_or_else(PoisonError::into_inner);
                if let Some(image) = state.held.pop_front() {
                    return image;
                }
            }
            still_there()?;
            if asked.elapsed() >= timeout {
                return Err(CameraError::Timeout {
                    camera: camera.to_owned(),
                    waited: asked.elapsed(),
                });
            }
        }
    }
}

/// What the delegate needs.
struct Listener {
    info: CameraInfo,
    format: Format,
    arrivals: Arc<Arrivals>,
    times: Mutex<Times>,
}

define_class!(
    // SAFETY: NSObject asks nothing of its subclasses, and this one has no `Drop`.
    #[unsafe(super(NSObject))]
    #[ivars = Listener]
    struct Receiver;

    unsafe impl NSObjectProtocol for Receiver {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for Receiver {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        fn output(&self, _: &AVCaptureOutput, sample: &CMSampleBuffer, _: &AVCaptureConnection) {
            self.ivars().received(sample);
        }

        #[unsafe(method(captureOutput:didDropSampleBuffer:fromConnection:))]
        fn dropped(&self, _: &AVCaptureOutput, _: &CMSampleBuffer, _: &AVCaptureConnection) {
            self.ivars().arrivals.lost();
        }
    }
);

impl Receiver {
    fn new(listener: Listener) -> Retained<Self> {
        let this = Self::alloc().set_ivars(listener);
        // SAFETY: NSObject's `init`.
        unsafe { msg_send![super(this), init] }
    }
}

impl Listener {
    fn received(&self, sample: &CMSampleBuffer) {
        let Some(clock) = self.arrivals.clock.get() else {
            return;
        };
        let stamp = stamp(sample, clock.as_deref().map(AsRef::as_ref));
        let taken = self
            .times
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .taken(stamp, Instant::now());
        self.arrivals.arrived(|seq| {
            let bad = |what: String| CameraError::BadFrame {
                camera: self.info.name.clone(),
                seq,
                what,
            };
            // SAFETY: a query of a live sample. Its image is a pixel buffer: the output's settings.
            let pixels = unsafe { sample.image_buffer() };
            let pixels = pixels.ok_or_else(|| bad("it has no picture in it".into()))?;
            let (width, height, jpeg) = compress(&pixels).map_err(bad)?;
            if (width, height) != (self.format.width, self.format.height) {
                return Err(CameraError::Format {
                    camera: self.info.name.clone(),
                    asked: self.format,
                    gives: format!("another program has changed it to {width}x{height}"),
                });
            }
            Ok(Image {
                taken,
                seq,
                width,
                height,
                jpeg: jpeg.into(),
            })
        });
    }
}

fn compress(pixels: &CVPixelBuffer) -> Result<(u32, u32, Vec<u8>), String> {
    if CVPixelBufferGetPixelFormatType(pixels) != kCVPixelFormatType_32BGRA {
        return Err("it is not in the form asked for".into());
    }
    let no_sense = "the size that macOS gives for it makes no sense";
    let (width, height, stride) = (
        CVPixelBufferGetWidth(pixels),
        CVPixelBufferGetHeight(pixels),
        CVPixelBufferGetBytesPerRow(pixels),
    );
    let length = stride.checked_mul(height).ok_or(no_sense)?;
    let width = u32::try_from(width).map_err(|_| no_sense)?;
    let height = u32::try_from(height).map_err(|_| no_sense)?;
    // SAFETY: between lock and unlock the memory stays where it is, `height` rows of `stride` bytes;
    // read-only, and nothing writes to a frame that has been handed out.
    unsafe {
        if CVPixelBufferLockBaseAddress(pixels, CVPixelBufferLockFlags::ReadOnly) != 0 {
            return Err("its memory cannot be read".into());
        }
        let _unlock = Finally(|| {
            CVPixelBufferUnlockBaseAddress(pixels, CVPixelBufferLockFlags::ReadOnly);
        });
        let start = CVPixelBufferGetBaseAddress(pixels).cast::<u8>();
        if start.is_null() {
            return Err("its memory cannot be read".into());
        }
        let data = std::slice::from_raw_parts(start, length);
        let jpeg = jpeg::from_bgra(data, stride, width, height)?;
        Ok((width, height, jpeg))
    }
}

/// The computer's own clock: `mach_absolute_time`, which [`Instant`] counts as well.
fn host_time() -> Duration {
    // SAFETY: a plain query.
    let seconds = unsafe { CMClock::host_time_clock().time().seconds() };
    // It cannot fail; if it did, every frame would have the time of its arrival.
    Duration::try_from_secs_f64(seconds).unwrap_or_default()
}

/// When the system got the frame, on the clock of [`host_time`]; `None` when it does not say.
/// `clock`: the one that the frame's time is on, if it is another.
fn stamp(sample: &CMSampleBuffer, clock: Option<&CMClockOrTimebase>) -> Option<Duration> {
    // SAFETY: queries of live objects; both clocks are clocks.
    let seconds = unsafe {
        let mut stamp = sample.presentation_time_stamp();
        if let Some(clock) = clock {
            stamp = CMSyncConvertTime(stamp, clock, (*CMClock::host_time_clock()).as_ref());
        }
        stamp.seconds()
    };
    // Not a number, or infinite, for a time marked as anything but valid.
    Duration::try_from_secs_f64(seconds).ok()
}

/// No camera and no permission are needed for these: the frames are made here and handed to the
/// delegate as AVFoundation would.
#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::NonNull;

    use objc2_core_foundation::CFRetained;
    use objc2_core_media::{
        CMSampleTimingInfo, CMTimeFlags, CMTimebase, CMVideoFormatDescriptionCreateForImageBuffer,
    };
    use objc2_core_video::CVPixelBufferCreate;

    const FORMAT: Format = Format {
        width: 64,
        height: 48,
        fps: 30,
    };

    fn listener() -> Listener {
        Listener {
            info: CameraInfo {
                id: "id".into(),
                name: "Test camera".into(),
                formats: vec![FORMAT],
            },
            format: FORMAT,
            arrivals: Arc::default(),
            times: Mutex::new(Times::new(super::host_time)),
        }
    }

    fn started() -> Listener {
        let listener = listener();
        listener.arrivals.start(None);
        listener
    }

    /// A frame of one colour, `age` old. Its rows have a gap when the system wants one.
    fn sample(
        width: usize,
        height: usize,
        bgra: [u8; 4],
        stamp: CMTime,
    ) -> CFRetained<CMSampleBuffer> {
        // SAFETY: each call writes one retained object to the pointer it is given, and the pixels
        // are written while locked, within `height` rows of `stride` bytes.
        unsafe {
            let mut pixels = ptr::null_mut();
            let format = kCVPixelFormatType_32BGRA;
            let out = NonNull::from(&mut pixels);
            assert_eq!(
                CVPixelBufferCreate(None, width, height, format, None, out),
                0
            );
            let pixels = CFRetained::from_raw(NonNull::new(pixels).unwrap());
            CVPixelBufferLockBaseAddress(&pixels, CVPixelBufferLockFlags(0));
            let stride = CVPixelBufferGetBytesPerRow(&pixels);
            let start = CVPixelBufferGetBaseAddress(&pixels).cast::<u8>();
            for y in 0..height {
                let row = std::slice::from_raw_parts_mut(start.add(y * stride), width * 4);
                row.as_chunks_mut::<4>().0.fill(bgra);
            }
            CVPixelBufferUnlockBaseAddress(&pixels, CVPixelBufferLockFlags(0));

            let mut description = ptr::null();
            let out = NonNull::from(&mut description);
            assert_eq!(
                CMVideoFormatDescriptionCreateForImageBuffer(None, &pixels, out),
                0
            );
            let description = CFRetained::from_raw(NonNull::new(description.cast_mut()).unwrap());
            let mut timing = CMSampleTimingInfo {
                duration: CMTime::new(1, 30),
                presentationTimeStamp: stamp,
                decodeTimeStamp: stamp,
            };
            let mut sample = ptr::null_mut();
            let status = CMSampleBuffer::create_ready_with_image_buffer(
                None,
                &pixels,
                &description,
                NonNull::from(&mut timing),
                NonNull::from(&mut sample),
            );
            assert_eq!(status, 0);
            CFRetained::from_raw(NonNull::new(sample).unwrap())
        }
    }

    fn host_time() -> CMTime {
        // SAFETY: a plain query.
        unsafe { CMClock::host_time_clock().time() }
    }

    fn ago(seconds: f64) -> CMTime {
        // SAFETY: arithmetic.
        unsafe { host_time().subtract(CMTime::with_seconds(seconds, 1_000_000_000)) }
    }

    fn next(listener: &Listener) -> Result<Image, CameraError> {
        listener
            .arrivals
            .next("Test camera", Duration::ZERO, || Ok(()))
    }

    #[test]
    fn a_frame_becomes_a_jpeg_with_its_own_time() {
        let receiver = Receiver::new(started());
        let listener = receiver.ivars();
        listener.received(&sample(64, 48, [200, 30, 60, 255], ago(0.05)));
        let image = next(listener).unwrap();
        assert_eq!((image.seq, image.width, image.height), (0, 64, 48));
        let age = image.taken.elapsed();
        assert!(
            age >= Duration::from_millis(50) && age < Duration::from_secs(5),
            "{age:?}"
        );
        let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&image.jpeg[..]));
        let rgb = decoder.decode().unwrap();
        for (got, want) in rgb[..3].iter().zip([60, 30, 200]) {
            assert!((i32::from(*got) - want).abs() <= 3, "{:?}", &rgb[..3]);
        }
    }

    /// The session's own clock, here one that is ten seconds ahead of the computer's.
    #[test]
    #[allow(deprecated)] // the bindings leave the newer name of this call out
    fn times_are_read_on_the_clock_of_the_session() {
        // SAFETY: a timebase with a valid source clock; the times are plain numbers.
        let ahead = unsafe {
            let mut timebase = ptr::null_mut();
            let clock = CMClock::host_time_clock();
            let out = NonNull::from(&mut timebase);
            assert_eq!(CMTimebase::create_with_master_clock(None, &clock, out), 0);
            let timebase = CFRetained::from_raw(NonNull::new(timebase).unwrap());
            timebase.set_time(ago(-10.0));
            timebase.set_rate(1.0);
            timebase
        };
        // SAFETY: arithmetic.
        let stamp = unsafe {
            ahead
                .time()
                .subtract(CMTime::with_seconds(0.05, 1_000_000_000))
        };
        let sample = sample(64, 48, [0; 4], stamp);
        let stamp = super::stamp(&sample, Some((*ahead).as_ref())).unwrap();
        let age = super::host_time() - stamp;
        assert!(
            age >= Duration::from_millis(49) && age < Duration::from_secs(5),
            "{age:?}"
        );
    }

    #[test]
    fn frames_before_the_start_are_left_out() {
        let listener = listener();
        let black = || sample(64, 48, [0; 4], ago(0.0));
        listener.received(&black());
        listener.arrivals.lost();
        listener.arrivals.start(None);
        listener.received(&black());
        assert_eq!(next(&listener).unwrap().seq, 0);
        assert!(next(&listener).is_err());
    }

    /// The names under which AVFoundation calls.
    #[test]
    fn the_delegate_answers_to_both_calls() {
        let receiver = Receiver::new(listener());
        for name in [
            objc2::sel!(captureOutput:didOutputSampleBuffer:fromConnection:),
            objc2::sel!(captureOutput:didDropSampleBuffer:fromConnection:),
        ] {
            assert!(receiver.respondsToSelector(name));
        }
    }

    #[test]
    fn a_time_from_the_future_or_none_is_the_moment_of_arrival() {
        let marked = |flags| CMTime { flags, ..ago(1.0) };
        let invalid = marked(CMTimeFlags(0));
        let endless = marked(CMTimeFlags::Valid | CMTimeFlags::NegativeInfinity);
        for time in [invalid, endless] {
            assert_eq!(stamp(&sample(64, 48, [0; 4], time), None), None);
        }
        for time in [ago(-60.0), invalid, endless] {
            let (listener, sample) = (started(), sample(64, 48, [0; 4], time));
            let before = Instant::now();
            listener.received(&sample);
            let taken = next(&listener).unwrap().taken;
            assert!(taken >= before && taken <= Instant::now());
        }
    }

    #[test]
    fn frames_keep_the_cameras_distance_and_never_go_back() {
        let listener = started();
        let first = ago(1.0);
        // SAFETY: arithmetic.
        let after = |ms| unsafe { first.add(CMTime::new(ms, 1000)) };
        let taken = [0, 33, 30, 67].map(|ms| {
            // Read later each time, by an amount that has nothing to do with the camera.
            std::thread::sleep(Duration::from_millis(ms as u64 % 7));
            listener.received(&sample(64, 48, [0; 4], after(ms)));
            next(&listener).unwrap().taken
        });
        let distance = |i: usize| (taken[i] - taken[0]).as_secs_f64() * 1000.0;
        assert!((distance(1) - 33.0).abs() < 0.001, "{}", distance(1));
        assert_eq!(taken[2], taken[1]);
        assert!((distance(3) - 67.0).abs() < 0.001, "{}", distance(3));
    }

    #[test]
    fn a_changed_size_is_noticed() {
        let listener = started();
        listener.received(&sample(32, 24, [0; 4], ago(0.0)));
        assert_eq!(
            next(&listener).unwrap_err().to_string(),
            "Test camera does not give 64x48@30: another program has changed it to 32x24"
        );
    }

    #[test]
    fn lost_frames_and_a_late_caller_leave_gaps() {
        let listener = started();
        let black = || sample(64, 48, [0; 4], ago(0.0));
        listener.received(&black());
        listener.arrivals.lost();
        for _ in 0..5 {
            listener.received(&black());
        }
        let seqs: Vec<_> = (0..HELD).map(|_| next(&listener).unwrap().seq).collect();
        assert_eq!(seqs, [0, 2, 3, 4]);
        assert!(matches!(next(&listener), Err(CameraError::Timeout { .. })));
        listener.received(&black());
        assert_eq!(next(&listener).unwrap().seq, 7);
    }

    #[test]
    fn waiting_ends_with_a_frame_the_timeout_or_the_camera() {
        let arrivals = Arrivals::default();
        let asked = Instant::now();
        let timeout = Duration::from_millis(150);
        let error = arrivals
            .next("Test camera", timeout, || Ok(()))
            .unwrap_err();
        assert!(matches!(error, CameraError::Timeout { waited, .. } if waited >= timeout));
        assert!(asked.elapsed() < Duration::from_secs(2));

        // Unplugged: known long before the timeout.
        let gone = || {
            Err(CameraError::Gone {
                camera: "Test camera".into(),
            })
        };
        let error = arrivals
            .next("Test camera", Duration::from_secs(60), gone)
            .unwrap_err();
        assert!(matches!(error, CameraError::Gone { .. }));
        assert!(asked.elapsed() < Duration::from_secs(10));

        // A frame from another thread wakes it.
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                arrivals.arrived(|seq| {
                    Err(CameraError::BadFrame {
                        camera: String::new(),
                        seq,
                        what: String::new(),
                    })
                });
            });
            let woken = arrivals.next("Test camera", Duration::from_secs(60), || Ok(()));
            assert!(matches!(woken, Err(CameraError::BadFrame { seq: 0, .. })));
        });
    }

    #[test]
    fn an_exception_becomes_an_error() {
        let error = catching("Test camera", || {
            let nothing = objc2_foundation::NSArray::<NSObject>::new();
            // Raises NSRangeException.
            Ok(nothing.objectAtIndex(3))
        });
        let error = error.unwrap_err().to_string();
        assert!(
            error.starts_with("Test camera: macOS refused to start it: "),
            "{error}"
        );
        assert!(error.contains("index 3"), "{error}");
    }

    /// So that a camera is unlocked whatever happens while it is set up.
    #[test]
    fn what_must_be_done_is_done_when_an_exception_is_raised() {
        let mut unlocked = 0;
        let error = catching("Test camera", || {
            let _unlock = Finally(|| unlocked += 1);
            Ok(objc2_foundation::NSArray::<NSObject>::new().objectAtIndex(3))
        });
        assert!(error.is_err());
        assert_eq!(unlocked, 1);
    }

    #[test]
    fn a_range_of_rates_is_offered_as_the_usual_ones() {
        assert_eq!(rates(1.0, 30.0), [5, 10, 15, 20, 24, 25, 30]);
        assert_eq!(rates(30.00003, 30.00003), [30]);
        assert_eq!(rates(15.0, 27.0), [15, 20, 24, 25, 27]);
        assert_eq!(rates(7.5, 7.5), []);
    }

    /// Lists without asking for permission; what there is depends on the machine.
    #[test]
    fn listing_works_without_permission() {
        for info in list().unwrap() {
            assert!(!info.id.is_empty() && !info.formats.is_empty(), "{info:?}");
        }
        let nobody = open("no such camera", FORMAT).err().unwrap();
        assert!(matches!(nobody, CameraError::Gone { .. }));
    }
}
