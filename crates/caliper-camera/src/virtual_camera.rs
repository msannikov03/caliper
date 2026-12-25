//! A camera that needs no hardware: for tests, for trying things out, and to fail on request.

use std::collections::VecDeque;
use std::thread;
use std::time::{Duration, Instant};

use crate::number::{WRAP, draw_number};
use crate::{Camera, CameraError, CameraInfo, Format, Image, jpeg};

const COUNT: usize = 4;
/// Frames held for a caller that is late, as many as the Linux backend asks its driver for.
const HELD: usize = 4;
/// The background repeats after this many pixels.
const PERIOD: usize = 256;
/// One background per camera, so that a mix-up of two cameras shows: mostly red, green, blue and
/// yellow. In percent.
const TINT: [[usize; 3]; COUNT] = [[100, 30, 30], [30, 100, 30], [30, 30, 100], [100, 100, 20]];

/// How a [`VirtualCamera`] misbehaves. Frames are counted from 0, as in [`Image::seq`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualFault {
    /// Unplugged after its first `frames` frames: from then on [`CameraError::Gone`]. A new `open`
    /// finds it connected again.
    DieAfter { frames: u64 },
    /// After its first `frames` frames none comes for `pause`, then it goes on. The camera itself
    /// stops, so `seq` shows no gap: only the times do. With [`Duration::MAX`] it never comes back,
    /// and yet never says so.
    Stall { frames: u64, pause: Duration },
    /// Every `nth` frame is lost on the way (the first lost one is `nth - 1`): `seq` has a gap.
    DropEvery { nth: u64 },
    /// Every `nth` frame arrives cut off (the first is `nth - 1`): [`CameraError::BadFrame`].
    CutEvery { nth: u64 },
    /// Each frame comes later than its time by up to `most`, differently for each frame but the
    /// same in every run. Limited to nine tenths of the time between frames, so the order stays.
    Jitter { most: Duration },
}

/// `virtual:0` to `virtual:3`: always connected, paced in real time.
///
/// Each frame shows its own [`Image::seq`] over a moving picture: [`read_number`](crate::read_number)
/// reads it back, also after a video codec, so a test can tell which frame ended up where.
pub struct VirtualCamera {
    info: CameraInfo,
    format: Format,
    faults: Vec<VirtualFault>,
    start: Instant,
    /// The next frame the sensor will send.
    upcoming: u64,
    /// Arrived, not yet asked for.
    held: VecDeque<(u64, Instant)>,
    /// Two periods of the background and more, for one row; a row copies a shifted part of it.
    background: Vec<u8>,
}

/// The virtual cameras. [`list`](crate::list) leaves them out.
pub fn list_virtual() -> Vec<CameraInfo> {
    let mut formats = Vec::new();
    for (width, height) in [(160, 120), (320, 240), (640, 480), (1280, 720)] {
        for fps in [10, 15, 30, 60] {
            formats.push(Format { width, height, fps });
        }
    }
    (0..COUNT)
        .map(|i| CameraInfo {
            id: format!("virtual:{i}"),
            name: format!("Virtual camera {i}"),
            formats: formats.clone(),
        })
        .collect()
}

pub(crate) fn is_virtual(id: &str) -> bool {
    id.starts_with("virtual:")
}

impl VirtualCamera {
    /// Opens one that misbehaves as told; several faults may be combined. With no faults this is
    /// what [`open`](crate::open) does.
    pub fn open(id: &str, format: Format, faults: &[VirtualFault]) -> Result<Self, CameraError> {
        let Some((index, info)) = list_virtual()
            .into_iter()
            .enumerate()
            .find(|(_, info)| info.id == id)
        else {
            return Err(CameraError::Gone {
                camera: id.to_owned(),
            });
        };
        info.check(format)?;
        let row = format.width as usize + PERIOD;
        let background = (0..row)
            .flat_map(|x| {
                // Up and down between 60 and 187: nowhere black or white enough for a number.
                let x = x % PERIOD;
                let light = 60 + x.min(PERIOD - 1 - x);
                TINT[index].map(|percent| (light * percent / 100) as u8)
            })
            .collect();
        Ok(Self {
            info,
            format,
            faults: faults.to_vec(),
            start: Instant::now(),
            upcoming: 0,
            held: VecDeque::new(),
            background,
        })
    }

    /// When frame `seq` arrives; `None` = never.
    fn arrives(&self, seq: u64) -> Option<Instant> {
        // From the start each time, so that rounding does not add up.
        let mut after = Duration::from_nanos(
            u64::try_from(u128::from(seq) * 1_000_000_000 / u128::from(self.format.fps)).ok()?,
        );
        for fault in &self.faults {
            match *fault {
                VirtualFault::Stall { frames, pause } if seq >= frames => {
                    after = after.checked_add(pause)?;
                }
                VirtualFault::Jitter { most } => {
                    let most = most.min(Duration::from_secs(1) * 9 / 10 / self.format.fps);
                    after += most.mul_f64(scatter(seq));
                }
                _ => {}
            }
        }
        self.start.checked_add(after)
    }

    fn is_dead_at(&self, seq: u64) -> bool {
        self.faults
            .iter()
            .any(|f| matches!(f, VirtualFault::DieAfter { frames } if seq >= *frames))
    }

    fn is_lost(&self, seq: u64) -> bool {
        self.faults
            .iter()
            .any(|f| matches!(f, VirtualFault::DropEvery { nth } if (seq + 1).is_multiple_of(*nth)))
    }

    fn is_cut(&self, seq: u64) -> bool {
        self.faults
            .iter()
            .any(|f| matches!(f, VirtualFault::CutEvery { nth } if (seq + 1).is_multiple_of(*nth)))
    }

    fn picture(&self, seq: u64) -> Vec<u8> {
        let (width, height) = (self.format.width as usize, self.format.height as usize);
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            // Slanted stripes that move by 4 pixels a frame.
            let shift = (y + (seq % PERIOD as u64) as usize * 4) % PERIOD * 3;
            rgb.extend_from_slice(&self.background[shift..shift + width * 3]);
        }
        draw_number(&mut rgb, width, height, (seq % u64::from(WRAP)) as u32);
        rgb
    }
}

impl Camera for VirtualCamera {
    fn info(&self) -> &CameraInfo {
        &self.info
    }

    fn format(&self) -> Format {
        self.format
    }

    fn next(&mut self, timeout: Duration) -> Result<Image, CameraError> {
        let asked = Instant::now();
        let deadline = asked.checked_add(timeout);
        loop {
            let now = Instant::now();
            let mut due = self.arrives(self.upcoming);
            while due.is_some_and(|due| due <= now) && !self.is_dead_at(self.upcoming) {
                // As a driver does: with every buffer full, what comes now is lost.
                if !self.is_lost(self.upcoming) && self.held.len() < HELD {
                    self.held.extend(due.map(|due| (self.upcoming, due)));
                }
                self.upcoming += 1;
                due = self.arrives(self.upcoming);
            }
            if let Some((seq, taken)) = self.held.pop_front() {
                let camera = &self.info.name;
                let (width, height) = (self.format.width, self.format.height);
                let mut bytes = jpeg::from_rgb(&self.picture(seq), width, height)
                    .map_err(|what| self.info.other(what))?;
                if self.is_cut(seq) {
                    bytes.truncate(bytes.len() / 2);
                }
                let jpeg =
                    jpeg::whole(&bytes, width, height).map_err(|what| CameraError::BadFrame {
                        camera: camera.clone(),
                        seq,
                        what,
                    })?;
                return Ok(Image {
                    taken,
                    seq,
                    width,
                    height,
                    jpeg: jpeg.into(),
                });
            }
            if self.is_dead_at(self.upcoming) {
                return Err(self.info.gone());
            }
            if deadline.is_some_and(|deadline| now >= deadline) {
                return Err(CameraError::Timeout {
                    camera: self.info.name.clone(),
                    waited: asked.elapsed(),
                });
            }
            let wake = [due, deadline].into_iter().flatten().min();
            // Neither: a camera that never comes back and a caller that waits for ever.
            thread::sleep(wake.map_or(Duration::from_secs(1), |wake| wake - now));
        }
    }
}

/// 0 to 1, looks random, the same for the same frame (splitmix64).
fn scatter(seq: u64) -> f64 {
    let mut z = seq.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}
