//! Pictures to video: JPEGs in, an AV1 file out, the way LeRobot stores a
//! camera (AV1, 4:2:0, every second picture a key picture so that a training
//! run can jump anywhere).

use crate::Error;
use crate::mp4::{Mp4, Track};
use crate::take::sync_dir;
use caliper_dataset::FeatureStats;
use rav1e::prelude::*;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// The codec's name in a dataset's `info.json`.
pub const CODEC: &str = "av1";
/// The pixel format's name there.
pub const PIX_FMT: &str = "yuv420p";

/// A key picture at least this often.
const KEY_EVERY: u64 = 2;
/// The encoder's quantizer (0–255): about LeRobot's default quality.
const QUANTIZER: usize = 90;
/// The encoder's fastest preset: a take of two cameras has to be through before
/// the next one is.
const SPEED: u8 = 10;

/// Decode one JPEG to RGB, and check its size.
pub fn decode(jpeg: &[u8], width: usize, height: usize) -> Result<Vec<u8>, Error> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
    let rgb = d
        .decode()
        .map_err(|e| Error::Video(format!("a picture is no JPEG that can be read: {e:?}")))?;
    match d.dimensions() {
        Some(size) if size == (width, height) && rgb.len() == width * height * 3 => Ok(rgb),
        size => Err(Error::Video(format!(
            "a picture is {size:?} pixels where {width}x{height} were agreed"
        ))),
    }
}

/// What the pixels of a video add up to, per channel, on LeRobot's 0–1 scale.
struct Sums {
    pictures: u64,
    pixels: u64,
    min: [u8; 3],
    max: [u8; 3],
    sum: [u64; 3],
    square: [u64; 3],
}

impl Sums {
    fn new() -> Self {
        Self {
            pictures: 0,
            pixels: 0,
            min: [255; 3],
            max: [0; 3],
            sum: [0; 3],
            square: [0; 3],
        }
    }

    fn add(&mut self, rgb: &[u8]) {
        self.pictures += 1;
        self.pixels += rgb.len() as u64 / 3;
        for p in rgb.as_chunks::<3>().0 {
            for (c, &v) in p.iter().enumerate() {
                self.min[c] = self.min[c].min(v);
                self.max[c] = self.max[c].max(v);
                self.sum[c] += u64::from(v);
                self.square[c] += u64::from(v) * u64::from(v);
            }
        }
    }

    fn stats(&self) -> FeatureStats {
        let n = self.pixels.max(1) as f64;
        let mean = self.sum.map(|s| s as f64 / n / 255.0);
        let square = self.square.map(|s| s as f64 / n / (255.0 * 255.0));
        FeatureStats {
            min: self.min.map(|v| f64::from(v) / 255.0).to_vec(),
            max: self.max.map(|v| f64::from(v) / 255.0).to_vec(),
            mean: mean.to_vec(),
            std: (0..3)
                .map(|c| (square[c] - mean[c] * mean[c]).max(0.0).sqrt())
                .collect(),
            count: vec![self.pictures],
        }
    }
}

/// RGB to 4:2:0 in BT.601 studio range, which is what a decoder assumes of a
/// file like LeRobot's: three planes in one buffer.
fn to_yuv(rgb: &[u8], width: usize, height: usize, yuv: &mut Vec<u8>) {
    yuv.clear();
    let clamp = |v: i32| v.clamp(0, 255) as u8;
    yuv.extend(rgb.as_chunks::<3>().0.iter().map(|p| {
        let [r, g, b] = [p[0], p[1], p[2]].map(i32::from);
        clamp(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16)
    }));
    // one colour for every 2 x 2 pixels: their mean
    let mean = |x: usize, y: usize, c: usize| {
        let at = |x: usize, y: usize| i32::from(rgb[(y * width + x) * 3 + c]);
        (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) >> 2
    };
    for weights in [[-38, -74, 112], [112, -94, -18]] {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let sum: i32 = (0..3).map(|c| weights[c] * mean(x, y, c)).sum();
                yuv.push(clamp(((sum + 128) >> 8) + 128));
            }
        }
    }
}

/// Encode `pictures` (JPEGs, all `width` x `height`) into `path` at `fps`,
/// using at most `threads` threads. The file appears under its name only once
/// it is whole and on disk. Returns its pixel statistics.
pub fn encode(
    pictures: impl Iterator<Item = Result<Vec<u8>, Error>>,
    (width, height): (usize, usize),
    fps: u32,
    path: &Path,
    threads: usize,
) -> Result<FeatureStats, Error> {
    if width < 16 || height < 16 || width % 2 + height % 2 != 0 {
        // (four pixels share one colour)
        return Err(Error::Video(format!(
            "{width}x{height} pictures: both have to be even, and at least 16"
        )));
    }
    let video = |e: &dyn std::fmt::Display| Error::Video(format!("the encoder refused: {e}"));
    let mut config = EncoderConfig::with_speed_preset(SPEED);
    config.width = width;
    config.height = height;
    config.time_base = Rational::new(1, u64::from(fps));
    config.low_latency = true;
    config.min_key_frame_interval = KEY_EVERY;
    config.max_key_frame_interval = KEY_EVERY;
    config.quantizer = QUANTIZER;
    config.tiles = threads.max(1);
    config.pixel_range = PixelRange::Limited;
    config.color_description = Some(ColorDescription {
        color_primaries: ColorPrimaries::BT601,
        transfer_characteristics: TransferCharacteristics::BT601,
        matrix_coefficients: MatrixCoefficients::BT601,
    });
    let config = Config::new()
        .with_encoder_config(config)
        .with_threads(threads.max(1));
    let mut encoder: Context<u8> = config.new_context().map_err(|e| video(&e))?;
    let av1c = encoder.container_sequence_header();

    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let part = unfinished(path);
    let mut mp4 = Mp4::new(BufWriter::new(File::create(&part)?))?;
    let mut sums = Sums::new();
    let mut written = 0;
    // everything the encoder has ready
    let mut drain = |encoder: &mut Context<u8>, mp4: &mut Mp4<_>| -> Result<(), Error> {
        loop {
            match encoder.receive_packet() {
                Ok(p) => {
                    if p.input_frameno != written {
                        return Err(Error::Video(
                            "the pictures left the encoder out of order".into(),
                        ));
                    }
                    written += 1;
                    mp4.push(&p.data, p.frame_type == FrameType::KEY)?;
                }
                Err(EncoderStatus::Encoded) => {}
                Err(EncoderStatus::NeedMoreData | EncoderStatus::LimitReached) => return Ok(()),
                Err(e) => return Err(video(&e)),
            }
        }
    };
    let (half, luma) = (width / 2, width * height);
    let mut yuv = Vec::new();
    for jpeg in pictures {
        let rgb = decode(&jpeg?, width, height)?;
        sums.add(&rgb);
        to_yuv(&rgb, width, height, &mut yuv);
        let mut frame = encoder.new_frame();
        frame.planes[0].copy_from_raw_u8(&yuv[..luma], width, 1);
        frame.planes[1].copy_from_raw_u8(&yuv[luma..luma * 5 / 4], half, 1);
        frame.planes[2].copy_from_raw_u8(&yuv[luma * 5 / 4..], half, 1);
        encoder.send_frame(frame).map_err(|e| video(&e))?;
        drain(&mut encoder, &mut mp4)?;
    }
    encoder.flush();
    drain(&mut encoder, &mut mp4)?;
    if sums.pictures == 0 || written != sums.pictures {
        return Err(Error::Video(format!(
            "{} pictures went into the encoder, {written} came out",
            sums.pictures
        )));
    }
    let track = Track {
        width: width as u16,
        height: height as u16,
        fps,
        av1c,
    };
    let mut out = mp4.finish(&track)?;
    out.flush()?;
    out.get_ref().sync_all()?;
    fs::rename(&part, path)?;
    if let Some(dir) = path.parent() {
        sync_dir(dir)?;
    }
    Ok(sums.stats())
}

/// What a video is called until it is whole.
pub(crate) fn unfinished(path: &Path) -> PathBuf {
    let mut part = path.as_os_str().to_os_string();
    part.push(".partial");
    part.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_convert_as_bt601_says() {
        // black, white, and the three primaries: known studio-range values
        for (rgb, yuv) in [
            ([0, 0, 0], [16, 128, 128]),
            ([255, 255, 255], [235, 128, 128]),
            ([255, 0, 0], [82, 90, 240]),
            ([0, 255, 0], [144, 54, 34]),
            ([0, 0, 255], [41, 240, 110]),
        ] {
            let mut out = Vec::new();
            to_yuv(&rgb.repeat(4), 2, 2, &mut out);
            assert_eq!(out.len(), 6);
            for (got, want) in [(out[0], yuv[0]), (out[4], yuv[1]), (out[5], yuv[2])] {
                assert!(got.abs_diff(want) <= 1, "{rgb:?}: {out:?} for {yuv:?}");
            }
        }
    }

    #[test]
    fn the_statistics_are_of_the_pixels() {
        let mut s = Sums::new();
        s.add(&[0, 51, 255, 0, 51, 255]);
        s.add(&[255, 51, 255, 255, 51, 0]);
        let f = s.stats();
        assert_eq!((f.min, f.max), (vec![0.0, 0.2, 0.0], vec![1.0, 0.2, 1.0]));
        assert_eq!(f.mean, vec![0.5, 0.2, 0.75]);
        assert!((f.std[0] - 0.5).abs() < 1e-12 && f.std[1] < 1e-7);
        assert_eq!(f.count, vec![2]);
    }

    #[test]
    fn what_is_no_picture_is_refused() {
        assert!(decode(b"not a jpeg", 640, 480).is_err());
        assert!(decode(&[], 640, 480).is_err());
        let e = encode(std::iter::empty(), (321, 240), 30, Path::new("x"), 1);
        assert!(e.unwrap_err().to_string().contains("even"));
    }
}
