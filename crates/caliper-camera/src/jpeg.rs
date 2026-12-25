//! JPEG in and out: is a camera's frame whole, and how to make one from raw pixels.

use std::borrow::Cow;

use jpeg_encoder::{ColorType, Encoder, ImageBuffer, JpegColorType, SamplingFactor};

/// Fine enough that a second compression (a video codec, a dataset) starts from a clean picture.
const QUALITY: u8 = 95;

/// Checks that `bytes` hold one whole baseline JPEG of this size, and returns it without whatever
/// the camera left behind its end. Says what is wrong otherwise.
///
/// Many USB cameras send JPEGs without Huffman tables: the MJPG format allows that, because the
/// tables are always the standard ones. An image file has to carry them, so they are put in.
///
/// The compressed picture data is not decoded: damage inside it that leaves the structure whole is
/// not seen here.
pub(crate) fn whole(bytes: &[u8], width: u32, height: u32) -> Result<Cow<'_, [u8]>, String> {
    const CUT: &str = "it is cut off";
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return Err("it does not begin like a JPEG".into());
    }
    let mut at = 2;
    let (mut has_tables, mut size, mut first_scan) = (false, None, None);
    loop {
        // A marker: 0xFF, any number of them, then its code.
        let marker = at;
        if *bytes.get(at).ok_or(CUT)? != 0xFF {
            return Err(format!("it is damaged at byte {at}"));
        }
        while *bytes.get(at).ok_or(CUT)? == 0xFF {
            at += 1;
        }
        let code = bytes[at];
        at += 1;
        let damaged = || format!("it is damaged at byte {marker}");
        match code {
            0xD9 => break,
            // Codes without a meaning, and those that stand only within a scan or at the start.
            0x00..=0xBF | 0xD0..=0xD8 => return Err(damaged()),
            _ => {}
        }
        // The length counts its own two bytes. Less than that leads back to them, where no marker is.
        let length = bytes.get(at..at + 2).ok_or(CUT)?;
        let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
        let segment = bytes.get(at..at + length).ok_or(CUT)?;
        match code {
            0xC4 => has_tables = true,
            0xC0 => {
                // 8 bits per value, then three bytes for each of the picture's components.
                let &[_, _, 8, h1, h0, w1, w0, components, ..] = segment else {
                    return Err(damaged());
                };
                if components == 0 || length != 8 + 3 * usize::from(components) {
                    return Err(damaged());
                }
                size = Some((
                    u32::from(u16::from_be_bytes([w1, w0])),
                    u32::from(u16::from_be_bytes([h1, h0])),
                ));
            }
            // Other ways to compress (progressive, lossless, arithmetic). 0xC8 and 0xCC are not
            // among them, and no camera sends those.
            0xC1..=0xCF => return Err("it is not a baseline JPEG".into()),
            // Two bytes for each of the components in this scan.
            0xDA if !matches!(segment.get(2), Some(&n @ 1..=4) if length == 6 + 2 * usize::from(n)) =>
            {
                return Err(damaged());
            }
            _ => {}
        }
        at += length;
        if code == 0xDA {
            first_scan.get_or_insert(marker);
            at = end_of_scan(bytes, at).ok_or(CUT)?;
        }
    }
    let (Some((w, h)), Some(first_scan)) = (size, first_scan) else {
        return Err("it has no picture in it".into());
    };
    if (w, h) != (width, height) {
        return Err(format!("it is {w}x{h}, not {width}x{height}"));
    }
    if has_tables {
        return Ok(Cow::Borrowed(&bytes[..at]));
    }
    Ok(Cow::Owned(
        [
            &bytes[..first_scan],
            &STANDARD_TABLES,
            &bytes[first_scan..at],
        ]
        .concat(),
    ))
}

/// Where the marker after the compressed data that begins at `at` is.
fn end_of_scan(bytes: &[u8], mut at: usize) -> Option<usize> {
    loop {
        at += bytes.get(at..)?.iter().position(|&b| b == 0xFF)?;
        match bytes.get(at + 1)? {
            // A data byte 0xFF, or a restart marker: still the same scan.
            0x00 | 0xD0..=0xD7 => at += 2,
            0xFF => at += 1,
            _ => return Some(at),
        }
    }
}

/// How a camera's YCbCr is meant. JPEG has one meaning only (BT.601, full range); handing the
/// numbers on as they are would wash out or shift the colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) struct Meaning {
    /// BT.709 instead of BT.601.
    pub bt709: bool,
    /// 0 to 255 instead of 16 to 235 (chroma 16 to 240).
    pub full_range: bool,
}

/// From YUYV (two pixels in four bytes: Y Cb Y Cr), `stride` bytes per row.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn from_yuyv(
    data: &[u8],
    stride: usize,
    width: u32,
    height: u32,
    meaning: Meaning,
) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize, height as usize);
    if w % 2 != 0 || stride < w * 2 {
        return Err(format!(
            "{width}x{height} with {stride} bytes per row is not YUYV"
        ));
    }
    if least(stride, w * 2, h).is_none_or(|least| data.len() < least) {
        return Err(format!("it is cut off after {} bytes", data.len()));
    }
    let mut jpeg = Vec::with_capacity(w * h / 4);
    encoder(&mut jpeg)
        .encode_image(Yuyv {
            data,
            stride,
            width: size(width)?,
            height: size(height)?,
            to_jpeg: ToJpeg::new(meaning),
        })
        .map_err(|e| e.to_string())?;
    Ok(jpeg)
}

/// From 8-bit RGB, rows without gaps.
pub(crate) fn from_rgb(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    packed(data, width, height, ColorType::Rgb)
}

fn packed(data: &[u8], width: u32, height: u32, color: ColorType) -> Result<Vec<u8>, String> {
    let mut jpeg = Vec::with_capacity(data.len() / 8);
    encoder(&mut jpeg)
        .encode(data, size(width)?, size(height)?, color)
        .map_err(|e| e.to_string())?;
    Ok(jpeg)
}

/// From 8-bit BGRA, `stride` bytes per row. The alpha is ignored.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn from_bgra(
    data: &[u8],
    stride: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize * 4, height as usize);
    if stride < w || least(stride, w, h).is_none_or(|least| data.len() < least) {
        return Err(format!(
            "{} bytes are not enough for {width}x{height}",
            data.len()
        ));
    }
    if stride == w {
        return packed(&data[..w * h], width, height, ColorType::Bgra);
    }
    let rows: Vec<u8> = data
        .chunks(stride)
        .take(h)
        .flat_map(|row| &row[..w])
        .copied()
        .collect();
    packed(&rows, width, height, ColorType::Bgra)
}

/// How many bytes `rows` rows of `row` bytes take at least: the last may end without its gap.
fn least(stride: usize, row: usize, rows: usize) -> Option<usize> {
    stride.checked_mul(rows.checked_sub(1)?)?.checked_add(row)
}

fn encoder(to: &mut Vec<u8>) -> Encoder<&mut Vec<u8>> {
    let mut encoder = Encoder::new(to, QUALITY);
    // 4:2:2, as the cameras send it.
    encoder.set_sampling_factor(SamplingFactor::F_2_1);
    encoder
}

fn size(pixels: u32) -> Result<u16, String> {
    u16::try_from(pixels).map_err(|_| format!("{pixels} pixels are too many for a JPEG"))
}

struct Yuyv<'a> {
    data: &'a [u8],
    stride: usize,
    width: u16,
    height: u16,
    to_jpeg: ToJpeg,
}

impl ImageBuffer for Yuyv<'_> {
    fn get_jpeg_color_type(&self) -> JpegColorType {
        JpegColorType::Ycbcr
    }

    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let start = usize::from(y) * self.stride;
        let row = &self.data[start..start + usize::from(self.width) * 2];
        let [luma, blue, red, _] = buffers;
        for pair in row.as_chunks::<4>().0 {
            let (y, cb, cr) = self.to_jpeg.pair([pair[0], pair[2]], pair[1], pair[3]);
            luma.extend(y);
            blue.extend([cb, cb]);
            red.extend([cr, cr]);
        }
    }
}

/// A camera's YCbCr to JPEG's, in 16.16 fixed point.
struct ToJpeg {
    black: i32,
    luma: i32,
    /// What Cb and Cr add to each of Y, Cb and Cr.
    chroma: [[i32; 2]; 3],
}

impl ToJpeg {
    fn new(meaning: Meaning) -> Self {
        let (black, luma, chroma) = match meaning.full_range {
            true => (0, 1.0, 1.0),
            false => (16, 255.0 / 219.0, 255.0 / 224.0),
        };
        let matrix = if meaning.bt709 {
            // BT.709 to RGB, then RGB to BT.601, with the luma taken out: it passes unchanged.
            let (y_cb, y_cr) = (
                0.114 * 1.8556 - 0.587 * 0.187_324,
                0.299 * 1.5748 - 0.587 * 0.468_124,
            );
            [
                [y_cb, y_cr],
                [(1.8556 - y_cb) / 1.772, -y_cr / 1.772],
                [-y_cb / 1.402, (1.5748 - y_cr) / 1.402],
            ]
        } else {
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        };
        let fixed = |v: f64| (v * 65536.0).round() as i32;
        Self {
            black,
            luma: fixed(luma),
            chroma: matrix.map(|row| row.map(|v| fixed(v * chroma))),
        }
    }

    /// Two pixels that share their colour.
    fn pair(&self, y: [u8; 2], cb: u8, cr: u8) -> ([u8; 2], u8, u8) {
        let (cb, cr) = (i32::from(cb) - 128, i32::from(cr) - 128);
        let [to_y, to_cb, to_cr] = self.chroma.map(|[b, r]| b * cb + r * cr);
        let byte = |v: i32| ((v + (1 << 15)) >> 16).clamp(0, 255) as u8;
        (
            y.map(|y| byte((i32::from(y) - self.black) * self.luma + to_y)),
            byte(to_cb + (128 << 16)),
            byte(to_cr + (128 << 16)),
        )
    }
}

/// The tables of ITU-T T.81, K.3.3, as one DHT segment: luma DC, luma AC, chroma DC, chroma AC.
#[rustfmt::skip]
const STANDARD_TABLES: [u8; 420] = [
    0xFF, 0xC4, 0x01, 0xA2,
    0x00,
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    0x10,
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D,
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
    0x01,
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    0x11,
    0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77,
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 64;
    const H: u32 = 48;

    /// A picture with enough detail to use many Huffman codes.
    fn rgb() -> Vec<u8> {
        (0..W * H * 3).map(|i| (i * i / 7 % 251) as u8).collect()
    }

    fn decode(jpeg: &[u8]) -> Vec<u8> {
        zune_jpeg::JpegDecoder::new(std::io::Cursor::new(jpeg))
            .decode()
            .unwrap()
    }

    /// The segments (marker code, content) before the first scan, and the rest.
    fn split(jpeg: &[u8]) -> (Vec<(u8, Vec<u8>)>, Vec<u8>) {
        let (mut at, mut segments) = (2, Vec::new());
        while jpeg[at + 1] != 0xDA {
            let end = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            segments.push((jpeg[at + 1], jpeg[at + 4..end].to_vec()));
            at = end;
        }
        (segments, jpeg[at..].to_vec())
    }

    fn join(segments: &[(u8, Vec<u8>)], rest: &[u8]) -> Vec<u8> {
        let mut jpeg = vec![0xFF, 0xD8];
        for (code, content) in segments {
            jpeg.extend([0xFF, *code]);
            jpeg.extend((content.len() as u16 + 2).to_be_bytes());
            jpeg.extend(content);
        }
        jpeg.extend(rest);
        jpeg
    }

    /// As a USB camera sends it: no tables, and rubbish behind the end.
    #[test]
    fn missing_tables_are_put_in_and_rubbish_is_taken_off() {
        let full = from_rgb(&rgb(), W, H).unwrap();
        let (segments, rest) = split(&full);
        let (tables, others): (Vec<_>, Vec<_>) =
            segments.into_iter().partition(|(code, _)| *code == 0xC4);
        assert!(!tables.is_empty());
        let mut sent = join(&others, &rest);
        sent.extend([0, 0, 0, 0xFF, 0x12]);

        let repaired = whole(&sent, W, H).unwrap();
        assert_eq!(decode(&repaired), decode(&full));
        // The decoder may know the standard tables itself, so look at the bytes as well. The
        // encoder writes the same standard tables, one per segment and in its own order.
        let (segments, end) = split(&repaired);
        let ours: Vec<_> = segments.iter().filter(|(code, _)| *code == 0xC4).collect();
        assert_eq!(ours.len(), 1);
        assert_eq!(
            ours[0].1.len(),
            tables.iter().map(|(_, t)| t.len()).sum::<usize>()
        );
        for (_, table) in &tables {
            assert!(ours[0].1.windows(table.len()).any(|w| w == table));
        }
        assert_eq!(end, rest);
    }

    #[test]
    fn a_whole_frame_passes_unchanged() {
        let full = from_rgb(&rgb(), W, H).unwrap();
        assert_eq!(whole(&full, W, H).unwrap(), full);
        // Except for what is behind its end.
        assert_eq!(whole(&[&full[..], &[0, 9]].concat(), W, H).unwrap(), full);
    }

    #[test]
    fn a_frame_cut_anywhere_is_refused() {
        let full = from_rgb(&rgb(), W, H).unwrap();
        for length in 0..full.len() {
            assert!(whole(&full[..length], W, H).is_err(), "{length} bytes");
        }
    }

    #[test]
    fn the_wrong_size_and_other_kinds_of_jpeg_are_refused() {
        let full = from_rgb(&rgb(), W, H).unwrap();
        assert_eq!(
            whole(&full, 640, 480).unwrap_err(),
            "it is 64x48, not 640x480"
        );

        let mut progressive = Vec::new();
        let mut encoder = Encoder::new(&mut progressive, 90);
        encoder.set_progressive(true);
        encoder
            .encode(&rgb(), W as u16, H as u16, ColorType::Rgb)
            .unwrap();
        assert_eq!(
            whole(&progressive, W, H).unwrap_err(),
            "it is not a baseline JPEG"
        );
        assert!(whole(&[0xFF, 0xD8, 0xFF, 0xD9], W, H).is_err());
    }

    /// What no decoder would accept, though every segment is there to its end.
    #[test]
    fn damaged_headers_are_refused() {
        let full = from_rgb(&rgb(), W, H).unwrap();
        let (segments, rest) = split(&full);
        let refused = |jpeg: &[u8], what: &str| {
            let error = whole(jpeg, W, H).expect_err(what);
            assert!(
                error.starts_with("it is damaged at byte "),
                "{what}: {error}"
            );
        };

        // A segment that claims to be shorter than its own length, and codes that begin none.
        for length in [0, 1] {
            let sent = [&full[..2], &[0xFF, 0xE1, 0, length], &full[2..]].concat();
            refused(&sent, "length 0 or 1");
            let scan = [&[0xFF, 0xDA, 0, length], &rest[4..]].concat();
            refused(&join(&segments, &scan), "scan header of length 0 or 1");
        }
        for code in [0x00, 0x01, 0xD0, 0xD8] {
            // The length would lead right to the next segment.
            let sent = [&full[..2], &[0xFF, code, 0, 2], &full[2..]].concat();
            refused(&sent, &format!("code {code:#x}"));
        }

        // The frame header and the scan header, one byte shorter than what they announce.
        let mut short = segments.clone();
        let frame = short.iter_mut().find(|(code, _)| *code == 0xC0).unwrap();
        frame.1.pop();
        refused(&join(&short, &rest), "short frame header");
        for content in [
            &[][..],
            &[3],
            &[3, 1, 0, 2, 0x11, 3, 0x11, 0, 63],
            &[0, 0, 63, 0],
        ] {
            let mut scan = vec![0xFF, 0xDA, 0, content.len() as u8 + 2];
            scan.extend(content);
            // (its true header is two bytes of marker, then as long as it says)
            scan.extend(&rest[2 + usize::from(rest[3])..]);
            refused(&join(&segments, &scan), &format!("scan header {content:?}"));
        }
        // One without any components, as long as it should be.
        let mut none = segments.clone();
        let frame = none.iter_mut().find(|(code, _)| *code == 0xC0).unwrap();
        frame.1.truncate(6);
        frame.1[5] = 0;
        refused(&join(&none, &rest), "no components");
        // A frame header with 12 bits per value, and one that announces more than it has.
        for (at, value) in [(0, 12), (5, 4)] {
            let mut wrong = segments.clone();
            let frame = wrong.iter_mut().find(|(code, _)| *code == 0xC0).unwrap();
            frame.1[at] = value;
            refused(&join(&wrong, &rest), &format!("frame header byte {at}"));
        }
    }

    /// Restart markers and stuffed 0xFF bytes are inside a scan, not its end.
    #[test]
    fn a_frame_with_restart_markers_is_whole() {
        let mut jpeg = Vec::new();
        let mut encoder = Encoder::new(&mut jpeg, 100);
        encoder.set_restart_interval(2);
        encoder
            .encode(&rgb(), W as u16, H as u16, ColorType::Rgb)
            .unwrap();
        assert!(jpeg.windows(2).any(|w| w == [0xFF, 0xD0]));
        assert!(jpeg.windows(2).any(|w| w == [0xFF, 0x00]));
        assert_eq!(whole(&jpeg, W, H).unwrap(), jpeg);
    }

    /// One colour as a camera would send it under `meaning`, there and back.
    fn through(color: [f64; 3], meaning: Meaning) -> [i32; 3] {
        let (kr, kb) = if meaning.bt709 {
            (0.2126, 0.0722)
        } else {
            (0.299, 0.114)
        };
        let [r, g, b] = color;
        let y = kr * r + (1.0 - kr - kb) * g + kb * b;
        let (cb, cr) = ((b - y) / (2.0 - 2.0 * kb), (r - y) / (2.0 - 2.0 * kr));
        let (y, cb, cr) = if meaning.full_range {
            (y, cb + 128.0, cr + 128.0)
        } else {
            (
                y * 219.0 / 255.0 + 16.0,
                cb * 224.0 / 255.0 + 128.0,
                cr * 224.0 / 255.0 + 128.0,
            )
        };
        // A longer stride than the picture needs, filled with something else.
        let mut row = [y, cb, y, cr].map(|v| v.round() as u8).repeat(8);
        row.extend([7; 6]);
        let jpeg = from_yuyv(&row.repeat(16), 38, 16, 16, meaning).unwrap();
        let rgb = decode(&whole(&jpeg, 16, 16).unwrap());
        assert_eq!(rgb.len(), 16 * 16 * 3);
        std::array::from_fn(|i| {
            rgb.iter()
                .skip(i)
                .step_by(3)
                .map(|&v| i32::from(v))
                .sum::<i32>()
                / (16 * 16)
        })
    }

    #[test]
    fn colours_survive_whatever_the_camera_means_by_yuyv() {
        for bt709 in [false, true] {
            for full_range in [false, true] {
                for color in [
                    [0; 3],
                    [255; 3],
                    [128; 3],
                    [200, 40, 60],
                    [30, 180, 70],
                    [40, 60, 210],
                ] {
                    let got = through(color.map(f64::from), Meaning { bt709, full_range });
                    for (got, want) in got.iter().zip(color) {
                        assert!(
                            (got - want).abs() <= 3,
                            "{color:?} came back as {got:?}, bt709 {bt709}, full range {full_range}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bgra_rows_may_have_a_gap_between_them() {
        let bgra = |gap: usize| {
            let row = |y: usize| {
                let pixel = if y < 8 {
                    [200, 30, 60, 9]
                } else {
                    [20, 180, 90, 9]
                };
                [pixel.repeat(16), vec![7; gap]].concat()
            };
            (0..16).flat_map(row).collect::<Vec<u8>>()
        };
        let packed = from_bgra(&bgra(0), 64, 16, 16).unwrap();
        assert_eq!(from_bgra(&bgra(10), 74, 16, 16).unwrap(), packed);
        // The last row may end without its gap.
        assert_eq!(
            from_bgra(&bgra(10)[..74 * 15 + 64], 74, 16, 16).unwrap(),
            packed
        );
        assert!(from_bgra(&bgra(10)[..74 * 15 + 63], 74, 16, 16).is_err());
        // Numbers that make no sense are an error too, not a panic.
        assert!(from_bgra(&bgra(0), usize::MAX, 16, 16).is_err());
        assert!(from_bgra(&bgra(0), 64, 16, 0).is_err());
        let rgb = decode(&packed);
        for (got, want) in [
            (&rgb[..3], [60, 30, 200]),
            (&rgb[rgb.len() - 3..], [90, 180, 20]),
        ] {
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(&g, w)| (i32::from(g) - w).abs() <= 3),
                "{got:?}"
            );
        }
    }

    #[test]
    fn a_cut_off_raw_frame_is_refused() {
        let meaning = Meaning {
            bt709: false,
            full_range: false,
        };
        assert!(from_yuyv(&[128; 16 * 2 * 16], 32, 16, 16, meaning).is_ok());
        assert!(from_yuyv(&[128; 16 * 2 * 16 - 1], 32, 16, 16, meaning).is_err());
        assert!(from_yuyv(&[], 32, 16, 0, meaning).is_err());
        assert!(from_yuyv(&[128; 15 * 2 * 16], 30, 15, 16, meaning).is_err());
    }
}
