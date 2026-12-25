//! The smallest MP4 file that holds one AV1 track at a fixed rate: what a
//! LeRobot dataset stores per camera.
//!
//! Layout: `ftyp`, `mdat` (written as the pictures come), `moov` (written at
//! the end, when their sizes are known). The clock ticks once per picture, so
//! picture `k` is at exactly `k / fps` seconds.

use std::io::{Seek, SeekFrom, Write};

/// What the track holds.
#[derive(Clone, Debug)]
pub(crate) struct Track {
    pub width: u16,
    pub height: u16,
    pub fps: u32,
    /// The encoder's `av1C` record (its configuration and sequence header).
    pub av1c: Vec<u8>,
}

pub(crate) struct Mp4<W: Write + Seek> {
    out: W,
    /// Where `mdat` begins.
    mdat: u64,
    /// Per picture: its size and whether a decoder can start at it.
    samples: Vec<(u32, bool)>,
}

/// A box: size, name, content.
fn boxed(name: &[u8; 4], content: &[&[u8]]) -> Vec<u8> {
    let size = 8 + content.iter().map(|c| c.len()).sum::<usize>();
    let mut b = Vec::with_capacity(size);
    b.extend((size as u32).to_be_bytes());
    b.extend(name);
    for c in content {
        b.extend(*c);
    }
    b
}

/// Big-endian numbers in a row.
fn be32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

/// No rotation, no scale: the identity matrix of `mvhd` and `tkhd`.
const MATRIX: [u32; 9] = [0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000];

/// The temporal unit without its delimiter, which MP4 does not store.
fn without_delimiter(unit: &[u8]) -> &[u8] {
    unit.strip_prefix(&[0x12, 0x00]).unwrap_or(unit)
}

impl<W: Write + Seek> Mp4<W> {
    pub(crate) fn new(mut out: W) -> std::io::Result<Self> {
        let ftyp = boxed(b"ftyp", &[b"isom", &be32(&[0x200]), b"isomiso6av01mp41"]);
        out.write_all(&ftyp)?;
        // its size is filled in at the end, in the 64-bit form
        out.write_all(&be32(&[1]))?;
        out.write_all(b"mdat")?;
        out.write_all(&[0; 8])?;
        Ok(Self {
            out,
            mdat: ftyp.len() as u64,
            samples: Vec::new(),
        })
    }

    /// Append one picture's temporal unit, in the order shown.
    pub(crate) fn push(&mut self, unit: &[u8], key: bool) -> std::io::Result<()> {
        let unit = without_delimiter(unit);
        self.out.write_all(unit)?;
        self.samples.push((unit.len() as u32, key));
        Ok(())
    }

    pub(crate) fn finish(mut self, track: &Track) -> std::io::Result<W> {
        let end = self.out.stream_position()?;
        self.out.seek(SeekFrom::Start(self.mdat + 8))?;
        self.out.write_all(&(end - self.mdat).to_be_bytes())?;
        self.out.seek(SeekFrom::Start(end))?;
        let moov = self.moov(track);
        self.out.write_all(&moov)?;
        Ok(self.out)
    }

    fn moov(&self, track: &Track) -> Vec<u8> {
        let n = self.samples.len() as u32;
        let (w, h) = (u32::from(track.width), u32::from(track.height));
        // one tick per picture, so a duration is a count
        let mvhd = boxed(
            b"mvhd",
            &[
                &be32(&[0, 0, 0, track.fps, n, 0x1_0000, 0x0100_0000, 0, 0]),
                &be32(&MATRIX),
                &[0; 24],
                &be32(&[2]),
            ],
        );
        let tkhd = boxed(
            b"tkhd",
            &[
                // enabled, in the movie; track 1
                &be32(&[3, 0, 0, 1, 0, n, 0, 0, 0, 0]),
                &be32(&MATRIX),
                &be32(&[w << 16, h << 16]),
            ],
        );
        // language "und"
        let mdhd = boxed(b"mdhd", &[&be32(&[0, 0, 0, track.fps, n, 0x55C4_0000])]);
        let hdlr = boxed(
            b"hdlr",
            &[&be32(&[0, 0]), b"vide", &[0; 12], b"VideoHandler\0"],
        );
        let av1c = boxed(b"av1C", &[&track.av1c]);
        // BT.601, studio range: what the pictures are converted to
        let colr = boxed(b"colr", &[b"nclx", &[0, 6, 0, 6, 0, 6, 0]]);
        let mut entry = Vec::new();
        entry.extend([0, 0, 0, 0, 0, 0, 0, 1]); // data reference 1
        entry.extend([0; 16]);
        entry.extend(track.width.to_be_bytes());
        entry.extend(track.height.to_be_bytes());
        entry.extend(be32(&[72 << 16, 72 << 16, 0])); // 72 dpi
        entry.extend([0, 1]); // one picture per sample
        entry.extend([0; 32]);
        entry.extend([0, 24, 0xFF, 0xFF]);
        let av01 = boxed(b"av01", &[&entry, &av1c, &colr]);
        let stsd = boxed(b"stsd", &[&be32(&[0, 1]), &av01]);
        let stts = boxed(b"stts", &[&be32(&[0, 1, n, 1])]);
        let keys: Vec<u32> = (1..)
            .zip(&self.samples)
            .filter(|(_, (_, key))| *key)
            .map(|(i, _)| i)
            .collect();
        let stss = boxed(b"stss", &[&be32(&[0, keys.len() as u32]), &be32(&keys)]);
        // all pictures in one chunk
        let stsc = boxed(b"stsc", &[&be32(&[0, 1, 1, n, 1])]);
        let sizes: Vec<u32> = self.samples.iter().map(|(size, _)| *size).collect();
        let stsz = boxed(b"stsz", &[&be32(&[0, 0, n]), &be32(&sizes)]);
        let first = (self.mdat + 16).to_be_bytes();
        let co64 = boxed(b"co64", &[&be32(&[0, 1]), &first]);
        let stbl = boxed(b"stbl", &[&stsd, &stts, &stss, &stsc, &stsz, &co64]);
        let vmhd = boxed(b"vmhd", &[&be32(&[1, 0, 0])]);
        let url = boxed(b"url ", &[&be32(&[1])]);
        let dref = boxed(b"dref", &[&be32(&[0, 1]), &url]);
        let dinf = boxed(b"dinf", &[&dref]);
        let minf = boxed(b"minf", &[&vmhd, &dinf, &stbl]);
        let mdia = boxed(b"mdia", &[&mdhd, &hdlr, &minf]);
        let trak = boxed(b"trak", &[&tkhd, &mdia]);
        boxed(b"moov", &[&mvhd, &trak])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// The boxes at one level: name and content.
    fn boxes(mut b: &[u8]) -> Vec<(String, &[u8])> {
        let mut out = Vec::new();
        while !b.is_empty() {
            let short = u32::from_be_bytes(b[..4].try_into().unwrap()) as usize;
            let name = String::from_utf8(b[4..8].to_vec()).unwrap();
            let (head, size) = if short == 1 {
                (
                    16,
                    u64::from_be_bytes(b[8..16].try_into().unwrap()) as usize,
                )
            } else {
                (8, short)
            };
            out.push((name, &b[head..size]));
            b = &b[size..];
        }
        out
    }

    #[test]
    fn the_boxes_add_up_and_point_at_the_pictures() {
        let mut m = Mp4::new(Cursor::new(Vec::new())).unwrap();
        // the first with a temporal delimiter, which is left out
        m.push(&[0x12, 0x00, 0xAA, 0xAB, 0xAC], true).unwrap();
        m.push(&[0xBB; 5], false).unwrap();
        m.push(&[0xCC; 2], true).unwrap();
        let track = Track {
            width: 640,
            height: 480,
            fps: 30,
            av1c: vec![0x81, 0, 0, 0],
        };
        let file = m.finish(&track).unwrap().into_inner();
        let top = boxes(&file);
        let names: Vec<&str> = top.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["ftyp", "mdat", "moov"]);
        assert_eq!(
            top[1].1,
            [0xAA, 0xAB, 0xAC, 0xBB, 0xBB, 0xBB, 0xBB, 0xBB, 0xCC, 0xCC]
        );
        let dig = |path: &[&str]| {
            let mut at = top[2].1;
            for p in path {
                at = boxes(at).into_iter().find(|(n, _)| n == p).unwrap().1;
            }
            at.to_vec()
        };
        let stbl = ["trak", "mdia", "minf", "stbl"];
        let table = |name| {
            let b = dig(&[&stbl[..], &[name]].concat());
            b.chunks(4)
                .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(table("stsz"), [0, 0, 3, 3, 5, 2]);
        assert_eq!(table("stss"), [0, 2, 1, 3]);
        assert_eq!(table("stts"), [0, 1, 3, 1]);
        let offset = u64::from_be_bytes(
            dig(&[&stbl[..], &["co64"]].concat())[8..]
                .try_into()
                .unwrap(),
        );
        assert_eq!(file[offset as usize], 0xAA);
    }
}
