//! One take on disk, before it is an episode.
//!
//! While the arm moves, everything it does goes straight to a folder of its
//! own, beside the dataset and never in it: one line per event, and each
//! camera's pictures as they came. No decoding, no encoding, no table: there
//! is little to go wrong, little to wait for, and what was written before a
//! crash can be read after it.
//!
//! ```text
//! pick-cube.takes/          beside pick-cube/
//!   lock
//!   take-0007/
//!     take.json             what it is and how far it got ([`TakeInfo`])
//!     events.jsonl          one reading, goal or picture per line
//!     front.mjpeg           the pictures' JPEGs, back to back
//! ```

use crate::Error;
use crate::align::{Events, Fault, Goal, Limits, Picture, Reading, SECOND, Stamp};
use crate::live::Beginning;
use crate::session::Session;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// How far a take got.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Being recorded.
    Recording,
    /// Complete, waiting for a word.
    Recorded,
    /// Being made into an episode; found on opening, that was cut off.
    Saving,
}

/// `take.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakeInfo {
    pub task: String,
    pub stage: Stage,
    /// What it was recorded with.
    pub session: Session,
    pub fps: u32,
    pub joints: Vec<String>,
    /// What it is judged by, whatever the limits are when it is kept.
    pub limits: Limits,
    pub start: Stamp,
    /// Set when it is complete: one found without was cut off.
    pub stop: Option<Stamp>,
    /// The episode it is to be, once it is being saved: found on opening, it
    /// tells whether that was done.
    #[serde(default)]
    pub episode: Option<usize>,
    /// What went wrong while it was being written (a full disk, a full queue):
    /// the events cannot tell.
    #[serde(default)]
    pub faults: Vec<Fault>,
}

const INFO: &str = "take.json";
const EVENTS: &str = "events.jsonl";

/// One line of `events.jsonl`.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Line {
    Reading {
        asked: Stamp,
        got: Stamp,
        state: Vec<f32>,
    },
    Goal {
        sent: Stamp,
        action: Vec<f32>,
        requested: Vec<f32>,
    },
    Driver {
        driver: Value,
    },
    Picture {
        cam: usize,
        taken: Stamp,
        seq: u64,
        at: u64,
        len: u64,
    },
}

/// Write a small file whole or not at all: under another name, synced, then
/// renamed.
pub(crate) fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let part = path.with_extension("partial");
    let mut f = File::create(&part)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    fs::rename(&part, path)?;
    sync_dir(path.parent().unwrap_or(Path::new(".")))
}

/// Make the names in a folder last: a rename is only on disk once its folder is.
pub(crate) fn sync_dir(dir: &Path) -> std::io::Result<()> {
    if cfg!(unix) {
        // (the parent of a bare name is no name at all)
        let here = dir.as_os_str().is_empty();
        File::open(if here { Path::new(".") } else { dir })?.sync_all()?;
    }
    Ok(())
}

/// The camera's file inside a take. Names come from the user.
fn pictures_name(camera: &str) -> String {
    let safe: String = camera
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{safe}.mjpeg")
}

/// A take being written.
pub(crate) struct TakeWriter {
    dir: PathBuf,
    info: TakeInfo,
    events: BufWriter<File>,
    /// Per camera: its file and how much is in it.
    pictures: Vec<(BufWriter<File>, u64)>,
    /// Stop writing at this many bytes, as a full disk would. Tests only.
    #[cfg(test)]
    pub(crate) room: Option<u64>,
}

impl TakeWriter {
    pub(crate) fn create(dir: PathBuf, info: TakeInfo) -> Result<Self, Error> {
        fs::create_dir(&dir)?;
        write_whole(&dir.join(INFO), &serde_json::to_vec_pretty(&info)?)?;
        let events = BufWriter::new(File::create_new(dir.join(EVENTS))?);
        let pictures = info
            .session
            .cameras
            .iter()
            .map(|c| {
                let f = File::create_new(dir.join(pictures_name(&c.name)))?;
                Ok((BufWriter::with_capacity(1 << 20, f), 0))
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        sync_dir(dir.parent().unwrap_or(Path::new(".")))?;
        Ok(Self {
            dir,
            info,
            events,
            pictures,
            #[cfg(test)]
            room: None,
        })
    }

    pub(crate) fn info(&self) -> &TakeInfo {
        &self.info
    }

    /// It begins now, with the goal the arm holds.
    pub(crate) fn begin(&mut self, b: &Beginning) -> std::io::Result<()> {
        self.info.start = b.at;
        if !b.held.driver.is_null() {
            self.driver(&b.held.driver)?;
        }
        b.held.goal.as_ref().map_or(Ok(()), |g| self.goal(g))
    }

    pub(crate) fn fault(&mut self, f: Fault) {
        if !self.info.faults.iter().any(|x| x.source == f.source) {
            self.info.faults.push(f);
        }
    }

    fn line(&mut self, line: &Line) -> std::io::Result<()> {
        let mut text = serde_json::to_vec(line)?;
        text.push(b'\n');
        self.take_room(text.len())?;
        self.events.write_all(&text)
    }

    #[cfg(test)]
    fn take_room(&mut self, n: usize) -> std::io::Result<()> {
        if let Some(room) = &mut self.room {
            *room = room
                .checked_sub(n as u64)
                .ok_or(std::io::ErrorKind::StorageFull)?;
        }
        Ok(())
    }

    #[cfg(not(test))]
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    fn take_room(&mut self, _: usize) -> std::io::Result<()> {
        Ok(())
    }

    pub(crate) fn reading(&mut self, r: &Reading) -> std::io::Result<()> {
        self.line(&Line::Reading {
            asked: r.asked,
            got: r.got,
            state: r.state.clone(),
        })
    }

    pub(crate) fn goal(&mut self, g: &Goal) -> std::io::Result<()> {
        self.line(&Line::Goal {
            sent: g.sent,
            action: g.action.clone(),
            requested: g.requested.clone(),
        })
    }

    pub(crate) fn driver(&mut self, who: &Value) -> std::io::Result<()> {
        self.line(&Line::Driver {
            driver: who.clone(),
        })
    }

    pub(crate) fn picture(
        &mut self,
        cam: usize,
        taken: Stamp,
        seq: u64,
        jpeg: &[u8],
    ) -> std::io::Result<()> {
        self.take_room(jpeg.len())?;
        let (file, size) = &mut self.pictures[cam];
        file.write_all(jpeg)?;
        let at = *size;
        *size += jpeg.len() as u64;
        self.line(&Line::Picture {
            cam,
            taken,
            seq,
            at,
            len: jpeg.len() as u64,
        })
    }

    /// Hand everything to the system: what a killed program leaves behind.
    /// The pictures first, so no line speaks of one that is not there.
    pub(crate) fn flush(&mut self) -> std::io::Result<()> {
        for (f, _) in &mut self.pictures {
            f.flush()?;
        }
        self.events.flush()
    }

    /// The take is complete: on disk, and marked so.
    pub(crate) fn finish(mut self, stop: Stamp) -> (PathBuf, TakeInfo, std::io::Result<()>) {
        self.info.stop = Some(stop);
        self.info.stage = Stage::Recorded;
        let done = (|| {
            self.flush()?;
            for (f, _) in &self.pictures {
                f.get_ref().sync_all()?;
            }
            self.events.get_ref().sync_all()?;
            save_info(&self.dir, &self.info)
        })();
        (self.dir, self.info, done)
    }
}

pub(crate) fn save_info(dir: &Path, info: &TakeInfo) -> std::io::Result<()> {
    write_whole(&dir.join(INFO), &serde_json::to_vec_pretty(info)?)
}

/// `take.json` of a take folder.
pub(crate) fn read_info(dir: &Path) -> Result<TakeInfo, Error> {
    let info: TakeInfo = serde_json::from_slice(&fs::read(dir.join(INFO))?)?;
    possible(&[info.start, info.stop.unwrap_or(0)])?;
    Ok(info)
}

/// Refuse a number no take can have, before anything is calculated with it.
fn possible(numbers: &[u64]) -> Result<(), Error> {
    const YEAR: Stamp = 366 * 24 * 3600 * SECOND;
    if numbers.iter().all(|n| *n <= YEAR) {
        Ok(())
    } else {
        let what = "a time or a count in it is impossible";
        Err(serde_json::Error::io(std::io::Error::other(what)).into())
    }
}

/// What a take saw. One that was cut off gives everything up to the cut: a
/// half-written last line, and pictures past the end of their file, are left
/// out.
pub(crate) fn read_events(dir: &Path, info: &TakeInfo) -> Result<Events, Error> {
    let mut out = Events {
        pictures: vec![Vec::new(); info.session.cameras.len()],
        ..Events::default()
    };
    let sizes = info
        .session
        .cameras
        .iter()
        .map(|c| Ok(fs::metadata(dir.join(pictures_name(&c.name)))?.len()))
        .collect::<std::io::Result<Vec<u64>>>()?;
    let mut lines = BufReader::new(File::open(dir.join(EVENTS))?);
    let mut text = Vec::new();
    loop {
        text.clear();
        if lines.read_until(b'\n', &mut text)? == 0 || text.last() != Some(&b'\n') {
            return Ok(out);
        }
        match serde_json::from_slice(&text)? {
            Line::Reading { asked, got, state } => {
                possible(&[asked, got])?;
                out.readings.push(Reading { asked, got, state });
            }
            Line::Goal {
                sent,
                action,
                requested,
            } => {
                possible(&[sent])?;
                out.goals.push(Goal {
                    sent,
                    action,
                    requested,
                });
            }
            Line::Driver { driver } => out.drivers.push((out.goals.len(), driver)),
            Line::Picture {
                cam,
                taken,
                seq,
                at,
                len,
            } => {
                possible(&[taken, seq])?;
                if let Some(list) = out.pictures.get_mut(cam)
                    && at.checked_add(len).is_some_and(|end| end <= sizes[cam])
                {
                    list.push(Picture {
                        taken,
                        seq,
                        offset: at,
                        len,
                    });
                }
            }
        }
    }
}

/// Reads one camera's pictures back.
pub(crate) struct Pictures(BufReader<File>);

impl Pictures {
    pub(crate) fn open(dir: &Path, camera: &str) -> Result<Self, Error> {
        Ok(Self(BufReader::with_capacity(
            1 << 20,
            File::open(dir.join(pictures_name(camera)))?,
        )))
    }

    pub(crate) fn read(&mut self, p: &Picture) -> Result<Vec<u8>, Error> {
        let mut jpeg = vec![0; p.len as usize];
        self.0.seek(SeekFrom::Start(p.offset))?;
        self.0.read_exact(&mut jpeg)?;
        Ok(jpeg)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::recorder::CameraSpec;
    use crate::tests::folder;
    use serde_json::json;

    pub(crate) fn info() -> TakeInfo {
        let cameras = ["front", "wrist cam"].map(|name| CameraSpec {
            name: name.into(),
            width: 16,
            height: 16,
            fps: 30,
        });
        TakeInfo {
            task: "pick".into(),
            stage: Stage::Recording,
            session: Session::begin(&cameras, &json!({}), &json!({})),
            fps: 30,
            joints: vec!["a".into(), "b".into()],
            limits: Limits::default(),
            start: 5,
            stop: None,
            episode: None,
            faults: vec![],
        }
    }

    fn reading(k: u64) -> Reading {
        Reading {
            asked: k * 10,
            got: k * 10 + 2,
            // a value whose shortest decimal is long: it has to come back whole
            state: vec![0.1 + k as f32, -1.0 / 3.0],
        }
    }

    fn write(w: &mut TakeWriter, n: u64) {
        for k in 0..n {
            w.reading(&reading(k)).unwrap();
            w.goal(&Goal {
                sent: k * 10 + 3,
                action: vec![k as f32],
                requested: vec![k as f32 + 0.5],
            })
            .unwrap();
            w.picture(
                (k % 2) as usize,
                k * 10,
                k,
                &vec![k as u8; 100 + k as usize],
            )
            .unwrap();
        }
    }

    #[test]
    fn a_take_comes_back_as_it_was() {
        let dir = folder("take-back").join("take-0001");
        let mut w = TakeWriter::create(dir.clone(), info()).unwrap();
        assert_eq!(read_info(&dir).unwrap().stage, Stage::Recording);
        write(&mut w, 7);
        let (_, done, saved) = w.finish(99);
        saved.unwrap();
        assert_eq!(read_info(&dir).unwrap(), done);
        assert_eq!((done.stage, done.stop), (Stage::Recorded, Some(99)));
        let e = read_events(&dir, &done).unwrap();
        assert_eq!(e.readings, (0..7).map(reading).collect::<Vec<_>>());
        assert_eq!((e.goals.len(), e.goals[6].requested[0]), (7, 6.5));
        assert_eq!((e.pictures[0].len(), e.pictures[1].len()), (4, 3));
        let mut p = Pictures::open(&dir, "wrist cam").unwrap();
        // in any order
        for k in [2, 0, 1] {
            let want = 2 * k + 1;
            let got = p.read(&e.pictures[1][k]).unwrap();
            assert_eq!(got, vec![want as u8; 100 + want]);
        }
    }

    #[test]
    fn a_take_cut_off_anywhere_gives_all_that_came_before() {
        let dir = folder("take-cut").join("take-0001");
        let mut w = TakeWriter::create(dir.clone(), info()).unwrap();
        write(&mut w, 6);
        w.flush().unwrap();
        std::mem::forget(w); // killed: nothing is closed or marked
        let whole = fs::read(dir.join(EVENTS)).unwrap();
        let mut seen = 0;
        for cut in (0..=whole.len()).rev().step_by(7) {
            fs::write(dir.join(EVENTS), &whole[..cut]).unwrap();
            let e = read_events(&dir, &info()).unwrap();
            assert_eq!(
                e.readings[..],
                (0..e.readings.len() as u64)
                    .map(reading)
                    .collect::<Vec<_>>()[..]
            );
            seen = seen.max(e.readings.len());
        }
        assert_eq!(seen, 6);
        // the line is there, its picture only half
        fs::write(dir.join(EVENTS), &whole).unwrap();
        let front = dir.join("front.mjpeg");
        let half = fs::metadata(&front).unwrap().len() - 50;
        File::options()
            .write(true)
            .open(&front)
            .unwrap()
            .set_len(half)
            .unwrap();
        let e = read_events(&dir, &info()).unwrap();
        assert_eq!((e.pictures[0].len(), e.pictures[1].len()), (2, 3));
    }

    #[test]
    fn numbers_no_take_can_have_are_refused() {
        let dir = folder("take-numbers").join("take-0001");
        let mut w = TakeWriter::create(dir.clone(), info()).unwrap();
        write(&mut w, 2);
        w.finish(100).2.unwrap();
        let whole = fs::read_to_string(dir.join(EVENTS)).unwrap();
        let pictures = || read_events(&dir, &info()).map(|e| e.pictures[0].len());
        let before = pictures().unwrap();
        let picture = |taken: u64, at: u64, len: u64| json!({"cam": 0, "taken": taken, "seq": 9, "at": at, "len": len});
        // a picture that ends past the largest number there is
        let line = picture(5, 10, u64::MAX - 5);
        fs::write(dir.join(EVENTS), format!("{whole}{line}\n")).unwrap();
        assert_eq!(pictures().unwrap(), before);
        let line = picture(u64::MAX - 5, 0, 1);
        fs::write(dir.join(EVENTS), format!("{whole}{line}\n")).unwrap();
        let e = pictures().unwrap_err().to_string();
        assert!(e.contains("damaged"), "{e}");
        let mut late = info();
        late.stop = Some(u64::MAX);
        save_info(&dir, &late).unwrap();
        assert!(read_info(&dir).unwrap_err().to_string().contains("damaged"));
    }

    #[test]
    fn a_folder_named_without_its_parent_is_in_this_one() {
        sync_dir(Path::new("pick.takes").parent().unwrap()).unwrap();
    }

    #[test]
    fn only_the_first_fault_of_a_source_is_kept() {
        let dir = folder("take-fault").join("take-0001");
        let mut w = TakeWriter::create(dir, info()).unwrap();
        for (source, at) in [("disk", 1.0), ("disk", 2.0), ("front", 3.0)] {
            w.fault(Fault {
                source: source.into(),
                at,
                what: "full".into(),
            });
        }
        let at: Vec<f64> = w.info().faults.iter().map(|f| f.at).collect();
        assert_eq!(at, [1.0, 3.0]);
    }
}
