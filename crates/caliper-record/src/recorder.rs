//! The recorder: opens a dataset, takes takes, and turns the good ones into
//! episodes.
//!
//! Three threads, so that nothing slow stands in the way of anything quick:
//! the arm and the cameras drop what they have in a queue ([`crate::live`]);
//! one thread writes the queue to the take's folder ([`crate::take`]); another
//! encodes the kept takes and commits them, while the next one is recorded.

use crate::Error;
use crate::align::{Aligned, Events, Fault, Goal, Limits, SECOND, Source, Stamp, align};
use crate::encode::{self, encode};
use crate::live::{ArmTap, CameraTap, Health, Line, Message, Rates};
use crate::session::{self, Session};
use crate::take::{self, Pictures, Stage, TakeInfo, TakeWriter};
use caliper_dataset::{DatasetReader, DatasetSpec, DatasetWriter, FeatureSpec};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

/// The state's feature, the action's, and Caliper's own two.
const STATE: &str = "observation.state";
const ACTION: &str = "action";
/// The goal asked for, before the safety gate and the servo's rounding. Not
/// named `action.…`: LeRobot takes every such feature for one to predict.
pub const REQUESTED: &str = "caliper.requested";
/// Per row: which session it is from, and how old each source was.
pub const TIMING: &str = "caliper.timing";

/// One camera of the recording.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraSpec {
    /// Its name in the dataset: `observation.images.<name>`.
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

/// What is recorded, and where.
#[derive(Clone, Debug)]
pub struct Config {
    /// The dataset's folder: a new one, or one this recorder made before.
    pub root: PathBuf,
    /// Rows per second.
    pub fps: u32,
    pub robot_type: String,
    /// The joints' names, in the order of the state and the action.
    pub joints: Vec<String>,
    pub cameras: Vec<CameraSpec>,
    /// What must be the same every time this dataset is continued (the arm's
    /// calibration, each camera's identity): a difference is refused, by name.
    pub same: Value,
    /// What is only written down (servo settings, versions).
    pub notes: Value,
    pub limits: Limits,
}

/// Where a take is on its way to being an episode.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", tag = "is")]
pub enum State {
    Recording,
    /// Waiting for a word: keep or discard.
    Waiting,
    /// Being encoded, or in line for it.
    Saving,
    /// Saved, as this episode.
    Saved {
        episode: usize,
    },
    /// Saving went wrong; it is still there and can be kept again.
    Failed {
        why: String,
    },
}

/// One take, as the person recording sees it.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Take {
    pub id: u64,
    pub task: String,
    pub state: State,
    pub rows: usize,
    pub seconds: f64,
    /// Why it is bad; a good one has none. The first fault of each source.
    pub faults: Vec<Fault>,
    /// Per camera: rows that show the picture of the row before once more.
    pub repeated: Vec<usize>,
    /// Per camera: pictures that never arrived.
    pub missing: Vec<u64>,
}

/// What the logging thread is told.
pub(crate) enum Order {
    Start {
        writer: Box<TakeWriter>,
        reply: SyncSender<()>,
    },
    Stop {
        at: Stamp,
        reply: SyncSender<Option<(PathBuf, TakeInfo)>>,
    },
    End,
}

struct Shared {
    takes: BTreeMap<u64, Take>,
    health: Health,
    episodes: usize,
    /// The take being recorded, and since when.
    recording: Option<(u64, Stamp)>,
}

/// See the [module docs](self).
pub struct Recorder {
    config: Config,
    /// `<dataset>.takes`.
    takes_dir: PathBuf,
    session: Session,
    line: Arc<Line>,
    shared: Arc<Mutex<Shared>>,
    /// Takes to save; dropped to end the saving thread.
    save: Option<Sender<u64>>,
    logger: Option<JoinHandle<()>>,
    saver: Option<JoinHandle<Result<(), Error>>>,
    /// Held for as long as the recorder lives.
    _lock: File,
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

/// `<dataset>.takes`, beside the dataset: what is in a dataset's own folder is
/// uploaded with it.
fn takes_dir(root: &Path) -> Result<PathBuf, Error> {
    let name = root
        .file_name()
        .ok_or_else(|| Error::Config(format!("{} is no folder name", root.display())))?;
    let mut name = name.to_os_string();
    name.push(".takes");
    Ok(root.with_file_name(name))
}

fn take_dir(takes: &Path, id: u64) -> PathBuf {
    takes.join(format!("take-{id:04}"))
}

impl Config {
    fn check(&self) -> Result<(), Error> {
        let bad = |what: String| Err(Error::Config(what));
        if self.fps == 0 || self.fps > 240 {
            return bad(format!("{} rows per second", self.fps));
        }
        if self.joints.is_empty() {
            return bad("no joints".into());
        }
        for (i, c) in self.cameras.iter().enumerate() {
            let plain = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
            if c.name.is_empty() || !c.name.chars().all(plain) {
                return bad(format!(
                    "a camera's name is part of the dataset: letters, digits, - and _ only, not {:?}",
                    c.name
                ));
            }
            if c.name == "arm" || c.name == "disk" {
                return bad(format!("a camera cannot be called {:?}", c.name));
            }
            if self.cameras[..i].iter().any(|o| o.name == c.name) {
                return bad(format!("two cameras are called {:?}", c.name));
            }
            if c.fps == 0 || c.width < 16 || c.height < 16 || c.width % 2 + c.height % 2 != 0 {
                return bad(format!(
                    "camera {}: {}x{} at {} pictures a second cannot be recorded (even sizes only)",
                    c.name, c.width, c.height, c.fps
                ));
            }
        }
        Ok(())
    }

    fn sources(&self) -> Vec<Source> {
        self.cameras
            .iter()
            .map(|c| Source {
                name: c.name.clone(),
                fps: c.fps,
            })
            .collect()
    }

    fn key(camera: &str) -> String {
        format!("observation.images.{camera}")
    }

    fn timing_names(&self) -> Vec<String> {
        let mut names = vec![
            "session".to_string(),
            "state_age_ms".into(),
            "goal_delay_ms".into(),
        ];
        names.extend(self.cameras.iter().map(|c| format!("{}_age_ms", c.name)));
        names
    }

    fn spec(&self) -> DatasetSpec {
        let joints = || Some(self.joints.clone());
        let n = self.joints.len();
        let timing = self.timing_names();
        let mut features = vec![
            FeatureSpec::vector(STATE, n, joints()),
            FeatureSpec::vector(ACTION, n, joints()),
            FeatureSpec::vector(REQUESTED, n, joints()),
            FeatureSpec::vector(TIMING, timing.len(), Some(timing)),
        ];
        features.extend(self.cameras.iter().map(|c| {
            FeatureSpec::video(
                Self::key(&c.name),
                c.height as usize,
                c.width as usize,
                3,
                encode::CODEC,
                encode::PIX_FMT,
            )
        }));
        DatasetSpec::new(self.fps, &self.robot_type, features)
    }
}

impl Recorder {
    /// Open the dataset at `config.root`: a new one, or one recorded before,
    /// to go on with. Refuses one that was recorded differently, saying what
    /// differs, and one that another recorder has open.
    ///
    /// Takes left over from last time (kept but not yet saved, never decided
    /// on, or cut off by a crash) are in [`takes`](Self::takes) again.
    pub fn open(config: Config) -> Result<Self, Error> {
        config.check()?;
        let takes_dir = takes_dir(&config.root)?;
        fs::create_dir_all(&takes_dir)?;
        let guard = File::create(takes_dir.join("lock"))?;
        if guard.try_lock().is_err() {
            return Err(Error::Busy(config.root.clone()));
        }

        session::refuse_other(&session::read(&config.root)?, &config.same)?;
        let mut found = Vec::new();
        for entry in fs::read_dir(&takes_dir)? {
            let dir = entry?.path();
            let name = dir.file_name().unwrap_or_default().to_string_lossy();
            if let Some(id) = name.strip_prefix("take-").and_then(|n| n.parse().ok()) {
                found.push((id, take::read_info(&dir), dir));
            }
        }
        let saving = |(_, info, _): &(u64, Result<TakeInfo, Error>, PathBuf)| {
            info.as_ref().is_ok_and(|i| i.stage == Stage::Saving)
        };
        let writer = open_dataset(&config, &takes_dir, found.iter().any(saving))?;
        let episodes = writer.as_ref().map_or(0, DatasetWriter::total_episodes);

        let mut takes = BTreeMap::new();
        for (id, info, dir) in found {
            if let Ok(info) = &info
                && let Some(episode) = info.episode.filter(|e| *e < episodes)
                && is_episode(&config, &dir, info, episode)
            {
                // killed after it was saved, before its folder was cleared
                fs::remove_dir_all(&dir)?;
                continue;
            }
            takes.insert(id, leftover(&config, &dir, info, id));
        }
        let shared = Arc::new(Mutex::new(Shared {
            takes,
            health: Health::default(),
            episodes,
            recording: None,
        }));

        let (line, events) = Line::new(config.cameras.len());
        let logger = {
            let (line, shared, config) = (line.clone(), shared.clone(), config.clone());
            std::thread::Builder::new()
                .name("caliper-take".into())
                .spawn(move || log(&line, &events, &shared, &config))?
        };
        let (save, orders) = channel();
        let saver = {
            let saver = Saver {
                writer,
                config: config.clone(),
                takes_dir: takes_dir.clone(),
                shared: shared.clone(),
            };
            std::thread::Builder::new()
                .name("caliper-save".into())
                .spawn(move || saver.run(&orders))?
        };
        Ok(Self {
            session: Session::begin(&config.same, &config.notes),
            config,
            takes_dir,
            line,
            shared,
            save: Some(save),
            logger: Some(logger),
            saver: Some(saver),
            _lock: guard,
        })
    }

    /// Where the arm's thread reports.
    pub fn arm(&self) -> ArmTap {
        ArmTap(self.line.clone())
    }

    /// Where a camera's thread reports; `None` if there is none of that name.
    pub fn camera(&self, name: &str) -> Option<CameraTap> {
        let cam = self.config.cameras.iter().position(|c| c.name == name)?;
        Some(CameraTap {
            line: self.line.clone(),
            cam,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// How every source is doing, renewed about 20 times a second.
    pub fn health(&self) -> Health {
        lock(&self.shared).health.clone()
    }

    /// Every take that is not yet an episode, and those saved since opening.
    pub fn takes(&self) -> Vec<Take> {
        lock(&self.shared).takes.values().cloned().collect()
    }

    /// Episodes in the dataset.
    pub fn episodes(&self) -> usize {
        lock(&self.shared).episodes
    }

    /// Begin a take of `task`. Refused while a source is silent, by its name:
    /// better now than after the demonstration.
    pub fn start(&self, task: &str) -> Result<u64, Error> {
        let task = task.trim();
        if task.is_empty() {
            return Err(Error::Refused("say what the task is first".into()));
        }
        let start = self.line.now();
        let id = {
            let mut shared = lock(&self.shared);
            if shared.recording.is_some() {
                return Err(Error::Refused("a take is being recorded already".into()));
            }
            let silent: Vec<&str> = shared.health.silent().collect();
            if shared.health.sources.is_empty() || !silent.is_empty() {
                let who = if silent.is_empty() {
                    "anything yet".into()
                } else {
                    silent.join(", ")
                };
                return Err(Error::Refused(format!("nothing is coming from {who}")));
            }
            if !shared.health.commanded {
                let what =
                    "the arm holds no goal, so there is no action to record: enable it first";
                return Err(Error::Refused(what.into()));
            }
            let id = shared.takes.keys().next_back().map_or(1, |id| id + 1);
            shared.recording = Some((id, start));
            shared.takes.insert(id, blank(id, task, State::Recording));
            id
        };
        self.begin(id, task, start).inspect_err(|_| {
            let mut shared = lock(&self.shared);
            shared.recording = None;
            shared.takes.remove(&id);
        })?;
        Ok(id)
    }

    fn begin(&self, id: u64, task: &str, start: Stamp) -> Result<(), Error> {
        let info = TakeInfo {
            task: task.into(),
            stage: Stage::Recording,
            session: self.session.clone(),
            cameras: self.config.cameras.iter().map(|c| c.name.clone()).collect(),
            start,
            stop: None,
            episode: None,
            faults: vec![],
        };
        let writer = Box::new(TakeWriter::create(take_dir(&self.takes_dir, id), info)?);
        let (reply, started) = sync_channel(1);
        if !self.line.order(Order::Start { writer, reply }) {
            return Err(Error::Stuck);
        }
        started
            .recv_timeout(Duration::from_secs(3))
            .map_err(|_| Error::Stuck)
    }

    /// End the take, and say what it is worth. Nothing is saved yet:
    /// [`keep`](Self::keep) or [`discard`](Self::discard) it.
    pub fn stop(&self) -> Result<Take, Error> {
        let Some((id, _)) = lock(&self.shared).recording else {
            return Err(Error::Refused("no take is being recorded".into()));
        };
        let (reply, stopped) = sync_channel(1);
        let at = self.line.now();
        if !self.line.order(Order::Stop { at, reply }) {
            return Err(Error::Stuck);
        }
        let (dir, info) = stopped
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| Error::Stuck)?
            .ok_or(Error::Stuck)?;
        let take = judge(&self.config, &dir, &info, id);
        let mut shared = lock(&self.shared);
        shared.recording = None;
        shared.takes.insert(id, take.clone());
        Ok(take)
    }

    /// Make a take an episode, in the background; see its [`State`]. A bad one
    /// is refused unless `even_if_bad`; one without a single row always is.
    pub fn keep(&self, id: u64, even_if_bad: bool) -> Result<(), Error> {
        let mut shared = lock(&self.shared);
        let take = decided(&mut shared, id)?;
        if take.rows == 0 {
            return Err(Error::Refused(format!(
                "take {id} has nothing in it to keep"
            )));
        }
        if let (Some(f), false) = (take.faults.first(), even_if_bad) {
            return Err(Error::Refused(format!(
                "take {id} is bad: {} at {:.1} s: {}",
                f.source, f.at, f.what
            )));
        }
        take.state = State::Saving;
        let sent = self.save.as_ref().is_some_and(|s| s.send(id).is_ok());
        if !sent {
            return Err(Error::Stuck);
        }
        Ok(())
    }

    /// Throw a take away, for good.
    pub fn discard(&self, id: u64) -> Result<(), Error> {
        let mut shared = lock(&self.shared);
        decided(&mut shared, id)?;
        fs::remove_dir_all(take_dir(&self.takes_dir, id))?;
        shared.takes.remove(&id);
        Ok(())
    }

    /// Finish: what is being saved is saved first. A take still being recorded
    /// stays behind as cut off.
    pub fn close(mut self) -> Result<(), Error> {
        self.end()
    }

    fn end(&mut self) -> Result<(), Error> {
        self.save = None;
        if let Some(logger) = self.logger.take() {
            self.line.order(Order::End);
            let _ = logger.join();
        }
        match self.saver.take().map(JoinHandle::join) {
            Some(Ok(done)) => done,
            Some(Err(_)) => Err(Error::Stuck),
            None => Ok(()),
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.end();
    }
}

/// A take that can be kept or discarded now.
fn decided(shared: &mut Shared, id: u64) -> Result<&mut Take, Error> {
    let take = shared
        .takes
        .get_mut(&id)
        .ok_or_else(|| Error::Refused(format!("there is no take {id}")))?;
    match take.state {
        State::Waiting | State::Failed { .. } => Ok(take),
        State::Recording => Err(Error::Refused("it is still being recorded".into())),
        State::Saving => Err(Error::Refused(format!("take {id} is being saved"))),
        State::Saved { episode } => Err(Error::Refused(format!(
            "take {id} is saved: it is episode {episode} now"
        ))),
    }
}

/// The rows of a take, and all that is wrong with it.
fn rows_of(config: &Config, dir: &Path, info: &TakeInfo) -> Result<(Events, Aligned), Error> {
    let cameras: Vec<&String> = config.cameras.iter().map(|c| &c.name).collect();
    if info.cameras.iter().ne(cameras.iter().copied()) {
        return Err(Error::Refused(format!(
            "it was recorded with other cameras ({})",
            info.cameras.join(", ")
        )));
    }
    let events = take::read_events(dir, info)?;
    // one that was cut off ends with the last thing it saw
    let stop = info.stop.unwrap_or_else(|| {
        let last = events.readings.last().map_or(info.start, |r| r.got);
        events
            .pictures
            .iter()
            .filter_map(|p| p.last().map(|p| p.taken))
            .fold(last, Stamp::min)
    });
    let mut aligned = align(
        &events,
        &config.sources(),
        config.fps,
        &config.limits,
        info.start,
        stop,
    );
    let n = config.joints.len();
    let sizes = events.readings.iter().map(|r| r.state.len()).chain(
        events
            .goals
            .iter()
            .flat_map(|g| [g.action.len(), g.requested.len()]),
    );
    if let Some(wrong) = sizes.into_iter().find(|len| *len != n) {
        return Err(Error::Refused(format!(
            "the arm reported {wrong} joints, the dataset has {n}"
        )));
    }
    for f in &info.faults {
        aligned.faults.retain(|a| a.source != f.source);
        aligned.faults.push(f.clone());
    }
    if info.stage == Stage::Recording {
        aligned.faults.push(Fault {
            source: "disk".into(),
            at: stop.saturating_sub(info.start) as f64 / SECOND as f64,
            what: "it was cut off: the program ended while it was being recorded".into(),
        });
    }
    aligned.faults.sort_by(|a, b| a.at.total_cmp(&b.at));
    Ok((events, aligned))
}

/// A finished take as the person sees it.
fn judge(config: &Config, dir: &Path, info: &TakeInfo, id: u64) -> Take {
    let mut take = blank(id, &info.task, State::Waiting);
    match rows_of(config, dir, info) {
        Ok((_, a)) => {
            take.rows = a.rows.len();
            take.seconds = a.rows.len() as f64 / f64::from(config.fps);
            (take.faults, take.repeated, take.missing) = (a.faults, a.repeated, a.missing);
        }
        Err(e) => take.faults.push(unreadable(&e)),
    }
    take
}

fn blank(id: u64, task: &str, state: State) -> Take {
    Take {
        id,
        task: task.into(),
        state,
        rows: 0,
        seconds: 0.0,
        faults: vec![],
        repeated: vec![],
        missing: vec![],
    }
}

fn unreadable(e: &Error) -> Fault {
    Fault {
        source: "disk".into(),
        at: 0.0,
        what: format!("it cannot be read back: {e}"),
    }
}

/// A take found in the folder on opening.
fn leftover(config: &Config, dir: &Path, info: Result<TakeInfo, Error>, id: u64) -> Take {
    match info {
        Ok(info) => judge(config, dir, &info, id),
        Err(e) => Take {
            faults: vec![unreadable(&e)],
            ..blank(id, "", State::Waiting)
        },
    }
}

/// Whether `episode` of the dataset is this very take.
fn is_episode(config: &Config, dir: &Path, info: &TakeInfo, episode: usize) -> bool {
    let same = || -> Result<bool, Error> {
        let (events, aligned) = rows_of(config, dir, info)?;
        let data = DatasetReader::open(&config.root)?.read_episode(episode)?;
        let mine = |r: &crate::align::Row| events.readings[r.reading].state.clone();
        let mine: Vec<Vec<f32>> = aligned.rows.iter().map(mine).collect();
        Ok(!mine.is_empty() && data.features.get(STATE) == Some(&mine))
    };
    same().unwrap_or(false)
}

/// The dataset to go on with, or `None`: a new one is made with its first
/// episode, so that opening a recorder and changing one's mind leaves nothing.
fn open_dataset(
    config: &Config,
    takes_dir: &Path,
    was_saving: bool,
) -> Result<Option<DatasetWriter>, Error> {
    let root = &config.root;
    if root.join("meta/info.json").is_file() {
        let mut writer = DatasetWriter::append(root, config.spec())?;
        // (what a kill left half done would shift LeRobot's frames)
        writer.set_aside_orphans()?;
        writer.set_commit_every_episode(true);
        return Ok(Some(writer));
    }
    let empty = match fs::read_dir(root) {
        Ok(mut entries) => entries.next().is_none(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(e) => return Err(e.into()),
    };
    if !empty && was_saving {
        // killed while the very first episode was saved: its take is whole, so
        // what there is of the dataset is set aside and made again
        let aside = (1..)
            .map(|n| takes_dir.join(format!("unfinished-{n}")))
            .find(|p| !p.exists())
            .unwrap_or_default();
        fs::rename(root, aside)?;
    } else if !empty {
        return Err(Error::Config(format!(
            "{} has something in it that is no dataset",
            root.display()
        )));
    }
    Ok(None)
}

/// The logging thread: the queue to the disk.
fn log(line: &Line, events: &Receiver<Message>, shared: &Mutex<Shared>, config: &Config) {
    let cameras: Vec<(String, u32)> = config
        .cameras
        .iter()
        .map(|c| (c.name.clone(), c.fps))
        .collect();
    let mut rates = Rates::new();
    let mut take: Option<Box<TakeWriter>> = None;
    // the goal the arm holds, from before the take
    let mut held: Option<Goal> = None;
    let mut lost = line.lost();
    let mut looked = 0;
    loop {
        let message = events.recv_timeout(Duration::from_millis(20));
        let now = line.now();
        let mut wrote = Ok(());
        match message {
            Ok(Message::Reading(r)) => {
                if let Some(w) = &mut take {
                    wrote = w.reading(&r);
                }
            }
            Ok(Message::Goal(g)) => {
                if let Some(w) = &mut take {
                    wrote = w.goal(&g);
                }
                held = Some(g);
            }
            Ok(Message::Released) => {
                held = None;
                if let Some(w) = &mut take {
                    w.fault(arm(w.info().start, now, "it was switched off".into()));
                }
            }
            Ok(Message::Spoiled(what)) => {
                if let Some(w) = &mut take {
                    w.fault(arm(w.info().start, now, what));
                }
            }
            Ok(Message::Picture {
                cam,
                taken,
                seq,
                jpeg,
            }) => {
                if let Some(w) = &mut take {
                    wrote = w.picture(cam, taken, seq, &jpeg);
                }
            }
            Ok(Message::Order(Order::Start { writer, reply })) => {
                let mut w = writer;
                if let Some(g) = &held {
                    wrote = w.goal(g);
                }
                lost = line.lost();
                take = Some(w);
                let _ = reply.send(());
            }
            Ok(Message::Order(Order::Stop { at, reply })) => {
                let done = take.take().map(|mut w| {
                    spoil(&mut w, line, &mut lost, &cameras, at);
                    let start = w.info().start;
                    let (dir, mut info, saved) = w.finish(at);
                    if let Err(e) = saved {
                        info.faults.retain(|f| f.source != "disk");
                        info.faults.push(disk(at.saturating_sub(start), &e));
                    }
                    (dir, info)
                });
                let _ = reply.send(done);
            }
            Ok(Message::Order(Order::End)) | Err(RecvTimeoutError::Disconnected) => {
                if let Some(mut w) = take.take() {
                    let _ = w.flush();
                }
                return;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
        if let (Err(e), Some(w)) = (wrote, &mut take) {
            let at = now.saturating_sub(w.info().start);
            w.fault(disk(at, &e));
        }
        if now.saturating_sub(looked) >= SECOND / 20 {
            looked = now;
            let mut health = rates.health(line, &cameras, &config.limits);
            health.commanded = held.is_some();
            if let Some(w) = &mut take {
                spoil(w, line, &mut lost, &cameras, now);
                let at = now.saturating_sub(w.info().start);
                if let Err(e) = w.flush() {
                    w.fault(disk(at, &e));
                }
            }
            let mut shared = lock(shared);
            if let (Some((id, start)), Some(w)) = (shared.recording, &take) {
                let mut faults = w.info().faults.clone();
                for source in health.silent().filter(|_| now > start + SECOND / 5) {
                    if !faults.iter().any(|f| f.source == source) {
                        faults.push(Fault {
                            source: source.into(),
                            at: now.saturating_sub(start) as f64 / SECOND as f64,
                            what: "it has gone silent".into(),
                        });
                    }
                }
                if let Some(t) = shared.takes.get_mut(&id) {
                    t.seconds = now.saturating_sub(start) as f64 / SECOND as f64;
                    // (a source that comes back has spoilt the take all the same)
                    for f in faults {
                        if !t.faults.iter().any(|x| x.source == f.source) {
                            t.faults.push(f);
                        }
                    }
                }
            }
            shared.health = health;
        }
    }
}

fn arm(start: Stamp, now: Stamp, what: String) -> Fault {
    Fault {
        source: "arm".into(),
        at: now.saturating_sub(start) as f64 / SECOND as f64,
        what,
    }
}

fn disk(at: Stamp, e: &std::io::Error) -> Fault {
    Fault {
        source: "disk".into(),
        at: at as f64 / SECOND as f64,
        what: format!("the take could not be written: {e}"),
    }
}

/// Events were dropped since the last look: the take is not whole.
fn spoil(
    w: &mut TakeWriter,
    line: &Line,
    lost: &mut Vec<u64>,
    cameras: &[(String, u32)],
    now: Stamp,
) {
    let new = line.lost();
    for (i, (now_lost, before)) in new.iter().zip(&*lost).enumerate() {
        if now_lost > before {
            let source = i.checked_sub(1).map_or("arm", |c| cameras[c].0.as_str());
            w.fault(Fault {
                source: source.into(),
                at: now.saturating_sub(w.info().start) as f64 / SECOND as f64,
                what: format!(
                    "{} of its events were lost: the disk did not keep up",
                    now_lost - before
                ),
            });
        }
    }
    *lost = new;
}

/// The saving thread.
struct Saver {
    /// `None` until the first episode of a new dataset.
    writer: Option<DatasetWriter>,
    config: Config,
    takes_dir: PathBuf,
    shared: Arc<Mutex<Shared>>,
}

impl Saver {
    fn run(mut self, orders: &Receiver<u64>) -> Result<(), Error> {
        while let Ok(id) = orders.recv() {
            let state = match self.save(id) {
                Ok(episode) => State::Saved { episode },
                Err(e) => {
                    if let Some(w) = &mut self.writer {
                        w.discard_buffered();
                    }
                    State::Failed { why: e.to_string() }
                }
            };
            let mut shared = lock(&self.shared);
            shared.episodes = self.episodes();
            if let Some(t) = shared.takes.get_mut(&id) {
                t.state = state;
            }
        }
        if let Some(w) = self.writer {
            w.finalize()?;
        }
        Ok(())
    }

    fn episodes(&self) -> usize {
        self.writer
            .as_ref()
            .map_or(0, DatasetWriter::total_episodes)
    }

    /// One take into the dataset. Whatever is killed on the way, the take is
    /// still whole in its folder until the episode is on disk.
    fn save(&mut self, id: u64) -> Result<usize, Error> {
        let dir = take_dir(&self.takes_dir, id);
        let mut info = take::read_info(&dir)?;
        let (events, aligned) = rows_of(&self.config, &dir, &info)?;
        let episode = self.episodes();
        info.stage = Stage::Saving;
        info.episode = Some(episode);
        take::save_info(&dir, &info)?;

        let root = &self.config.root;
        let writer = match &mut self.writer {
            Some(w) => w,
            none => {
                if root.is_dir() {
                    // (only an empty one goes)
                    fs::remove_dir(root)?;
                }
                let mut w = DatasetWriter::create(root, self.config.spec())?;
                w.set_commit_every_episode(true);
                none.insert(w)
            }
        };
        let session = session::number(root, &info.session)?;
        let threads = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(1, 6));
        for (c, camera) in self.config.cameras.iter().enumerate() {
            let key = Config::key(&camera.name);
            let (chunk, file) = writer.next_video_file(&key)?;
            let path = root.join(caliper_dataset::format_video_path(
                caliper_dataset::DEFAULT_VIDEO_PATH,
                &key,
                chunk,
                file,
            )?);
            let mut pictures = Pictures::open(&dir, &camera.name)?;
            let jpegs = aligned
                .rows
                .iter()
                .map(|row| pictures.read(&events.pictures[c][row.pictures[c]]));
            let size = (camera.width as usize, camera.height as usize);
            let stats = encode(jpegs, size, self.config.fps, &path, threads)?;
            writer.set_episode_video_stats(&key, stats)?;
            let seconds = aligned.rows.len() as f64 / f64::from(self.config.fps);
            writer.register_episode_video(&key, chunk, file, 0.0, seconds)?;
        }
        let ms = |later: Stamp, sooner: Stamp| (later as f64 - sooner as f64) / 1e6;
        let wide = |v: &[f32]| v.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>();
        for row in &aligned.rows {
            let (r, g) = (&events.readings[row.reading], &events.goals[row.goal]);
            let mut timing = vec![session as f64, ms(row.at, r.got), ms(g.sent, r.got)];
            for (c, p) in row.pictures.iter().enumerate() {
                timing.push(ms(row.at, events.pictures[c][*p].taken));
            }
            writer.add_frame(&[
                (STATE, &wide(&r.state)),
                (ACTION, &wide(&g.action)),
                (REQUESTED, &wide(&g.requested)),
                (TIMING, &timing),
            ])?;
        }
        writer.save_episode(&info.task)?;
        // it is an episode now, and on disk: its folder has done its work
        fs::remove_dir_all(&dir)?;
        Ok(episode)
    }
}
