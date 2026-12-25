//! The recorder: opens a dataset, takes takes, and turns the good ones into
//! episodes.
//!
//! Three threads, so that nothing slow stands in the way of anything quick:
//! the arm and the cameras drop what they have in a queue ([`crate::live`]);
//! one thread writes the queue to the take's folder ([`crate::take`]); another
//! encodes the kept takes and commits them, while the next one is recorded.

use crate::Error;
use crate::align::{Aligned, Events, Fault, Limits, SECOND, Source, Stamp, align};
use crate::drivers;
use crate::encode::{self, encode};
use crate::live::{ArmTap, Beginning, CameraTap, Health, Line, Message, QUEUE, Rates};
use crate::session::{self, Session};
use crate::take::{self, Pictures, Stage, TakeInfo, TakeWriter};
use caliper_dataset::{DatasetReader, DatasetSpec, DatasetWriter, FeatureSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The state's feature, the action's, and Caliper's own two.
const STATE: &str = "observation.state";
const ACTION: &str = "action";
/// The goal asked for, before the safety gate and the servo's rounding. Not
/// named `action.…`: LeRobot takes every such feature for one to predict.
pub const REQUESTED: &str = "caliper.requested";
/// Per row: which session and take it is from, and how old each source was.
pub const TIMING: &str = "caliper.timing";

/// How long after a take's end its last pictures may still arrive.
const LAST_WORDS: Stamp = SECOND / 2;

/// What is wrong with a source that did not speak again after the end.
const NOTHING_MORE: &str = "nothing more came from it";

/// One camera of the recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    Start(Box<TakeWriter>, Beginning),
    /// The take ends at this moment. The logger still waits for what happened
    /// before it, and then puts it in [`Shared::finished`].
    Stop {
        at: Stamp,
    },
}

struct Shared {
    takes: BTreeMap<u64, Take>,
    /// The next take's number: never one used before in this session.
    next: u64,
    health: Health,
    episodes: usize,
    /// The take being recorded, until it has been judged.
    recording: Option<u64>,
    /// It is all on disk, and waits to be judged.
    finished: Option<(PathBuf, TakeInfo)>,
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
            // (many disks take Front and front for one file)
            let same = |o: &CameraSpec| o.name.eq_ignore_ascii_case(&c.name);
            if self.cameras[..i].iter().any(same) {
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
            "take".into(),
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
    pub fn open(mut config: Config) -> Result<Self, Error> {
        config.check()?;
        let takes_dir = takes_dir(&config.root)?;
        fs::create_dir_all(&takes_dir)?;
        take::sync_dir(takes_dir.parent().unwrap_or(Path::new(".")))?;
        let guard = File::create(takes_dir.join("lock"))?;
        if guard.try_lock().is_err() {
            return Err(Error::Busy(config.root.clone()));
        }

        let sessions = session::read(&config.root)?;
        let mut found = Vec::new();
        for entry in fs::read_dir(&takes_dir)? {
            let dir = entry?.path();
            let name = dir.file_name().unwrap_or_default().to_string_lossy();
            if let Some(id) = name.strip_prefix("take-").and_then(|n| n.parse().ok()) {
                found.push((id, take::read_info(&dir), dir));
            }
        }
        // the same cameras named in another order are the same cameras
        let takes = found.iter().filter_map(|(_, info, _)| info.as_ref().ok());
        let before = sessions.last().or(takes.map(|i| &i.session).next());
        if let Some(was) = before {
            let place = |c: &CameraSpec| was.cameras.iter().position(|w| w.name == c.name);
            config.cameras.sort_by_key(place);
        }
        let session = Session::begin(&config.cameras, &config.same, &config.notes);
        session::refuse_other(&sessions, &session)?;
        let saving = |(_, info, _): &(u64, Result<TakeInfo, Error>, PathBuf)| {
            info.as_ref().is_ok_and(|i| i.stage == Stage::Saving)
        };
        let writer = open_dataset(&config, &takes_dir, found.iter().any(saving))?;
        let episodes = writer.as_ref().map_or(0, DatasetWriter::total_episodes);
        if episodes > 0 && sessions.is_empty() {
            return Err(Error::Config(format!(
                "{} does not say what it was recorded with: {} is missing",
                config.root.display(),
                session::SESSIONS_FILE
            )));
        }

        let mut takes = BTreeMap::new();
        for (id, info, dir) in found {
            if let Ok(info) = &info
                && let Some(episode) = info.episode.filter(|e| *e < episodes)
                && is_episode(&config.root, &sessions, info, id, episode)?
            {
                // killed after it was saved, before its folder was cleared
                fs::remove_dir_all(&dir)?;
                continue;
            }
            takes.insert(id, leftover(&config, &dir, info, id));
        }
        let shared = Arc::new(Mutex::new(Shared {
            next: takes
                .keys()
                .next_back()
                .map_or(1, |id| id.saturating_add(1)),
            takes,
            health: Health::default(),
            episodes,
            recording: None,
            finished: None,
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
                videos: Vec::new(),
            };
            std::thread::Builder::new()
                .name("caliper-save".into())
                .spawn(move || saver.run(&orders))?
        };
        Ok(Self {
            session,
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
        self.settle();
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
        self.settle();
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
            if !self.line.commanded() {
                let what =
                    "the arm holds no goal, so there is no action to record: enable it first";
                return Err(Error::Refused(what.into()));
            }
            let id = shared.next;
            shared.next += 1;
            shared.recording = Some(id);
            shared.takes.insert(id, blank(id, task, State::Recording));
            id
        };
        self.begin(id, task).inspect_err(|_| {
            let mut shared = lock(&self.shared);
            shared.recording = None;
            shared.takes.remove(&id);
        })?;
        Ok(id)
    }

    fn begin(&self, id: u64, task: &str) -> Result<(), Error> {
        let info = TakeInfo {
            task: task.into(),
            stage: Stage::Recording,
            session: self.session.clone(),
            fps: self.config.fps,
            joints: self.config.joints.clone(),
            limits: self.config.limits,
            start: self.line.now(),
            stop: None,
            episode: None,
            faults: vec![],
        };
        let dir = take_dir(&self.takes_dir, id);
        let writer = Box::new(TakeWriter::create(dir.clone(), info)?);
        if self.line.order(Order::Start(writer, Beginning::default())) {
            return Ok(());
        }
        // it never began
        fs::remove_dir_all(dir)?;
        Err(Error::Stuck)
    }

    /// End the take, and say what it is worth. Nothing is saved yet:
    /// [`keep`](Self::keep) or [`discard`](Self::discard) it. Takes as long as
    /// the last pictures from before this moment need to arrive.
    ///
    /// Fails if the disk has not taken it all after ten seconds; the take then
    /// ends by itself, in [`takes`](Self::takes), as soon as it has.
    pub fn stop(&self) -> Result<Take, Error> {
        let at = self.line.now();
        let id = lock(&self.shared)
            .recording
            .ok_or_else(|| Error::Refused("no take is being recorded".into()))?;
        if !self.line.order(Order::Stop { at }) {
            return Err(Error::Stuck);
        }
        let asked = Instant::now();
        while asked.elapsed() < Duration::from_secs(10) {
            self.settle();
            let shared = lock(&self.shared);
            if shared.recording != Some(id)
                && let Some(take) = shared.takes.get(&id)
            {
                return Ok(take.clone());
            }
            drop(shared);
            std::thread::sleep(Duration::from_millis(2));
        }
        Err(Error::Stuck)
    }

    /// Judge the take that has ended, if one has.
    fn settle(&self) {
        let mut shared = lock(&self.shared);
        let (Some(id), Some((dir, info))) = (shared.recording, shared.finished.take()) else {
            return;
        };
        drop(shared);
        let take = judge(&self.config, &dir, &info, id);
        let mut shared = lock(&self.shared);
        shared.recording = None;
        shared.takes.insert(id, take);
    }

    /// Make a take an episode, in the background; see its [`State`]. A bad one
    /// is refused unless `even_if_bad`; one without a single row always is.
    pub fn keep(&self, id: u64, even_if_bad: bool) -> Result<(), Error> {
        self.settle();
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
        self.settle();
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
            self.line.end();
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
    let now = (&config.joints, config.fps, &config.cameras);
    if (&info.joints, info.fps, &info.session.cameras) != now {
        let cameras = info.session.cameras.iter();
        let cameras = cameras.map(|c| format!("{} {}x{} at {}", c.name, c.width, c.height, c.fps));
        return Err(Error::Refused(format!(
            "it was recorded with other settings: {} rows a second of {}; {}",
            info.fps,
            info.joints.join(", "),
            cameras.collect::<Vec<_>>().join(", ")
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
    let start = match info.stop {
        Some(_) => info.start,
        // (it began a little later than its file says)
        None => events
            .readings
            .first()
            .map_or(info.start, |r| r.got.max(info.start)),
    };
    let sources = config.sources();
    let mut aligned = align(&events, &sources, info.fps, &info.limits, start, stop);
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
    if info.stop.is_none() {
        aligned.faults.push(Fault {
            source: "disk".into(),
            at: stop.saturating_sub(info.start) as f64 / SECOND as f64,
            what: "it was cut off: the program ended while it was being recorded".into(),
        });
    }
    // one for each source: before all what was seen to happen, for that says why
    // (switched off, a full disk), and what the times show before a mere silence
    // at the end
    let (last, mut faults): (Vec<Fault>, Vec<Fault>) = info
        .faults
        .iter()
        .cloned()
        .partition(|f| f.what == NOTHING_MORE);
    faults.append(&mut aligned.faults);
    faults.extend(last);
    let mut seen = std::collections::BTreeSet::new();
    faults.retain(|f| seen.insert(f.source.clone()));
    faults.sort_by(|a, b| a.at.total_cmp(&b.at));
    aligned.faults = faults;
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

/// Whether `episode` of the dataset is this very take: its rows say which
/// session's and which take they are.
fn is_episode(
    root: &Path,
    sessions: &[Session],
    info: &TakeInfo,
    id: u64,
    episode: usize,
) -> Result<bool, Error> {
    let Some(session) = sessions.iter().position(|s| *s == info.session) else {
        return Ok(false);
    };
    let data = DatasetReader::open(root)?.read_episode(episode)?;
    let first = data.features.get(TIMING).and_then(|t| t.first());
    Ok(first.is_some_and(|t| t.starts_with(&[session as f32, id as f32])))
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
    // when the take is to end, once everything from before that is here, and how
    // long to wait for that
    let mut stop: Option<(Stamp, Stamp)> = None;
    // per source, how far it has got
    let mut seen = vec![0; 1 + cameras.len()];
    let mut lost = line.lost();
    let mut looked = 0;
    // what is in the queue when the recorder closes is still written, but not
    // what goes on arriving
    let mut left = QUEUE;
    loop {
        let ending = line.is_ending();
        let message = events.recv_timeout(Duration::from_millis(20));
        let now = line.now();
        let mut wrote = Ok(());
        match message {
            Ok(Message::Reading(r)) => {
                seen[0] = r.got;
                if let Some(w) = &mut take {
                    wrote = w.reading(&r);
                }
            }
            Ok(Message::Goal(g)) => {
                if let Some(w) = &mut take {
                    wrote = w.goal(&g);
                }
            }
            Ok(Message::Driver(who)) => {
                if let Some(w) = &mut take {
                    wrote = w.driver(&who);
                }
            }
            Ok(Message::Released) => {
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
                seen[cam + 1] = taken;
                if let Some(w) = &mut take {
                    wrote = w.picture(cam, taken, seq, &jpeg);
                }
            }
            Ok(Message::Order(Order::Start(mut w, beginning))) => {
                wrote = w.begin(&beginning);
                lost = beginning.lost;
                take = Some(w);
                stop = None;
            }
            Ok(Message::Order(Order::Stop { at })) => {
                // (from now: if the disk stalled, the last words are still in
                // the queue behind this)
                stop = stop.or(Some((at, now + LAST_WORDS)));
            }
            Err(RecvTimeoutError::Disconnected) => left = 0,
            Err(RecvTimeoutError::Timeout) => {
                if ending {
                    left = 0;
                }
            }
        }
        if let (Err(e), Some(w)) = (wrote, &mut take) {
            let at = now.saturating_sub(w.info().start);
            w.fault(disk(at, &e));
        }
        if ending {
            left = left.saturating_sub(1);
        }
        if left == 0 {
            if let Some(mut w) = take.take() {
                let _ = w.flush();
            }
            return;
        }
        if let Some((at, until)) = stop
            && (seen.iter().all(|t| *t >= at) || now > until)
            && let Some(mut w) = take.take()
        {
            stop = None;
            spoil(&mut w, line, &mut lost, &cameras, at);
            let start = w.info().start;
            for (i, _) in seen.iter().enumerate().filter(|(_, t)| **t < at) {
                w.fault(Fault {
                    source: name(&cameras, i).into(),
                    at: at.saturating_sub(start) as f64 / SECOND as f64,
                    what: NOTHING_MORE.into(),
                });
            }
            let (dir, mut info, saved) = w.finish(at);
            if let Err(e) = saved {
                info.faults.retain(|f| f.source != "disk");
                info.faults.push(disk(at.saturating_sub(start), &e));
            }
            lock(shared).finished = Some((dir, info));
        }
        if now.saturating_sub(looked) >= SECOND / 20 {
            looked = now;
            let health = rates.health(line, &cameras, &config.limits);
            if let Some(w) = &mut take {
                spoil(w, line, &mut lost, &cameras, now);
                let at = now.saturating_sub(w.info().start);
                if let Err(e) = w.flush() {
                    w.fault(disk(at, &e));
                }
            }
            let mut shared = lock(shared);
            if let (Some(id), Some(w)) = (shared.recording, &take) {
                let start = w.info().start;
                let mut faults = w.info().faults.clone();
                for source in health.silent().filter(|_| now > start + SECOND / 5) {
                    faults.push(Fault {
                        source: source.into(),
                        at: now.saturating_sub(start) as f64 / SECOND as f64,
                        what: "it has gone silent".into(),
                    });
                }
                if let Some(t) = shared.takes.get_mut(&id) {
                    t.seconds = now.saturating_sub(start) as f64 / SECOND as f64;
                    // for the person to see at once; how bad it is in truth is
                    // judged from the times of everything, when it has ended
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

/// The name of a source: the arm, then the cameras.
fn name(cameras: &[(String, u32)], source: usize) -> &str {
    source.checked_sub(1).map_or("arm", |c| &cameras[c].0)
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
            w.fault(Fault {
                source: name(cameras, i).into(),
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
    /// The videos of the episode being saved.
    videos: Vec<PathBuf>,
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
                    // no episode points at them, and the take still has all of it
                    for video in &self.videos {
                        let _ = fs::remove_file(video);
                        let _ = fs::remove_file(encode::unfinished(video));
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
        self.videos.clear();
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
        // (before the episode is one: a kill between them leaves a line about a
        // take that is saved again, not an episode nobody drove)
        drivers::write(root, session, id, drivers::of_rows(&events, &aligned))?;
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
            self.videos.push(path.clone());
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
            let mut timing = vec![
                session as f64,
                id as f64,
                ms(row.at, r.got),
                ms(g.sent, r.got),
            ];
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
        match writer.save_episode(&info.task) {
            // it is an episode now, and on disk: its folder has done its work
            // (one that will not go is known for what it is on the next opening)
            Ok(()) => drop(fs::remove_dir_all(&dir)),
            // it is one, but `info.json` does not count it yet: the next save,
            // the closing or the next opening sees to that
            Err(caliper_dataset::Error::Unpublished(_)) => {}
            Err(e) => return Err(e.into()),
        }
        Ok(episode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::folder;
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    fn config(root: &Path) -> Config {
        Config {
            root: root.into(),
            fps: 30,
            robot_type: "arm".into(),
            joints: vec!["a".into()],
            cameras: vec![],
            same: json!({}),
            notes: json!({}),
            // (the arm here is a thread, and a busy machine may not run it for
            // a fifth of a second)
            limits: Limits {
                reading: SECOND,
                ..Limits::default()
            },
        }
    }

    /// Run `f` while an arm answers 200 times a second.
    fn with_arm(r: &Recorder, f: impl FnOnce()) {
        let on = AtomicBool::new(true);
        let arm = r.arm();
        std::thread::scope(|s| {
            s.spawn(|| {
                let t = Instant::now();
                arm.goal(t, &[1.0], &[1.0]);
                while on.load(Relaxed) {
                    let t = Instant::now();
                    arm.reading(t, t, &[0.0]);
                    std::thread::sleep(Duration::from_millis(5));
                }
            });
            let end = || !r.health().sources.is_empty() && r.health().silent().next().is_none();
            while !end() {
                std::thread::sleep(Duration::from_millis(5));
            }
            // (the arm's thread must end though `f` fails)
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            on.store(false, Relaxed);
            done.unwrap();
        });
    }

    #[test]
    fn a_take_that_ends_after_its_caller_gave_up_is_there_all_the_same() {
        let r = Recorder::open(config(&folder("gave-up").join("set"))).unwrap();
        with_arm(&r, || {
            let id = r.start("pick").unwrap();
            std::thread::sleep(Duration::from_millis(200));
            // as `stop` does, but nobody waits for it
            assert!(r.line.order(Order::Stop { at: r.line.now() }));
            let begun = Instant::now();
            while r.takes()[0].state != State::Waiting {
                assert!(begun.elapsed() < Duration::from_secs(5), "{:?}", r.takes());
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!((r.takes()[0].id, r.takes()[0].faults.len()), (id, 0));
            // and the next one can begin
            let next = r.start("pick").unwrap();
            assert_eq!((r.stop().unwrap().id, next), (next, id + 1));
            // a number is never used again, though its take is gone
            r.discard(next).unwrap();
            assert_eq!(r.start("pick").unwrap(), next + 1);
            assert!(r.takes().iter().all(|t| t.id != next));
        });
    }

    #[test]
    fn a_disk_that_stalls_as_the_take_ends_does_not_spoil_it() {
        let r = Recorder::open(config(&folder("stall").join("set"))).unwrap();
        with_arm(&r, || {
            r.start("pick").unwrap();
            std::thread::sleep(Duration::from_millis(200));
            // the logger waits here as it would for a disk, longer than the
            // sources are given for their last words
            let held = lock(&r.shared);
            std::thread::sleep(Duration::from_millis(100));
            assert!(r.line.order(Order::Stop { at: r.line.now() }));
            std::thread::sleep(Duration::from_nanos(LAST_WORDS + LAST_WORDS / 4));
            drop(held);
            let begun = Instant::now();
            while r.takes()[0].state != State::Waiting {
                assert!(begun.elapsed() < Duration::from_secs(5), "{:?}", r.takes());
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(r.takes()[0].faults, vec![]);
        });
    }

    #[test]
    fn events_that_were_lost_spoil_the_take() {
        let r = Recorder::open(config(&folder("lost").join("set"))).unwrap();
        with_arm(&r, || {
            r.start("pick").unwrap();
            let (arm, begun) = (r.arm(), Instant::now());
            while r.line.lost() == [0] {
                assert!(begun.elapsed() < Duration::from_secs(20), "never full");
                let t = Instant::now();
                arm.reading(t, t, &[0.0]);
            }
            let take = r.stop().unwrap();
            let what = &take.faults[0].what;
            assert!(what.contains("events were lost"), "{take:?}");
            // the next one lost nothing
            r.start("pick").unwrap();
            std::thread::sleep(Duration::from_millis(400));
            assert_eq!(r.stop().unwrap().faults, vec![]);
        });
    }

    #[test]
    fn closing_ends_the_logger_though_the_queue_is_full_and_fed() {
        let (line, events) = Line::new(0);
        let config = config(Path::new("nowhere"));
        let shared = Mutex::new(Shared {
            takes: BTreeMap::new(),
            next: 1,
            health: Health::default(),
            episodes: 0,
            recording: None,
            finished: None,
        });
        let arm = ArmTap(line.clone());
        let speak = || {
            let t = Instant::now();
            arm.reading(t, t, &[0.0]);
        };
        (0..QUEUE).for_each(|_| speak());
        line.end();
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            let (line, shared, config, done) = (&line, &shared, &config, &done);
            s.spawn(move || {
                log(line, &events, shared, config);
                done.store(true, Relaxed);
            });
            let begun = Instant::now();
            while !done.load(Relaxed) && begun.elapsed() < Duration::from_secs(10) {
                speak();
            }
            // (one that does not end would hang the test, not fail it)
            if !done.load(Relaxed) {
                eprintln!("the logger did not end");
                std::process::exit(1);
            }
        });
    }

    #[test]
    fn cameras_that_would_share_a_file_are_refused() {
        let mut c = config(Path::new("set"));
        for name in ["Front", "front"] {
            c.cameras.push(CameraSpec {
                name: name.into(),
                width: 160,
                height: 120,
                fps: 30,
            });
        }
        assert!(c.check().unwrap_err().to_string().contains("two cameras"));
        c.cameras.pop();
        c.check().unwrap();
    }
}
