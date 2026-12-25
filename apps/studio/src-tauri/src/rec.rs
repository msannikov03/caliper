//! Recording demonstrations: the cameras' threads, the arm's tap, and the
//! recorder they feed.
//!
//! The recorder itself ([`caliper_record`]) knows neither arms nor cameras. Here
//! each camera gets a thread that does nothing but read it (shown in the UI from
//! the moment it is picked, recorded once a dataset is open), and the connected
//! arm's session thread reports every reading and every goal that goes out,
//! whatever sent it, in LeRobot's units.

use crate::hw::HwRequest;
use crate::AppState;
use caliper::hal::backends::feetech::{ArmEvent, FeetechBackend, NormMode, SO101_MOTORS};
use caliper::hal::So101Calibration;
use caliper_camera::{Camera, CameraInfo, Format};
use caliper_dataset::{AnalyzeOptions, DatasetReader, EpisodeData, Severity};
use caliper_record::{ArmTap, CameraSpec, CameraTap, Config, Limits, Recorder, State, Take};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tauri::Manager;

/// How long a camera's thread waits for a picture before it looks whether it is
/// still wanted.
const PICTURE_WAIT: Duration = Duration::from_millis(250);

/// Between two tries to open a camera that has gone.
const REOPEN_AFTER: Duration = Duration::from_secs(1);

/// Everything the app keeps for recording.
#[derive(Default)]
pub(crate) struct Rec {
    /// The cameras being read, by id.
    feeds: Mutex<BTreeMap<String, Feed>>,
    open: Mutex<Option<Open>>,
}

/// An open dataset.
struct Open {
    /// Which opening it is: a click meant for an earlier one does nothing.
    id: u64,
    recorder: Recorder,
    /// The arm session it records.
    session_id: u64,
    /// The cameras in the dataset's order: id, and name in the dataset.
    cameras: Vec<(String, String)>,
    checked: Arc<Mutex<Checked>>,
}

/// What the dataset doctor said after the last episodes.
#[derive(Default)]
struct Checked {
    /// What was to be said when it was opened, and stays so.
    first: Option<NoteDto>,
    /// Episodes the last finished check saw.
    episodes: usize,
    running: bool,
    notes: Vec<NoteDto>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ===== cameras =====

/// What a camera's thread shares with the rest.
#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    /// Its newest picture and that picture's count since the feed began.
    picture: Mutex<(u64, Option<Arc<[u8]>>)>,
    /// When that one was taken.
    taken: Mutex<Option<Instant>>,
    error: Mutex<Option<String>>,
    /// Where its pictures go while a dataset is open.
    tap: Mutex<Option<CameraTap>>,
}

/// One camera being read.
struct Feed {
    format: Format,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Feed {
    fn start(id: &str, format: Format) -> Result<Self, String> {
        let socket = caliper_camera::socket(id);
        // the first open here, so that its error is the answer
        let camera = caliper_camera::open(id, format).map_err(|e| e.to_string())?;
        let shared = Arc::new(Shared::default());
        let (id, theirs) = (id.to_string(), shared.clone());
        let thread = std::thread::Builder::new()
            .name("caliper-camera".into())
            .spawn(move || read(&id, socket.as_deref(), format, camera, &theirs))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            format,
            shared,
            thread: Some(thread),
        })
    }
}

impl Drop for Feed {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// What a policy sees of a camera that is being read.
#[derive(Clone)]
pub(crate) struct Eye {
    pub(crate) format: Format,
    shared: Arc<Shared>,
}

impl Eye {
    /// The camera `id`, if it is being read.
    pub(crate) fn of(rec: &Rec, id: &str) -> Option<Self> {
        let feeds = lock(&rec.feeds);
        let f = feeds.get(id)?;
        Some(Self {
            format: f.format,
            shared: f.shared.clone(),
        })
    }

    /// Its newest picture, taken no longer than `old` ago; or why there is none.
    pub(crate) fn look(&self, old: Duration) -> Result<Arc<[u8]>, String> {
        if self.shared.stop.load(Relaxed) {
            return Err("it was switched off".into());
        }
        let shown = lock(&self.shared.picture);
        let taken = *lock(&self.shared.taken);
        match (&shown.1, taken.map(|t| t.elapsed())) {
            (Some(jpeg), Some(age)) if age <= old => Ok(jpeg.clone()),
            _ => Err(lock(&self.shared.error)
                .clone()
                .unwrap_or_else(|| format!("no picture for {:.1} s", old.as_secs_f64()))),
        }
    }
}

/// A camera's thread: read it, hand each picture on; if it goes, try to get it
/// back: into an open dataset only from the socket it was in, `socket`.
fn read(id: &str, socket: Option<&str>, format: Format, first: Box<dyn Camera>, shared: &Shared) {
    let mut camera = Some(first);
    while !shared.stop.load(Relaxed) {
        let Some(c) = &mut camera else {
            let again = match lock(&shared.tap).is_some() {
                true => same_socket(socket, caliper_camera::socket(id).as_deref()),
                false => Ok(()),
            };
            if let Err(why) = again {
                *lock(&shared.error) = Some(why.into());
                std::thread::sleep(REOPEN_AFTER);
                continue;
            }
            match caliper_camera::open(id, format) {
                Ok(c) => camera = Some(c),
                Err(e) => {
                    *lock(&shared.error) = Some(e.to_string());
                    std::thread::sleep(REOPEN_AFTER);
                }
            }
            continue;
        };
        match c.next(PICTURE_WAIT) {
            Ok(p) => {
                if let Some(tap) = &*lock(&shared.tap) {
                    tap.picture(p.taken, p.seq, p.jpeg.clone());
                }
                let mut shown = lock(&shared.picture);
                *shown = (shown.0 + 1, Some(p.jpeg));
                *lock(&shared.taken) = Some(p.taken);
                drop(shown);
                *lock(&shared.error) = None;
            }
            Err(e) => {
                *lock(&shared.error) = Some(e.to_string());
                if !e.can_go_on() {
                    camera = None;
                }
            }
        }
    }
}

/// A camera with this one's serial number came back, in the socket `now`: its twin has
/// that number too, and must not go on under its name.
fn same_socket(was: Option<&str>, now: Option<&str>) -> Result<(), &'static str> {
    match (was, now) {
        (Some(was), Some(now)) if was != now => Err(
            "a camera with its serial number is in another USB socket: put it back where it was, \
             or close the dataset and pick the camera again",
        ),
        _ => Ok(()),
    }
}

/// A camera that can be picked.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct CameraDto {
    id: String,
    name: String,
    formats: Vec<FormatDto>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct FormatDto {
    width: u32,
    height: u32,
    fps: u32,
}

impl From<Format> for FormatDto {
    fn from(f: Format) -> Self {
        Self {
            width: f.width,
            height: f.height,
            fps: f.fps,
        }
    }
}

impl From<FormatDto> for Format {
    fn from(f: FormatDto) -> Self {
        Self {
            width: f.width,
            height: f.height,
            fps: f.fps,
        }
    }
}

fn camera_dto(c: CameraInfo) -> CameraDto {
    CameraDto {
        id: c.id,
        name: c.name,
        formats: c.formats.into_iter().map(FormatDto::from).collect(),
    }
}

// ===== the arm =====

/// What an open dataset needs to know of the arm.
#[derive(Clone, Debug)]
pub(crate) struct ArmFacts {
    pub(crate) calibration: Value,
    pub(crate) settings: Value,
    /// The leader's calibration and settings, if one is connected.
    pub(crate) leader: Option<Value>,
}

pub(crate) fn calibration_of(b: &FeetechBackend) -> Result<Value, String> {
    calibration_json(b.calibration())
}

pub(crate) fn calibration_json(cal: &So101Calibration) -> Result<Value, String> {
    serde_json::from_str(&cal.to_calibration().to_json()).map_err(|e| e.to_string())
}

/// The arm as a dataset is told of it. Reads the servos' settings; the arm goes
/// on holding.
pub(crate) fn arm_facts(b: &mut FeetechBackend) -> Result<ArmFacts, String> {
    Ok(ArmFacts {
        calibration: calibration_of(b)?,
        settings: json!(b.read_settings().map_err(|e| e.to_string())?),
        leader: None,
    })
}

/// Tell `tap` everything the arm does, in LeRobot's units: the body in degrees,
/// the gripper 0 to 100.
pub(crate) fn watch_arm(b: &mut FeetechBackend, tap: ArmTap) {
    let cal = *b.calibration();
    let units = move |raw: &[i64; 6]| {
        cal.to_lerobot(raw, NormMode::Degrees)
            .map(|v| v.map(|x| x as f32))
    };
    b.watch(Some(Box::new(move |e| match e {
        ArmEvent::Reading { asked, got, raw } => {
            if let Ok(state) = units(&raw) {
                tap.reading(asked, got, &state);
            }
        }
        ArmEvent::Goal {
            sent,
            raw,
            requested,
        } => {
            if let (Ok(action), Ok(requested)) = (units(&raw), units(&requested)) {
                tap.goal(sent, &action, &requested);
            }
        }
        ArmEvent::NoGoal => tap.released(),
    })));
}

// ===== the dataset =====

/// One camera of a dataset to be.
#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct PickedCamera {
    pub(crate) id: String,
    /// Its name in the dataset: `observation.images.<name>`.
    pub(crate) name: String,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RecOpenReq {
    pub(crate) session_id: u64,
    pub(crate) root: PathBuf,
    pub(crate) fps: u32,
    pub(crate) cameras: Vec<PickedCamera>,
}

/// Something the dataset doctor has to say about what was recorded.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NoteDto {
    code: String,
    severity: String,
    /// The episode it is about; `None`: the dataset.
    episode: Option<i64>,
    message: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FeedDto {
    id: String,
    /// Its name in the open dataset.
    name: Option<String>,
    format: FormatDto,
    /// Pictures so far: the UI asks for the next once this has moved.
    seq: u64,
    error: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SourceDto {
    name: String,
    age_ms: Option<f64>,
    rate: f64,
    ok: bool,
}

/// The open dataset, as the UI shows it.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DatasetDto {
    pub(crate) id: u64,
    root: String,
    session_id: u64,
    fps: u32,
    episodes: usize,
    sources: Vec<SourceDto>,
    /// The arm holds a goal: without one there is no action to record.
    commanded: bool,
    takes: Vec<Take>,
    /// Episodes the last check saw, and what it found.
    checked: usize,
    notes: Vec<NoteDto>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RecStatusDto {
    cameras: Vec<FeedDto>,
    pub(crate) dataset: Option<DatasetDto>,
}

pub(crate) fn status(rec: &Rec) -> RecStatusDto {
    let open = lock(&rec.open);
    let named = |id: &str| {
        let o = open.as_ref()?;
        o.cameras.iter().find(|c| c.0 == id).map(|c| c.1.clone())
    };
    let cameras = lock(&rec.feeds)
        .iter()
        .map(|(id, f)| FeedDto {
            id: id.clone(),
            name: named(id),
            format: f.format.into(),
            seq: lock(&f.shared.picture).0,
            error: lock(&f.shared.error).clone(),
        })
        .collect();
    let dataset = open.as_ref().map(|o| {
        let health = o.recorder.health();
        let episodes = o.recorder.episodes();
        check_new_episodes(o, episodes);
        let checked = lock(&o.checked);
        DatasetDto {
            id: o.id,
            root: o.recorder.config().root.display().to_string(),
            session_id: o.session_id,
            fps: o.recorder.config().fps,
            episodes,
            commanded: health.commanded,
            sources: health
                .sources
                .into_iter()
                .map(|s| SourceDto {
                    name: s.name,
                    age_ms: s.age_ms,
                    rate: s.rate,
                    ok: s.ok,
                })
                .collect(),
            takes: o.recorder.takes(),
            checked: checked.episodes,
            notes: checked
                .first
                .iter()
                .chain(&checked.notes)
                .cloned()
                .collect(),
        }
    });
    RecStatusDto { cameras, dataset }
}

/// Run the dataset doctor over the dataset, on a thread of its own, once there
/// are episodes it has not seen.
fn check_new_episodes(o: &Open, episodes: usize) {
    let mut c = lock(&o.checked);
    if c.running || c.episodes == episodes {
        return;
    }
    c.running = true;
    let (root, shared) = (o.recorder.config().root.clone(), o.checked.clone());
    std::thread::spawn(move || {
        let notes = notes_on(&root);
        let mut c = lock(&shared);
        *c = Checked {
            first: c.first.take(),
            episodes,
            running: false,
            notes,
        };
    });
}

/// What is worth saying while there is still time to record again: every
/// warning, and each episode that stands out.
fn notes_on(root: &Path) -> Vec<NoteDto> {
    match caliper_dataset::analyze(root, AnalyzeOptions::default()) {
        Ok(report) => report
            .findings
            .iter()
            .filter(|f| f.severity != Severity::Info || f.code == "D018" || f.code == "D019")
            .map(|f| NoteDto {
                code: f.code.clone(),
                severity: format!("{:?}", f.severity).to_lowercase(),
                episode: f.episode,
                message: f.message.clone(),
            })
            .collect(),
        Err(e) => vec![NoteDto {
            code: String::new(),
            severity: "error".into(),
            episode: None,
            message: format!("the dataset could not be checked: {e}"),
        }],
    }
}

pub(crate) fn start_camera(st: &AppState, id: String, format: Format) -> Result<(), String> {
    // (held, so that no dataset opens meanwhile)
    let open = lock(&st.rec.open);
    if open.is_some() {
        return Err("the cameras are fixed while a dataset is open".into());
    }
    // the old one lets go of the camera first; neither that nor opening it,
    // which can take seconds, holds up who looks at the other cameras
    let old = lock(&st.rec.feeds).remove(&id);
    drop(old);
    let feed = Feed::start(&id, format)?;
    lock(&st.rec.feeds).insert(id, feed);
    Ok(())
}

pub(crate) fn stop_camera(st: &AppState, id: &str) -> Result<(), String> {
    let open = lock(&st.rec.open);
    if open.is_some() {
        return Err("the cameras are fixed while a dataset is open".into());
    }
    let feed = lock(&st.rec.feeds).remove(id);
    drop(feed); // (waits for its thread: started again, it finds the camera free)
    drop(open);
    Ok(())
}

/// How long a source may be silent. More patience in the tests: a machine shared with
/// others stops everything for longer than an arm may be silent, now and then.
fn limits() -> Limits {
    if cfg!(test) {
        return Limits {
            reading: 1_000_000_000,
            picture_periods: 30.0,
        };
    }
    Limits::default()
}

/// Two cameras that have each other's names, by what the ids say that the dataset was
/// last recorded with. Said, not refused: an id may be that of the socket, and then it is
/// the cables that changed places.
fn changed_places(was: &Value, now: &Value) -> Option<String> {
    let (was, now) = (was.as_object()?, now.as_object()?);
    now.iter().find_map(|(name, id)| {
        let (other, _) = was.iter().find(|(o, i)| *o != name && *i == id)?;
        (was.get(name) != Some(id)).then(|| {
            format!(
                "{name} is the camera (or the socket) that was {other} when this dataset was \
                 last recorded: look at the pictures before going on"
            )
        })
    })
}

/// Open (or go on with) a dataset for the arm session and the cameras picked.
pub(crate) fn open_dataset(st: &AppState, req: RecOpenReq) -> Result<(), String> {
    let mut slot = lock(&st.rec.open);
    if slot.is_some() {
        return Err("a dataset is open already: close it first".into());
    }
    let facts = crate::hw::arm_facts_of(st, req.session_id)?;
    // (none can come or go while `slot` is held; the lock on them is not kept,
    // or their pictures would stand still for as long as this takes)
    let feeds: BTreeMap<String, (Format, Arc<Shared>)> = lock(&st.rec.feeds)
        .iter()
        .map(|(id, f)| (id.clone(), (f.format, f.shared.clone())))
        .collect();
    let mut cameras = Vec::new();
    let mut seen = serde_json::Map::new();
    let mut ids = serde_json::Map::new();
    let known = caliper_camera::list().unwrap_or_default();
    for c in &req.cameras {
        let (format, _) = feeds
            .get(&c.id)
            .ok_or_else(|| format!("camera {} is not running", c.name))?;
        cameras.push(CameraSpec {
            name: c.name.clone(),
            width: format.width,
            height: format.height,
            fps: format.fps,
        });
        // its make and size have to stay the same; the socket it is in may
        // change, and is only written down
        let make = known.iter().find(|k| k.id == c.id).map(|k| k.name.clone());
        seen.insert(
            c.name.clone(),
            json!({"camera": make.unwrap_or_else(|| c.id.clone()), "format": format.to_string()}),
        );
        ids.insert(c.name.clone(), json!(c.id));
    }
    let mut notes = json!({"servos": facts.settings, "cameraIds": ids});
    if let Some(leader) = facts.leader {
        // only written down: another leader does not make another dataset, the
        // actions are this arm's either way
        notes["leader"] = leader;
    }
    let calibration = facts.calibration.clone();
    let before = caliper_record::session::read(Path::new(&req.root)).unwrap_or_default();
    let changed = before
        .last()
        .and_then(|s| changed_places(&s.notes["cameraIds"], &notes["cameraIds"]));
    let recorder = Recorder::open(Config {
        root: req.root,
        fps: req.fps,
        robot_type: "so101_follower".into(),
        joints: SO101_MOTORS.iter().map(|m| format!("{m}.pos")).collect(),
        cameras,
        same: json!({"calibration": facts.calibration, "cameras": seen}),
        notes,
        limits: limits(),
    })
    .map_err(|e| e.to_string())?;
    crate::hw::ask(
        st,
        Some(req.session_id),
        HwRequest::Record {
            tap: Some(crate::hw::Tap(recorder.arm(), calibration)),
        },
    )?;
    for c in &req.cameras {
        *lock(&feeds[&c.id].1.tap) = recorder.camera(&c.name);
    }
    let checked = Checked {
        // what was there before is not news
        episodes: recorder.episodes(),
        first: changed.map(|message| NoteDto {
            code: String::new(),
            severity: "error".into(),
            episode: None,
            message,
        }),
        ..Checked::default()
    };
    static OPENED: AtomicU64 = AtomicU64::new(1);
    *slot = Some(Open {
        id: OPENED.fetch_add(1, Relaxed),
        recorder,
        session_id: req.session_id,
        cameras: req.cameras.into_iter().map(|c| (c.id, c.name)).collect(),
        checked: Arc::new(Mutex::new(checked)),
    });
    Ok(())
}

/// Close the open dataset, if any: what is being saved is saved first.
pub(crate) fn close_dataset(st: &AppState) -> Result<(), String> {
    // (held to the end: closed means saved, for quitting and for the next one)
    let mut slot = lock(&st.rec.open);
    let Some(o) = slot.take() else {
        return Ok(());
    };
    for f in lock(&st.rec.feeds).values() {
        *lock(&f.shared.tap) = None;
    }
    // (the arm may be gone already)
    let _ = crate::hw::ask(st, Some(o.session_id), HwRequest::Record { tap: None });
    o.recorder.close().map_err(|e| e.to_string())
}

/// Do something with the recorder of the open dataset, if it is still `dataset`.
pub(crate) fn with<T>(
    st: &AppState,
    dataset: u64,
    f: impl FnOnce(&Recorder) -> Result<T, caliper_record::Error>,
) -> Result<T, String> {
    let slot = lock(&st.rec.open);
    let o = slot.as_ref().filter(|o| o.id == dataset);
    let o = o.ok_or("that dataset is not open any more")?;
    f(&o.recorder).map_err(|e| e.to_string())
}

/// Episode `episode` of the open dataset, if it is still `dataset`, as a plan for its
/// arm: nothing moves, and nothing is loaded.
pub(crate) fn replay(
    st: &AppState,
    dataset: u64,
    episode: usize,
) -> Result<crate::TrajectoryDto, String> {
    replay_read(st, dataset, episode, |root| read_episode(root, episode))
}

pub(crate) type Read = Result<(EpisodeData, DatasetReader), caliper_dataset::Error>;

pub(crate) fn read_episode(root: &Path, episode: usize) -> Read {
    let set = DatasetReader::open(root)?;
    Ok((set.read_episode(episode)?, set))
}

/// [`replay`], the files read by `read`.
pub(crate) fn replay_read(
    st: &AppState,
    dataset: u64,
    episode: usize,
    read: impl FnOnce(&Path) -> Read,
) -> Result<crate::TrajectoryDto, String> {
    /// (the lock on it is not kept while the files are read: the card asks how things
    /// are five times a second)
    fn ask<T>(st: &AppState, dataset: u64, f: impl FnOnce(&Open) -> T) -> Result<T, String> {
        let slot = lock(&st.rec.open);
        let o = slot.as_ref().filter(|o| o.id == dataset);
        Ok(f(o.ok_or("that dataset is not open any more")?))
    }
    let (root, session_id, same, recording) = ask(st, dataset, |o| {
        let (c, takes) = (o.recorder.config(), o.recorder.takes());
        let recording = takes.iter().any(|t| t.state == State::Recording);
        (c.root.clone(), o.session_id, c.same.clone(), recording)
    })?;
    if recording {
        return Err("a take is being recorded: end it first".into());
    }
    let model = {
        let guard = st.model.lock().map_err(|_| "state lock poisoned")?;
        guard.clone().ok_or("no robot loaded")?
    };
    let cal = crate::hw::calibration_of(st, session_id)?;
    let soft = crate::hw::soft_limits_of(st, session_id);
    let soft = soft.ok_or("the arm has no reading yet: try again")?;
    let named = |e: String| format!("episode {episode}: {e}");
    let (mut ep, set) = read(&root).map_err(|e| named(e.to_string()))?;
    let names = set.info().features.get("action").map(|f| f.names.clone());
    let rows = ep.features.remove("action").unwrap_or_default();
    let fps = set.fps();
    let q = crate::replay::poses(
        &names.unwrap_or_default(),
        &rows,
        (&cal, &same["calibration"]),
        &soft,
        fps,
    );
    let q = q.map_err(named)?;
    let task = ep.tasks.into_iter().next().unwrap_or_default();
    let plan = crate::episode_to_trajectory(&model, episode, task, q, fps);
    // closed, or another one opened, while this was read: it is not wanted any more
    ask(st, dataset, |_| plan)
}

// ===== commands =====

/// The cameras that can be picked. `virtual_too`: the made-up ones as well, for
/// trying things out with the virtual arm.
#[tauri::command]
pub async fn rec_cameras(
    virtual_too: bool,
    app: tauri::AppHandle,
) -> Result<Vec<CameraDto>, String> {
    crate::hw::blocking(app, move |_| {
        let mut all = crate::logged(
            "rec_cameras",
            caliper_camera::list().map_err(|e| e.to_string()),
        )?;
        if virtual_too {
            all.extend(caliper_camera::list_virtual().into_iter().take(2));
        }
        Ok(all.into_iter().map(camera_dto).collect())
    })
    .await
}

/// Read a camera from now on, so it can be seen (again, in another format).
#[tauri::command]
pub async fn rec_camera_start(
    id: String,
    format: FormatDto,
    app: tauri::AppHandle,
) -> Result<(), String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_camera_start", start_camera(st, id, format.into()))
    })
    .await
}

#[tauri::command]
pub async fn rec_camera_stop(id: String, app: tauri::AppHandle) -> Result<(), String> {
    crate::hw::blocking(app, move |st| stop_camera(st, &id)).await
}

/// A camera's newest picture, as a JPEG (empty: none yet). Not on the main
/// thread, which also passes a Stop on.
#[tauri::command(async)]
pub fn rec_picture(id: String, state: tauri::State<'_, AppState>) -> tauri::ipc::Response {
    let feeds = lock(&state.rec.feeds);
    let jpeg = feeds
        .get(&id)
        .and_then(|f| lock(&f.shared.picture).1.clone());
    tauri::ipc::Response::new(jpeg.map(|j| j.to_vec()).unwrap_or_default())
}

#[tauri::command]
pub async fn rec_status(app: tauri::AppHandle) -> Result<RecStatusDto, String> {
    crate::hw::blocking(app, |st| Ok(status(&st.rec))).await
}

#[tauri::command]
pub async fn rec_open(req: RecOpenReq, app: tauri::AppHandle) -> Result<(), String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_open", open_dataset(st, req))
    })
    .await
}

#[tauri::command]
pub async fn rec_close(app: tauri::AppHandle) -> Result<(), String> {
    crate::hw::blocking(app, |st| crate::logged("rec_close", close_dataset(st))).await
}

/// Begin a take; its number.
#[tauri::command]
pub async fn rec_start(dataset: u64, task: String, app: tauri::AppHandle) -> Result<u64, String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_start", with(st, dataset, |r| r.start(&task)))
    })
    .await
}

/// End the take, and say what it is worth.
#[tauri::command]
pub async fn rec_stop(dataset: u64, app: tauri::AppHandle) -> Result<Take, String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_stop", with(st, dataset, Recorder::stop))
    })
    .await
}

#[tauri::command]
pub async fn rec_keep(
    dataset: u64,
    id: u64,
    even_if_bad: bool,
    app: tauri::AppHandle,
) -> Result<(), String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_keep", with(st, dataset, |r| r.keep(id, even_if_bad)))
    })
    .await
}

#[tauri::command]
pub async fn rec_discard(dataset: u64, id: u64, app: tauri::AppHandle) -> Result<(), String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_discard", with(st, dataset, |r| r.discard(id)))
    })
    .await
}

/// An episode of the open dataset as a plan for the arm: what its servos were sent,
/// for the UI to show and load like any other plan. Moves nothing.
#[tauri::command]
pub(crate) async fn rec_replay(
    dataset: u64,
    episode: usize,
    app: tauri::AppHandle,
) -> Result<crate::TrajectoryDto, String> {
    crate::hw::blocking(app, move |st| {
        crate::logged("rec_replay", replay(st, dataset, episode))
    })
    .await
}

/// The app is closing: end what is open, so that what was kept is saved.
pub(crate) fn shut_down(app: &tauri::AppHandle) {
    let st = app.state::<AppState>();
    if let Err(e) = close_dataset(&st) {
        log::error!(target: "studio::rec", "closing the dataset: {e}");
    }
    let feeds = std::mem::take(&mut *lock(&st.rec.feeds));
    drop(feeds); // (waits for their threads, with the lock let go)
}

#[cfg(test)]
mod tests {
    use super::*;
    use caliper::hal::{calibrate_virtual, RobotBackend, VirtualArm};
    use caliper_camera::{VirtualCamera, VirtualFault};
    use std::time::Instant;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("caliper-rec-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn until(what: &str, mut done: impl FnMut() -> bool) {
        let begun = Instant::now();
        while !done() {
            assert!(begun.elapsed() < Duration::from_secs(20), "{what}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    // `action` is what the servos got, `caliper.requested` what was asked for,
    // both in degrees; an arm let go of has no action.
    #[test]
    fn a_goal_is_recorded_as_it_was_sent_and_as_it_was_asked() {
        let root = folder("units").join("set");
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let mut b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let r = Recorder::open(Config {
            root: root.clone(),
            fps: 30,
            robot_type: "so101_follower".into(),
            joints: SO101_MOTORS.iter().map(|m| format!("{m}.pos")).collect(),
            cameras: vec![],
            same: json!({}),
            notes: json!({}),
            limits: Limits {
                reading: 500_000_000,
                ..Limits::default()
            },
        })
        .unwrap();
        watch_arm(&mut b, r.arm());
        b.enable().unwrap();
        let home = b.read_state().unwrap().q;
        let turned = |deg: f64| {
            let mut q = home.clone();
            q[0] += deg.to_radians();
            q
        };
        b.command_limited(&turned(10.0), &turned(20.0)).unwrap();
        let go_on = |b: &mut FeetechBackend, times: usize| {
            for _ in 0..times {
                b.step(0.01).unwrap();
                b.read_state().unwrap();
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let run = |b: &mut FeetechBackend, r: &Recorder| {
            until("the arm to be heard", || {
                b.read_state().unwrap();
                r.health().silent().next().is_none() && r.health().commanded
            });
            r.start("turn").unwrap();
            go_on(b, 40);
        };
        run(&mut b, &r);
        // (the arm goes on being read while the take ends)
        let take = std::thread::scope(|s| {
            let end = s.spawn(|| r.stop().unwrap());
            go_on(&mut b, 40);
            end.join().unwrap()
        });
        assert_eq!(take.faults, vec![]);
        r.keep(take.id, false).unwrap();
        until("the episode", || r.episodes() == 1);

        run(&mut b, &r);
        b.release_torque().unwrap();
        b.read_state().unwrap();
        let limp = r.stop().unwrap();
        assert!(limp.faults[0].what.contains("switched off"), "{limp:?}");
        r.close().unwrap();

        let set = caliper_dataset::DatasetReader::open(&root).unwrap();
        let ep = set.read_episode(0).unwrap();
        let first = |name: &str| ep.features[name][0][0];
        let state = ep.features["observation.state"].last().unwrap()[0];
        // (a step of the servo is 0.09 degrees)
        let asked = first("caliper.requested") - first("action");
        assert!((asked - 10.0).abs() < 0.2, "{asked}");
        assert!((state - first("action")).abs() < 1.0, "{state}");

        // what the doctor has to say is told, not its small talk
        let all = caliper_dataset::analyze(&root, AnalyzeOptions::default()).unwrap();
        let loud = |s: &Severity| *s != Severity::Info;
        assert!(all.findings.iter().any(|f| loud(&f.severity)));
        let told: Vec<String> = notes_on(&root).into_iter().map(|n| n.code).collect();
        for f in &all.findings {
            let outlier = f.code == "D018" || f.code == "D019";
            let tell = loud(&f.severity) || outlier;
            assert_eq!(told.contains(&f.code), tell, "{f:?}");
        }
    }

    #[test]
    fn cameras_that_changed_places_are_said() {
        let was = json!({"front": "usb-A", "wrist": "usb-B"});
        assert_eq!(changed_places(&was, &was), None);
        // another camera for one of them is no swap; nor a dataset without ids
        assert_eq!(
            changed_places(&was, &json!({"front": "usb-A", "wrist": "usb-C"})),
            None
        );
        assert_eq!(changed_places(&Value::Null, &was), None);
        for now in [
            json!({"front": "usb-B", "wrist": "usb-A"}),
            json!({"front": "usb-B", "wrist": "usb-C"}),
        ] {
            let said = changed_places(&was, &now).unwrap();
            assert!(said.starts_with("front is the camera") && said.contains("was wrist"));
        }
    }

    #[test]
    fn a_twin_in_another_socket_does_not_go_on_for_a_camera() {
        assert!(same_socket(Some("pci-1:2"), Some("pci-1:3")).is_err());
        for (was, now) in [
            (Some("pci-1:2"), Some("pci-1:2")),
            // gone, or nobody can say (a Mac, a virtual one): opening it tells
            (Some("pci-1:2"), None),
            (None, None),
        ] {
            assert_eq!(same_socket(was, now), Ok(()));
        }
    }

    #[test]
    fn a_camera_that_was_unplugged_is_opened_again() {
        let info = caliper_camera::list_virtual().remove(0);
        let format = info.formats[0];
        let faults = [VirtualFault::DieAfter { frames: 3 }];
        let first = VirtualCamera::open(&info.id, format, &faults).unwrap();
        let shared = Arc::new(Shared::default());
        let theirs = shared.clone();
        let t = std::thread::spawn(move || read(&info.id, None, format, Box::new(first), &theirs));
        // (the first one gives three)
        until("pictures again", || lock(&shared.picture).0 > 6);
        assert_eq!(*lock(&shared.error), None);
        shared.stop.store(true, Relaxed);
        t.join().unwrap();
    }
}
