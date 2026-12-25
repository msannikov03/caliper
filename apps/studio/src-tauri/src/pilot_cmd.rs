//! A trained policy, as the app keeps it: what its checkpoint says and whether it fits, the
//! process that runs it, and giving it to the arm ([`crate::pilot`]). The process belongs to
//! the app: it stays loaded when an arm is disconnected.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use caliper::hal::backends::feetech::{NormMode, SO101_MOTORS};
use caliper::model::Model;
use caliper_policy::checkpoint::{self, Checkpoint};
use caliper_policy::data::{self, Data};
use caliper_policy::fit::{self, Arm, Camera, Severity, Units, UnitsGuess};
use caliper_policy::host::{Chunk, Host, Moment, Picture};
use caliper_policy::picture;
use caliper_policy::play::farthest;
use serde::{Deserialize, Serialize};

use crate::hw::{blocking, Driver, HwRequest};
use crate::pilot::{Brain, Look, Pilot, PolicyFeed, Preview, Terms};
use crate::rec::Eye;
use crate::{AppState, ArmRules, TrajectoryDto};

/// A big model takes minutes to load, longer the first time.
const LOAD: Duration = Duration::from_secs(15 * 60);
/// An answer that takes longer is none.
const ANSWER: Duration = Duration::from_secs(60);
/// (so that why there is none is heard before the wait for it is over)
const PREVIEW: Duration = Duration::from_secs(65);
/// A picture taken longer ago than this shows what was, not what is.
const PICTURE_OLD: Duration = Duration::from_millis(500);
/// The way to where a policy starts, in a preview: at the jog's own speed, rad/s.
const APPROACH: f64 = std::f64::consts::PI / 6.0;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
pub(crate) struct PilotState {
    /// The newest load's "do not".
    newest: Mutex<Arc<AtomicBool>>,
    /// While it is given to an arm, or taken off: one that is taken off meanwhile would
    /// stay with the arm.
    giving: Mutex<()>,
    open: Mutex<Option<Open>>,
}

struct Open {
    checkpoint: Checkpoint,
    print: String,
    _pilot: Pilot,
    feed: PolicyFeed,
    /// The arm session that has it.
    given: Option<u64>,
}

struct HostBrain(Host);

impl Brain for HostBrain {
    fn ask(&mut self, moments: &[Moment], task: &str, stop: &AtomicBool) -> Result<Chunk, String> {
        self.0
            .ask(moments, task, ANSWER, stop)
            .map_err(|e| e.to_string())
    }

    fn reset(&mut self) -> Result<(), String> {
        self.0.reset().map_err(|e| e.to_string())
    }
}

// ===== what the UI is told =====

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum UnitsDto {
    Degrees,
    Hundred,
}

impl UnitsDto {
    fn mode(self) -> NormMode {
        match self {
            Self::Degrees => NormMode::Degrees,
            Self::Hundred => NormMode::RangeM100To100,
        }
    }

    fn of(u: Units) -> Self {
        match u {
            Units::Degrees => Self::Degrees,
            Units::Hundred => Self::Hundred,
        }
    }
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct CameraDto {
    key: String,
    robot: String,
    width: u32,
    height: u32,
}

/// What a checkpoint says of itself.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct LookDto {
    dir: String,
    name: String,
    kind: String,
    chunk: usize,
    steps: usize,
    takes_task: bool,
    trained_on: Option<String>,
    train_steps: Option<u64>,
    cameras: Vec<CameraDto>,
    /// `None`: nothing in it tells.
    units: Option<UnitsDto>,
    units_sure: bool,
    /// Actions a second; `None`: neither it nor its dataset tells.
    fps: Option<f64>,
    /// Its dataset, if that is on this computer.
    dataset: Option<String>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PilotFindingDto {
    code: &'static str,
    severity: &'static str,
    message: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ReadyDto {
    device: String,
    lerobot: String,
    warm_ms: f64,
    print: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct CutDto {
    /// s into the preview.
    at: f64,
    why: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewDto {
    traj: TrajectoryDto,
    cut: Option<CutDto>,
    took: f64,
}

/// Which camera stands for one of the policy's; `None`: it goes without.
#[derive(Deserialize, Clone, Debug)]
pub struct CameraFor {
    key: String,
    id: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct CheckReq {
    dir: PathBuf,
    session_id: Option<u64>,
    units: Option<UnitsDto>,
    cameras: Vec<CameraFor>,
    /// The dataset at hand, in the Record card: it may be the one this was trained on.
    dataset: Option<PathBuf>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TermsReq {
    units: UnitsDto,
    fps: f64,
    steps: usize,
    task: String,
    floor_mm: f64,
    cameras: Vec<CameraFor>,
    dataset: Option<PathBuf>,
}

// ===== what they do =====

/// What a checkpoint is called, for people and for datasets: never where it is, which may
/// tell of its owner. `act_pick/checkpoints/last/pretrained_model` is `act_pick/last`, a
/// model in the Hub's cache its name there.
fn name_of(dir: &Path) -> String {
    let parts: Vec<_> = dir
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(n) => Some(n.to_string_lossy()),
            _ => None,
        })
        .collect();
    if let Some(hub) = parts.iter().rev().find_map(|p| p.strip_prefix("models--")) {
        return hub.replace("--", "/");
    }
    let parts = match &parts[..] {
        [rest @ .., last] if last == "pretrained_model" => rest,
        all => all,
    };
    match parts {
        [.., run, at, step] if at == "checkpoints" => format!("{run}/{step}"),
        [.., last] => last.to_string(),
        [] => "policy".into(),
    }
}

/// `c`, and the dataset it was trained on, which knows its rate.
fn with_data(mut c: Checkpoint, at_hand: Option<&Path>) -> (Checkpoint, Option<Data>) {
    let found = data::find(&c, at_hand, std::env::home_dir().as_deref());
    c.fps = c.fps.or(found.as_ref().map(|d| d.fps));
    (c, found)
}

pub(crate) fn look(dir: &Path, dataset: Option<&Path>) -> Result<LookDto, String> {
    let c = checkpoint::open(dir).map_err(|e| e.to_string())?;
    let (c, found) = with_data(c, dataset);
    let (units, units_sure) = match fit::units(&c) {
        // (Caliper records in degrees)
        _ if found.as_ref().is_some_and(|d| d.calibration.is_some()) => {
            let sure = found.as_ref().is_some_and(|d| d.same);
            (Some(UnitsDto::Degrees), sure)
        }
        UnitsGuess::Certain(u) => (Some(UnitsDto::of(u)), true),
        UnitsGuess::Likely(u) => (Some(UnitsDto::of(u)), false),
        UnitsGuess::Unknown => (None, false),
    };
    Ok(LookDto {
        dir: dir.display().to_string(),
        name: name_of(dir),
        kind: c.kind,
        chunk: c.chunk,
        steps: c.steps,
        takes_task: c.takes_task,
        trained_on: c.trained_on,
        train_steps: c.train_steps,
        cameras: c
            .cameras
            .into_iter()
            .filter(|c| !c.empty)
            .map(|c| CameraDto {
                key: c.input,
                robot: c.robot,
                width: c.width,
                height: c.height,
            })
            .collect(),
        units,
        units_sure,
        fps: c.fps,
        dataset: found.map(|d| d.name),
    })
}

/// What the camera `key` of the policy in `dir` saw first in training, as a JPEG that `python`
/// makes of its dataset's video.
pub(crate) fn then(
    dir: &Path,
    dataset: Option<&Path>,
    key: &str,
    python: &Path,
) -> Result<Vec<u8>, String> {
    let c = checkpoint::open(dir).map_err(|e| e.to_string())?;
    let key = c.dataset_key(key);
    let (_, found) = with_data(c, dataset);
    let found = found.ok_or("its dataset is not on this computer")?;
    let video = found
        .video(&key)
        .ok_or_else(|| format!("its dataset \"{}\" has no video of it", found.name))?;
    picture::first(python, &video, Duration::from_secs(60))
}

/// What speaks against `c`, or is worth knowing, at the arm of `session`, with these cameras.
fn findings(
    st: &AppState,
    c: &Checkpoint,
    session: Option<u64>,
    units: Option<UnitsDto>,
    (cameras, dataset): (&[CameraFor], Option<&Path>),
) -> Vec<PilotFindingDto> {
    let (c, data) = with_data(c.clone(), dataset);
    let c = &c;
    let arm = session.and_then(|sid| {
        let cal = crate::hw::calibration_of(st, sid).ok()?;
        let soft = crate::hw::soft_limits_of(st, sid)?;
        let counts = units.unwrap_or(UnitsDto::Degrees);
        let mode = counts.mode();
        let units = |q: Vec<f64>| Some(cal.joint_rad_to_lerobot(&q.try_into().ok()?, mode));
        let lo = units(soft.iter().map(|l| l.0).collect())?;
        let hi = units(soft.iter().map(|l| l.1).collect())?;
        let limits = lo.iter().zip(hi).map(|(&a, b)| (a.min(b), a.max(b)));
        let pictures = cameras.iter().filter_map(|m| {
            let input = c.cameras.iter().find(|i| i.input == m.key)?;
            let eye = Eye::of(&st.rec, m.id.as_deref()?)?;
            Some(Camera {
                name: input.robot.clone(),
                width: eye.format.width,
                height: eye.format.height,
                fps: eye.format.fps,
            })
        });
        Some(Arm {
            joints: SO101_MOTORS.iter().map(|m| format!("{m}.pos")).collect(),
            units: match counts {
                UnitsDto::Degrees => fit::Units::Degrees,
                UnitsDto::Hundred => fit::Units::Hundred,
            },
            limits: limits.collect(),
            now: crate::hw::measured_of(st, sid)
                .and_then(units)
                .map(|u| u.to_vec()),
            cameras: pictures.collect(),
        })
    });
    // (said by the person: no guess is asked about)
    let settled = |code: &str| code == "F009" && units.is_some();
    let anew = session.zip(data).and_then(|(sid, data)| {
        let cal = crate::hw::calibration_of(st, sid).ok()?;
        data.calibrated_anew(&crate::rec::calibration_json(&cal).ok()?)
    });
    let mut found = fit::findings(c, arm.as_ref());
    found.extend(anew);
    found.sort_by_key(|f| f.severity);
    found
        .into_iter()
        .filter(|f| !settled(f.code))
        .map(|f| PilotFindingDto {
            code: f.code,
            severity: match f.severity {
                Severity::Error => "error",
                Severity::Warning => "warning",
                Severity::Info => "info",
            },
            message: f.message,
        })
        .collect()
}

pub(crate) fn check(st: &AppState, req: &CheckReq) -> Result<Vec<PilotFindingDto>, String> {
    let c = checkpoint::open(&req.dir).map_err(|e| e.to_string())?;
    let with = (&req.cameras[..], req.dataset.as_deref());
    Ok(findings(st, &c, req.session_id, req.units, with))
}

/// Load it in the Python at `python`; what was loaded before is taken off first.
pub(crate) fn load(st: &AppState, dir: &Path, python: &Path) -> Result<ReadyDto, String> {
    let stop = Arc::new(AtomicBool::new(false));
    std::mem::replace(&mut *lock(&st.pilot.newest), stop.clone()).store(true, Ordering::Release);
    take_off(st);
    let c = checkpoint::open(dir).map_err(|e| e.to_string())?;
    // (reads all the weights: while the process loads them)
    let print = {
        let c = c.clone();
        std::thread::spawn(move || checkpoint::fingerprint(&c).map_err(|e| e.to_string()))
    };
    let (host, ready) =
        Host::start(python, &c.dir, "auto", LOAD, &stop).map_err(|e| e.to_string())?;
    let print = print
        .join()
        .map_err(|_| "its fingerprint could not be taken")??;
    let (pilot, feed) = Pilot::start(Box::new(HostBrain(host)), ready.warm_ms / 1000.0)?;
    let mut open = lock(&st.pilot.open);
    if stop.load(Ordering::Acquire) {
        drop(open);
        return Err("stopped".into());
    }
    *open = Some(Open {
        checkpoint: c,
        print: print.clone(),
        _pilot: pilot,
        feed,
        given: None,
    });
    Ok(ReadyDto {
        device: ready.device,
        lerobot: ready.lerobot,
        warm_ms: ready.warm_ms,
        print,
    })
}

/// The arm lets go of it, then its process ends.
fn take_off(st: &AppState) {
    let _giving = lock(&st.pilot.giving);
    let old = lock(&st.pilot.open).take();
    if let Some(sid) = old.as_ref().and_then(|o| o.given) {
        // (that session may be over: then it has let go already)
        let _ = crate::hw::ask(st, Some(sid), HwRequest::Policy { feed: None });
    }
    drop(old);
}

pub(crate) fn unload(st: &AppState) {
    lock(&st.pilot.newest).store(true, Ordering::Release);
    take_off(st);
}

/// How it is to be run at the arm of `session`, which gets it. What was found; refused if
/// something speaks against it.
pub(crate) fn set_terms(
    st: &AppState,
    session: u64,
    req: TermsReq,
) -> Result<Vec<PilotFindingDto>, String> {
    let model = {
        let guard = st.model.lock().map_err(|_| "state lock poisoned")?;
        guard.clone().ok_or("no robot loaded")?
    };
    let _giving = lock(&st.pilot.giving);
    // (without them it would be judged as with no arm at all)
    crate::hw::calibration_of(st, session)?;
    crate::hw::soft_limits_of(st, session).ok_or("the arm has no reading yet: try again")?;
    let (c, print, feed, given) = {
        let open = lock(&st.pilot.open);
        let o = open.as_ref().ok_or("load the policy first")?;
        let (c, print) = (o.checkpoint.clone(), o.print.clone());
        (c, print, o.feed.clone(), o.given)
    };
    let with = (&req.cameras[..], req.dataset.as_deref());
    let found = findings(st, &c, Some(session), Some(req.units), with);
    if let Some(f) = found.iter().find(|f| f.severity == "error") {
        return Err(f.message.clone());
    }
    if !(1.0..=100.0).contains(&req.fps) || !(0.0..=100.0).contains(&req.floor_mm) {
        return Err("that is no rate, or no depth".into());
    }
    let rules = ArmRules::with(&model, -req.floor_mm / 1000.0, "policy")?;
    let steps = req.steps.clamp(1, c.chunk);
    feed.set_terms(Terms {
        body: req.units.mode(),
        fps: req.fps,
        steps,
        back: c.history - 1,
        who: serde_json::json!({
            "by": "policy",
            "name": name_of(&c.dir),
            "fingerprint": print,
            "units": req.units,
            "fps": req.fps,
            "steps": steps,
        }),
        task: req.task,
        looks: looks(st, &c, &req.cameras)?,
        seen: fit::seen(&c),
        spread: fit::spread(&c),
        rules,
    })?;
    if given != Some(session) {
        let feed = Some(Driver(feed));
        crate::hw::ask(st, Some(session), HwRequest::Policy { feed })?;
        if let Some(o) = lock(&st.pilot.open).as_mut() {
            o.given = Some(session);
        }
    }
    Ok(found)
}

/// Its cameras, each under the policy's own key, in the checkpoint's order.
fn looks(st: &AppState, c: &Checkpoint, cameras: &[CameraFor]) -> Result<Vec<Look>, String> {
    let mut looks: Vec<Look> = Vec::new();
    for input in &c.cameras {
        let said = cameras.iter().find(|m| m.key == input.input);
        let Some(id) = said.and_then(|m| m.id.as_deref()) else {
            continue; // (whether it can go without is among the findings)
        };
        let (key, name) = (input.input.clone(), input.robot.clone());
        let eye = Eye::of(&st.rec, id)
            .ok_or_else(|| format!("its {name} camera is not read any more: tick it in Record"))?;
        looks.push(Box::new(move || {
            let jpeg = eye
                .look(PICTURE_OLD)
                .map_err(|why| format!("its {name} camera: {why}"))?;
            Ok(Picture {
                key: key.clone(),
                width: eye.format.width,
                height: eye.format.height,
                jpeg,
            })
        }));
    }
    Ok(looks)
}

/// What it would do now, for the see-through arm. Nothing moves.
pub(crate) fn preview(st: &AppState, session: u64) -> Result<PreviewDto, String> {
    let model = {
        let guard = st.model.lock().map_err(|_| "state lock poisoned")?;
        guard.clone().ok_or("no robot loaded")?
    };
    let (feed, given) = {
        let open = lock(&st.pilot.open);
        let o = open.as_ref().ok_or("load the policy first")?;
        (o.feed.clone(), o.given)
    };
    if given != Some(session) {
        return Err("say how it is to be run first".into());
    }
    let p = feed.preview(PREVIEW)?;
    let fps = feed.fps().ok_or("say how it is to be run first")?;
    Ok(shown(&model, p, fps))
}

/// `p` as a trajectory at `fps`, the way to its first action at the jog's speed.
fn shown(model: &Model, p: Preview, fps: f64) -> PreviewDto {
    let mut rows = p.rows;
    let (from, to) = (rows[0].clone(), rows[1].clone());
    let n = (farthest(&from, &to) / APPROACH * fps).ceil().max(1.0) as usize;
    let way = (1..n).map(|k| {
        let f = k as f64 / n as f64;
        from.iter().zip(&to).map(|(a, b)| a + (b - a) * f).collect()
    });
    rows.splice(1..1, way);
    let cut = p.cut.map(|(k, why)| {
        // the last row that is clear; none is: where it is
        let clear = if k <= 1 { 0 } else { k - 1 + n - 1 };
        let at = clear as f64 / fps;
        CutDto { at, why }
    });
    PreviewDto {
        traj: crate::rows_to_trajectory(model, "policy", rows, fps),
        cut,
        took: p.took,
    }
}

/// Pythons here that have LeRobot, where people keep them, the newest LeRobot first.
pub(crate) fn pythons(home: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(v) = std::env::var_os("VIRTUAL_ENV") {
        roots.push(PathBuf::from(v));
    }
    for repo in ["lerobot", "GitHub/lerobot", "code/lerobot", "src/lerobot"] {
        roots.extend([".venv", "venv"].map(|v| home.join(repo).join(v)));
    }
    let condas = [
        "miniforge3",
        "miniconda3",
        "mambaforge",
        "anaconda3",
        ".conda",
        "micromamba",
    ];
    for conda in condas {
        let envs = std::fs::read_dir(home.join(conda).join("envs"));
        roots.extend(envs.into_iter().flatten().flatten().map(|e| e.path()));
    }
    let mut found: Vec<_> = roots
        .into_iter()
        .filter_map(|r| Some((lerobot_in(&r)?, r.join("bin/python"))))
        .filter(|(_, p)| p.is_file())
        .collect();
    found.sort_by(|(a, _), (b, _)| b.cmp(a));
    let mut found: Vec<PathBuf> = found.into_iter().map(|(_, p)| p).collect();
    found.dedup();
    found
}

/// The version of LeRobot in the environment `root`, installed or worked on; empty if there
/// is one that does not say.
fn lerobot_in(root: &Path) -> Option<Vec<u32>> {
    let libs = std::fs::read_dir(root.join("lib")).ok()?;
    let packages = libs.flatten().map(|lib| lib.path().join("site-packages"));
    let of = |packages: PathBuf| {
        let all = std::fs::read_dir(&packages).into_iter().flatten().flatten();
        let said = all.filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_lowercase();
            let version = name.strip_prefix("lerobot-")?.strip_suffix(".dist-info")?;
            Some(version.split('.').map_while(|n| n.parse().ok()).collect())
        });
        let unsaid = packages.join("lerobot").is_dir().then(Vec::new);
        said.max().or(unsaid)
    };
    packages.filter_map(of).max()
}

// ===== commands =====

#[tauri::command]
pub async fn pilot_look(
    dir: PathBuf,
    dataset: Option<PathBuf>,
    app: tauri::AppHandle,
) -> Result<LookDto, String> {
    blocking(app, move |_| {
        crate::logged("pilot_look", look(&dir, dataset.as_deref()))
    })
    .await
}

/// What a camera saw first in training. See [`then`].
#[tauri::command]
pub async fn pilot_then(
    dir: PathBuf,
    dataset: Option<PathBuf>,
    key: String,
    python: PathBuf,
    app: tauri::AppHandle,
) -> Result<tauri::ipc::Response, String> {
    blocking(app, move |_| {
        crate::logged("pilot_then", then(&dir, dataset.as_deref(), &key, &python))
            .map(tauri::ipc::Response::new)
    })
    .await
}

#[tauri::command]
pub async fn pilot_check(
    req: CheckReq,
    app: tauri::AppHandle,
) -> Result<Vec<PilotFindingDto>, String> {
    blocking(app, move |st| crate::logged("pilot_check", check(st, &req))).await
}

#[tauri::command]
pub async fn pilot_pythons(app: tauri::AppHandle) -> Result<Vec<PathBuf>, String> {
    let home = tauri::Manager::path(&app)
        .home_dir()
        .map_err(|e| e.to_string())?;
    blocking(app, move |_| Ok(pythons(&home))).await
}

#[tauri::command]
pub async fn pilot_load(
    dir: PathBuf,
    python: PathBuf,
    app: tauri::AppHandle,
) -> Result<ReadyDto, String> {
    blocking(app, move |st| {
        crate::logged("pilot_load", load(st, &dir, &python))
    })
    .await
}

#[tauri::command]
pub async fn pilot_unload(app: tauri::AppHandle) -> Result<(), String> {
    blocking(app, |st| {
        unload(st);
        Ok(())
    })
    .await
}

#[tauri::command]
pub async fn pilot_terms(
    session_id: u64,
    terms: TermsReq,
    app: tauri::AppHandle,
) -> Result<Vec<PilotFindingDto>, String> {
    blocking(app, move |st| {
        crate::logged("pilot_terms", set_terms(st, session_id, terms))
    })
    .await
}

#[tauri::command]
pub async fn pilot_preview(session_id: u64, app: tauri::AppHandle) -> Result<PreviewDto, String> {
    blocking(app, move |st| {
        crate::logged("pilot_preview", preview(st, session_id))
    })
    .await
}

/// A press of the policy's Run, sent again every 0.1 s while it is held; as
/// [`crate::hw::hw_jog`].
#[tauri::command]
pub async fn hw_run_policy(
    session_id: u64,
    hold: u64,
    speed_deg: f64,
    app: tauri::AppHandle,
) -> Result<bool, String> {
    blocking(app, move |st| {
        let req = HwRequest::RunPolicy { hold, speed_deg };
        match crate::hw::ask(st, Some(session_id), req) {
            Ok(_) => Ok(true),
            Err(e) if e == crate::hw_link::HOLD_OVER => Ok(false),
            Err(e) => crate::logged("hw_run_policy", Err(e)),
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::tests::{so101, Collect};

    fn rows(first: f64) -> Vec<Vec<f64>> {
        // from 0, far from where the policy starts, then 0.01 rad an action
        let joint = |k: usize| if k == 0 { 0.0 } else { first + 0.01 * k as f64 };
        (0..5).map(|k| vec![joint(k); 6]).collect()
    }

    fn shows(first: f64, cut: Option<usize>) -> PreviewDto {
        let p = Preview {
            rows: rows(first),
            cut: cut.map(|k| (k, "why".into())),
            took: 0.2,
        };
        shown(&so101(), p, 30.0)
    }

    #[test]
    fn a_preview_goes_to_where_the_policy_starts_at_the_jogs_speed() {
        let p = shows(1.0, None);
        let step = p.traj.q.windows(2).map(|w| w[1][0] - w[0][0]);
        let fastest = step.fold(0.0, f64::max) * 30.0;
        assert!(fastest <= APPROACH * 1.0001, "{fastest}");
        // 1.01 rad at 30°/s: 58 rows of 1/30 s, then its three others
        assert_eq!(p.traj.q.len(), 1 + 58 + 3);
        assert!((p.traj.q[58][0] - 1.01).abs() < 1e-12);
        assert_eq!(p.traj.kind, "policy");
        assert!((p.traj.dt - 1.0 / 30.0).abs() < 1e-12);
        // already there: its rows as they are
        assert_eq!(shows(-0.005, None).traj.q, rows(-0.005));
    }

    #[test]
    fn a_previews_cut_is_at_the_last_pose_that_is_clear() {
        // its third action (row 3) is not: the second is at 59/30 s
        let at = |k| shows(1.0, Some(k)).cut.unwrap().at;
        assert!((at(3) - 59.0 / 30.0).abs() < 1e-9, "{}", at(3));
        // the way to its first is not: nothing of it is
        assert_eq!(at(1), 0.0);
        assert_eq!(at(0), 0.0);
        assert!(shows(1.0, None).cut.is_none());
    }

    /// A virtual arm under torque with two cameras read, and its session.
    fn an_arm() -> (AppState, Collect, u64, Vec<String>) {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let out = Collect::default();
        let connect = serde_json::json!({ "port": crate::hw::VIRTUAL });
        let connect = serde_json::from_value(connect).unwrap();
        let sid = crate::hw::connect_on(&state, connect, out.clone())
            .unwrap()
            .session_id
            .unwrap();
        out.until("a first state", |s| s.q.is_some());
        crate::hw::ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
        out.until("torque", |s| s.enabled);
        let cameras = caliper_camera::list_virtual();
        let ids: Vec<_> = cameras.into_iter().take(2).map(|c| c.id).collect();
        for id in &ids {
            let format = caliper_camera::Format {
                width: 640,
                height: 480,
                fps: 30,
            };
            crate::rec::start_camera(&state, id.clone(), format).unwrap();
        }
        (state, out, sid, ids)
    }

    /// Say each of `policy`'s cameras is one of `ids`, in their order.
    fn cameras(policy: &LookDto, ids: &[String]) -> Vec<CameraFor> {
        let one = |(c, id): (&CameraDto, &String)| CameraFor {
            key: c.key.clone(),
            id: Some(id.clone()),
        };
        policy.cameras.iter().zip(ids).map(one).collect()
    }

    fn terms(policy: &LookDto, ids: &[String]) -> TermsReq {
        TermsReq {
            units: UnitsDto::Degrees,
            fps: 30.0,
            steps: policy.steps,
            task: "pick".into(),
            floor_mm: 10.0,
            cameras: cameras(policy, ids),
            dataset: None,
        }
    }

    /// Hold Run for `secs`, and how many holds that took: on a busy machine a press or a
    /// picture can come too late, which ends the hold. Any other end is a failure.
    fn run(state: &AppState, out: &Collect, sid: u64, secs: f64) -> u64 {
        for hold in 1..=10 {
            let begun = std::time::Instant::now();
            loop {
                if begun.elapsed().as_secs_f64() > secs {
                    return hold;
                }
                let speed_deg = 60.0;
                let req = HwRequest::RunPolicy { hold, speed_deg };
                if let Err(e) = crate::hw::ask(state, Some(sid), req) {
                    if e.contains("is not read yet: try again") {
                        break;
                    }
                    assert_eq!(e, crate::hw_link::HOLD_OVER);
                    let s = out.until("why it ended", |s| {
                        s.policy.as_ref().is_some_and(|p| p.ended.is_some())
                    });
                    let ended = s.policy.unwrap().ended.unwrap();
                    let late = ["stopped pressing Run", "no picture for"];
                    assert!(late.iter().any(|l| ended.contains(l)), "{ended}");
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        panic!("no hold lasted");
    }

    /// Speaks the wire of the real host without LeRobot: 30 actions from where the arm is, its
    /// pan at 20 of its degrees a second.
    #[cfg(unix)]
    const STAND_IN: &str = r#"
import json, sys
def say(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
say({"type":"ready","kind":"act","device":"cpu","chunk":30,"steps":30,"lerobot":"0.7.1","warmMs":5})
while line := sys.stdin.buffer.readline():
    m = json.loads(line)
    if m["type"] == "stop": break
    if m["type"] == "reset": continue
    for i in m["images"]:
        jpeg = sys.stdin.buffer.read(i["bytes"])
        assert jpeg[:2] == b"\xff\xd8" and (i["width"], i["height"]) == (640, 480)
    assert [i["key"] for i in m["images"]] == ["observation.images.top", "observation.images.wrist"]
    rows = [[m["state"][0] + 20 * k / 30, *m["state"][1:]] for k in range(30)]
    say({"type":"chunk","id":m["id"],"actions":rows,"ms":{"pictures":1,"policy":4,"total":5}})
"#;

    #[cfg(unix)]
    fn stand_in(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let (script, python) = (dir.join("stand_in.py"), dir.join("python"));
        std::fs::write(&script, STAND_IN).unwrap();
        let sh = format!("#!/bin/sh\nexec python3 {}\n", script.display());
        std::fs::write(&python, sh).unwrap();
        std::fs::set_permissions(&python, PermissionsExt::from_mode(0o755)).unwrap();
        python
    }

    // The card's whole way, from a folder to the arm moving and the process gone.
    #[cfg(unix)]
    #[test]
    fn a_policy_is_looked_at_loaded_shown_and_run() {
        use caliper_policy::fixture::{folder, Fixture};
        let (state, out, sid, ids) = an_arm();
        let (dir, bin) = (Fixture::act("studio").write(), folder("python"));
        let python = stand_in(&bin);

        let policy = look(&dir, None).unwrap();
        assert_eq!((policy.kind.as_str(), policy.chunk), ("act", 100));
        let check_in = |units, cameras| {
            let req = CheckReq {
                dir: dir.to_path_buf(),
                session_id: Some(sid),
                units,
                cameras,
                dataset: None,
            };
            check(&state, &req).unwrap()
        };
        let check_with = |cameras| check_in(Some(UnitsDto::Degrees), cameras);
        // which units it has is asked until somebody says so
        let asks = |units| {
            check_in(units, cameras(&policy, &ids))
                .iter()
                .any(|f| f.code == "F009")
        };
        assert!(asks(None) && !asks(Some(UnitsDto::Hundred)));
        let errors = |found: &[PilotFindingDto]| -> Vec<&'static str> {
            let error = |f: &&PilotFindingDto| f.severity == "error";
            found.iter().filter(error).map(|f| f.code).collect()
        };
        assert_eq!(errors(&check_with(cameras(&policy, &ids[..1]))), ["F005"]);
        assert!(errors(&check_with(cameras(&policy, &ids))).is_empty());

        let e = set_terms(&state, sid, terms(&policy, &ids)).unwrap_err();
        assert!(e.contains("load the policy first"), "{e}");
        let ready = load(&state, &dir, &python).unwrap();
        assert_eq!((ready.lerobot.as_str(), ready.print.len()), ("0.7.1", 12));
        // a camera short: refused, and the arm has not got it
        let e = set_terms(&state, sid, terms(&policy, &ids[..1])).unwrap_err();
        assert!(e.contains("wrist"), "{e}");
        assert!(out.states.lock().unwrap().last().unwrap().policy.is_none());

        set_terms(&state, sid, terms(&policy, &ids)).unwrap();
        let pan = |s: &crate::hw::HwStateEvent| s.q.as_ref().unwrap()[0].to_degrees();
        let before = pan(&out.until("the policy", |s| s.policy.is_some()));
        let shown = preview(&state, sid).unwrap();
        assert!(shown.cut.is_none(), "{:?}", shown.cut);
        let end = shown.traj.q.last().unwrap()[0].to_degrees();
        assert!(
            (end - before - 20.0 * 29.0 / 30.0).abs() < 1.0,
            "{before} {end}"
        );
        assert!((pan(&out.until("still", |_| true)) - before).abs() < 0.2);

        let holds = run(&state, &out, sid, 2.0);
        let s = out.until("let go of", |s| !s.policy.as_ref().unwrap().running);
        let report = s.policy.unwrap().report.unwrap();
        assert!(report.answers >= 2 && report.blocked == 0.0, "{report:?}");
        let went = pan(&out.until("still", |_| true)) - before;
        assert!(
            (15.0..45.0 * holds as f64).contains(&went),
            "{went} {holds}"
        );

        unload(&state);
        out.until("it is gone", |s| s.policy.is_none());
        assert!(preview(&state, sid).is_err());
        crate::hw::ask(&state, Some(sid), HwRequest::TorqueOn).unwrap();
    }

    // The dataset it was trained on is open here: its rate and units are known, and an arm
    // that was calibrated anew since is told of.
    #[test]
    fn a_policys_dataset_says_what_the_checkpoint_does_not() {
        use caliper_policy::fixture::Fixture;
        let (state, _out, sid, _) = an_arm();
        let f = Fixture::act("of-its-dataset");
        let dir = f.write();
        let set = std::env::temp_dir().join(format!("caliper-of-{}/pick", std::process::id()));
        std::fs::create_dir_all(set.join("meta")).unwrap();
        let write = |file: &str, v: serde_json::Value| {
            std::fs::write(set.join("meta").join(file), v.to_string()).unwrap();
        };
        let row = |what: &str| f.stats[&format!("observation.state.{what}")].clone();
        let (mean, std) = (row("mean"), row("std"));
        write("info.json", serde_json::json!({ "fps": 15 }));
        write(
            "stats.json",
            serde_json::json!({ "observation.state": { "mean": mean, "std": std } }),
        );
        let recorded_with = |cal: &serde_json::Value| {
            let session = |cal| serde_json::json!({ "same": { "calibration": cal } });
            // (the last sitting's is what counts)
            let all = [session(&serde_json::json!({})), session(cal)];
            write("caliper_sessions.json", serde_json::json!(all));
        };
        let found = || {
            let req = CheckReq {
                dir: dir.to_path_buf(),
                session_id: Some(sid),
                units: Some(UnitsDto::Degrees),
                cameras: Vec::new(),
                dataset: Some(set.clone()),
            };
            check(&state, &req).unwrap()
        };
        let says = |code: &str| {
            let f = found().into_iter().find(|f| f.code == code);
            f.map(|f| f.message)
        };

        let l = look(&dir, Some(&set)).unwrap();
        assert_eq!((l.fps, l.dataset.as_deref()), (Some(15.0), Some("pick")));
        assert!(!l.units_sure, "it was not Caliper that recorded it");
        assert_eq!((says("F016"), says("F018")), (None, None));

        let cal = crate::hw::calibration_of(&state, sid).unwrap();
        let mut cal = crate::rec::calibration_json(&cal).unwrap();
        recorded_with(&cal);
        let l = look(&dir, Some(&set)).unwrap();
        assert!(l.units == Some(UnitsDto::Degrees) && l.units_sure);
        assert_eq!(says("F018"), None);
        // one of the same name that only has room for its numbers may be another: degrees are
        // offered, and it is asked
        let wide = serde_json::json!({
            "mean": vec![1.0; 6], "std": std, "min": vec![-1e4; 6], "max": vec![1e4; 6],
        });
        let own = std::fs::read(set.join("meta/stats.json")).unwrap();
        write(
            "stats.json",
            serde_json::json!({ "observation.state": wide }),
        );
        let l = look(&dir, Some(&set)).unwrap();
        assert_eq!(l.dataset, None, "it has another name");
        let train = dir.join("train_config.json");
        let was = std::fs::read(&train).unwrap();
        let named = serde_json::json!({ "dataset": { "repo_id": "somebody/pick" } });
        std::fs::write(&train, named.to_string()).unwrap();
        let l = look(&dir, Some(&set)).unwrap();
        assert_eq!(l.dataset.as_deref(), Some("pick"));
        assert!(l.units == Some(UnitsDto::Degrees) && !l.units_sure);
        std::fs::write(&train, was).unwrap();
        std::fs::write(set.join("meta/stats.json"), own).unwrap();
        let offset = &mut cal["shoulder_lift"]["homing_offset"];
        *offset = (offset.as_i64().unwrap() - 114).into();
        recorded_with(&cal);
        let why = says("F018").unwrap();
        assert!(
            why.contains("\"pick\"") && why.contains("shoulder_lift by 10.0°"),
            "{why}"
        );
        // the worst is said first, this among the warnings
        let all = found();
        let rank = |f: &PilotFindingDto| {
            ["error", "warning", "info"]
                .iter()
                .position(|s| *s == f.severity)
        };
        assert!(all.is_sorted_by_key(rank), "{all:?}");
        assert_eq!(
            (all[0].severity, all[all.len() - 1].severity),
            ("error", "info")
        );

        // a checkpoint that says its own rate is believed over the dataset
        let config = dir.join("config.json");
        let mut said: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
        said["fps"] = 50.into();
        std::fs::write(&config, said.to_string()).unwrap();
        assert_eq!(look(&dir, Some(&set)).unwrap().fps, Some(50.0));
        said.as_object_mut().unwrap().remove("fps");
        std::fs::write(&config, said.to_string()).unwrap();

        // not at hand: as it was
        assert_eq!(look(&dir, None).unwrap().fps, None);
        std::fs::remove_dir_all(set.parent().unwrap()).unwrap();
    }

    // The same with a real checkpoint in a real LeRobot, and what it costs. Moves only the
    // virtual arm.
    #[test]
    #[ignore = "needs CALIPER_POLICY_DIR and CALIPER_POLICY_PYTHON"]
    fn a_real_policy_runs() {
        let of = |name: &str| PathBuf::from(std::env::var(name).unwrap());
        let dir = of("CALIPER_POLICY_DIR");
        let (state, out, sid, ids) = an_arm();
        let policy = look(&dir, None).unwrap();
        println!("{policy:?}");
        let begun = std::time::Instant::now();
        let ready = load(&state, &dir, &of("CALIPER_POLICY_PYTHON")).unwrap();
        println!("{ready:?} after {:.1?}", begun.elapsed());
        for f in set_terms(&state, sid, terms(&policy, &ids)).unwrap() {
            println!("{} {}: {}", f.code, f.severity, f.message);
        }
        let s = out.until("the policy", |s| s.policy.is_some());
        println!("read at {:.1} Hz before it runs", s.read_hz);
        let shown = preview(&state, sid).unwrap();
        println!(
            "preview: {} rows, cut {:?}, took {:.3} s",
            shown.traj.q.len(),
            shown.cut,
            shown.took
        );
        run(&state, &out, sid, 15.0);
        let s = out.until("let go of", |s| !s.policy.as_ref().unwrap().running);
        println!("{:?}", s.policy);
        println!("read at {:.1} Hz, {} errors", s.read_hz, s.read_errors);
    }

    #[test]
    fn a_checkpoint_is_named_without_saying_where_it_is() {
        let names = [
            (
                "/Users/me/out/act_pick/checkpoints/last/pretrained_model",
                "act_pick/last",
            ),
            (
                "/Users/me/out/act_pick/checkpoints/020000",
                "act_pick/020000",
            ),
            ("/Users/me/smolvla_base", "smolvla_base"),
            (
                "/Users/me/.cache/huggingface/hub/models--lerobot--act_cube/snapshots/0ab1",
                "lerobot/act_cube",
            ),
            ("/", "policy"),
        ];
        for (dir, name) in names {
            assert_eq!(name_of(Path::new(dir)), name);
        }
    }

    #[test]
    fn the_pythons_that_have_lerobot_are_found() {
        let home = std::env::temp_dir().join(format!("caliper-pythons-{}", std::process::id()));
        let env = |at: &str, has: &str| {
            let root = home.join(at);
            std::fs::create_dir_all(root.join("lib/python3.12/site-packages").join(has)).unwrap();
            std::fs::create_dir_all(root.join("bin")).unwrap();
            std::fs::write(root.join("bin/python"), "").unwrap();
            root.join("bin/python")
        };
        let old = env("lerobot/.venv", "lerobot-0.4.3.dist-info");
        let new = env("miniforge3/envs/z", "lerobot-0.10.1.dist-info");
        let between = env("miniconda3/envs/a", "lerobot-0.7.1.dev0.dist-info");
        let unsaid = env("miniforge3/envs/lerobot", "lerobot");
        env("miniforge3/envs/other", "numpy");
        let found: Vec<_> = pythons(&home)
            .into_iter()
            .filter(|p| p.starts_with(&home))
            .collect();
        std::fs::remove_dir_all(&home).unwrap();
        assert_eq!(found, [new, between, old, unsaid]);
    }
}
