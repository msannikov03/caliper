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
use caliper_policy::fit::{self, Arm, Camera, Severity, Units, UnitsGuess};
use caliper_policy::host::{Chunk, Host, Picture};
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
    fn ask(
        &mut self,
        state: &[f64],
        task: &str,
        pictures: &[Picture],
        stop: &AtomicBool,
    ) -> Result<Chunk, String> {
        self.0
            .ask(state, task, pictures, ANSWER, stop)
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
    let mut parts = &parts[..];
    if let [rest @ .., last] = parts
        && last == "pretrained_model"
    {
        parts = rest;
    }
    match parts {
        [.., run, at, step] if at == "checkpoints" => format!("{run}/{step}"),
        [.., last] => last.to_string(),
        [] => "policy".into(),
    }
}

pub(crate) fn look(dir: &Path) -> Result<LookDto, String> {
    let c = checkpoint::open(dir).map_err(|e| e.to_string())?;
    let (units, units_sure) = match fit::units(&c) {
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
    })
}

/// What speaks against `c`, or is worth knowing, at the arm of `session`, with these cameras.
fn findings(
    st: &AppState,
    c: &Checkpoint,
    session: Option<u64>,
    units: Option<UnitsDto>,
    cameras: &[CameraFor],
) -> Vec<PilotFindingDto> {
    let arm = session.and_then(|sid| {
        let cal = crate::hw::calibration_of(st, sid).ok()?;
        let soft = crate::hw::soft_limits_of(st, sid)?;
        let mode = units.unwrap_or(UnitsDto::Degrees).mode();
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
            limits: limits.collect(),
            now: crate::hw::measured_of(st, sid)
                .and_then(units)
                .map(|u| u.to_vec()),
            cameras: pictures.collect(),
        })
    });
    // (said by the person: no guess is asked about)
    let settled = |code: &str| code == "F009" && units.is_some();
    fit::findings(c, arm.as_ref())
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
    Ok(findings(st, &c, req.session_id, req.units, &req.cameras))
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
    let (c, print, feed, given) = {
        let open = lock(&st.pilot.open);
        let o = open.as_ref().ok_or("load the policy first")?;
        let (c, print) = (o.checkpoint.clone(), o.print.clone());
        (c, print, o.feed.clone(), o.given)
    };
    let found = findings(st, &c, Some(session), Some(req.units), &req.cameras);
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
    let p = feed.preview(ANSWER)?;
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

/// Pythons here that have LeRobot, where people keep them.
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
    let mut found: Vec<PathBuf> = roots
        .into_iter()
        .filter(|r| has_lerobot(r))
        .map(|r| r.join("bin/python"))
        .filter(|p| p.is_file())
        .collect();
    found.dedup();
    found
}

/// `root` is an environment with LeRobot in it, installed or worked on.
fn has_lerobot(root: &Path) -> bool {
    let libs = std::fs::read_dir(root.join("lib"));
    libs.into_iter().flatten().flatten().any(|lib| {
        let packages = lib.path().join("site-packages");
        packages.join("lerobot").is_dir()
            || std::fs::read_dir(packages)
                .into_iter()
                .flatten()
                .flatten()
                .any(|e| {
                    let name = e.file_name().to_string_lossy().to_lowercase();
                    name.starts_with("lerobot-") && name.ends_with(".dist-info")
                })
    })
}

// ===== commands =====

#[tauri::command]
pub async fn pilot_look(dir: PathBuf, app: tauri::AppHandle) -> Result<LookDto, String> {
    blocking(app, move |_| crate::logged("pilot_look", look(&dir))).await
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

    fn rows(first: f64) -> Vec<Vec<f64>> {
        // from 0, far from where the policy starts, then 0.01 rad an action
        let joint = |k: usize| if k == 0 { 0.0 } else { first + 0.01 * k as f64 };
        (0..5).map(|k| vec![joint(k); 6]).collect()
    }

    fn preview(first: f64, cut: Option<usize>) -> PreviewDto {
        let p = Preview {
            rows: rows(first),
            cut: cut.map(|k| (k, "why".into())),
            took: 0.2,
        };
        shown(&crate::hw::tests::so101(), p, 30.0)
    }

    #[test]
    fn a_preview_goes_to_where_the_policy_starts_at_the_jogs_speed() {
        let p = preview(1.0, None);
        let step = p.traj.q.windows(2).map(|w| w[1][0] - w[0][0]);
        let fastest = step.fold(0.0, f64::max) * 30.0;
        assert!(fastest <= APPROACH * 1.0001, "{fastest}");
        // 1.01 rad at 30°/s: 58 rows of 1/30 s, then its three others
        assert_eq!(p.traj.q.len(), 1 + 58 + 3);
        assert!((p.traj.q[58][0] - 1.01).abs() < 1e-12);
        assert_eq!(p.traj.kind, "policy");
        assert!((p.traj.dt - 1.0 / 30.0).abs() < 1e-12);
        // already there: its rows as they are
        assert_eq!(preview(-0.005, None).traj.q, rows(-0.005));
    }

    #[test]
    fn a_previews_cut_is_at_the_last_pose_that_is_clear() {
        // its third action (row 3) is not: the second is at 59/30 s
        let at = |k| preview(1.0, Some(k)).cut.unwrap().at;
        assert!((at(3) - 59.0 / 30.0).abs() < 1e-9, "{}", at(3));
        // the way to its first is not: nothing of it is
        assert_eq!(at(1), 0.0);
        assert_eq!(at(0), 0.0);
        assert!(preview(1.0, None).cut.is_none());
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
        let worked_on = env("lerobot/.venv", "lerobot-0.7.1.dist-info");
        let installed = env("miniforge3/envs/lerobot", "lerobot");
        env("miniforge3/envs/other", "numpy");
        let found: Vec<_> = pythons(&home)
            .into_iter()
            .filter(|p| p.starts_with(&home))
            .collect();
        std::fs::remove_dir_all(&home).unwrap();
        assert_eq!(found, [worked_on, installed]);
    }
}
