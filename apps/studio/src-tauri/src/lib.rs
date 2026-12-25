//! Caliper Studio — Tauri backend. Wires the `caliper` engine to the UI as the
//! single source of truth for all kinematics (FK / IK / topology).
//!
//! The webview holds a parsed [`Model`] in shared state after `robot_info`, then
//! drives it with `get_frames` (live FK for every frame) and `solve_ik` (engine
//! IK on a gizmo-supplied target). When the URDF carries `<visual>` geometry it
//! is shipped in `RobotInfo.visuals` (primitives inline; meshes as resolved
//! paths served via `read_mesh`); otherwise geometry is drawn procedurally from
//! frame world poses.
//!
//! Matrix convention end-to-end: every 4×4 crossing the IPC boundary is
//! **column-major** `[f64; 16]`, i.e. THREE.Matrix4 element order
//! (`m[col*4 + row]`). `col_major_from_se3` / `se3_from_col_major` are exact
//! inverses (round-trip ≈ 4.5e-16, verified by `mat_roundtrip` below).
use caliper::dynamics::{Simulator, GRAVITY_EARTH};
use caliper::hal::{ControlLoop, Gains, HoldSetpoint, PhysicsSimBackend, RobotBackend};
use caliper::ik::{ik, IkOpts};
use caliper::kinematics::{
    fk_frame, fk_joints, frame_pose, jacobian, path_report, JacFrame, Jacobian, PathRows,
    SingularityGovernor, SingularityKind, SingularityParams,
};
use caliper::model::{JointKind, Model, VisualShape};
use caliper::motion::{
    move_j, move_l, retime_waypoints, CartesianMoveOpts, MotionLimits, MotionLimitsConfig,
    PoseLibrary,
};
use caliper::planning::reach::{ReachChecker, ReachConfig, ReachStatus};
use caliper::planning::{Planner, PlannerConfig};
use caliper::spatial::{rotation_from_matrix, Se3};
use caliper_collision::{CollisionModel, WorldScene};
use nalgebra::{
    Cholesky, DMatrix, DVector, Isometry3, Matrix3, SymmetricEigen, Translation3, Vector3,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::Manager;

mod awake;
mod calib_files;
mod follow;
mod grip;
#[cfg(any(target_os = "linux", test))]
mod held_keys;
mod hw;
mod hw_link;
// wired into the session thread in PR5's hw_link step
mod jog;
mod leader;
mod live;
mod pilot;
mod pilot_cmd;
mod policy;
mod rec;
mod replay;
mod run_report;
mod trials;

/// Loaded robot, shared across commands. `None` until `robot_info` succeeds.
#[derive(Default)]
struct AppState {
    model: Mutex<Option<Model>>,
    /// Path the cached model was loaded FROM, kept alongside it because some
    /// consumers need the file itself, not the parsed model — a policy child
    /// (see [`policy`]) loads the same URDF in its own process.
    robot_path: Mutex<Option<String>>,
    poses: Mutex<PoseLibrary>,
    /// `<app_data_dir>/poses.json`: saved poses per robot file, so they survive
    /// a reload and a restart. `None` (tests, no data dir) keeps them in memory.
    pose_file: Mutex<Option<PathBuf>>,
    /// Canonicalized absolute paths of the loaded robot's resolved visual
    /// meshes. `read_mesh` serves ONLY these — the webview can never read an
    /// arbitrary file. Rebuilt on every `robot_info` load.
    mesh_allowlist: Mutex<HashSet<PathBuf>>,
    /// The live sim session (A1), if one is running. See [`live`].
    live: Mutex<Option<live::LiveSession>>,
    /// The hardware session (0.5), if an arm is connected. See [`hw`].
    hw: Mutex<Option<hw::HwSession>>,
    /// The virtual SO-101 and its calibration, made on first connect and kept, so
    /// it is the same arm across reconnects.
    hw_virtual: crate::hw_link::VirtualCache,
    /// The leader arm the connected arm follows, if one is connected. See
    /// [`leader`].
    hw_leader: Mutex<Option<leader::Leader>>,
    /// The virtual leader, made on first connect and kept.
    hw_virtual_leader: Mutex<Option<leader::VirtualLeader>>,
    /// Held for the length of a leader's connect: they come one at a time.
    hw_leader_gate: Mutex<()>,
    /// Held for the length of a connect, so connects come one at a time without
    /// holding `hw` (which Stop and quitting need) while a port opens.
    hw_gate: Mutex<()>,
    /// A connect is under way: the live simulation counts it as connected.
    hw_connecting: std::sync::atomic::AtomicBool,
    /// Bumped with every robot loaded (under the `model` lock): an arm's session
    /// ends when the robot it connected with is replaced.
    model_gen: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Bumped by every disconnect: a connect under way that sees it change ends
    /// the session it opened instead of installing it.
    hw_epoch: std::sync::atomic::AtomicU64,
    /// `<app_data_dir>/calibrations`: where a finished calibration is kept at
    /// once. `None` (tests, no data dir) keeps it in no file.
    calib_dir: Mutex<Option<PathBuf>>,
    /// Held while a disconnect lets go of the port (joins the session's thread):
    /// a connect waits for it before it opens one.
    hw_ending: Mutex<()>,
    /// The hold the last session left on its arm, for the next connect to take
    /// over (decision 18b).
    hw_left_held: crate::hw_link::HoldMemo,
    /// The newest plan id asked to load on the arm, and its session (plan ids
    /// grow within one; a reloaded UI counts from 1 again, on a new one): a
    /// plan whose collision check ends after a newer one's was asked for, even
    /// one that check refused, is not loaded over the plan on the arm.
    hw_run_asked: Mutex<(u64, u64)>,
    /// The cameras being read and the dataset being recorded. See [`rec`].
    rec: rec::Rec,
    /// The trained policy loaded. See [`pilot_cmd`].
    pilot: pilot_cmd::PilotState,
    /// A Stop not yet cleared, whatever session latched it: the next connect
    /// starts stopped (decision 19.3). The virtual arm's apart: clearing a Stop
    /// there does not clear one latched on a real arm.
    hw_stopped_virtual: std::sync::Arc<std::sync::atomic::AtomicBool>,
    hw_stopped_real: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// A jog or run latch not yet cleared (its reason), whatever session
    /// latched it: the next connect's jog starts latched. Kept apart for the
    /// virtual arm, as a Stop is.
    hw_latch_virtual: crate::hw_link::LatchMemo,
    hw_latch_real: crate::hw_link::LatchMemo,
}

// ===== wire types (serde-facing; all kinematics live in the engine) =====

/// One renderable link frame. Carries everything the UI needs to draw a triad,
/// a rod back to its kinematic parent, and (when this frame is a movable joint's
/// own output frame) a correctly-oriented joint marker.
#[derive(Serialize)]
struct FrameInfo {
    name: String,
    /// Index into `frames` of the parent frame, or `-1` for the root frame.
    /// The UI draws a rod from this frame's origin to its parent's origin.
    parent: i64,
    /// Movable joint whose chain this frame rides on (`-1` = root / fixed-to-world).
    anchor: i64,
    /// If this frame is the *primary* (identity-offset) output frame of a movable
    /// joint, the index of that joint; else `-1`. Only these frames draw a joint
    /// marker. (Lets the UI map a slider to the frame whose marker should spin/slide.)
    #[serde(rename = "jointIndex")]
    joint_index: i64,
    /// `"revolute"` | `"prismatic"` for a primary joint frame; else `null`.
    #[serde(rename = "jointKind")]
    joint_kind: Option<String>,
    /// Joint-local rotation/translation axis for a primary joint frame; else `null`.
    /// Combined with this frame's world rotation it gives the world joint axis.
    axis: Option<[f64; 3]>,
}

/// One render-only `<visual>` element, flattened for the wire. `kind` selects
/// which size fields are set: box → `half_extents`; sphere → `radius`;
/// cylinder/capsule → `radius` + `length` (Z-aligned, URDF convention); mesh →
/// `mesh_path` (absolute, only when resolved) + `mesh_scale` + `raw`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VisualDto {
    /// Index into `frames`; world pose = frames[frame] · origin.
    frame: usize,
    /// Shape-local offset within the frame, column-major 4×4 (THREE order).
    origin: [f64; 16],
    /// "box" | "sphere" | "cylinder" | "capsule" | "mesh".
    kind: String,
    half_extents: Option<[f64; 3]>,
    radius: Option<f64>,
    length: Option<f64>,
    /// URDF material RGBA in [0,1], if the visual carried one.
    color: Option<[f32; 4]>,
    /// Resolved absolute mesh path (`None` = unresolvable; renderer falls back).
    mesh_path: Option<String>,
    mesh_scale: Option<[f64; 3]>,
    /// Raw URDF `filename` attribute (diagnostics for unresolved meshes).
    raw: Option<String>,
}

fn visual_dto(v: &caliper::model::VisualGeom) -> VisualDto {
    let base = VisualDto {
        frame: v.frame,
        origin: col_major_from_se3(&v.origin),
        kind: String::new(),
        half_extents: None,
        radius: None,
        length: None,
        color: v.color,
        mesh_path: None,
        mesh_scale: None,
        raw: None,
    };
    match &v.shape {
        VisualShape::Box { half } => VisualDto {
            kind: "box".into(),
            half_extents: Some([half.x, half.y, half.z]),
            ..base
        },
        VisualShape::Sphere { radius } => VisualDto {
            kind: "sphere".into(),
            radius: Some(*radius),
            ..base
        },
        VisualShape::Cylinder { radius, length } => VisualDto {
            kind: "cylinder".into(),
            radius: Some(*radius),
            length: Some(*length),
            ..base
        },
        VisualShape::Capsule { radius, length } => VisualDto {
            kind: "capsule".into(),
            radius: Some(*radius),
            length: Some(*length),
            ..base
        },
        VisualShape::Mesh { path, raw, scale } => VisualDto {
            kind: "mesh".into(),
            mesh_path: path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            mesh_scale: Some(*scale),
            raw: Some(raw.clone()),
            ..base
        },
    }
}

/// Full structure the UI needs to build the scene + slider panel.
#[derive(Serialize)]
struct RobotInfo {
    name: String,
    ndof: usize,
    #[serde(rename = "jointNames")]
    joint_names: Vec<String>,
    /// Parallel to `jointNames`: `"revolute"` | `"prismatic"`.
    #[serde(rename = "jointKinds")]
    joint_kinds: Vec<String>,
    /// Parallel to `jointNames`: `[lo, hi]` or `null` when unbounded.
    limits: Vec<Option<[f64; 2]>>,
    /// Parallel to `jointNames`: URDF velocity limit or null.
    #[serde(rename = "velLimit")]
    vel_limit: Vec<Option<f64>>,
    /// True iff every link carried `<inertial>` (the Simulate button gates on this).
    #[serde(rename = "hasInertia")]
    has_inertia: bool,
    /// Every link frame, in engine frame order (matches `get_frames` order).
    frames: Vec<FrameInfo>,
    /// Index into `frames` of the default tool/tip frame.
    tip: usize,
    /// Render-only `<visual>` geometry (empty when the URDF has none — the UI
    /// then falls back to the procedural rod skeleton).
    visuals: Vec<VisualDto>,
}

#[derive(Serialize)]
struct IkSolution {
    success: bool,
    q: Vec<f64>,
    residual: f64,
}

#[derive(Deserialize)]
struct IkRequest {
    /// Target pose as a column-major 4×4 (THREE.Matrix4 element order).
    target: [f64; 16],
    seed: Vec<f64>,
    /// Frame to solve for, by name. `None` → the model's default tip frame.
    frame: Option<String>,
    /// Joints that keep their seed (the governed solve only): a real arm's
    /// gripper, which a drag never moves.
    #[serde(default)]
    locked: Vec<usize>,
    /// The governed solve only: the tip's position first, its orientation as
    /// near as the joints that move allow (see `governed_ik`).
    #[serde(default, rename = "positionFirst")]
    position_first: bool,
}

/// Singularity + manipulability report for the HUD and the tip ellipsoid.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SingularityReportDto {
    manipulability: f64,
    /// None == ∞ (singular). Frontend renders "∞".
    condition_number: Option<f64>,
    sigma_min: f64,
    /// three smallest singular values, ascending.
    sigma: [f64; 3],
    /// "none" | "wrist" | "elbow" | "boundary".
    kind: String,
    /// joint indices dominating the escape direction.
    offending_joints: Vec<usize>,
    /// engine's σ_min activation threshold; HUD uses it for the distance bar.
    eps_activate: f64,
    /// URDF-world tip origin (ellipsoid center; frontend re-nests under DISPLAY_UP).
    tip_world: [f64; 3],
    /// 3 unit principal axes (each a column), URDF world.
    ellipsoid_axes: [[f64; 3]; 3],
    /// principal radii = sqrt(eig(Jv·Jvᵀ)) = linear singular values.
    ellipsoid_radii: [f64; 3],
}

// ===== conversions =====

/// THREE.Matrix4 is **column-major**: element `m[col*4 + row]`. Rebuild the
/// rotation `R` (top-left 3×3) and translation `t` (last column, rows 0..3),
/// renormalise `R` to the nearest proper rotation (the gizmo may hand us a
/// matrix with floating drift / non-unit scale), and pack into an `Se3`.
fn se3_from_col_major(m: &[f64; 16]) -> Result<Se3, String> {
    // column c, row r  ->  m[c*4 + r]
    let r = Matrix3::new(
        m[0], m[4], m[8], // row 0: (0,0) (0,1) (0,2)
        m[1], m[5], m[9], // row 1
        m[2], m[6], m[10], // row 2
    );
    // last column, rows 0..3
    let t = Vector3::new(m[12], m[13], m[14]);
    // Closed-form projection onto SO(3): tolerates a slightly non-orthonormal
    // basis and stays exact on half-turns. (nalgebra's iterative quaternion
    // extraction can stall at identity on an exact θ = π, e.g. a tool-down
    // target, which made IK silently solve the wrong orientation.)
    let quat = rotation_from_matrix(&r).map_err(|e| format!("target pose: {e}"))?;
    Ok(Se3(Isometry3::from_parts(Translation3::from(t), quat)))
}

/// `Se3` → column-major `[f64;16]` for THREE.Matrix4. We index the homogeneous
/// matrix logically by `(row, col)` and write `out[col*4 + row]`, so the mapping
/// is unambiguous and independent of nalgebra's internal storage order.
fn col_major_from_se3(t: &Se3) -> [f64; 16] {
    let h = t.0.to_homogeneous(); // 4×4, indexed (row, col)
    let mut out = [0.0_f64; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = h[(row, col)];
        }
    }
    out
}

fn is_identity_offset(t: &Se3) -> bool {
    let p = t.translation_vec().norm();
    let ang = t.0.rotation.angle();
    p < 1e-12 && ang < 1e-12
}

/// For each movable joint, the index of its *primary* frame: the unique frame
/// whose `anchor == Some(j)` with an identity offset (the joint's own output
/// link, registered right after the joint in `caliper-model::compile`).
fn primary_frames(model: &Model) -> Vec<usize> {
    let mut primary = vec![usize::MAX; model.ndof];
    for (fi, f) in model.frames.iter().enumerate() {
        if let Some(j) = f.anchor {
            if is_identity_offset(&f.offset) && primary[j] == usize::MAX {
                primary[j] = fi;
            }
        }
    }
    primary
}

/// Index of the parent frame to draw a rod toward, or `-1` for the root.
///
/// * root frame (`anchor == None`)               -> -1
/// * a joint's primary frame                     -> primary frame of `parent[j]` (or root)
/// * a fixed-folded frame (anchor == j, offset≠id) -> primary frame of `j`
fn frame_parents(model: &Model, primary: &[usize]) -> Vec<i64> {
    let root = model
        .frames
        .iter()
        .position(|f| f.anchor.is_none())
        .map(|i| i as i64)
        .unwrap_or(-1);

    let primary_or_root = |j: Option<usize>| -> i64 {
        match j {
            Some(pj) if primary[pj] != usize::MAX => primary[pj] as i64,
            _ => root,
        }
    };

    model
        .frames
        .iter()
        .enumerate()
        .map(|(fi, f)| match f.anchor {
            None => -1,
            Some(j) => {
                if primary[j] == fi {
                    primary_or_root(model.parent[j])
                } else {
                    let p = primary[j];
                    if p == usize::MAX {
                        root
                    } else {
                        p as i64
                    }
                }
            }
        })
        .collect()
}

/// Build the wire `RobotInfo` from a compiled model (pure; shared by the command
/// and the tests).
fn robot_info_from_model(model: &Model) -> RobotInfo {
    let primary = primary_frames(model);
    let parents = frame_parents(model, &primary);

    // joint index -> its primary frame index, inverted for quick frame lookup.
    let mut frame_joint = vec![-1_i64; model.frames.len()];
    for (j, &fi) in primary.iter().enumerate() {
        if fi != usize::MAX {
            frame_joint[fi] = j as i64;
        }
    }

    let frames: Vec<FrameInfo> = model
        .frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let ji = frame_joint[i];
            let (joint_kind, axis) = if ji >= 0 {
                let j = ji as usize;
                let kind = match model.kind[j] {
                    JointKind::Revolute => "revolute".to_string(),
                    JointKind::Prismatic => "prismatic".to_string(),
                };
                let a = model.axis[j];
                (Some(kind), Some([a.x, a.y, a.z]))
            } else {
                (None, None)
            };
            FrameInfo {
                name: f.name.clone(),
                parent: parents[i],
                anchor: f.anchor.map(|a| a as i64).unwrap_or(-1),
                joint_index: ji,
                joint_kind,
                axis,
            }
        })
        .collect();

    let joint_kinds = model
        .kind
        .iter()
        .map(|k| match k {
            JointKind::Revolute => "revolute".to_string(),
            JointKind::Prismatic => "prismatic".to_string(),
        })
        .collect();

    let limits = model
        .limits
        .iter()
        .map(|l| l.map(|(lo, hi)| [lo, hi]))
        .collect();

    RobotInfo {
        name: model.name.clone(),
        ndof: model.ndof,
        joint_names: model.joint_names.clone(),
        joint_kinds,
        limits,
        vel_limit: model.vel_limit.clone(),
        has_inertia: model.has_inertia,
        frames,
        tip: model.tip_frame(),
        visuals: model.visuals.iter().map(visual_dto).collect(),
    }
}

/// Canonicalized paths of every RESOLVED visual mesh — the `read_mesh`
/// allowlist (pure; shared with the tests). A path that no longer
/// canonicalizes (deleted since parse) is simply dropped.
fn visual_mesh_allowlist(model: &Model) -> HashSet<PathBuf> {
    model
        .visuals
        .iter()
        .filter_map(|v| match &v.shape {
            VisualShape::Mesh { path: Some(p), .. } => std::fs::canonicalize(p).ok(),
            _ => None,
        })
        .collect()
}

/// Distinct visual mesh files that no longer resolve (left out of the
/// allowlist). Counted per FILE: one mesh reused by several visuals (the
/// SO-101's motor) is one file, and never a "drop" while it exists.
fn unresolved_mesh_files(model: &Model) -> usize {
    model
        .visuals
        .iter()
        .filter_map(|v| match &v.shape {
            VisualShape::Mesh { path: Some(p), .. } => Some(p),
            _ => None,
        })
        .collect::<HashSet<_>>()
        .into_iter()
        .filter(|p| std::fs::canonicalize(p).is_err())
        .count()
}

/// Resolve + gate a webview-supplied mesh path against the allowlist (pure
/// w.r.t. state; shared with the tests). Canonicalizing the INCOMING path
/// before the check defeats `..`/symlink tricks.
fn allowed_mesh_path(allow: &HashSet<PathBuf>, path: &str) -> Result<PathBuf, String> {
    let canon = std::fs::canonicalize(Path::new(path))
        .map_err(|_| "mesh path does not resolve".to_string())?;
    if allow.contains(&canon) {
        Ok(canon)
    } else {
        Err("path is not a visual mesh of the loaded robot".into())
    }
}

/// World pose of every frame at `q`, column-major (pure; shared with tests).
fn frames_at(model: &Model, q: &[f64]) -> Vec<[f64; 16]> {
    let mut joint_world = vec![Se3::identity(); model.ndof];
    fk_joints(model, q, &mut joint_world);
    (0..model.frames.len())
        .map(|f| col_major_from_se3(&frame_pose(model, &joint_world, f)))
        .collect()
}

fn ext_ok(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("urdf") || e.eq_ignore_ascii_case("xacro"))
}

// ===== commands =====

/// Log-and-forward for command results: a `Result::Err` headed for the webview
/// is recorded at error level (target `studio::cmd`) so backend failures leave
/// a trace in the log file even if the UI only flashes a transient banner.
/// Used ONLY on low-frequency, user-initiated commands (graph/plan/sim runs) —
/// never on per-frame paths like `get_frames`/`solve_ik`, which would flood.
fn logged<T>(cmd: &str, r: Result<T, String>) -> Result<T, String> {
    if let Err(e) = &r {
        log::error!(target: "studio::cmd", "{cmd} failed: {e}");
    }
    r
}

/// Engine version (proves the UI is talking to the real Rust core).
#[tauri::command]
fn engine_version() -> String {
    caliper::VERSION.to_string()
}

/// Sample robots offered in the dropdown: file stems under
/// `oracle/fixtures/robots`, each shipped in the app bundle as
/// `fixtures/robots/<stem>.urdf` (`bundle.resources` in tauri.conf.json).
const FIXTURES: &[&str] = &[
    "so101",
    "showcase6",
    "visual_arm",
    "dyn_pendulum2",
    "toy",
    "prismatic",
    "branched",
    "redundant7",
];

/// The repo checkout this binary was compiled from (`tauri dev`, tests).
const DEV_FIXTURE_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../oracle/fixtures/robots"
);

/// `[name, path]` of every sample robot that is actually on disk: from the
/// bundle's resources when they are there (an installed app), else from the
/// dev checkout. A compile-time path alone pointed every installed app at the
/// build machine's repo, so the samples failed for everyone who downloaded it.
fn fixture_paths(resource_dir: Option<&Path>) -> Vec<(String, String)> {
    let bundled = resource_dir
        .map(|d| d.join("fixtures/robots"))
        .filter(|d| d.join(format!("{}.urdf", FIXTURES[0])).is_file());
    let dir = bundled.unwrap_or_else(|| PathBuf::from(DEV_FIXTURE_DIR));
    FIXTURES
        .iter()
        .filter_map(|n| {
            let p = dir.join(format!("{n}.urdf"));
            p.is_file()
                .then(|| (n.to_string(), p.display().to_string()))
        })
        .collect()
}

/// Sample robots for the dropdown and the tour, as `[name, path]` pairs.
#[tauri::command]
fn fixtures(app: tauri::AppHandle) -> Vec<(String, String)> {
    fixture_paths(app.path().resource_dir().ok().as_deref())
}

/// True iff `path` points at an existing regular file. Used by the frontend to
/// prune "recent URDF" entries whose file was moved/deleted since last opened.
/// Read-only existence probe — reveals nothing but a boolean.
#[tauri::command]
fn path_exists(path: String) -> bool {
    Path::new(&path).is_file()
}

/// Baked frame matrices + tip XYZ at `q` (shared by sim_drop with `frames_at`).
fn bake_frame_row(model: &Model, q: &[f64]) -> (Vec<[f64; 16]>, [f64; 3]) {
    let frames = frames_at(model, q);
    let tp = fk_frame(model, q, model.tip_frame()).translation();
    (frames, tp)
}

/// Minimal robot summary returned by the legacy `load_robot` command.
#[derive(Serialize)]
struct RobotSummary {
    name: String,
    dof: usize,
    joint_names: Vec<String>,
}

/// Load a robot from a URDF path and return its name/dof/joint_names. Kept for
/// back-compat with the original HUD; `robot_info` supersedes it. Stateless.
#[tauri::command]
fn load_robot(path: String) -> Result<RobotSummary, String> {
    let p = Path::new(&path);
    if !ext_ok(p) {
        return Err("only .urdf or .xacro files are supported".into());
    }
    let robot = caliper::model::Robot::from_urdf(p)
        .map_err(|_| "failed to load robot from the given URDF".to_string())?;
    Ok(RobotSummary {
        name: robot.name.clone(),
        dof: robot.ndof(),
        joint_names: robot.joint_names.clone(),
    })
}

/// Load a robot, cache it in shared state, and return its full structure:
/// topology (frames + parent rods + per-joint axis/kind + tip), joint kinds,
/// and limits. The authoritative loader — `get_frames` / `solve_ik` operate on
/// the model cached here, so the engine owns all kinematics.
#[tauri::command]
fn robot_info(path: String, state: tauri::State<'_, AppState>) -> Result<RobotInfo, String> {
    load_robot_into_state(&path, &state)
}

/// THE model-loading path: parse, publish into `AppState` (model + `read_mesh`
/// allowlist), and return the wire structure. `robot_info` and `task_open` both
/// go through here, so a task's robot lands in state exactly like a hand-picked
/// URDF does — one loader, one allowlist, one log line.
fn load_robot_into_state(path: &str, state: &AppState) -> Result<RobotInfo, String> {
    let t0 = std::time::Instant::now();
    let p = Path::new(path);
    if !ext_ok(p) {
        return Err("only .urdf or .xacro files are supported".into());
    }
    let model = Model::from_urdf(p).map_err(|e| {
        log::error!(target: "studio::cmd", "robot_info: URDF load failed for {path}: {e}");
        "failed to load robot from the given URDF"
    })?;
    let info = robot_info_from_model(&model);
    // Absolute where possible: whatever we hand another process must not depend
    // on ITS working directory (and the pose book is keyed by it).
    let abs = std::fs::canonicalize(p)
        .map(|c| c.display().to_string())
        .unwrap_or_else(|_| path.to_string());
    let stored = state
        .pose_file
        .lock()
        .ok()
        .and_then(|f| f.clone())
        .map(|f| stored_poses(&f, &abs, model.ndof))
        .unwrap_or_default();
    if let Ok(mut lib) = state.poses.lock() {
        lib.clear();
        for pose in stored {
            lib.upsert(pose.name, pose.q);
        }
    }
    // Record the resolved visual-mesh paths BEFORE publishing the model, so a
    // `read_mesh` racing this load can never see the new model with a stale list.
    let allowlist = visual_mesh_allowlist(&model);
    // Mesh files that no longer canonicalize are silently left out of the
    // allowlist — surface the count so a blank-geometry report is diagnosable.
    let dropped = unresolved_mesh_files(&model);
    log::info!(
        target: "studio::cmd",
        "robot_info: loaded '{}' ndof={} visuals={} mesh_allowlist={} dropped_meshes={} in {} ms",
        info.name,
        info.ndof,
        info.visuals.len(),
        allowlist.len(),
        dropped,
        t0.elapsed().as_millis()
    );
    *state
        .mesh_allowlist
        .lock()
        .map_err(|_| "state lock poisoned")? = allowlist;
    *state.robot_path.lock().map_err(|_| "state lock poisoned")? = Some(abs);
    let mut slot = state.model.lock().map_err(|_| "state lock poisoned")?;
    *slot = Some(model);
    // with the model, under its lock: an arm's session mirrors the robot it
    // connected with, and ends when that one is replaced
    state
        .model_gen
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    drop(slot);
    Ok(info)
}

/// Raw bytes of a visual mesh file, as a BINARY IPC response (no JSON/base64
/// overhead — `invoke` resolves to an `ArrayBuffer` in the webview).
///
/// SECURITY: only paths recorded by the last `robot_info` load (the resolved
/// visual meshes of the CURRENT robot) are served; anything else — including
/// symlink/`..` detours, checked via canonicalization — is rejected, so the
/// webview cannot read arbitrary files.
#[tauri::command]
fn read_mesh(
    path: String,
    state: tauri::State<'_, AppState>,
) -> Result<tauri::ipc::Response, String> {
    let canon = {
        let allow = state
            .mesh_allowlist
            .lock()
            .map_err(|_| "state lock poisoned")?;
        allowed_mesh_path(&allow, &path).inspect_err(|e| {
            // Security signal: the webview asked for a file outside the loaded
            // robot's visual meshes (or a path that no longer resolves).
            log::warn!(target: "studio::mesh", "read_mesh REJECTED {path}: {e}");
        })?
    };
    let bytes = std::fs::read(&canon).map_err(|e| format!("could not read mesh: {e}"))?;
    Ok(tauri::ipc::Response::new(bytes))
}

/// World pose of **every** frame at configuration `q`, as column-major `[f64;16]`
/// (THREE.Matrix4 order), in engine frame order (matches `robot_info.frames`).
#[tauri::command]
fn get_frames(q: Vec<f64>, state: tauri::State<'_, AppState>) -> Result<Vec<[f64; 16]>, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if q.len() != model.ndof {
        return Err(format!(
            "expected {} joint values, got {}",
            model.ndof,
            q.len()
        ));
    }
    let mut q = q;
    model.clamp(&mut q);
    Ok(frames_at(model, &q))
}

/// [`get_frames`] for each row of a trajectory: its preview's frames, made
/// again where a row was changed (a program's gripper set to the arm's).
#[tauri::command]
fn trajectory_frames(
    qs: Vec<Vec<f64>>,
    state: tauri::State<'_, AppState>,
) -> Result<Vec<Vec<[f64; 16]>>, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    rows_frames(model, qs)
}

fn rows_frames(model: &Model, qs: Vec<Vec<f64>>) -> Result<Vec<Vec<[f64; 16]>>, String> {
    qs.into_iter()
        .enumerate()
        .map(|(k, mut q)| {
            if q.len() != model.ndof {
                return Err(format!(
                    "row {k}: expected {} joint values, got {}",
                    model.ndof,
                    q.len()
                ));
            }
            if let Some(v) = q.iter().find(|v| !v.is_finite()) {
                return Err(format!("row {k}: a joint value is {v}"));
            }
            model.clamp(&mut q);
            Ok(frames_at(model, &q))
        })
        .collect()
}

/// Solve IK for the (gizmo-supplied) target pose and return the configuration.
///
/// `target` is a column-major 4×4 (THREE.Matrix4). `frame` selects the goal
/// frame by name; `None` uses the model's default tip. `seed.len() == ndof`.
#[tauri::command]
fn solve_ik(req: IkRequest, state: tauri::State<'_, AppState>) -> Result<IkSolution, String> {
    // Decode + validate the target BEFORE taking the lock: a non-finite target
    // would feed the iterative SO(3) projection / IK loop garbage, and the lock
    // must not be held across that heavy work.
    if req.target.iter().any(|x| !x.is_finite()) {
        return Err("target contains a non-finite value (NaN/Inf)".into());
    }
    let target = se3_from_col_major(&req.target)?;

    // Clone the model into an Arc and release the state lock BEFORE the IK loop,
    // so other commands aren't frozen.
    let arc = {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        let model = guard.as_ref().ok_or("no robot loaded")?;
        Arc::new(model.clone())
    };
    let model: &Model = arc.as_ref();

    let frame = match req.frame {
        Some(name) => model
            .frame_id(&name)
            .ok_or_else(|| format!("unknown frame `{name}`"))?,
        None => model.tip_frame(),
    };
    if req.seed.len() != model.ndof {
        return Err(format!(
            "expected seed of length {}, got {}",
            model.ndof,
            req.seed.len()
        ));
    }

    let res = ik(model, frame, &target, &req.seed, &IkOpts::default());
    Ok(IkSolution {
        success: res.success,
        q: res.q,
        residual: res.residual,
    })
}

fn kind_str(k: SingularityKind) -> String {
    match k {
        SingularityKind::None => "none",
        SingularityKind::Wrist => "wrist",
        SingularityKind::Elbow => "elbow",
        SingularityKind::Boundary => "boundary",
    }
    .to_string()
}

/// Full singularity + ellipsoid report at `q`. One SVD (report) + one 3×3
/// symmetric eig (ellipsoid), both off the SAME World (LOCAL_WORLD_ALIGNED)
/// Jacobian — σ are frame-invariant, ellipsoid axes are world-frame.
#[tauri::command]
fn analyze(q: Vec<f64>, state: tauri::State<'_, AppState>) -> Result<SingularityReportDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if q.len() != model.ndof {
        return Err(format!(
            "expected {} joint values, got {}",
            model.ndof,
            q.len()
        ));
    }
    // clamp does not sanitize NaN (clamp(NaN)=NaN, None-limit joints skip), and a
    // non-finite Jacobian hangs nalgebra's SVD — reject before any analysis work.
    if q.iter().any(|x| !x.is_finite()) {
        return Err("q contains a non-finite value (NaN/Inf)".into());
    }
    let mut q = q;
    model.clamp(&mut q);
    let tip = model.tip_frame();

    let (ee, jw) = jacobian(model, &q, tip, JacFrame::World);
    let report = Jacobian(jw.clone()).analyze(&SingularityParams::default());

    // Translational ellipsoid: eig(Jv·Jvᵀ), Jv = top 3 rows. STATIC Matrix3 core
    // (DMatrix→Matrix3 .into() is absent in nalgebra 0.35).
    let jv = jw.rows(0, 3).into_owned(); // 3 × ndof
    let a = Matrix3::from_fn(|r, c| jv.row(r).dot(&jv.row(c)));
    let eig = SymmetricEigen::new(a);
    let mut axes = [[0.0_f64; 3]; 3];
    let mut radii = [0.0_f64; 3];
    for k in 0..3 {
        radii[k] = eig.eigenvalues[k].max(0.0).sqrt();
        let col = eig.eigenvectors.column(k);
        axes[k] = [col[0], col[1], col[2]];
    }

    Ok(SingularityReportDto {
        manipulability: report.manipulability,
        condition_number: report
            .condition_number
            .is_finite()
            .then_some(report.condition_number),
        sigma_min: report.sigma_min,
        sigma: report.sigma,
        kind: kind_str(report.kind),
        offending_joints: report.offending_joints,
        eps_activate: SingularityParams::default().eps_activate,
        tip_world: ee.translation(),
        ellipsoid_axes: axes,
        ellipsoid_radii: radii,
    })
}

/// Governor-damped single-pass interactive IK for the gizmo drag. Restart-FREE
/// (restarts teleport the arm mid-drag) DLS loop using SingularityGovernor's C¹
/// damping ramp, loose tol, step clamp — stable when pulled past a singularity.
#[tauri::command]
fn solve_ik_governed(
    req: IkRequest,
    state: tauri::State<'_, AppState>,
) -> Result<IkSolution, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    governed_request(model, req)
}

/// `solve_ik_governed` on a loaded model: the request checked, then solved.
fn governed_request(model: &Model, req: IkRequest) -> Result<IkSolution, String> {
    let frame = match req.frame {
        Some(name) => model
            .frame_id(&name)
            .ok_or_else(|| format!("unknown frame `{name}`"))?,
        None => model.tip_frame(),
    };
    if req.seed.len() != model.ndof {
        return Err(format!(
            "expected seed of length {}, got {}",
            model.ndof,
            req.seed.len()
        ));
    }
    if req
        .seed
        .iter()
        .chain(req.target.iter())
        .any(|x| !x.is_finite())
    {
        return Err("seed/target contains a non-finite value (NaN/Inf)".into());
    }
    let target = se3_from_col_major(&req.target)?;
    if let Some(&i) = req.locked.iter().find(|&&i| i >= model.ndof) {
        return Err(format!("no joint {i} to lock"));
    }
    if (0..model.ndof).all(|i| req.locked.contains(&i)) {
        return Err("every joint locked: nothing can move".into());
    }
    Ok(governed_ik(
        model,
        frame,
        &target,
        &req.seed,
        &req.locked,
        req.position_first,
    ))
}

/// How much an orientation error weighs against a position error in a
/// `position_first` solve: 1 rad as much as 5 cm. Measured on the SO-101 with
/// its gripper locked (5 joints for a 6-D pose): a 10 cm sideways drag needs
/// the pan, which turns the tip; at weight 1 the tip follows 1 cm of the 10,
/// at 0.05 it follows within 3 mm, turned by just the pan's yaw.
const POSITION_FIRST_ROT_WEIGHT: f64 = 0.05;

/// The governed solve: 12 damped least-squares steps from `seed` (each at most
/// 0.3 rad on its largest joint), damping raised near a singularity, every
/// joint clamped to the model's limits. No restarts: the answer stays on the
/// seed's branch, as a real arm needs. Joints in `locked` keep their seed.
///
/// `position_first`: the error is the position (in the tip's frame) and the
/// orientation weighted by POSITION_FIRST_ROT_WEIGHT, so an arm with fewer
/// joints than a pose has (a 5-joint arm) puts its tip where it is dragged and
/// turns it as little as it can; `residual` is then the position error (m).
/// Otherwise the error is the pose's twist, as before.
fn governed_ik(
    model: &Model,
    frame: usize,
    target: &Se3,
    seed: &[f64],
    locked: &[usize],
    position_first: bool,
) -> IkSolution {
    let gov = SingularityGovernor::new(SingularityParams::default());
    let n = model.ndof;
    let mut q = seed.to_vec();
    let w = if position_first {
        POSITION_FIRST_ROT_WEIGHT
    } else {
        1.0
    };
    // the error at `q` (body frame, as the Jacobian) and its residual
    let error = |q: &[f64]| -> (DVector<f64>, f64) {
        let t_cur = fk_frame(model, q, frame);
        if position_first {
            // the position error seen from the tip, and the rotation still to turn
            let r = t_cur.0.rotation;
            let ep = r.inverse() * (target.0.translation.vector - t_cur.0.translation.vector);
            let er = (r.inverse() * target.0.rotation).scaled_axis() * w;
            let e = DVector::from_column_slice(&[ep.x, ep.y, ep.z, er.x, er.y, er.z]);
            (e, ep.norm())
        } else {
            let e_tw = Se3(t_cur.0.inverse() * target.0).log().0; // [v; ω]
            let e = DVector::from_iterator(6, e_tw.iter().copied());
            let r = e.norm();
            (e, r)
        }
    };
    let free: Vec<usize> = (0..n).filter(|i| !locked.contains(i)).collect();
    let (mut e, mut residual) = error(&q);
    for _ in 0..12 {
        if e.norm() < 1e-6 || free.is_empty() {
            break;
        }
        let (_, mut j) = jacobian(model, &q, frame, JacFrame::Body);
        // conditioning of the joints that move: a locked one's zero column
        // would read as a singularity and damp every step
        let sigma_min = if locked.is_empty() {
            Jacobian(j.clone())
        } else {
            let cols: Vec<_> = free.iter().map(|&i| j.column(i).into_owned()).collect();
            Jacobian(DMatrix::from_columns(&cols))
        }
        .analyze(&SingularityParams::default())
        .sigma_min;
        // a locked joint does not move: no column, so no step for it
        for &i in locked {
            j.column_mut(i).fill(0.0);
        }
        // the rotation rows at the rotation error's weight
        for r in 3..6 {
            j.row_mut(r).scale_mut(w);
        }
        let lambda2 = gov.damping_sq(sigma_min).max(1e-10); // C¹ ramp; floor keeps SPD
        let jt = j.transpose();
        let mut h = &jt * &j;
        for i in 0..n {
            h[(i, i)] += lambda2;
        }
        let g = &jt * &e;
        let mut dq = match Cholesky::new(h) {
            Some(c) => c.solve(&g),
            None => DVector::zeros(n),
        };
        let mx = dq.amax();
        if mx > 0.3 {
            dq *= 0.3 / mx;
        }
        for &i in &free {
            let (lo, hi) = model.limits.get(i).and_then(|l| *l).unwrap_or((-1e6, 1e6));
            q[i] = (q[i] + dq[i]).clamp(lo, hi);
        }
        // the residual is the answer's, not the last pose's before the step
        (e, residual) = error(&q);
    }
    IkSolution {
        success: residual < 1e-3,
        q,
        residual,
    }
}

// ===== Phase 3: motion planning + named poses =====

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TrajectoryDto {
    kind: String, // "moveJ" | "moveL" | "graph" | "replay"
    duration: f64,
    ndof: usize,
    dt: f64,
    times: Vec<f64>,
    q: Vec<Vec<f64>>,            // N x ndof — drives playback
    qd: Vec<Vec<f64>>,           // N x ndof
    tip_path: Vec<[f64; 3]>,     // URDF-world tip XYZ (frontend re-nests under DISPLAY_UP)
    frames: Vec<Vec<[f64; 16]>>, // N x nframes col-major — baked so playback is render-only
    /// false = best-effort prefix (Cartesian truncated at the wall).
    ok: bool,
    /// path fraction realized (1.0 = full).
    reached: f64,
    max_jerk_ratio: f64,
    /// compact cycle-time / conditioning / utilization readout for the panel.
    /// `None` for clips without motion-limit context (graph terminal clips).
    report: Option<TrajReportDto>,
    /// The recorded episode it replays.
    #[serde(skip_serializing_if = "Option::is_none")]
    episode: Option<EpisodeDto>,
}

/// Which episode a trajectory replays, and the task it showed.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EpisodeDto {
    index: usize,
    task: String,
}

/// Compact path-quality report riding on every planned trajectory (OLP table
/// stakes): cycle time, worst conditioning, worst limit utilization. Folded
/// from the engine's `path_report` over the same samples the DTO ships.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TrajReportDto {
    cycle_time: f64,
    min_sigma_min: f64,
    min_manipulability: f64,
    /// worst per-joint max|q̇|/vmax over the path (1.0 = at the limit).
    vel_util: f64,
    /// joint index of `vel_util`; -1 for a 0-DOF model.
    vel_util_joint: i64,
    acc_util: f64,
    acc_util_joint: i64,
    /// tightest distance to a position limit (rad|m); None = all unbounded.
    limit_margin: Option<f64>,
    limit_margin_joint: i64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct NamedPoseDto {
    name: String,
    q: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanMoveJReq {
    q_start: Vec<f64>,
    q_goal: Vec<f64>,
    dt: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanForArmReq {
    q_start: Vec<f64>,
    q_goal: Vec<f64>,
    /// The joints a run drives; the others stay where they start.
    drive: Vec<bool>,
    dt: Option<f64>,
    /// The arm session the plan is for: its soft limits bound the joints the
    /// plan drives, as its load will hold them.
    #[serde(default)]
    session_id: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanMoveLReq {
    q_start: Vec<f64>,
    target: [f64; 16],
    frame: Option<String>,
    dt: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanMoveToPoseReq {
    q_start: Vec<f64>,
    name: String,
    dt: Option<f64>,
}

/// Bake every frame's world matrix along the trajectory so the UI plays back
/// render-only (no per-frame engine round-trips). Uses the SAME FK as get_frames.
/// A sample period that can be sampled with: dt<=0/NaN would make the count
/// overflow or allocate unbounded.
fn sample_dt(dt: f64) -> f64 {
    if dt.is_finite() && dt > 1e-4 {
        dt.min(10.0)
    } else {
        0.02
    }
}

fn sample_to_dto(
    model: &Model,
    traj: &caliper::motion::Trajectory,
    dt: f64,
    tip: usize,
    kind: &str,
) -> Result<TrajectoryDto, String> {
    let dt = sample_dt(dt);
    let dur = traj.duration();
    let n = ((dur / dt).ceil() as usize).max(1) + 1;
    let mut times = vec![];
    let mut q = vec![];
    let mut qd = vec![];
    let mut qdd: Vec<Vec<f64>> = vec![];
    let mut tip_path = vec![];
    let mut frames = vec![];
    let mut max_jerk_ratio = 0.0f64;
    let lim = traj.limits();
    for k in 0..n {
        let t = (k as f64 * dt).min(dur);
        let s = traj.sample(t);
        times.push(t);
        frames.push(frames_at(model, &s.q));
        let tp = fk_frame(model, &s.q, tip).translation();
        tip_path.push([tp[0], tp[1], tp[2]]);
        if let Some(p) = qdd.last() {
            for (i, (&cur, &prev)) in s.qdd.iter().zip(p.iter()).enumerate() {
                let jerk = (cur - prev) / dt;
                max_jerk_ratio = max_jerk_ratio.max(jerk.abs() / lim.jmax[i]);
            }
        }
        q.push(s.q);
        qd.push(s.qd);
        qdd.push(s.qdd);
    }
    // fold the SAME sampled rows into the compact path report (engine math)
    let rep = path_report(
        model,
        tip,
        &PathRows {
            times: &times,
            q: &q,
            qd: &qd,
            qdd: &qdd,
        },
        &lim.vmax,
        &lim.amax,
    )
    .map_err(|e| format!("path report: {e}"))?;
    let (vel_util_joint, vel_util) = rep.worst_vel_utilization().map_or((-1, 0.0), pair_i64);
    let (acc_util_joint, acc_util) = rep.worst_acc_utilization().map_or((-1, 0.0), pair_i64);
    let (limit_margin_joint, limit_margin) = match rep.min_limit_margin() {
        Some((j, m)) => (j as i64, Some(m)),
        None => (-1, None),
    };
    let report = TrajReportDto {
        cycle_time: rep.cycle_time,
        min_sigma_min: rep.min_sigma_min,
        min_manipulability: rep.min_manipulability,
        vel_util,
        vel_util_joint,
        acc_util,
        acc_util_joint,
        limit_margin,
        limit_margin_joint,
    };
    Ok(TrajectoryDto {
        kind: kind.into(),
        duration: dur,
        ndof: traj.ndof(),
        dt,
        times,
        q,
        qd,
        tip_path,
        frames,
        ok: traj.completed,
        reached: traj.reached,
        max_jerk_ratio,
        report: Some(report),
        episode: None,
    })
}

/// `(joint, value)` → `(joint as i64, value)` for the DTO's -1 sentinel scheme.
fn pair_i64((j, v): (usize, f64)) -> (i64, f64) {
    (j as i64, v)
}

fn default_limits(model: &Model) -> Result<MotionLimits, String> {
    MotionLimits::from_model(model, &MotionLimitsConfig::default()).map_err(|e| e.to_string())
}

#[tauri::command]
fn plan_move_j(
    req: PlanMoveJReq,
    state: tauri::State<'_, AppState>,
) -> Result<TrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if req.q_start.len() != model.ndof || req.q_goal.len() != model.ndof {
        return Err(format!("expected {} joint values", model.ndof));
    }
    if req
        .q_start
        .iter()
        .chain(req.q_goal.iter())
        .any(|x| !x.is_finite())
    {
        return Err("q_start/q_goal contains a non-finite value".into());
    }
    let limits = default_limits(model)?;
    let traj = move_j(model, &req.q_start, &req.q_goal, &limits).map_err(|e| e.to_string())?;
    sample_to_dto(
        model,
        &traj,
        req.dt.unwrap_or(0.02),
        model.tip_frame(),
        "moveJ",
    )
}

/// Joint `j`'s limits 3° in, if it has limits that wide: where a plan keeps
/// it when no arm session says (the session's soft limits are at least as
/// far in, from the calibration's range too).
fn keep_inside(model: &Model, j: usize) -> Option<(f64, f64)> {
    let (lo, hi) = model.limits[j]?;
    let m = crate::hw_link::JOG_MARGIN_DEG.to_radians();
    (hi - lo > 2.0 * m).then_some((lo + m, hi - m))
}

/// Seeds tried in turn for a way around (each plan is the same every time).
const ARM_PLAN_SEEDS: [u64; 2] = [0xCA11, 0x5EED];

/// A plan for the connected arm (Motion's Plan and Plan home): the straight
/// joint move when it keeps the arm's rules (see [`path_collision`]), else a
/// way around under the same rules (each joint not driven held where it
/// starts), retimed and checked again as its load will check it. Where no way
/// around can help (the start, the goal itself, the robot's shapes), refused
/// as the load would refuse it. Off the main thread: a way around takes a
/// while.
#[tauri::command]
async fn plan_for_arm(req: PlanForArmReq, app: tauri::AppHandle) -> Result<TrajectoryDto, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let st = app.state::<AppState>();
        let model = {
            let guard = st.model.lock().map_err(|_| "state lock poisoned")?;
            guard.clone().ok_or("no robot loaded")?
        };
        // where the session's load holds the driven joints (none to ask: the
        // model's limits 3° in, and the load says the rest)
        let soft = req
            .session_id
            .and_then(|sid| crate::hw::soft_limits_of(&st, sid));
        logged(
            "plan_for_arm",
            plan_for_arm_on(&model, &req, soft.as_deref()),
        )
    })
    .await
    .map_err(|e| format!("the plan did not finish: {e}"))?
}

/// [`plan_for_arm`]'s work, its driven joints kept within `soft` (the arm
/// session's soft limits, one per joint), else within [`keep_inside`].
fn plan_for_arm_on(
    model: &Model,
    req: &PlanForArmReq,
    soft: Option<&[(f64, f64)]>,
) -> Result<TrajectoryDto, String> {
    let n = model.ndof;
    let soft = soft.filter(|s| s.len() == n);
    // where a driven joint is kept (never past the model's limits)
    let kept = |j: usize| match soft {
        Some(s) => {
            let (lo, hi) = s[j];
            Some(model.limits[j].map_or((lo, hi), |(a, b)| (lo.max(a), hi.min(b))))
        }
        None => keep_inside(model, j),
    };
    if req.q_start.len() != n || req.q_goal.len() != n || req.drive.len() != n {
        return Err(format!("expected {n} joint values"));
    }
    if !req.q_start.iter().chain(&req.q_goal).all(|x| x.is_finite()) {
        return Err("q_start/q_goal contains a non-finite value".into());
    }
    if let Some(j) = (0..n).find(|&j| !req.drive[j] && req.q_goal[j] != req.q_start[j]) {
        return Err(format!(
            "the plan moves joint {}, which it is not to drive",
            j + 1
        ));
    }
    // a start or goal past where a driven joint is kept: the load refuses
    // it (the start is the arm's reading), so it is said here, range and all
    for j in (0..n).filter(|&j| req.drive[j]) {
        let Some((lo, hi)) = kept(j) else { continue };
        let range = format!(
            "where a plan keeps it ({:.1}° to {:.1}°)",
            lo.to_degrees(),
            hi.to_degrees()
        );
        let (from, to) = (req.q_start[j], req.q_goal[j]);
        if !(lo..=hi).contains(&from) {
            return Err(format!(
                "joint {} reads {:.1}°, past {range}: jog it inward, then plan again",
                j + 1,
                from.to_degrees()
            ));
        }
        if !(lo..=hi).contains(&to) {
            return Err(format!(
                "the goal puts joint {} at {:.1}°, past {range}: pick another goal",
                j + 1,
                to.to_degrees()
            ));
        }
    }
    // a joint not driven, read past its limits: a plan holds it there, which
    // no move (straight or around) starts from
    for j in (0..n).filter(|&j| !req.drive[j]) {
        let Some((lo, hi)) = model.limits[j] else {
            continue;
        };
        let v = req.q_start[j];
        if !(lo..=hi).contains(&v) {
            return Err(format!(
                "joint {} reads {:.1}°, past its limit ({:.1}° to {:.1}°), where a plan would hold it: jog it in, then plan again",
                j + 1,
                v.to_degrees(),
                lo.to_degrees(),
                hi.to_degrees()
            ));
        }
    }
    let dt = sample_dt(req.dt.unwrap_or(0.02));
    let limits = default_limits(model)?;
    let tip = model.tip_frame();
    // each segment a straight line in joint space, stopping at its ends: a
    // plan between poses within the kept ranges stays within them
    let traj = move_j(model, &req.q_start, &req.q_goal, &limits).map_err(|e| e.to_string())?;
    let straight = sample_to_dto(model, &traj, dt, tip, "moveJ")?;
    let why = match path_collision(model, &straight.q) {
        Ok(()) => return Ok(straight),
        Err(e) => e,
    };
    // a way around helps only a path refused on its way
    if !why.starts_with("the plan takes") {
        return Err(why);
    }
    let rules = Arc::new(ArmRules::new(model)?);
    let close = rules.start(&req.q_start)?;
    // the goal itself refused: no way around helps
    if let Err(e) = rules.check(&req.q_goal, &mut close.clone(), "at its end") {
        return Err(format!("{e}: pick another goal"));
    }
    let mut last = String::new();
    for seed in ARM_PLAN_SEEDS {
        let cfg = PlannerConfig {
            seed,
            // as fine as the check: no joint moves more than 1° between two
            edge_resolution: 1f64.to_radians(),
            // a way around found takes up to ~2,600 (some 4 s in a release
            // build); one that is not there stops by about 7 s a seed
            max_iters: 5_000,
            ..PlannerConfig::default()
        };
        let (r, c) = (rules.clone(), close.clone());
        let mut planner = Planner::new(Arc::new(model.clone()), WorldScene::new(), cfg)
            .with_rule(move |q| r.check(q, &mut c.clone(), "").is_ok());
        for j in 0..n {
            planner = if !req.drive[j] {
                planner.holding_joint(j, req.q_start[j])
            } else if j == hw_link::GRIPPER {
                // no detour of its own: it may hold something
                let (a, b) = (req.q_start[j], req.q_goal[j]);
                planner.bounding_joint(j, a.min(b), a.max(b))
            } else if let Some((lo, hi)) = kept(j) {
                planner.bounding_joint(j, lo, hi)
            } else {
                Ok(planner)
            }
            .map_err(|e| e.to_string())?;
        }
        let path = match planner.plan(&req.q_start, &req.q_goal) {
            Ok(p) => p,
            Err(e) => {
                last = e.to_string();
                continue;
            }
        };
        let traj = retime_waypoints(&path, &limits, dt).map_err(|e| e.to_string())?;
        let around = sample_to_dto(model, &traj, dt, tip, "moveJ")?;
        match path_collision(model, &around.q) {
            Ok(()) => return Ok(around),
            Err(e) => last = e,
        }
    }
    Err(format!("{why}; no way around it was found ({last})"))
}

#[tauri::command]
fn plan_move_l(
    req: PlanMoveLReq,
    state: tauri::State<'_, AppState>,
) -> Result<TrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if req.q_start.len() != model.ndof {
        return Err(format!("expected {} joint values", model.ndof));
    }
    if req.q_start.iter().any(|x| !x.is_finite()) || req.target.iter().any(|x| !x.is_finite()) {
        return Err("q_start/target contains a non-finite value".into());
    }
    let frame = match req.frame {
        Some(name) => model
            .frame_id(&name)
            .ok_or_else(|| format!("unknown frame `{name}`"))?,
        None => model.tip_frame(),
    };
    let goal = se3_from_col_major(&req.target)?;
    let limits = default_limits(model)?;
    let opts = CartesianMoveOpts::defaults(limits);
    // best-effort: a truncated prefix returns Ok with ok:false; only hard errors Err.
    let traj = move_l(model, frame, &req.q_start, &goal, &opts).map_err(|e| e.to_string())?;
    sample_to_dto(
        model,
        &traj,
        req.dt.unwrap_or(0.02),
        model.tip_frame(),
        "moveL",
    )
}

#[tauri::command]
fn save_pose(name: String, q: Vec<f64>, state: tauri::State<'_, AppState>) -> Result<(), String> {
    save_pose_impl(name, q, &state)
}

fn save_pose_impl(name: String, q: Vec<f64>, state: &AppState) -> Result<(), String> {
    {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        let model = guard.as_ref().ok_or("no robot loaded")?;
        if q.len() != model.ndof {
            return Err(format!("expected {} joint values", model.ndof));
        }
        if q.iter().any(|x| !x.is_finite()) {
            return Err("pose contains a non-finite value (NaN/Inf)".into());
        }
    }
    state
        .poses
        .lock()
        .map_err(|_| "pose lock poisoned")?
        .upsert(name, q);
    persist_poses(state);
    Ok(())
}

#[tauri::command]
fn list_poses(state: tauri::State<'_, AppState>) -> Result<Vec<NamedPoseDto>, String> {
    Ok(state
        .poses
        .lock()
        .map_err(|_| "pose lock poisoned")?
        .list()
        .iter()
        .map(|p| NamedPoseDto {
            name: p.name.clone(),
            q: p.q.clone(),
        })
        .collect())
}

#[tauri::command]
fn delete_pose(name: String, state: tauri::State<'_, AppState>) -> Result<(), String> {
    delete_pose_impl(&name, &state)
}

fn delete_pose_impl(name: &str, state: &AppState) -> Result<(), String> {
    state
        .poses
        .lock()
        .map_err(|_| "pose lock poisoned")?
        .remove(name);
    persist_poses(state);
    Ok(())
}

/// Saved poses of every robot, keyed by the robot file's canonical path.
type PoseBook = std::collections::BTreeMap<String, Vec<caliper::motion::NamedPose>>;

/// Read the pose book; a missing file is an empty book. A file that does not
/// parse is an error, so a write never replaces poses it could not read.
fn read_pose_book(file: &Path) -> Result<PoseBook, String> {
    match std::fs::read_to_string(file) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("{} does not parse: {e}", file.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(PoseBook::new()),
        Err(e) => Err(format!("cannot read {}: {e}", file.display())),
    }
}

/// One robot's stored poses that still fit it (`ndof` values, all finite).
fn stored_poses(file: &Path, robot: &str, ndof: usize) -> Vec<caliper::motion::NamedPose> {
    match read_pose_book(file) {
        Ok(mut book) => book
            .remove(robot)
            .unwrap_or_default()
            .into_iter()
            .filter(|p| p.q.len() == ndof && p.q.iter().all(|x| x.is_finite()))
            .collect(),
        Err(e) => {
            log::warn!(target: "studio::cmd", "saved poses not restored: {e}");
            Vec::new()
        }
    }
}

/// Write the loaded robot's poses into the book (temp file + rename, so a
/// failed write leaves the previous book intact). Best-effort: the poses stay
/// in memory either way, a failure is logged.
fn persist_poses(state: &AppState) {
    let Some(file) = state.pose_file.lock().ok().and_then(|f| f.clone()) else {
        return;
    };
    let Some(robot) = state.robot_path.lock().ok().and_then(|r| r.clone()) else {
        return;
    };
    let poses = match state.poses.lock() {
        Ok(lib) => lib.list().to_vec(),
        Err(_) => return,
    };
    let result = read_pose_book(&file).and_then(|mut book| {
        if poses.is_empty() {
            book.remove(&robot);
        } else {
            book.insert(robot, poses);
        }
        let json = serde_json::to_string_pretty(&book).map_err(|e| e.to_string())?;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        write_replacing(&file, json.as_bytes()).map_err(|e| e.to_string())
    });
    if let Err(e) = result {
        log::warn!(target: "studio::cmd", "saved poses not written to disk: {e}");
    }
}

#[tauri::command]
fn plan_move_to_pose(
    req: PlanMoveToPoseReq,
    state: tauri::State<'_, AppState>,
) -> Result<TrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    // clone q_goal in a tight scope so we never hold both locks across planning.
    let q_goal = {
        let p = state.poses.lock().map_err(|_| "pose lock poisoned")?;
        p.get(&req.name)
            .ok_or_else(|| format!("unknown pose `{}`", req.name))?
            .q
            .clone()
    };
    if req.q_start.len() != model.ndof || q_goal.len() != model.ndof {
        return Err(format!("expected {} joint values", model.ndof));
    }
    if req
        .q_start
        .iter()
        .chain(q_goal.iter())
        .any(|x| !x.is_finite())
    {
        return Err("q_start/pose contains a non-finite value".into());
    }
    let limits = default_limits(model)?;
    let traj = move_j(model, &req.q_start, &q_goal, &limits).map_err(|e| e.to_string())?;
    sample_to_dto(
        model,
        &traj,
        req.dt.unwrap_or(0.02),
        model.tip_frame(),
        "moveJ",
    )
}

// ===== Phase 4: dynamics + gravity simulation =====

/// A baked gravity/torque rollout. Superset of TrajectoryDto so the frontend can
/// replay it through the SAME Phase-3 playback clock (baked frames, render-only).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SimTrajectoryDto {
    kind: String, // "sim"
    duration: f64,
    ndof: usize,
    dt: f64,
    times: Vec<f64>,
    q: Vec<Vec<f64>>,
    qd: Vec<Vec<f64>>,
    tip_path: Vec<[f64; 3]>,
    frames: Vec<Vec<[f64; 16]>>,
    energy: Vec<f64>,
    energy_drift: f64,
    settled: bool,
    gravity: [f64; 3],
    damping: f64,
    // playback-union fields so the frontend treats it as a TrajectoryDto:
    ok: bool,
    reached: f64,
    max_jerk_ratio: f64,
    // contact-sim extension (kind = "contact"; absent for builtin results):
    /// Per-prop world-pose tracks, aligned with `times`.
    #[serde(skip_serializing_if = "Option::is_none")]
    props: Option<Vec<PropTrackDto>>,
    /// MuJoCo contact count at each sample, aligned with `times`.
    #[serde(skip_serializing_if = "Option::is_none")]
    contacts: Option<Vec<u32>>,
    /// Contact stability lint (`C001`–`C003`) over the SAME rollout — present
    /// (possibly empty = clean) on contact bakes, absent on builtin results.
    #[serde(skip_serializing_if = "Option::is_none")]
    lint: Option<Vec<ContactLintDto>>,
}

/// One contact-stability finding surfaced to the Simulate panel — mirrors
/// `caliper_sim_mujoco::lint::LintFinding` with the code stringified.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ContactLintDto {
    /// Stable lint code (`"C001"` | `"C002"` | `"C003"`).
    code: String,
    /// Plain-English statement of what was measured.
    message: String,
    /// The concrete fix to try, most likely first.
    suggestion: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SimDropReq {
    q_start: Vec<f64>,
    tau: Option<Vec<f64>>,
    gravity: Option<[f64; 3]>,
    damping: Option<f64>,
    duration: Option<f64>,
    dt: Option<f64>,      // render dt
    step_dt: Option<f64>, // integrator dt
    settle: Option<bool>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DynamicsDto {
    tau: Vec<f64>,
    gravity_torque: Vec<f64>,
    mass_matrix: Option<Vec<Vec<f64>>>,
}

/// Bake a gravity/torque rollout into a render-only trajectory.
#[tauri::command]
fn sim_drop(
    req: SimDropReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    logged("sim_drop", sim_drop_impl(req, state))
}

fn sim_drop_impl(
    req: SimDropReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if !model.has_inertia {
        return Err(
            "this robot has no inertial data — load one with <inertial> (showcase6 or dyn_pendulum2)"
                .into(),
        );
    }
    let n = model.ndof;
    if req.q_start.len() != n {
        return Err(format!("expected {n} joint values"));
    }
    if req.q_start.iter().any(|x| !x.is_finite()) {
        return Err("q_start contains a non-finite value".into());
    }
    if let Some(g) = req.gravity {
        if g.iter().any(|x| !x.is_finite()) {
            return Err("gravity contains a non-finite value".into());
        }
    }
    let render_dt = req.dt.unwrap_or(0.02).clamp(1e-3, 0.1);
    let step_dt = req.step_dt.unwrap_or(1e-3).clamp(1e-4, render_dt);
    let duration = req.duration.unwrap_or(4.0).clamp(0.1, 30.0);
    let damping = req.damping.unwrap_or(0.0).max(0.0);
    let settle = req.settle.unwrap_or(true);

    // Clone the model into an Arc and release the state lock BEFORE the heavy
    // (up to ~30 s) rollout, so other commands aren't frozen.
    let arc = Arc::new(model.clone());
    drop(guard);
    let model: &Model = arc.as_ref();
    let mut sim = Simulator::new(arc.clone()).map_err(|e| e.to_string())?;
    sim.h_max = step_dt;
    sim.set_gravity(
        req.gravity
            .map(|g| Vector3::new(g[0], g[1], g[2]))
            .unwrap_or(GRAVITY_EARTH),
    );
    sim.set_damping(&vec![damping; n])
        .map_err(|e| e.to_string())?;
    if let Some(tau) = &req.tau {
        if tau.len() != n {
            return Err(format!("tau needs {n} values"));
        }
        sim.set_torque(tau).map_err(|e| e.to_string())?;
    }
    sim.reset_to(&req.q_start, &vec![0.0; n])
        .map_err(|e| e.to_string())?;

    let e0 = sim.total_energy();
    let nsamp = ((duration / render_dt).ceil() as usize).max(1);
    let mut times = vec![];
    let mut q = vec![];
    let mut qd = vec![];
    let mut tip_path = vec![];
    let mut frames = vec![];
    let mut energy = vec![];
    let mut settled = false;
    let mut record = |sim: &Simulator, t: f64| {
        let (fr, tp) = bake_frame_row(model, sim.q());
        times.push(t);
        q.push(sim.q().to_vec());
        qd.push(sim.qd().to_vec());
        tip_path.push(tp);
        frames.push(fr);
        energy.push(sim.total_energy());
    };
    record(&sim, 0.0);
    for _ in 0..nsamp {
        sim.step(render_dt)
            .map_err(|e| format!("simulation diverged: {e}"))?;
        let qdmax = sim.qd().iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        record(&sim, sim.time());
        if settle && damping > 0.0 && qdmax < 1e-3 && sim.time() > 0.1 {
            settled = true;
            break;
        }
    }
    let drift = (energy.last().copied().unwrap_or(e0) - e0).abs() / e0.abs().max(1e-6);
    Ok(SimTrajectoryDto {
        kind: "sim".into(),
        duration: *times.last().unwrap_or(&0.0),
        ndof: n,
        dt: render_dt,
        times,
        q,
        qd,
        tip_path,
        frames,
        energy,
        energy_drift: drift,
        settled,
        gravity: sim.gravity.into(),
        damping,
        ok: true,
        reached: 1.0,
        max_jerk_ratio: 0.0,
        props: None,
        contacts: None,
        lint: None,
    })
}

/// Inverse dynamics (+ optional mass matrix) at a configuration.
#[tauri::command]
fn dynamics_at(
    q: Vec<f64>,
    qd: Option<Vec<f64>>,
    qdd: Option<Vec<f64>>,
    gravity: Option<[f64; 3]>,
    mass_matrix: Option<bool>,
    state: tauri::State<'_, AppState>,
) -> Result<DynamicsDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if !model.has_inertia {
        return Err("robot has no inertial data".into());
    }
    let n = model.ndof;
    if q.len() != n {
        return Err(format!("expected {n} joint values"));
    }
    let qd = qd.unwrap_or_else(|| vec![0.0; n]);
    let qdd = qdd.unwrap_or_else(|| vec![0.0; n]);
    if q.iter()
        .chain(qd.iter())
        .chain(qdd.iter())
        .any(|x| !x.is_finite())
    {
        return Err("q/qd/qdd contains a non-finite value".into());
    }
    if let Some(a) = gravity {
        if a.iter().any(|x| !x.is_finite()) {
            return Err("gravity contains a non-finite value".into());
        }
    }
    let g = gravity
        .map(|a| Vector3::new(a[0], a[1], a[2]))
        .unwrap_or(GRAVITY_EARTH);
    let z = vec![0.0; n];
    let tau = caliper::dynamics::rnea(model, &q, &qd, &qdd, &g).map_err(|e| e.to_string())?;
    let gt = caliper::dynamics::rnea(model, &q, &z, &z, &g).map_err(|e| e.to_string())?;
    let mm = if mass_matrix.unwrap_or(false) {
        let m = caliper::dynamics::crba(model, &q).map_err(|e| e.to_string())?;
        Some(
            (0..m.nrows())
                .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
                .collect(),
        )
    } else {
        None
    };
    Ok(DynamicsDto {
        tau: tau.as_slice().to_vec(),
        gravity_torque: gt.as_slice().to_vec(),
        mass_matrix: mm,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ControlRunReq {
    q_start: Vec<f64>,
    goal: Vec<f64>,
    kp: Option<f64>,
    kd: Option<f64>,
    gravity: Option<[f64; 3]>,
    duration: Option<f64>,
    dt: Option<f64>, // render dt; control runs internally at 1 kHz
}

/// Drive the arm to `goal` with the computed-torque control loop, baking the
/// closed-loop motion into a render-only trajectory the frontend plays through
/// the SAME Phase-3 transport (kind = "control").
#[tauri::command]
fn control_run(
    req: ControlRunReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    logged("control_run", control_run_impl(req, state))
}

fn control_run_impl(
    req: ControlRunReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    if !model.has_inertia {
        return Err(
            "this robot has no inertial data — load one with <inertial> (showcase6 or dyn_pendulum2)"
                .into(),
        );
    }
    let n = model.ndof;
    if req.q_start.len() != n || req.goal.len() != n {
        return Err(format!("expected {n} joint values for q_start and goal"));
    }
    if req.q_start.iter().chain(&req.goal).any(|x| !x.is_finite()) {
        return Err("q_start/goal contains a non-finite value".into());
    }
    if let Some(g) = req.gravity {
        if g.iter().any(|x| !x.is_finite()) {
            return Err("gravity contains a non-finite value".into());
        }
    }
    let render_dt = req.dt.unwrap_or(0.02).clamp(2e-3, 0.1);
    let duration = req.duration.unwrap_or(3.0).clamp(0.1, 30.0);
    let kp = req.kp.unwrap_or(100.0);
    let kd = req.kd.unwrap_or(20.0);
    if !kp.is_finite() || !kd.is_finite() || kp < 0.0 || kd < 0.0 {
        return Err("kp/kd must be finite and non-negative".into());
    }
    let gravity = req
        .gravity
        .map(|g| Vector3::new(g[0], g[1], g[2]))
        .unwrap_or(GRAVITY_EARTH);

    // Clone the model into an Arc and release the state lock BEFORE the heavy
    // (up to ~30 s) closed-loop rollout, so other commands aren't frozen.
    let arc = Arc::new(model.clone());
    drop(guard);
    let model: &Model = arc.as_ref();
    let mut backend = PhysicsSimBackend::new(arc.clone()).map_err(|e| e.to_string())?;
    backend
        .set_state(&req.q_start, &vec![0.0; n])
        .map_err(|e| e.to_string())?;
    let ctrl_dt = 1e-3;
    let mut loopy = ControlLoop::new(backend, arc.clone(), ctrl_dt)
        .map_err(|e| e.to_string())?
        .with_gains(Gains::torque(kp, kd))
        .with_gravity(gravity);
    let mut sp = HoldSetpoint::new(req.goal.clone());
    let steps_per_sample = ((render_dt / ctrl_dt).round() as usize).max(1);
    let nsamp = ((duration / render_dt).ceil() as usize).max(1);

    let (mut times, mut qs, mut qds) = (vec![], vec![], vec![]);
    let (mut tip_path, mut frames, mut energy) = (vec![], vec![], vec![]);
    // sampler that does NOT capture the output vecs (so we can read them outside)
    #[allow(clippy::type_complexity)]
    let sample = |loopy: &mut ControlLoop<PhysicsSimBackend>| -> Result<
        (f64, Vec<f64>, Vec<f64>, [f64; 3], Vec<[f64; 16]>, f64),
        String,
    > {
        let q = loopy.backend().joint_positions();
        let qd = loopy
            .backend_mut()
            .read_state()
            .map_err(|e| e.to_string())?
            .qd_or_zero();
        let (fr, tp) = bake_frame_row(model, &q);
        let e = loopy.backend().sim().total_energy();
        Ok((loopy.time(), q, qd, tp, fr, e))
    };
    let (t, q, qd, tp, fr, e) = sample(&mut loopy)?;
    times.push(t);
    qs.push(q);
    qds.push(qd);
    tip_path.push(tp);
    frames.push(fr);
    energy.push(e);
    let mut settled = false;
    for _ in 0..nsamp {
        for _ in 0..steps_per_sample {
            loopy.step(&mut sp, None).map_err(|e| e.to_string())?;
        }
        let (t, q, qd, tp, fr, e) = sample(&mut loopy)?;
        let qdmax = qd.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        let qerr = q
            .iter()
            .zip(&req.goal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        times.push(t);
        qs.push(q);
        qds.push(qd);
        tip_path.push(tp);
        frames.push(fr);
        energy.push(e);
        if qdmax < 1e-3 && qerr < 1e-3 && loopy.time() > 0.1 {
            settled = true;
            break;
        }
    }
    let e0 = energy.first().copied().unwrap_or(0.0);
    let drift = (energy.last().copied().unwrap_or(e0) - e0).abs() / e0.abs().max(1e-6);
    Ok(SimTrajectoryDto {
        kind: "control".into(),
        duration: *times.last().unwrap_or(&0.0),
        ndof: n,
        dt: render_dt,
        times,
        q: qs,
        qd: qds,
        tip_path,
        frames,
        energy,
        energy_drift: drift,
        settled,
        gravity: gravity.into(),
        damping: 0.0,
        ok: true,
        reached: 1.0,
        max_jerk_ratio: 0.0,
        props: None,
        contacts: None,
        lint: None,
    })
}

// ===== contact sim (MuJoCo, cargo feature `mujoco` — default OFF) =====
//
// The feature stays OFF in release bundles: mujoco-rs links a SHARED
// libmujoco we do not bundle (dylib-in-.app shipping unsolved — see
// Cargo.toml). Everything below is graceful without it: `sim_engines` omits
// "mujoco" (the FE hides the toggle) and `sim_contact_run` returns a clear Err.

/// One free-floating prop in a contact-sim request. `kind` selects the size
/// fields exactly like `VisualDto`: box → `half_extents`; sphere → `radius`;
/// cylinder → `radius` + `length` (FULL length, Z-aligned).
///
/// Serializable as well as deserializable, because `task_open` hands the props
/// of a `*.caliper-task.json` back to the frontend in this exact shape — the
/// scene the FE would have built by hand, so a task simply pre-fills the prop
/// editor and `live_start` takes it back unchanged.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(not(feature = "mujoco"), allow(dead_code))]
struct PropDto {
    name: String,
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    half_extents: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    radius: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    length: Option<f64>,
    /// Initial world position of the primitive's center.
    pos: [f64; 3],
    /// Initial world orientation, w-first (MJCF order); `None` = identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quat: Option<[f64; 4]>,
    /// Mass in kg (default 0.1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mass: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rgba: Option<[f32; 4]>,
    /// Contact material for THIS prop: a preset name (`"wood"`) or the raw
    /// `{solref, solimp, friction}` knobs — the same two forms a task file and
    /// the python `material=` kwarg accept. Absent = MuJoCo's defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    material: Option<caliper_sim_mujoco::task::MaterialSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(not(feature = "mujoco"), allow(dead_code))]
struct SimContactReq {
    q0: Vec<f64>,
    /// "drop" (passive, zero torque) | "hold" (computed-torque hold at q0) |
    /// "drive_to" (computed-torque toward `target`).
    mode: String,
    target: Option<Vec<f64>>,
    #[serde(default)]
    props: Vec<PropDto>,
    duration_s: Option<f64>,
    fps: Option<f64>,
    /// Ground plane height (default 0.0).
    ground: Option<f64>,
    kp: Option<f64>,
    kd: Option<f64>,
}

/// Baked world-pose track of one prop, echoing its shape/color so the renderer
/// draws it without re-deriving anything. `frames[k]` (aligned with the parent
/// DTO's `times[k]`) = `[x, y, z, qw, qx, qy, qz]`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PropTrackDto {
    name: String,
    kind: String,
    half_extents: Option<[f64; 3]>,
    radius: Option<f64>,
    length: Option<f64>,
    rgba: Option<[f32; 4]>,
    frames: Vec<[f64; 7]>,
}

/// Simulation engines this build can run: always `["builtin"]`, plus
/// `"mujoco"` iff compiled with `--features mujoco`. The frontend uses this
/// to show/hide the contact-sim controls — a missing engine is graceful.
#[tauri::command]
fn sim_engines() -> Vec<String> {
    let mut engines = vec!["builtin".to_string()];
    if cfg!(feature = "mujoco") {
        engines.push("mujoco".to_string());
    }
    engines
}

/// Contact simulation (MuJoCo): drop/hold/drive_to with free props on a ground
/// plane, baked into the SAME render-only SimTrajectoryDto transport
/// (kind = "contact") extended with per-frame prop poses + contact counts.
#[tauri::command]
fn sim_contact_run(
    req: SimContactReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    logged("sim_contact_run", sim_contact_run_impl(req, state))
}

#[cfg(not(feature = "mujoco"))]
fn sim_contact_run_impl(
    _req: SimContactReq,
    _state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    Err("contact sim not compiled — build studio with --features mujoco".into())
}

#[cfg(feature = "mujoco")]
fn sim_contact_run_impl(
    req: SimContactReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    // Clone the model into an Arc and release the state lock BEFORE the heavy
    // rollout, so other commands aren't frozen (same idiom as sim_drop).
    let arc = Arc::new(model.clone());
    drop(guard);
    sim_contact_run_on(arc, req)
}

/// Wire prop → engine PropSpec (validation of dimensions/mass/quat lives in
/// the generator, which rejects bad specs loudly before MuJoCo sees them).
#[cfg(feature = "mujoco")]
fn prop_spec(p: &PropDto) -> Result<caliper_sim_mujoco::mjcf::PropSpec, String> {
    use caliper_sim_mujoco::mjcf::PropShape;
    let shape = match p.kind.as_str() {
        "box" => PropShape::Box {
            half: p
                .half_extents
                .ok_or_else(|| format!("prop `{}`: box needs halfExtents", p.name))?,
        },
        "sphere" => PropShape::Sphere {
            r: p.radius
                .ok_or_else(|| format!("prop `{}`: sphere needs radius", p.name))?,
        },
        "cylinder" => PropShape::Cylinder {
            r: p.radius
                .ok_or_else(|| format!("prop `{}`: cylinder needs radius", p.name))?,
            h: p.length
                .ok_or_else(|| format!("prop `{}`: cylinder needs length", p.name))?,
        },
        k => {
            return Err(format!(
                "prop `{}`: unknown kind `{k}` (box|sphere|cylinder)",
                p.name
            ));
        }
    };
    Ok(caliper_sim_mujoco::mjcf::PropSpec {
        name: p.name.clone(),
        shape,
        pos: p.pos,
        quat: p.quat,
        mass: p.mass.unwrap_or(0.1),
        rgba: p.rgba,
        // A prop's own contact material, when it carries one (a task file's
        // `material`, or the prop editor's preset picker). Value errors —
        // non-finite knobs, impedance out of range — are rejected by the
        // generator's `ContactMaterial` validation, not by a copy of it here.
        material: p
            .material
            .as_ref()
            .map(caliper_sim_mujoco::task::MaterialSpec::to_contact_material)
            .transpose()
            .map_err(|e| format!("prop `{}`: {e}", p.name))?,
    })
}

/// Testable core of `sim_contact_run` (no tauri::State so tests can drive it).
#[cfg(feature = "mujoco")]
fn sim_contact_run_on(arc: Arc<Model>, req: SimContactReq) -> Result<SimTrajectoryDto, String> {
    use caliper_sim_mujoco::lint::{classify_stability, LintOptions, StabilityTrace};
    use caliper_sim_mujoco::mjcf::MjcfOptions;
    use caliper_sim_mujoco::{MujocoBackend, MujocoSim};

    let model: &Model = arc.as_ref();
    if !model.has_inertia {
        return Err(
            "this robot has no inertial data — load one with <inertial> (showcase6 or dyn_pendulum2)"
                .into(),
        );
    }
    let n = model.ndof;
    if req.q0.len() != n || !req.q0.iter().all(|x| x.is_finite()) {
        return Err(format!("q0 needs {n} finite values"));
    }
    let fps = req.fps.unwrap_or(50.0).clamp(1.0, 240.0);
    let duration = req.duration_s.unwrap_or(4.0).clamp(0.1, 30.0);
    let ground = req.ground.unwrap_or(0.0);
    if !ground.is_finite() {
        return Err("ground must be finite".into());
    }
    let kp = req.kp.unwrap_or(100.0);
    let kd = req.kd.unwrap_or(20.0);
    if !kp.is_finite() || !kd.is_finite() || kp < 0.0 || kd < 0.0 {
        return Err("kp/kd must be finite and non-negative".into());
    }
    // hold = drive to the start pose itself; drive_to needs an explicit target.
    let goal = match req.mode.as_str() {
        "drop" => None,
        "hold" => Some(req.q0.clone()),
        "drive_to" => {
            let t = req.target.as_ref().ok_or("drive_to needs a target")?;
            if t.len() != n || !t.iter().all(|x| x.is_finite()) {
                return Err(format!("target needs {n} finite values"));
            }
            Some(t.clone())
        }
        m => return Err(format!("unknown mode `{m}` (drop|hold|drive_to)")),
    };
    let specs = req
        .props
        .iter()
        .map(prop_spec)
        .collect::<Result<Vec<_>, _>>()?;
    let opt = MjcfOptions {
        ground_plane: Some(ground),
        props: specs,
        ..Default::default() // torque-direct, Earth gravity, 1 ms timestep
    };

    // Render cadence: an INTEGER number of sim steps per baked frame, so the
    // MuJoCo clock and the sample clock can never drift apart.
    let h = opt.timestep;
    let spp = ((1.0 / fps / h).round() as usize).max(1);
    let render_dt = spp as f64 * h;
    let nsamp = ((duration / render_dt).ceil() as usize).max(1);

    struct Bake {
        times: Vec<f64>,
        q: Vec<Vec<f64>>,
        qd: Vec<Vec<f64>>,
        tip_path: Vec<[f64; 3]>,
        frames: Vec<Vec<[f64; 16]>>,
        contacts: Vec<u32>,
        prop_frames: Vec<Vec<[f64; 7]>>,
    }
    let mut bake = Bake {
        times: vec![],
        q: vec![],
        qd: vec![],
        tip_path: vec![],
        frames: vec![],
        contacts: vec![],
        prop_frames: vec![Vec::new(); req.props.len()],
    };
    let record = |bake: &mut Bake, sim: &MujocoSim, t: f64| {
        let q = sim.qpos();
        let qd = sim.qvel();
        let (fr, tp) = bake_frame_row(model, &q);
        bake.times.push(t);
        bake.q.push(q);
        bake.qd.push(qd);
        bake.tip_path.push(tp);
        bake.frames.push(fr);
        bake.contacts.push(sim.ncon() as u32);
        for (i, (_, p, qt)) in sim.prop_poses().into_iter().enumerate() {
            bake.prop_frames[i].push([p[0], p[1], p[2], qt[0], qt[1], qt[2], qt[3]]);
        }
    };

    // Contact stability lint (C001–C003) rides the SAME rollout: a per-step
    // trace is recorded while baking and classified afterwards (the pure
    // classifier — no second rollout, the backend keeps owning the live sim).
    // The settle window is capped at half the rollout so short runs still get
    // an observe window instead of a vacuously clean lint.
    let lint_opts = LintOptions::default();
    let settle_steps = ((lint_opts.settle_duration / h).round() as usize).min(nsamp * spp / 2);
    let mut trace = StabilityTrace {
        h,
        ..Default::default()
    };
    let mut lint_step = 0usize;
    let mut observe = |trace: &mut StabilityTrace, sim: &MujocoSim| {
        if trace.nonfinite_at.is_some() {
            return;
        }
        let d = sim.mj_data();
        let qv = d.qvel();
        if !(d.qpos().iter().all(|x| x.is_finite()) && qv.iter().all(|x| x.is_finite())) {
            trace.nonfinite_at = Some(lint_step);
            return;
        }
        if lint_step >= settle_steps {
            trace
                .speeds
                .push(qv.iter().fold(0.0f64, |a, &v| a.max(v.abs())));
            trace
                .energies
                .push(0.5 * qv.iter().map(|v| v * v).sum::<f64>());
            trace.depths.push(
                sim.contacts()
                    .iter()
                    .fold(0.0f64, |a, c| a.max(c.depth.max(0.0))),
            );
            trace
                .normal_forces
                .push((0..sim.ncon()).map(|i| sim.contact_force(i)[0]).sum());
        }
        lint_step += 1;
    };

    let mut settled = false;
    match goal {
        // "drop": passive dynamics — step MuJoCo directly, zero torque.
        None => {
            let mut sim =
                MujocoSim::from_caliper_model_with(model, &opt).map_err(|e| e.to_string())?;
            sim.set_state(&req.q0, &vec![0.0; n])
                .map_err(|e| e.to_string())?;
            record(&mut bake, &sim, 0.0);
            for _ in 0..nsamp {
                for _ in 0..spp {
                    sim.step_once();
                    observe(&mut trace, &sim);
                }
                record(&mut bake, &sim, sim.time());
            }
        }
        // "hold"/"drive_to": the EXISTING computed-torque ControlLoop drives
        // the MuJoCo backend unchanged (same machinery as control_run).
        Some(goal) => {
            let mut backend =
                MujocoBackend::with_options(model, &opt).map_err(|e| e.to_string())?;
            backend
                .set_state(&req.q0, &vec![0.0; n])
                .map_err(|e| e.to_string())?;
            let mut loopy = ControlLoop::new(backend, arc.clone(), h)
                .map_err(|e| e.to_string())?
                .with_gains(Gains::torque(kp, kd));
            let mut sp = HoldSetpoint::new(goal.clone());
            record(&mut bake, loopy.backend().sim(), loopy.time());
            for _ in 0..nsamp {
                for _ in 0..spp {
                    loopy.step(&mut sp, None).map_err(|e| e.to_string())?;
                    observe(&mut trace, loopy.backend().sim());
                }
                record(&mut bake, loopy.backend().sim(), loopy.time());
                let q = bake.q.last().expect("just recorded");
                let qd = bake.qd.last().expect("just recorded");
                let qdmax = qd.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
                let qerr = q
                    .iter()
                    .zip(&goal)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                if qdmax < 1e-3 && qerr < 1e-3 && loopy.time() > 0.1 {
                    settled = true;
                    break;
                }
            }
        }
    }

    let prop_tracks: Vec<PropTrackDto> = req
        .props
        .iter()
        .zip(bake.prop_frames)
        .map(|(p, frames)| PropTrackDto {
            name: p.name.clone(),
            kind: p.kind.clone(),
            half_extents: p.half_extents,
            radius: p.radius,
            length: p.length,
            rgba: p.rgba,
            frames,
        })
        .collect();
    // MuJoCo energy accounting is not enabled — zeros keep the playback-union
    // shape without pretending to a drift number we did not measure.
    let energy = vec![0.0; bake.times.len()];
    let lint = classify_stability(&trace, &lint_opts)
        .into_iter()
        .map(|f| ContactLintDto {
            code: f.code.to_string(),
            message: f.message,
            suggestion: f.suggestion,
        })
        .collect();
    Ok(SimTrajectoryDto {
        kind: "contact".into(),
        duration: *bake.times.last().unwrap_or(&0.0),
        ndof: n,
        dt: render_dt,
        times: bake.times,
        q: bake.q,
        qd: bake.qd,
        tip_path: bake.tip_path,
        frames: bake.frames,
        energy,
        energy_drift: 0.0,
        settled,
        gravity: [0.0, 0.0, -9.81],
        damping: 0.0,
        ok: true,
        reached: 1.0,
        max_jerk_ratio: 0.0,
        props: Some(prop_tracks),
        contacts: Some(bake.contacts),
        lint: Some(lint),
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CollisionReq {
    q: Vec<f64>,
    ground: Option<f64>,
    margin: Option<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CollisionDto {
    collision: bool,
    /// Names of every link frame involved in a collision (for highlighting/labels).
    colliding_frames: Vec<String>,
    self_pairs: Vec<[String; 2]>,
    world_hits: Vec<String>,
    num_colliders: usize,
    uncovered_frames: usize,
}

/// Check self/world collisions at a configuration (passive overlay query).
#[tauri::command]
fn check_collision(
    req: CollisionReq,
    state: tauri::State<'_, AppState>,
) -> Result<CollisionDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    let n = model.ndof;
    if req.q.len() != n {
        return Err(format!("expected {n} joint values"));
    }
    if req.q.iter().any(|x| !x.is_finite()) {
        return Err("q contains a non-finite value".into());
    }
    let arc = Arc::new(model.clone());
    let mut scene = WorldScene::new();
    if let Some(z) = req.ground {
        if !z.is_finite() {
            return Err("ground must be finite".into());
        }
        scene = scene.with_ground(z);
    }
    let cm = CollisionModel::new(arc, scene, req.margin.unwrap_or(0.0).max(0.0));
    let rep = cm.query(&req.q).map_err(|e| e.to_string())?;
    let name = |f: usize| model.frame_name(f).to_string();
    Ok(CollisionDto {
        collision: rep.has_collision(),
        colliding_frames: rep.colliding_frames.iter().map(|&f| name(f)).collect(),
        self_pairs: rep
            .self_pairs
            .iter()
            .map(|&(a, b)| [name(a), name(b)])
            .collect(),
        world_hits: rep.world_hits.iter().map(|&f| name(f)).collect(),
        num_colliders: cm.num_colliders(),
        uncovered_frames: cm.uncovered_frames(),
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanRunReq {
    q_start: Vec<f64>,
    goal: Option<Vec<f64>>,
    target: Option<[f64; 12]>,
    ground: Option<f64>,
    boxes: Option<Vec<([f64; 3], [f64; 3])>>,
    seed: Option<u64>,
    dt: Option<f64>, // render dt
}

fn se3_from_12(t: &[f64; 12]) -> Result<Se3, String> {
    // reject non-finite BEFORE it reaches IK/SVD (a NaN target hangs golub-reinsch,
    // which in a command would deadlock the backend — the Phase-2 lesson).
    if !t.iter().all(|x| x.is_finite()) {
        return Err("target contains a non-finite value".into());
    }
    let rot = Matrix3::new(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]);
    let quat = rotation_from_matrix(&rot).map_err(|e| format!("target pose: {e}"))?;
    Ok(Se3(Isometry3::from_parts(
        Translation3::new(t[9], t[10], t[11]),
        quat,
    )))
}

/// The most poses a plan's path is checked at (one per degree of travel on
/// the joint moving farthest, and each pose where a joint turns back): past it
/// the plan is refused. A pose costs two queries, ~26 ms in a debug build, so
/// the most is about a minute (well under in a release build).
const PATH_CHECKS_MAX: f64 = 2_500.0;

/// How far apart a plan for the arm keeps its links, m (each link's shape
/// grows by half of it). A run may start 2° off its plan and lag up to 10°
/// behind it, so a path that only just clears contact is refused. A pair
/// already closer where the plan starts (the SO-101's wrist and moving jaw
/// always are, by design) is held to contact only, until the path parts it.
const SELF_MARGIN_M: f64 = 0.010;

/// Whether the arm stays clear of itself, and above the surface it stands on
/// (z = 0), along `samples`, straight between them: checked at the last, at
/// each pose where a joint turns back, and between at every degree of travel
/// (on the joint moving farthest), however the plan's poses are spaced. Its
/// links keep [`SELF_MARGIN_M`] apart; only the base (fixed to the world) may
/// be on the surface. A robot whose collision shapes did not all load is
/// refused. Names the first pose in collision.
pub(crate) fn path_collision(model: &Model, samples: &[Vec<f64>]) -> Result<(), String> {
    let n = model.ndof;
    for (k, q) in samples.iter().enumerate() {
        if q.len() != n || !q.iter().all(|x| x.is_finite()) {
            return Err(format!("the plan's pose {k} is not {n} joint values"));
        }
    }
    let Some(first) = samples.first() else {
        return Ok(());
    };
    let step = 1f64.to_radians();
    let travel: f64 = samples.windows(2).map(|w| farthest(&w[0], &w[1])).sum();
    let turns = turn_poses(samples);
    let checks = (travel / step).floor() + turns.len() as f64 + 2.0;
    if checks > PATH_CHECKS_MAX {
        return Err(format!(
            "the plan is too long to check for collisions ({checks:.0} poses, {PATH_CHECKS_MAX:.0} at most)"
        ));
    }
    let rules = ArmRules::new(model)?;
    // already close where the plan starts (the arm is there): held to contact
    // only, until they part (checked in path order)
    let mut close = rules.start(first)?;
    for (q, at) in path_poses(samples, &turns, step) {
        rules.check(&q, &mut close, &at)?;
    }
    Ok(())
}

/// Travel between two checks of a path with the gripper held open, rad (2°).
const ROOM_STEP: f64 = 2.0 * std::f64::consts::PI / 180.0;

/// How far open the gripper (joint `j`, closing towards smaller angles) may be held
/// by something at each pose of a plan, rad: with it no more open than that, the
/// rest of the path is clear, until the plan opens it as far itself.
/// [`path_collision`] has it as closed as the plan does, and a gripper that closed
/// on a thing is not. Tried in steps of 15° at most, up to the widest the plan has it.
pub(crate) fn gripper_room(
    model: &Model,
    samples: &[Vec<f64>],
    j: usize,
) -> Result<Vec<f64>, String> {
    let mut room: Vec<f64> = samples.iter().map(|q| q[j]).collect();
    let planned = room.clone();
    let lo = planned.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = planned.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let levels = ((hi - lo) / 15f64.to_radians()).ceil();
    // (a plan that leaves the gripper where it is)
    if samples.len() < 2 || levels < 1.0 {
        return Ok(room);
    }
    let rules = ArmRules::new(model)?;
    // (each pose's room goes up to the last of the openings that are clear in a row)
    let mut clear = vec![true; samples.len()];
    for i in 1..=levels as usize {
        let open = lo + (hi - lo) * i as f64 / levels;
        let held: Vec<Vec<f64>> = samples
            .iter()
            .map(|q| {
                let mut q = q.clone();
                q[j] = q[j].max(open);
                q
            })
            .collect();
        let mut hits = vec![false; samples.len()];
        // travel since the last check, the pose it was at, and the links near then
        let (mut since, mut checked, mut close) = (f64::INFINITY, 0, None);
        for k in 0..samples.len() - 1 {
            if planned[k] >= open && planned[k + 1] >= open {
                (since, close) = (f64::INFINITY, None); // as the plan has it: checked
                continue;
            }
            let near = match &mut close {
                Some(near) => near,
                None => {
                    checked = k;
                    match rules.start(&held[k]) {
                        Ok(near) => close.insert(near),
                        Err(_) => {
                            hits[k] = true;
                            close.insert(HashSet::new())
                        }
                    }
                }
            };
            let travel = farthest(&held[k], &held[k + 1]);
            let parts = (travel / ROOM_STEP).ceil().max(1.0);
            for part in 1..=parts as usize {
                since += travel / parts;
                let last = k + 2 == samples.len() && part == parts as usize;
                if since < ROOM_STEP && !last {
                    continue;
                }
                since = 0.0;
                let f = part as f64 / parts;
                let q: Vec<f64> = held[k]
                    .iter()
                    .zip(&held[k + 1])
                    .map(|(a, b)| a + (b - a) * f)
                    .collect();
                if rules.check(&q, near, "").is_err() {
                    hits[checked..=k + 1].fill(true);
                }
                checked = k;
            }
        }
        let mut ahead = true;
        for k in (0..samples.len()).rev() {
            if planned[k] >= open {
                ahead = !hits[k];
                continue;
            }
            ahead &= !hits[k];
            clear[k] &= ahead;
            if clear[k] {
                room[k] = open;
            }
        }
    }
    Ok(room)
}

/// The rules a plan for the arm keeps, pose by pose (see [`path_collision`]):
/// no contact with itself, every link that moves above the surface it stands
/// on (z = 0; the base stands on it), and links [`SELF_MARGIN_M`] apart.
pub(crate) struct ArmRules {
    model: Arc<Model>,
    /// Contact, the arm with itself and with the surface.
    cm: CollisionModel,
    /// Each shape grown by half the margin: a pair it finds is within it.
    wide: CollisionModel,
    /// The pairs looked up with [`cannot_touch_kept`], as found.
    apart: Mutex<std::collections::HashMap<(usize, usize), bool>>,
    /// What moves the arm, for the messages.
    who: &'static str,
}

impl ArmRules {
    /// Refused for a robot whose collision shapes did not all load (or that
    /// has none): nothing could be checked.
    pub(crate) fn new(model: &Model) -> Result<Self, String> {
        Self::with(model, 0.0, "plan")
    }

    /// For what a `who` asks for, which may go as far down as `floor`, m.
    pub(crate) fn with(model: &Model, floor: f64, who: &'static str) -> Result<Self, String> {
        let model = Arc::new(model.clone());
        let cm = CollisionModel::new(model.clone(), WorldScene::new().with_ground(floor), 0.0);
        if cm.num_colliders() == 0 {
            return Err(
                "the robot has no collision shapes, so a plan's path cannot be checked".into(),
            );
        }
        if let Some(&f) = model.dropped_collider_frames.first() {
            return Err(format!(
                "some of the robot's collision shapes did not load ({}'s), so a plan's path cannot be checked",
                model.frame_name(f)
            ));
        }
        let wide = CollisionModel::new(model.clone(), WorldScene::new(), SELF_MARGIN_M / 2.0);
        Ok(ArmRules {
            model,
            cm,
            wide,
            apart: Mutex::default(),
            who,
        })
    }

    fn name(&self, f: usize) -> String {
        self.model.frame_name(f).to_string()
    }

    fn again(&self) -> &'static str {
        if self.who == "plan" {
            "plan"
        } else {
            "try"
        }
    }

    /// Links `a` and `b` cannot touch at all (see [`cannot_touch`]).
    fn apart(&self, (a, b): (usize, usize)) -> bool {
        let lock = || self.apart.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&v) = lock().get(&(a, b)) {
            return v;
        }
        // worked out with the map free (see [`cannot_touch_kept`])
        let v = cannot_touch_kept(&self.model, a, b);
        lock().insert((a, b), v);
        v
    }

    /// A link that moves: the base is fixed to the world and stands on the
    /// surface.
    fn moving(&self, f: usize) -> bool {
        self.model.frames[f].anchor.is_some()
    }

    /// Where a plan starts is where the arm is: that pose touching itself, or
    /// with a link below the surface, is the arm's reading (to jog clear
    /// first), not something the plan does. The pairs already within the
    /// margin there, to be held to contact only while they stay so.
    pub(crate) fn start(&self, q: &[f64]) -> Result<HashSet<(usize, usize)>, String> {
        let start = self.cm.query(q).map_err(|e| e.to_string())?;
        if let Some(&(a, b)) = start.self_pairs.first() {
            return Err(format!(
                "the arm reads as touching itself where the {0} starts ({1} and {2}): jog it clear, then {3} again",
                self.who,
                self.name(a),
                self.name(b),
                self.again()
            ));
        }
        if let Some(&f) = start.world_hits.iter().find(|&&f| self.moving(f)) {
            return Err(format!(
                "the arm reads as below the surface it stands on where the {0} starts ({1}): jog it up, then {2} again",
                self.who,
                self.name(f),
                self.again()
            ));
        }
        let near = self.wide.query(q).map_err(|e| e.to_string())?;
        Ok(near.self_pairs.into_iter().collect())
    }

    /// Pose `q` (said as `at`) against the rules, the pairs in `close` held
    /// to contact only; those no longer within the margin leave `close`.
    pub(crate) fn check(
        &self,
        q: &[f64],
        close: &mut HashSet<(usize, usize)>,
        at: &str,
    ) -> Result<(), String> {
        self.touches(q, at)?;
        let near = self.wide.query(q).map_err(|e| e.to_string())?;
        close.retain(|p| near.self_pairs.contains(p));
        // pairs that cannot touch, as worked out over the joints' limits:
        // held to contact only, wherever it starts, but only where those
        // joints are within them (a joint a plan does not drive is where the
        // arm reads it, which may be past them)
        let held = |p: &(usize, usize)| {
            close.contains(p) || (self.apart(*p) && within_limits_between(&self.model, p.0, p.1, q))
        };
        match near.self_pairs.iter().find(|p| !held(p)) {
            Some(&(a, b)) => Err(format!(
                "the {} takes {} within {:.0} mm of {} ({at})",
                self.who,
                self.name(a),
                SELF_MARGIN_M * 1000.0,
                self.name(b)
            )),
            None => Ok(()),
        }
    }

    /// Pose `q` (said as `at`) against contact alone, with the arm itself and the surface.
    pub(crate) fn touches(&self, q: &[f64], at: &str) -> Result<(), String> {
        let rep = self.cm.query(q).map_err(|e| e.to_string())?;
        if let Some(&(a, b)) = rep.self_pairs.first() {
            return Err(format!(
                "the {} takes the arm into itself ({} and {}, {at})",
                self.who,
                self.name(a),
                self.name(b)
            ));
        }
        if let Some(&f) = rep.world_hits.iter().find(|&&f| self.moving(f)) {
            return Err(format!(
                "the {} takes {} below the surface the arm stands on ({at})",
                self.who,
                self.name(f)
            ));
        }
        Ok(())
    }
}

/// Whether links `a` and `b` cannot touch anywhere in the range of the joints
/// that move one against the other: at most two revolute joints with limits,
/// each sampled every degree or finer (see [`joint_step`]), each shape grown
/// 1 mm. The margin is there for
/// a run that lags or starts off: it cannot bring such a pair into contact.
/// The SO-101's wrist and moving jaw are one (across the wrist roll and the
/// gripper), within 10 mm for half the roll's range.
fn cannot_touch(model: &Model, a: usize, b: usize) -> bool {
    let Some(between) = joints_between(model, a, b) else {
        return false;
    };
    const GROWN: f64 = 0.001;
    let step = joint_step(model, a, b, &between, 2.0 * GROWN);
    if !(step.is_finite() && step > 0.0) {
        return false;
    }
    let mut ranges = vec![];
    let mut poses = 1.0;
    for &j in &between {
        match model.limits[j] {
            Some((lo, hi))
                if model.kind[j] == JointKind::Revolute
                    && lo.is_finite()
                    && hi.is_finite()
                    && lo <= hi =>
            {
                let n = ((hi - lo) / step).ceil().max(1.0);
                poses *= n + 1.0;
                ranges.push((lo, hi, n as usize))
            }
            _ => return false,
        }
    }
    // too many to look at: not worked out, so not held to contact only
    if poses > CANNOT_TOUCH_POSES_MAX {
        return false;
    }
    let mut two = model.clone();
    two.collision.retain(|g| g.frame == a || g.frame == b);
    let cm = CollisionModel::new(Arc::new(two), WorldScene::new(), GROWN);
    let at = |(lo, hi, n): (f64, f64, usize), i: usize| lo + (hi - lo) * i as f64 / n as f64;
    let mut q = vec![0.0; model.ndof];
    let (r0, r1) = (ranges[0], ranges.get(1).copied());
    // coarse to fine, each pose once: a contact, where there is one, shows
    // early
    for stride in [16, 8, 4, 2, 1] {
        for i in (0..=r0.2).step_by(stride) {
            for k in (0..=r1.map_or(0, |r| r.2)).step_by(stride) {
                if stride < 16 && i % (2 * stride) == 0 && k % (2 * stride) == 0 {
                    continue;
                }
                q[between[0]] = at(r0, i);
                if let Some(r) = r1 {
                    q[between[1]] = at(r, k);
                }
                if cm.query(&q).map_or(true, |r| !r.self_pairs.is_empty()) {
                    return false;
                }
            }
        }
    }
    true
}

/// The most poses [`cannot_touch`] looks at for a pair.
const CANNOT_TOUCH_POSES_MAX: f64 = 400_000.0;

/// A step for every joint in `between` (at most 1°) such that, from a pose
/// off the grid to the nearest on it (half a step on each joint), no point of
/// links `a` and `b` moves `gap` or more: a point r from a joint's axis
/// moves r·θ for θ of it. r is bounded from the zero pose: a shape's farthest
/// point from its own origin, plus that origin's distance from the joint
/// (through the joint after it on the same chain, which turns it about its
/// own axis).
fn joint_step(model: &Model, a: usize, b: usize, between: &[usize], gap: f64) -> f64 {
    let q0 = vec![0.0; model.ndof];
    let mut js = vec![Se3::identity(); model.ndof];
    fk_joints(model, &q0, &mut js);
    let origin = |j: usize| js[j].0.translation.vector;
    let moves = |j: usize, f: usize| {
        let mut k = model.frames[f].anchor;
        while let Some(x) = k {
            if x == j {
                return true;
            }
            k = model.parent[x];
        }
        false
    };
    // farthest a point of the shapes `j` turns is from `from`
    let reach = |j: usize, from: nalgebra::Vector3<f64>| {
        model
            .collision
            .iter()
            .filter(|g| (g.frame == a || g.frame == b) && moves(j, g.frame))
            .map(|g| {
                let c = (fk_frame(model, &q0, g.frame).0 * g.origin.0)
                    .translation
                    .vector;
                let r = shape_reach(&g.shape);
                (c - from).norm() + r
            })
            .fold(0.0, f64::max)
    };
    let mut sum = 0.0;
    for &j in between {
        // a joint after `j` on its chain turns the shapes too: through it
        let after = between.iter().copied().find(|&k| {
            k != j && model.parent[k].is_some() && {
                let mut x = model.parent[k];
                let mut found = false;
                while let Some(p) = x {
                    if p == j {
                        found = true;
                        break;
                    }
                    x = model.parent[p];
                }
                found
            }
        });
        sum += match after {
            Some(k) => (origin(k) - origin(j)).norm() + reach(k, origin(k)),
            None => reach(j, origin(j)),
        };
    }
    // Σ r·(step/2) < gap, with a tenth to spare
    if sum > 0.0 {
        (0.9 * 2.0 * gap / sum).min(1f64.to_radians())
    } else {
        1f64.to_radians()
    }
}

/// The farthest a point of `shape`, as collided, is from its own origin.
fn shape_reach(shape: &caliper::model::CollisionShape) -> f64 {
    use caliper::model::CollisionShape as S;
    match shape {
        S::Box { half } => half.norm(),
        S::Sphere { radius } => *radius,
        // collided as a box: its corner, not its rim
        S::Cylinder { radius, length } => radius.hypot(*radius).hypot(length / 2.0),
        S::Capsule { radius, length } => radius + length / 2.0,
        S::ConvexHull { points } => points.iter().map(|p| p.coords.norm()).fold(0.0, f64::max),
    }
}

/// [`cannot_touch`], worked out once per process for what it depends on
/// (the two links' shapes and where they sit, the joints between them): it
/// takes a while (under a second in a release build).
fn cannot_touch_kept(model: &Model, a: usize, b: usize) -> bool {
    use std::hash::{Hash, Hasher};
    type Kept = Mutex<std::collections::HashMap<u64, Arc<std::sync::OnceLock<bool>>>>;
    static KEPT: std::sync::OnceLock<Kept> = std::sync::OnceLock::new();
    let Some(between) = joints_between(model, a, b) else {
        return false;
    };
    let shapes: Vec<_> = model
        .collision
        .iter()
        .filter(|g| g.frame == a || g.frame == b)
        .map(|g| (g.frame == a, g))
        .collect();
    let joints: Vec<_> = between
        .iter()
        .map(|&j| {
            (
                model.kind[j],
                model.parent[j],
                &model.parent_to_joint[j],
                model.axis[j],
                model.limits[j],
            )
        })
        .collect();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!(
        "{between:?}{:?}{:?}{shapes:?}{joints:?}",
        model.frames[a], model.frames[b]
    )
    .hash(&mut h);
    let key = h.finish();
    // held while it is worked out: another asking for it waits, not twice
    // the map is held only to find the pair's cell: a pair being worked out
    // holds up only those asking for the same pair
    let cell = KEPT
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(key)
        .or_default()
        .clone();
    *cell.get_or_init(|| cannot_touch(model, a, b))
}

/// Whether, at `q`, every joint between links `a` and `b` is within the
/// limits [`cannot_touch`] samples.
fn within_limits_between(model: &Model, a: usize, b: usize, q: &[f64]) -> bool {
    joints_between(model, a, b).is_some_and(|js| {
        js.iter().all(|&j| {
            model.limits[j].is_some_and(|(lo, hi)| q.get(j).is_some_and(|x| (lo..=hi).contains(x)))
        })
    })
}

/// The joints that move link `b` against link `a` (on one chain or the
/// other, not both), if one or two.
fn joints_between(model: &Model, a: usize, b: usize) -> Option<Vec<usize>> {
    let chain = |f: usize| {
        let mut out = vec![];
        let mut j = model.frames[f].anchor;
        while let Some(k) = j {
            out.push(k);
            j = model.parent[k];
        }
        out
    };
    let (ca, cb) = (chain(a), chain(b));
    let between: Vec<usize> = ca
        .iter()
        .filter(|j| !cb.contains(j))
        .chain(cb.iter().filter(|j| !ca.contains(j)))
        .copied()
        .collect();
    (1..=2).contains(&between.len()).then_some(between)
}

/// The poses where a joint turns back: the farthest it goes, at both ends of
/// a pause there. A sub-degree excursion would otherwise fall between two
/// checks.
fn turn_poses(samples: &[Vec<f64>]) -> HashSet<usize> {
    let n = samples.first().map_or(0, Vec::len);
    let mut turns = HashSet::new();
    let mut dir = vec![0.0f64; n];
    let mut reached = vec![0usize; n];
    for k in 1..samples.len() {
        for j in 0..n {
            let m = samples[k][j] - samples[k - 1][j];
            if m != 0.0 {
                if dir[j] * m < 0.0 {
                    turns.insert(reached[j]);
                    turns.insert(k - 1);
                }
                dir[j] = m.signum();
                reached[j] = k;
            }
        }
    }
    turns
}

/// The poses a plan's path is checked at, in order, each named: one every
/// `step` of travel on the joint moving farthest (straight between the
/// plan's poses, so a joint moves at most `step` between two), each pose in
/// `turns` besides, and the last.
fn path_poses(samples: &[Vec<f64>], turns: &HashSet<usize>, step: f64) -> Vec<(Vec<f64>, String)> {
    let mut out = Vec::new();
    // travel since the last of the regular checks (a turn's is extra)
    let mut since = 0.0;
    for (k, w) in samples.windows(2).enumerate() {
        let d = farthest(&w[0], &w[1]);
        if d > 0.0 {
            let mut f = 0.0;
            while since + (1.0 - f) * d >= step {
                f += (step - since) / d;
                since = 0.0;
                let q: Vec<f64> = w[0]
                    .iter()
                    .zip(&w[1])
                    .map(|(a, b)| a + (b - a) * f)
                    .collect();
                out.push((q, format!("between its poses {k} and {}", k + 1)));
            }
            since += (1.0 - f) * d;
        }
        if turns.contains(&(k + 1)) {
            out.push((w[1].clone(), format!("at its pose {}", k + 1)));
        }
    }
    if let Some(last) = samples.last() {
        out.push((last.clone(), "at its end".into()));
    }
    out
}

/// How far the joint moving farthest goes from `a` to `b`.
fn farthest(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (y - x).abs())
        .fold(0.0, f64::max)
}

fn scene_from(ground: Option<f64>, boxes: Option<Vec<([f64; 3], [f64; 3])>>) -> WorldScene {
    let mut s = WorldScene::new();
    if let Some(z) = ground {
        s = s.with_ground(z);
    }
    for (c, h) in boxes.unwrap_or_default() {
        s = s.add_box(c, h);
    }
    s
}

/// Plan a collision-free path to a joint goal or Cartesian target, retime it, and
/// bake it into a render-only trajectory the frontend plays through the SAME
/// Phase-3 transport (kind = "plan").
#[tauri::command]
fn plan_run(
    req: PlanRunReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    logged("plan_run", plan_run_impl(req, state))
}

fn plan_run_impl(
    req: PlanRunReq,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    let n = model.ndof;
    if req.q_start.len() != n || !req.q_start.iter().all(|x| x.is_finite()) {
        return Err(format!("q_start needs {n} finite values"));
    }
    if req.goal.is_some() == req.target.is_some() {
        return Err("pass exactly one of goal / target".into());
    }
    let render_dt = req.dt.unwrap_or(0.02).clamp(2e-3, 0.1);
    let limits = MotionLimits::from_model(model, &MotionLimitsConfig::default())
        .map_err(|e| e.to_string())?;
    let arc = Arc::new(model.clone());
    let cfg = PlannerConfig {
        seed: req.seed.unwrap_or(0xCA11),
        ..PlannerConfig::default()
    };
    let planner = Planner::new(arc, scene_from(req.ground, req.boxes), cfg);

    let traj = if let Some(goal) = req.goal {
        if goal.len() != n {
            return Err(format!("goal needs {n} values"));
        }
        planner
            .plan_trajectory(&req.q_start, &goal, &limits, render_dt)
            .map_err(|e| e.to_string())?
    } else {
        let pose = se3_from_12(&req.target.unwrap())?;
        let f = model.tip_frame();
        let path = planner
            .plan_to_pose(&req.q_start, &pose, f, &req.q_start)
            .map_err(|e| e.to_string())?;
        retime_waypoints(&path, &limits, render_dt).map_err(|e| e.to_string())?
    };

    // bake the trajectory into a render-only clip (same shape as sim/control)
    let dur = traj.duration();
    let nsamp = ((dur / render_dt).ceil() as usize).max(1);
    let (mut times, mut q, mut qd) = (vec![], vec![], vec![]);
    let (mut tip_path, mut frames) = (vec![], vec![]);
    for k in 0..=nsamp {
        let t = (k as f64 * render_dt).min(dur);
        let s = traj.sample(t);
        let (fr, tp) = bake_frame_row(model, &s.q);
        times.push(t);
        q.push(s.q);
        qd.push(s.qd);
        tip_path.push(tp);
        frames.push(fr);
    }
    let energy = vec![0.0; times.len()];
    Ok(SimTrajectoryDto {
        kind: "plan".into(),
        duration: *times.last().unwrap_or(&0.0),
        ndof: n,
        dt: render_dt,
        times,
        q,
        qd,
        tip_path,
        frames,
        energy,
        energy_drift: 0.0,
        settled: true,
        gravity: [0.0, 0.0, -9.81],
        damping: 0.0,
        ok: true,
        reached: 1.0,
        max_jerk_ratio: 0.0,
        props: None,
        contacts: None,
        lint: None,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReachReq {
    target: [f64; 12],
    ground: Option<f64>,
    boxes: Option<Vec<([f64; 3], [f64; 3])>>,
    frame: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReachDto {
    status: String,
    residual: f64,
}

/// Collision-aware reachability of a Cartesian pose (Phase 6).
#[tauri::command]
fn reach_check(req: ReachReq, state: tauri::State<'_, AppState>) -> Result<ReachDto, String> {
    let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
    let model = guard.as_ref().ok_or("no robot loaded")?;
    let f = match &req.frame {
        None => model.tip_frame(),
        Some(name) => model
            .frame_id(name)
            .ok_or(format!("unknown frame `{name}`"))?,
    };
    let pose = se3_from_12(&req.target)?;
    let arc = Arc::new(model.clone());
    let rc = ReachChecker::new(
        arc,
        scene_from(req.ground, req.boxes),
        ReachConfig {
            frame: Some(f),
            ..ReachConfig::default()
        },
    );
    let v = rc.status(&pose);
    Ok(ReachDto {
        status: match v.status {
            ReachStatus::Reachable => "reachable",
            ReachStatus::Blocked => "blocked",
            ReachStatus::Unreachable => "unreachable",
        }
        .into(),
        residual: v.residual,
    })
}

// ===== task artifacts (`*.caliper-task.json`) =====

/// One target zone of a task, for the renderer and the task panel. Zones are
/// evaluator-side only — nothing is emitted into MJCF for them, so they never
/// collide and never appear in a dataset.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ZoneDto {
    name: String,
    center: [f64; 3],
    half: [f64; 3],
    /// Render hint (a translucent box); `null` = let the renderer choose.
    rgba: Option<[f32; 4]>,
}

/// The gripper override a task carries, in the same spelling `live_start`
/// takes (`gripperJoint` / `gripperClosed`).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TaskGripperDto {
    joint: Option<String>,
    closed: Option<String>,
}

/// An opened task: the robot is ALREADY LOADED into app state (same path
/// `robot_info` takes, so `get_frames` / `solve_ik` / `read_mesh` work
/// immediately), and everything else is the scene + verdict the FE needs to
/// paint the task and to start a live session from it.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TaskDto {
    name: String,
    /// Resolved robot path (the task file's `robot`, made absolute against the
    /// file's own directory).
    robot_path: String,
    /// The loaded robot, exactly as `robot_info` would have returned it.
    robot: RobotInfo,
    /// Start pose, when the task declares one (already length-checked against
    /// the robot).
    q0: Option<Vec<f64>>,
    /// Ground-plane height (the task's `scene.ground`, defaulted).
    ground: f64,
    /// Props in the `live_start` / `sim_contact_run` wire shape.
    props: Vec<PropDto>,
    zones: Vec<ZoneDto>,
    gripper: Option<TaskGripperDto>,
    /// The success predicate as raw JSON — hand it straight back to
    /// `live_start` (`success`) to have the live session judge it.
    success: Option<serde_json::Value>,
    /// The same predicate as one plain-English sentence, worded identically to
    /// the python eval report.
    success_description: Option<String>,
    horizon_s: Option<f64>,
    fps: Option<u32>,
}

/// Open a `*.caliper-task.json`: parse + validate it, LOAD its robot into app
/// state, and return the whole task for display.
///
/// Every deviation is loud: an unknown key, a success predicate naming a prop
/// the scene lacks, a `q0` that does not fit the robot, a zone reference with
/// no zone. A task that opens is a task that can be run.
#[tauri::command]
fn task_open(path: String, state: tauri::State<'_, AppState>) -> Result<TaskDto, String> {
    logged("task_open", task_open_impl(&path, &state))
}

/// Testable core of `task_open` (no `tauri::State`).
fn task_open_impl(path: &str, state: &AppState) -> Result<TaskDto, String> {
    use caliper_sim_mujoco::task::load_task;

    let spec = load_task(path).map_err(|e| e.to_string())?;
    let robot_path = spec.robot_path().display().to_string();
    // The robot goes through the ONE loader, so app state, the mesh allowlist
    // and the returned structure are exactly what `robot_info` produces.
    let robot = load_robot_into_state(&robot_path, state)
        .map_err(|e| format!("task `{}`: robot `{robot_path}`: {e}", spec.name))?;
    if let Some(q0) = &spec.q0 {
        if q0.len() != robot.ndof {
            return Err(format!(
                "task `{}`: q0 has {} values but `{}` has {} joints",
                spec.name,
                q0.len(),
                robot.name,
                robot.ndof
            ));
        }
    }
    let props = spec
        .scene
        .props
        .iter()
        .map(|p| PropDto {
            name: p.name.clone(),
            kind: p.kind.clone(),
            half_extents: p.half_extents,
            radius: p.radius,
            length: p.length,
            pos: p.pos,
            quat: p.quat,
            mass: p.mass,
            rgba: p.rgba,
            material: p.material.clone(),
        })
        .collect();
    let zones = spec
        .scene
        .zones
        .iter()
        .map(|z| ZoneDto {
            name: z.name.clone(),
            center: z.center,
            half: z.half,
            rgba: z.rgba,
        })
        .collect();
    log::info!(
        target: "studio::cmd",
        "task_open: '{}' robot='{}' props={} zones={} success={}",
        spec.name,
        robot_path,
        spec.scene.props.len(),
        spec.scene.zones.len(),
        spec.success.is_some()
    );
    Ok(TaskDto {
        name: spec.name.clone(),
        robot_path,
        robot,
        q0: spec.q0.clone(),
        ground: spec.scene.ground_height(),
        props,
        zones,
        gripper: spec.gripper.as_ref().map(|g| TaskGripperDto {
            joint: g.joint.clone(),
            closed: g.closed.clone(),
        }),
        success: spec.success.as_ref().map(|p| p.to_value()),
        success_description: spec.success.as_ref().map(|p| p.describe()),
        horizon_s: spec.horizon_s,
        fps: spec.fps,
    })
}

// ===== Phase 8: dataflow graph (caliper-graph executor) =====

/// One `Scope` series extracted from the graph run (camelCase for the FE).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ScopeDto {
    node_id: String,
    signal: String,
    t: Vec<f64>,
    y: Vec<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct NodeErrDto {
    node_id: String,
    message: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EdgeErrDto {
    edge_index: usize,
    message: String,
}

/// Validation diagnostics for the FE: an explicit `ok` flag plus the engine's
/// per-node / per-edge errors, topo order, and any cycle.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DiagnosticsDto {
    ok: bool,
    node_errors: Vec<NodeErrDto>,
    edge_errors: Vec<EdgeErrDto>,
    topo_order: Vec<String>,
    cycle: Vec<String>,
}

/// One output port's `{name, type}` (type ∈ config|pose|clip|report) — drives the
/// FE's edge value badges / handle colours.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PortSummaryDto {
    name: String,
    #[serde(rename = "type")]
    ty: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct NodeSummaryDto {
    id: String,
    out_ports: Vec<PortSummaryDto>,
}

/// Full result of `graph_run`: the (optional) terminal clip baked into the EXISTING
/// `TrajectoryDto` shape so the unchanged Transport/<Canvas> plays it, plus scope
/// series, validation diagnostics, and per-node out-port summaries.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GraphRunDto {
    trajectory: Option<TrajectoryDto>,
    scopes: Vec<ScopeDto>,
    diagnostics: DiagnosticsDto,
    node_summaries: Vec<NodeSummaryDto>,
}

fn port_type_str(t: caliper::graph::PortType) -> &'static str {
    match t {
        caliper::graph::PortType::Config => "config",
        caliper::graph::PortType::Pose => "pose",
        caliper::graph::PortType::Clip => "clip",
        caliper::graph::PortType::Report => "report",
    }
}

fn diag_to_dto(d: &caliper::graph::Diagnostics) -> DiagnosticsDto {
    DiagnosticsDto {
        ok: d.is_ok(),
        node_errors: d
            .node_errors
            .iter()
            .map(|e| NodeErrDto {
                node_id: e.node_id.clone(),
                message: e.message.clone(),
            })
            .collect(),
        edge_errors: d
            .edge_errors
            .iter()
            .map(|e| EdgeErrDto {
                edge_index: e.edge_index,
                message: e.message.clone(),
            })
            .collect(),
        topo_order: d.topo_order.clone(),
        cycle: d.cycle.clone(),
    }
}

/// Map a `GraphError` to a STRUCTURED string the FE can parse: the serde JSON of
/// the error (`{"kind":"validation","diagnostics":...}` or
/// `{"kind":"node","nodeId":...,"message":...}`), falling back to its Display.
fn graph_error_str(e: &caliper::graph::GraphError) -> String {
    serde_json::to_string(e).unwrap_or_else(|_| e.to_string())
}

/// Bake a face-neutral [`caliper::graph::ClipData`] into the EXISTING `TrajectoryDto`
/// shape: FK frames + tip XYZ per sample (same `bake_frame_row` the playback path
/// expects), so the FE plays the graph's terminal clip through the unchanged
/// Phase-3 transport (kind = "graph").
fn clip_to_trajectory(model: &Model, clip: &caliper::graph::ClipData) -> TrajectoryDto {
    let ndof = clip.qs.first().map(|r| r.len()).unwrap_or(model.ndof);
    let mut tip_path = Vec::with_capacity(clip.qs.len());
    let mut frames = Vec::with_capacity(clip.qs.len());
    for q in &clip.qs {
        let (fr, tp) = bake_frame_row(model, q);
        frames.push(fr);
        tip_path.push(tp);
    }
    let duration = clip.times.last().copied().unwrap_or(0.0);
    // the clip's longest step: a baked clip ends on a shorter one, and a
    // Sequence keeps each first clip's inside it (a run on the arm takes its
    // samples a dt apart, so a step taken longer is only slower)
    let dt = clip
        .times
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(0.0, f64::max);
    let dt = if dt > 0.0 {
        dt
    } else {
        caliper::graph::CLIP_DT
    };
    TrajectoryDto {
        kind: "graph".into(),
        duration,
        ndof,
        dt,
        times: clip.times.clone(),
        q: clip.qs.clone(),
        qd: clip.qds.clone(),
        tip_path,
        frames,
        ok: true,
        reached: 1.0,
        max_jerk_ratio: 0.0,
        // a graph clip carries no motion-limit context to report against
        report: None,
        episode: None,
    }
}

/// Recorded episode `index`, one pose per row at `fps`, as a trajectory: the shape a
/// graph's clip has (see [`clip_to_trajectory`]).
fn episode_to_trajectory(
    model: &Model,
    index: usize,
    task: String,
    q: Vec<Vec<f64>>,
    fps: u32,
) -> TrajectoryDto {
    TrajectoryDto {
        episode: Some(EpisodeDto { index, task }),
        ..rows_to_trajectory(model, "replay", q, f64::from(fps))
    }
}

/// One pose per row at `fps`, as a trajectory of `kind`.
fn rows_to_trajectory(model: &Model, kind: &str, q: Vec<Vec<f64>>, fps: f64) -> TrajectoryDto {
    let dt = 1.0 / fps;
    let mut qd: Vec<Vec<f64>> = q
        .windows(2)
        .map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| (b - a) / dt).collect())
        .collect();
    qd.push(vec![0.0; model.ndof]);
    let clip = caliper::graph::ClipData {
        times: (0..q.len()).map(|k| k as f64 * dt).collect(),
        qs: q,
        qds: qd,
    };
    TrajectoryDto {
        kind: kind.into(),
        dt,
        ..clip_to_trajectory(model, &clip)
    }
}

/// Run a `.caliper-graph.json` document against the loaded robot. Clones the model
/// under the state lock then RELEASES it before the (potentially heavy) run, bakes
/// the terminal clip into a render-only trajectory, and returns scopes +
/// diagnostics + per-node out-port summaries.
#[tauri::command]
fn graph_run(graph_json: String, state: tauri::State<'_, AppState>) -> Result<GraphRunDto, String> {
    logged("graph_run", graph_run_impl(graph_json, state))
}

fn graph_run_impl(
    graph_json: String,
    state: tauri::State<'_, AppState>,
) -> Result<GraphRunDto, String> {
    let doc: caliper::graph::GraphDoc =
        serde_json::from_str(&graph_json).map_err(|e| format!("invalid graph JSON: {e}"))?;

    // Clone the cached model and release the lock BEFORE running the graph.
    let model = {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        guard.as_ref().ok_or("no robot loaded")?.clone()
    };
    let robot = caliper::model::Robot {
        name: model.name.clone(),
        joint_names: model.joint_names.clone(),
        model,
    };

    // Per-node out-port summaries (independent of execution success) for edge badges.
    let node_summaries: Vec<NodeSummaryDto> = doc
        .nodes
        .iter()
        .map(|n| NodeSummaryDto {
            id: n.id.clone(),
            out_ports: n
                .kind
                .out_ports()
                .into_iter()
                .map(|p| PortSummaryDto {
                    name: p.name.to_string(),
                    ty: port_type_str(p.ty).to_string(),
                })
                .collect(),
        })
        .collect();

    let result = caliper::graph::run(&doc, &robot).map_err(|e| graph_error_str(&e))?;
    let trajectory = result
        .terminal_clip
        .as_ref()
        .map(|c| clip_to_trajectory(&robot.model, c));
    let scopes = result
        .scopes
        .iter()
        .map(|s| ScopeDto {
            node_id: s.node_id.clone(),
            signal: s.signal.clone(),
            t: s.t.clone(),
            y: s.y.clone(),
        })
        .collect();
    let diagnostics = diag_to_dto(&result.diagnostics);
    Ok(GraphRunDto {
        trajectory,
        scopes,
        diagnostics,
        node_summaries,
    })
}

/// Validate a `.caliper-graph.json` document against the loaded model (no run).
#[tauri::command]
fn graph_validate(
    graph_json: String,
    state: tauri::State<'_, AppState>,
) -> Result<DiagnosticsDto, String> {
    let doc: caliper::graph::GraphDoc =
        serde_json::from_str(&graph_json).map_err(|e| format!("invalid graph JSON: {e}"))?;
    let model = {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        guard.as_ref().ok_or("no robot loaded")?.clone()
    };
    Ok(diag_to_dto(&caliper::graph::validate(&doc, &model)))
}

// ----- graph persistence (.caliper-graph.json under the app data dir) -----

/// Sanitize a user-supplied graph name to a safe single-segment filename stem.
fn sanitize_name(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("graph name must not be empty".into());
    }
    let s: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let s = s.trim().to_string();
    if s.is_empty() {
        return Err("graph name must not be empty".into());
    }
    // If sanitizing replaced any character, append a short hash of the ORIGINAL so
    // distinct names (e.g. "a/b" vs "a.b") never collapse to the same file.
    if s == trimmed {
        Ok(s)
    } else {
        // FNV-1a 64-bit (no dep), truncated — deterministic per original name.
        let mut h: u64 = 0xcbf29ce484222325;
        for b in trimmed.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Ok(format!("{s}-{:08x}", (h & 0xffff_ffff)))
    }
}

/// `<app_data_dir>/graphs`, created if absent.
fn graphs_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("could not resolve app data dir: {e}"))?;
    let dir = base.join("graphs");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir)
}

/// Replace `path` with `bytes` without ever truncating the old file first: the
/// bytes go to `<name>.partial` in the same folder, then a rename swaps it in.
/// A failed write (disk full, permissions) leaves the previous file intact.
pub(crate) fn write_replacing(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".partial");
    let tmp = path.with_file_name(name);
    let written = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp); // our own temp, never the target
    }
    written
}

#[tauri::command]
fn save_graph(app: tauri::AppHandle, name: String, graph_json: String) -> Result<(), String> {
    // Reject garbage before persisting so list/load always round-trips a GraphDoc.
    let _doc: caliper::graph::GraphDoc =
        serde_json::from_str(&graph_json).map_err(|e| format!("invalid graph JSON: {e}"))?;
    let dir = graphs_dir(&app)?;
    let safe = sanitize_name(&name)?;
    let path = dir.join(format!("{safe}.caliper-graph.json"));
    write_replacing(&path, graph_json.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn load_graph(app: tauri::AppHandle, name: String) -> Result<String, String> {
    let dir = graphs_dir(&app)?;
    let safe = sanitize_name(&name)?;
    let path = dir.join(format!("{safe}.caliper-graph.json"));
    std::fs::read_to_string(&path).map_err(|e| format!("could not load graph `{name}`: {e}"))
}

#[tauri::command]
fn list_graphs(app: tauri::AppHandle) -> Result<Vec<String>, String> {
    let dir = graphs_dir(&app)?;
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let fname = entry.file_name();
        let fname = fname.to_string_lossy();
        if let Some(stem) = fname.strip_suffix(".caliper-graph.json") {
            out.push(stem.to_string());
        }
    }
    out.sort();
    Ok(out)
}

#[tauri::command]
fn delete_graph(app: tauri::AppHandle, name: String) -> Result<(), String> {
    let dir = graphs_dir(&app)?;
    let safe = sanitize_name(&name)?;
    let path = dir.join(format!("{safe}.caliper-graph.json"));
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

// ----- graph file export/import (paths come from the native save/open dialog) -----

/// Write a GraphDoc JSON to an explicit path picked in the native save dialog.
/// Same parse guard as `save_graph`, so an exported file always round-trips
/// through `load_graph_file`/`parseGraph`. This is NOT a generic write surface:
/// the only caller is the Export… flow and the payload must be a GraphDoc.
#[tauri::command]
fn save_graph_file(path: String, graph_json: String) -> Result<(), String> {
    let _doc: caliper::graph::GraphDoc =
        serde_json::from_str(&graph_json).map_err(|e| format!("invalid graph JSON: {e}"))?;
    write_replacing(std::path::Path::new(&path), graph_json.as_bytes())
        .map_err(|e| format!("could not write `{path}`: {e}"))
}

/// Read a graph file picked in the native open dialog, validating that it
/// parses as a GraphDoc BEFORE handing it to the frontend.
#[tauri::command]
fn load_graph_file(path: String) -> Result<String, String> {
    let json =
        std::fs::read_to_string(&path).map_err(|e| format!("could not read `{path}`: {e}"))?;
    let _doc: caliper::graph::GraphDoc =
        serde_json::from_str(&json).map_err(|e| format!("not a caliper graph file: {e}"))?;
    Ok(json)
}

// ----- verdict files (caliper-learn --json output; path comes from the dialog) -----

/// Verdict documents are kilobytes (an autopsy over a big dataset is tens of
/// them). The cap exists so a mis-picked multi-gigabyte JSON cannot be pulled
/// through the IPC bridge into the webview's memory.
const VERDICT_MAX_BYTES: u64 = 5 * 1024 * 1024;

/// Read a `caliper-learn` verdict JSON (`eval` / `autopsy` / `profile` /
/// `debug --json`) picked in the native open dialog, as TEXT.
///
/// Deliberately NOT a generic file reader: the path must end in `.json`, the
/// file must fit `VERDICT_MAX_BYTES`, and every read is logged. Nothing here
/// interprets the document — the frontend fingerprints and type-checks it
/// (`src/verdicts/verdicts.ts`), which is also what keeps this command from
/// having to track the python reporters' schemas.
#[tauri::command]
fn read_verdict_file(path: String) -> Result<String, String> {
    let p = std::path::Path::new(&path);
    if !p
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        return Err(format!(
            "not a .json file: `{path}` — verdicts are written by `caliper-learn … --json`"
        ));
    }
    let len = std::fs::metadata(p)
        .map_err(|e| format!("could not read `{path}`: {e}"))?
        .len();
    if len > VERDICT_MAX_BYTES {
        return Err(format!(
            "`{path}` is {:.1} MB — a verdict file is kilobytes; the limit is {} MB",
            len as f64 / (1024.0 * 1024.0),
            VERDICT_MAX_BYTES / (1024 * 1024)
        ));
    }
    let text = std::fs::read_to_string(p).map_err(|e| format!("could not read `{path}`: {e}"))?;
    log::info!(target: "studio::verdict", "read_verdict_file {path} ({len} bytes)");
    Ok(text)
}

// ----- dataset browser (LeRobotDataset v3.0; path comes from the native open dialog) -----

/// One episode row of the dataset table.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetEpisodeRow {
    index: usize,
    /// The episode's number in the dataset: `index`, unless the dataset was
    /// filtered and has gaps.
    number: i64,
    length: u64,
    tasks: Vec<String>,
    /// Free-form tags from the caliper sidecar (`meta/caliper_tags.json`).
    tags: Vec<String>,
    /// Episode duration in seconds (`length / fps`).
    duration_s: f64,
}

/// One user data feature (flat float32 vector) of the dataset.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetFeatureDto {
    name: String,
    dim: usize,
    /// Per-element names (joint names) when the dataset carries them.
    names: Option<Vec<String>>,
}

/// Summary DTO for the dataset browser: info fields + the episode table.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetSummary {
    /// Canonicalized dataset root (feed this back into the edit commands).
    path: String,
    fps: u32,
    robot_type: Option<String>,
    codebase_version: String,
    total_episodes: u64,
    total_frames: u64,
    total_tasks: u64,
    tasks: Vec<String>,
    features: Vec<DatasetFeatureDto>,
    /// Names of the dataset's `dtype: "image"` camera features (thumbnail
    /// strips fetch their frames via `dataset_episode_thumbs`).
    image_features: Vec<String>,
    episodes: Vec<DatasetEpisodeRow>,
}

/// One plotted feature of one episode: `series[dim][point]`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetChannel {
    name: String,
    series: Vec<Vec<f64>>,
}

/// Downsampled per-frame series of one episode, for plotting.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DatasetEpisodeSeries {
    episode: usize,
    /// Full (undecimated) frame count of the episode.
    length: usize,
    /// Decimation stride actually applied (1 = every frame).
    stride: usize,
    times: Vec<f64>,
    channels: Vec<DatasetChannel>,
}

/// Bookkeeping columns that some writers emit as `float32` vectors: they are
/// never a robot pose, so neither the feature list nor episode replay may pick
/// one up. MUST stay in lockstep with `INDEX_FEATURES` in
/// `apps/studio/src/data/episodes.ts` (the FE applies the same rule to decide
/// what a "replay on robot" button would play, and at what dimension).
const INDEX_FEATURES: [&str; 5] = [
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
];

/// lerobot's conventional proprioception feature — the recorded joint pose,
/// and therefore the first choice for replay.
const STATE_FEATURE: &str = "observation.state";

/// Replay cap. A clip bakes a full FK frame set per row (nframes × 16 f64), so
/// a long episode is tens of megabytes crossing the IPC bridge; past this the
/// command refuses instead of quietly truncating the take.
const MAX_CLIP_FRAMES: usize = 20_000;

/// Canonicalize + sanity-check a webview-supplied dataset path. Desktop trust
/// model (same as the graph file dialogs): the path comes from the native
/// open dialog, so beyond "resolves to a directory" no allowlist is needed.
fn dataset_dir(path: &str) -> Result<PathBuf, String> {
    let canon = std::fs::canonicalize(Path::new(path))
        .map_err(|e| format!("cannot resolve `{path}`: {e}"))?;
    if !canon.is_dir() {
        return Err(format!("`{path}` is not a directory"));
    }
    Ok(canon)
}

/// Open the dataset and build the browser summary (shared by every dataset
/// command so edits always return a fresh re-list).
fn dataset_summary_impl(root: &Path) -> Result<DatasetSummary, String> {
    let reader = caliper_dataset::DatasetReader::open(root).map_err(|e| e.to_string())?;
    let tags = caliper_dataset::edit::read_tags(root).map_err(|e| e.to_string())?;
    let info = reader.info();
    let fps = info.fps;
    let features = info
        .features
        .iter()
        .filter(|(name, f)| {
            f.dtype == "float32" && f.shape.len() == 1 && !INDEX_FEATURES.contains(&name.as_str())
        })
        .map(|(name, f)| DatasetFeatureDto {
            name: name.clone(),
            dim: f.shape.first().copied().unwrap_or(0) as usize,
            names: f.names.as_array().and_then(|a| {
                a.iter()
                    .map(|v| v.as_str().map(String::from))
                    .collect::<Option<Vec<_>>>()
            }),
        })
        .collect();
    let image_features: Vec<String> = info
        .features
        .iter()
        .filter(|(_, f)| f.dtype == "image")
        .map(|(name, _)| name.clone())
        .collect();
    let episodes = reader
        .episodes()
        .iter()
        .enumerate()
        .map(|(i, m)| DatasetEpisodeRow {
            index: i,
            number: m.episode_index,
            length: m.length,
            tasks: m.tasks.clone(),
            tags: tags.get(&(i as u64)).cloned().unwrap_or_default(),
            duration_s: m.length as f64 / f64::from(fps.max(1)),
        })
        .collect();
    Ok(DatasetSummary {
        path: root.display().to_string(),
        fps,
        robot_type: info.robot_type.clone(),
        codebase_version: info.codebase_version.clone(),
        total_episodes: info.total_episodes,
        total_frames: info.total_frames,
        total_tasks: info.total_tasks,
        tasks: reader.tasks().to_vec(),
        features,
        image_features,
        episodes,
    })
}

fn dataset_open_impl(path: &str) -> Result<DatasetSummary, String> {
    let root = dataset_dir(path)?;
    dataset_summary_impl(&root)
}

/// Open a LeRobotDataset v3.0 directory → summary + episode table.
#[tauri::command]
fn dataset_open(path: String) -> Result<DatasetSummary, String> {
    logged("dataset_open", dataset_open_impl(&path))
}

/// Per-feature per-dim plot series from raw episode rows, sampled at `picks`.
/// Every row of a feature must share the first row's dim — RAGGED rows (a
/// corrupt episode parquet) used to panic the command thread on `rows[i][d]`;
/// now they come back as a loud `Err`.
fn episode_channels(
    features: &std::collections::BTreeMap<String, Vec<Vec<f32>>>,
    picks: &[usize],
) -> Result<Vec<DatasetChannel>, String> {
    features
        .iter()
        .map(|(name, rows)| {
            let dim = rows.first().map_or(0, |r| r.len());
            if let Some((i, row)) = rows.iter().enumerate().find(|(_, r)| r.len() != dim) {
                return Err(format!(
                    "feature `{name}`: ragged rows (frame {i} has {} values, \
                     the first frame has {dim}) — the episode parquet is corrupt",
                    row.len()
                ));
            }
            let series = (0..dim)
                .map(|d| picks.iter().map(|&i| f64::from(rows[i][d])).collect())
                .collect();
            Ok(DatasetChannel {
                name: name.clone(),
                series,
            })
        })
        .collect()
}

fn dataset_episode_impl(
    path: &str,
    episode: usize,
    max_points: usize,
) -> Result<DatasetEpisodeSeries, String> {
    let root = dataset_dir(path)?;
    let reader = caliper_dataset::DatasetReader::open(&root).map_err(|e| e.to_string())?;
    let ep = reader.read_episode(episode).map_err(|e| e.to_string())?;
    let len = ep.len();
    let stride = len.div_ceil(max_points.max(2)).max(1);
    let picks: Vec<usize> = (0..len).step_by(stride).collect();
    let times: Vec<f64> = picks.iter().map(|&i| ep.timestamps[i]).collect();
    let channels = episode_channels(&ep.features, &picks)?;
    Ok(DatasetEpisodeSeries {
        episode,
        length: len,
        stride,
        times,
        channels,
    })
}

/// Per-feature per-dim series of one episode, decimated to <= `max_points`
/// frames for plotting (uniform stride; the tail may fall between strides,
/// which is fine at plot resolution).
#[tauri::command]
fn dataset_episode(
    path: String,
    episode: usize,
    max_points: usize,
) -> Result<DatasetEpisodeSeries, String> {
    logged(
        "dataset_episode",
        dataset_episode_impl(&path, episode, max_points),
    )
}

/// Evenly-spaced sample indices over `0..len`, endpoints included — MUST stay
/// in lockstep with `thumbFrameIndices` in `apps/studio/src/data/episodes.ts`
/// (the FE maps thumb clicks back to full-res frames with the same formula).
fn thumb_picks(len: usize, count: usize) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let n = count.clamp(1, len);
    if n == 1 {
        return vec![0];
    }
    (0..n).map(|i| i * (len - 1) / (n - 1)).collect()
}

fn dataset_episode_thumbs_impl(
    path: &str,
    episode: usize,
    feature: &str,
    count: usize,
) -> Result<Vec<u8>, String> {
    let root = dataset_dir(path)?;
    let reader = caliper_dataset::DatasetReader::open(&root).map_err(|e| e.to_string())?;
    let ep = reader.read_episode(episode).map_err(|e| e.to_string())?;
    let frames = ep
        .images
        .get(feature)
        .ok_or_else(|| format!("dataset has no image feature '{feature}'"))?;
    let picks = thumb_picks(frames.len(), count);
    let mut out = Vec::with_capacity(4 + picks.iter().map(|&i| 4 + frames[i].len()).sum::<usize>());
    out.extend_from_slice(&(picks.len() as u32).to_le_bytes());
    for &i in &picks {
        let bytes = &frames[i];
        let len = u32::try_from(bytes.len())
            .map_err(|_| format!("image frame {i} exceeds the u32 framing limit"))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

/// `count` evenly-spaced frames' encoded PNG bytes of one episode's image
/// feature, as a BINARY IPC response (mirrors `read_mesh`): `u32` LE image
/// count, then per image a `u32` LE byte length + the bytes verbatim.
/// Decoded by `decodeThumbs` in `apps/studio/src/data/episodes.ts`.
#[tauri::command]
fn dataset_episode_thumbs(
    path: String,
    episode: usize,
    feature: String,
    count: usize,
) -> Result<tauri::ipc::Response, String> {
    logged(
        "dataset_episode_thumbs",
        dataset_episode_thumbs_impl(&path, episode, &feature, count),
    )
    .map(tauri::ipc::Response::new)
}

/// The feature an episode is replayed from: `observation.state` when the
/// dataset has it, otherwise the first real vector feature (a converted
/// dataset may name proprioception anything). Index columns are never it.
/// Mirrored by `replayFeature` in `apps/studio/src/data/episodes.ts`.
fn replay_feature(features: &std::collections::BTreeMap<String, Vec<Vec<f32>>>) -> Option<&String> {
    features
        .keys()
        .find(|n| n.as_str() == STATE_FEATURE)
        .or_else(|| {
            features
                .keys()
                .find(|n| !INDEX_FEATURES.contains(&n.as_str()))
        })
}

fn dataset_episode_clip_impl(
    path: &str,
    episode: usize,
    state: &AppState,
) -> Result<SimTrajectoryDto, String> {
    let root = dataset_dir(path)?;
    let reader = caliper_dataset::DatasetReader::open(&root).map_err(|e| e.to_string())?;
    let fps = reader.fps();
    let ep = reader.read_episode(episode).map_err(|e| e.to_string())?;
    let feature = replay_feature(&ep.features)
        .ok_or_else(|| {
            format!(
                "episode {episode} carries no vector feature to replay — a dataset with no \
                 `{STATE_FEATURE}` (and no other float32 vector feature) holds no joint \
                 trajectory, only images and bookkeeping columns"
            )
        })?
        .clone();
    let rows = &ep.features[&feature];
    if rows.is_empty() {
        return Err(format!("episode {episode} has no frames to replay"));
    }
    if rows.len() > MAX_CLIP_FRAMES {
        return Err(format!(
            "episode {episode} is {} frames long — too long to replay (the cap is \
             {MAX_CLIP_FRAMES} baked frames, ~{:.0}s at {fps} fps). Split it in Data mode and \
             replay a piece.",
            rows.len(),
            MAX_CLIP_FRAMES as f64 / f64::from(fps.max(1))
        ));
    }
    let dim = rows[0].len();

    // Clone the model out of state (as `sim_drop` does) so the FK bake below —
    // up to MAX_CLIP_FRAMES rows — never holds the lock other commands need.
    let arc = {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        let model = guard.as_ref().ok_or(
            "no robot loaded — episode replay poses the robot you have open, so open the URDF \
             this dataset was recorded with first",
        )?;
        if model.ndof != dim {
            return Err(format!(
                "the loaded robot `{}` has {} joints but `{feature}` in this dataset is \
                 {dim}-dimensional — load the robot this dataset was recorded with",
                model.name, model.ndof
            ));
        }
        Arc::new(model.clone())
    };
    let model: &Model = arc.as_ref();

    let dt = 1.0 / f64::from(fps.max(1));
    let n = rows.len();
    let mut times = Vec::with_capacity(n);
    let mut q = Vec::with_capacity(n);
    let mut tip_path = Vec::with_capacity(n);
    let mut frames = Vec::with_capacity(n);
    for (i, row) in rows.iter().enumerate() {
        if row.len() != dim {
            return Err(format!(
                "feature `{feature}`: ragged rows (frame {i} has {} values, the first frame has \
                 {dim}) — the episode parquet is corrupt",
                row.len()
            ));
        }
        let qi: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
        if let Some(j) = qi.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "episode {episode} frame {i}: `{feature}` dof {j} is non-finite (NaN/inf) — there \
                 is no pose to put the robot in. Run the dataset doctor (D016) on this dataset.",
            ));
        }
        let (fr, tp) = bake_frame_row(model, &qi);
        times.push(i as f64 * dt);
        q.push(qi);
        tip_path.push(tp);
        frames.push(fr);
    }

    Ok(SimTrajectoryDto {
        kind: "episode".into(),
        duration: (n - 1) as f64 * dt,
        ndof: dim,
        dt,
        times,
        q,
        // Recorded takes carry positions, not velocities: zeros are the honest
        // answer. (Differencing the rows would invent a signal nobody measured.)
        qd: vec![vec![0.0; dim]; n],
        tip_path,
        frames,
        energy: vec![0.0; n],
        energy_drift: 0.0,
        settled: false,
        gravity: [0.0; 3],
        damping: 0.0,
        ok: true,
        reached: 1.0,
        max_jerk_ratio: 0.0,
        props: None,
        contacts: None,
        lint: None,
    })
}

/// Bake one recorded episode into a playback clip: the take's own joint rows,
/// posed through the LOADED robot's FK, on a uniform `1/fps` clock. The result
/// is a `SimTrajectoryDto` (kind `"episode"`) so Data mode replays a dataset
/// through exactly the transport every other rollout uses.
///
/// Errors rather than approximating: no robot, an ndof/feature-dim mismatch, a
/// non-finite row, or an episode past the replay cap all come back as text.
#[tauri::command]
fn dataset_episode_clip(
    path: String,
    episode: usize,
    state: tauri::State<'_, AppState>,
) -> Result<SimTrajectoryDto, String> {
    logged(
        "dataset_episode_clip",
        dataset_episode_clip_impl(&path, episode, &state),
    )
}

fn dataset_delete_episodes_impl(path: &str, episodes: &[usize]) -> Result<DatasetSummary, String> {
    let root = dataset_dir(path)?;
    caliper_dataset::edit::delete_episodes(&root, episodes).map_err(|e| e.to_string())?;
    dataset_summary_impl(&root)
}

/// Delete episodes (offline edit; atomic swap on disk) and re-list.
#[tauri::command]
fn dataset_delete_episodes(path: String, episodes: Vec<usize>) -> Result<DatasetSummary, String> {
    logged(
        "dataset_delete_episodes",
        dataset_delete_episodes_impl(&path, &episodes),
    )
}

fn dataset_split_episode_impl(
    path: &str,
    episode: usize,
    frame: usize,
) -> Result<DatasetSummary, String> {
    let root = dataset_dir(path)?;
    caliper_dataset::edit::split_episode(&root, episode, frame).map_err(|e| e.to_string())?;
    dataset_summary_impl(&root)
}

/// Split an episode in two at `frame` (offline edit) and re-list.
#[tauri::command]
fn dataset_split_episode(
    path: String,
    episode: usize,
    frame: usize,
) -> Result<DatasetSummary, String> {
    logged(
        "dataset_split_episode",
        dataset_split_episode_impl(&path, episode, frame),
    )
}

fn dataset_merge_episodes_impl(
    path: &str,
    first: usize,
    second: usize,
) -> Result<DatasetSummary, String> {
    let root = dataset_dir(path)?;
    caliper_dataset::edit::merge_episodes(&root, first, second).map_err(|e| e.to_string())?;
    dataset_summary_impl(&root)
}

/// Merge two adjacent episodes (offline edit) and re-list.
#[tauri::command]
fn dataset_merge_episodes(
    path: String,
    first: usize,
    second: usize,
) -> Result<DatasetSummary, String> {
    logged(
        "dataset_merge_episodes",
        dataset_merge_episodes_impl(&path, first, second),
    )
}

fn dataset_set_tags_impl(
    path: &str,
    episode: usize,
    tags: Vec<String>,
) -> Result<DatasetSummary, String> {
    let root = dataset_dir(path)?;
    let reader = caliper_dataset::DatasetReader::open(&root).map_err(|e| e.to_string())?;
    if episode >= reader.total_episodes() {
        return Err(format!("episode {episode} of {}", reader.total_episodes()));
    }
    let mut all = caliper_dataset::edit::read_tags(&root).map_err(|e| e.to_string())?;
    if tags.is_empty() {
        all.remove(&(episode as u64));
    } else {
        all.insert(episode as u64, tags);
    }
    caliper_dataset::edit::write_tags(&root, &all).map_err(|e| e.to_string())?;
    dataset_summary_impl(&root)
}

/// Replace one episode's tags in the caliper sidecar and re-list. Tags are a
/// caliper extension file lerobot ignores; an empty list clears the episode.
#[tauri::command]
fn dataset_set_tags(
    path: String,
    episode: usize,
    tags: Vec<String>,
) -> Result<DatasetSummary, String> {
    logged(
        "dataset_set_tags",
        dataset_set_tags_impl(&path, episode, tags),
    )
}

// ----- doctors (asset + dataset diagnostics; the engine checks live in
// ----- caliper-doctor / caliper-dataset::analyze — this is pure wiring) -----

/// One asset-doctor finding, webview-shaped (severity as the lowercase string
/// the Python face also uses, so the FE never matches on enum variant names).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DoctorFindingDto {
    /// Stable check code, `A001`…`A014`.
    code: String,
    /// `"error"` | `"warn"` | `"info"`.
    severity: String,
    message: String,
    fix_hint: Option<String>,
    /// A `RepairOpts` flag fixes this mechanically (`urdf_doctor` repair=true).
    auto_fixable: bool,
}

/// What a `repair: true` run did. The repaired copy is a SIBLING file — the
/// input URDF is never modified; feed `out` back into `robot_info` to load it.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct RepairDto {
    /// Path of the repaired copy (`<stem>.repaired.urdf` next to the input).
    out: String,
    /// Human lines `"[code] target: detail"` for each applied repair.
    applied: Vec<String>,
    /// Requested repairs that could NOT be performed, with reasons.
    skipped: Vec<String>,
}

/// `urdf_doctor` result: the diagnosis of the INPUT file (findings sorted
/// most-severe-first by the engine) plus, with `repair: true`, the repair
/// outcome and a re-diagnosis of the repaired copy.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct UrdfDoctorDto {
    findings: Vec<DoctorFindingDto>,
    errors: usize,
    warnings: usize,
    infos: usize,
    /// `None` unless `repair: true` was requested (and produced a copy).
    repair: Option<RepairDto>,
    /// Findings still present in the repaired copy (`None` without repair).
    after: Option<Vec<DoctorFindingDto>>,
}

fn doctor_findings_dto(report: &caliper_doctor::DoctorReport) -> Vec<DoctorFindingDto> {
    report
        .findings
        .iter()
        .map(|f| DoctorFindingDto {
            code: f.code.clone(),
            severity: match f.severity {
                caliper_doctor::Severity::Error => "error",
                caliper_doctor::Severity::Warn => "warn",
                caliper_doctor::Severity::Info => "info",
            }
            .to_string(),
            message: f.message.clone(),
            fix_hint: f.fix_hint.clone(),
            auto_fixable: f.auto_fixable,
        })
        .collect()
}

/// Default output path for a repair: `<stem>.repaired.urdf` next to the input,
/// so relative mesh references keep resolving (same rule as the CLI verb).
fn repaired_out_path(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("robot");
    input.with_file_name(format!("{stem}.repaired.urdf"))
}

/// The repair output path actually WRITTEN: the default name when free,
/// otherwise the first free `<stem>.repaired-N.urdf`. A shared directory may
/// already hold a file under the default name (a hand-edited earlier repair,
/// or another user's copy) — silently overwriting it would destroy that work.
fn free_repaired_out_path(input: &Path) -> Result<PathBuf, String> {
    let first = repaired_out_path(input);
    if !first.exists() {
        return Ok(first);
    }
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("robot");
    for n in 2..=99u32 {
        let cand = input.with_file_name(format!("{stem}.repaired-{n}.urdf"));
        if !cand.exists() {
            return Ok(cand);
        }
    }
    Err(format!(
        "`{}` and 98 numbered variants already exist — clean up old repaired \
         copies first",
        first.display()
    ))
}

fn urdf_doctor_impl(path: &str, repair: bool) -> Result<UrdfDoctorDto, String> {
    let p = Path::new(path);
    if !ext_ok(p) {
        return Err("only .urdf or .xacro files are supported".into());
    }
    let report = caliper_doctor::diagnose(p).map_err(|e| e.to_string())?;
    let mut dto = UrdfDoctorDto {
        findings: doctor_findings_dto(&report),
        errors: report.errors,
        warnings: report.warnings,
        infos: report.infos,
        repair: None,
        after: None,
    };
    if repair {
        // Every mechanical repair, engine defaults (density 1000 kg/m³ — see
        // the docs' density caveat). The engine only emits the repaired TEXT
        // and a mesh-copy PLAN; the file writes are this face's job.
        let outcome = caliper_doctor::repair(p, &caliper_doctor::RepairOpts::all())
            .map_err(|e| e.to_string())?;
        let out_path = free_repaired_out_path(p)?;
        // Vet EVERY mesh-copy destination BEFORE writing anything, so a
        // refusal never leaves a repaired URDF referencing a copy that was
        // not made. The repaired text references `c.to` by name, so a copy
        // cannot be renamed. If the destination already exists: identical
        // bytes = an earlier repair already made this exact copy (skip);
        // different bytes = someone else's file in a shared dir — refuse
        // instead of clobbering it.
        let mut pending_copies = Vec::new();
        for c in &outcome.mesh_copies {
            if c.to.exists() {
                let src = std::fs::read(&c.from).map_err(|e| {
                    format!("mesh copy source `{}` unreadable: {e}", c.from.display())
                })?;
                let dst = std::fs::read(&c.to)
                    .map_err(|e| format!("existing file `{}` unreadable: {e}", c.to.display()))?;
                if src == dst {
                    continue;
                }
                return Err(format!(
                    "refusing to overwrite `{}`: a different file already exists there \
                     (the repaired URDF must reference this exact name — move the \
                     existing file away and repair again)",
                    c.to.display()
                ));
            }
            pending_copies.push(c);
        }
        std::fs::write(&out_path, &outcome.repaired_urdf)
            .map_err(|e| format!("failed to write `{}`: {e}", out_path.display()))?;
        for c in pending_copies {
            std::fs::copy(&c.from, &c.to).map_err(|e| {
                format!(
                    "mesh copy `{}` -> `{}` failed: {e}",
                    c.from.display(),
                    c.to.display()
                )
            })?;
        }
        let line =
            |a: &caliper_doctor::RepairAction| format!("[{}] {}: {}", a.code, a.target, a.detail);
        let after = caliper_doctor::diagnose(&out_path).map_err(|e| e.to_string())?;
        dto.repair = Some(RepairDto {
            out: out_path.to_string_lossy().into_owned(),
            applied: outcome.applied.iter().map(line).collect(),
            skipped: outcome.skipped.iter().map(line).collect(),
        });
        dto.after = Some(doctor_findings_dto(&after));
    }
    Ok(dto)
}

/// Diagnose (and optionally repair) a URDF/xacro robot description via the
/// asset doctor (stable codes A001–A014). Findings are DATA — the command only
/// errors when the file cannot even be inspected (or a repair write fails).
#[tauri::command]
fn urdf_doctor(app: tauri::AppHandle, path: String, repair: bool) -> Result<UrdfDoctorDto, String> {
    if repair && inside_bundle(Path::new(&path), app.path().resource_dir().ok().as_deref()) {
        return logged(
            "urdf_doctor",
            Err(
                "this sample ships inside the app, and a repair writes next to the file: \
                 copy it to a folder of yours (File → Open) and repair that copy"
                    .into(),
            ),
        );
    }
    logged("urdf_doctor", urdf_doctor_impl(&path, repair))
}

/// True when `path` lies under the app's resource dir (a bundled sample):
/// nothing may be written there, it is part of the signed app.
fn inside_bundle(path: &Path, resource_dir: Option<&Path>) -> bool {
    let Some(res) = resource_dir else {
        return false;
    };
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon(path).starts_with(canon(res))
}

/// One dataset-doctor finding. `episode`/`dof`/`frame` are the machine-readable
/// refs the Data panel uses to jump to the row — and the instant — concerned.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DataFindingDto {
    /// Stable check code, `D001`…`D019`.
    code: String,
    /// `"error"` | `"warning"` | `"info"`.
    severity: String,
    feature: Option<String>,
    /// The episode's row in the table.
    episode: Option<i64>,
    dof: Option<usize>,
    /// Frame inside `episode` the check fired at, when it localizes one
    /// (D006/D010/D011) — the Data panel seeks episode replay to it.
    frame: Option<usize>,
    message: String,
    fix_hint: String,
}

/// `dataset_doctor` result: header facts + findings sorted most-severe-first
/// (the engine's order). A healthy dataset reports zero findings.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DataDoctorDto {
    total_episodes: usize,
    total_frames: u64,
    fps: u32,
    errors: usize,
    warnings: usize,
    infos: usize,
    findings: Vec<DataFindingDto>,
    /// The takes to watch first, furthest out first.
    review_first: Vec<EpisodeReviewDto>,
}

/// A take worth watching, and why.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EpisodeReviewDto {
    /// Its row in the table.
    episode: i64,
    reasons: Vec<String>,
    /// Nothing moves in it.
    motionless: bool,
}

/// The row of an episode in the table: its place among the dataset's own
/// (ascending) episode numbers, -1 when there is none.
fn episode_row(ids: &[i64], episode: i64) -> i64 {
    ids.binary_search(&episode).map_or(-1, |row| row as i64)
}

fn dataset_doctor_impl(path: &str) -> Result<DataDoctorDto, String> {
    let root = dataset_dir(path)?;
    let report = caliper_dataset::analyze(&root, caliper_dataset::AnalyzeOptions::default())
        .map_err(|e| e.to_string())?;
    let count =
        |s: caliper_dataset::Severity| report.findings.iter().filter(|f| f.severity == s).count();
    // the report names episodes as the dataset does; the panel's table goes by
    // row, and a filtered dataset has gaps in its numbers
    let reader = caliper_dataset::DatasetReader::open(&root).map_err(|e| e.to_string())?;
    let ids: Vec<i64> = reader.episodes().iter().map(|e| e.episode_index).collect();
    let row = |episode: i64| episode_row(&ids, episode);
    Ok(DataDoctorDto {
        total_episodes: report.total_episodes,
        total_frames: report.total_frames,
        fps: report.fps,
        errors: count(caliper_dataset::Severity::Error),
        warnings: count(caliper_dataset::Severity::Warning),
        infos: count(caliper_dataset::Severity::Info),
        findings: report
            .findings
            .iter()
            .map(|f| DataFindingDto {
                code: f.code.clone(),
                severity: f.severity.to_string(),
                feature: f.feature.clone(),
                episode: f.episode.map(row),
                dof: f.dof,
                frame: f.frame,
                message: f.message.clone(),
                fix_hint: f.fix_hint.clone(),
            })
            .collect(),
        review_first: report
            .review_first
            .into_iter()
            .map(|r| EpisodeReviewDto {
                episode: row(r.episode),
                reasons: r.reasons,
                motionless: r.motionless,
            })
            .collect(),
    })
}

/// Pre-training diagnostics over the open LeRobotDataset v3.0 (stable codes
/// D001–D019): two streaming passes over every episode, so expect seconds —
/// not milliseconds — on a large dataset. Deterministic (seeded subsampling).
#[tauri::command]
fn dataset_doctor(path: String) -> Result<DataDoctorDto, String> {
    logged("dataset_doctor", dataset_doctor_impl(&path))
}

/// Linux: can this process load OpenGL ES? WebKitGTK's web process aborts
/// (taking the whole page with it) the moment a page asks for a WebGL context
/// and libGLESv2 is missing, and no page script can catch that. The AppImage
/// relies on the host's copy (GL libraries must match the host driver, so they
/// are never bundled); the .deb depends on it. Checked here, before any
/// webview exists, with the same loader search the web process will use.
#[cfg(target_os = "linux")]
fn missing_gles() -> Option<&'static str> {
    const LIB: &str = "libGLESv2.so.2";
    let name = std::ffi::CString::new(LIB).expect("no NUL in a literal");
    // SAFETY: dlopen/dlclose with a valid C string. RTLD_NODELETE: closing the
    // handle never unmaps the library (GL drivers do not all survive an unload;
    // WebKit loads it again anyway).
    let handle = unsafe {
        libc::dlopen(
            name.as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
        )
    };
    if handle.is_null() {
        Some(LIB)
    } else {
        unsafe { libc::dlclose(handle) };
        None
    }
}

/// Linux AppImage: the AppImage runtime execs us holding descriptors it never
/// marked close-on-exec, among them the pipe that keeps ITS mount alive. Every
/// child we exec (the relaunch after a self-update, xdg-open, the policy child)
/// inherited them, so after an update the OLD AppImage's runtime, its mount and
/// the replaced 92 MB file lived on until the updated app quit. Marking what we
/// inherited close-on-exec fixes that: this process keeps the descriptors (our
/// own mount must live exactly as long as we do), exec'd children stop getting
/// them. Everything opened later (std, GLib, WebKit) is close-on-exec already,
/// and WebKit hands its helpers their descriptors explicitly. Runs first in
/// `run()`, before any thread exists. Returns how it was done, for the log.
#[cfg(target_os = "linux")]
fn cloexec_inherited_fds() -> Option<String> {
    std::env::var_os("APPIMAGE")?; // .deb and dev builds: nothing inherited to fix
    Some(cloexec_from(3))
}

/// Set FD_CLOEXEC on every descriptor >= `first` (closes nothing).
#[cfg(target_os = "linux")]
fn cloexec_from(first: libc::c_uint) -> String {
    // SAFETY: close_range with CLOSE_RANGE_CLOEXEC only sets a flag. The raw
    // syscall avoids requiring glibc 2.34's close_range symbol.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_close_range,
            first,
            libc::c_uint::MAX,
            libc::CLOSE_RANGE_CLOEXEC,
        )
    };
    if rc == 0 {
        return "close_range".into();
    }
    // kernel < 5.11 or a seccomp filter: walk /proc/self/fd instead
    let why = std::io::Error::last_os_error();
    let fds: Vec<libc::c_int> = match std::fs::read_dir("/proc/self/fd") {
        Ok(dir) => dir
            .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
            .filter(|&fd: &libc::c_int| fd >= first as libc::c_int)
            .collect(),
        Err(e) => return format!("not applied (close_range: {why}; /proc/self/fd: {e})"),
    };
    for fd in fds {
        // SAFETY: a number that is already closed (read_dir's own descriptor)
        // just fails with EBADF.
        unsafe {
            let fl = libc::fcntl(fd, libc::F_GETFD);
            if fl >= 0 && fl & libc::FD_CLOEXEC == 0 {
                libc::fcntl(fd, libc::F_SETFD, fl | libc::FD_CLOEXEC);
            }
        }
    }
    format!("/proc/self/fd walk (close_range: {why})")
}

#[cfg(all(test, target_os = "linux"))]
mod cloexec_tests {
    #[test]
    fn an_inherited_pipe_becomes_close_on_exec() {
        let mut fds: [libc::c_int; 2] = [0; 2];
        // SAFETY: plain pipe(2): neither end is close-on-exec, like the
        // AppImage runtime's keep-alive pipe
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        for fd in fds {
            assert_eq!(
                unsafe { libc::fcntl(fd, libc::F_GETFD) } & libc::FD_CLOEXEC,
                0
            );
        }
        let how = super::cloexec_from(fds[0].min(fds[1]) as libc::c_uint);
        for fd in fds {
            let fl = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            assert!(
                fl >= 0 && fl & libc::FD_CLOEXEC != 0,
                "not close-on-exec after {how}"
            );
            unsafe { libc::close(fd) };
        }
    }
}

/// Page script run before the app's own code: tells the frontend (src/webgl.ts)
/// not to touch WebGL at all when the system cannot provide it.
fn gl_init_script() -> String {
    #[cfg(target_os = "linux")]
    if let Some(lib) = missing_gles() {
        // (logged by the frontend: the log plugin is not up yet at this point)
        return format!("window.__CALIPER_GL_MISSING__ = {lib:?};");
    }
    String::new()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Before anything else, while this is the only thread (see the function).
    #[cfg(target_os = "linux")]
    let fd_hygiene = cloexec_inherited_fds();

    // Panic hook FIRST — before the Builder ever runs — so even a panic during
    // plugin/setup init leaves a trace. Captures message + location at error
    // level, then chains to the previous hook so the default stderr backtrace
    // still prints. (Panics before the log plugin initializes only reach
    // stderr via that chained hook; everything after also lands in the file.)
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "<non-string panic payload>".to_string());
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown location>".to_string());
        log::error!(target: "studio::panic", "panic at {loc}: {msg}");
        previous_hook(info);
    }));

    // DEBUG in dev builds, INFO in release.
    #[cfg(debug_assertions)]
    let log_level = log::LevelFilter::Debug;
    #[cfg(not(debug_assertions))]
    let log_level = log::LevelFilter::Info;

    tauri::Builder::default()
        .manage(AppState::default())
        .plugin(
            tauri::plugin::Builder::<tauri::Wry>::new("caliper-gl")
                .js_init_script(gl_init_script())
                .build(),
        )
        .setup(move |app| {
            #[cfg(target_os = "linux")]
            if let Some(how) = &fd_hygiene {
                log::info!("AppImage: inherited descriptors set close-on-exec ({how})");
            }
            // (the config's windows are there before this runs)
            #[cfg(target_os = "linux")]
            for (name, window) in app.webview_windows() {
                match window.gtk_window() {
                    Ok(w) => held_keys::once(&w),
                    Err(e) => log::warn!("window {name}: a held key's repeats reach it: {e}"),
                }
            }
            // Saved poses persist next to the saved graphs.
            if let Ok(dir) = app.path().app_data_dir() {
                let state = app.state::<AppState>();
                if let Ok(mut f) = state.pose_file.lock() {
                    *f = Some(dir.join("poses.json"));
                };
                if let Ok(mut d) = state.calib_dir.lock() {
                    *d = Some(dir.join("calibrations"));
                };
            }
            Ok(())
        })
        .plugin(
            // Stdout (dev terminal) + rotating file in the OS log dir.
            // macOS resolves LogDir to ~/Library/Logs/com.sannikov.studio/
            // (studio.log, rotated at 5 MB, 5 most-recent files kept).
            // timezone_strategy also installs the timestamp[level][target] line format.
            tauri_plugin_log::Builder::new()
                .targets([
                    tauri_plugin_log::Target::new(tauri_plugin_log::TargetKind::Stdout),
                    tauri_plugin_log::Target::new(tauri_plugin_log::TargetKind::LogDir {
                        file_name: Some("studio".into()),
                    }),
                ])
                .level(log_level)
                .max_file_size(5 * 1024 * 1024)
                .rotation_strategy(tauri_plugin_log::RotationStrategy::KeepSome(5))
                .timezone_strategy(tauri_plugin_log::TimezoneStrategy::UseLocal)
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        // Window geometry persistence: size/position/maximized are saved to the
        // app config dir on close and restored on launch (the plugin's default
        // behavior; no JS involvement — the capability permission only exists
        // so the webview COULD trigger a save, which we don't do).
        .plugin(tauri_plugin_window_state::Builder::default().build())
        // Auto-update: checks the signed latest.json on the GitHub release
        // (pubkey + endpoint in tauri.conf.json); the FE surfaces "update
        // available" and installs on the user's click. process = relaunch.
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .invoke_handler(tauri::generate_handler![
            engine_version,
            fixtures,
            path_exists,
            load_robot,
            robot_info,
            read_mesh,
            get_frames,
            trajectory_frames,
            solve_ik,
            analyze,
            solve_ik_governed,
            plan_move_j,
            plan_for_arm,
            plan_move_l,
            save_pose,
            list_poses,
            delete_pose,
            plan_move_to_pose,
            sim_drop,
            dynamics_at,
            control_run,
            sim_engines,
            sim_contact_run,
            check_collision,
            plan_run,
            reach_check,
            graph_run,
            graph_validate,
            save_graph,
            trials::trials_load,
            trials::trials_save,
            trials::trials_export,
            load_graph,
            list_graphs,
            delete_graph,
            save_graph_file,
            load_graph_file,
            read_verdict_file,
            dataset_open,
            dataset_episode,
            dataset_episode_clip,
            dataset_episode_thumbs,
            dataset_delete_episodes,
            dataset_split_episode,
            dataset_merge_episodes,
            dataset_set_tags,
            urdf_doctor,
            dataset_doctor,
            task_open,
            live::live_start,
            live::live_set_target,
            live::live_gripper,
            live::live_pause,
            live::live_reset,
            live::live_stop,
            live::live_status,
            live::live_record_start,
            live::live_record_stop,
            live::live_record_finish,
            live::live_record_status,
            policy::live_policy_start,
            policy::live_policy_stop,
            policy::live_policy_status,
            hw::hw_ports,
            hw::hw_jog,
            hw::hw_move_to,
            hw::hw_run_load,
            hw::hw_run,
            hw::hw_run_report,
            hw::hw_run_export,
            hw::hw_jog_release,
            hw::hw_jog_speed,
            hw::hw_grip,
            hw::hw_jog_clear,
            hw::hw_connect,
            hw::hw_disconnect,
            hw::hw_torque,
            hw::hw_stop,
            hw::hw_clear_stop,
            hw::hw_doctor,
            hw::hw_calibrate_start,
            hw::hw_calibrate_middle,
            hw::hw_calibrate_finish,
            hw::hw_calibrate_cancel,
            hw::hw_calibration_save,
            hw::hw_calibration_write,
            hw::hw_check_start,
            hw::hw_check_done,
            hw::hw_check_end,
            hw::hw_hand,
            hw::hw_let_go,
            hw::hw_leader_files,
            hw::hw_leader_connect,
            hw::hw_leader_disconnect,
            hw::hw_follow,
            pilot_cmd::pilot_look,
            pilot_cmd::pilot_then,
            pilot_cmd::pilot_check,
            pilot_cmd::pilot_pythons,
            pilot_cmd::pilot_load,
            pilot_cmd::pilot_unload,
            pilot_cmd::pilot_terms,
            pilot_cmd::pilot_preview,
            pilot_cmd::hw_run_policy,
            rec::rec_cameras,
            rec::rec_camera_start,
            rec::rec_camera_stop,
            rec::rec_picture,
            rec::rec_status,
            rec::rec_open,
            rec::rec_close,
            rec::rec_start,
            rec::rec_stop,
            rec::rec_keep,
            rec::rec_discard,
            rec::rec_replay
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            // Quitting (Cmd+Q, or closing the last window) must end a live
            // session the way Stop does: the policy child is stopped and the
            // session thread joined, which closes an open recording
            // (`close_recorder`) instead of the process dying mid-write.
            if let tauri::RunEvent::Exit = event {
                let state = app.state::<AppState>();
                if let Err(e) = live::live_stop_impl(&state) {
                    log::error!(target: "studio::live", "stopping the session on exit: {e}");
                }
                // the port closes, and a connect under way is called off; the arm
                // is left as it is (holding if the torque is on)
                if let Err(e) = hw::disconnect(&state) {
                    log::error!(target: "studio::hw", "disconnecting on exit: {e}");
                }
                // what runs a policy goes with its files
                pilot_cmd::unload(&state);
                // the dataset last: what was kept is saved first, which can take
                // a while, and no arm goes on moving meanwhile
                rec::shut_down(app);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use caliper::kinematics::fk_frame;
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../oracle/fixtures/robots"
        ))
        .join(name)
    }
    fn load(name: &str) -> Model {
        Model::from_urdf(&fixture(name)).expect("fixture loads")
    }

    // -- sample robots ship with the app (audit 3g-1) --

    /// Every sample robot, and every mesh file it names by relative path, is
    /// listed in `bundle.resources` under the path `fixture_paths` reads.
    #[test]
    fn every_sample_robot_is_bundled() {
        let conf: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let res = conf["bundle"]["resources"]
            .as_object()
            .expect("bundle.resources is a {source: target} map");
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let bundled = |target: &str| {
            res.iter()
                .any(|(src, dst)| dst.as_str() == Some(target) && manifest.join(src).is_file())
        };
        for n in FIXTURES {
            assert!(
                bundled(&format!("fixtures/robots/{n}.urdf")),
                "{n}.urdf not bundled"
            );
            let text = std::fs::read_to_string(fixture(&format!("{n}.urdf"))).unwrap();
            for mesh in text.split("filename=\"").skip(1) {
                let mesh = &mesh[..mesh.find('"').unwrap()];
                if !mesh.contains("://") && fixture(mesh).is_file() {
                    assert!(
                        bundled(&format!("fixtures/robots/{mesh}")),
                        "{n} uses {mesh}, which is not bundled"
                    );
                }
            }
        }
    }

    /// The SO-101 sample (real meshes, Apache-2.0, see so101/NOTICE.md) loads
    /// as a 6-joint arm and the doctor finds no error or warning in it: a
    /// sample must not open with an error badge.
    #[test]
    fn the_so101_sample_loads_clean() {
        let m = Model::from_urdf(&fixture("so101.urdf")).expect("so101 loads");
        assert_eq!(m.ndof, 6);
        let report = caliper_doctor::diagnose(&fixture("so101.urdf")).unwrap();
        let bad: Vec<_> = report
            .findings
            .iter()
            .filter(|f| f.severity != caliper_doctor::Severity::Info)
            .map(|f| f.code.clone())
            .collect();
        assert!(bad.is_empty(), "doctor findings above info: {bad:?}");
    }

    #[test]
    fn reused_meshes_are_not_counted_as_dropped() {
        // so101: 17 mesh visuals over 13 files (the motor mesh is reused)
        let m = Model::from_urdf(&fixture("so101.urdf")).unwrap();
        let mesh_visuals = m
            .visuals
            .iter()
            .filter(|v| matches!(&v.shape, VisualShape::Mesh { path: Some(_), .. }))
            .count();
        assert!(
            mesh_visuals > visual_mesh_allowlist(&m).len(),
            "fixture must reuse a mesh"
        );
        assert_eq!(unresolved_mesh_files(&m), 0);
        // negative control: a copy with one mesh file gone reports exactly one
        let dir = std::env::temp_dir().join(format!("caliper-so101-{}", std::process::id()));
        let meshes = dir.join("so101");
        std::fs::create_dir_all(&meshes).unwrap();
        std::fs::copy(fixture("so101.urdf"), dir.join("so101.urdf")).unwrap();
        for e in std::fs::read_dir(
            Path::new(&fixture("so101.urdf"))
                .parent()
                .unwrap()
                .join("so101"),
        )
        .unwrap()
        {
            let e = e.unwrap();
            std::fs::copy(e.path(), meshes.join(e.file_name())).unwrap();
        }
        let m2 = Model::from_urdf(&dir.join("so101.urdf")).unwrap();
        std::fs::remove_file(meshes.join("sts3215_03a_v1.stl")).unwrap();
        let unresolved = unresolved_mesh_files(&m2);
        let _ = std::fs::remove_dir_all(&dir); // this test's own temp copy
        assert_eq!(unresolved, 1);
    }

    #[test]
    fn sample_robots_resolve_from_the_bundle_first() {
        let dir = std::env::temp_dir().join(format!("studio_res_{}", std::process::id()));
        let robots = dir.join("fixtures/robots");
        std::fs::create_dir_all(&robots).unwrap();
        for n in FIXTURES {
            std::fs::copy(
                fixture(&format!("{n}.urdf")),
                robots.join(format!("{n}.urdf")),
            )
            .unwrap();
        }
        let got = fixture_paths(Some(dir.as_path()));
        assert_eq!(got.len(), FIXTURES.len());
        assert!(
            got.iter().all(|(_, p)| Path::new(p).starts_with(&robots)),
            "{got:?}"
        );
        // no bundle (dev, tests): the checkout's copies, all of them present
        let dev = fixture_paths(None);
        assert_eq!(dev.len(), FIXTURES.len());
        assert!(dev.iter().all(|(_, p)| Path::new(p).is_file()));
        // a resource dir without the samples falls back to the checkout too
        assert_eq!(fixture_paths(Some(dir.join("nothing-here").as_path())), dev);
    }

    #[test]
    fn a_failed_graph_save_keeps_the_previous_file() {
        let root = std::env::temp_dir().join(format!("studio_graph_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("g.caliper-graph.json");
        let doc = |name: &str| {
            let mut d = caliper::graph::GraphDoc::default();
            d.metadata.name = Some(name.into());
            serde_json::to_string(&d).unwrap()
        };
        let p = path.to_string_lossy().to_string();
        save_graph_file(p.clone(), doc("first")).unwrap();
        // make the write fail: the temp name is taken by a directory
        std::fs::create_dir(root.join("g.caliper-graph.json.partial")).unwrap();
        assert!(save_graph_file(p.clone(), doc("second")).is_err());
        let kept = std::fs::read_to_string(&path).unwrap();
        assert!(kept.contains("first"), "previous file lost: {kept}");
        // and a normal save still replaces it
        std::fs::remove_dir(root.join("g.caliper-graph.json.partial")).unwrap();
        save_graph_file(p, doc("third")).unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().contains("third"));
        assert!(!root.join("g.caliper-graph.json.partial").exists());
    }

    #[test]
    fn repairs_never_write_inside_the_bundle() {
        let dir = std::env::temp_dir().join(format!("studio_res_guard_{}", std::process::id()));
        let robots = dir.join("fixtures/robots");
        std::fs::create_dir_all(&robots).unwrap();
        let sample = robots.join("showcase6.urdf");
        std::fs::copy(fixture("showcase6.urdf"), &sample).unwrap();
        assert!(inside_bundle(&sample, Some(dir.as_path())));
        assert!(!inside_bundle(
            &fixture("showcase6.urdf"),
            Some(dir.as_path())
        ));
        assert!(!inside_bundle(&sample, None));
    }

    // -- saved poses survive a reload and a restart (audit 3g-2) --

    #[test]
    fn saved_poses_survive_reload_and_restart() {
        let dir = std::env::temp_dir().join(format!("studio_poses_{}", std::process::id()));
        let file = dir.join("poses.json");
        let state = AppState::default();
        *state.pose_file.lock().unwrap() = Some(file.clone());
        let arm = fixture("showcase6.urdf").display().to_string();
        let names = |st: &AppState| -> Vec<String> {
            st.poses
                .lock()
                .unwrap()
                .list()
                .iter()
                .map(|p| p.name.clone())
                .collect()
        };

        load_robot_into_state(&arm, &state).unwrap();
        save_pose_impl("home".into(), vec![0.1; 6], &state).unwrap();
        save_pose_impl("tuck".into(), vec![0.2; 6], &state).unwrap();
        delete_pose_impl("tuck", &state).unwrap();
        // Reload: used to clear the library
        load_robot_into_state(&arm, &state).unwrap();
        assert_eq!(names(&state), vec!["home"]);
        // another robot has its own (empty) set, and loading it loses nothing
        let other = fixture("dyn_pendulum2.urdf").display().to_string();
        load_robot_into_state(&other, &state).unwrap();
        assert!(names(&state).is_empty());
        // restart: a fresh state reading the same file
        let fresh = AppState::default();
        *fresh.pose_file.lock().unwrap() = Some(file.clone());
        load_robot_into_state(&arm, &fresh).unwrap();
        assert_eq!(names(&fresh), vec!["home"]);
        assert_eq!(
            fresh.poses.lock().unwrap().get("home").unwrap().q,
            vec![0.1; 6]
        );
    }

    #[test]
    fn an_unreadable_pose_file_is_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("studio_poses_bad_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("poses.json");
        std::fs::write(&file, "{ not json").unwrap();
        let state = AppState::default();
        *state.pose_file.lock().unwrap() = Some(file.clone());
        load_robot_into_state(&fixture("showcase6.urdf").display().to_string(), &state).unwrap();
        save_pose_impl("home".into(), vec![0.0; 6], &state).unwrap(); // kept in memory
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "{ not json");
    }

    /// The #1 trap: column-major encode/decode must round-trip exactly.
    #[test]
    fn mat_roundtrip() {
        let t = Se3::from_parts(
            Vector3::new(0.3, -0.5, 0.7),
            nalgebra::UnitQuaternion::from_euler_angles(0.4, -0.9, 1.3),
        );
        let m = col_major_from_se3(&t);
        // translation lands in slots 12/13/14
        assert!((m[12] - 0.3).abs() < 1e-12);
        assert!((m[13] - (-0.5)).abs() < 1e-12);
        assert!((m[14] - 0.7).abs() < 1e-12);
        let back = se3_from_col_major(&m).unwrap();
        let d = (t.0.to_homogeneous() - back.0.to_homogeneous()).norm();
        assert!(d < 1e-12, "round-trip error {d:e}");
    }

    /// A tool-down target (exact half-turn about y) must survive conversion;
    /// the old iterative projection could stall at the identity here.
    /// A mirror is refused instead of being silently "projected".
    #[test]
    fn half_turn_target_is_exact_and_reflection_is_refused() {
        let mut m = [0.0_f64; 16];
        m[0] = -1.0; // col 0 = (-1, 0, 0)
        m[5] = 1.0; // col 1 = (0, 1, 0)
        m[10] = -1.0; // col 2 = (0, 0, -1)
        m[12] = 0.3;
        m[13] = 0.1;
        m[14] = 0.3;
        m[15] = 1.0;
        let back = se3_from_col_major(&m).unwrap();
        assert!(
            (col_major_from_se3(&back).iter().zip(m.iter())).all(|(a, b)| (a - b).abs() < 1e-12)
        );
        m[10] = 1.0; // diag(-1, 1, 1): det = -1
        assert!(se3_from_col_major(&m).unwrap_err().contains("reflection"));
    }

    /// Engine-is-source-of-truth: the command path equals the proven engine FK.
    #[test]
    fn frames_match_engine() {
        let m = load("toy.urdf");
        let q = [0.3, -0.4];
        let out = frames_at(&m, &q);
        for (f, got) in out.iter().enumerate() {
            let want = col_major_from_se3(&fk_frame(&m, &q, f));
            for k in 0..16 {
                assert!((got[k] - want[k]).abs() < 1e-12, "frame {f} elem {k}");
            }
        }
    }

    /// The default-tip world pose round-trips through the wire format.
    #[test]
    fn tip_world_pose() {
        let m = load("toy.urdf");
        let out = frames_at(&m, &[0.0, 0.0]);
        let tip = m.tip_frame();
        // toy tip at home = (0.2, 0, 0.1)
        assert!((out[tip][12] - 0.2).abs() < 1e-12);
        assert!(out[tip][13].abs() < 1e-12);
        assert!((out[tip][14] - 0.1).abs() < 1e-12);
    }

    /// IK through the command boundary (incl. [16]→Se3 reorthonormalisation).
    /// The SO-101 the Studio loads (the zoo's): its tip is the moving jaw, so
    /// the gripper joint moves it.
    fn so101() -> Model {
        let p = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../crates/caliper-cli/zoo/so101_new_calib.urdf"
        ));
        Model::from_urdf(&p).expect("the zoo SO-101 loads")
    }

    /// The SO-101's tip at `q`, as a target.
    fn so101_tip(m: &Model, q: &[f64]) -> Se3 {
        fk_frame(m, q, m.tip_frame())
    }

    // The governed solve with the gripper locked reaches a pose the arm
    // joints alone can reach, and the gripper keeps its seed exactly.
    #[test]
    fn governed_ik_with_the_gripper_locked_reaches_and_leaves_it() {
        let m = so101();
        let tip = m.tip_frame();
        let seed = [0.1, 0.3, -0.4, 0.2, 0.1, 0.5];
        let mut q_true = seed;
        q_true[0] += 0.15;
        q_true[2] -= 0.1;
        q_true[3] += 0.1;
        let res = governed_ik(&m, tip, &so101_tip(&m, &q_true), &seed, &[5], false);
        assert!(res.success, "residual {}", res.residual);
        assert_eq!(res.q[5], seed[5]);
        // a pose only the gripper reaches: unlocked, the solve moves it;
        // locked, never
        let mut far = seed;
        far[5] = 0.2;
        let free = governed_ik(&m, tip, &so101_tip(&m, &far), &seed, &[], false);
        assert!((free.q[5] - seed[5]).abs() > 0.1, "{:?}", free.q);
        let res = governed_ik(&m, tip, &so101_tip(&m, &far), &seed, &[5], false);
        assert_eq!(res.q[5], seed[5]);
    }

    // Locking a joint does not slow the others: the conditioning is that of
    // the joints that move (a zero column would read as a singularity and
    // damp every step).
    #[test]
    fn a_locked_joint_does_not_damp_the_others() {
        let m = so101();
        let tip = m.tip_frame();
        let seed = [0.0, 0.4, -0.6, 0.3, 0.0, 0.3];
        let mut q_true = seed;
        q_true[0] += 0.25;
        q_true[1] -= 0.2;
        q_true[2] += 0.25;
        let res = governed_ik(&m, tip, &so101_tip(&m, &q_true), &seed, &[5], false);
        assert!(res.residual < 1e-6, "residual {}", res.residual);
    }

    // A locked joint keeps its seed even outside the model's limits (a real
    // arm's reading): it is not clamped.
    /// Drag the tip `steps` cm along world `d` from `seed` (orientation kept),
    /// each frame seeded off the last answer, the gripper locked: how far the
    /// tip moved along `d` (m), its worst position error, the worst arm-joint
    /// change of one frame (rad), and the gripper's last value.
    fn drag_cm(
        m: &Model,
        seed: &[f64],
        d: [f64; 3],
        steps: u32,
        position_first: bool,
    ) -> (f64, f64, f64, f64) {
        let tip = m.tip_frame();
        let t0 = fk_frame(m, seed, tip);
        let p0 = t0.0.translation.vector;
        let d = nalgebra::Vector3::from(d);
        let (mut q, mut worst_err, mut worst_jump) = (seed.to_vec(), 0.0f64, 0.0f64);
        for k in 1..=steps {
            let mut t = t0;
            t.0.translation.vector += d * (0.01 * f64::from(k));
            let res = governed_ik(m, tip, &t, &q, &[5], position_first);
            let jump = q
                .iter()
                .zip(&res.q)
                .take(5)
                .map(|(a, b)| (b - a).abs())
                .fold(0.0, f64::max);
            worst_jump = worst_jump.max(jump);
            let got = fk_frame(m, &res.q, tip).0.translation.vector;
            worst_err = worst_err.max((got - t.0.translation.vector).norm());
            q = res.q;
        }
        let moved = (fk_frame(m, &q, tip).0.translation.vector - p0).dot(&d);
        (moved, worst_err, worst_jump, q[5])
    }

    // A 5-joint arm (the SO-101, gripper locked) dragged sideways: the tip
    // must turn with the pan. The pose's twist as the error holds the
    // orientation and barely moves; position first follows the drag.
    #[test]
    fn position_first_follows_a_sideways_drag() {
        let m = so101();
        let seed = [0.0, 0.4, -0.6, 0.3, 0.0, 0.2];
        let (moved, _, _, _) = drag_cm(&m, &seed, [1.0, 0.0, 0.0], 10, false);
        assert!(moved < 0.02, "the twist error moved it {moved}");
        let (moved, err, jump, grip) = drag_cm(&m, &seed, [1.0, 0.0, 0.0], 10, true);
        assert!(moved > 0.095, "{moved}");
        assert!(err < 0.005, "{err}");
        assert!(jump < 20f64.to_radians(), "{jump}");
        assert_eq!(grip, seed[5]);
        // and toward and up, from another pose
        let seed = [0.3, -0.2, 0.5, 0.6, -0.4, 0.2];
        for d in [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]] {
            let (moved, err, _, _) = drag_cm(&m, &seed, d, 10, true);
            assert!(moved > 0.095 && err < 0.005, "{d:?}: {moved} {err}");
        }
    }

    // A pose the arm can take whole (its own, moved): position first still
    // gets the orientation too, and says success on the position.
    #[test]
    fn position_first_reaches_a_reachable_pose_whole() {
        let m = so101();
        let seed = [0.0, 0.4, -0.6, 0.3, 0.0, 0.2];
        let q_true = [0.1, 0.35, -0.5, 0.25, 0.1, 0.2];
        let target = so101_tip(&m, &q_true);
        let res = governed_ik(&m, m.tip_frame(), &target, &seed, &[5], true);
        let got = so101_tip(&m, &res.q);
        assert!(res.success, "{} {:?}", res.residual, res.q);
        assert!((got.0.translation.vector - target.0.translation.vector).norm() < 1e-3);
        assert!(
            got.0.rotation.angle_to(&target.0.rotation) < 1f64.to_radians(),
            "{:?}",
            res.q
        );
        assert!(
            (res.residual - (got.0.translation.vector - target.0.translation.vector).norm()).abs()
                < 1e-9
        );
        // the same tip yawed 20° in place: the arm cannot (its pan moves the
        // tip); the residual is still the position's alone
        let mut yawed = target;
        yawed.0.rotation =
            nalgebra::UnitQuaternion::from_axis_angle(&nalgebra::Vector3::z_axis(), 0.35)
                * yawed.0.rotation;
        let res = governed_ik(&m, m.tip_frame(), &yawed, &seed, &[5], true);
        let got = so101_tip(&m, &res.q);
        assert!(
            got.0.rotation.angle_to(&yawed.0.rotation) > 2f64.to_radians(),
            "the yaw cannot be met"
        );
        assert!(
            (res.residual - (got.0.translation.vector - yawed.0.translation.vector).norm()).abs()
                < 1e-9
        );
    }

    #[test]
    fn a_locked_joint_is_not_clamped() {
        let m = so101();
        let (_, hi) = m.limits[5].unwrap();
        let seed = [0.0, 0.4, -0.6, 0.3, 0.0, hi + 0.05];
        let mut q_true = seed;
        q_true[0] += 0.2;
        let res = governed_ik(
            &m,
            m.tip_frame(),
            &so101_tip(&m, &q_true),
            &seed,
            &[5],
            false,
        );
        assert_eq!(res.q[5], hi + 0.05);
    }

    // Every joint locked: refused (nothing can move), never a panic on an
    // empty set of joints; one left free still solves.
    #[test]
    fn every_joint_locked_is_refused() {
        let m = so101();
        let seed = vec![0.0, 0.4, -0.6, 0.3, 0.0, 0.2];
        let mut q_true = seed.clone();
        q_true[0] += 0.3;
        let req = |locked: Vec<usize>| IkRequest {
            target: col_major_from_se3(&so101_tip(&m, &q_true)),
            seed: seed.clone(),
            frame: None,
            locked,
            position_first: true,
        };
        let why = governed_request(&m, req((0..6).collect())).err().unwrap();
        assert!(why.contains("every joint locked"), "{why}");
        assert!(governed_request(&m, req(vec![5, 5, 0, 1, 2, 3, 4])).is_err());
        assert!(governed_request(&m, req(vec![6])).is_err());
        let res = governed_request(&m, req(vec![1, 2, 3, 4, 5])).unwrap();
        assert!(res.success, "{} {:?}", res.residual, res.q);
        // the solve itself, all locked: the seed back, no step, no panic
        let res = governed_ik(
            &m,
            m.tip_frame(),
            &so101_tip(&m, &q_true),
            &seed,
            &[0, 1, 2, 3, 4, 5],
            false,
        );
        assert_eq!(res.q, seed);
    }

    // The residual is the answer's: a far target 12 steps do not reach, so
    // the last step still moves the pose; residual = the error at res.q.
    #[test]
    fn the_residual_is_the_returned_poses() {
        let m = so101();
        let seed = [0.0, 0.4, -0.6, 0.3, 0.0, 0.2];
        let mut far = so101_tip(&m, &seed);
        far.0.translation.vector += nalgebra::Vector3::new(1.0, 1.0, 1.0); // out of reach
        for position_first in [false, true] {
            let res = governed_ik(&m, m.tip_frame(), &far, &seed, &[5], position_first);
            let got = so101_tip(&m, &res.q);
            let actual = if position_first {
                (got.0.translation.vector - far.0.translation.vector).norm()
            } else {
                Se3(got.0.inverse() * far.0).log().0.norm()
            };
            assert!(!res.success, "{position_first}: reached it in 12 steps");
            assert!(
                (res.residual - actual).abs() < 1e-12,
                "{position_first}: {} vs {actual}",
                res.residual
            );
        }
    }

    // What the UI sends (hwSlice's drag): camelCase positionFirst, a frame by
    // name; both new fields default off for every older caller.
    #[test]
    fn ik_request_reads_the_drag_and_the_old_shape() {
        let eye = "[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]";
        let r: IkRequest = serde_json::from_str(&format!(
            r#"{{"target":{eye},"seed":[0,0],"frame":"moving_jaw","locked":[5],"positionFirst":true}}"#
        ))
        .unwrap();
        assert!(r.position_first);
        assert_eq!(r.locked, vec![5]);
        assert_eq!(r.frame.as_deref(), Some("moving_jaw"));
        let r: IkRequest =
            serde_json::from_str(&format!(r#"{{"target":{eye},"seed":[0,0],"frame":null}}"#))
                .unwrap();
        assert!(!r.position_first);
        assert!(r.locked.is_empty());
    }

    #[test]
    fn ik_command_roundtrip() {
        let m = load("toy.urdf");
        let tip = m.tip_frame();
        let q_true = [0.6, -0.9];
        let target = col_major_from_se3(&fk_frame(&m, &q_true, tip));
        let req = IkRequest {
            target,
            seed: vec![0.0; m.ndof],
            frame: None,
            locked: vec![],
            position_first: false,
        };
        let goal = se3_from_col_major(&req.target).unwrap();
        let res = ik(&m, tip, &goal, &req.seed, &IkOpts::default());
        assert!(res.success, "ik converged");
        let reached = fk_frame(&m, &res.q, tip);
        let d = (reached.0.to_homogeneous() - goal.0.to_homogeneous()).norm();
        assert!(d < 1e-8, "FK(IK) error {d:e}");
    }

    /// Topology: rods form a connected stick figure on the branched fixture.
    #[test]
    fn branched_topology() {
        let m = load("branched.urdf");
        let info = robot_info_from_model(&m);
        // root draws no rod; everyone else points at a valid lower-or-root frame.
        let root = info.frames.iter().position(|f| f.parent == -1).unwrap();
        for (i, f) in info.frames.iter().enumerate() {
            if i == root {
                continue;
            }
            assert!(f.parent >= 0, "frame {i} has no parent");
            assert!((f.parent as usize) < info.frames.len());
        }
        // exactly ndof frames carry a joint marker (one primary per movable joint)
        let markers = info.frames.iter().filter(|f| f.joint_index >= 0).count();
        assert_eq!(markers, m.ndof);
    }

    #[test]
    fn showcase6_loads() {
        let m = load("showcase6.urdf");
        assert_eq!(m.ndof, 6);
        let info = robot_info_from_model(&m);
        assert_eq!(info.frames.len(), 7);
        let markers = info.frames.iter().filter(|f| f.joint_index >= 0).count();
        assert_eq!(markers, 6);
    }

    #[test]
    fn sim_drop_falls_under_gravity() {
        let m = load("showcase6.urdf");
        assert!(m.has_inertia);
        let mut sim = Simulator::new(std::sync::Arc::new(m.clone())).unwrap();
        sim.set_damping(&vec![0.05; m.ndof]).unwrap();
        // q=0 is an EXACT gravity equilibrium for showcase6 (every link COM sits on
        // the vertical Z-stack above its joint axis → zero gravity torque), so start
        // from a tilted pose with a real moment arm.
        let q0 = vec![0.0, 0.3, 0.3, 0.0, 0.2, 0.0];
        sim.reset_to(&q0, &vec![0.0; m.ndof]).unwrap();
        let e0 = sim.total_energy();
        for _ in 0..200 {
            sim.step(0.02).unwrap();
        }
        assert!(
            sim.q()
                .iter()
                .zip(&q0)
                .any(|(&x, &x0)| (x - x0).abs() > 0.05),
            "arm did not fall"
        );
        assert!(sim.total_energy() <= e0 + 1e-6, "damped energy increased");
    }

    #[test]
    fn control_run_drives_toward_goal() {
        // mirrors the control_run command path: computed-torque loop + bake.
        let m = load("showcase6.urdf");
        let arc = std::sync::Arc::new(m.clone());
        let mut backend = PhysicsSimBackend::new(arc.clone()).unwrap();
        let goal = vec![0.2, -0.1, 0.3, 0.0, 0.1, 0.0];
        backend
            .set_state(&vec![0.0; m.ndof], &vec![0.0; m.ndof])
            .unwrap();
        let mut loopy = ControlLoop::new(backend, arc, 1e-3).unwrap();
        let mut sp = HoldSetpoint::new(goal.clone());
        loopy.run_to(&mut sp, 8000).unwrap();
        let q = loopy.backend().joint_positions();
        let err = q
            .iter()
            .zip(&goal)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(err < 1e-2, "control did not reach goal: err={err:e}");
        // the bake the command uses yields one render matrix per drawn frame
        let (fr, _tp) = bake_frame_row(&m, &q);
        assert_eq!(fr.len(), frames_at(&m, &q).len());
    }

    /// The default (feature-less) build advertises exactly the builtin engine.
    #[cfg(not(feature = "mujoco"))]
    #[test]
    fn engines_builtin_only() {
        assert_eq!(sim_engines(), vec!["builtin".to_string()]);
    }

    #[cfg(feature = "mujoco")]
    #[test]
    fn engines_include_mujoco() {
        assert_eq!(
            sim_engines(),
            vec!["builtin".to_string(), "mujoco".to_string()]
        );
    }

    // -- task artifacts --

    fn task_fixture(name: &str) -> PathBuf {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../oracle/fixtures/tasks"
        ))
        .join(name)
    }

    /// `task_open` on the shipped fixture: the robot lands in app state, and the
    /// DTO is everything the FE needs to paint the task and start a session.
    #[test]
    fn task_open_loads_the_robot_and_the_scene() {
        let state = AppState::default();
        let dto = task_open_impl(
            &task_fixture("pick_cube.caliper-task.json")
                .display()
                .to_string(),
            &state,
        )
        .expect("the fixture opens");

        assert_eq!(dto.name, "pick-cube");
        assert!(dto.robot_path.ends_with("gripper_arm.urdf"));
        assert_eq!(dto.robot.name, "gripper_arm");
        assert_eq!(dto.robot.ndof, 3);
        assert_eq!(dto.q0, Some(vec![0.0, 0.0, 0.02]));
        assert_eq!(dto.ground, 0.0);
        assert_eq!(dto.horizon_s, Some(20.0));
        assert_eq!(dto.fps, Some(50));

        // The robot is REALLY loaded — the same state `get_frames`/`solve_ik`
        // read, not a copy that only this DTO knows about.
        {
            let guard = state.model.lock().unwrap();
            let m = guard.as_ref().expect("model published to app state");
            assert_eq!(m.name, "gripper_arm");
            assert_eq!(m.joint_names, ["j1", "j2", "gripper"]);
        }

        assert_eq!(dto.props.len(), 1);
        let p = &dto.props[0];
        assert_eq!((p.name.as_str(), p.kind.as_str()), ("cube", "box"));
        assert_eq!(p.half_extents, Some([0.05; 3]));
        assert_eq!(p.mass, Some(0.05));
        assert_eq!(
            p.material,
            Some(caliper_sim_mujoco::task::MaterialSpec::Preset(
                "wood".into()
            ))
        );

        assert_eq!(dto.zones.len(), 1);
        assert_eq!(dto.zones[0].name, "bin");
        assert_eq!(dto.zones[0].center, [0.4, 0.2, 0.02]);
        assert_eq!(dto.zones[0].rgba, Some([0.2, 0.8, 0.4, 0.35]));

        let g = dto.gripper.as_ref().expect("the fixture overrides it");
        assert_eq!(g.joint.as_deref(), Some("gripper"));
        assert_eq!(g.closed.as_deref(), Some("lo"));

        // The success value is exactly what `live_start` takes back, and the
        // description is the sentence the python eval report prints.
        let raw = dto.success.clone().expect("the fixture has a verdict");
        caliper_sim_mujoco::task::success::Predicate::from_value(&raw)
            .expect("the DTO's success JSON is a valid predicate");
        assert_eq!(raw["kind"], "placed_in_zone");
        assert_eq!(
            dto.success_description.as_deref(),
            Some(
                "cube's center is inside the 0.100 x 0.100 x 0.040 m box centered at \
                 (0.400, 0.200, 0.020) and has come to rest (speed <= 0.010 m/s)"
            )
        );

        // ... and the wire shape is camelCase all the way down.
        let wire = serde_json::to_value(&dto).unwrap();
        for key in [
            "robotPath",
            "successDescription",
            "horizonS",
            "props",
            "zones",
        ] {
            assert!(wire.get(key).is_some(), "missing `{key}` in {wire}");
        }
        assert!(wire["props"][0].get("halfExtents").is_some());
        assert!(
            wire["props"][0].get("radius").is_none(),
            "absent size fields must stay absent"
        );
    }

    /// A task that names a zone in `success` comes back with it spelled out, so
    /// whatever consumes the DTO never has to know about the name form.
    #[test]
    fn task_open_resolves_a_zone_named_in_success() {
        let state = AppState::default();
        let dto = task_open_impl(
            &task_fixture("lift_cube.caliper-task.json")
                .display()
                .to_string(),
            &state,
        )
        .expect("the fixture opens");
        let raw = dto.success.expect("has a verdict");
        assert_eq!(raw["kind"], "all_of");
        let placed = &raw["terms"][1];
        assert_eq!(placed["kind"], "placed_in_zone");
        assert_eq!(
            placed["zone"]["center"],
            serde_json::json!([0.4, 0.2, 0.12])
        );
        assert!(
            dto.success_description
                .as_deref()
                .is_some_and(|s| s.contains(" and ")),
            "an all_of describes both terms"
        );
    }

    #[test]
    fn task_open_fails_loudly() {
        let state = AppState::default();
        let err = task_open_impl("/nope/missing.caliper-task.json", &state)
            .map(|_| ())
            .unwrap_err();
        assert!(err.contains("reading task file"), "got: {err}");
        // a URDF is not a task file
        let err = task_open_impl(&fixture("toy.urdf").display().to_string(), &state)
            .map(|_| ())
            .unwrap_err();
        assert!(err.contains("not a valid caliper task file"), "got: {err}");
        assert!(
            state.model.lock().unwrap().is_none(),
            "a refused task must not publish a robot"
        );
    }

    /// A prop's contact material reaches the generator — the wiring that made
    /// `PropSpec::material` reachable from Studio at all.
    #[cfg(feature = "mujoco")]
    #[test]
    fn a_prop_material_reaches_the_generator() {
        use caliper_sim_mujoco::mjcf::ContactMaterial;
        use caliper_sim_mujoco::task::{CustomMaterial, MaterialSpec};

        let with = |material| PropDto {
            name: "crate".into(),
            kind: "box".into(),
            half_extents: Some([0.05; 3]),
            radius: None,
            length: None,
            pos: [0.0, 0.0, 0.5],
            quat: None,
            mass: None,
            rgba: None,
            material,
        };
        assert_eq!(prop_spec(&with(None)).unwrap().material, None);
        // preset names are case-insensitive, exactly like the python face
        assert_eq!(
            prop_spec(&with(Some(MaterialSpec::Preset("Wood".into()))))
                .unwrap()
                .material,
            Some(ContactMaterial::Wood)
        );
        assert_eq!(
            prop_spec(&with(Some(MaterialSpec::Custom(CustomMaterial {
                solref: [0.01, 1.0],
                solimp: [0.9, 0.95, 0.002],
                friction: [1.2, 0.01, 0.0002],
            }))))
            .unwrap()
            .material,
            Some(ContactMaterial::Custom {
                solref: (0.01, 1.0),
                solimp: (0.9, 0.95, 0.002),
                friction: (1.2, 0.01, 0.0002),
            })
        );
        // An unknown preset is refused HERE, naming the prop; out-of-range
        // custom VALUES are the generator's own rulebook (mjcf tests cover it).
        let err = prop_spec(&with(Some(MaterialSpec::Preset("granite".into())))).unwrap_err();
        assert!(
            err.contains("prop `crate`") && err.contains("unknown material preset"),
            "got: {err}"
        );
    }

    /// Contact-sim bake: a dropped box prop settles on the ground plane; the
    /// DTO carries aligned prop tracks + contact counts (kind = "contact").
    #[cfg(feature = "mujoco")]
    #[test]
    fn contact_run_drop_bakes_prop_track() {
        let m = load("dyn_pendulum2.urdf");
        let req = SimContactReq {
            q0: vec![0.0, 0.0],
            mode: "drop".into(),
            target: None,
            props: vec![PropDto {
                name: "crate".into(),
                kind: "box".into(),
                half_extents: Some([0.05, 0.05, 0.05]),
                radius: None,
                length: None,
                pos: [0.6, 0.0, 0.4],
                quat: None,
                mass: Some(0.2),
                rgba: Some([0.8, 0.2, 0.2, 1.0]),
                material: None,
            }],
            duration_s: Some(2.0),
            fps: Some(25.0),
            ground: Some(0.0),
            kp: None,
            kd: None,
        };
        let dto = sim_contact_run_on(std::sync::Arc::new(m), req).unwrap();
        assert_eq!(dto.kind, "contact");
        let props = dto.props.expect("prop tracks present");
        assert_eq!(props.len(), 1);
        assert_eq!(props[0].frames.len(), dto.times.len());
        let last = props[0].frames.last().unwrap();
        assert!(
            (last[2] - 0.05).abs() < 0.02,
            "prop did not settle on the plane: z = {}",
            last[2]
        );
        let contacts = dto.contacts.expect("contact counts present");
        assert_eq!(contacts.len(), dto.times.len());
        assert!(*contacts.last().unwrap() >= 1, "no contact after settling");
        assert_eq!(contacts[0], 0, "must start contact-free");
        // The C001–C003 stability lint rides the SAME bake (possibly empty =
        // clean); before this wiring the linter was unreachable from Studio.
        let lint = dto.lint.expect("contact lint present on contact bakes");
        for f in &lint {
            assert!(f.code.starts_with('C'), "unexpected lint code {}", f.code);
            assert!(!f.message.is_empty() && !f.suggestion.is_empty());
        }
        assert!(
            lint.iter().all(|f| f.code != "C001"),
            "a settling tabletop drop must not read as an explosion"
        );
    }

    /// Contact-sim "hold": the existing computed-torque loop drives the MuJoCo
    /// backend and keeps the arm at q0 under gravity.
    #[cfg(feature = "mujoco")]
    #[test]
    fn contact_run_hold_stays_at_q0() {
        let m = load("dyn_pendulum2.urdf");
        let q0 = vec![0.3, -0.2];
        let req = SimContactReq {
            q0: q0.clone(),
            mode: "hold".into(),
            target: None,
            props: vec![],
            duration_s: Some(1.0),
            fps: Some(50.0),
            ground: Some(-1.0), // well below the pendulum
            kp: None,
            kd: None,
        };
        let dto = sim_contact_run_on(std::sync::Arc::new(m), req).unwrap();
        let q_end = dto.q.last().unwrap();
        for (a, b) in q_end.iter().zip(&q0) {
            assert!((a - b).abs() < 0.05, "hold drifted: {q_end:?} vs {q0:?}");
        }
        assert_eq!(dto.props.expect("track list present, empty").len(), 0);
    }

    #[test]
    fn check_collision_names_folded_pair() {
        let m = load("collide_arm.urdf");
        let cm = CollisionModel::new(std::sync::Arc::new(m.clone()), WorldScene::new(), 0.0);
        let rep = cm
            .query(&[0.0, std::f64::consts::PI, std::f64::consts::PI])
            .unwrap();
        assert!(rep.has_collision());
        let names: Vec<[String; 2]> = rep
            .self_pairs
            .iter()
            .map(|&(a, b)| [m.frame_name(a).to_string(), m.frame_name(b).to_string()])
            .collect();
        assert!(
            names
                .iter()
                .any(|p| p.contains(&"l1".to_string()) && p.contains(&"l3".to_string())),
            "expected an l1<->l3 self-collision pair, got {names:?}"
        );
    }

    // A plan's path is checked for the arm hitting itself on the way, not
    // only at its poses: two clear poses with the fold between them are
    // refused, the pair named, once they come within the margin. A pair
    // already that close where the plan starts is held to contact only. The
    // SO-101 sample (the app's): a plain path passes, one folding the elbow
    // and wrist in is refused (its gripper goes below the table first). What
    // is not a plan, too long a path, or a robot with nothing to check, is
    // refused.
    // Where a joint turns back is checked at both ends of a pause there, and
    // those checks are extra: the one every degree stays where it was.
    #[test]
    fn a_plan_is_checked_where_a_joint_turns_back_besides_every_degree() {
        let deg = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x.to_radians()).collect() };
        // the shoulder goes out, pauses while the elbow moves, comes back
        let paused = [
            deg(&[0.0, 0.0]),
            deg(&[0.3, 0.0]),
            deg(&[0.3, -0.3]),
            deg(&[0.0, -0.3]),
        ];
        let turns = turn_poses(&paused);
        assert_eq!(turns, HashSet::from([1, 2]));
        // out and back on one joint, a degree's travel in all: its turn, then
        // the regular check where it falls (pose 2), then the end
        let path = [
            deg(&[0.0, 0.0, 0.0]),
            deg(&[0.5, 0.0, 0.0]),
            deg(&[0.0, 0.5, 0.0]),
            deg(&[0.0, 0.5, -0.5]),
        ];
        let turns = turn_poses(&path);
        assert_eq!(turns, HashSet::from([1]));
        let at: Vec<String> = path_poses(&path, &turns, 1f64.to_radians())
            .into_iter()
            .map(|(q, at)| {
                let close = |p: &Vec<f64>| farthest(&q, p) < 1e-9;
                let which = (0..path.len()).find(|&k| close(&path[k]));
                format!("{at} = {which:?}")
            })
            .collect();
        assert_eq!(
            at,
            [
                "at its pose 1 = Some(1)",
                "between its poses 1 and 2 = Some(2)",
                "at its end = Some(3)"
            ]
        );
    }

    // A fixture lifted 0.1 m off the surface a plan for the arm keeps above
    // (collide_arm's first link stands on it, and moves).
    fn raised(name: &str) -> Model {
        let mut m = load(name);
        m.parent_to_joint[0].0.translation.vector.z += 0.1;
        m
    }

    // The margin is the gap between two links (each shape grows by half of
    // it): a pose 10 to 20 mm clear passes. A joint turning back within a
    // degree is checked where it turns, so a short poke into contact is seen.
    fn arm_req(a: &[f64], b: &[f64]) -> PlanForArmReq {
        PlanForArmReq {
            q_start: a.to_vec(),
            q_goal: b.to_vec(),
            drive: vec![true, true, true, true, true, false],
            dt: None,
            session_id: None,
        }
    }

    #[test]
    fn a_plan_for_the_arm_goes_around_where_the_straight_move_breaks_the_rules() {
        let m = Model::from_urdf(&fixture("so101.urdf")).unwrap();
        let err = |m: &Model, a: &[f64], b: &[f64]| match plan_for_arm_on(m, &arm_req(a, b), None) {
            Ok(_) => panic!("planned {a:?} to {b:?}"),
            Err(e) => e,
        };
        // the straight move takes the gripper through the table
        let a = vec![
            1.8533023812276515,
            0.3453064803192514,
            0.10163979788310962,
            0.7752456477908527,
            0.8589468064351911,
            0.0,
        ];
        let b = vec![
            0.3484057057573682,
            0.5969308123917814,
            0.17681134848832358,
            -0.2666805532366707,
            0.19437896012438483,
            0.0,
        ];
        let limits = default_limits(&m).unwrap();
        let tr = move_j(&m, &a, &b, &limits).unwrap();
        let straight = sample_to_dto(&m, &tr, 0.02, m.tip_frame(), "moveJ").unwrap();
        let e = path_collision(&m, &straight.q).unwrap_err();
        assert!(e.contains("below the surface the arm stands on"), "{e}");
        let d = plan_for_arm_on(&m, &arm_req(&a, &b), None).unwrap();
        // from where the arm is, to the goal, as its load will check it, the
        // gripper held, the driven joints 3° inside their limits
        assert_eq!(d.q.first(), Some(&a));
        let end = d.q.last().unwrap();
        assert!(
            end.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-9),
            "{end:?}"
        );
        assert_eq!(path_collision(&m, &d.q), Ok(()));
        assert!(d.q.iter().all(|q| q[5] == a[5]));
        // driven too, the gripper goes nowhere but from here to there: it stays
        // when it is there, and opens no further
        for open in [0.3, 0.8] {
            let grip = |q: &[f64], v: f64| [&q[..5], &[v]].concat();
            let mut req = arm_req(&grip(&a, 0.3), &grip(&b, open));
            req.drive[5] = true;
            let d = plan_for_arm_on(&m, &req, None).unwrap();
            assert_ne!(path_collision(&m, &straight.q), Ok(()));
            let past = |q: &Vec<f64>| q[5] < 0.3 - 1e-9 || q[5] > open + 1e-9;
            assert!(!d.q.iter().any(past), "to {open}");
            assert!((d.q.last().unwrap()[5] - open).abs() < 1e-9);
        }
        for j in 0..5 {
            let (lo, hi) = keep_inside(&m, j).unwrap();
            assert!(d.q.iter().all(|q| (lo..=hi).contains(&q[j])), "joint {j}");
        }
        // a start within 3° of a joint's limit: refused as the load refuses
        // it, before any search
        let mut edge = a.clone();
        edge[0] = 1.90;
        let e = err(&m, &edge, &b);
        assert!(
            e.starts_with(
                "joint 1 reads 108.9°, past where a plan keeps it (-107.0° to 107.0°): jog it inward"
            ),
            "{e}"
        );
        let mut far = b.clone();
        far[0] = -1.90;
        let e = err(&m, &a, &far);
        assert!(e.contains("the goal puts joint 1 at -108.9°"), "{e}");
        // what dt says it is sampled at, whatever was asked
        let mut req = arm_req(&a, &b);
        req.dt = Some(1e-12);
        assert_eq!(plan_for_arm_on(&m, &req, None).unwrap().dt, 0.02);
        // a gripper (not driven) read past its limit: a plan would hold it
        // there, so it is said (Gemini 12 Dec; before, the motion planner's
        // "configuration outside joint position limits at dof 5" was all)
        let (mut ga, mut gb) = (a.clone(), b.clone());
        ga[5] = -0.3;
        gb[5] = -0.3;
        assert_eq!(
            err(&m, &ga, &gb),
            "joint 6 reads -17.2°, past its limit (-10.0° to 100.0°), where a plan would hold it: jog it in, then plan again"
        );
        // the arm session's soft limits (its calibration's range, narrower
        // than the model's): the way around keeps the driven joints in them
        let mut soft: Vec<(f64, f64)> = (0..6).map(|j| keep_inside(&m, j).unwrap()).collect();
        soft[0] = (0.15, 1.86);
        let d = plan_for_arm_on(&m, &arm_req(&a, &b), Some(&soft)).unwrap();
        assert_eq!(path_collision(&m, &d.q), Ok(()));
        for (j, &(lo, hi)) in soft.iter().enumerate().take(5) {
            assert!(d.q.iter().all(|q| (lo..=hi).contains(&q[j])), "joint {j}");
        }
        // and a start past them is said with them
        soft[0] = (-1.0, 1.5);
        let e = match plan_for_arm_on(&m, &arm_req(&a, &b), Some(&soft)) {
            Ok(_) => panic!("planned from past the soft limits"),
            Err(e) => e,
        };
        assert!(
            e.contains("joint 1 reads 106.2°, past where a plan keeps it (-57.3° to 85.9°)"),
            "{e}"
        );
        // limits past the model's (a session opened under another model):
        // held to the model's
        soft[0] = (-3.0, 3.0);
        let d = plan_for_arm_on(&m, &arm_req(&a, &b), Some(&soft)).unwrap();
        assert_eq!(path_collision(&m, &d.q), Ok(()));
        // limits for another arm (a joint count not the model's): not used
        let d = plan_for_arm_on(&m, &arm_req(&a, &b), Some(&soft[..3])).unwrap();
        assert_eq!(path_collision(&m, &d.q), Ok(()));
    }

    #[test]
    fn a_plan_for_the_arm_is_the_straight_move_where_that_keeps_the_rules() {
        let m = Model::from_urdf(&fixture("so101.urdf")).unwrap();
        // a goal past where a driven joint is kept, the straight move to it
        // clear of everything: refused, not handed to a load that refuses it
        let mut wide = vec![0.0; 6];
        wide[0] = 108f64.to_radians();
        match plan_for_arm_on(&m, &arm_req(&[0.0; 6], &wide), None) {
            Ok(_) => panic!("planned past the kept range"),
            Err(e) => assert_eq!(
                e,
                "the goal puts joint 1 at 108.0°, past where a plan keeps it (-107.0° to 107.0°): pick another goal"
            ),
        }
        let err = |m: &Model, a: &[f64], b: &[f64]| match plan_for_arm_on(m, &arm_req(a, b), None) {
            Ok(_) => panic!("planned {a:?} to {b:?}"),
            Err(e) => e,
        };
        let home = vec![0.0; 6];
        let near = vec![0.2, -0.2, 0.2, 0.2, 0.2, 0.0];
        let d = plan_for_arm_on(&m, &arm_req(&home, &near), None).unwrap();
        let limits = default_limits(&m).unwrap();
        let tr = move_j(&m, &home, &near, &limits).unwrap();
        let straight = sample_to_dto(&m, &tr, 0.02, m.tip_frame(), "moveJ").unwrap();
        assert_eq!(d.q, straight.q);
        // the goal itself refused: no way around is looked for
        let low = vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let e = err(&m, &home, &low);
        assert!(
            e.contains("below the surface")
                && e.contains("at its end")
                && e.contains("pick another goal"),
            "{e}"
        );
        let folded = vec![0.0, 0.0, 1.5, 1.5, 0.0, 0.0];
        let e = err(&m, &home, &folded);
        assert!(e.contains("pick another goal"), "{e}");
        // where it starts is the arm's reading: jog it clear first
        let e = err(&m, &low, &home);
        assert!(
            e.contains("where the plan starts") && e.contains("jog it up"),
            "{e}"
        );
        // a joint it is not to drive, moved; the wrong length; no number
        let mut grip = near.clone();
        grip[5] = 0.3;
        let e = err(&m, &home, &grip);
        assert!(e.contains("joint 6, which it is not to drive"), "{e}");
        assert!(err(&m, &home, &near[..5]).contains("expected 6"));
        let mut nan = near.clone();
        nan[1] = f64::NAN;
        assert!(err(&m, &home, &nan).contains("non-finite"));
        // the SO-101 without its meshes: nothing to plan around with
        let e = err(&so101(), &home, &near);
        assert!(e.contains("no collision shapes"), "{e}");
    }

    #[test]
    fn a_pair_that_cannot_touch_is_held_to_contact_only() {
        let m = Model::from_urdf(&fixture("so101.urdf")).unwrap();
        let f = |n: &str| m.frame_index[n];
        let (wrist, jaw) = (f("wrist_link"), f("moving_jaw_so101_v1_link"));
        // the step keeps a point's move under the 2 mm the growth leaves:
        // the jaw is some 0.1 m from the roll's axis and the gripper's
        let between = joints_between(&m, wrist, jaw).unwrap();
        let step = joint_step(&m, wrist, jaw, &between, 0.002);
        eprintln!("step {:.3} deg", step.to_degrees());
        assert!(step > 0.5f64.to_radians() && step < 0.95f64.to_radians());
        let t = std::time::Instant::now();
        assert!(cannot_touch_kept(&m, wrist, jaw));
        eprintln!("cannot_touch_kept took {:.2}s", t.elapsed().as_secs_f64());
        // the wrist rolled below the band where the two are within 10 mm
        // (from -5.6°): home, and a roll across the whole band, now load
        let home = vec![0.0; 6];
        let mut rolled = home.clone();
        rolled[4] = -0.3;
        assert_eq!(path_collision(&m, &[rolled.clone(), home.clone()]), Ok(()));
        let mut far = home.clone();
        far[4] = 2.8;
        rolled[4] = -2.7;
        assert_eq!(path_collision(&m, &[rolled, far]), Ok(()));
        // a cylinder is collided as a box: its corner is the farthest point
        let cyl = caliper::model::CollisionShape::Cylinder {
            radius: 0.2,
            length: 0.0,
        };
        assert!((shape_reach(&cyl) - 0.2 * 2f64.sqrt()).abs() < 1e-12);
        // a gripper read past its limit (it is not driven: the arm's reading):
        // not what was worked out, so the margin holds there
        let mut past = vec![0.0; 6];
        past[4] = -0.3;
        past[5] = -0.3;
        let mut home_past = vec![0.0; 6];
        home_past[5] = -0.3;
        let e = path_collision(&m, &[past, home_past]).unwrap_err();
        assert!(e.contains("within 10 mm"), "{e}");
        assert!(!within_limits_between(
            &m,
            wrist,
            jaw,
            &[0.0, 0.0, 0.0, 0.0, 0.0, -0.3]
        ));
        assert!(within_limits_between(&m, wrist, jaw, &[0.0; 6]));
        // the folded pose touches itself: a pair that can touch is not one
        let folded = vec![0.0, 0.0, 1.5, 1.5, 0.0, 0.0];
        let cm = CollisionModel::new(Arc::new(m.clone()), WorldScene::new(), 0.0);
        let pairs = cm.query(&folded).unwrap().self_pairs;
        assert!(!pairs.is_empty());
        for (a, b) in pairs {
            eprintln!("folded: {} {}", m.frame_name(a), m.frame_name(b));
            assert!(!cannot_touch_kept(&m, a, b));
        }
        // more than two joints between them: not sampled (the shoulder
        // and the wrist: the lift, elbow and wrist flex)
        assert_eq!(joints_between(&m, f("shoulder_link"), wrist), None);
        assert_eq!(joints_between(&m, wrist, jaw).map(|j| j.len()), Some(2));
    }

    #[test]
    fn a_plan_keeps_its_links_the_margin_apart_and_is_checked_where_it_turns() {
        let arm = raised("collide_arm.urdf");
        let pi = std::f64::consts::PI;
        let a = vec![0.0, pi - 0.5, pi + 0.5];
        let mid = [0.0, pi, pi];
        let at =
            |f: f64| -> Vec<f64> { a.iter().zip(&mid).map(|(x, y)| x + (y - x) * f).collect() };
        let model = |grow: f64| {
            CollisionModel::new(std::sync::Arc::new(arm.clone()), WorldScene::new(), grow)
        };
        // where along a→mid a shape grown by `grow` first touches
        let edge = |grow: f64| {
            let c = model(grow);
            let (mut clear, mut hit) = (0.0, 1.0);
            for _ in 0..40 {
                let f = (clear + hit) / 2.0;
                if c.query(&at(f)).unwrap().has_collision() {
                    hit = f;
                } else {
                    clear = f;
                }
            }
            (clear, hit)
        };
        let (half, full) = (edge(SELF_MARGIN_M / 2.0).0, edge(SELF_MARGIN_M).0);
        assert!(full < half, "{full} {half}");
        assert!(!model(SELF_MARGIN_M).query(&a).unwrap().has_collision());
        // 10 to 20 mm apart: kept the margin
        assert_eq!(
            path_collision(&arm, &[a.clone(), at((full + half) / 2.0)]),
            Ok(())
        );
        let e = path_collision(&arm, &[a.clone(), at(half + 0.02)]).unwrap_err();
        assert!(e.contains("within 10 mm"), "{e}");
        // a poke into contact and back, under a degree each way, from just
        // clear of it: seen where it turns
        let (clear, hit) = edge(0.0);
        let d = 0.1f64.to_radians() / 0.5;
        let (out, poke) = (at(clear - d), at(hit + d));
        let apart = out
            .iter()
            .zip(&poke)
            .map(|(x, y)| (y - x).abs())
            .fold(0.0, f64::max);
        assert!(apart < 0.5f64.to_radians(), "{apart}");
        let e = path_collision(&arm, &[out.clone(), poke, out]).unwrap_err();
        assert!(
            e.contains("into itself") && e.contains("at its pose 1"),
            "{e}"
        );
    }

    #[test]
    fn a_plans_path_is_checked_for_collisions_on_the_way() {
        let arm = raised("collide_arm.urdf");
        let pi = std::f64::consts::PI;
        let (a, b) = (vec![0.0, pi - 0.5, pi + 0.5], vec![0.0, pi + 0.5, pi - 0.5]);
        let cm = CollisionModel::new(std::sync::Arc::new(arm.clone()), WorldScene::new(), 0.0);
        assert!(!cm.query(&a).unwrap().has_collision() && !cm.query(&b).unwrap().has_collision());
        let e = path_collision(&arm, &[a.clone(), b]).unwrap_err();
        assert!(
            e.contains("within 10 mm")
                && e.contains("l1")
                && e.contains("between its poses 0 and 1"),
            "{e}"
        );
        // the fold entered within the plan's last degree: only the check at
        // its end sees it
        let mid = [0.0, pi, pi];
        let at =
            |f: f64| -> Vec<f64> { a.iter().zip(&mid).map(|(x, y)| x + (y - x) * f).collect() };
        let (mut clear, mut hit) = (0.0, 1.0);
        for _ in 0..40 {
            let f = (clear + hit) / 2.0;
            if cm.query(&at(f)).unwrap().has_collision() {
                hit = f;
            } else {
                clear = f;
            }
        }
        // 0.4° each side of the edge (the line turns two joints 0.5 rad per unit)
        let d = 0.4f64.to_radians() / 0.5;
        let (from, into) = (at(clear - d), at(hit + d));
        assert!(
            !cm.query(&from).unwrap().has_collision() && cm.query(&into).unwrap().has_collision()
        );
        // `from` is within the margin already: held to contact only, so
        // only the contact at the end is refused, and moving about that close
        // is not
        let wide = CollisionModel::new(
            std::sync::Arc::new(arm.clone()),
            WorldScene::new(),
            SELF_MARGIN_M / 2.0,
        );
        assert!(wide.query(&from).unwrap().has_collision());
        let e = path_collision(&arm, &[from.clone(), into]).unwrap_err();
        assert!(e.contains("into itself") && e.contains("at its end"), "{e}");
        assert_eq!(
            path_collision(&arm, &[from.clone(), at(clear - 2.0 * d)]),
            Ok(())
        );
        // parted, then back within it: held to the margin again
        assert!(!wide.query(&a).unwrap().has_collision());
        let e = path_collision(&arm, &[from.clone(), a.clone(), from]).unwrap_err();
        assert!(
            e.contains("within 10 mm") && e.contains("between its poses 1 and 2"),
            "{e}"
        );
        let m = Model::from_urdf(&fixture("so101.urdf")).unwrap();
        let home = vec![0.0; 6];
        let near = vec![0.2, -0.2, 0.2, 0.2, 0.2, 0.0];
        assert_eq!(path_collision(&m, &[home.clone(), near]), Ok(()));
        let folded = vec![0.0, 0.0, 1.5, 1.5, 0.0, 0.0];
        let e = path_collision(&m, &[home.clone(), folded.clone()]).unwrap_err();
        assert!(e.contains("below the surface the arm stands on"), "{e}");
        // the gripper below the table where the plan starts: jog it up first
        // (only the base stands on it: home passes with it there)
        let low = vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let e = path_collision(&m, &[low.clone(), home.clone()]).unwrap_err();
        assert!(
            e.contains("where the plan starts") && e.contains("jog it up"),
            "{e}"
        );
        let e = path_collision(&m, &[home.clone(), low]).unwrap_err();
        assert!(e.contains("below the surface the arm stands on"), "{e}");
        // a collision shape that did not load: nothing is checked
        let mut torn = m.clone();
        torn.dropped_collider_frames.push(5);
        let e = path_collision(&torn, &[home.clone(), home.clone()]).unwrap_err();
        assert!(e.contains("did not load"), "{e}");
        // a plan from a folded pose: the arm is there already, not taken there
        let e = path_collision(&m, &[folded.clone(), home.clone()]).unwrap_err();
        assert!(
            e.contains("where the plan starts") && e.contains("jog it clear"),
            "{e}"
        );
        assert!(path_collision(&m, &[home.clone(), vec![0.0; 5]])
            .unwrap_err()
            .contains("pose 1"));
        // the SO-101 without its meshes (the zoo's): nothing to check with
        let bare = so101();
        assert!(path_collision(&bare, &[home.clone(), home.clone()])
            .unwrap_err()
            .contains("no collision shapes"));
        // too long a path is refused before anything is checked (on the bare
        // model, so a missing cap fails here at once, not after minutes)
        let far = vec![1e4, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(path_collision(&bare, &[home, far])
            .unwrap_err()
            .contains("too long"));
    }

    #[test]
    fn plan_run_avoids_box() {
        // mirrors the plan_run command path: plan with a world box present, then
        // bake — the planned (and retimed) path must be collision-free.
        let m = load("collide_arm.urdf");
        let scene = WorldScene::new()
            .with_ground(-0.1)
            .add_box([0.6, 0.0, 0.3], [0.15, 0.15, 0.15]);
        let planner = Planner::new(
            std::sync::Arc::new(m.clone()),
            scene,
            PlannerConfig::default(),
        );
        let start = vec![0.0, 0.0, 0.0];
        let goal = vec![0.4, -0.4, 0.4];
        let path = planner.plan(&start, &goal).unwrap();
        assert!(
            planner.verify_path(&path),
            "planned path must be collision-free"
        );
        // the bake the command uses yields one render matrix per drawn frame
        let (fr, _tp) = bake_frame_row(&m, &path[0]);
        assert_eq!(fr.len(), frames_at(&m, &start).len());
    }

    // ===== Phase 8: graph backend =====

    fn robot_of(name: &str) -> caliper::model::Robot {
        let m = load(name);
        caliper::model::Robot {
            name: m.name.clone(),
            joint_names: m.joint_names.clone(),
            model: m,
        }
    }

    /// The terminal clip of a MoveJ graph bakes into the EXISTING TrajectoryDto
    /// shape: one FK frame-row + tip per clip sample (what playback expects).
    #[test]
    fn graph_run_bakes_clip_to_trajectory() {
        let robot = robot_of("toy.urdf");
        let json = r#"{
            "nodes":[
                {"id":"s","kind":{"type":"startConfig","q":[0.0,0.0]}},
                {"id":"g","kind":{"type":"startConfig","q":[0.4,-0.3]}},
                {"id":"mj","kind":{"type":"moveJ"}},
                {"id":"v","kind":{"type":"view"}}
            ],
            "edges":[
                {"from":"s","fromPort":"config","to":"mj","toPort":"start"},
                {"from":"g","fromPort":"config","to":"mj","toPort":"goal"},
                {"from":"mj","fromPort":"clip","to":"v","toPort":"clip"}
            ]
        }"#;
        let doc: caliper::graph::GraphDoc = serde_json::from_str(json).unwrap();
        let res = caliper::graph::run(&doc, &robot).unwrap();
        let clip = res.terminal_clip.as_ref().expect("terminal clip");
        assert!(clip.len() > 1);
        let traj = clip_to_trajectory(&robot.model, clip);
        assert_eq!(traj.times.len(), clip.len());
        assert_eq!(traj.frames.len(), clip.len());
        assert_eq!(traj.tip_path.len(), clip.len());
        assert_eq!(traj.q.len(), clip.qs.len());
        // one render matrix per drawn frame, matching the live FK path.
        assert_eq!(
            traj.frames[0].len(),
            frames_at(&robot.model, &clip.qs[0]).len()
        );
        assert!(traj.duration > 0.0);
        assert_eq!(traj.kind, "graph");
        // graph clips carry no motion-limit context → no report to show
        assert!(traj.report.is_none());
    }

    /// A program of two moves, as the UI saves it (the tags endConfig and
    /// sequence): one trajectory, from the first move's start to the second's
    /// goal, the second started from where the first ended.
    // A node's error goes out as the Studio reads it (`nodeId`), so it is
    // shown on its node, not only in the banner.
    #[test]
    fn a_graph_node_error_names_its_node_as_the_studio_reads_it() {
        let e = caliper::graph::GraphError::Node {
            node_id: "seq".into(),
            message: "m".into(),
        };
        assert_eq!(
            graph_error_str(&e),
            r#"{"kind":"node","nodeId":"seq","message":"m"}"#
        );
    }

    // A trajectory's frames made again row by row are each row's own (as a
    // preview bakes them); a row of the wrong length or not a number is said.
    #[test]
    fn a_trajectorys_frames_are_made_row_by_row() {
        let robot = robot_of("toy.urdf");
        let m = &robot.model;
        let rows = vec![vec![0.0, 0.0], vec![0.4, -0.3], vec![-0.2, 0.5]];
        let f = rows_frames(m, rows.clone()).unwrap();
        assert_eq!(f.len(), 3);
        for (k, q) in rows.iter().enumerate() {
            assert_eq!(f[k], frames_at(m, q));
        }
        assert_ne!(f[0], f[1]);
        assert_eq!(
            rows_frames(m, vec![vec![0.0, 0.0], vec![0.1]]).unwrap_err(),
            "row 1: expected 2 joint values, got 1"
        );
        assert_eq!(
            rows_frames(m, vec![vec![f64::NAN, 0.0]]).unwrap_err(),
            "row 0: a joint value is NaN"
        );
    }

    #[test]
    fn graph_run_bakes_a_sequence_of_moves_to_one_trajectory() {
        let robot = robot_of("toy.urdf");
        let json = r#"{
            "nodes":[
                {"id":"a","kind":{"type":"startConfig","q":[0.0,0.0]}},
                {"id":"b","kind":{"type":"startConfig","q":[0.4,-0.3]}},
                {"id":"c","kind":{"type":"startConfig","q":[-0.2,0.5]}},
                {"id":"m1","kind":{"type":"moveJ"}},
                {"id":"e","kind":{"type":"endConfig"}},
                {"id":"m2","kind":{"type":"moveJ"}},
                {"id":"seq","kind":{"type":"sequence"}},
                {"id":"v","kind":{"type":"view"}}
            ],
            "edges":[
                {"from":"a","fromPort":"config","to":"m1","toPort":"start"},
                {"from":"b","fromPort":"config","to":"m1","toPort":"goal"},
                {"from":"m1","fromPort":"clip","to":"e","toPort":"clip"},
                {"from":"e","fromPort":"config","to":"m2","toPort":"start"},
                {"from":"c","fromPort":"config","to":"m2","toPort":"goal"},
                {"from":"m1","fromPort":"clip","to":"seq","toPort":"first"},
                {"from":"m2","fromPort":"clip","to":"seq","toPort":"then"},
                {"from":"seq","fromPort":"clip","to":"v","toPort":"clip"}
            ]
        }"#;
        let doc: caliper::graph::GraphDoc = serde_json::from_str(json).unwrap();
        assert!(caliper::graph::validate(&doc, &robot.model).is_ok());
        let res = caliper::graph::run(&doc, &robot).unwrap();
        let traj = clip_to_trajectory(&robot.model, res.terminal_clip.as_ref().unwrap());
        assert_eq!(traj.q[0], vec![0.0, 0.0]);
        let end = traj.q.last().unwrap();
        assert!(
            (end[0] + 0.2).abs() < 1e-9 && (end[1] - 0.5).abs() < 1e-9,
            "{end:?}"
        );
        // through b on the way, once (the junction kept once)
        let at_b: Vec<usize> = (0..traj.q.len())
            .filter(|&k| (traj.q[k][0] - 0.4).abs() < 1e-9 && (traj.q[k][1] + 0.3).abs() < 1e-9)
            .collect();
        assert_eq!(at_b.len(), 1, "{at_b:?}");
        let k = at_b[0];
        assert!(k > 0 && k < traj.q.len() - 1);
        assert!(traj.times.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(traj.frames.len(), traj.q.len());
        // its dt is its longest step: the grid's, though the first move's
        // shorter last step is inside it (a run takes the samples a dt apart)
        let steps: Vec<f64> = traj.times.windows(2).map(|w| w[1] - w[0]).collect();
        // the short one is the first move's last, into b: inside the clip
        assert!(steps[k - 1] < caliper::graph::CLIP_DT - 1e-9, "{steps:?}");
        assert!(
            (traj.dt - caliper::graph::CLIP_DT).abs() < 1e-12,
            "{}",
            traj.dt
        );
        // a program opening on a tiny move (two samples, 0.004 s apart): the
        // dt is still the grid's, never its first step (a run 2.5× too fast)
        let tiny = caliper::graph::ClipData {
            times: vec![0.0, 0.004, 0.014, 0.024],
            qs: vec![
                vec![0.0, 0.0],
                vec![0.0, 1e-7],
                vec![0.1, 0.0],
                vec![0.2, 0.0],
            ],
            qds: vec![vec![0.0; 2]; 4],
        };
        assert!((clip_to_trajectory(&robot.model, &tiny).dt - 0.01).abs() < 1e-12);
        // the tags round-trip as saved
        let back = serde_json::to_value(&doc).unwrap();
        assert_eq!(
            back["nodes"][4]["kind"],
            serde_json::json!({"type":"endConfig"})
        );
        assert_eq!(
            back["nodes"][6]["kind"],
            serde_json::json!({"type":"sequence"})
        );
    }

    /// Every planned trajectory ships the compact path report: cycle time =
    /// clip duration, finite conditioning, and utilization within the very
    /// limits the plan was built from.
    #[test]
    fn planned_trajectory_carries_report() {
        let m = load("showcase6.urdf");
        let limits = MotionLimits::from_model(&m, &MotionLimitsConfig::default()).unwrap();
        // start OFF the all-zeros home: showcase6's wrist is exactly singular
        // there (sigma_min = 0), and this test asserts strict positivity.
        let start = vec![0.1, -0.3, 0.4, 0.2, -0.5, 0.1];
        let goal = vec![0.4, -0.6, 0.5, 0.3, -0.4, 0.2];
        let traj = move_j(&m, &start, &goal, &limits).unwrap();
        let dto = sample_to_dto(&m, &traj, 0.02, m.tip_frame(), "moveJ").unwrap();
        let rep = dto.report.expect("planned moves carry a report");
        assert!((rep.cycle_time - dto.duration).abs() < 1e-9);
        assert!(rep.min_sigma_min > 0.0 && rep.min_sigma_min.is_finite());
        assert!(rep.min_manipulability > 0.0);
        // the S-curve respects its own limits (small sampling slack)
        assert!(rep.vel_util <= 1.001 && rep.acc_util <= 1.001);
        assert!((0..m.ndof as i64).contains(&rep.vel_util_joint));
        // showcase6 bounds every joint, and this path stays inside the limits
        let (j, margin) = (rep.limit_margin_joint, rep.limit_margin.unwrap());
        assert!((0..m.ndof as i64).contains(&j));
        assert!(margin > 0.0);
    }

    /// A failing run returns a STRUCTURED error string (serde JSON of GraphError).
    #[test]
    fn graph_error_is_structured_json() {
        // Control on a non-inertia robot (toy) fails validation inside run().
        let robot = robot_of("toy.urdf");
        assert!(!robot.model.has_inertia);
        let json = r#"{
            "nodes":[
                {"id":"s","kind":{"type":"startConfig","q":[0.0,0.0]}},
                {"id":"g","kind":{"type":"startConfig","q":[0.1,0.1]}},
                {"id":"c","kind":{"type":"control","kp":100.0,"kd":20.0}},
                {"id":"v","kind":{"type":"view"}}
            ],
            "edges":[
                {"from":"s","fromPort":"config","to":"c","toPort":"start"},
                {"from":"g","fromPort":"config","to":"c","toPort":"goal"},
                {"from":"c","fromPort":"clip","to":"v","toPort":"clip"}
            ]
        }"#;
        let doc: caliper::graph::GraphDoc = serde_json::from_str(json).unwrap();
        let err = caliper::graph::run(&doc, &robot).unwrap_err();
        let s = graph_error_str(&err);
        assert!(
            s.contains("\"kind\":\"validation\""),
            "structured kind: {s}"
        );
        assert!(s.contains("diagnostics"), "carries diagnostics: {s}");
    }

    /// `graph_validate`'s DTO reports a clean DAG as ok with a full topo order, and
    /// a cycle as not-ok.
    #[test]
    fn diag_dto_reports_ok_and_cycle() {
        let robot = robot_of("toy.urdf");
        let ok_json = r#"{
            "nodes":[
                {"id":"s","kind":{"type":"startConfig","q":[0.0,0.0]}},
                {"id":"g","kind":{"type":"startConfig","q":[0.1,0.1]}},
                {"id":"mj","kind":{"type":"moveJ"}},
                {"id":"v","kind":{"type":"view"}}
            ],
            "edges":[
                {"from":"s","fromPort":"config","to":"mj","toPort":"start"},
                {"from":"g","fromPort":"config","to":"mj","toPort":"goal"},
                {"from":"mj","fromPort":"clip","to":"v","toPort":"clip"}
            ]
        }"#;
        let doc: caliper::graph::GraphDoc = serde_json::from_str(ok_json).unwrap();
        let d = diag_to_dto(&caliper::graph::validate(&doc, &robot.model));
        assert!(d.ok);
        assert_eq!(d.topo_order.len(), 4);
        assert!(d.cycle.is_empty());

        // two IK nodes seeding each other form a cycle.
        let cyc_json = r#"{
            "nodes":[
                {"id":"a","kind":{"type":"ik"}},
                {"id":"b","kind":{"type":"ik"}}
            ],
            "edges":[
                {"from":"a","fromPort":"config","to":"b","toPort":"seed"},
                {"from":"b","fromPort":"config","to":"a","toPort":"seed"}
            ]
        }"#;
        let doc: caliper::graph::GraphDoc = serde_json::from_str(cyc_json).unwrap();
        let d = diag_to_dto(&caliper::graph::validate(&doc, &robot.model));
        assert!(!d.ok);
        assert!(!d.cycle.is_empty());
    }

    // ===== visual rendering (R1.3) =====

    /// The VisualDto flattening: kinds, size fields, colors, origins, and
    /// resolved-vs-unresolved mesh paths, straight off the live fixtures.
    #[test]
    fn visual_dtos_map_shapes_and_meshes() {
        let info = robot_info_from_model(&load("visual_arm.urdf"));
        assert_eq!(info.visuals.len(), 6, "box+cylinder+sphere+3 meshes");

        let b = info.visuals.iter().find(|v| v.kind == "box").unwrap();
        assert_eq!(b.half_extents, Some([0.1, 0.1, 0.05]));
        assert_eq!(b.color, Some([0.9, 0.1, 0.1, 1.0]), "inline rgba");
        // origin xyz="0 0 0.05" → translation z in col-major slot 14
        assert!((b.origin[14] - 0.05).abs() < 1e-12);

        let c = info.visuals.iter().find(|v| v.kind == "cylinder").unwrap();
        assert_eq!((c.radius, c.length), (Some(0.04), Some(0.3)));
        assert_eq!(c.color, Some([0.2, 0.4, 0.8, 1.0]), "named material");

        let meshes: Vec<_> = info.visuals.iter().filter(|v| v.kind == "mesh").collect();
        assert_eq!(meshes.len(), 3);
        // resolved meshes carry absolute paths; the ghost is KEPT with path=None
        assert_eq!(meshes.iter().filter(|v| v.mesh_path.is_some()).count(), 2);
        let hand = meshes
            .iter()
            .find(|v| v.raw.as_deref() == Some("visual_hand.stl"))
            .unwrap();
        assert!(hand
            .mesh_path
            .as_ref()
            .unwrap()
            .ends_with("visual_hand.stl"));
        assert_eq!(hand.mesh_scale, Some([2.0, 2.0, 2.0]));
        assert!(info.visuals.iter().all(|v| v.frame < info.frames.len()));

        // showcase6: 7 primitive visuals, no meshes; toy: none at all.
        let s = robot_info_from_model(&load("showcase6.urdf"));
        assert_eq!(s.visuals.len(), 7);
        assert!(s.visuals.iter().all(|v| v.kind != "mesh"));
        assert!(robot_info_from_model(&load("toy.urdf")).visuals.is_empty());
    }

    /// read_mesh's gate: only the robot's own resolved visual meshes pass.
    #[test]
    fn mesh_allowlist_serves_own_meshes_only() {
        let m = load("visual_arm.urdf");
        let allow = visual_mesh_allowlist(&m);
        assert_eq!(allow.len(), 2, "visual_hand.stl + demo_pkg part.stl");

        // the exact paths the DTO hands the frontend are accepted…
        let info = robot_info_from_model(&m);
        for v in info.visuals.iter().filter(|v| v.mesh_path.is_some()) {
            allowed_mesh_path(&allow, v.mesh_path.as_ref().unwrap()).expect("own mesh allowed");
        }
        // …while any other existing file (even a sibling fixture) is rejected.
        let urdf = fixture("visual_arm.urdf");
        assert!(allowed_mesh_path(&allow, urdf.to_str().unwrap()).is_err());
        assert!(allowed_mesh_path(&allow, "/does/not/exist.stl").is_err());
        // a `..` detour to an allowed file still resolves and passes (canonicalized)…
        let dodge = fixture("../robots/visual_hand.stl");
        assert!(allowed_mesh_path(&allow, dodge.to_str().unwrap()).is_ok());
    }

    /// The file export/import commands enforce the GraphDoc contract on BOTH
    /// sides of the disk: garbage never lands in a file, a corrupted file never
    /// reaches the frontend, and a valid doc round-trips bytewise.
    #[test]
    fn graph_file_commands_validate_graphdoc() {
        let dir = std::env::temp_dir().join(format!("caliper-graph-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.caliper-graph.json");
        let p = path.to_string_lossy().to_string();
        // non-JSON and unknown-kind payloads are rejected before any write
        let bad_kind = r#"{"nodes":[{"id":"x","kind":{"type":"warpDrive"}}],"edges":[]}"#;
        assert!(save_graph_file(p.clone(), "{not json".into()).is_err());
        assert!(save_graph_file(p.clone(), bad_kind.into()).is_err());
        assert!(!path.exists(), "invalid payloads must never land on disk");
        // a valid GraphDoc round-trips bytewise
        let doc =
            r#"{"nodes":[{"id":"s","kind":{"type":"startConfig","q":[0.0,0.0]}}],"edges":[]}"#;
        save_graph_file(p.clone(), doc.into()).unwrap();
        assert_eq!(load_graph_file(p.clone()).unwrap(), doc);
        // a hand-corrupted file is rejected on read (never handed to the FE)
        std::fs::write(&path, "{]").unwrap();
        assert!(load_graph_file(p).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The verdict reader's gates: only `.json`, only files that exist, and the
    /// bytes come back verbatim (the FE does all the parsing).
    #[test]
    fn read_verdict_file_gates_extension_and_existence() {
        let dir = std::env::temp_dir().join(format!("caliper-verdict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("eval.json");
        let doc = r#"{"success_rate":0.5,"episodes":[]}"#;
        std::fs::write(&path, doc).unwrap();
        let p = path.to_string_lossy().to_string();
        assert_eq!(read_verdict_file(p.clone()).unwrap(), doc);
        // case-insensitive extension, but nothing else
        let upper = dir.join("EVAL.JSON");
        std::fs::write(&upper, doc).unwrap();
        assert!(read_verdict_file(upper.to_string_lossy().to_string()).is_ok());
        let txt = dir.join("eval.txt");
        std::fs::write(&txt, doc).unwrap();
        assert!(read_verdict_file(txt.to_string_lossy().to_string()).is_err());
        // a missing file, and a DIRECTORY that happens to end in .json, are
        // honest errors rather than panics
        assert!(read_verdict_file(dir.join("nope.json").to_string_lossy().to_string()).is_err());
        let dir_json = dir.join("run.json.d.json");
        std::fs::create_dir_all(&dir_json).unwrap();
        assert!(read_verdict_file(dir_json.to_string_lossy().to_string()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn sanitize_name_strips_unsafe() {
        // already-safe names pass through unchanged
        assert_eq!(sanitize_name("ok-name_1").unwrap(), "ok-name_1");
        assert!(sanitize_name("   ").is_err());
        assert!(sanitize_name("").is_err());
        // unsafe chars are replaced AND a hash of the original is appended so
        // distinct originals never collide onto one file
        let a = sanitize_name("a/b").unwrap();
        let b = sanitize_name("a.b").unwrap();
        assert!(a.starts_with("a_b-") && b.starts_with("a_b-"));
        assert_ne!(a, b, "distinct unsafe names must map to distinct files");
    }

    #[test]
    fn thumb_picks_are_evenly_spaced_and_clamped() {
        // endpoints included, monotonic, evenly spaced
        assert_eq!(thumb_picks(100, 8), vec![0, 14, 28, 42, 56, 70, 84, 99]);
        // fewer frames than thumbs → every frame once
        assert_eq!(thumb_picks(3, 8), vec![0, 1, 2]);
        assert_eq!(thumb_picks(1, 8), vec![0]);
        // degenerate requests
        assert_eq!(thumb_picks(10, 1), vec![0]);
        assert_eq!(thumb_picks(10, 0), vec![0]); // count floors at 1
        assert!(thumb_picks(0, 8).is_empty());
    }

    // ----- doctors (command wiring; the checks themselves are tested in
    // ----- caliper-doctor / caliper-dataset — here: positive + negative
    // ----- through the SAME impl the webview invokes) -----

    /// Negative: the doctor's all-healthy fixture reports ZERO findings.
    #[test]
    fn urdf_doctor_clean_fixture_is_clean() {
        let p = fixture("doctor_clean.urdf");
        let dto = urdf_doctor_impl(p.to_str().unwrap(), false).unwrap();
        assert!(
            dto.findings.is_empty(),
            "unexpected: {:?}",
            dto.findings[0].message
        );
        assert_eq!((dto.errors, dto.warnings, dto.infos), (0, 0, 0));
        assert!(dto.repair.is_none() && dto.after.is_none());
    }

    /// Positive: a load-breaking fixture surfaces Error findings (A003:
    /// unresolvable collision mesh = a silently dropped collider), lowercase
    /// severities on the wire, most-severe-first.
    #[test]
    fn urdf_doctor_surfaces_errors_on_broken_fixture() {
        let p = fixture("doctor_mesh_missing.urdf");
        let dto = urdf_doctor_impl(p.to_str().unwrap(), false).unwrap();
        assert!(dto.errors > 0);
        assert!(dto.findings.iter().any(|f| f.code == "A003"));
        assert!(dto
            .findings
            .iter()
            .all(|f| matches!(f.severity.as_str(), "error" | "warn" | "info")));
        assert_eq!(
            dto.findings[0].severity, "error",
            "sorted most-severe-first"
        );
    }

    /// The extension gate matches robot_info's (no arbitrary-file probing).
    #[test]
    fn urdf_doctor_rejects_non_urdf_paths() {
        assert!(urdf_doctor_impl("/etc/passwd", false).is_err());
    }

    /// Repair round-trip through the command impl: a URDF with three
    /// auto-fixable defects (A001 missing inertial, A007 no limits, A009
    /// non-unit axis) yields a SIBLING repaired copy that re-diagnoses clean
    /// and loads with full inertia; the input file is untouched. Numeric
    /// ground truth: a 0.1 m box collider at the default density 1000 kg/m³
    /// must come back as EXACTLY 1 kg (0.1³ · 1000).
    #[test]
    fn urdf_doctor_repair_produces_clean_loadable_copy() {
        let dir = std::env::temp_dir().join(format!("studio_doctor_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let urdf = dir.join("repairme.urdf");
        let text = r#"<?xml version="1.0"?>
<robot name="repairme">
  <link name="base">
    <inertial><origin xyz="0 0 0"/><mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
  </link>
  <link name="l1">
    <collision><origin xyz="0 0 0"/><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 2"/>
  </joint>
</robot>
"#;
        std::fs::write(&urdf, text).unwrap();

        let dto = urdf_doctor_impl(urdf.to_str().unwrap(), true).unwrap();
        // the diagnosis describes the ORIGINAL file
        assert!(dto.findings.iter().any(|f| f.code == "A001"));
        assert!(dto.findings.iter().any(|f| f.code == "A007"));
        assert!(dto.findings.iter().any(|f| f.code == "A009"));
        assert!(dto.findings.iter().filter(|f| f.auto_fixable).count() >= 3);
        let rep = dto.repair.expect("repair outcome present");
        assert!(rep.skipped.is_empty(), "skipped: {:?}", rep.skipped);
        assert_eq!(rep.out, repaired_out_path(&urdf).to_string_lossy());
        // the repaired copy re-diagnoses CLEAN…
        let after = dto.after.expect("after-repair findings present");
        assert!(after.is_empty(), "residual: {:?}", after[0].message);
        // …and actually compiles with real inertia of the analytic mass
        let m = Model::from_urdf(Path::new(&rep.out)).expect("repaired copy loads");
        assert!(m.has_inertia);
        assert!(
            (m.inertia[0].mass() - 1.0).abs() < 1e-9,
            "mass {}",
            m.inertia[0].mass()
        );
        // the input file was never modified
        assert_eq!(std::fs::read_to_string(&urdf).unwrap(), text);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Ragged episode rows (a corrupt parquet) come back as `Err`, not a
    /// command-thread panic: `rows[i][d]` used to index every row by the
    /// FIRST row's dim.
    #[test]
    fn episode_channels_ragged_rows_error_not_panic() {
        use std::collections::BTreeMap;
        let mut ragged: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
        ragged.insert(
            "observation.state".into(),
            vec![vec![0.1, 0.2], vec![0.3]], // frame 1 lost a value
        );
        let err = episode_channels(&ragged, &[0, 1]).unwrap_err();
        assert!(err.contains("ragged"), "unexpected message: {err}");
        assert!(
            err.contains("observation.state"),
            "names the feature: {err}"
        );
        // well-formed rows still transpose into per-dim series
        let mut ok: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
        ok.insert("action".into(), vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let ch = episode_channels(&ok, &[0, 1]).unwrap();
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].series, vec![vec![1.0, 3.0], vec![2.0, 4.0]]);
    }

    /// Repair NEVER overwrites an existing `<stem>.repaired.urdf` (someone's
    /// hand-edited copy, or another robot's output in a shared dir) — it
    /// writes the first free numbered sibling instead and leaves the
    /// existing file byte-identical.
    #[test]
    fn urdf_doctor_repair_never_overwrites_existing_output() {
        let dir = std::env::temp_dir().join(format!("studio_doctor_keep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let urdf = dir.join("repairme.urdf");
        std::fs::write(
            &urdf,
            r#"<?xml version="1.0"?>
<robot name="repairme">
  <link name="base">
    <inertial><origin xyz="0 0 0"/><mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
  </link>
  <link name="l1">
    <collision><origin xyz="0 0 0"/><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 2"/>
  </joint>
</robot>
"#,
        )
        .unwrap();
        // Someone's file already sits at the default output name.
        let sentinel = "PRECIOUS HAND-EDITED CONTENT";
        let default_out = repaired_out_path(&urdf);
        std::fs::write(&default_out, sentinel).unwrap();

        let dto = urdf_doctor_impl(urdf.to_str().unwrap(), true).unwrap();
        let rep = dto.repair.expect("repair outcome present");
        assert!(
            rep.out.ends_with("repairme.repaired-2.urdf"),
            "expected the numbered sibling, got `{}`",
            rep.out
        );
        // the pre-existing file is untouched, the numbered copy really loads
        assert_eq!(std::fs::read_to_string(&default_out).unwrap(), sentinel);
        assert!(Model::from_urdf(Path::new(&rep.out)).unwrap().has_inertia);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A planned mesh-copy destination that already exists with DIFFERENT
    /// content refuses loudly (nothing is clobbered, and no repaired URDF is
    /// left behind referencing the unmade copy); identical content is fine
    /// (an earlier repair's own copy) and repair proceeds.
    #[test]
    fn urdf_doctor_repair_refuses_conflicting_mesh_copy() {
        let dir = std::env::temp_dir().join(format!("studio_doctor_mesh_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::create_dir_all(dir.join("b")).unwrap();
        // Two DIFFERENT resolvable meshes sharing one basename → the repair
        // plans a disambiguation copy `b/m2__mesh.stl`.
        std::fs::write(dir.join("a/mesh.stl"), "solid a\nendsolid a\n").unwrap();
        std::fs::write(dir.join("b/mesh.stl"), "solid b\nendsolid b\n").unwrap();
        let urdf = dir.join("dup.urdf");
        std::fs::write(
            &urdf,
            r#"<?xml version="1.0"?>
<robot name="dup">
  <link name="base">
    <inertial><origin xyz="0 0 0"/><mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <link name="l1">
    <inertial><origin xyz="0 0 0"/><mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><origin xyz="0 0 0"/><geometry><mesh filename="a/mesh.stl"/></geometry></visual>
    <visual><origin xyz="0 0 0"/><geometry><mesh filename="b/mesh.stl"/></geometry></visual>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
</robot>
"#,
        )
        .unwrap();
        // An UNRELATED file already occupies the planned copy destination.
        let clash = dir.join("b/m2__mesh.stl");
        std::fs::write(&clash, "solid unrelated\nendsolid unrelated\n").unwrap();

        let err = urdf_doctor_impl(urdf.to_str().unwrap(), true).unwrap_err();
        assert!(
            err.contains("refusing to overwrite"),
            "unexpected error: {err}"
        );
        // nothing was clobbered, and no half-repair was written
        assert_eq!(
            std::fs::read_to_string(&clash).unwrap(),
            "solid unrelated\nendsolid unrelated\n"
        );
        assert!(
            !repaired_out_path(&urdf).exists(),
            "half-repair left behind"
        );

        // With the clash holding IDENTICAL bytes the copy is a no-op and the
        // repair succeeds.
        std::fs::write(&clash, "solid b\nendsolid b\n").unwrap();
        let dto = urdf_doctor_impl(urdf.to_str().unwrap(), true).unwrap();
        assert!(dto.repair.is_some());
        std::fs::remove_dir_all(&dir).ok();
    }

    // dataset-doctor fixtures, crafted with the caliper-dataset writer the
    // same way its own doctor tests do
    fn write_dataset(tag: &str, freeze_dof: bool) -> PathBuf {
        use caliper_dataset::{DatasetSpec, DatasetWriter, FeatureSpec};
        let dir =
            std::env::temp_dir().join(format!("studio_data_doctor_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let spec = DatasetSpec::new(
            50,
            "test_bot",
            vec![
                FeatureSpec::vector("observation.state", 2, Some(vec!["j1".into(), "j2".into()])),
                FeatureSpec::vector("action", 2, None),
            ],
        );
        let mut w = DatasetWriter::create(&dir, spec).unwrap();
        // deterministic splitmix-style noise, as in the engine's doctor tests
        let mut seed = 11u64;
        let mut noise = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for (ep, len) in [38usize, 39, 40, 41, 42, 43].into_iter().enumerate() {
            for _ in 0..len {
                let s = [noise(), if freeze_dof { 0.25 } else { noise() }];
                // smooth, non-echo, decorrelated action labels
                let a = [0.6 * s[0] + 0.25 * s[1], 0.6 * s[1] - 0.25 * s[0]];
                w.add_frame(&[("observation.state", &s), ("action", &a)])
                    .unwrap();
            }
            w.save_episode(if ep % 2 == 0 { "wave" } else { "reach" })
                .unwrap();
        }
        w.finalize().unwrap()
    }

    /// Negative: a healthy teleop-style dataset is a clean bill of health.
    #[test]
    fn dataset_doctor_clean_dataset_reports_nothing() {
        let root = write_dataset("clean", false);
        let dto = dataset_doctor_impl(root.to_str().unwrap()).unwrap();
        assert_eq!(dto.total_episodes, 6);
        assert_eq!(dto.fps, 50);
        assert!(
            dto.findings.is_empty(),
            "unexpected: {}",
            dto.findings[0].message
        );
        assert_eq!((dto.errors, dto.warnings, dto.infos), (0, 0, 0));
        std::fs::remove_dir_all(&root).ok();
    }

    /// Positive: a dof frozen across the whole dataset comes back as D001
    /// with the machine-readable feature + dof refs the Data panel jumps on.
    #[test]
    fn dataset_doctor_flags_frozen_dof_with_refs() {
        let root = write_dataset("frozen", true);
        let dto = dataset_doctor_impl(root.to_str().unwrap()).unwrap();
        let d1 = dto
            .findings
            .iter()
            .find(|f| f.code == "D001" && f.feature.as_deref() == Some("observation.state"))
            .expect("D001 on observation.state");
        assert_eq!(d1.dof, Some(1), "the frozen dof is j2");
        assert_eq!(d1.severity, "warning");
        assert!(dto.warnings > 0);
        std::fs::remove_dir_all(&root).ok();
    }

    /// An unreadable root is an Err (the report is never fabricated).
    #[test]
    fn a_finding_points_at_the_row_not_the_number_of_its_episode() {
        // a dataset filtered down to episodes 0, 2 and 3
        let ids = [0, 2, 3];
        assert_eq!([0, 2, 3].map(|e| episode_row(&ids, e)), [0, 1, 2]);
        assert_eq!(episode_row(&ids, 1), -1);
    }

    #[test]
    fn dataset_doctor_rejects_missing_root() {
        assert!(dataset_doctor_impl("/definitely/not/a/dataset").is_err());
    }

    /// A take whose robot froze before the recording stopped — D011, the
    /// finding that knows not just which episode but which frame.
    fn write_frozen_tail_dataset() -> PathBuf {
        use caliper_dataset::{DatasetSpec, DatasetWriter, FeatureSpec};
        let dir = std::env::temp_dir().join(format!("studio_data_tail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let spec = DatasetSpec::new(
            50,
            "test_bot",
            vec![
                FeatureSpec::vector("observation.state", 2, None),
                FeatureSpec::vector("action", 2, None),
            ],
        );
        let mut w = DatasetWriter::create(&dir, spec).unwrap();
        let mut seed = 11u64;
        let mut noise = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for _ in 0..2 {
            for _ in 0..20 {
                let s = [noise(), noise()];
                w.add_frame(&[("observation.state", &s), ("action", &s)])
                    .unwrap();
            }
            // the arm stops moving 6 frames before the operator stops recording
            let s = [0.3, -0.2];
            for _ in 0..6 {
                w.add_frame(&[("observation.state", &s), ("action", &s)])
                    .unwrap();
            }
            w.save_episode("t").unwrap();
        }
        w.finalize().unwrap()
    }

    /// D011 comes back with a FRAME ref, not just an episode — that is what
    /// lets the Data panel seek the replay to the instant it fired.
    #[test]
    fn dataset_doctor_localizes_a_frozen_tail_to_a_frame() {
        let root = write_frozen_tail_dataset();
        let dto = dataset_doctor_impl(root.to_str().unwrap()).unwrap();
        let d11 = dto
            .findings
            .iter()
            .find(|f| f.code == "D011")
            .expect("D011 on the frozen tail");
        assert_eq!(d11.episode, Some(0));
        // 26 frames, the last 5 bit-identical → the freeze starts at 21
        assert_eq!(d11.frame, Some(21));
        // a frame ref is meaningless without the episode it indexes into
        assert!(dto
            .findings
            .iter()
            .all(|f| f.frame.is_none() || f.episode.is_some()));
        std::fs::remove_dir_all(&root).ok();
    }

    // -- episode replay clips --

    /// The replay feature is a decision, not a guess: proprioception first,
    /// then the first real vector feature, never a bookkeeping column.
    #[test]
    fn replay_feature_prefers_state_and_never_an_index_column() {
        let map = |names: &[&str]| -> std::collections::BTreeMap<String, Vec<Vec<f32>>> {
            names
                .iter()
                .map(|n| ((*n).to_string(), vec![vec![0.0]]))
                .collect()
        };
        // BTreeMap order would hand back "action" first — state still wins
        let m = map(&["action", "observation.state"]);
        assert_eq!(replay_feature(&m).unwrap().as_str(), "observation.state");
        // a converted dataset without observation.state: first real feature
        let m = map(&["action", "observation.velocity"]);
        assert_eq!(replay_feature(&m).unwrap().as_str(), "action");
        // nothing but bookkeeping → no trajectory to replay at all
        let m = map(&["index", "task_index", "frame_index", "episode_index"]);
        assert!(replay_feature(&m).is_none());
    }

    /// A recorded episode bakes back into a clip: the take's own rows, posed
    /// through the loaded robot's FK, on the dataset's own 1/fps clock.
    #[test]
    fn episode_clip_round_trips_a_recorded_episode() {
        let root = write_dataset("clip", false);
        let state = AppState::default();
        load_robot_into_state(&fixture("toy.urdf").display().to_string(), &state)
            .expect("toy.urdf loads");
        let dto = dataset_episode_clip_impl(root.to_str().unwrap(), 1, &state).expect("clip bakes");

        let reader = caliper_dataset::DatasetReader::open(&root).unwrap();
        let rows = reader.read_episode(1).unwrap().features["observation.state"].clone();

        assert_eq!(dto.kind, "episode");
        assert_eq!(dto.ndof, 2);
        assert!((dto.dt - 0.02).abs() < 1e-12, "dt is 1/fps");
        assert_eq!(dto.q.len(), rows.len());
        assert_eq!(dto.frames.len(), rows.len());
        assert_eq!(dto.tip_path.len(), rows.len());
        assert!((dto.duration - (rows.len() - 1) as f64 * 0.02).abs() < 1e-12);
        // every recorded row, verbatim and in order — no resampling, no filter
        for (i, row) in rows.iter().enumerate() {
            let want: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            assert_eq!(dto.q[i], want, "frame {i}");
            assert!((dto.times[i] - i as f64 * 0.02).abs() < 1e-12, "frame {i}");
        }
        // the poses ARE the engine's FK of those rows
        let model = load("toy.urdf");
        let (want_frames, want_tip) = bake_frame_row(&model, &dto.q[3]);
        assert_eq!(dto.frames[3], want_frames);
        assert_eq!(dto.tip_path[3], want_tip);
        // a take records positions; velocity was never measured, so it is zero
        // rather than a difference quotient nobody demonstrated
        assert!(dto.qd.iter().all(|r| r.iter().all(|&v| v == 0.0)));
        assert!(dto.ok && !dto.settled);
        std::fs::remove_dir_all(&root).ok();
    }

    /// Wrong robot open = a loud error naming BOTH sizes, never a silent
    /// truncation or a pose built from the wrong joints.
    #[test]
    fn episode_clip_refuses_a_robot_of_the_wrong_size() {
        let root = write_dataset("clip_mismatch", false);
        let state = AppState::default();
        load_robot_into_state(&fixture("gripper_arm.urdf").display().to_string(), &state)
            .expect("gripper_arm.urdf loads");
        let Err(err) = dataset_episode_clip_impl(root.to_str().unwrap(), 0, &state) else {
            panic!("a 3-joint robot must not replay a 2-dof take");
        };
        assert!(err.contains("3 joints"), "{err}");
        assert!(err.contains("2-dimensional"), "{err}");
        std::fs::remove_dir_all(&root).ok();
    }

    /// Replay poses the OPEN robot — with none open there is nothing to pose.
    #[test]
    fn episode_clip_needs_a_loaded_robot() {
        let root = write_dataset("clip_norobot", false);
        let Err(err) = dataset_episode_clip_impl(root.to_str().unwrap(), 0, &AppState::default())
        else {
            panic!("replay with no robot open must not fabricate a pose");
        };
        assert!(err.contains("no robot loaded"), "{err}");
        std::fs::remove_dir_all(&root).ok();
    }

    /// An episode index the dataset does not have is an Err, not an empty clip.
    #[test]
    fn episode_clip_rejects_an_unknown_episode() {
        let root = write_dataset("clip_range", false);
        let state = AppState::default();
        load_robot_into_state(&fixture("toy.urdf").display().to_string(), &state).unwrap();
        assert!(dataset_episode_clip_impl(root.to_str().unwrap(), 99, &state).is_err());
        std::fs::remove_dir_all(&root).ok();
    }
}
