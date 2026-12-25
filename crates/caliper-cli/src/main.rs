//! `caliper` — the command-line face of the engine.
use caliper::calib::{CalibOptions, calibrate_joint_offsets};
use caliper::dynamics::{self, GRAVITY_EARTH, Simulator};
use caliper::hal::{
    ControlLoop, DatasetReader, DatasetSpec, Episode, Gains, HoldSetpoint, JointMap,
    LeaderFollowerSource, PhysicsSimBackend, Recorder, RobotBackend, SimBackend, replay_frame,
};
use caliper::ik::{IkOpts, analytic_ik_6r, ik};
use caliper::kinematics::{
    JacFrame, Jacobian, LintSeverity, SingularityKind, SingularityParams, fk_frame, jacobian,
};
use caliper::motion::{
    CartesianMoveOpts, MotionLimits, MotionLimitsConfig, move_c, move_j, move_l,
    retime_time_optimal,
};
use caliper::planning::path_length;
use caliper::planning::reach::{ReachChecker, ReachConfig, ReachStatus};
use caliper::planning::{Planner, PlannerConfig};
use caliper::spatial::{Se3, rotation_from_matrix};
use caliper_collision::{CollisionModel, WorldScene};
use caliper_dataset::{
    DatasetReader as DatasetReaderV3, DatasetSpec as DatasetSpecV3, DatasetWriter, FeatureSpec,
};
use caliper_sim_mujoco::mjcf::{Actuation, MjcfOptions, mjcf_from_model};
use clap::{Parser, Subcommand, ValueEnum};
use nalgebra::{Matrix3, Matrix4, Vector3};
use std::path::PathBuf;
use std::sync::Arc;

mod policy;
mod report;
mod zoo;

#[derive(Parser)]
#[command(
    name = "caliper",
    version,
    about = "Caliper — a modern robotics engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print engine info.
    Info,
    /// Load a robot from a URDF file and print its structure.
    Load {
        /// Path to a .urdf file.
        urdf: PathBuf,
    },
    /// Materialize a real-robot URDF from the built-in zoo (no network).
    ///
    /// Four corpus robots ship EMBEDDED in this binary as small text URDFs,
    /// vendored verbatim (licenses attributed in the output). Meshes are
    /// deliberately NOT embedded: visuals fall back, collision meshes drop
    /// LOUDLY, kinematics stay exact. Known `caliper doctor` Error findings
    /// per file are documented, not papered over.
    Fetch {
        /// Robot name from the zoo (see `caliper fetch --list`).
        name: Option<String>,
        /// Output directory. Defaults to `~/.cache/caliper/zoo/`.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Table the registry (name, dof, license, source) instead of fetching.
        #[arg(long)]
        list: bool,
    },
    /// Forward kinematics for a joint configuration (Phase 1).
    Fk {
        /// Path to a .urdf file.
        urdf: PathBuf,
        /// Comma-separated joint values, e.g. --joints 0.1,0.2,0.0
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        joints: Vec<f64>,
    },
    /// Inverse kinematics: solve `frame` to a target pose.
    Ik {
        /// Path to a .urdf file.
        urdf: PathBuf,
        /// Target as 12 numbers: 9 row-major rotation then tx,ty,tz.
        /// e.g. --target 1,0,0,0,1,0,0,0,1,0.3,0.0,0.2
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        target: Vec<f64>,
        /// Comma-separated seed config (length = ndof).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        seed: Vec<f64>,
        /// Optional frame name; defaults to the tip frame.
        #[arg(long)]
        frame: Option<String>,
        /// Use the closed-form analytic solver (spherical-wrist 6R only); falls
        /// back with a clear notice + non-zero exit if the model is not 6R.
        #[arg(long)]
        analytic: bool,
    },
    /// Singularity / manipulability analysis at a configuration.
    Analyze {
        /// Path to a .urdf file.
        urdf: PathBuf,
        /// Comma-separated joint values (length = ndof).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        joints: Vec<f64>,
        /// Optional frame name; defaults to the tip frame.
        #[arg(long)]
        frame: Option<String>,
        /// Machine-readable JSON instead of the text report.
        #[arg(long)]
        json: bool,
    },
    /// Plan a jerk-limited move and print sampled waypoints.
    Move {
        urdf: PathBuf,
        /// MOVE_J goal config (length = ndof). Mutually exclusive with --target.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        goal: Option<Vec<f64>>,
        /// MOVE_L Cartesian target: 12 numbers (9 row-major R then tx,ty,tz), as `ik`.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        target: Option<Vec<f64>>,
        /// MOVE_C via point (tx,ty,tz): plan a circular arc THROUGH this
        /// Cartesian point to --target instead of a straight line.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        via: Option<Vec<f64>>,
        /// Start config (length = ndof). Defaults to all-zeros (home).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        start: Option<Vec<f64>>,
        /// Sample period seconds for the printed table.
        #[arg(long, default_value_t = 0.05)]
        dt: f64,
        #[arg(long)]
        frame: Option<String>,
        /// Time-optimal (acceleration-limited, corner-stop bang-bang TOPP)
        /// retiming instead of the jerk-limited S-curve.
        /// Joint-space --goal only (not Cartesian --target).
        #[arg(long)]
        time_optimal: bool,
    },
    /// Inverse/forward dynamics at a configuration (Phase 4).
    Dyn {
        urdf: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        joints: Vec<f64>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        vel: Option<Vec<f64>>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        accel: Option<Vec<f64>>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        gravity: Option<Vec<f64>>,
        #[arg(long)]
        mass_matrix: bool,
    },
    /// Time-step the passive/forced dynamics and print q + total energy (Phase 4).
    Sim {
        urdf: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        start: Option<Vec<f64>>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        torque: Option<Vec<f64>>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        gravity: Option<Vec<f64>>,
        #[arg(long, default_value_t = 0.0)]
        damping: f64,
        #[arg(long, default_value_t = 2.0)]
        duration: f64,
        #[arg(long, default_value_t = 1e-3)]
        dt: f64,
        #[arg(long, default_value_t = 0.1)]
        print_dt: f64,
    },
    /// Run the deterministic control loop on a physical sim to a goal (Phase 5).
    Run {
        urdf: PathBuf,
        /// Goal joint configuration (length = ndof).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        goal: Vec<f64>,
        /// Start config (length = ndof). Defaults to all-zeros.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        start: Option<Vec<f64>>,
        #[arg(long, default_value_t = 100.0)]
        kp: f64,
        #[arg(long, default_value_t = 20.0)]
        kd: f64,
        #[arg(long, default_value_t = 1e-3)]
        dt: f64,
        #[arg(long, default_value_t = 4000)]
        ticks: usize,
    },
    /// Leader-follower teleop demo (pure sim): a follower tracks a scripted leader.
    Teleop {
        urdf: PathBuf,
        #[arg(long, default_value_t = 3000)]
        ticks: usize,
        #[arg(long, default_value_t = 1e-3)]
        dt: f64,
    },
    /// Run a control loop and record a LeRobotDataset episode (v3.0 by default).
    ///
    /// NOTE: the default format changed from v2.1 to v3.0 (what lerobot >= 0.4
    /// loads natively); pass `--format v21` to get the old layout.
    Record {
        urdf: PathBuf,
        /// Output dataset directory.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        goal: Vec<f64>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        start: Option<Vec<f64>>,
        #[arg(long, default_value_t = 2000)]
        ticks: usize,
        #[arg(long, default_value_t = 50)]
        fps: u32,
        #[arg(long, default_value = "caliper demo")]
        task: String,
        /// Dataset format. DEFAULT CHANGED to v3 (LeRobotDataset v3.0, the
        /// only layout lerobot >= 0.4 loads natively); pass --format v21 for
        /// the legacy v2.1 layout previous releases wrote.
        #[arg(long, value_enum, default_value_t = DatasetFormat::V3)]
        format: DatasetFormat,
    },
    /// Replay a recorded LeRobotDataset episode through a sim backend
    /// (v3.0 or legacy v2.1, auto-detected from meta/info.json).
    Replay {
        urdf: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 0)]
        episode: usize,
    },
    /// Check self/world collisions at a configuration (Phase 5).
    Collide {
        urdf: PathBuf,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        joints: Vec<f64>,
        /// Add a solid ground half-space at z = <ground>.
        #[arg(long, allow_hyphen_values = true)]
        ground: Option<f64>,
        /// Collider inflation margin (m).
        #[arg(long, default_value_t = 0.0)]
        margin: f64,
        /// Also print EPA penetration contacts (normal, depth, witness) per
        /// self-colliding pair.
        #[arg(long)]
        contacts: bool,
        /// Machine-readable JSON instead of the text report.
        #[arg(long)]
        json: bool,
    },
    /// Plan a collision-free path to a joint goal or Cartesian --target (Phase 6).
    Plan {
        urdf: PathBuf,
        /// Joint-space goal (length = ndof). Mutually exclusive with --target.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        goal: Option<Vec<f64>>,
        /// Cartesian goal: 12 numbers (9 row-major R then tx,ty,tz), as `ik`.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        target: Option<Vec<f64>>,
        /// Start config (length = ndof). Defaults to all-zeros.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        start: Option<Vec<f64>>,
        /// Solid ground half-space at z = <ground>.
        #[arg(long, allow_hyphen_values = true)]
        ground: Option<f64>,
        /// Obstacle box: 6 numbers cx,cy,cz,hx,hy,hz.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        obstacle: Option<Vec<f64>>,
        /// PRNG seed (determinism).
        #[arg(long, default_value_t = 0xCA11)]
        seed: u64,
        /// Frame for a Cartesian --target; defaults to the tip frame.
        #[arg(long)]
        frame: Option<String>,
        /// Use the asymptotically-optimal RRT* planner instead of RRT-Connect.
        /// Joint-space --goal only (not Cartesian --target).
        #[arg(long)]
        optimal: bool,
        /// RRT* sample budget (only with --optimal).
        #[arg(long, default_value_t = 4000)]
        iters: usize,
        /// Use the PRM (Probabilistic RoadMap) planner instead of RRT-Connect.
        /// Joint-space --goal only (not Cartesian --target).
        #[arg(long)]
        prm: bool,
        /// PRM milestone budget (only with --prm).
        #[arg(long, default_value_t = 400)]
        samples: usize,
        /// PRM nearest-neighbour degree (only with --prm).
        #[arg(long, default_value_t = 8)]
        k: usize,
    },
    /// Calibrate joint-zero offsets from measured tip poses (kinematic calibration).
    ///
    /// Observations JSON schema (--observations <file.json>):
    ///   {"observations": [
    ///     {"q": [j0, j1, ...],            // commanded config, length = ndof
    ///      "pose": [16 numbers]},         // measured tip pose, 4x4 COLUMN-MAJOR
    ///     {"q": [...],
    ///      "pose": [[r00,r01,r02,tx],     // OR a 4x4 nested (row-major) homogeneous
    ///               [r10,r11,r12,ty],     //    matrix
    ///               [r20,r21,r22,tz],
    ///               [0,0,0,1]]}
    ///   ]}
    /// Each `pose` is FK(q + delta) for the unknown true offset `delta`; the solver
    /// recovers `delta` so that FK(q + delta) matches every measured pose.
    ///
    /// --self-test synthesizes observations from a known --offset via FK, so the
    /// command is runnable headlessly and demonstrates exact offset recovery.
    Calibrate {
        urdf: PathBuf,
        /// Measured frame; defaults to the tip frame.
        #[arg(long)]
        frame: Option<String>,
        /// Observations JSON file (schema above). Mutually exclusive with --self-test.
        #[arg(long)]
        observations: Option<PathBuf>,
        /// Synthesize observations from FK with a known offset (headless demo).
        #[arg(long)]
        self_test: bool,
        /// True offset for --self-test (length = ndof). Defaults to a small canned offset.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        offset: Option<Vec<f64>>,
    },
    /// Collision-aware reachability of a Cartesian pose (Phase 6).
    Reach {
        urdf: PathBuf,
        /// Cartesian pose: 12 numbers (9 row-major R then tx,ty,tz).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        target: Vec<f64>,
        #[arg(long, allow_hyphen_values = true)]
        ground: Option<f64>,
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        obstacle: Option<Vec<f64>>,
        #[arg(long)]
        frame: Option<String>,
        /// Machine-readable JSON instead of the text report.
        #[arg(long)]
        json: bool,
    },
    /// Cycle-time + path-quality report for a jerk-limited MOVE_J (OLP table
    /// stakes): total/per-segment time, min/mean manipulability + min σ_min
    /// along the path, per-joint limit margins, and vel/acc utilization —
    /// plus a LINT section of typed findings (T001–T009: limit violations,
    /// near-limit dwell, wrap-around detours, jerk spikes, singular
    /// corridors, collisions and near-misses).
    Report {
        urdf: PathBuf,
        /// MOVE_J goal config (comma-separated, length = ndof). Repeat --goal
        /// for waypoints: each occurrence is one segment endpoint, timed per
        /// segment. (One string per occurrence, parsed by hand — clap cannot
        /// infer a parser for a Vec inside a Vec.)
        #[arg(long, allow_hyphen_values = true, required = true)]
        goal: Vec<String>,
        /// Start config (length = ndof). Defaults to all-zeros (home).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        start: Option<Vec<f64>>,
        /// Samples per segment for the path metrics.
        #[arg(long, default_value_t = 100)]
        samples: usize,
        /// Optional frame name; defaults to the tip frame.
        #[arg(long)]
        frame: Option<String>,
        /// Solid ground half-space at z = <ground> for the collision lint.
        #[arg(long, allow_hyphen_values = true)]
        ground: Option<f64>,
        /// Obstacle box for the collision lint: 6 numbers cx,cy,cz,hx,hy,hz.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        obstacle: Option<Vec<f64>>,
        /// Clearance margin (m) for the near-miss lint (T009): warn when the
        /// path passes within this distance of an obstacle or itself
        /// (conservative boolean probe — collider pairs trip anywhere below
        /// 2x this value, the ground below 1x). 0 disables the probe.
        #[arg(long, default_value_t = 0.0)]
        clearance: f64,
        /// Exit non-zero when the lint reports any Error-severity finding.
        #[arg(long)]
        strict: bool,
        /// Machine-readable JSON instead of the table.
        #[arg(long)]
        json: bool,
    },
    /// Export a robot as an MJCF (MuJoCo XML) model — the lingua franca of
    /// the MuJoCo / MJX / Warp / Newton GPU-sim ecosystem.
    ///
    /// Collision/dynamics-focused: primitive colliders always; mesh
    /// (convex-hull) colliders only with --hull-meshes (inline-vertex mesh
    /// assets — no files on disk); visuals are never exported. The XML goes
    /// to stdout (or --out); the one-line summary and errors go to stderr.
    Mjcf {
        /// Path to a .urdf file.
        urdf: PathBuf,
        /// Output .xml path; prints the MJCF to stdout when omitted.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Add an infinite ground plane at z = <GROUND>. Bare `--ground`
        /// means z = 0; negative heights need the `=` form, e.g.
        /// `--ground=-0.2`.
        #[arg(long, num_args = 0..=1, default_missing_value = "0")]
        ground: Option<f64>,
        /// Emit one <position> servo per joint (--kp/--kv gains) instead of
        /// the default torque-direct (actuator-less) document.
        #[arg(long)]
        actuators: bool,
        /// Position-servo proportional gain (only with --actuators).
        #[arg(long, default_value_t = 100.0)]
        kp: f64,
        /// Position-servo damping gain (only with --actuators).
        #[arg(long, default_value_t = 10.0)]
        kv: f64,
        /// Export ConvexHull (mesh) colliders as inline-vertex MJCF mesh
        /// assets (MuJoCo convex-hulls them natively). Off by default: hull
        /// colliders are then SKIPPED and counted in the summary.
        #[arg(long)]
        hull_meshes: bool,
        /// MuJoCo integration timestep (s).
        #[arg(long, default_value_t = 1e-3)]
        timestep: f64,
    },
    /// Run or validate a Caliper node graph (.caliper-graph.json) (Phase 8).
    Graph {
        #[command(subcommand)]
        action: GraphCmd,
    },
    /// Diagnose (and optionally repair) a URDF / xacro robot description:
    /// missing or implausible inertials, unresolvable meshes, duplicate mesh
    /// basenames, missing colliders, unusable limits, bad axes, mimic
    /// defects, xacro leftovers (stable codes A001–A014). Findings never
    /// change the exit code — the report IS the product; a file that cannot
    /// even be inspected errors out.
    Doctor {
        /// Path to a .urdf (or .xacro) file.
        urdf: PathBuf,
        /// Apply every mechanical repair (computed inertials, normalized
        /// axes, deduped mesh basenames, conservative limits) and write a
        /// repaired COPY — the input file is never modified.
        #[arg(long)]
        repair: bool,
        /// Where to write the repaired copy (only with --repair). Defaults
        /// to `<input>.repaired.urdf` next to the input, where relative mesh
        /// references keep resolving.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Uniform material density (kg/m^3) for computed inertials (only
        /// with --repair). Default 1000 (water) — a sane mid-range for
        /// printed/machined robot parts.
        #[arg(long, default_value_t = 1000.0)]
        density: f64,
        /// Machine-readable JSON instead of the text report.
        #[arg(long)]
        json: bool,
    },
    /// Dataset tooling for LeRobotDataset v3.0 roots.
    /// (`record`/`replay` above stay top-level; new dataset-level commands
    /// nest here, like `graph`.)
    Data {
        #[command(subcommand)]
        action: DataCmd,
    },
    /// Trained LeRobot policies.
    Policy {
        #[command(subcommand)]
        action: PolicyCmd,
    },
}

/// `caliper policy`: trained LeRobot policies.
#[derive(Subcommand)]
enum PolicyCmd {
    /// Say what a trained policy takes and gives, and whether it fits an
    /// SO-101: another robot's, inputs an arm does not have, units, joints
    /// that never moved in training, missing training numbers or weights
    /// (stable codes F001–F017). Reads the checkpoint's files only: no
    /// Python, no pickle, nothing is run. Findings never change the exit
    /// code; a directory that is no policy errors out.
    Check {
        /// A checkpoint directory, or a training run (its last checkpoint).
        dir: PathBuf,
        /// Machine-readable JSON instead of the text report.
        #[arg(long)]
        json: bool,
    },
}

/// `caliper data`: dataset-level tooling.
#[derive(Subcommand)]
enum DataCmd {
    /// Pre-training diagnostics over a LeRobotDataset v3.0: variance
    /// collapse, stale stats, saturated/echo/tiny/contradictory actions,
    /// coverage holes, corridor data, length/timestamp anomalies, frozen
    /// tails, dead cameras, duplicate episodes (stable codes D001–D019).
    /// Findings never change the exit code; an unreadable dataset errors out.
    Doctor {
        /// Dataset root directory (the one containing meta/ and data/).
        root: PathBuf,
        /// Machine-readable JSON instead of the text report.
        #[arg(long)]
        json: bool,
    },
    /// Delete episodes (offline edit). Survivors are renumbered densely
    /// (episode/global indices, task remap dropping now-unused tasks, stats
    /// recomputed, tags remapped); the rewrite swaps in atomically, so the
    /// result is always lerobot-loadable. Refuses to delete every episode.
    Delete {
        /// Dataset root directory (the one containing meta/ and data/).
        root: PathBuf,
        /// Episode indices to delete, e.g. --episodes 0,3,7.
        #[arg(long, value_delimiter = ',', required = true)]
        episodes: Vec<usize>,
    },
    /// Split one episode into two at a local frame. Both halves keep the
    /// task and tags; the second half's timestamps restart at 0
    /// (per-episode-relative, as v3.0 stores them).
    Split {
        /// Dataset root directory (the one containing meta/ and data/).
        root: PathBuf,
        /// Episode index to split.
        #[arg(long)]
        episode: usize,
        /// Local frame the SECOND half starts at (0 < frame < length).
        #[arg(long)]
        frame: usize,
    },
    /// Merge two ADJACENT episodes (second == first + 1) into one. Tasks are
    /// unioned (each frame keeps its own task_index); the second episode's
    /// timestamps continue 1/fps after the first's.
    Merge {
        /// Dataset root directory (the one containing meta/ and data/).
        root: PathBuf,
        /// First episode index.
        #[arg(long)]
        first: usize,
        /// Second episode index (must be first + 1).
        #[arg(long)]
        second: usize,
    },
    /// List or edit the caliper tags sidecar (`meta/caliper_tags.json` — a
    /// caliper extension lerobot ignores; the edit verbs above remap it
    /// automatically). Without flags, tables every tagged episode.
    Tag {
        /// Dataset root directory (the one containing meta/ and data/).
        root: PathBuf,
        /// Episode to edit (required with --add / --remove / --clear).
        #[arg(long)]
        episode: Option<usize>,
        /// Tag(s) to add (comma-separate or repeat the flag).
        #[arg(long, value_delimiter = ',')]
        add: Vec<String>,
        /// Tag(s) to remove (comma-separate or repeat the flag).
        #[arg(long, value_delimiter = ',')]
        remove: Vec<String>,
        /// Remove EVERY tag of --episode.
        #[arg(long)]
        clear: bool,
    },
}

#[derive(Subcommand)]
enum GraphCmd {
    /// Execute a graph against a robot and print a result summary.
    Run {
        /// Path to a .urdf file.
        urdf: PathBuf,
        /// Path to a .caliper-graph.json document.
        graph: PathBuf,
        /// Optional path to write the terminal clip as JSON (ClipData).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Validate a graph against a robot (no execution).
    Validate {
        /// Path to a .urdf file.
        urdf: PathBuf,
        /// Path to a .caliper-graph.json document.
        graph: PathBuf,
    },
}

/// `caliper record --format`: which LeRobotDataset layout to write.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DatasetFormat {
    /// LeRobotDataset v3.0 — native lerobot >= 0.4 layout (the default).
    V3,
    /// Legacy LeRobotDataset v2.1 (needs lerobot's v2.1→v3.0 converter for
    /// lerobot >= 0.4).
    V21,
}

/// The feature layout both recording faces write: `observation.state` +
/// `action`, one element per joint, named after the model's joints.
fn dataset_spec_v3(m: &caliper::model::Model, fps: u32) -> DatasetSpecV3 {
    let names = Some(m.joint_names.clone());
    DatasetSpecV3::new(
        fps,
        m.name.clone(),
        vec![
            FeatureSpec::vector("observation.state", m.ndof, names.clone()),
            FeatureSpec::vector("action", m.ndof, names),
        ],
    )
}

fn resolve_frame(model: &caliper::model::Model, frame: &Option<String>) -> anyhow::Result<usize> {
    match frame {
        None => Ok(model.tip_frame()),
        Some(name) => model.frame_id(name).ok_or_else(|| {
            let known: Vec<&str> = (0..model.frames.len())
                .map(|f| model.frame_name(f))
                .collect();
            anyhow::anyhow!(
                "unknown frame `{name}`; this robot's frames: [{}]",
                known.join(", ")
            )
        }),
    }
}

fn grav_vec(g: &Option<Vec<f64>>) -> anyhow::Result<Vector3<f64>> {
    match g {
        None => Ok(GRAVITY_EARTH),
        Some(v) => {
            anyhow::ensure!(
                v.len() == 3,
                "--gravity needs 3 values x,y,z (m/s^2), got {}",
                v.len()
            );
            anyhow::ensure!(v.iter().all(|x| x.is_finite()), "--gravity must be finite");
            Ok(Vector3::new(v[0], v[1], v[2]))
        }
    }
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().cmd {
        Cmd::Info => {
            println!("Caliper engine v{}", caliper::VERSION);
            println!("a modern, open robotics engine — kinematics · IK · singularity · control");
        }
        Cmd::Load { urdf } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            println!("robot: {}", robot.name);
            println!("dof:   {}", robot.ndof());
            for (i, j) in robot.joint_names.iter().enumerate() {
                println!("  [{i}] {j}");
            }
        }
        Cmd::Fetch { name, dir, list } => {
            if list {
                anyhow::ensure!(
                    name.is_none() && dir.is_none(),
                    "--list only tables the registry; it takes no <NAME> or --dir"
                );
                println!(
                    "ZOO — {} real-robot URDFs embedded in this binary (no network)",
                    zoo::REGISTRY.len()
                );
                println!("  {:<18} {:>3}  {:<12}  source", "name", "dof", "license");
                for e in zoo::REGISTRY {
                    println!(
                        "  {:<18} {:>3}  {:<12}  {}",
                        e.name, e.dof, e.license, e.source
                    );
                }
                println!("  caveat: {}", zoo::MESH_CAVEAT);
                println!("  fetch one: caliper fetch <name> [--dir DIR]");
            } else {
                let name = name.ok_or_else(|| {
                    anyhow::anyhow!(
                        "pass a robot name (or --list); the zoo has: [{}]",
                        zoo::names().join(", ")
                    )
                })?;
                let entry = zoo::find(&name).ok_or_else(|| {
                    anyhow::anyhow!(
                        "unknown robot `{name}`; the zoo has: [{}]",
                        zoo::names().join(", ")
                    )
                })?;
                let dir = match dir {
                    Some(d) => d,
                    None => zoo::default_dir()?,
                };
                let (path, status) = zoo::fetch(entry, &dir)?;
                // first line = the bare absolute path (scriptable: `head -1`)
                println!("{}", path.display());
                println!("  status  : {}", status.describe());
                println!("  robot   : {} — {} dof", entry.robot, entry.dof);
                println!(
                    "  license : {} — vendored verbatim from {}",
                    entry.license, entry.source
                );
                println!("  caveat  : {}", zoo::MESH_CAVEAT);
                if entry.known_doctor_errors.is_empty() {
                    println!("  doctor  : clean (no known Error findings)");
                } else {
                    println!(
                        "  doctor  : known Error findings [{}] — {}",
                        entry.known_doctor_errors.join(", "),
                        entry.doctor_note
                    );
                }
            }
        }
        Cmd::Fk { urdf, joints } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                joints.len() == m.ndof,
                "expected {} joint value(s), got {}",
                m.ndof,
                joints.len()
            );
            let pose = caliper::kinematics::fk_tip(m, &joints);
            let p = pose.translation();
            let r = pose.0.rotation.euler_angles();
            let tip = m.frame_name(m.tip_frame());
            println!(
                "FK '{}' → tip frame '{}'  (q = {:?})",
                robot.name, tip, joints
            );
            println!("  position : [{:.5}, {:.5}, {:.5}]", p[0], p[1], p[2]);
            println!("  rpy      : [{:.5}, {:.5}, {:.5}]", r.0, r.1, r.2);
        }
        Cmd::Ik {
            urdf,
            target,
            seed,
            frame,
            analytic,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                target.len() == 12,
                "expected 12 target values (9 row-major R then tx,ty,tz), got {}",
                target.len()
            );
            anyhow::ensure!(
                seed.len() == m.ndof,
                "expected {} seed value(s), got {}",
                m.ndof,
                seed.len()
            );
            anyhow::ensure!(
                target.iter().chain(seed.iter()).all(|x| x.is_finite()),
                "target/seed contains a non-finite value (NaN/Inf)"
            );
            let f = resolve_frame(m, &frame)?;
            let rot = Matrix3::new(
                target[0], target[1], target[2], target[3], target[4], target[5], target[6],
                target[7], target[8],
            );
            let trans = Vector3::new(target[9], target[10], target[11]);
            // Closed-form projection onto SO(3): exact on half-turns (tool-down).
            let quat = rotation_from_matrix(&rot).map_err(|e| anyhow::anyhow!("--target: {e}"))?;
            let target_se3 = Se3::from_parts(trans, quat);
            let tip = m.frame_name(f);
            if analytic {
                match analytic_ik_6r(m, f, &target_se3, Some(seed.as_slice())) {
                    None => {
                        eprintln!(
                            "IK (analytic) '{}' -> frame '{tip}': model is NOT a spherical-wrist 6R",
                            robot.name
                        );
                        eprintln!("  in the canonical alignment the closed form needs;");
                        eprintln!("  rerun without --analytic to use the numeric IK solver.");
                        std::process::exit(2);
                    }
                    Some(branches) if branches.is_empty() => {
                        eprintln!("IK (analytic) '{}' -> frame '{tip}'", robot.name);
                        eprintln!(
                            "  recognised spherical-wrist 6R, but the pose is UNREACHABLE (0 branches)"
                        );
                        std::process::exit(1);
                    }
                    Some(branches) => {
                        // `seed` was given, so branches[0] is the seed-nearest solution.
                        let best = &branches[0];
                        let ee = fk_frame(m, best, f);
                        let residual = ee.inverse().compose(&target_se3).log().0.norm();
                        println!("IK (analytic) '{}' -> frame '{tip}'", robot.name);
                        println!("  branches: {}", branches.len());
                        let qs: Vec<String> = best.iter().map(|v| format!("{v:.6}")).collect();
                        println!("  q (seed-nearest): [{}]", qs.join(", "));
                        println!("  FK residual     : {residual:.6e}");
                    }
                }
            } else {
                let res = ik(m, f, &target_se3, &seed, &IkOpts::default());
                println!("IK '{}' -> frame '{}'", robot.name, tip);
                println!("  success : {}", res.success);
                println!("  iters   : {} (restarts {})", res.iters, res.restarts_used);
                println!("  residual: {:.6e}", res.residual);
                let qs: Vec<String> = res.q.iter().map(|v| format!("{v:.6}")).collect();
                println!("  q       : [{}]", qs.join(", "));
            }
        }
        Cmd::Analyze {
            urdf,
            joints,
            frame,
            json,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                joints.len() == m.ndof,
                "expected {} joint value(s), got {}",
                m.ndof,
                joints.len()
            );
            anyhow::ensure!(
                joints.iter().all(|x| x.is_finite()),
                "joints contains a non-finite value (NaN/Inf)"
            );
            let f = resolve_frame(m, &frame)?;
            let (_, jac) = jacobian(m, &joints, f, JacFrame::World);
            let rep = Jacobian(jac).analyze(&SingularityParams::default());
            let tip = m.frame_name(f);
            if json {
                let nullspace: Vec<Vec<f64>> = (0..rep.nullspace_basis.ncols())
                    .map(|c| rep.nullspace_basis.column(c).iter().copied().collect())
                    .collect();
                let v = serde_json::json!({
                    "robot": robot.name,
                    "frame": tip,
                    "q": joints,
                    "manipulability": rep.manipulability,
                    // `null` = infinite (JSON has no inf), mirroring the text face.
                    "condition_number": if rep.condition_number.is_finite() {
                        serde_json::json!(rep.condition_number)
                    } else {
                        serde_json::Value::Null
                    },
                    "sigma_min": rep.sigma_min,
                    "sigma": rep.sigma,
                    "kind": kind_str(rep.kind),
                    "offending_joints": rep.offending_joints,
                    "escape_direction": rep.escape_direction.iter().copied().collect::<Vec<f64>>(),
                    "nullspace_basis": nullspace,
                });
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            println!(
                "ANALYZE '{}' -> frame '{}'  (q = {:?})",
                robot.name, tip, joints
            );
            println!("  manipulability  : {:.6e}", rep.manipulability);
            if rep.condition_number.is_finite() {
                println!("  condition_number: {:.6e}", rep.condition_number);
            } else {
                println!("  condition_number: inf");
            }
            println!("  sigma_min       : {:.6e}", rep.sigma_min);
            println!(
                "  sigma (3 small) : [{:.6e}, {:.6e}, {:.6e}]",
                rep.sigma[0], rep.sigma[1], rep.sigma[2]
            );
            println!("  kind            : {:?}", rep.kind);
            println!("  offending_joints: {:?}", rep.offending_joints);
            let esc: Vec<String> = rep
                .escape_direction
                .iter()
                .map(|v| format!("{v:.6}"))
                .collect();
            println!("  escape_direction: [{}]", esc.join(", "));
            println!(
                "  nullspace       : {}x{}",
                rep.nullspace_basis.nrows(),
                rep.nullspace_basis.ncols()
            );
            for c in 0..rep.nullspace_basis.ncols() {
                let col: Vec<String> = rep
                    .nullspace_basis
                    .column(c)
                    .iter()
                    .map(|v| format!("{v:.6}"))
                    .collect();
                println!("    [{c}] [{}]", col.join(", "));
            }
        }
        Cmd::Move {
            urdf,
            goal,
            target,
            via,
            start,
            dt,
            frame,
            time_optimal,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            let start = start.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(
                start.len() == m.ndof,
                "--start needs {} value(s) (one per joint), got {}",
                m.ndof,
                start.len()
            );
            anyhow::ensure!(
                dt.is_finite() && dt > 0.0,
                "--dt must be a positive finite number of seconds, got {dt}"
            );
            anyhow::ensure!(
                goal.is_some() ^ target.is_some(),
                "pass exactly one of --goal / --target"
            );
            let limits = MotionLimits::from_model(m, &MotionLimitsConfig::default())?;
            anyhow::ensure!(
                start.iter().all(|x| x.is_finite()),
                "start contains a non-finite value"
            );
            let (traj, kind) = if let Some(goal) = goal {
                anyhow::ensure!(
                    via.is_none(),
                    "--via applies to Cartesian --target (MOVE_C), not joint-space --goal"
                );
                anyhow::ensure!(
                    goal.len() == m.ndof,
                    "--goal needs {} value(s) (one per joint), got {}",
                    m.ndof,
                    goal.len()
                );
                anyhow::ensure!(
                    goal.iter().all(|x| x.is_finite()),
                    "goal contains a non-finite value"
                );
                if time_optimal {
                    // Fine internal knot grid; --dt only paces the printed table.
                    let traj = retime_time_optimal(&[start.clone(), goal], &limits, 1e-3)?;
                    (traj, "MOVE_J (time-optimal)")
                } else {
                    (move_j(m, &start, &goal, &limits)?, "MOVE_J")
                }
            } else {
                anyhow::ensure!(
                    !time_optimal,
                    "--time-optimal supports only joint-space --goal, not Cartesian --target"
                );
                let t = target.unwrap();
                anyhow::ensure!(
                    t.len() == 12 && t.iter().all(|x| x.is_finite()),
                    "--target needs 12 finite values (9 row-major R then tx,ty,tz); got {} value(s){}",
                    t.len(),
                    if t.iter().all(|x| x.is_finite()) {
                        ""
                    } else {
                        ", including a non-finite (NaN/Inf)"
                    }
                );
                let rot = Matrix3::new(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]);
                let trans = Vector3::new(t[9], t[10], t[11]);
                let goal_se3 = Se3::from_parts(
                    trans,
                    rotation_from_matrix(&rot).map_err(|e| anyhow::anyhow!("--target: {e}"))?,
                );
                let f = resolve_frame(m, &frame)?;
                let opts = CartesianMoveOpts::defaults(limits.clone());
                if let Some(v) = via {
                    anyhow::ensure!(
                        v.len() == 3 && v.iter().all(|x| x.is_finite()),
                        "--via needs 3 finite values (tx,ty,tz in m), got {} value(s)",
                        v.len()
                    );
                    let via_pt = Vector3::new(v[0], v[1], v[2]);
                    (move_c(m, f, &start, &via_pt, &goal_se3, &opts)?, "MOVE_C")
                } else {
                    (move_l(m, f, &start, &goal_se3, &opts)?, "MOVE_L")
                }
            };
            println!(
                "{kind} '{}'  duration {:.4}s  ({} dof, completed={})",
                robot.name,
                traj.duration(),
                m.ndof,
                traj.completed
            );
            let mut t = 0.0;
            let dur = traj.duration();
            let mut viol = false;
            loop {
                let s = traj.sample(t);
                let qstr: Vec<String> = s.q.iter().map(|v| format!("{v:.4}")).collect();
                let qdmax = s.qd.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
                let qddmax = s.qdd.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
                for (i, &v) in s.qd.iter().enumerate() {
                    if v.abs() > limits.vmax[i] * 1.001 {
                        viol = true;
                    }
                }
                println!(
                    "  {t:7.3}  [{}]   |qd|<={qdmax:6.3} |qdd|<={qddmax:6.3}",
                    qstr.join(", ")
                );
                if t >= dur {
                    break;
                }
                t = (t + dt).min(dur);
            }
            println!("  within-limits: {}", if viol { "FAIL" } else { "PASS" });
        }
        Cmd::Dyn {
            urdf,
            joints,
            vel,
            accel,
            gravity,
            mass_matrix,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                m.has_inertia,
                "model '{}' has no <inertial> data; dynamics needs mass/inertia on every link",
                robot.name
            );
            anyhow::ensure!(
                joints.len() == m.ndof,
                "expected {} joint value(s), got {}",
                m.ndof,
                joints.len()
            );
            let qd = vel.unwrap_or_else(|| vec![0.0; m.ndof]);
            let qdd = accel.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(
                qd.len() == m.ndof && qdd.len() == m.ndof,
                "--vel/--accel must have {} values",
                m.ndof
            );
            anyhow::ensure!(
                joints.iter().chain(&qd).chain(&qdd).all(|x| x.is_finite()),
                "joints/vel/accel contains a non-finite value"
            );
            let g = grav_vec(&gravity)?;
            let tau = dynamics::rnea(m, &joints, &qd, &qdd, &g)?;
            let gq = dynamics::rnea(m, &joints, &vec![0.0; m.ndof], &vec![0.0; m.ndof], &g)?;
            println!(
                "DYN '{}'  (g=[{:.3},{:.3},{:.3}])",
                robot.name, g.x, g.y, g.z
            );
            let f = |v: &[f64]| {
                v.iter()
                    .map(|x| format!("{x:8.4}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            println!("  tau               = [{}]   (N·m / N)", f(tau.as_slice()));
            println!("  gravity-only g(q) = [{}]", f(gq.as_slice()));
            if mass_matrix {
                let mm = dynamics::crba(m, &joints)?;
                println!("  M(q) =");
                for r in 0..mm.nrows() {
                    let row: Vec<String> = (0..mm.ncols())
                        .map(|c| format!("{:8.4}", mm[(r, c)]))
                        .collect();
                    println!("    [{}]", row.join(", "));
                }
            }
        }
        Cmd::Sim {
            urdf,
            start,
            torque,
            gravity,
            damping,
            duration,
            dt,
            print_dt,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                m.has_inertia,
                "model '{}' has no <inertial> data; sim needs mass/inertia",
                robot.name
            );
            anyhow::ensure!(
                dt.is_finite() && dt > 0.0 && duration.is_finite() && duration > 0.0,
                "--dt and --duration must be positive finite numbers"
            );
            anyhow::ensure!(
                print_dt.is_finite() && print_dt > 0.0,
                "--print_dt must be a positive finite number"
            );
            anyhow::ensure!(damping.is_finite(), "--damping must be finite");
            let q0 = start.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(q0.len() == m.ndof, "--start needs {} values", m.ndof);
            anyhow::ensure!(
                q0.iter().all(|x| x.is_finite()),
                "--start contains a non-finite value"
            );
            let model = Arc::new(m.clone());
            let mut sim = Simulator::new(model)?;
            sim.set_gravity(grav_vec(&gravity)?);
            sim.set_damping(&vec![damping; m.ndof])?;
            // Keep the integrator's substepping (default h_max=1e-3) and qd clamp on:
            // step(dt) subdivides a coarse --dt, so it stays stable instead of
            // diverging into a spurious NotSpd abort.
            if let Some(tau) = torque {
                anyhow::ensure!(tau.len() == m.ndof, "--torque needs {} values", m.ndof);
                sim.set_torque(&tau)?;
            }
            sim.reset_to(&q0, &vec![0.0; m.ndof])?;
            let e0 = sim.total_energy();
            println!(
                "SIM '{}'  (dt={dt}, damping={damping}, g={:?})",
                robot.name,
                grav_vec(&gravity)?.as_slice()
            );
            println!("    t      q                              |qd|max     E_total");
            let mut next_print = 0.0;
            let mut t = 0.0;
            let mut settled = false;
            loop {
                if t >= next_print - 1e-12 {
                    let qstr = sim
                        .q()
                        .iter()
                        .map(|x| format!("{x:6.3}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let qdmax = sim.qd().iter().fold(0.0f64, |a, &x| a.max(x.abs()));
                    println!(
                        "  {t:6.3}  [{qstr}]   {qdmax:7.3}   {:10.5}",
                        sim.total_energy()
                    );
                    if qdmax < 1e-3 && damping > 0.0 && t > 0.1 {
                        settled = true;
                    }
                    next_print += print_dt;
                }
                if t >= duration {
                    break;
                }
                sim.step(dt)?;
                t += dt;
            }
            let drift = (sim.total_energy() - e0).abs() / e0.abs().max(1e-6);
            println!("  energy drift: {:.3e} ({:.4}%)", drift, drift * 100.0);
            if settled {
                println!("  settled (|qd|max < 1e-3)");
            }
        }
        Cmd::Run {
            urdf,
            goal,
            start,
            kp,
            kd,
            dt,
            ticks,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                m.has_inertia,
                "model '{}' has no <inertial>; control needs dynamics",
                robot.name
            );
            anyhow::ensure!(
                goal.len() == m.ndof,
                "--goal needs {} value(s) (one per joint), got {}",
                m.ndof,
                goal.len()
            );
            let start = start.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(
                start.len() == m.ndof,
                "--start needs {} value(s) (one per joint), got {}",
                m.ndof,
                start.len()
            );
            anyhow::ensure!(
                goal.iter().chain(&start).all(|x| x.is_finite()),
                "goal/start must be finite"
            );
            anyhow::ensure!(
                dt.is_finite() && dt > 0.0,
                "--dt must be a positive finite number of seconds, got {dt}"
            );
            anyhow::ensure!(
                kp.is_finite() && kd.is_finite(),
                "--kp and --kd must be finite"
            );
            let model = Arc::new(m.clone());
            let mut backend = PhysicsSimBackend::new(model.clone())?;
            backend.set_state(&start, &vec![0.0; m.ndof])?;
            let mut loopy = ControlLoop::new(backend, model, dt)?.with_gains(Gains::torque(kp, kd));
            let mut sp = HoldSetpoint::new(goal.clone());
            loopy.run_to(&mut sp, ticks)?;
            let q = loopy.backend().joint_positions();
            let err = q
                .iter()
                .zip(&goal)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            println!(
                "RUN '{}'  ticks={ticks} dt={dt} kp={kp} kd={kd}",
                robot.name
            );
            println!("  goal : [{}]", fmt_vec(&goal));
            println!("  final: [{}]", fmt_vec(&q));
            println!(
                "  ||q - goal|| = {err:.3e}  ->  {}",
                if err < 1e-2 { "PASS" } else { "FAIL" }
            );
        }
        Cmd::Teleop { urdf, ticks, dt } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(dt.is_finite() && dt > 0.0, "--dt must be > 0");
            let n = m.ndof;
            let model = Arc::new(m.clone());
            let follower = SimBackend::new(n);
            let leader = Box::new(SimBackend::new(n));
            let mut src = LeaderFollowerSource::new(leader, JointMap::identity(n));
            let mut loopy = ControlLoop::new(follower, model, dt)?;
            let mut worst = 0.0f64;
            for k in 0..ticks {
                let t = k as f64 * dt;
                // gentle leader sweep, starting from zero (no initial jump)
                let lead: Vec<f64> = (0..n)
                    .map(|i| 0.3 * (0.5 * t * (1.0 + 0.2 * i as f64)).sin())
                    .collect();
                src.leader_mut().command_joint_positions(&lead)?;
                loopy.step(&mut src, None)?;
                let fq = loopy.backend().joint_positions();
                let e = fq
                    .iter()
                    .zip(&lead)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                worst = worst.max(e);
            }
            println!(
                "TELEOP '{}'  {n} dof, {ticks} ticks (leader→follower)",
                robot.name
            );
            println!(
                "  max |follower - leader| = {worst:.3e}  ->  {}",
                if worst < 5e-2 { "PASS" } else { "FAIL" }
            );
        }
        Cmd::Record {
            urdf,
            out,
            goal,
            start,
            ticks,
            fps,
            task,
            format,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(m.has_inertia, "model '{}' has no <inertial>", robot.name);
            anyhow::ensure!(goal.len() == m.ndof, "--goal needs {} values", m.ndof);
            anyhow::ensure!(fps > 0, "--fps must be > 0");
            let start = start.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(start.len() == m.ndof, "--start needs {} values", m.ndof);
            anyhow::ensure!(
                goal.iter().chain(&start).all(|x| x.is_finite()),
                "goal/start must be finite"
            );
            let model = Arc::new(m.clone());
            let mut backend = PhysicsSimBackend::new(model.clone())?;
            backend.set_state(&start, &vec![0.0; m.ndof])?;
            let dt = 1.0 / fps as f64;
            let mut loopy = ControlLoop::new(backend, model, dt)?;
            let mut sp = HoldSetpoint::new(goal.clone());
            let frames = loopy.run_record(&mut sp, ticks)?;
            let root = match format {
                DatasetFormat::V3 => {
                    let mut w = DatasetWriter::create(&out, dataset_spec_v3(m, fps))?;
                    for f in &frames {
                        w.add_frame_at(
                            &[
                                ("observation.state", f.measured.as_slice()),
                                ("action", f.command.as_slice()),
                            ],
                            f.t,
                        )?;
                    }
                    w.save_episode(&task)?;
                    w.finalize()?
                }
                DatasetFormat::V21 => {
                    let mut rec = Recorder::create(&out, DatasetSpec::from_model(m, fps))?;
                    rec.start_episode(&task)?;
                    for f in &frames {
                        rec.append_control_frame(f)?;
                    }
                    rec.finalize_episode()?;
                    rec.close()?
                }
            };
            println!("RECORD '{}'  ->  {}", robot.name, root.display());
            println!("  episode 0: {ticks} frames @ {fps} fps, task = '{task}'");
            match format {
                DatasetFormat::V3 => {
                    println!("  data/chunk-000/file-000.parquet  (LeRobotDataset v3.0 — native)")
                }
                DatasetFormat::V21 => println!(
                    "  data/chunk-000/episode_000000.parquet  (LeRobotDataset v2.1 — legacy)"
                ),
            }
        }
        Cmd::Replay {
            urdf,
            dataset,
            episode,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            // Auto-detect the on-disk layout: v3.0 (native) vs legacy v2.1.
            let info_path = dataset.join("meta/info.json");
            let info: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&info_path).map_err(|e| {
                    anyhow::anyhow!(
                        "not a LeRobotDataset: cannot read {}: {e}",
                        info_path.display()
                    )
                })?)?;
            let version = info["codebase_version"].as_str().unwrap_or("");
            let (ep, fps, label) = if version.starts_with("v3") {
                let rd = DatasetReaderV3::open(&dataset)?;
                let e = rd.read_episode(episode)?;
                let feat = |name: &str| -> anyhow::Result<Vec<Vec<f64>>> {
                    let rows = e
                        .features
                        .get(name)
                        .ok_or_else(|| anyhow::anyhow!("dataset has no '{name}' feature"))?;
                    Ok(rows
                        .iter()
                        .map(|r| r.iter().map(|&x| f64::from(x)).collect())
                        .collect())
                };
                let ep = Episode {
                    index: episode as u64,
                    states: feat("observation.state")?,
                    actions: feat("action")?,
                    timestamps: e.timestamps.clone(),
                };
                (ep, rd.fps(), "v3.0")
            } else {
                let rd = DatasetReader::open(&dataset)?;
                (rd.read_episode(episode)?, rd.fps, "v2.1")
            };
            anyhow::ensure!(!ep.is_empty(), "episode {episode} is empty");
            let ndof = ep.actions[0].len();
            anyhow::ensure!(
                ndof == m.ndof,
                "dataset ndof {} != robot ndof {}",
                ndof,
                m.ndof
            );
            let mut b = SimBackend::new(m.ndof);
            println!(
                "REPLAY '{}'  episode {episode}: {} frames @ {fps} fps  ({label})",
                robot.name,
                ep.len(),
            );
            for i in 0..ep.len() {
                replay_frame(&mut b, &ep, i)?;
                if i < 3 || i + 1 == ep.len() {
                    println!(
                        "  [{i:4}] t={:.3}  action=[{}]",
                        ep.timestamps[i],
                        fmt_vec(&b.joint_positions())
                    );
                }
            }
            let last = ep.len() - 1;
            let err = b
                .joint_positions()
                .iter()
                .zip(&ep.actions[last])
                .map(|(a, c)| (a - c).abs())
                .fold(0.0, f64::max);
            println!(
                "  round-trip |q - action_last| = {err:.3e}  ->  {}",
                if err < 1e-6 { "PASS" } else { "FAIL" }
            );
        }
        Cmd::Collide {
            urdf,
            joints,
            ground,
            margin,
            contacts,
            json,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                joints.len() == m.ndof,
                "expected {} joint value(s), got {}",
                m.ndof,
                joints.len()
            );
            anyhow::ensure!(
                joints.iter().all(|x| x.is_finite()),
                "joints contains a non-finite value"
            );
            let model = Arc::new(m.clone());
            anyhow::ensure!(margin.is_finite(), "--margin must be finite");
            let mut scene = WorldScene::new();
            if let Some(z) = ground {
                anyhow::ensure!(z.is_finite(), "--ground must be finite");
                scene = scene.with_ground(z);
            }
            let cm = CollisionModel::new(model, scene, margin);
            let rep = cm.query(&joints)?;
            if json {
                let self_pairs: Vec<[&str; 2]> = rep
                    .self_pairs
                    .iter()
                    .map(|(a, b)| [m.frame_name(*a), m.frame_name(*b)])
                    .collect();
                let world_hits: Vec<&str> =
                    rep.world_hits.iter().map(|f| m.frame_name(*f)).collect();
                let mut v = serde_json::json!({
                    "robot": robot.name,
                    "q": joints,
                    "num_colliders": cm.num_colliders(),
                    "uncovered_frames": cm.uncovered_frames(),
                    "collision": rep.has_collision(),
                    "self_pairs": self_pairs,
                    "world_hits": world_hits,
                });
                if contacts {
                    let cs = cm.contacts(&joints)?;
                    v["contacts"] = serde_json::Value::Array(
                        cs.iter()
                            .map(|(a, b, c)| {
                                serde_json::json!({
                                    "frame_a": m.frame_name(*a),
                                    "frame_b": m.frame_name(*b),
                                    "depth": c.depth,
                                    "normal": [c.normal.x, c.normal.y, c.normal.z],
                                    "witness": [c.witness.x, c.witness.y, c.witness.z],
                                })
                            })
                            .collect(),
                    );
                }
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            println!(
                "COLLIDE '{}'  ({} colliders)",
                robot.name,
                cm.num_colliders()
            );
            let uncovered = cm.uncovered_frames();
            if uncovered > 0 {
                println!(
                    "  ⚠ {uncovered} frame(s) have NO collider (mesh/none) — collisions there are NOT detected"
                );
            }
            println!("  collision: {}", rep.has_collision());
            for (a, b) in &rep.self_pairs {
                println!("  self : {} <-> {}", m.frame_name(*a), m.frame_name(*b));
            }
            for f in &rep.world_hits {
                println!("  world: {}", m.frame_name(*f));
            }
            if contacts {
                let cs = cm.contacts(&joints)?;
                if cs.is_empty() {
                    println!("  contacts: (none)");
                } else {
                    println!("  contacts ({}):", cs.len());
                    for (a, b, c) in &cs {
                        println!(
                            "    {} <-> {}  depth={:.5}  normal=[{:.4}, {:.4}, {:.4}]  witness=[{:.4}, {:.4}, {:.4}]",
                            m.frame_name(*a),
                            m.frame_name(*b),
                            c.depth,
                            c.normal.x,
                            c.normal.y,
                            c.normal.z,
                            c.witness.x,
                            c.witness.y,
                            c.witness.z
                        );
                    }
                }
            }
        }
        Cmd::Plan {
            urdf,
            goal,
            target,
            start,
            ground,
            obstacle,
            seed,
            frame,
            optimal,
            iters,
            prm,
            samples,
            k,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            anyhow::ensure!(
                goal.is_some() ^ target.is_some(),
                "pass exactly one of --goal / --target"
            );
            anyhow::ensure!(!(optimal && prm), "pass at most one of --optimal / --prm");
            let start = start.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(start.len() == m.ndof, "--start needs {} values", m.ndof);
            anyhow::ensure!(
                start.iter().all(|x| x.is_finite()),
                "--start contains a non-finite value"
            );
            let model = Arc::new(m.clone());
            let scene = world_scene(ground, &obstacle)?;
            let cfg = PlannerConfig {
                seed,
                ..PlannerConfig::default()
            };
            let planner = Planner::new(model, scene, cfg);
            let path = if let Some(goal) = goal {
                anyhow::ensure!(goal.len() == m.ndof, "--goal needs {} values", m.ndof);
                anyhow::ensure!(
                    goal.iter().all(|x| x.is_finite()),
                    "--goal contains a non-finite value"
                );
                if optimal {
                    anyhow::ensure!(iters > 0, "--iters must be > 0");
                    planner.plan_optimal(&start, &goal, iters)?
                } else if prm {
                    anyhow::ensure!(samples > 0, "--samples must be > 0");
                    anyhow::ensure!(k > 0, "--k must be > 0");
                    planner.plan_prm(&start, &goal, samples, k)?
                } else {
                    planner.plan(&start, &goal)?
                }
            } else {
                anyhow::ensure!(
                    !optimal && !prm,
                    "--optimal/--prm support only joint-space --goal, not Cartesian --target"
                );
                let t = target.unwrap();
                let goal_se3 = target_to_se3(&t)?;
                let f = resolve_frame(m, &frame)?;
                planner.plan_to_pose(&start, &goal_se3, f, &start)?
            };
            let free = planner.verify_path(&path);
            println!("PLAN '{}'  seed={seed}", robot.name);
            println!(
                "  planner     : {}",
                if optimal {
                    format!("RRT* (optimal, iters={iters})")
                } else if prm {
                    format!("PRM (samples={samples}, k={k})")
                } else {
                    "RRT-Connect".to_string()
                }
            );
            println!("  waypoints   : {}", path.len());
            println!("  path length : {:.4} rad", path_length(&path));
            if planner.uncovered_frames() > 0 {
                println!(
                    "  ⚠ {} frame(s) have NO collider (mesh/none) — not collision-checked",
                    planner.uncovered_frames()
                );
            }
            println!(
                "  collision-free (re-verified): {}",
                if free { "PASS" } else { "FAIL" }
            );
        }
        Cmd::Calibrate {
            urdf,
            frame,
            observations,
            self_test,
            offset,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            let f = resolve_frame(m, &frame)?;
            anyhow::ensure!(
                observations.is_some() ^ self_test,
                "pass exactly one of --observations <file.json> / --self-test"
            );
            let (obs, truth) = if self_test {
                let truth = match offset {
                    Some(o) => {
                        anyhow::ensure!(o.len() == m.ndof, "--offset needs {} values", m.ndof);
                        anyhow::ensure!(
                            o.iter().all(|x| x.is_finite()),
                            "--offset contains a non-finite value"
                        );
                        o
                    }
                    None => default_offset(m.ndof),
                };
                (synth_observations(m, f, &truth), Some(truth))
            } else {
                anyhow::ensure!(
                    offset.is_none(),
                    "--offset only applies to --self-test (it is the synthesized true offset)"
                );
                let path = observations.unwrap();
                (load_observations(&path, m.ndof)?, None)
            };
            let res = calibrate_joint_offsets(m, f, &obs, CalibOptions::default())?;
            println!("CALIBRATE '{}' -> frame '{}'", robot.name, m.frame_name(f));
            println!("  observations: {}", obs.len());
            println!("  offsets     : [{}]", fmt6(&res.offsets));
            println!("  rms_residual: {:.6e}", res.rms_residual);
            println!("  iters       : {}", res.iters);
            println!("  converged   : {}", res.converged);
            if let Some(truth) = truth {
                let err = res
                    .offsets
                    .iter()
                    .zip(&truth)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                println!("  true offset : [{}]", fmt6(&truth));
                println!(
                    "  max|recovered - true| = {err:.3e}  ->  {}",
                    if err < 1e-6 { "PASS" } else { "FAIL" }
                );
            }
        }
        Cmd::Reach {
            urdf,
            target,
            ground,
            obstacle,
            frame,
            json,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            let pose = target_to_se3(&target)?;
            let f = resolve_frame(m, &frame)?;
            let model = Arc::new(m.clone());
            let scene = world_scene(ground, &obstacle)?;
            let rc = ReachChecker::new(
                model,
                scene,
                ReachConfig {
                    frame: Some(f),
                    ..ReachConfig::default()
                },
            );
            let v = rc.status(&pose);
            if json {
                let status = match v.status {
                    ReachStatus::Reachable => "reachable",
                    ReachStatus::Blocked => "blocked",
                    ReachStatus::Unreachable => "unreachable",
                };
                let out = serde_json::json!({
                    "robot": robot.name,
                    "frame": m.frame_name(f),
                    "status": status,
                    "residual": v.residual,
                    "q": v.q,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            let label = match v.status {
                ReachStatus::Reachable => "REACHABLE",
                ReachStatus::Blocked => "BLOCKED (collision)",
                ReachStatus::Unreachable => "UNREACHABLE (out of workspace)",
            };
            println!("REACH '{}' -> frame '{}'", robot.name, m.frame_name(f));
            println!("  status   : {label}");
            println!("  residual : {:.3e}", v.residual);
            if let Some(q) = v.q {
                println!("  config   : [{}]", fmt_vec(&q));
            }
        }
        Cmd::Report {
            urdf,
            goal,
            start,
            samples,
            frame,
            ground,
            obstacle,
            clearance,
            strict,
            json,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let m = &robot.model;
            let f = resolve_frame(m, &frame)?;
            anyhow::ensure!(
                samples >= 2,
                "--samples must be >= 2 (both endpoints of every segment), got {samples}"
            );
            let start = start.unwrap_or_else(|| vec![0.0; m.ndof]);
            anyhow::ensure!(
                start.len() == m.ndof,
                "--start needs {} value(s) (one per joint), got {}",
                m.ndof,
                start.len()
            );
            anyhow::ensure!(
                start.iter().all(|x| x.is_finite()),
                "--start contains a non-finite value"
            );
            let goal: Vec<Vec<f64>> = goal
                .iter()
                .enumerate()
                .map(|(k, s)| {
                    s.split(',')
                        .map(|t| t.trim().parse::<f64>())
                        .collect::<Result<Vec<f64>, _>>()
                        .map_err(|e| anyhow::anyhow!("--goal [{k}]: {e}"))
                })
                .collect::<anyhow::Result<_>>()?;
            for (k, g) in goal.iter().enumerate() {
                anyhow::ensure!(
                    g.len() == m.ndof && g.iter().all(|x| x.is_finite()),
                    "--goal [{k}] needs {} finite values",
                    m.ndof
                );
            }
            let limits = MotionLimits::from_model(m, &MotionLimitsConfig::default())?;
            // plan the legs back-to-back, exactly like `move --goal` per segment
            let mut segments = Vec::with_capacity(goal.len());
            let mut from = start;
            for g in goal {
                segments.push(move_j(m, &from, &g, &limits)?);
                from = g;
            }
            let seg_durations: Vec<f64> = segments.iter().map(|t| t.duration()).collect();
            let rep = report::report_segments(m, f, &segments, samples, &limits)?;
            // LINT: engine linter (T001–T007) + collision lint (T008/T009)
            // over the same sampled rows the metrics fold.
            anyhow::ensure!(
                clearance.is_finite() && clearance >= 0.0,
                "--clearance must be finite and >= 0 (meters), got {clearance}"
            );
            let scene = world_scene(ground, &obstacle)?;
            let model = Arc::new(m.clone());
            let rows = report::sample_segments(&segments, samples);
            let lint = report::lint_rows(&model, f, &rows, &limits, &scene, clearance)?;
            if json {
                let mut v = report::to_json(m, &rep, &seg_durations);
                v["robot"] = serde_json::json!(robot.name);
                v["frame"] = serde_json::json!(m.frame_name(f));
                v["lint"] = report::lint_to_json(&lint);
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                println!(
                    "REPORT '{}' -> frame '{}'  (MOVE_J, {} segment(s))",
                    robot.name,
                    m.frame_name(f),
                    segments.len()
                );
                report::print_table(m, &rep, &seg_durations);
                report::print_lint(&lint);
            }
            let lint_errors = lint
                .iter()
                .filter(|x| x.severity == LintSeverity::Error)
                .count();
            if strict && lint_errors > 0 {
                anyhow::bail!(
                    "--strict: the lint reported {lint_errors} error-severity finding(s) \
                     (see the lint section above)"
                );
            }
        }
        Cmd::Mjcf {
            urdf,
            out,
            ground,
            actuators,
            kp,
            kv,
            hull_meshes,
            timestep,
        } => {
            let robot = caliper::model::Robot::from_urdf(&urdf)?;
            let opt = MjcfOptions {
                timestep,
                ground_plane: ground,
                actuation: if actuators {
                    Actuation::PositionServo { kp, kv }
                } else {
                    Actuation::TorqueDirect
                },
                export_hull_meshes: hull_meshes,
                ..Default::default()
            };
            let doc = mjcf_from_model(&robot.model, &opt)?;
            match &out {
                Some(path) => std::fs::write(path, &doc.xml)
                    .map_err(|e| anyhow::anyhow!("failed to write `{}`: {e}", path.display()))?,
                None => print!("{}", doc.xml),
            }
            // Summary on stderr so stdout stays pure XML (pipeable).
            let skipped = if doc.skipped_hull_colliders > 0 {
                format!(
                    "{} hull collider(s) SKIPPED (re-run with --hull-meshes to export them)",
                    doc.skipped_hull_colliders
                )
            } else {
                "0 skipped".to_string()
            };
            let dest = out
                .as_ref()
                .map(|p| format!(" -> {}", p.display()))
                .unwrap_or_default();
            eprintln!(
                "mjcf '{}': {} bodies, {} joints, {} geoms, {}{}",
                robot.name, doc.body_count, doc.joint_count, doc.geom_count, skipped, dest
            );
        }
        Cmd::Graph { action } => match action {
            GraphCmd::Run { urdf, graph, out } => {
                let robot = caliper::model::Robot::from_urdf(&urdf)?;
                let doc = load_graph(&graph)?;
                let res = match caliper::graph::run(&doc, &robot) {
                    Ok(res) => res,
                    Err(e) => {
                        print_graph_error(&e);
                        std::process::exit(1);
                    }
                };
                let name = doc.metadata.name.as_deref().unwrap_or(&robot.name);
                println!("GRAPH RUN '{}'  ({} node(s))", name, doc.nodes.len());
                println!("  diagnostics: ok");
                match &res.terminal_clip {
                    Some(clip) => {
                        let dur = clip.times.last().copied().unwrap_or(0.0)
                            - clip.times.first().copied().unwrap_or(0.0);
                        println!("  terminal clip: {} sample(s), {:.4}s", clip.len(), dur);
                    }
                    None => println!("  terminal clip: (none)"),
                }
                if res.scopes.is_empty() {
                    println!("  scopes: (none)");
                } else {
                    println!("  scopes:");
                    for s in &res.scopes {
                        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                        for &v in &s.y {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                        if s.y.is_empty() {
                            lo = 0.0;
                            hi = 0.0;
                        }
                        println!(
                            "    {} / {}: {} point(s)  min={:.5} max={:.5}",
                            s.node_id,
                            s.signal,
                            s.y.len(),
                            lo,
                            hi
                        );
                    }
                }
                if let Some(path) = out {
                    match &res.terminal_clip {
                        Some(clip) => {
                            let json = serde_json::to_string_pretty(clip)?;
                            std::fs::write(&path, json)?;
                            println!("  wrote terminal clip -> {}", path.display());
                        }
                        None => {
                            anyhow::bail!("--out given but the graph produced no terminal clip")
                        }
                    }
                }
            }
            GraphCmd::Validate { urdf, graph } => {
                let robot = caliper::model::Robot::from_urdf(&urdf)?;
                let doc = load_graph(&graph)?;
                let diag = caliper::graph::validate(&doc, &robot.model);
                let name = doc.metadata.name.as_deref().unwrap_or(&robot.name);
                println!("GRAPH VALIDATE '{}'  ({} node(s))", name, doc.nodes.len());
                if diag.is_ok() {
                    println!("  status: ok");
                    println!("  topo order: [{}]", diag.topo_order.join(", "));
                } else {
                    print_diagnostics(&diag, false);
                    std::process::exit(1);
                }
            }
        },
        Cmd::Doctor {
            urdf,
            repair,
            out,
            density,
            json,
        } => {
            anyhow::ensure!(
                repair || out.is_none(),
                "--out only applies together with --repair"
            );
            let report = caliper_doctor::diagnose(&urdf)?;
            if !repair {
                if json {
                    println!("{}", report.to_json());
                } else {
                    print!("{}", report.render_text());
                }
            } else {
                anyhow::ensure!(
                    density.is_finite() && density > 0.0,
                    "--density must be finite and > 0 kg/m^3, got {density}"
                );
                let opts = caliper_doctor::RepairOpts {
                    density,
                    ..caliper_doctor::RepairOpts::all()
                };
                let outcome = caliper_doctor::repair(&urdf, &opts)?;
                let out_path = out.unwrap_or_else(|| repaired_out_path(&urdf));
                std::fs::write(&out_path, &outcome.repaired_urdf).map_err(|e| {
                    anyhow::anyhow!("failed to write `{}`: {e}", out_path.display())
                })?;
                // The engine emits a copy PLAN for deduped meshes; performing
                // the copies is the face's job.
                for c in &outcome.mesh_copies {
                    std::fs::copy(&c.from, &c.to).map_err(|e| {
                        anyhow::anyhow!(
                            "mesh copy `{}` -> `{}` failed: {e}",
                            c.from.display(),
                            c.to.display()
                        )
                    })?;
                }
                let after = caliper_doctor::diagnose(&out_path)?;
                if json {
                    let v = serde_json::json!({
                        "report": report,
                        "repair": {
                            "out": out_path,
                            "applied": outcome.applied,
                            "skipped": outcome.skipped,
                            "mesh_copies": outcome.mesh_copies,
                        },
                        "report_after": after,
                    });
                    println!("{}", serde_json::to_string_pretty(&v)?);
                } else {
                    print!("{}", report.render_text());
                    println!("\nREPAIR -> {}", out_path.display());
                    for a in &outcome.applied {
                        println!("  applied [{}] {}: {}", a.code, a.target, a.detail);
                    }
                    for s in &outcome.skipped {
                        println!("  skipped [{}] {}: {}", s.code, s.target, s.detail);
                    }
                    for c in &outcome.mesh_copies {
                        println!("  copied  {} -> {}", c.from.display(), c.to.display());
                    }
                    println!("\nafter repair:");
                    print!("{}", after.render_text());
                }
            }
        }
        Cmd::Policy { action } => match action {
            PolicyCmd::Check { dir, json } => {
                let mut c = caliper_policy::checkpoint::open(&dir)?;
                let home = std::env::home_dir();
                let data = caliper_policy::data::find(&c, None, home.as_deref());
                c.fps = c.fps.or(data.map(|d| d.fps));
                if json {
                    println!("{}", serde_json::to_string_pretty(&policy::check_json(&c))?);
                } else {
                    print!("{}", policy::check_text(&c));
                }
            }
        },
        Cmd::Data { action } => match action {
            DataCmd::Doctor { root, json } => {
                let report =
                    caliper_dataset::analyze(&root, caliper_dataset::AnalyzeOptions::default())?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    print!("{}", report.render_text());
                }
            }
            DataCmd::Delete { root, episodes } => {
                let before = DatasetReaderV3::open(&root)?.total_episodes();
                caliper_dataset::edit::delete_episodes(&root, &episodes)?;
                let after = DatasetReaderV3::open(&root)?.total_episodes();
                println!(
                    "DELETE '{}': removed {} episode(s) {:?} -> {} remain",
                    root.display(),
                    before - after,
                    episodes,
                    after
                );
            }
            DataCmd::Split {
                root,
                episode,
                frame,
            } => {
                caliper_dataset::edit::split_episode(&root, episode, frame)?;
                let total = DatasetReaderV3::open(&root)?.total_episodes();
                println!(
                    "SPLIT '{}': episode {episode} at frame {frame} -> episodes {episode} + {} \
                     ({total} total)",
                    root.display(),
                    episode + 1
                );
            }
            DataCmd::Merge {
                root,
                first,
                second,
            } => {
                caliper_dataset::edit::merge_episodes(&root, first, second)?;
                let total = DatasetReaderV3::open(&root)?.total_episodes();
                println!(
                    "MERGE '{}': episodes {first} + {second} -> episode {first} ({total} total)",
                    root.display()
                );
            }
            DataCmd::Tag {
                root,
                episode,
                add,
                remove,
                clear,
            } => {
                let editing = !add.is_empty() || !remove.is_empty() || clear;
                let mut tags = caliper_dataset::edit::read_tags(&root)?;
                if editing {
                    let ep = episode.ok_or_else(|| {
                        anyhow::anyhow!("--add / --remove / --clear need --episode <index>")
                    })? as u64;
                    let total = DatasetReaderV3::open(&root)?.total_episodes();
                    anyhow::ensure!(
                        (ep as usize) < total,
                        "episode {ep} out of range ({total} episode(s))"
                    );
                    let list = tags.entry(ep).or_default();
                    if clear {
                        list.clear();
                    }
                    list.retain(|t| !remove.contains(t));
                    for t in add {
                        anyhow::ensure!(!t.is_empty(), "a tag must be non-empty");
                        if !list.contains(&t) {
                            list.push(t);
                        }
                    }
                    if list.is_empty() {
                        tags.remove(&ep);
                    }
                    caliper_dataset::edit::write_tags(&root, &tags)?;
                }
                // Both paths end on the same table — edit, then show the result.
                if tags.is_empty() {
                    println!("TAGS '{}': (none)", root.display());
                } else {
                    println!(
                        "TAGS '{}' ({} episode(s) tagged):",
                        root.display(),
                        tags.len()
                    );
                    for (ep, list) in &tags {
                        println!("  ep {ep}: {}", list.join(", "));
                    }
                }
            }
        },
    }
    Ok(())
}

/// Default output path for `doctor --repair`: `<stem>.repaired.urdf` next to
/// the input, so relative mesh references keep resolving.
fn repaired_out_path(input: &std::path::Path) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("robot");
    input.with_file_name(format!("{stem}.repaired.urdf"))
}

/// Read + deserialize a `.caliper-graph.json` document.
fn load_graph(path: &std::path::Path) -> anyhow::Result<caliper::graph::GraphDoc> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("failed to read graph `{}`: {e}", path.display()))?;
    let doc: caliper::graph::GraphDoc = serde_json::from_str(&text)
        .map_err(|e| anyhow::anyhow!("failed to parse graph `{}`: {e}", path.display()))?;
    Ok(doc)
}

/// Print structured validation diagnostics (node/edge errors, cycle, topo order).
fn print_diagnostics(diag: &caliper::graph::Diagnostics, to_stderr: bool) {
    macro_rules! out {
        ($($a:tt)*) => { if to_stderr { eprintln!($($a)*) } else { println!($($a)*) } };
    }
    out!("  status: INVALID");
    for e in &diag.node_errors {
        out!("  node `{}`: {}", e.node_id, e.message);
    }
    for e in &diag.edge_errors {
        out!("  edge [{}]: {}", e.edge_index, e.message);
    }
    if !diag.cycle.is_empty() {
        out!("  cycle: [{}]", diag.cycle.join(", "));
    }
    if !diag.topo_order.is_empty() {
        out!("  topo order: [{}]", diag.topo_order.join(", "));
    }
}

/// Print a `GraphError` (node failure or validation diagnostics) entirely to stderr.
fn print_graph_error(e: &caliper::graph::GraphError) {
    match e {
        caliper::graph::GraphError::Node { node_id, message } => {
            eprintln!("graph error: node `{node_id}` failed: {message}");
        }
        caliper::graph::GraphError::Validation { diagnostics } => {
            eprintln!("graph error: validation failed");
            print_diagnostics(diagnostics, true);
        }
    }
}

/// Build a `WorldScene` from optional `--ground` + a 6-number `--obstacle`.
fn world_scene(ground: Option<f64>, obstacle: &Option<Vec<f64>>) -> anyhow::Result<WorldScene> {
    let mut scene = WorldScene::new();
    if let Some(z) = ground {
        anyhow::ensure!(z.is_finite(), "--ground must be finite");
        scene = scene.with_ground(z);
    }
    if let Some(b) = obstacle {
        anyhow::ensure!(
            b.len() == 6 && b.iter().all(|x| x.is_finite()),
            "--obstacle needs 6 finite values cx,cy,cz,hx,hy,hz"
        );
        scene = scene.add_box([b[0], b[1], b[2]], [b[3], b[4], b[5]]);
    }
    Ok(scene)
}

/// Parse 12 numbers (9 row-major rotation, then tx,ty,tz) into an `Se3`.
fn target_to_se3(t: &[f64]) -> anyhow::Result<Se3> {
    anyhow::ensure!(
        t.len() == 12 && t.iter().all(|x| x.is_finite()),
        "--target needs 12 finite values (9 row-major R then tx,ty,tz); got {} value(s){}",
        t.len(),
        if t.iter().all(|x| x.is_finite()) {
            ""
        } else {
            ", including a non-finite (NaN/Inf)"
        }
    );
    let rot = Matrix3::new(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]);
    let trans = Vector3::new(t[9], t[10], t[11]);
    Ok(Se3::from_parts(
        trans,
        rotation_from_matrix(&rot).map_err(|e| anyhow::anyhow!("--target: {e}"))?,
    ))
}

/// Lowercase kind tag for `analyze --json` (same spelling as the Python face).
fn kind_str(k: SingularityKind) -> &'static str {
    match k {
        SingularityKind::None => "none",
        SingularityKind::Wrist => "wrist",
        SingularityKind::Elbow => "elbow",
        SingularityKind::Boundary => "boundary",
    }
}

fn fmt_vec(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.4}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Format a vector at 6 decimals (calibration offsets are small).
fn fmt6(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// A small deterministic canned offset of length `n`, used when `--self-test` is run
/// without an explicit `--offset`. Magnitudes stay small so FK stays well-conditioned.
fn default_offset(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * 0.05 * (1.0 + 0.4 * i as f64)
        })
        .collect()
}

/// Synthesize calibration observations `Tₖ = FK(qₖ + truth)` for deterministic random
/// configs, mirroring the crate's own self-test so `--self-test` demonstrates exact
/// offset recovery headlessly. Deterministic splitmix64 PRNG (repo style, no `rand`).
fn synth_observations(
    model: &caliper::model::Model,
    frame: usize,
    truth: &[f64],
) -> Vec<(Vec<f64>, Se3)> {
    let mut state: u64 = 0xCA11_BACE_D1FF_0001;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..16)
        .map(|_| {
            let q: Vec<f64> = (0..model.ndof)
                .map(|_| {
                    let u = (next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                    -1.0 + 2.0 * u
                })
                .collect();
            let phi: Vec<f64> = q.iter().zip(truth).map(|(a, b)| a + b).collect();
            let t = fk_frame(model, &phi, frame);
            (q, t)
        })
        .collect()
}

/// Load + validate calibration observations from a JSON file (schema documented on the
/// `calibrate` subcommand). Each `pose` may be 16 column-major numbers or a 4x4 nested
/// row-major homogeneous matrix.
fn load_observations(path: &std::path::Path, ndof: usize) -> anyhow::Result<Vec<(Vec<f64>, Se3)>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("failed to read observations `{}`: {e}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| anyhow::anyhow!("failed to parse observations `{}`: {e}", path.display()))?;
    let arr = v
        .get("observations")
        .and_then(|x| x.as_array())
        .ok_or_else(|| anyhow::anyhow!("observations JSON must have an `observations` array"))?;
    anyhow::ensure!(!arr.is_empty(), "observations array is empty");
    let mut out = Vec::with_capacity(arr.len());
    for (i, o) in arr.iter().enumerate() {
        let q = o
            .get("q")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow::anyhow!("observation {i}: missing `q` array"))?;
        let q: Vec<f64> = q
            .iter()
            .map(|n| {
                n.as_f64()
                    .ok_or_else(|| anyhow::anyhow!("observation {i}: `q` has a non-number"))
            })
            .collect::<anyhow::Result<_>>()?;
        anyhow::ensure!(
            q.len() == ndof,
            "observation {i}: q has {} value(s), expected ndof = {ndof}",
            q.len()
        );
        anyhow::ensure!(
            q.iter().all(|x| x.is_finite()),
            "observation {i}: q contains a non-finite value"
        );
        let pose = o
            .get("pose")
            .ok_or_else(|| anyhow::anyhow!("observation {i}: missing `pose`"))?;
        let se3 = parse_pose(pose).map_err(|e| anyhow::anyhow!("observation {i}: {e}"))?;
        out.push((q, se3));
    }
    Ok(out)
}

/// Parse a 4x4 homogeneous transform from JSON: either 16 column-major numbers or a
/// 4x4 nested (row-major) array. The rotation block is re-projected onto SO(3).
fn parse_pose(v: &serde_json::Value) -> anyhow::Result<Se3> {
    let arr = v.as_array().ok_or_else(|| {
        anyhow::anyhow!("`pose` must be an array (16 column-major numbers or a 4x4 nested matrix)")
    })?;
    let h: Matrix4<f64> = if arr.len() == 16 {
        let mut m = [0.0_f64; 16];
        for (k, e) in arr.iter().enumerate() {
            m[k] = e
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("`pose` has a non-number element"))?;
        }
        Matrix4::from_column_slice(&m)
    } else if arr.len() == 4 {
        let mut m = Matrix4::zeros();
        for (r, row) in arr.iter().enumerate() {
            let row = row
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("`pose` 4x4: row {r} is not an array"))?;
            anyhow::ensure!(row.len() == 4, "`pose` 4x4: row {r} needs 4 numbers");
            for (c, e) in row.iter().enumerate() {
                m[(r, c)] = e
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("`pose` 4x4: row {r} has a non-number"))?;
            }
        }
        m
    } else {
        anyhow::bail!("`pose` must be 16 column-major numbers or a 4x4 nested array");
    };
    anyhow::ensure!(
        h.iter().all(|x| x.is_finite()),
        "`pose` contains a non-finite value"
    );
    let rot = h.fixed_view::<3, 3>(0, 0).into_owned();
    let trans = Vector3::new(h[(0, 3)], h[(1, 3)], h[(2, 3)]);
    let q = rotation_from_matrix(&rot).map_err(|e| anyhow::anyhow!("`pose`: {e}"))?;
    Ok(Se3::from_parts(trans, q))
}
