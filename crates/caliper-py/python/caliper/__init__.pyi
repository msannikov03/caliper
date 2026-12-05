"""Type stubs for the Caliper Python bindings (PEP 561).

Hand-written to mirror `crates/caliper-py/src/lib.rs` exactly — every
`#[pyclass]`, `#[pymethods]` and `#[pyfunction]` with its real Python
signature and return type. Do not add methods that are not in `lib.rs`.

Conventions carried over from the Rust side:
  * FK poses are returned as 4x4 ROW-MAJOR homogeneous matrices.
  * EVERY pose-accepting method (`ik()` / `analytic_ik()` / `move_l()` /
    `move_c()` / `Planner.plan_to_pose()` / `ReachChecker.status()` /
    `reachable()` / `calibrate_joint_offsets()`) takes the SAME `_Pose`:
    a 4x4 COLUMN-MAJOR nested matrix (`pose[col][row]`) or its flat
    16-element column-major equivalent. Raises `ValueError` if the
    homogeneous row is not [0, 0, 0, 1] in that layout (e.g. row-major
    `fk()` output passed back in) or the rotation block is non-finite,
    rank-deficient or a reflection.
  * `Planner.plan_to_pose()` additionally grandfathers the LEGACY flat
    12-element row-major form (9 row-major R, then tx, ty, tz).
  * Frame arguments take a frame NAME; `Planner.plan_to_pose()` and
    `ReachChecker` also still accept a raw frame index (back-compat).
"""

import os
from typing import Any, Callable, Optional, Sequence, Union

__version__: str

# A joint-space / flat float vector accepted at the FFI boundary (any sequence).
_Vec = Sequence[float]
# A gravity 3-vector, or a box (center, half-extents) spec.
_Vec3 = Sequence[float]
# World-scene axis-aligned boxes: (center, half_extents) pairs.
_Boxes = Sequence[tuple[_Vec3, _Vec3]]
# A Cartesian pose: 4x4 COLUMN-MAJOR nested (`pose[col][row]`) or flat-16
# column-major — the ONE convention shared by every pose-accepting method.
_Pose = Union[Sequence[Sequence[float]], Sequence[float]]
# A frame argument: a NAME (unified), or a raw index where back-compat allows.
_Frame = Union[str, int]

def version() -> str:
    """Engine version string."""
    ...

def run_graph(robot: "Robot", graph_json: str) -> dict[str, Any]:
    """Execute a Caliper compute graph against `robot`.

    Returns a dict with `terminal_clip` ({times, qs, qds} or None),
    `scopes` (list of {node_id, signal, t, y}), and `diagnostics`.
    """
    ...

def validate_graph(robot: "Robot", graph_json: str) -> dict[str, Any]:
    """Validate a compute graph against `robot` without executing it.

    Returns the diagnostics dict ({ok, topo_order, cycle, node_errors,
    edge_errors}).
    """
    ...

def log6(m: Sequence[Sequence[float]]) -> list[float]:
    """SE(3) log map of a 4x4 ROW-MAJOR homogeneous transform → twist `[v; w]`."""
    ...

def exp6(twist: _Vec) -> list[list[float]]:
    """SE(3) exp map of a length-6 screw `[v; w]` → 4x4 ROW-MAJOR transform."""
    ...

def calibrate_joint_offsets(
    robot: "Robot",
    observations: Sequence[tuple[_Vec, _Pose]],
    frame: Optional[str] = ...,
    max_iters: int = ...,
    lambda_: float = ...,  # Tikhonov regularizer; `**{"lambda": x}` also accepted
    tol_step: float = ...,
    tol_residual: float = ...,
) -> dict[str, Any]:
    """Estimate per-joint zero offsets so that `FK(q_k + delta) ~= T_k`.

    `observations` is a list of `(q, pose)` pairs; `pose` is a 4x4
    COLUMN-MAJOR homogeneous matrix (`pose[col][row]`, or flat-16). Returns
    `{offsets, rms_residual, iters, converged}`.
    """
    ...

# A contact material: a preset name ("rigid"|"rubber"|"foam"|"steel"|"wood",
# case-insensitive) or a custom dict {"solref": (timeconst, dampratio),
# "solimp": (dmin, dmax, width), "friction": (slide, torsion, roll)}.
_Material = Union[str, dict[str, Sequence[float]]]
# A free-floating prop, in the `*.caliper-task.json` prop spelling:
# {"name": str, "kind": "box"|"sphere"|"cylinder", "halfExtents": _Vec3 (box),
#  "radius": float (sphere/cylinder), "length": float (cylinder, FULL length),
#  "pos": _Vec3, "quat": Sequence[float] (w-first, optional),
#  "mass": float (kg, default 0.1), "rgba": Sequence[float] (optional),
#  "material": _Material (optional, overrides the document material)}.
_Prop = dict[str, Any]

def model_to_mjcf(
    robot: "Robot",
    ground: Optional[float] = ...,
    extra_xml: Optional[str] = ...,
    timestep: float = ...,
    joint_damping: float = ...,
    material: Optional[_Material] = ...,
    actuators: bool = ...,
    kp: float = ...,
    kv: float = ...,
    props: Optional[Sequence[_Prop]] = ...,
    hull_meshes: bool = ...,
) -> str:
    """Generate a minimal MuJoCo MJCF document (XML string) from the robot.

    Pure string generation — does not link or require MuJoCo. `ground` adds
    an infinite ground plane at that world height; `extra_xml` is injected
    verbatim inside `<worldbody>` (after the ground plane, before the robot
    bodies) — the hook for `<camera>`/`<geom>`/`<light>` elements. Convex-hull
    (mesh) colliders are skipped by default, with a `UserWarning` naming the
    count; `hull_meshes=True` exports each as an inline-vertex `<mesh>` asset
    plus a mesh geom (the CLI's `mjcf --hull-meshes`).

    `material` stamps a contact material (solref/solimp/friction attributes)
    on every emitted geom — a preset name or a custom dict (see `_Material`);
    `None` emits no contact attributes (plain MuJoCo defaults). With
    `actuators=True` the document carries one `<position>` servo per joint
    (`kp`/`kv` gains) instead of the default torque-direct layout, mirroring
    the CLI's `mjcf --actuators`.

    `props` adds free-floating primitive bodies — the objects a manipulation
    task moves (see `_Prop`). Each becomes a `<freejoint>` body with an
    explicit COM inertial computed from its mass and shape, emitted AFTER the
    robot bodies, so the robot keeps the qpos/qvel PREFIX and every prop adds
    7 qpos / 6 qvel behind it. Prop dicts are validated by the same rulebook a
    `*.caliper-task.json` scene gets: unknown keys, unknown kinds, missing
    dimensions and impossible values all raise `ValueError`. `extra_xml` still
    composes (it lands before the robot bodies, props after).
    """
    ...

def dataset_delete_episodes(root: str, episodes: Sequence[int]) -> None:
    """Delete episodes from a LeRobotDataset v3.0 at `root` (offline edit).

    Survivors are renumbered densely (episode/global indices, task remap
    dropping now-unused tasks, stats recomputed, tags remapped); the rewrite
    swaps in atomically, so the result is always lerobot-loadable. Refuses to
    delete every episode.
    """
    ...

def dataset_split_episode(root: str, episode: int, frame: int) -> None:
    """Split one episode into two at local `frame` (0 < frame < length).

    Both halves keep the task and tags; the second half's timestamps restart
    at 0 (per-episode-relative, as v3.0 stores them).
    """
    ...

def dataset_merge_episodes(root: str, first: int, second: int) -> None:
    """Merge two ADJACENT episodes (`second == first + 1`) into one.

    Tasks are unioned (each frame keeps its own task_index); the second
    episode's timestamps continue 1/fps after the first's.
    """
    ...

def dataset_read_tags(root: str) -> dict[int, list[str]]:
    """Read the caliper tags sidecar (`meta/caliper_tags.json`) → episode → tags.

    Missing sidecar = `{}`. The file is a caliper extension lerobot ignores.
    """
    ...

def dataset_write_tags(root: str, tags: dict[int, list[str]]) -> None:
    """Write the caliper tags sidecar (episodes with empty tag lists omitted)."""
    ...

def doctor(
    path: str,
    repair: bool = ...,
    out: Optional[str] = ...,
    density: float = ...,
) -> dict[str, Any]:
    """Diagnose (and optionally repair) a URDF / xacro robot description.

    Runs the asset doctor (stable codes A001-A014: missing/implausible
    inertials, unresolvable meshes, duplicate mesh basenames, missing
    colliders, unusable limits, bad axes, mimic defects, xacro leftovers).
    Returns `{findings, errors, warnings, infos, clean, repair}`; each
    finding is `{code, severity ("error"|"warning"|"info"), message,
    fix_hint, auto_fixable}`. Findings are data — `ValueError` only when the
    file cannot even be inspected.

    With `repair=True`, applies every mechanical repair (computed inertials
    at `density` kg/m^3, normalized axes, deduped mesh basenames,
    conservative limits) and writes a repaired COPY to `out` (default
    `<input>.repaired.urdf` next to the input); the input file is never
    modified. `repair` in the result is then `{out, applied, skipped,
    mesh_copies}` (else None); the findings always describe the ORIGINAL
    file — re-run `doctor(out)` to verify the copy.
    """
    ...

def data_doctor(root: str) -> dict[str, Any]:
    """Pre-training diagnostics over a LeRobotDataset v3.0 at `root`.

    Runs the dataset doctor (stable codes D001-D015: variance collapse,
    stale stats, saturated/echo/tiny/contradictory actions, coverage holes,
    corridor data, length/timestamp anomalies, frozen tails, dead cameras,
    duplicate episodes). Returns `{root, total_episodes, total_frames, fps,
    features, findings, clean}`; each finding is `{code, severity
    ("error"|"warning"|"info"), feature, episode, dof, message, fix_hint}`
    and `features` maps every float32 vector feature to its recomputed
    `{dim, mean, std, min, max, bin_occupancy}`. Deterministic; a healthy
    dataset reports zero findings. `ValueError` only when the dataset
    itself cannot be read.
    """
    ...

def lint_path(
    robot: "Robot",
    times: _Vec,
    q: Sequence[_Vec],
    qd: Sequence[_Vec],
    qdd: Sequence[_Vec],
    limits: Optional["MotionLimits"] = ...,
    frame: Optional[str] = ...,
) -> list[dict[str, Any]]:
    """Lint a sampled trajectory against the robot's limits.

    Typed findings T001-T007 (position/velocity/acceleration violations,
    near-limit dwell, wrap-around detours, jerk spikes, singular corridors).
    `times`/`q`/`qd`/`qdd` are parallel per-sample rows, exactly what
    `Trajectory.sample_uniform(dt)` returns; `limits` defaults to the
    model's own MotionLimits. Returns finding dicts `{code, severity
    ("error"|"warning"), message, fix_hint, joint, time, value}` errors
    first; `[]` means the trajectory lints clean.
    """
    ...

# --- Pure-Python interop exporters, re-exported from `caliper/interop.py` —
# --- NOT from `lib.rs` (the "mirror lib.rs exactly" rule covers Rust only).

def export_lerobot_calibration(
    offsets: Sequence[float],
    motor_names: Sequence[str],
    path: Optional[Union[str, os.PathLike[str]]] = ...,
    *,
    resolution: int = ...,
    bus: str = ...,
) -> dict[str, dict[str, int]]:
    """caliper-calib joint offsets → lerobot's per-robot-id calibration JSON.

    Returns `{motor_name: {id, drive_mode, homing_offset, range_min,
    range_max}}` (lerobot `MotorCalibration` fields, all ints); also written
    to `path` as indent-4 JSON when given.
    """
    ...

def export_robomimic_hdf5(
    dataset_root: Union[str, os.PathLike[str]],
    out_path: Union[str, os.PathLike[str]],
) -> dict[str, Any]:
    """Caliper-recorded LeRobotDataset v2.1 root → robomimic HDF5.

    Writes `data/demo_N/{obs/...,actions,rewards,dones}` + `total`/`env_args`
    attrs. Needs `h5py` (not a caliper dependency). Returns
    `{out_path, demos, total}`.
    """
    ...

class Robot:
    """A robot model loaded from URDF."""

    @staticmethod
    def from_urdf(path: str) -> "Robot":
        """Load a robot from a URDF file."""
        ...

    @property
    def name(self) -> str: ...
    @property
    def ndof(self) -> int: ...
    @property
    def joint_names(self) -> list[str]: ...
    @property
    def joint_limits(self) -> list[Optional[tuple[float, float]]]:
        """Per-joint `(lo, hi)`; `None` for an unbounded (continuous) joint."""
        ...
    @property
    def has_inertia(self) -> bool:
        """True iff every MOVING link carried `<inertial>` (dynamics available);
        fixed links without one are massless frames (tool0) and do not count."""
        ...

    def tip_frame(self) -> str:
        """Name of the default tip frame (the last-registered link frame)."""
        ...

    def frame_names(self) -> list[str]:
        """Names of every queryable link frame, in registration order."""
        ...

    def fk(self, q: _Vec, frame: Optional[str] = ...) -> list[list[float]]:
        """Forward kinematics → 4x4 ROW-MAJOR homogeneous matrix."""
        ...

    def center_of_mass(self, q: _Vec) -> list[float]:
        """Mass-weighted world center of mass `[x, y, z]` at `q` (m); fixed base excluded."""
        ...

    @property
    def total_mass(self) -> float:
        """Total mass of the movable mechanism (kg); fixed base excluded."""
        ...

    def jacobian(
        self,
        q: _Vec,
        frame: Optional[str] = ...,
        reference: Optional[str] = ...,
    ) -> list[list[float]]:
        """Geometric Jacobian (6xN, rows `[v; w]`). `reference` = "world"|"body"."""
        ...

    def ik(
        self,
        target: _Pose,
        seed: _Vec,
        frame: Optional[str] = ...,
    ) -> dict[str, Any]:
        """Numeric IK against a 4x4 COLUMN-MAJOR target (nested or flat-16).

        Returns `{success, q, residual, iters, restarts_used}`.
        """
        ...

    def analytic_ik(
        self,
        target: _Pose,
        seed: Optional[_Vec] = ...,
        frame: Optional[str] = ...,
    ) -> Optional[list[list[float]]]:
        """Closed-form IK for a spherical-wrist 6R arm.

        `None` when the model is not a recognised spherical-wrist 6R; otherwise
        the list of branch configs (seed-nearest first), or `[]` when
        recognised-but-unreachable.
        """
        ...

    def analyze(self, q: _Vec, frame: Optional[str] = ...) -> dict[str, Any]:
        """Singularity analysis at `q` (World frame).

        Dict with manipulability, condition_number, sigma_min, kind
        ("none"|"wrist"|"elbow"|"boundary"), offending_joints,
        nullspace_basis, escape_direction, sigma.
        """
        ...

    def manipulability(self, q: _Vec, frame: Optional[str] = ...) -> float:
        """Yoshikawa manipulability at `q` (World frame)."""
        ...

    def ellipsoid(
        self, q: _Vec, frame: Optional[str] = ...
    ) -> tuple[list[list[float]], list[float]]:
        """Translational manipulability ellipsoid → (axes 3x3, radii)."""
        ...

    def move_j(
        self,
        q_start: _Vec,
        q_goal: _Vec,
        limits: Optional["MotionLimits"] = ...,
    ) -> "Trajectory":
        """Rest-to-rest jerk-limited time-synchronized joint move."""
        ...

    def move_l(
        self,
        q_start: _Vec,
        target: _Pose,
        frame: Optional[str] = ...,
        limits: Optional["MotionLimits"] = ...,
    ) -> "Trajectory":
        """Cartesian straight line (MOVE_L) to a 4x4 COLUMN-MAJOR target
        (nested or flat-16)."""
        ...

    def move_c(
        self,
        q_start: _Vec,
        via: _Vec,
        target: _Pose,
        frame: Optional[str] = ...,
        limits: Optional["MotionLimits"] = ...,
    ) -> "Trajectory":
        """Cartesian circular arc (MOVE_C) THROUGH `via` ([x, y, z], meters)
        to a 4x4 COLUMN-MAJOR end pose (nested or flat-16); the short sweep
        passes the via en route to the end."""
        ...

    def retime_time_optimal(
        self,
        waypoints: Sequence[_Vec],
        vmax: Optional[_Vec] = ...,
        amax: Optional[_Vec] = ...,
        dt: float = ...,
    ) -> "Trajectory":
        """Time-optimal (acceleration-limited, corner-stop bang-bang TOPP)
        retiming of a waypoint path (each row length = ndof).

        `vmax`/`amax` are per-joint bounds (pass both or neither; default =
        model limits). Jerk is NOT limited — `jerk_limit` reports inf.
        """
        ...

    def resolved_rate(
        self, q: _Vec, v: _Vec, frame: Optional[str] = ...
    ) -> list[float]:
        """Joint velocities realizing the desired end-effector spatial velocity
        `v` (length-6 `[v; w]`, world-aligned) at `q`, via the
        manipulability-gated damped pseudo-inverse."""
        ...

    def nullspace_step(
        self, q: _Vec, v: _Vec, z: _Vec, frame: Optional[str] = ...
    ) -> list[float]:
        """Resolved-rate with a null-space secondary objective:
        `qd = J+ v + (I - J+ J) z`. Only the component of `z` (length ndof)
        inside ker(J) is applied, leaving the end-effector velocity unchanged."""
        ...

    def rnea(
        self,
        q: _Vec,
        qd: _Vec,
        qdd: _Vec,
        gravity: Optional[_Vec3] = ...,
    ) -> list[float]:
        """Inverse dynamics (RNEA): tau = ID(q, qd, qdd)."""
        ...

    def crba(self, q: _Vec) -> list[list[float]]:
        """Joint-space mass matrix M(q) (CRBA), ndof x ndof, row-major."""
        ...

    def forward_dynamics(
        self,
        q: _Vec,
        qd: _Vec,
        tau: _Vec,
        gravity: Optional[_Vec3] = ...,
    ) -> list[float]:
        """Forward dynamics: qdd = M(q)^-1 (tau - C qd - g)."""
        ...

    def gravity_torque(
        self, q: _Vec, gravity: Optional[_Vec3] = ...
    ) -> list[float]:
        """Gravity torque only: g(q)."""
        ...

    def __repr__(self) -> str: ...

class Trajectory:
    """A planned trajectory you can sample."""

    @property
    def duration(self) -> float: ...
    @property
    def ndof(self) -> int: ...
    @property
    def completed(self) -> bool: ...
    @property
    def reached(self) -> float: ...
    @property
    def vel_limit(self) -> list[float]: ...
    @property
    def accel_limit(self) -> list[float]: ...
    @property
    def jerk_limit(self) -> list[float]: ...

    def sample(
        self, t: float
    ) -> tuple[list[float], list[float], list[float]]:
        """(q, qd, qdd) at time t (clamped to [0, duration])."""
        ...

    def q_at(self, t: float) -> list[float]: ...

    def sample_uniform(
        self, dt: float
    ) -> tuple[list[float], list[list[float]], list[list[float]], list[list[float]]]:
        """(times, q, qd, qdd) sampled uniformly at `dt`."""
        ...

    def __repr__(self) -> str: ...

class MotionLimits:
    """Per-joint motion limits (vel/accel/jerk)."""

    def __init__(self, vel: _Vec, accel: _Vec, jerk: _Vec) -> None: ...

    @staticmethod
    def from_robot(
        robot: "Robot",
        accel_ratio: float = ...,
        jerk_ratio: float = ...,
        vel_scale: float = ...,
        default_vel: float = ...,
    ) -> "MotionLimits": ...

    @property
    def vel(self) -> list[float]: ...
    @property
    def accel(self) -> list[float]: ...
    @property
    def jerk(self) -> list[float]: ...

class Simulator:
    """A torque-driven gravity simulator (fixed-base, no contact)."""

    def __init__(
        self,
        robot: "Robot",
        dt: float = ...,
        gravity: Optional[_Vec3] = ...,
        damping: float = ...,
        substeps: int = ...,
    ) -> None: ...

    def step(self) -> None: ...
    def step_n(self, n: int) -> None: ...

    @property
    def q(self) -> list[float]: ...
    @property
    def qd(self) -> list[float]: ...
    @property
    def time(self) -> float: ...
    @property
    def energy(self) -> float: ...

    def set_torque(self, tau: _Vec) -> None: ...
    def set_gravity(self, g: _Vec3) -> None: ...
    def set_damping(self, d: _Vec) -> None: ...
    def reset(
        self, q0: Optional[_Vec] = ..., qd0: Optional[_Vec] = ...
    ) -> None: ...

    def rollout(
        self, horizon: float, sample_dt: Optional[float] = ...
    ) -> tuple[list[float], list[list[float]], list[list[float]]]:
        """Bake a rollout: (times, q, qd) over `horizon`."""
        ...

    def __repr__(self) -> str: ...

class ControlLoop:
    """A deterministic computed-torque control loop over a physical sim backend."""

    def __init__(
        self,
        robot: "Robot",
        dt: float = ...,
        kp: float = ...,
        kd: float = ...,
        gravity: Optional[_Vec3] = ...,
        start: Optional[_Vec] = ...,
    ) -> None: ...

    def run_to(self, goal: _Vec, ticks: int) -> None:
        """Regulate to `goal` for `ticks` steps (no recording)."""
        ...

    def rollout_to(
        self, goal: _Vec, ticks: int
    ) -> tuple[list[float], list[list[float]], list[list[float]]]:
        """Regulate to `goal`, recording → (times, states, actions)."""
        ...

    def step_with_target(self, action: _Vec) -> list[float]:
        """Step one tick toward `action`; return post-step measured q."""
        ...

    def run_stream(
        self,
        goal: _Vec,
        ticks: int,
        callback: Callable[[dict[str, Any]], Optional[bool]],
        emit_every: int = ...,
    ) -> int:
        """Regulate to `goal`, calling `callback(frame)` on every
        `emit_every`-th tick with a dict {tick, t, measured, measured_qd,
        command, warn} — bit-identical to the `rollout_to` sequence.

        The callback returns False to cancel cooperatively (None / any other
        value continues). Returns the number of ticks actually executed.
        """
        ...

    def estop(self) -> None: ...

    @property
    def q(self) -> list[float]: ...
    @property
    def qd(self) -> list[float]: ...
    @property
    def time(self) -> float: ...
    @property
    def tick(self) -> int: ...
    @property
    def last_warn(self) -> bool:
        """True iff the most recent `step_with_target` saturated the command."""
        ...

    def __repr__(self) -> str: ...

class RecorderV21:
    """Writes a LeRobotDataset v2.1 episode to disk (legacy; the 0.2 series
    called it ``Recorder``).

    ``finalize_episode()`` writes the episode's parquet, then commits
    ``meta/``, so a process killed later still leaves a readable dataset. If
    the write fails (disk full, …) the episode stays open for a retry.
    ``append()`` raises ``ValueError`` on non-finite values or a timestamp that
    does not increase within the episode.

    Deprecated: constructing it emits a ``DeprecationWarning``, and it goes
    after the 0.3 series. Current lerobot (codebase v3.0) refuses v2.1
    datasets without a conversion; use :class:`Recorder` (the v3.0 writer).
    """

    def __init__(self, robot: "Robot", out: str, fps: int = ...) -> None: ...

    def start_episode(self, task: str) -> None: ...
    def append(self, state: _Vec, action: _Vec, t: float) -> None: ...
    def finalize_episode(self) -> None: ...
    def close(self) -> str:
        """Finalize the dataset (writes meta/) and return its path."""
        ...

class DatasetReader:
    """Reads a LeRobotDataset v2.1 from disk."""

    @staticmethod
    def open(path: str) -> "DatasetReader": ...

    @property
    def total_episodes(self) -> int: ...
    @property
    def ndof(self) -> int: ...
    @property
    def fps(self) -> int: ...

    def read_episode(
        self, episode: int
    ) -> tuple[list[list[float]], list[list[float]], list[float]]:
        """Read an episode → (states, actions, timestamps)."""
        ...

class RecorderV3:
    """Writes a LeRobotDataset v3.0 to disk (native lerobot >= 0.4 layout,
    loadable by ``LeRobotDataset`` directly — no converter).

    ``image_features`` declares camera streams as lerobot ``dtype: "image"``
    features: ``(name, height, width, channels)`` tuples, e.g.
    ``("observation.images.cam", 96, 96, 3)``. Their frames are passed to
    ``append(..., images=...)`` as PRE-ENCODED PNG bytes (encode Python-side
    with PIL/cv2); each frame is validated by decoding and the bytes are
    stored verbatim in the native lerobot image layout.

    ``video_features`` declares them as ``dtype: "video"`` instead:
    ``(name, height, width, channels, codec, pix_fmt)`` tuples, e.g.
    ``("observation.images.cam", 96, 96, 3, "av1", "yuv420p")``. Those frames
    never reach ``append()`` — the caller writes the mp4s (see
    ``caliper_learn.video.VideoRecorder``) and calls
    ``register_episode_video()`` per episode plus ``set_video_stats()`` before
    ``close()``.

    Crash-safe by default: every ``finalize_episode()`` commits that episode to
    disk (one data file per episode, ``meta/`` rewritten atomically), so a
    killed process loses only the open take. Each commit rewrites the episode
    table, so its cost grows with the episode count (fine for live takes,
    slow for thousands of generated ones): bulk generators pass
    ``commit_every_episode=False`` to get the packed layout, written at
    ``close()``. A folder whose ``meta/`` or ``data/``
    already holds files is refused (``ValueError``), and timestamps must
    strictly increase within an episode."""

    def __init__(
        self,
        robot: "Robot",
        out: str,
        fps: int = ...,
        image_features: Optional[Sequence[tuple[str, int, int, int]]] = ...,
        video_features: Optional[Sequence[tuple[str, int, int, int, str, str]]] = ...,
        commit_every_episode: bool = ...,
    ) -> None: ...

    def start_episode(self, task: str) -> None: ...
    def append(
        self,
        state: _Vec,
        action: _Vec,
        t: float,
        images: Optional[dict[str, bytes]] = ...,
    ) -> None:
        """Append one frame. Datasets declared with ``image_features`` must
        pass ``images``: every image feature name → that frame's PNG bytes."""
        ...

    def register_episode_video(
        self,
        key: str,
        chunk_index: int,
        file_index: int,
        from_timestamp: float,
        to_timestamp: float,
    ) -> None:
        """Declare where the OPEN episode's frames live in the mp4 layout of
        the ``dtype: "video"`` feature ``key`` — the four ``videos/{key}/...``
        columns of ``meta/episodes``. Call after that episode's mp4 is written
        and before ``finalize_episode()``."""
        ...

    def set_video_stats(
        self,
        key: str,
        *,
        min: Sequence[float],
        max: Sequence[float],
        mean: Sequence[float],
        std: Sequence[float],
        count: Sequence[int],
    ) -> None:
        """Whole-dataset per-channel pixel stats (lerobot's [0, 1] scale) for
        a ``dtype: "video"`` feature, with ``count = [total_frames]``.
        Required before ``close()``."""
        ...

    def finalize_episode(self) -> None: ...
    def close(self) -> str:
        """Finalize the dataset (writes meta/) and return its path."""
        ...

Recorder = RecorderV3
"""The LeRobotDataset v3.0 writer (:class:`RecorderV3`). Until 0.3.0 this name
was the v2.1 writer, now :class:`RecorderV21`."""

class DatasetReaderV3:
    """Reads a LeRobotDataset v3.0 from disk (Caliper-written or lerobot-written)."""

    @staticmethod
    def open(path: str) -> "DatasetReaderV3": ...

    @property
    def total_episodes(self) -> int: ...
    @property
    def ndof(self) -> int: ...
    @property
    def fps(self) -> int: ...
    @property
    def tasks(self) -> list[str]:
        """Task strings ordered by task_index."""
        ...

    def episode_tasks(self, episode: int) -> list[str]:
        """Task strings of one episode."""
        ...

    def read_episode(
        self, episode: int
    ) -> tuple[list[list[float]], list[list[float]], list[float]]:
        """Read an episode → (states, actions, timestamps)."""
        ...

    @property
    def image_features(self) -> list[str]:
        """Names of the dataset's ``dtype: "image"`` features (sorted);
        empty for image-less datasets."""
        ...

    def read_episode_images(self, episode: int) -> dict[str, list[bytes]]:
        """Read one episode's camera frames → each image feature name to a
        list of per-frame encoded image bytes (PNG for datasets written by
        Caliper or lerobot). Empty dict for image-less datasets."""
        ...

class CollisionModel:
    """Configuration-space collision checker (self + world)."""

    def __init__(
        self,
        robot: "Robot",
        ground: Optional[float] = ...,
        boxes: Optional[_Boxes] = ...,
        margin: float = ...,
    ) -> None: ...

    @property
    def num_colliders(self) -> int: ...
    @property
    def uncovered_frames(self) -> int: ...

    def query(self, q: _Vec) -> dict[str, Any]:
        """Query at `q` → dict(collision, self_pairs, world_hits, colliding_frames)."""
        ...

    def contacts(
        self, q: _Vec
    ) -> list[tuple[int, int, dict[str, Any]]]:
        """Penetration contacts (EPA) for every self-colliding link pair at `q`.

        Each item is `(frame_a, frame_b, {normal: [3], depth: float,
        witness: [3]})` with `frame_a < frame_b` (indices, as in `query()`'s
        `self_pairs`); translate A by `-depth * normal` to separate the pair.
        World geometry (ground/boxes) is not included — see `query()`.
        """
        ...

class SafetyMonitor:
    """The pure safety monitor: position clamp, velocity rate-limit, e-stop latch."""

    def __init__(self, robot: "Robot", q0: _Vec, dt: float = ...) -> None: ...

    def gate(self, desired: _Vec) -> tuple[list[float], dict[str, Any]]:
        """Sanitize a desired target → (safe_q, dict(clamped_position,
        limited_velocity, estopped, ok))."""
        ...

    def estop(self) -> None: ...
    def clear_estop(self, q: _Vec | None = None) -> None:
        """Unlatch. Pass the MEASURED pose ``q`` if the arm may have moved
        during the e-stop: the rate limiter is re-anchored there first
        (otherwise the next target is limited from the old pose and pulls the
        arm back)."""
        ...
    def reanchor(self, q: _Vec) -> None:
        """Move the rate limiter's anchor to the MEASURED pose ``q`` (after a
        release, or whenever the arm moved without this monitor)."""
        ...

    @property
    def is_estopped(self) -> bool: ...
    @property
    def warn_count(self) -> int: ...

class LeaderFollower:
    """Leader-follower teleop in pure sim: a follower control loop tracks a leader."""

    def __init__(self, robot: "Robot", dt: float = ...) -> None: ...

    def step(self, lead: _Vec) -> list[float]:
        """Move the leader to `lead`, step the follower once, return follower q."""
        ...

class Planner:
    """Collision-aware RRT-Connect motion planner."""

    def __init__(
        self,
        robot: "Robot",
        ground: Optional[float] = ...,
        boxes: Optional[_Boxes] = ...,
        seed: int = ...,
        step: float = ...,
        margin: float = ...,
    ) -> None: ...

    @property
    def uncovered_frames(self) -> int: ...

    def plan(self, start: _Vec, goal: _Vec) -> list[list[float]]:
        """Plan a collision-free waypoint path to a joint goal."""
        ...

    def plan_optimal(
        self, start: _Vec, goal: _Vec, iters: int
    ) -> list[list[float]]:
        """Plan an asymptotically-optimal (RRT*) smoothed joint-space path."""
        ...

    def plan_prm(
        self, start: _Vec, goal: _Vec, samples: int, k: int
    ) -> list[list[float]]:
        """Plan a collision-free, smoothed path with a PRM (Probabilistic
        RoadMap): `samples` free milestones, each wired to its `k` nearest
        free neighbours; shortest roadmap path, shortcut-smoothed.
        Deterministic for a given seed/samples/k."""
        ...

    def plan_to_pose(
        self, start: _Vec, target: _Pose, frame: Optional[_Frame] = ...
    ) -> list[list[float]]:
        """Plan to a Cartesian goal pose — a 4x4 COLUMN-MAJOR matrix (nested
        `target[col][row]` or flat-16, the same convention as `Robot.ik()`).

        The LEGACY flat 12-element row-major form (9 R then tx, ty, tz) is
        still accepted for back-compat. `frame` is a frame name (or a raw
        index, back-compat), defaulting to the tip.
        """
        ...

    def plan_trajectory(
        self, start: _Vec, goal: _Vec, dt: float = ...
    ) -> tuple[list[float], list[list[float]], list[list[float]]]:
        """Plan + retime → (times, q, qd)."""
        ...

    def verify(self, path: Sequence[Sequence[float]]) -> bool:
        """Independently re-verify a path is collision-free (finer resolution)."""
        ...

class ReachChecker:
    """Collision-aware reachability checker.

    `frame` is a frame name (or a raw index, back-compat); default = tip.
    """

    def __init__(
        self,
        robot: "Robot",
        ground: Optional[float] = ...,
        boxes: Optional[_Boxes] = ...,
        frame: Optional[_Frame] = ...,
        seeds: int = ...,
    ) -> None: ...

    def status(self, target: _Pose) -> dict[str, Any]:
        """Reachability of a Cartesian pose — a 4x4 COLUMN-MAJOR matrix
        (nested `target[col][row]` or flat-16, the same convention as
        `Robot.ik()`) →
        dict(status: "reachable"|"blocked"|"unreachable", residual, q)."""
        ...

    def reachable(self, target: _Pose) -> bool:
        """True iff the pose (same convention as `status()`) is reachable."""
        ...
