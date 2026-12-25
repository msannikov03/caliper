import { create } from "zustand";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
// The two dialogs the store opens itself. The save picker: a take cannot start
// without a dataset directory, and the recording state machine (root memory,
// take vs dataset lifetime) is all here — splitting the picker out would split
// that in two. The open picker: `openTask` takes an optional path, so the
// dialog is the argument's own default rather than a separate entry point.
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import type { UnlistenFn } from "@tauri-apps/api/event";
import { applyNodeChanges, applyEdgeChanges, addEdge } from "@xyflow/react";
import type { Connection, NodeChange, EdgeChange } from "@xyflow/react";
import type {
  CNode,
  CEdge,
  GraphScope,
  Diagnostics,
  GraphRunResult,
  NodeStatus,
} from "./graph/types";
import { diagnosticsOk } from "./graph/types";
import type { KindName } from "./graph/spec";
import { defaultParams, outPortType, inPortTypes, PORT_COLORS, NODE_SPECS } from "./graph/spec";
import { serializeGraph, parseGraph } from "./graph/serialize";
import { graphKey, graphProgramFor, type GraphProgram } from "./graph/program";
import { frameAt, hasContactEngine, withProp } from "./sim/props";
import type { PropKind, PropTrack, SimProp } from "./sim/props";
import { taskInfoFromDto, taskLiveStartFields } from "./sim/task";
import type { TaskInfo, TaskSpecDto } from "./sim/task";
import { armMode, endHwNow, hwArmPlans, hwOwnsPose, hwRunView, hwSlice, planDrive } from "./hw/hwSlice";
import { GRIPPER } from "./hw/tipDrag";
import type { HwSlice } from "./hw/hwSlice";
import { recSlice, type RecSlice } from "./rec/recSlice";
import { trialsSlice, type TrialsSlice } from "./trials/trialsSlice";
import { pilotSlice, type PilotSlice } from "./pilot/pilotSlice";
import {
  classifyLiveState,
  classifyPolicyEvent,
  liveEndedPatch,
  liveFlushFate,
  liveInfoFromStarted,
  livePolicyFromStarted,
  liveRecAfterStop,
  liveRecFromStarted,
  liveRecPatch,
  liveStatePatch,
  policyFormError,
  reconcileGripper,
} from "./sim/live";
import type {
  GripperInfo,
  GripperState,
  LiveEndedEvent,
  LiveInfo,
  LivePolicyEvent,
  LivePolicyInfo,
  LivePolicyStartedDto,
  LivePolicyStartReq,
  LiveRecInfo,
  LiveRecordFinishedDto,
  LiveRecordStartedDto,
  LiveRecordStoppedDto,
  LiveStartedDto,
  LiveStartReq,
  LiveStateEvent,
} from "./sim/live";
import {
  applyJog,
  applyTipVelocity,
  clampJoint,
  DRIVE_IDLE_MS,
  gamepadIntent,
  jogDelta,
  jogDirection,
  withSlot,
} from "./sim/input";
import type { GamepadIntent } from "./sim/input";
import type { DataDoctorReport, DoctorReport } from "./doctor/doctor";
import { detectVerdict } from "./verdicts/verdicts";
import type { Detected, LoadedVerdict } from "./verdicts/verdicts";

// ---- wire types: mirror the serde structs in src-tauri/src/lib.rs exactly ----

export type JointKind = "revolute" | "prismatic";

export interface FrameInfo {
  name: string;
  /** index into frames[] of the parent frame to draw a rod to, or -1 (root). */
  parent: number;
  /** movable joint whose chain this frame rides on, or -1 (root/world). */
  anchor: number;
  /** if this frame is a joint's primary output frame: that joint index, else -1. */
  jointIndex: number;
  /** "revolute" | "prismatic" for a primary joint frame, else null. */
  jointKind: JointKind | null;
  /** joint-local axis for a primary joint frame, else null. */
  axis: [number, number, number] | null;
}

export type VisualKind = "box" | "sphere" | "cylinder" | "capsule" | "mesh";

/** One render-only URDF `<visual>`, flattened (mirrors `VisualDto` in lib.rs).
 *  `kind` selects the populated size fields: box → halfExtents; sphere → radius;
 *  cylinder/capsule → radius+length (Z-aligned, URDF convention); mesh →
 *  meshPath (absolute, null = unresolvable) + meshScale + raw. */
export interface VisualInfo {
  /** index into frames[]; world pose = frames[frame] · origin. */
  frame: number;
  /** shape-local offset within the frame, column-major 4x4. */
  origin: number[];
  kind: VisualKind;
  halfExtents: [number, number, number] | null;
  radius: number | null;
  length: number | null;
  /** URDF material RGBA in [0,1], else null (renderer picks a neutral tone). */
  color: [number, number, number, number] | null;
  meshPath: string | null;
  meshScale: [number, number, number] | null;
  /** raw URDF filename attribute (diagnostics for unresolved meshes). */
  raw: string | null;
}

export interface RobotInfo {
  name: string;
  ndof: number;
  jointNames: string[];
  jointKinds: JointKind[]; // parallel to jointNames
  limits: ([number, number] | null)[]; // parallel to jointNames
  frames: FrameInfo[];
  tip: number; // index into frames
  hasInertia: boolean; // dynamics available (every link has <inertial>)
  /** render-only <visual> geometry; empty/absent → the UI draws the rod skeleton. */
  visuals?: VisualInfo[];
}

/** column-major 4x4 (THREE.Matrix4 element order), exactly what fromArray wants. */
export type Mat4 = number[]; // length 16

export interface IkSolution {
  success: boolean;
  q: number[];
  residual: number;
}

export interface SingularityReport {
  manipulability: number;
  conditionNumber: number | null; // null == ∞
  sigmaMin: number;
  sigma: [number, number, number];
  kind: "none" | "wrist" | "elbow" | "boundary";
  offendingJoints: number[];
  epsActivate: number;
  tipWorld: [number, number, number];
  ellipsoidAxes: [[number, number, number], [number, number, number], [number, number, number]];
  ellipsoidRadii: [number, number, number];
}

/** Compact path-quality report riding on planned trajectories (mirrors
 *  `TrajReportDto`): cycle time, worst conditioning, worst limit utilization.
 *  Joint indices are -1 when the model has 0 DOF / no position limits. */
export interface TrajReport {
  cycleTime: number;
  minSigmaMin: number;
  minManipulability: number;
  velUtil: number; // worst max|q̇|/vmax over the path (1.0 = at the limit)
  velUtilJoint: number;
  accUtil: number;
  accUtilJoint: number;
  limitMargin: number | null; // tightest distance to a limit; null = unbounded
  limitMarginJoint: number;
}

export interface TrajectoryDto {
  kind: string;
  duration: number;
  ndof: number;
  dt: number;
  times: number[];
  q: number[][];
  qd: number[][];
  tipPath: [number, number, number][];
  frames: Mat4[][]; // N x nframes col-major — baked, playback is render-only
  ok: boolean;
  reached: number;
  maxJerkRatio: number;
  /** absent on sim rollouts; null on graph clips (no motion-limit context). */
  report?: TrajReport | null;
  /** the recorded episode this replays (kind "replay"), the task it showed, and the
   *  open dataset it is of (the UI's own) */
  episode?: { index: number; task: string; dataset?: number };
  /** this is the way to the start of that one, which is loaded again once the arm
   *  is there (the UI's own: the backend does not know it) */
  then?: TrajectoryDto;
}
export interface SimTrajectoryDto extends TrajectoryDto {
  energy: number[];
  energyDrift: number;
  settled: boolean;
  gravity: [number, number, number];
  damping: number;
  // contact-sim extension (kind = "contact"; the backend omits both fields on
  // builtin rollouts — serde skip_serializing_if):
  /** per-prop world-pose tracks, aligned with `times` */
  props?: PropTrack[] | null;
  /** MuJoCo contact count at each baked sample, aligned with `times` */
  contacts?: number[] | null;
  /** contact stability lint (C001–C003) over the same rollout; present
   *  (possibly empty = clean) on contact bakes, absent on builtin results */
  lint?: ContactLintFinding[] | null;
}
/** One contact-stability finding (mirrors the backend `ContactLintDto`). */
export interface ContactLintFinding {
  /** stable lint code: "C001" | "C002" | "C003" */
  code: string;
  message: string;
  suggestion: string;
}
/** `sim_contact_run` rollout flavors (mirrors the backend mode strings). */
export type ContactMode = "drop" | "hold" | "drive_to";
export interface CollisionDto {
  collision: boolean;
  collidingFrames: string[];
  selfPairs: [string, string][];
  worldHits: string[];
  numColliders: number;
  uncoveredFrames: number;
}
export type StudioMode = "jog" | "motion" | "simulate" | "graph" | "data";
export interface NamedPoseDto {
  name: string;
  q: number[];
}

/** `task_open` reply: the task half (see sim/task.ts) plus the robot the same
 *  call already loaded into app state — exactly what `robot_info` returns, so
 *  `get_frames` / `solve_ik` / `read_mesh` work the moment it lands. */
export interface TaskDto extends TaskSpecDto {
  robot: RobotInfo;
}

// ---- dataset browser (Data mode) — mirrors the Dataset* DTOs in lib.rs ----

/** One user data feature (flat float32 vector) of the dataset. */
export interface DatasetFeature {
  name: string;
  dim: number;
  /** per-element names (joint names) when the dataset carries them */
  names: string[] | null;
}
/** One episode row of the dataset table. */
export interface DatasetEpisodeRow {
  index: number;
  /** the episode's number in the dataset: `index`, unless it has gaps */
  number: number;
  length: number;
  tasks: string[];
  /** free-form tags from the caliper sidecar (meta/caliper_tags.json) */
  tags: string[];
  durationS: number;
}
/** Summary DTO for the dataset browser: info fields + the episode table. */
export interface DatasetSummary {
  /** canonicalized dataset root — feed this back into the edit commands */
  path: string;
  fps: number;
  robotType: string | null;
  codebaseVersion: string;
  totalEpisodes: number;
  totalFrames: number;
  totalTasks: number;
  tasks: string[];
  features: DatasetFeature[];
  /** names of the dataset's `dtype: "image"` camera features (thumbnail strips) */
  imageFeatures: string[];
  episodes: DatasetEpisodeRow[];
}
/** One plotted feature of one episode: series[dim][point]. */
export interface DatasetChannel {
  name: string;
  series: number[][];
}
/** Downsampled per-frame series of one episode, for plotting. */
export interface DatasetEpisodeSeries {
  episode: number;
  /** full (undecimated) frame count of the episode */
  length: number;
  /** decimation stride actually applied (1 = every frame) */
  stride: number;
  times: number[];
  channels: DatasetChannel[];
}

/** Plot budget handed to `dataset_episode` (the backend decimates to <= this). */
export const SERIES_MAX_POINTS = 1200;

/** Teleop recording rate the panel offers; every one divides the tick rate. */
export const REC_FPS_CHOICES = [25, 50, 100] as const;
/** Default of those (and of `live_record_start` itself). */
export const DEFAULT_REC_FPS = 50;

export interface StudioState extends HwSlice, RecSlice, TrialsSlice, PilotSlice {
  // robot + configuration
  robot: RobotInfo | null;
  q: number[]; // length ndof — the single source of truth for configuration
  frames: Mat4[]; // length frames.length — world poses, recomputed by the engine
  report: SingularityReport | null; // singularity/manipulability at the current q

  // status
  loading: boolean;
  error: string | null;
  ikOk: boolean | null;
  ikResidual: number | null;

  // asset doctor (urdf_doctor) — rides the error banner area. `doctor` holds
  // findings for `doctorPath` when a load FAILED or the diagnosis found
  // Errors; a clean/warn-only diagnosis of a loaded robot stays silent.
  doctor: DoctorReport | null;
  doctorPath: string | null;
  repairing: boolean;
  /** original URDF path when the CURRENT robot is a doctor-repaired copy. */
  repairedFrom: string | null;
  /** Diagnose `path` (best-effort; a doctor failure never masks the load
   *  error). Keeps the report when the load failed or Errors were found. */
  _diagnoseUrdf: (path: string, failedLoad: boolean) => Promise<void>;
  /** Run every mechanical repair on `doctorPath`, then load the repaired
   *  SIBLING copy (the input file is never modified). */
  repairAndReload: () => Promise<void>;

  // internal: monotonic request id so older FK replies can't clobber newer ones
  _reqId: number;
  // independent guard for analyze() so a slow SVD can't gate the FK frame
  _analyzeReqId: number;

  // sample URDFs bundled with the app, as [name, path] (fetched once at startup)
  fixtures: [string, string][];
  loadFixtures: () => Promise<void>;
  // path of the currently-loaded (or loading) URDF; Reload re-attempts it
  urdfPath: string | null;

  // recent URDFs opened from disk (persisted to localStorage; sample fixtures excluded)
  recentUrdfs: string[];
  addRecent: (path: string) => void;
  removeRecent: (path: string) => void;
  loadRecent: () => void;

  // resume the last session ({urdfPath, mode, q}, persisted to localStorage) on
  // startup. `load` is the shared selectRobot from Toolbar, injected to avoid a
  // store↔UI import cycle. Falls back to the first sample fixture when there is
  // no session, the file vanished, or the load fails — never errors the UI.
  restoreSession: (load: (path: string, record: boolean) => Promise<void>) => Promise<void>;

  // task artifacts (Wave C) — a `*.caliper-task.json` describes a whole
  // manipulation task: its robot, its scene, the gripper channel to drive and
  // the success predicate a live session is judged by. The slice is the task
  // half of the `task_open` reply; its PROPS live in `simProps` (a task simply
  // pre-fills the prop editor) and its robot is adopted like any other load.
  // Cleared by every plain robot load: a hand-opened URDF is not the task's.
  task: TaskInfo | null;
  /** Open a task file — the native picker when no path is given. The backend
   *  loads its robot, and this adopts the scene, the start pose and the
   *  verdict, landing in Simulate mode ready for a live session. */
  openTask: (path?: string) => Promise<void>;

  // actions
  loadRobot: (path: string) => Promise<void>;
  setJoint: (i: number, v: number) => void;
  refreshFrames: () => Promise<void>;
  refreshAnalysis: () => Promise<void>;
  /** `positionFirst`: the tool where it is asked, turned as little as the
   *  joints allow (lib.rs governed_ik) — the Cartesian jog's solve. */
  solveIkGoverned: (targetColMajor: Mat4, snap: boolean, opts?: { positionFirst?: boolean }) => Promise<void>;

  // motion (Phase 3)
  traj: TrajectoryDto | null;
  poses: NamedPoseDto[];
  playing: boolean;
  playhead: number; // seconds
  planMoveJ: (qGoal: number[]) => Promise<void>;
  planMoveL: (targetColMajor: Mat4, frame?: string) => Promise<void>;
  planMoveToPose: (name: string) => Promise<void>;
  /** Motion, the arm connected: the graph's program (graphProgramFor) shown
   *  as the plan and loaded to run, driving the gripper only if it moves it. */
  loadGraphProgram: () => Promise<void>;
  /** Show episode `episode` of the open dataset `dataset` as a plan, in Motion,
   *  and load it on the arm: from there it is run like any other. */
  loadEpisode: (dataset: number, episode: number) => Promise<void>;
  /** Plan the way from where the arm is to the start of the plan on it, checked
   *  as any plan is, to Run; that plan is loaded again once the arm is there. */
  planToStart: () => Promise<void>;
  /** Load the plan on the arm once more (of the way to one: that one). Nothing
   *  moves. */
  loadPlanAgain: () => Promise<void>;
  clearTraj: () => void;
  play: () => void;
  pause: () => void;
  seek: (t: number) => void;
  savePose: (name: string) => Promise<void>;
  deletePose: (name: string) => Promise<void>;
  refreshPoses: () => Promise<void>;
  _applyTrajAt: (t: number) => void;

  // simulation (Phase 4)
  mode: StudioMode;
  setMode: (m: StudioMode) => void;
  simTraj: SimTrajectoryDto | null;
  simGravity: boolean;
  simDamping: number;
  simTorque: number[];
  runGravityDrop: () => Promise<void>;
  clearSim: () => void;

  // contact sim (MuJoCo-backed, feature-gated by the build)
  /** engines this build can run — `["builtin"]`, plus `"mujoco"` when compiled
   *  in. Fetched once per robot load; the whole contact UI hides without it. */
  simEngines: string[];
  /** engine selection for the Simulate panel ("mujoco" = Contact view) */
  simEngine: "builtin" | "mujoco";
  /** user-added free props (max MAX_PROPS), sent verbatim to sim_contact_run */
  simProps: SimProp[];
  setSimEngine: (e: "builtin" | "mujoco") => void;
  addSimProp: (kind: PropKind) => void;
  removeSimProp: (i: number) => void;
  /** Run a contact rollout and feed it through the EXISTING playback path —
   *  the result IS a SimTrajectoryDto (kind "contact") with per-frame prop
   *  tracks + contact counts riding alongside the baked robot frames. */
  runContactSim: (mode: ContactMode, target?: number[]) => Promise<void>;

  // live sim session — a background physics thread integrates continuously and
  // streams "live://state" at ~emitHz. NOT a clip: there is nothing baked, so
  // playback (traj/simTraj/playhead) is cleared for the duration and `q`/
  // `frames` are driven straight off the stream instead.
  /** the running session (identity + latest scalars), or null when idle */
  live: LiveInfo | null;
  /** latest streamed `[x,y,z,qw,qx,qy,qz]` per prop, indexed like `live.props`
   *  (build order, NOT time) — empty with no session */
  livePropPoses: number[][];
  /** the PD hold target the human drives (keyboard / sliders / gizmo / pad).
   *  `q` is what the physics ACTUALLY reached; this is where it is being
   *  pulled. Empty with no session. */
  liveTarget: number[];
  /** joint the keyboard jog moves (`[`/`]` select, `-`/`=` jog) */
  liveJoint: number;
  /** true while an input moved the target within the last DRIVE_IDLE_MS */
  liveDriving: boolean;
  /** Start a session at the current pose on the selected engine (`simEngine`,
   *  falling back to builtin without a contact build). Drops any baked clip:
   *  the session owns the pose from here. */
  startLive: () => Promise<void>;
  /** Ask the backend to stop; the "live://ended" event does the teardown. */
  stopLive: () => Promise<void>;
  /** Freeze/unfreeze integration (the backend echoes a state event back). */
  pauseLive: (paused: boolean) => Promise<void>;
  /** Restart the session at its original q0 (tick and t restart at 0). */
  resetLive: () => Promise<void>;
  /** Open/close the gripper (panel button · G · pad X). A no-op without a
   *  session or a gripper channel; the backend moves the jaw's slot in the
   *  SAME PD hold target every other input writes, so the drive mirror learns
   *  it here too — see `syncGripperSlot`. */
  toggleGripper: () => Promise<void>;
  /** Slider path: edit one joint of the live hold target. The value lands on
   *  the backend through the SAME per-frame drive step every other input uses
   *  (at most one live_set_target per frame, latest value wins). */
  setLiveTargetJoint: (i: number, v: number) => void;
  /** Point the keyboard jog at joint `i` (clamped into the model). */
  selectLiveJoint: (i: number) => void;
  /** Track a held jog key (App's keydown/keyup); `down` false releases it. */
  liveJogKey: (key: string, down: boolean) => void;
  /** Release every held jog key (window blur — keyup never arrives). */
  clearLiveJog: () => void;
  /** Gizmo / gamepad path: solve IK for a tip pose (URDF world, column-major)
   *  and adopt the solution as the live hold target. Unlike solveIkGoverned
   *  this NEVER writes `q`/`frames` — the stream owns the pose. */
  driveTipLive: (targetColMajor: Mat4) => Promise<void>;

  // policy in the loop (E1) — a trained policy, loaded in the USER'S python
  // environment, drives the RUNNING session. It writes the same PD hold target
  // every human input writes, so nothing else about the session changes: a
  // nudge still lands, pause still freezes it, a take still records (a policy
  // rollout IS a dataset worth having).
  /** the policy attached to the session, null when the human is driving alone */
  livePolicy: LivePolicyInfo | null;
  /** last-used connect form, remembered across sessions (localStorage) */
  policyPython: string;
  policyCkpt: string;
  /** "" = let the backend choose the torch device */
  policyDevice: string;
  /** Hydrate the three fields above from localStorage, once per process. The
   *  panel calls this on mount — the read is deliberately NOT done at store
   *  creation, exactly like `loadRecent`: module-init storage access is the
   *  one thing a headless (or storage-less) host cannot be relied on for. */
  loadPolicyForm: () => void;
  /** Load a policy into the running session and hand it the hold target. The
   *  slice goes `loading` synchronously (the handshake imports torch and the
   *  weights — up to a minute) and reaches `driving` from whichever of the
   *  reply and the "live://policy" event lands first. */
  connectPolicy: (python: string, ckpt: string, device?: string) => Promise<void>;
  /** Take the policy off the session (idempotent; the human keeps driving). */
  stopPolicy: () => Promise<void>;

  // teleop recording (A3) — a live session's frames stream into a LeRobot
  // v3.0 dataset. The dataset outlives each take: takes append episodes to it
  // until `recordFinish` closes it (or the session ends and the backend does).
  /** the OPEN dataset + the take running into it, null when none is open */
  liveRec: LiveRecInfo | null;
  /** task label the NEXT take records under (panel-bound, survives a take) */
  liveRecTask: string;
  /** recording rate the next dataset is created at (25/50/100) */
  liveRecFps: number;
  /** recording-domain notice (take discarded, nothing captured) — not the
   *  error banner: none of these mean a command failed */
  liveRecHint: string | null;
  /** a closed dataset waiting to be opened in Data mode */
  liveRecDone: { root: string; episodes: number } | null;
  /** Start a take. The first one picks the dataset directory (native save
   *  dialog); every later take continues the dataset the backend named. */
  recordStart: (task: string, fps?: number) => Promise<void>;
  /** End the take, keeping its frames as an episode or throwing them away. */
  recordStop: (save: boolean) => Promise<void>;
  /** Close the dataset (writes `meta/`); refused while a take runs. */
  recordFinish: () => Promise<void>;
  /** Open the just-finished dataset in Data mode (ends the live session). */
  openRecordedDataset: () => Promise<void>;

  // control + collision (Phase 5)
  collision: CollisionDto | null;
  runControl: (goal: number[]) => Promise<void>;
  runPlan: (goal: number[]) => Promise<void>;
  checkCollision: (ground?: number | null) => Promise<void>;
  clearCollision: () => void;

  // graph mode (Phase 8) — Simulink-style dataflow editor
  graphNodes: CNode[];
  graphEdges: CEdge[];
  graphScopes: GraphScope[]; // last run's extracted Scope series
  graphLive: boolean; // when true, Scope charts stream the last run in (live feel)
  /** the clip the last run showed, with the graph it came from: Motion runs
   *  it on the arm while the graph is still that one (graph/program.ts) */
  graphProgram: GraphProgram | null;
  graphBanner: string | null; // red banner: cycles / type mismatch / run error
  graphSaved: string[]; // saved graph names (list_graphs)
  graphName: string;
  _graphRunId: number; // monotonic latest-wins guard, like _reqId
  onGraphNodesChange: (changes: NodeChange<CNode>[]) => void;
  onGraphEdgesChange: (changes: EdgeChange<CEdge>[]) => void;
  onGraphConnect: (c: Connection) => void;
  /** Add a node. `at` (flow coords, the editor passes the middle of the view)
   *  is nudged down-right past any node already sitting there. */
  addGraphNode: (kind: KindName, at?: { x: number; y: number }) => void;
  /** Clone the selected node(s): fresh ids, +24/+24 px, edges NOT copied (⌘D). */
  duplicateGraphSelection: () => void;
  /** Remove the selected nodes/edges; a removed node takes its edges with it. */
  deleteGraphSelection: () => void;
  updateNodeParams: (id: string, patch: Record<string, unknown>) => void;
  setGraphName: (s: string) => void;
  runGraph: () => Promise<void>;
  runGraphLive: () => Promise<void>; // same run, but stream the Scope series in
  _execGraph: (live: boolean) => Promise<void>; // shared run impl (latest-wins)
  validateGraph: () => Promise<void>;
  saveGraph: (name: string) => Promise<void>;
  loadGraph: (name: string) => Promise<void>;
  refreshGraphList: () => Promise<void>;
  /** Export the CURRENT canvas to a dialog-picked .caliper-graph.json path. */
  exportGraph: (path: string) => Promise<void>;
  /** Import + adopt a dialog-picked graph file (parse errors → banner). */
  importGraph: (path: string) => Promise<void>;

  // data mode — LeRobotDataset browser/editor. Deliberately robot-independent:
  // a dataset can be inspected with no URDF loaded at all.
  dataset: DatasetSummary | null;
  datasetLoading: boolean;
  datasetError: string | null; // red banner inside the Data panel
  datasetEpisode: number | null; // selected episode-table row
  datasetSeries: DatasetEpisodeSeries | null; // plotted series of the selection
  _datasetSeriesCache: Record<number, DatasetEpisodeSeries>; // per-summary; edits clear it
  _datasetReqId: number; // monotonic latest-wins guard for series fetches
  /** Episode whose replay clip was last baked. Only meaningful while the
   *  active clip IS that clip (`simTraj.kind === "episode"`) — every path that
   *  clears or replaces `simTraj` therefore invalidates it for free, with no
   *  bookkeeping to forget. Read it through [`replayingEpisode`]. */
  datasetClip: number | null;
  /** A bake is in flight. Baking is FK per recorded frame, so a long take is
   *  seconds — the button says so rather than looking dead (same reason
   *  `dataDoctorLoading` exists). */
  datasetClipLoading: boolean;
  /** Bake one recorded episode into a clip and play it ON the robot: the
   *  take's own joint rows through the loaded robot's FK, driven by the SAME
   *  transport every other rollout uses. Stays in Data mode. `frame` starts
   *  paused at that recorded frame instead of playing from the top. */
  replayEpisode: (episode: number, frame?: number) => Promise<void>;
  /** A doctor finding's location → the robot standing at that instant: bake
   *  the episode's clip if it is not already loaded, then seek to the frame. */
  viewFindingFrame: (episode: number, frame: number) => Promise<void>;
  /** Open (or re-open) a dataset directory picked in the native dialog. */
  openDataset: (path: string) => Promise<void>;
  /** Re-list the currently-open dataset from disk. */
  refreshDataset: () => Promise<void>;
  /** Select an episode row (null clears) and fetch its plot series (cached). */
  selectDatasetEpisode: (i: number | null) => Promise<void>;
  /** Delete episodes on disk, then adopt the fresh re-list (selection clears). */
  deleteDatasetEpisodes: (episodes: number[]) => Promise<void>;
  /** Split `episode` at `frame` on disk; the first half stays selected. */
  splitDatasetEpisode: (episode: number, frame: number) => Promise<void>;
  /** Merge two ADJACENT episodes on disk; the merged row stays selected. */
  mergeDatasetEpisodes: (first: number, second: number) => Promise<void>;
  /** Replace one episode's sidecar tags (empty list clears them). */
  setDatasetTags: (episode: number, tags: string[]) => Promise<void>;

  // dataset doctor (dataset_doctor) — pre-training diagnostics panel in Data
  // mode. Any structural edit / refresh clears the report (it is a snapshot
  // of the bytes it ran on).
  dataDoctor: DataDoctorReport | null;
  dataDoctorLoading: boolean;
  /** Run the dataset doctor over the open dataset (streams every episode —
   *  seconds on a large dataset, hence the separate loading flag). */
  runDataDoctor: () => Promise<void>;
  /** Dismiss the doctor findings panel. */
  clearDataDoctor: () => void;

  // verdict viewers — the JSON a training run leaves behind (`caliper-learn
  // eval|autopsy|profile|debug --json`). Read-only and dataset-independent: a
  // verdict is a snapshot of a run, not of the bytes currently open, so nothing
  // here is invalidated by a dataset edit. The document is fingerprinted and
  // type-checked in verdicts.ts BEFORE it lands in the store — the panel never
  // renders a half-understood file.
  verdict: LoadedVerdict | null;
  /** Why the last open attempt produced nothing (read error, bad JSON, or a
   *  file that is not a verdict — the reason is always plain English). */
  verdictError: string | null;
  /** Read + detect a verdict JSON picked in the native open dialog. */
  openVerdict: (path: string) => Promise<void>;
  /** Dismiss the verdict panel (and any error it is showing). */
  clearVerdict: () => void;
}

/** Where a new graph node lands: the spot nearest `at` (searched on a 24 px
 *  grid, outward) where its box clears every node on the canvas by a 16 px
 *  gap. Sizes are xyflow's measured ones; a node not drawn yet counts as a
 *  typical card. */
export function freeSpot(
  at: { x: number; y: number },
  nodes: { position: { x: number; y: number }; measured?: { width?: number; height?: number } }[],
  size: { w: number; h: number } = { w: 240, h: 150 },
): { x: number; y: number } {
  const GAP = 16;
  const boxes = nodes.map((n) => ({
    x: n.position.x - GAP,
    y: n.position.y - GAP,
    w: (n.measured?.width ?? 240) + 2 * GAP,
    h: (n.measured?.height ?? 150) + 2 * GAP,
  }));
  const free = (x: number, y: number) =>
    boxes.every((b) => x + size.w <= b.x || x >= b.x + b.w || y + size.h <= b.y || y >= b.y + b.h);
  const x0 = Math.round(at.x);
  const y0 = Math.round(at.y);
  if (free(x0, y0)) return { x: x0, y: y0 };
  const STEP = 24;
  for (let r = 1; r <= 60; r++) {
    // the ring at Chebyshev radius r, nearest (Euclidean) candidates first
    const ring: [number, number][] = [];
    for (let k = -r; k <= r; k++) {
      ring.push([k, -r], [k, r]);
      if (k !== -r && k !== r) ring.push([-r, k], [r, k]);
    }
    // ties go below, then right: a new node reads as coming after the others
    ring.sort((a, b) => a[0] * a[0] + a[1] * a[1] - (b[0] * b[0] + b[1] * b[1]) || b[1] - a[1] || b[0] - a[0]);
    for (const [i, j] of ring) {
      const x = x0 + i * STEP;
      const y = y0 + j * STEP;
      if (free(x, y)) return { x, y };
    }
  }
  // nothing clear within the search: below every box is always clear
  const bottom = Math.max(...boxes.map((b) => b.y + b.h));
  return { x: x0, y: Math.ceil(bottom) };
}

export const useStore = create<StudioState>((set, get) => ({
  ...hwSlice(set, get),
  ...recSlice(set, get),
  ...trialsSlice(set, get),
  ...pilotSlice(set, get),
  robot: null,
  q: [],
  frames: [],
  report: null,
  loading: false,
  error: null,
  ikOk: null,
  ikResidual: null,
  doctor: null,
  doctorPath: null,
  repairing: false,
  repairedFrom: null,
  _reqId: 0,
  _analyzeReqId: 0,
  traj: null,
  poses: [],
  playing: false,
  playhead: 0,
  mode: "jog",
  simTraj: null,
  simGravity: true,
  simDamping: 0.2,
  simTorque: [],
  simEngines: ["builtin"],
  simEngine: "builtin",
  simProps: [],
  task: null,
  live: null,
  livePropPoses: [],
  liveTarget: [],
  liveJoint: 0,
  liveDriving: false,
  livePolicy: null,
  policyPython: "",
  policyCkpt: "",
  policyDevice: "",
  liveRec: null,
  liveRecTask: "teleop",
  liveRecFps: DEFAULT_REC_FPS,
  liveRecHint: null,
  liveRecDone: null,
  collision: null,
  graphNodes: [],
  graphEdges: [],
  graphScopes: [],
  graphLive: false,
  graphProgram: null,
  graphBanner: null,
  graphSaved: [],
  graphName: "",
  _graphRunId: 0,
  fixtures: [],
  urdfPath: null,
  recentUrdfs: [],
  dataset: null,
  datasetLoading: false,
  datasetError: null,
  datasetEpisode: null,
  datasetSeries: null,
  _datasetSeriesCache: {},
  _datasetReqId: 0,
  datasetClip: null,
  datasetClipLoading: false,
  dataDoctor: null,
  dataDoctorLoading: false,
  verdict: null,
  verdictError: null,

  async loadFixtures() {
    try {
      const fixtures = await invoke<[string, string][]>("fixtures");
      set({ fixtures });
    } catch {
      set({ fixtures: [] });
    }
  },

  addRecent(path) {
    const recentUrdfs = mergeRecent(get().recentUrdfs, path);
    set({ recentUrdfs });
    persistRecents(recentUrdfs);
  },
  removeRecent(path) {
    const recentUrdfs = get().recentUrdfs.filter((p) => p !== path);
    set({ recentUrdfs });
    persistRecents(recentUrdfs);
  },
  loadRecent() {
    let stored: unknown = [];
    try {
      stored = JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]");
    } catch {
      stored = [];
    }
    const recentUrdfs = Array.isArray(stored)
      ? stored.filter((p): p is string => typeof p === "string").slice(0, RECENT_CAP)
      : [];
    set({ recentUrdfs });
    // prune entries whose file no longer exists (async; keeps the list honest)
    void pruneMissingRecents(get, set);
  },

  async restoreSession(load) {
    try {
      const sess = readSession();
      if (sess?.taskPath) {
        // the task file brings its own robot + scene; restore pose/mode on top
        const taskPath = sess.taskPath;
        const exists = await invoke<boolean>("path_exists", { path: taskPath }).catch(() => false);
        if (exists) {
          await get().openTask(taskPath);
          const st = get();
          if (st.robot && !st.error && st.task?.path === taskPath) {
            if (st.urdfPath === sess.urdfPath) {
              const plan = sessionRestorePlan(sess, st.robot);
              // mode FIRST: a task lands in Simulate, where the sim owns the pose
              // and setJoint is a no-op. A session saved in Jog/Motion gets its
              // pose back; one saved in Simulate starts from the task's q0.
              if (plan.mode && plan.mode !== get().mode) get().setMode(plan.mode);
              if (plan.q) plan.q.forEach((v, i) => get().setJoint(i, v));
            }
            return;
          }
        }
        // task gone or failed to open → fall through to the robot-only restore
      }
      if (sess) {
        // sample fixtures are trusted without a probe; anything else must still
        // exist on disk (path_exists errors count as missing — fall back).
        const isFixture = get().fixtures.some(([, p]) => p === sess.urdfPath);
        const exists =
          isFixture ||
          (await invoke<boolean>("path_exists", { path: sess.urdfPath }).catch(() => false));
        if (exists) {
          await load(sess.urdfPath, get().recentUrdfs.includes(sess.urdfPath));
          const st = get();
          if (st.robot && !st.error && st.urdfPath === sess.urdfPath) {
            const plan = sessionRestorePlan(sess, st.robot);
            if (plan.q) {
              // per-joint set path (mode is "jog" right after a load) → one
              // rAF-coalesced FK refresh, ikOk/ikResidual reset ride along
              plan.q.forEach((v, i) => get().setJoint(i, v));
            }
            if (plan.mode && plan.mode !== get().mode) get().setMode(plan.mode);
            return;
          }
        }
      }
      // no / stale / failed session → the original first-fixture startup load
      const f = get().fixtures;
      if (f.length && !get().robot && !get().loading) await get().loadRobot(f[0][1]);
    } finally {
      // unsaved prop/graph edits come back only onto the workspace they were
      // made in (same robot, same task); then edits start being saved again
      restoreDraft(get, set);
      draftArmed = true;
    }
  },

  async loadRobot(path) {
    // a live session belongs to the model it was started on (its ndof, its
    // props): a new robot ends it, exactly like leaving simulate mode does —
    // and it ends HERE, not whenever the backend's "live://ended" gets back,
    // or the drive loop would spend those frames pairing the old session with
    // the new robot
    endLiveNow(get, set);
    // so does a connected arm: it is mirrored on the model it connected with
    endHwNow(get, set);
    // urdfPath is set up-front so Reload can re-attempt a failed load; any
    // doctor verdict describes a previous file, so it clears with the error
    set({
      loading: true,
      error: null,
      urdfPath: path,
      doctor: null,
      doctorPath: null,
      repairedFrom: null,
    });
    try {
      const robot = await invoke<RobotInfo>("robot_info", { path });
      await adoptRobot(robot, path, {}, get, set);
    } catch (e) {
      set({ error: String(e), robot: null });
      // the load failed — ask the doctor WHY (best-effort, async)
      void get()._diagnoseUrdf(path, true);
    } finally {
      set({ loading: false });
    }
  },

  async openTask(path) {
    let file = path;
    if (!file) {
      const picked = await openDialog({
        multiple: false,
        directory: false,
        title: "Open a caliper task",
        // the double extension is not a filter the native pickers match, so the
        // filter is the plain one (same as the graph files) and the NAME carries
        // the convention
        filters: [{ name: "Caliper task (*.caliper-task.json)", extensions: ["json"] }],
      });
      if (typeof picked !== "string") return; // dialog cancelled
      file = picked;
    }
    // a live session belongs to the robot + scene it started on, exactly like a
    // plain robot load — and ends just as synchronously
    endLiveNow(get, set);
    endHwNow(get, set);
    set({ loading: true, error: null });
    try {
      const dto = await invoke<TaskDto>("task_open", { path: file });
      const task = taskInfoFromDto(dto, file);
      // Simulate is the mode a task is FOR (a live session judged by its
      // predicate); a robot that cannot be simulated says so instead of
      // landing on a tab its own gating disables.
      const canSim = dto.robot.hasInertia;
      await adoptRobot(
        dto.robot,
        dto.robotPath,
        {
          urdfPath: dto.robotPath,
          task,
          // the task's scene IS the prop editor's scene, and props + verdicts
          // are contact-engine features (a build without mujoco falls back to
          // builtin in startLive, exactly as it does for a hand-built scene)
          simProps: dto.props,
          simEngine: "mujoco",
          q: dto.q0 ?? new Array(dto.robot.ndof).fill(0),
          mode: canSim ? "simulate" : "jog",
          // the record panel starts on the task's own label and rate: a dataset
          // recorded for a task should carry that task's name
          liveRecTask: task.name,
          liveRecFps: task.fps ?? DEFAULT_REC_FPS,
        },
        get,
        set,
      );
      // after the adopt: the FK refresh inside it clears the error banner on
      // success, so a complaint set before it would not survive
      if (!canSim) {
        set({
          error: `task \`${task.name}\`: robot \`${dto.robot.name}\` has no inertial data — a live session needs one`,
        });
      }
    } catch (e) {
      set({ error: String(e) });
      // `task_open` validates the start pose AFTER loading the task's robot, so
      // a failure can leave the backend holding a robot this UI is not showing.
      // Re-assert ours (same idempotent loader, result discarded — our state
      // already describes it) so the two ends cannot disagree.
      const shown = get().urdfPath;
      if (shown && get().robot) {
        void invoke<RobotInfo>("robot_info", { path: shown }).catch(() => {});
      }
    } finally {
      set({ loading: false });
    }
  },

  async _diagnoseUrdf(path, failedLoad) {
    try {
      const rep = await invoke<DoctorReport>("urdf_doctor", { path, repair: false });
      if (get().urdfPath !== path) return; // a newer load superseded us
      if (failedLoad || rep.errors > 0) set({ doctor: rep, doctorPath: path });
    } catch {
      // diagnosis is best-effort: the plain load error (if any) stands
    }
  },

  async repairAndReload() {
    const path = get().doctorPath;
    if (!path || get().repairing || get().loading) return;
    set({ repairing: true });
    try {
      // repair writes a SIBLING <stem>.repaired.urdf — the input is untouched
      const rep = await invoke<DoctorReport>("urdf_doctor", { path, repair: true });
      const out = rep.repair?.out;
      if (!out) {
        set({ error: "repair produced no output file" });
        return;
      }
      await get().loadRobot(out);
      // label the loaded robot as a repaired copy (loadRobot cleared the flag)
      if (get().robot && !get().error) set({ repairedFrom: path });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ repairing: false });
    }
  },

  setJoint(i, v) {
    if (hwOwnsPose(get())) return; // a connected arm owns the pose
    const m = get().mode;
    if (get().playing || m === "simulate" || m === "graph" || m === "data") return; // sim/playback/graph/data own the pose
    const q = get().q.slice();
    q[i] = v;
    // a manual jog invalidates any prior IK status (it described a different pose)
    set({ q, ikOk: null, ikResidual: null });
    scheduleRefresh(get);
  },

  async refreshFrames() {
    const { q, robot } = get();
    if (!robot) return;
    // a connected arm streams its own frames (and the HUD's analysis with them)
    if (hwOwnsPose(get())) return;
    const reqId = get()._reqId + 1;
    set({ _reqId: reqId });
    try {
      const frames = await invoke<Mat4[]>("get_frames", { q });
      if (get()._reqId !== reqId) return; // a newer request superseded us
      set({ frames, error: null }); // success clears any prior transient error
      void get().refreshAnalysis(); // ride each FK refresh → HUD + ellipsoid follow q
    } catch (e) {
      set({ error: String(e) });
    }
  },

  async refreshAnalysis() {
    const { q, robot } = get();
    if (!robot) return;
    const reqId = get()._analyzeReqId + 1;
    set({ _analyzeReqId: reqId });
    try {
      const report = await invoke<SingularityReport>("analyze", { q });
      if (get()._analyzeReqId !== reqId) return; // a newer analyze superseded us
      set({ report });
    } catch (e) {
      set({ error: String(e) });
    }
  },

  async solveIkGoverned(targetColMajor, snap, opts) {
    const { q, robot } = get();
    const m = get().mode;
    if (!robot || get().playing || m === "simulate" || m === "graph" || m === "data") return; // gizmo inert
    if (hwOwnsPose(get())) return; // the arm owns the pose
    const frameName = robot.frames[robot.tip].name;
    const reqId = get()._reqId + 1;
    set({ _reqId: reqId });
    try {
      let res = await invoke<IkSolution>("solve_ik_governed", {
        req: {
          target: targetColMajor,
          seed: q,
          frame: frameName,
          ...(opts?.positionFirst ? { positionFirst: true } : {}),
        },
      });
      if (get()._reqId !== reqId) return; // out-of-order drag reply (skip the snap too)
      if (snap && res.success) {
        res = await invoke<IkSolution>("solve_ik", {
          req: { target: targetColMajor, seed: res.q, frame: frameName },
        });
        if (get()._reqId !== reqId) return; // superseded while snapping
      }
      set({ q: res.q, ikOk: res.success, ikResidual: res.residual, error: null });
      await get().refreshFrames(); // -> refreshAnalysis -> HUD + ellipsoid update live
    } catch (e) {
      set({ error: String(e) });
    }
  },

  // ---- motion (Phase 3) ----
  async planMoveJ(qGoal) {
    const { q, robot } = get();
    if (!robot) return;
    if (hwOwnsPose(get())) return planForArm(get, set, qGoal);
    try {
      const traj = await invoke<TrajectoryDto>("plan_move_j", { req: { qStart: q, qGoal } });
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ traj, playhead: 0, playing: false });
      get()._applyTrajAt(0);
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async planMoveL(targetColMajor, frame) {
    const { q, robot } = get();
    // not for an arm: a line's IK is free to turn the gripper, which a run holds
    if (!robot || hwOwnsPose(get())) return;
    const frameName = frame ?? robot.frames[robot.tip].name;
    try {
      const traj = await invoke<TrajectoryDto>("plan_move_l", {
        req: { qStart: q, target: targetColMajor, frame: frameName },
      });
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ traj, playhead: 0, playing: false });
      get()._applyTrajAt(0);
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async loadGraphProgram() {
    const s = get();
    const p = graphProgramFor(s);
    if (!hwArmPlans(s) || !("traj" in p)) return;
    const sid = s.hw!.sessionId;
    const seq = ++armPlanSeq; // a plan asked for before this one is not shown over it
    // Run is off until this one is loaded (its frames may be made first)
    set({ hwArmPlanning: { seq, sessionId: sid } });
    await loadOnArm(get, set, { seq, sid }, p.traj);
  },
  async planToStart() {
    const to = await planAnew(get, set);
    if (to?.q[0]) await planForArm(get, set, to.q[0], to);
  },
  async loadPlanAgain() {
    const sid = get().hw?.sessionId;
    if (sid === undefined || get().hwArmPlanning || !hwArmPlans(get())) return;
    const to = await planAnew(get, set);
    if (!to || !hwArmPlans(get())) return;
    const seq = ++armPlanSeq;
    set({ hwArmPlanning: { seq, sessionId: sid } });
    await loadOnArm(get, set, { seq, sid }, to);
  },
  async loadEpisode(dataset, episode) {
    if (get().hwArmPlanning) return;
    // (its plan is shown, gone to and run in Motion)
    if (get().mode !== "motion") get().setMode("motion");
    if (!hwArmPlans(get())) return;
    const sid = get().hw!.sessionId;
    const seq = ++armPlanSeq;
    set({ hwArmPlanning: { seq, sessionId: sid }, recError: null });
    try {
      await loadOnArm(get, set, { seq, sid }, await replayOf(dataset, episode));
    } catch (e) {
      // (not asked for any more, its refusal is nobody's)
      if (get().hwArmPlanning?.seq === seq) set({ hwArmPlanning: null, recError: String(e) });
    }
  },
  async planMoveToPose(name) {
    const { q, robot } = get();
    if (!robot || get().mode === "simulate") return; // motion-only; sim owns the pose
    if (hwOwnsPose(get())) {
      const pose = get().poses.find((p) => p.name === name);
      if (pose) return planForArm(get, set, pose.q);
      set({ error: `unknown pose \`${name}\`` });
      return;
    }
    try {
      const traj = await invoke<TrajectoryDto>("plan_move_to_pose", { req: { qStart: q, name } });
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ traj, playhead: 0, playing: false });
      get()._applyTrajAt(0);
      get().play();
    } catch (e) {
      set({ error: String(e) });
    }
  },
  clearTraj() {
    stopClock();
    set({ traj: null, simTraj: null, playing: false, playhead: 0 });
  },
  play() {
    // an arm's plan plays as its preview (the 3D arm stays the real one, see
    // _applyTrajAt); while one connects there is none
    if (get().hwConnecting) return;
    const traj = activeClip(get());
    if (!traj) return;
    base = get().playhead >= traj.duration ? 0 : get().playhead;
    t0 = performance.now();
    set({ playing: true });
    if (!rafId) rafId = requestAnimationFrame(() => tick(get, set));
  },
  pause() {
    stopClock();
    set({ playing: false });
  },
  seek(t) {
    const traj = activeClip(get());
    if (!traj) return;
    const tt = Math.max(0, Math.min(t, traj.duration));
    stopClock();
    set({ playhead: tt, playing: false });
    get()._applyTrajAt(tt);
  },
  async savePose(name) {
    const { q, robot } = get();
    if (!robot) return;
    try {
      await invoke("save_pose", { name, q });
      await get().refreshPoses();
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async deletePose(name) {
    try {
      await invoke("delete_pose", { name });
      await get().refreshPoses();
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async refreshPoses() {
    if (!get().robot) return;
    try {
      const poses = await invoke<NamedPoseDto[]>("list_poses");
      set({ poses });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  _applyTrajAt(t) {
    if (hwOwnsPose(get())) return;
    const traj = activeClip(get());
    if (!traj) return;
    // pick the nearest baked frame row (render-only; no engine round-trip)
    const k = frameAt(t, traj, traj.frames.length);
    // bump _reqId so any in-flight get_frames/solve_ik reply can't clobber this pose
    set({ q: traj.q[k], frames: traj.frames[k], _reqId: get()._reqId + 1 });
    // throttle analysis: only re-run when the baked frame actually changes (or the
    // clip itself changed), instead of every playback rAF tick.
    if (k !== lastAnalyzedK || traj !== lastAnalyzedClip) {
      lastAnalyzedK = k;
      lastAnalyzedClip = traj;
      void get().refreshAnalysis(); // HUD/ellipsoid follow; latest-wins via _analyzeReqId
    }
  },

  // ---- simulation (Phase 4) ----
  setMode(m) {
    stopClock();
    // a live session is simulate-mode-only: leaving the mode ends it, and the
    // slice goes with it now rather than on the backend's reply
    if (m !== "simulate") endLiveNow(get, set);
    // a connected arm is Jog's and Motion's, the same way (the arm is left as
    // it is): Motion's Go to / Go home move it
    if (!armMode(m)) endHwNow(get, set);
    set({ mode: m, traj: null, simTraj: null, playing: false, playhead: 0 });
    void get().refreshFrames();
  },
  async runGravityDrop() {
    const { q, robot, simGravity, simDamping, simTorque } = get();
    if (!robot) return;
    if (!robot.hasInertia) {
      set({ error: "this robot has no inertial data" });
      return;
    }
    const tau = simTorque.length === robot.ndof ? simTorque : new Array(robot.ndof).fill(0);
    try {
      const simTraj = await invoke<SimTrajectoryDto>("sim_drop", {
        req: {
          qStart: q,
          tau,
          gravity: simGravity ? [0, 0, -9.81] : [0, 0, 0],
          damping: simDamping,
          duration: 4.0,
          settle: true,
        },
      });
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ simTraj, traj: null, playhead: 0, playing: false });
      get()._applyTrajAt(0);
      get().play();
    } catch (e) {
      set({ error: String(e) });
    }
  },
  clearSim() {
    stopClock();
    set({ simTraj: null, playing: false, playhead: 0 });
    void get().refreshFrames();
  },

  // ---- contact sim (MuJoCo, feature-gated by the build) ----
  setSimEngine(e) {
    set({ simEngine: e });
  },
  addSimProp(kind) {
    set({ simProps: withProp(get().simProps, kind) });
  },
  removeSimProp(i) {
    set({ simProps: get().simProps.filter((_, j) => j !== i) });
  },
  async runContactSim(mode, target) {
    const { q, robot, simProps, simEngines } = get();
    if (!robot) return;
    if (!hasContactEngine(simEngines)) {
      set({ error: "contact sim needs a mujoco-enabled build" });
      return;
    }
    if (!robot.hasInertia) {
      set({ error: "this robot has no inertial data" });
      return;
    }
    if (mode === "drive_to" && (!target || target.length !== robot.ndof)) {
      set({ error: `target needs ${robot.ndof} values` });
      return;
    }
    try {
      const simTraj = await invoke<SimTrajectoryDto>("sim_contact_run", {
        req: {
          q0: q,
          mode,
          target: mode === "drive_to" ? target : null,
          props: simProps,
          durationS: 4.0,
        },
      });
      // same adoption as every other rollout: the baked clip owns playback,
      // prop tracks + contact counts ride on the DTO itself.
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ simTraj, traj: null, playhead: 0, playing: false });
      get()._applyTrajAt(0);
      get().play();
    } catch (e) {
      set({ error: String(e) });
    }
  },

  // ---- live sim session (streamed, not baked) ----
  async startLive() {
    const { q, robot, simProps, simEngine, simEngines, live, task } = get();
    // one session at a time (the backend agrees) — and `live` only lands when
    // the reply does, so a second press inside that window is caught by the
    // in-flight counter instead
    if (!robot || live || liveStartsInFlight > 0) return;
    if (!robot.hasInertia) {
      set({ error: "this robot has no inertial data" });
      return;
    }
    // the panel's engine choice, minus what this build can actually run; props
    // are a contact-engine feature and builtin rejects them outright
    const engine = simEngine === "mujoco" && hasContactEngine(simEngines) ? "mujoco" : "builtin";
    // the session owns the pose: drop any baked clip and its playback clock
    stopClock();
    set({ traj: null, simTraj: null, playing: false, playhead: 0 });
    liveStartsInFlight += 1;
    try {
      // subscribe BEFORE the invoke — the first state event can beat the reply
      // through the event loop, and classifyLiveState stashes it either way
      await subscribeLive(get, set);
      // without a task the gripper channel is left to the backend's
      // auto-detect; a task names the joint, the ground it stands on and the
      // predicate the session is judged by (all optional on the wire, so a
      // hand-built session sends exactly what it always did)
      const req: LiveStartReq = {
        q0: q,
        engine,
        props: engine === "mujoco" ? simProps : [],
        ...taskLiveStartFields(task),
      };
      const dto = await invoke<LiveStartedDto>("live_start", { req });
      // the stream was torn down while the start was out (a new robot, a new
      // task, a mode change): this session was never wanted, and adopting it
      // now would leave a physics thread running with nothing listening to it
      if (!liveSubscribed) {
        void invoke("live_stop").catch(() => {});
        return;
      }
      // the session holds q0 until a human drives it — seed the mirror from the
      // pose we started at, so the first jog is a delta off THAT, not off zero
      liveTargetMirror = q.slice();
      set({
        live: liveInfoFromStarted(dto),
        livePropPoses: [],
        liveTarget: q.slice(),
        liveDriving: false,
        error: null,
        // whatever the LAST session's takes did is history now (a finished
        // dataset keeps its notice — it is still worth opening)
        liveRecHint: null,
      });
      // an event for this session may already be stashed ("keep" until now)
      scheduleLiveFlush(get, set);
    } catch (e) {
      set({ error: String(e) });
      if (!get().live) stopLiveStream(); // never adopted → drop the listeners
    } finally {
      liveStartsInFlight -= 1;
    }
  },
  async stopLive() {
    if (!get().live && !liveSubscribed) return;
    try {
      await invoke("live_stop");
      // teardown rides the "live://ended" event the backend emits in reply
    } catch (e) {
      // the session is unreachable — tear down here so the UI can't wedge (the
      // same teardown the "live://ended" it will never send would have run)
      teardownLive("stopped", get, set);
      set({ error: String(e) });
    }
  },
  async pauseLive(paused) {
    if (!get().live) return;
    try {
      await invoke("live_pause", { paused });
      // the flag lands via the state event the transition emits, not from here
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async resetLive() {
    if (!get().live) return;
    try {
      await invoke("live_reset", { q0: null });
      // the backend re-pins its target to q0; forget ours so the next streamed
      // event re-seeds it instead of re-asserting the pre-reset target
      liveTargetMirror = null;
      livePending = null;
      liveTipGoal = null;
      // a reset also releases the held prop and returns the jaw to OPEN intent,
      // so our pending command (if any) describes a session state that is gone
      liveGripIntent = null;
    } catch (e) {
      set({ error: String(e) });
    }
  },

  async toggleGripper() {
    const live = get().live;
    const ch = live?.gripper;
    if (!live || !ch) return; // no session, or a robot the backend found no jaw on
    // flip the intent we last COMMANDED, not the one we last SAW: a frozen
    // session emits no state events at all, so the stream can lag arbitrarily
    const closed = !(liveGripIntent ?? live.gripperState?.closed ?? false);
    try {
      await invoke("live_gripper", { closed });
    } catch (e) {
      set({ error: String(e) });
      return;
    }
    const cur = get().live;
    if (!cur || cur.sessionId !== live.sessionId) return; // the session moved on
    liveGripIntent = closed;
    const patch: Partial<StudioState> = { ...syncGripperSlot(ch, closed) };
    // the command IS what this field reports, so paint it now rather than
    // waiting on a stream that may be frozen; reconcileGripper keeps an event
    // predating the command from flipping it back
    patch.live = {
      ...cur,
      gripperState: { closed, q: cur.gripperState?.q ?? get().q[ch.index] ?? ch.openTarget },
    };
    set(patch);
  },

  setLiveTargetJoint(i, v) {
    const { robot, live } = get();
    if (!robot || !live || i < 0 || i >= robot.ndof) return;
    const base = livePending ?? liveTargetMirror ?? get().liveTarget;
    const next = (base.length === robot.ndof ? base : get().q).slice();
    if (next.length !== robot.ndof) return;
    next[i] = clampJoint(v, robot.limits[i], robot.jointKinds[i]);
    livePending = next;
    // paint the knob immediately (the invoke still rides the next frame), and
    // let the slider you are touching become the keyboard-jog selection
    set({ liveTarget: next, liveJoint: i });
    scheduleLiveFlush(get, set);
  },
  selectLiveJoint(i) {
    const ndof = get().robot?.ndof ?? 0;
    if (ndof <= 0) return;
    set({ liveJoint: Math.min(Math.max(i, 0), ndof - 1) });
  },
  liveJogKey(key, down) {
    if (down) livePressed.add(key);
    else livePressed.delete(key);
    if (down && get().live) scheduleLiveFlush(get, set);
  },
  clearLiveJog() {
    livePressed.clear();
  },
  async driveTipLive(targetColMajor) {
    const { q, robot, live } = get();
    if (!robot || !live) return;
    if (liveIkBusy) {
      // one solve at a time, but the LAST request always gets solved: a drag
      // that ends while a solve is out must not lose its final pose
      liveIkPending = targetColMajor;
      return;
    }
    const frameName = robot.frames[robot.tip].name;
    // seed off the TARGET, not the measured pose: consecutive drags then
    // compose instead of fighting the PD lag
    const seed = liveTargetMirror ?? (get().liveTarget.length === robot.ndof ? get().liveTarget : q);
    liveIkBusy = true;
    try {
      const res = await invoke<IkSolution>("solve_ik_governed", {
        req: { target: targetColMajor, seed, frame: frameName },
      });
      // the solve outlived its session: a session that ended under us has
      // nothing to drive, and a session that was REPLACED under us is a
      // different robot standing in a different place (mirrors toggleGripper)
      if (get().live?.sessionId !== live.sessionId) return;
      // NOTE: no q/frames write. The stream owns the pose, so an IK reply can
      // never fight it; the solution is a new hold target and nothing else.
      livePending = clampQ(res.q, robot.limits);
      set({ ikOk: res.success, ikResidual: res.residual });
      scheduleLiveFlush(get, set);
    } catch (e) {
      set({ error: String(e) });
    } finally {
      liveIkBusy = false;
      const queued = liveIkPending;
      liveIkPending = null;
      // the queued pose was aimed at THIS session too
      if (queued && get().live?.sessionId === live.sessionId) void get().driveTipLive(queued);
    }
  },

  // ---- policy in the loop (E1) ----
  loadPolicyForm() {
    if (policyFormHydrated) return; // never over-type a form already in use
    policyFormHydrated = true;
    set(readPolicyForm());
  },
  async connectPolicy(python, ckpt, device) {
    const { live, livePolicy } = get();
    // a policy drives a session; there is nothing to attach it to otherwise,
    // and one at a time (the backend agrees)
    if (!live || livePolicy) return;
    const py = python.trim();
    const ck = ckpt.trim();
    const bad = policyFormError(py, ck);
    if (bad) {
      set({ error: bad });
      return;
    }
    const dev = (device ?? "").trim();
    // latest-wins across the whole (long) handshake: a stop, a terminal event
    // or a second attempt bumps this, and a reply for a superseded attempt is
    // dropped instead of resurrecting a slice something else already cleared
    const attempt = ++policyAttempt;
    // synchronous, so the button shows progress on the very next paint — the
    // invoke below can be out for the better part of a minute
    set({
      livePolicy: { state: "loading", python: py, ckpt: ck, device: dev || undefined },
      policyPython: py,
      policyCkpt: ck,
      policyDevice: dev,
      error: null,
    });
    persistPolicyForm(py, ck, dev);
    try {
      // subscribe BEFORE the invoke: the "driving" event fires on the same
      // handshake the reply comes from and can beat it through the event loop
      await subscribePolicy(get, set);
      const req: LivePolicyStartReq = { python: py, ckpt: ck };
      if (dev) req.device = dev;
      const dto = await invoke<LivePolicyStartedDto>("live_policy_start", { req });
      const cur = get().livePolicy;
      // stopped, failed on the stream, or the session ended under us: the
      // child is already down (session end takes it with it), so adopting
      // this reply would paint a policy that is not running
      if (policyAttempt !== attempt || !cur) return;
      set({ livePolicy: livePolicyFromStarted(cur, dto) });
    } catch (e) {
      // the backend's Err carries the validation reason or the handshake
      // failure WITH the child's stderr tail — that tail is the useful half,
      // so it goes to the banner whole
      if (policyAttempt === attempt) {
        policyAttempt += 1;
        set({ livePolicy: null });
      }
      set({ error: String(e) });
    }
  },
  async stopPolicy() {
    if (!get().livePolicy) return;
    // abandon any handshake still in flight and clear NOW: live_policy_stop is
    // idempotent, so there is nothing to wait for, and a connect that is still
    // importing torch must not come back driving after the human said stop
    policyAttempt += 1;
    set({ livePolicy: null });
    try {
      await invoke("live_policy_stop");
    } catch (e) {
      set({ error: String(e) });
    }
  },

  // ---- teleop recording (A3) ----
  async recordStart(task, fps) {
    const { live, liveRec, robot } = get();
    if (!live || liveRec?.recording) return;
    const label = task.trim();
    if (!label) return; // the panel keeps the button off; the backend agrees
    // the first take picks the directory, later ones continue the dataset the
    // backend named (its root, not the string we asked with)
    let root = liveRec?.root ?? null;
    if (!root) {
      const picked = await saveDialog({
        title: "Record teleop episodes into",
        defaultPath: `teleop_${robot?.name ?? "robot"}`,
      });
      if (typeof picked !== "string") return; // dialog cancelled
      root = picked;
    }
    liveRecArmed = false; // the stream has not confirmed THIS take yet
    try {
      const dto = await invoke<LiveRecordStartedDto>("live_record_start", {
        req: { root, task: label, fps: fps ?? get().liveRecFps },
      });
      set({
        liveRec: liveRecFromStarted(get().liveRec, dto, label),
        liveRecHint: null,
        liveRecDone: null,
        error: null,
      });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async recordStop(save) {
    if (!get().liveRec?.recording) return;
    liveRecStopping = true; // a stream event flipping off is US, not a discard
    try {
      const dto = await invoke<LiveRecordStoppedDto>("live_record_stop", { save });
      const rec = get().liveRec;
      if (rec) {
        set({
          liveRec: liveRecAfterStop(rec, dto),
          liveRecHint: dto.saved ? null : `take discarded — ${dto.frames} frames thrown away`,
        });
      }
    } catch (e) {
      // the backend refuses to SAVE a take that captured nothing, but the take
      // is over either way ("an Err reports what became of the frames, it does
      // not leave the take running") — never leave the panel recording
      const rec = get().liveRec;
      set({
        liveRec: rec ? { ...rec, recording: false, task: null, frames: 0 } : rec,
        liveRecHint: String(e),
      });
    } finally {
      liveRecStopping = false;
      liveRecArmed = false;
    }
  },
  async recordFinish() {
    const rec = get().liveRec;
    if (!rec || rec.recording) return;
    try {
      const dto = await invoke<LiveRecordFinishedDto>("live_record_finish");
      set({
        liveRec: null,
        liveRecHint: null,
        liveRecDone: { root: dto.root, episodes: dto.episodes },
      });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async openRecordedDataset() {
    const done = get().liveRecDone;
    if (!done) return;
    // Data mode is not simulate mode: this ends the live session on the way in
    get().setMode("data");
    set({ liveRecDone: null });
    await get().openDataset(done.root);
  },

  // ---- control + collision (Phase 5) ----
  async runControl(goal) {
    const { q, robot } = get();
    if (!robot) return;
    if (!robot.hasInertia) {
      set({ error: "this robot has no inertial data" });
      return;
    }
    if (goal.length !== robot.ndof) {
      set({ error: `goal needs ${robot.ndof} values` });
      return;
    }
    try {
      const simTraj = await invoke<SimTrajectoryDto>("control_run", {
        req: { qStart: q, goal, duration: 4.0 },
      });
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ simTraj, traj: null, playhead: 0, playing: false });
      get()._applyTrajAt(0);
      get().play();
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async runPlan(goal) {
    const { q, robot } = get();
    if (!robot) return;
    if (goal.length !== robot.ndof) {
      set({ error: `goal needs ${robot.ndof} values` });
      return;
    }
    try {
      const simTraj = await invoke<SimTrajectoryDto>("plan_run", {
        req: { qStart: q, goal },
      });
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      set({ simTraj, traj: null, playhead: 0, playing: false });
      get()._applyTrajAt(0);
      get().play();
    } catch (e) {
      set({ error: String(e) });
    }
  },
  async checkCollision(ground = null) {
    const { q, robot } = get();
    if (!robot) return;
    try {
      const collision = await invoke<CollisionDto>("check_collision", {
        req: { q, ground },
      });
      set({ collision });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  clearCollision() {
    set({ collision: null });
  },

  // ---- graph mode (Phase 8) ----
  onGraphNodesChange(changes) {
    set({ graphNodes: applyNodeChanges<CNode>(changes, get().graphNodes) });
  },
  onGraphEdgesChange(changes) {
    set({ graphEdges: applyEdgeChanges<CEdge>(changes, get().graphEdges) });
  },
  onGraphConnect(c) {
    const { source, target, sourceHandle, targetHandle } = c;
    if (!source || !target) return;
    const nodes = get().graphNodes;
    const src = nodes.find((n) => n.id === source);
    const tgt = nodes.find((n) => n.id === target);
    if (!src || !tgt) return;
    const outName = sourceHandle ?? NODE_SPECS[src.data.kind].outputs[0]?.name;
    const inName = targetHandle ?? NODE_SPECS[tgt.data.kind].inputs[0]?.name;
    if (!outName || !inName) return;
    const st = outPortType(src.data.kind, outName);
    const tts = inPortTypes(tgt.data.kind, inName);
    if (!st || !tts || !tts.includes(st)) {
      // reject type-incompatible wires (handle port-type guard)
      set({ graphBanner: `Incompatible wire: ${st ?? "?"} → ${tts ? tts.join("|") : "?"}` });
      return;
    }
    const color = PORT_COLORS[st];
    // reject back-edges: would adding source→target create a cycle?
    if (canReach(target, source, get().graphEdges)) {
      set({ graphBanner: `Rejected: ${source} → ${target} would create a cycle` });
      return;
    }
    // one feeder per input port: drop any existing edge into the same target handle
    const kept = get().graphEdges.filter(
      (e) => !(e.target === target && e.targetHandle === inName),
    );
    const edge: CEdge = {
      id: `e_${source}.${outName}->${target}.${inName}`,
      source,
      target,
      sourceHandle: outName,
      targetHandle: inName,
      data: { color },
      style: { stroke: color },
    };
    set({ graphEdges: addEdge<CEdge>(edge, kept), graphBanner: null });
  },
  addGraphNode(kind, at) {
    const ndof = get().robot?.ndof ?? 0;
    const nodes = get().graphNodes;
    const count = nodes.length;
    const position = at
      ? freeSpot(at, nodes)
      : { x: 90 + (count % 5) * 64, y: 70 + (count % 7) * 46 };
    const node: CNode = {
      id: nextNodeId(kind),
      type: kind,
      position,
      data: { kind, params: defaultParams(kind, ndof), status: "idle" },
    };
    set({ graphNodes: [...get().graphNodes, node] });
  },
  duplicateGraphSelection() {
    const sel = get().graphNodes.filter((n) => n.selected);
    if (sel.length === 0) return;
    // re-seed past every id on the canvas first — same invariant loadGraph
    // enforces — so a minted clone id can never collide with an existing node.
    bumpNodeSeq(get().graphNodes);
    const clones = duplicateNodes(sel, nextNodeId);
    // originals deselect so the fresh clones become the selection (⌘D chains)
    set({
      graphNodes: [
        ...get().graphNodes.map((n) => (n.selected ? { ...n, selected: false } : n)),
        ...clones,
      ],
    });
  },
  deleteGraphSelection() {
    const nodes = get().graphNodes;
    const edges = get().graphEdges;
    const dead = new Set(nodes.filter((n) => n.selected).map((n) => n.id));
    const keptNodes = nodes.filter((n) => !n.selected);
    const keptEdges = edges.filter(
      (e) => !e.selected && !dead.has(e.source) && !dead.has(e.target),
    );
    if (keptNodes.length === nodes.length && keptEdges.length === edges.length) return;
    set({ graphNodes: keptNodes, graphEdges: keptEdges });
  },
  updateNodeParams(id, patch) {
    set({
      graphNodes: get().graphNodes.map((n) =>
        n.id === id ? { ...n, data: { ...n.data, params: { ...n.data.params, ...patch } } } : n,
      ),
    });
  },
  setGraphName(s) {
    set({ graphName: s });
  },
  runGraph() {
    return get()._execGraph(false);
  },
  runGraphLive() {
    return get()._execGraph(true);
  },
  async _execGraph(live) {
    const robot = get().robot;
    if (!robot) return;
    const id = get()._graphRunId + 1;
    set({
      _graphRunId: id,
      graphBanner: null,
      // clear any prior live state up-front so a new batch run renders statically
      graphLive: false,
      graphNodes: get().graphNodes.map((n) => ({
        ...n,
        data: { ...n.data, status: "running" as NodeStatus, error: undefined },
      })),
    });
    const graphJson = serializeGraph(get().graphNodes, get().graphEdges, get().graphName, robot.name);
    // the graph as it ran: an edit while it runs leaves its program stale
    const key = graphKey(get().graphNodes, get().graphEdges, robot.name);
    const views = get().graphNodes.filter((n) => n.data.kind === "view").length;
    try {
      const res = await invoke<GraphRunResult>("graph_run", { graphJson });
      if (get()._graphRunId !== id) return; // a newer run superseded us
      const ran = new Set(res.diagnostics?.topoOrder ?? []);
      set({
        graphScopes: res.scopes ?? [],
        // flip live on AFTER scopes land so the charts mount with fresh data and
        // their reveal effect re-runs in streaming mode
        graphLive: live && (res.scopes?.length ?? 0) > 0,
        graphNodes: get().graphNodes.map((n) => ({
          ...n,
          data: {
            ...n.data,
            status: (ran.size === 0 || ran.has(n.id) ? "ok" : "idle") as NodeStatus,
            error: undefined,
          },
        })),
      });
      const traj = res.trajectory ?? null;
      set({ graphProgram: traj ? { traj, key, views } : null });
      if (traj && !hwOwnsPose(get())) {
        // the View sink drives the persistent GL preview via the playback clock
        // (unless an arm connected meanwhile: it owns the pose)
        set({ traj, simTraj: null, playhead: 0, playing: false });
        get()._applyTrajAt(0);
        get().play();
      } else {
        // no View sink in this graph — stop any stale clip from a previous run
        stopClock();
        set({ traj: null, simTraj: null, playing: false, playhead: 0 });
      }
    } catch (e) {
      if (get()._graphRunId !== id) return;
      set({ graphProgram: null });
      handleGraphError(e, get, set);
    }
  },
  async validateGraph() {
    const robot = get().robot;
    if (!robot) return;
    const graphJson = serializeGraph(get().graphNodes, get().graphEdges, get().graphName, robot.name);
    try {
      const diag = await invoke<Diagnostics>("graph_validate", { graphJson });
      const dec = decorateWithDiagnostics(get().graphNodes, get().graphEdges, diag);
      set({
        graphNodes: dec.nodes,
        graphEdges: dec.edges,
        graphBanner: diagnosticsOk(diag) ? "graph is valid ✓" : dec.banner,
      });
    } catch (e) {
      set({ graphBanner: String(e) });
    }
  },
  async saveGraph(name) {
    const robot = get().robot;
    if (!robot) return;
    const graphJson = serializeGraph(get().graphNodes, get().graphEdges, name, robot.name);
    try {
      await invoke("save_graph", { name, graphJson });
      set({ graphName: name });
      await get().refreshGraphList();
    } catch (e) {
      set({ graphBanner: String(e) });
    }
  },
  async loadGraph(name) {
    try {
      const graphJson = await invoke<string>("load_graph", { name });
      adoptGraphJson(graphJson, name, get, set);
    } catch (e) {
      set({ graphBanner: String(e) });
    }
  },
  async refreshGraphList() {
    try {
      const list = await invoke<string[]>("list_graphs");
      set({ graphSaved: list });
    } catch {
      // the backend command may be absent in some builds; leave the list as-is.
    }
  },
  async exportGraph(path) {
    const robot = get().robot;
    if (!robot) return;
    const graphJson = serializeGraph(get().graphNodes, get().graphEdges, get().graphName, robot.name);
    try {
      await invoke("save_graph_file", { path, graphJson });
      set({ graphBanner: null });
    } catch (e) {
      set({ graphBanner: String(e) });
    }
  },
  async importGraph(path) {
    try {
      const graphJson = await invoke<string>("load_graph_file", { path });
      // no name in the doc → fall back to the file stem (sans graph extension)
      const stem = (path.split(/[\\/]/).pop() ?? "").replace(/(\.caliper-graph)?\.json$/i, "");
      adoptGraphJson(graphJson, stem, get, set);
    } catch (e) {
      set({ graphBanner: String(e) });
    }
  },

  // ---- data mode (dataset browser) ----
  async openDataset(path) {
    set({ datasetLoading: true, datasetError: null });
    try {
      const summary = await invoke<DatasetSummary>("dataset_open", { path });
      // a fresh open resets everything (an open failure keeps the old dataset)
      adoptDatasetSummary(summary, null, get, set);
    } catch (e) {
      set({ datasetError: String(e) });
    } finally {
      set({ datasetLoading: false });
    }
  },
  async refreshDataset() {
    const ds = get().dataset;
    if (!ds || get().datasetLoading) return;
    const keep = get().datasetEpisode;
    set({ datasetLoading: true, datasetError: null });
    try {
      const summary = await invoke<DatasetSummary>("dataset_open", { path: ds.path });
      // the disk may have changed under us — series cache is stale by definition
      adoptDatasetSummary(summary, keep, get, set);
    } catch (e) {
      set({ datasetError: String(e) });
    } finally {
      set({ datasetLoading: false });
    }
  },
  async selectDatasetEpisode(i) {
    if (i === null) {
      set({ datasetEpisode: null, datasetSeries: null });
      return;
    }
    const ds = get().dataset;
    if (!ds || i < 0 || i >= ds.episodes.length) return;
    const cached = get()._datasetSeriesCache[i];
    set({ datasetEpisode: i, datasetSeries: cached ?? null });
    if (cached) return;
    const reqId = get()._datasetReqId + 1;
    set({ _datasetReqId: reqId });
    try {
      const series = await invoke<DatasetEpisodeSeries>("dataset_episode", {
        path: ds.path,
        episode: i,
        maxPoints: SERIES_MAX_POINTS,
      });
      // latest-wins: a newer select or a structural edit superseded this reply
      // (edits bump _datasetReqId too, so a stale series can't repopulate the cache)
      if (get()._datasetReqId !== reqId) return;
      set({
        datasetSeries: get().datasetEpisode === i ? series : get().datasetSeries,
        _datasetSeriesCache: { ...get()._datasetSeriesCache, [i]: series },
      });
    } catch (e) {
      if (get()._datasetReqId === reqId) set({ datasetError: String(e) });
    }
  },
  async replayEpisode(episode, frame) {
    const ds = get().dataset;
    if (!ds || get().datasetClipLoading) return; // one bake at a time
    // the plots and the table follow the robot (cached after the first fetch)
    if (get().datasetEpisode !== episode) void get().selectDatasetEpisode(episode);
    set({ datasetClipLoading: true });
    try {
      const clip = await invoke<SimTrajectoryDto>("dataset_episode_clip", {
        path: ds.path,
        episode,
      });
      // stale-guard, exactly like runDataDoctor's: any adopt (open/refresh/
      // edit) swapped the summary out from under the bake, and this clip was
      // baked from bytes that may not live at `episode` any more — drop it
      // silently, the user asked for a dataset that is no longer open
      if (get().dataset !== ds) return;
      if (hwOwnsPose(get())) return; // an arm connected meanwhile: it owns the pose
      // adopted exactly like every other rollout — one playback path
      stopClock();
      set({
        simTraj: clip,
        traj: null,
        datasetClip: episode,
        playhead: 0,
        playing: false,
        datasetError: null,
      });
      if (frame === undefined) {
        get()._applyTrajAt(0);
        get().play();
      } else {
        // a jump lands paused ON the frame asked for: the point is to LOOK
        get().seek(Math.min(Math.max(frame, 0) * clip.dt, clip.duration));
      }
    } catch (e) {
      // the backend refuses loudly (no robot, ndof mismatch, too long) — that
      // sentence is the useful one, so it goes straight into the Data banner
      set({ datasetError: String(e) });
    } finally {
      set({ datasetClipLoading: false });
    }
  },
  async viewFindingFrame(episode, frame) {
    if (replayingEpisode(get()) !== episode) {
      await get().replayEpisode(episode, frame);
      return;
    }
    const clip = get().simTraj;
    if (!clip) return;
    get().seek(Math.min(Math.max(frame, 0) * clip.dt, clip.duration));
  },
  async deleteDatasetEpisodes(episodes) {
    await datasetEdit("dataset_delete_episodes", { episodes }, null, get, set);
  },
  async splitDatasetEpisode(episode, frame) {
    await datasetEdit("dataset_split_episode", { episode, frame }, episode, get, set);
  },
  async mergeDatasetEpisodes(first, second) {
    await datasetEdit("dataset_merge_episodes", { first, second }, first, get, set);
  },
  async setDatasetTags(episode, tags) {
    const ds = get().dataset;
    if (!ds) return;
    try {
      const summary = await invoke<DatasetSummary>("dataset_set_tags", {
        path: ds.path,
        episode,
        tags,
      });
      // tags never move frames: keep the selection, the series and the cache
      set({ dataset: summary, datasetError: null });
    } catch (e) {
      set({ datasetError: String(e) });
    }
  },

  async runDataDoctor() {
    const ds = get().dataset;
    if (!ds || get().dataDoctorLoading) return;
    set({ dataDoctorLoading: true, datasetError: null });
    try {
      const dataDoctor = await invoke<DataDoctorReport>("dataset_doctor", { path: ds.path });
      // stale-guard: any adopt (open/refresh/edit) swapped the summary object
      // out from under us — the report described the OLD bytes, drop it
      if (get().dataset === ds) set({ dataDoctor });
    } catch (e) {
      set({ datasetError: String(e) });
    } finally {
      set({ dataDoctorLoading: false });
    }
  },
  clearDataDoctor() {
    set({ dataDoctor: null });
  },

  // ---- verdict viewers ----
  async openVerdict(path) {
    let text: string;
    try {
      text = await invoke<string>("read_verdict_file", { path });
    } catch (e) {
      // the backend's own reason (not .json, too big, unreadable) is the message
      set({ verdict: null, verdictError: String(e) });
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch (e) {
      set({ verdict: null, verdictError: `${path} is not valid JSON: ${String(e)}` });
      return;
    }
    const detected = detectVerdict(parsed);
    if (detected.kind === "unknown") {
      set({ verdict: null, verdictError: `not a caliper-learn verdict — ${detected.why}` });
      return;
    }
    set({ verdict: withVerdictPath(detected, path), verdictError: null });
  },
  clearVerdict() {
    set({ verdict: null, verdictError: null });
  },
}));

// (what the arm does, whatever is on screen)
useStore.subscribe((s, was) => {
  if (s.hw === was.hw && s.hwRunPlan === was.hwRunPlan && s.traj === was.traj) return;
  s.trialsWatch();
  // at the start of the plan it was on its way to: that plan (a hold that is over
  // starts nothing, however long the button stays down)
  if (s.hwRunPlan?.traj.then && hwRunView(s).state === "done" && !s.hw?.jog?.run?.running) void s.loadPlanAgain();
});

/// The store's verdict slice is the detected document PLUS where it came from.
/// Written as a switch rather than a spread so the kind↔doc correlation of the
/// discriminated union survives (a spread widens both halves independently).
function withVerdictPath(d: Detected, path: string): LoadedVerdict {
  switch (d.kind) {
    case "eval":
      return { kind: "eval", doc: d.doc, path };
    case "autopsy":
      return { kind: "autopsy", doc: d.doc, path };
    case "profile":
      return { kind: "profile", doc: d.doc, path };
    case "debug":
      return { kind: "debug", doc: d.doc, path };
  }
}

/// The active playback clip: a baked sim rollout takes precedence over a motion traj.
function activeClip(s: StudioState): TrajectoryDto | null {
  return s.simTraj ?? s.traj;
}

/// The episode currently loaded as the active clip, or null. Reads `datasetClip`
/// THROUGH the clip itself, so a gravity drop, a graph run, a mode switch or a
/// plain `clearTraj` invalidates it without anyone having to remember to.
export function replayingEpisode(s: StudioState): number | null {
  return s.simTraj?.kind === "episode" ? s.datasetClip : null;
}

// ---- robot adoption (module scope) ----

/// The store-side half of a successful robot load, shared by `loadRobot` and
/// `openTask`. The backend already HAS the robot in its app state (both commands
/// go through the one loader), so nothing here fetches it again: this resets the
/// per-robot state, lands the pose, and fires the usual follow-ups (FK, poses,
/// graph list, engine capability, background diagnosis of `path`).
///
/// `extra` overrides the reset — a task brings its own pose, props, mode and
/// task slice — and is applied in the SAME set(), so the FK refresh below sees
/// the final pose and there is exactly one round-trip.
async function adoptRobot(
  robot: RobotInfo,
  path: string,
  extra: Partial<StudioState>,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): Promise<void> {
  endHwNow(get, set); // a session belongs to the robot it connected on
  stopClock();
  set({
    robot,
    q: new Array(robot.ndof).fill(0),
    frames: [],
    report: null,
    ikOk: null,
    ikResidual: null,
    traj: null,
    simTraj: null,
    mode: "jog",
    playing: false,
    playhead: 0,
    poses: [],
    // any doctor verdict described the PREVIOUS file
    doctor: null,
    doctorPath: null,
    repairedFrom: null,
    // contact-sim state is per-robot (prop poses live in its workspace), and a
    // task is per-robot by definition — a hand-opened URDF is not the task's
    simEngine: "builtin",
    simProps: [],
    task: null,
    // live-drive state is ndof-bound
    liveTarget: [],
    liveJoint: 0,
    liveDriving: false,
    // a new robot invalidates the (ndof-bound) graph, and any run of it still
    // out (its result is for the robot before)
    _graphRunId: get()._graphRunId + 1,
    graphNodes: [],
    graphEdges: [],
    graphScopes: [],
    graphLive: false,
    graphProgram: null,
    graphBanner: null,
    graphName: "",
    ...extra,
  });
  await get().refreshFrames();
  await get().refreshPoses();
  void get().refreshGraphList();
  // engine availability is a build capability — fetch is cheap; a failure
  // (older backend without the command) degrades to builtin-only.
  void invoke<string[]>("sim_engines")
    .then((simEngines) => set({ simEngines }))
    .catch(() => set({ simEngines: ["builtin"] }));
  // background diagnosis: a load can SUCCEED while the doctor still finds
  // Errors (e.g. an unresolvable collision mesh = a silently dropped
  // collider) — those surface in the banner area; clean/warn stays quiet
  void get()._diagnoseUrdf(path, false);
}

// ---- dataset helpers (module scope) ----

/// Adopt a fresh DatasetSummary after an open/refresh/edit: episode indices may
/// have shifted, so the series cache is dropped and in-flight series replies are
/// invalidated (_datasetReqId bump). `select` re-selects a row when it still
/// exists (edits pass the surviving half; delete passes null).
function adoptDatasetSummary(
  summary: DatasetSummary,
  select: number | null,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): void {
  // a replay clip was baked from bytes an edit may just have moved (or
  // deleted): keeping it playing would show a take the dataset no longer has
  if (replayingEpisode(get()) !== null) {
    stopClock();
    set({ simTraj: null, datasetClip: null, playing: false, playhead: 0 });
  }
  set({
    dataset: summary,
    datasetError: null,
    datasetEpisode: null,
    datasetSeries: null,
    _datasetSeriesCache: {},
    _datasetReqId: get()._datasetReqId + 1,
    // the doctor report described the pre-edit bytes — force a fresh run
    dataDoctor: null,
  });
  if (select !== null && select >= 0 && select < summary.episodes.length) {
    void get().selectDatasetEpisode(select);
  }
}

/// Shared impl of the structural dataset edits (delete/split/merge): every one
/// takes the open dataset's path, returns the fresh re-list, and re-selects
/// `select`. Errors land in the panel banner; a missing dataset is a no-op.
async function datasetEdit(
  cmd: string,
  args: Record<string, unknown>,
  select: number | null,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): Promise<void> {
  const ds = get().dataset;
  if (!ds || get().datasetLoading) return;
  set({ datasetLoading: true, datasetError: null });
  try {
    const summary = await invoke<DatasetSummary>(cmd, { path: ds.path, ...args });
    adoptDatasetSummary(summary, select, get, set);
  } catch (e) {
    set({ datasetError: String(e) });
  } finally {
    set({ datasetLoading: false });
  }
}

// ---- graph helpers (module scope) ----

/// BFS reachability: returns true if `startId` can reach `goalId` via `edges`.
/// Used to detect cycles before accepting a new connection.
function canReach(startId: string, goalId: string, edges: CEdge[]): boolean {
  const visited = new Set<string>();
  const queue = [startId];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (cur === goalId) return true;
    if (visited.has(cur)) continue;
    visited.add(cur);
    for (const e of edges) {
      if (e.source === cur && !visited.has(e.target)) {
        queue.push(e.target);
      }
    }
  }
  return false;
}

let nodeSeq = 0;
function nextNodeId(kind: KindName): string {
  return `${kind}_${(nodeSeq++).toString(36)}`;
}

/// Clone nodes for Duplicate (⌘D): same kind, deep-copied params, freshly-minted
/// ids via `mint` (the store passes nextNodeId so the bumpNodeSeq uniqueness
/// invariant holds), +24/+24 px offset, marked selected so a chained ⌘D keeps
/// duplicating the copies. Edges are deliberately NOT cloned.
/// Pure; exported for unit testing.
export function duplicateNodes(sel: CNode[], mint: (kind: KindName) => string): CNode[] {
  return sel.map((n) => ({
    id: mint(n.data.kind),
    type: n.type,
    position: { x: n.position.x + 24, y: n.position.y + 24 },
    selected: true,
    data: {
      kind: n.data.kind,
      params: structuredClone(n.data.params),
      status: "idle" as NodeStatus,
    },
  }));
}

/// Adopt a loaded/imported GraphDoc JSON into the editor: parse (throws on a
/// malformed doc — callers catch into the banner), re-color edges by their
/// source out-port type (parseGraph leaves them bare), and re-seed the node-id
/// counter past the loaded ids. Shared by loadGraph (app-data) + importGraph (file).
function adoptGraphJson(
  graphJson: string,
  fallbackName: string,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): void {
  const ndof = get().robot?.ndof ?? 0;
  const parsed = parseGraph(graphJson, ndof);
  const colored = parsed.edges.map((e) => {
    const src = parsed.nodes.find((n) => n.id === e.source);
    const t = src && e.sourceHandle ? outPortType(src.data.kind, e.sourceHandle) : undefined;
    const color = t ? PORT_COLORS[t] : "#8a8f98";
    return { ...e, data: { color }, style: { stroke: color } };
  });
  bumpNodeSeq(parsed.nodes);
  set({
    graphNodes: parsed.nodes,
    graphEdges: colored,
    graphName: parsed.name || fallbackName,
    graphScopes: [],
    graphLive: false,
    graphBanner: null,
  });
}
/// After a load, advance the id counter past the loaded set to avoid collisions.
/// Ids are `${kind}_${seq.toString(36)}`; decode the base-36 suffix so we set
/// nodeSeq above every existing id rather than just adding a length offset
/// (the offset approach re-uses ids when loaded nodes outnumber prior mints).
function bumpNodeSeq(nodes: CNode[]): void {
  let maxSeq = -1;
  for (const n of nodes) {
    const idx = n.id.lastIndexOf("_");
    if (idx >= 0) {
      const v = parseInt(n.id.slice(idx + 1), 36);
      if (Number.isFinite(v) && v > maxSeq) maxSeq = v;
    }
  }
  if (maxSeq >= nodeSeq) nodeSeq = maxSeq + 1;
}

/// Build a short red-banner summary from validation diagnostics.
function buildBanner(diag: Diagnostics): string {
  const parts: string[] = [];
  if (diag.cycle.length) parts.push(`cycle: ${diag.cycle.join(" → ")}`);
  for (const e of diag.nodeErrors) parts.push(`${e.nodeId}: ${e.message}`);
  for (const e of diag.edgeErrors) parts.push(`edge #${e.edgeIndex}: ${e.message}`);
  const head = parts.slice(0, 4).join("  •  ");
  return parts.length > 4 ? `${head}  (+${parts.length - 4} more)` : head;
}

/// Mark nodes/edges with their diagnostic status + colors; returns the banner too.
function decorateWithDiagnostics(
  nodes: CNode[],
  edges: CEdge[],
  diag: Diagnostics,
): { nodes: CNode[]; edges: CEdge[]; banner: string | null } {
  const nodeErr = new Map<string, string>();
  for (const e of diag.nodeErrors) if (!nodeErr.has(e.nodeId)) nodeErr.set(e.nodeId, e.message);
  const inCycle = new Set(diag.cycle);
  const newNodes = nodes.map((n) => {
    const msg = nodeErr.get(n.id);
    const bad = msg !== undefined || inCycle.has(n.id);
    return {
      ...n,
      data: {
        ...n.data,
        status: (bad ? "error" : "idle") as NodeStatus,
        error: msg ?? (inCycle.has(n.id) ? "participates in a cycle" : undefined),
      },
    };
  });
  const badEdge = new Set(diag.edgeErrors.map((e) => e.edgeIndex));
  const newEdges = edges.map((e, i) => {
    const base = (e.data as { color?: string } | undefined)?.color ?? "#8a8f98";
    return { ...e, style: { ...(e.style ?? {}), stroke: badEdge.has(i) ? "#e5484d" : base } };
  });
  return { nodes: newNodes, edges: newEdges, banner: diagnosticsOk(diag) ? null : buildBanner(diag) };
}

/// Apply a `graph_run` rejection (serialized GraphError or a string) to the store.
function handleGraphError(
  e: unknown,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): void {
  // Tauri delivers graph_run Err as a plain JSON string; parse it first so the
  // validation / node branches below can actually fire.
  let err: { kind?: string; nodeId?: string; message?: string; diagnostics?: Diagnostics } | undefined;
  if (typeof e === "string") {
    try {
      err = JSON.parse(e) as typeof err;
    } catch {
      err = { message: e };
    }
  } else {
    err = e as typeof err;
  }
  if (err && err.kind === "validation" && err.diagnostics) {
    const dec = decorateWithDiagnostics(get().graphNodes, get().graphEdges, err.diagnostics);
    set({ graphNodes: dec.nodes, graphEdges: dec.edges, graphBanner: dec.banner ?? "validation failed" });
    return;
  }
  if (err && err.kind === "node" && err.nodeId) {
    const nid = err.nodeId;
    const msg = err.message ?? "node failed";
    set({
      graphNodes: get().graphNodes.map((n) => ({
        ...n,
        data: {
          ...n.data,
          status: (n.id === nid ? "error" : "idle") as NodeStatus,
          error: n.id === nid ? msg : undefined,
        },
      })),
      graphBanner: `node ${nid}: ${msg}`,
    });
    return;
  }
  set({
    graphNodes: get().graphNodes.map((n) => ({
      ...n,
      data: { ...n.data, status: "idle" as NodeStatus },
    })),
    graphBanner: String((err && err.message) || e),
  });
}

// playback analysis throttle: the last baked frame index (and clip) we analyzed,
// so _applyTrajAt re-runs analyze only when the frame/clip changes, not every tick.
let lastAnalyzedK = -1;
let lastAnalyzedClip: TrajectoryDto | null = null;

// rAF-coalesced refresh so a slider drag fires at most one FK invoke per frame.
let pending = false;
function scheduleRefresh(get: () => StudioState) {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    void get().refreshFrames();
  });
}

// ---- recent-URDF persistence (localStorage) ----
const RECENT_KEY = "caliper.recentUrdfs";
const RECENT_CAP = 8;

/// Pure recents update: `path` moves to the front, de-duped, capped at `cap`.
/// Most-recent-first. Exported for unit testing.
export function mergeRecent(list: string[], path: string, cap = RECENT_CAP): string[] {
  return [path, ...list.filter((p) => p !== path)].slice(0, cap);
}

function persistRecents(list: string[]): void {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(list));
  } catch {
    // storage unavailable (private mode / quota) — recents stay in-memory only.
  }
}

/// Drop recents whose file no longer exists, via the backend `path_exists` probe.
/// On a probe error (e.g. command absent) the entry is KEPT, so a transient IPC
/// failure never wipes the list.
async function pruneMissingRecents(
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): Promise<void> {
  const list = get().recentUrdfs;
  if (list.length === 0) return;
  const alive = await Promise.all(
    list.map((p) => invoke<boolean>("path_exists", { path: p }).catch(() => true)),
  );
  const kept = list.filter((_, i) => alive[i]);
  if (kept.length !== list.length) {
    set({ recentUrdfs: kept });
    persistRecents(kept);
  }
}

// ---- policy connect form persistence (localStorage) ----
// Deliberately its OWN key rather than a field of the session below: a python
// environment and a checkpoint outlive the robot, the mode and the pose that
// session describes, and re-typing two absolute paths per app start is exactly
// the friction this feature exists to remove.
const POLICY_KEY = "caliper.policyForm";

/** the form has been read back once; a remount must not retype it */
let policyFormHydrated = false;

/** The remembered connect form, or empty strings when there is nothing stored
 *  (or storage is unavailable — the form simply starts blank then). */
function readPolicyForm(): { policyPython: string; policyCkpt: string; policyDevice: string } {
  const blank = { policyPython: "", policyCkpt: "", policyDevice: "" };
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(POLICY_KEY) ?? "null");
    if (typeof raw !== "object" || raw === null) return blank;
    const o = raw as Record<string, unknown>;
    const str = (v: unknown) => (typeof v === "string" ? v : "");
    return {
      policyPython: str(o.python),
      policyCkpt: str(o.ckpt),
      policyDevice: str(o.device),
    };
  } catch {
    return blank;
  }
}

function persistPolicyForm(python: string, ckpt: string, device: string): void {
  try {
    localStorage.setItem(POLICY_KEY, JSON.stringify({ python, ckpt, device }));
  } catch {
    // storage unavailable (private mode / quota) — the form stays in-memory.
  }
}

// ---- session persistence (localStorage) ----
const SESSION_KEY = "caliper.session";

/** The restorable slice of a working session: which robot, which mode, what
 *  pose — and the task file, when one was open (reopening it restores its
 *  robot, scene and success predicate as saved in that file). */
export interface Session {
  urdfPath: string;
  mode: StudioMode;
  q: number[];
  taskPath?: string;
}

/** Runtime mirror of the StudioMode union (validateSession checks against it). */
const STUDIO_MODES: readonly StudioMode[] = ["jog", "motion", "simulate", "graph", "data"];

/// Pure shape-check of a stored session: urdfPath a non-empty string, mode a
/// real StudioMode, q an array of finite numbers. Anything else → null and the
/// caller falls back to the default startup load. A malformed taskPath only
/// drops the task (an older session never had one). Exported for unit testing.
export function validateSession(raw: unknown): Session | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const o = raw as Record<string, unknown>;
  if (typeof o.urdfPath !== "string" || o.urdfPath.length === 0) return null;
  if (typeof o.mode !== "string" || !(STUDIO_MODES as readonly string[]).includes(o.mode)) {
    return null;
  }
  if (!Array.isArray(o.q) || !o.q.every((v) => typeof v === "number" && Number.isFinite(v))) {
    return null;
  }
  const sess: Session = { urdfPath: o.urdfPath, mode: o.mode as StudioMode, q: o.q as number[] };
  if (typeof o.taskPath === "string" && o.taskPath.length > 0) sess.taskPath = o.taskPath;
  return sess;
}

/// Clamp each joint value into its `[lo, hi]` limit (null = unbounded joint).
/// Pure; exported for unit testing.
export function clampQ(q: number[], limits: ([number, number] | null)[]): number[] {
  return q.map((v, i) => {
    const lim = limits[i];
    return lim ? Math.min(Math.max(v, lim[0]), lim[1]) : v;
  });
}

/// Decide what a validated session may still restore onto the robot that
/// ACTUALLY loaded: q only when its length matches ndof (clamped to the joint
/// limits), mode only when valid for this robot (simulate needs inertia).
/// A mismatch nulls that field — never an error. Pure; exported for testing.
export function sessionRestorePlan(
  sess: Session,
  robot: RobotInfo,
): { q: number[] | null; mode: StudioMode | null } {
  return {
    q: sess.q.length === robot.ndof ? clampQ(sess.q, robot.limits) : null,
    mode: sess.mode === "simulate" && !robot.hasInertia ? null : sess.mode,
  };
}

/// Parse + validate the stored session; any storage/JSON/shape failure → null.
function readSession(): Session | null {
  try {
    return validateSession(JSON.parse(localStorage.getItem(SESSION_KEY) ?? "null"));
  } catch {
    return null;
  }
}

/// The state worth saving right now, or null when there is nothing durable:
/// no robot loaded, or playback owns q (a mid-clip pose is transient — the
/// last settled pose stays persisted instead).
export function sessionSnapshot(s: StudioState): Session | null {
  if (!s.robot || !s.urdfPath || s.playing) return null;
  const snap: Session = { urdfPath: s.urdfPath, mode: s.mode, q: s.q };
  if (s.task) snap.taskPath = s.task.path;
  return snap;
}

let sessionTimer: ReturnType<typeof setTimeout> | undefined;
let lastSessionJson: string | null = null;

/** Write the session now (cancelling a pending debounced write) — called
 *  before an update relaunch, which can end the process before "pagehide". */
export function flushSession(): void {
  clearTimeout(sessionTimer);
  writeSession();
  flushDraft();
}

function writeSession(): void {
  const snap = sessionSnapshot(useStore.getState());
  if (!snap) return;
  const json = JSON.stringify(snap);
  if (json === lastSessionJson) return; // unchanged since the last write
  lastSessionJson = json;
  try {
    localStorage.setItem(SESSION_KEY, json);
  } catch {
    // storage unavailable (private mode / quota) — resume degrades gracefully.
  }
}

// Debounced writer: any change to the restorable slice schedules one write
// ~500 ms after the burst settles (a slider drag collapses to a single write).
useStore.subscribe((s, prev) => {
  if (
    s.urdfPath === prev.urdfPath &&
    s.mode === prev.mode &&
    s.q === prev.q &&
    s.task === prev.task
  ) {
    return;
  }
  if (!sessionSnapshot(s)) return;
  clearTimeout(sessionTimer);
  sessionTimer = setTimeout(writeSession, 500);
});

// Final flush on the way out, so a quit right after a jog still lands.
if (typeof window !== "undefined") {
  window.addEventListener("pagehide", writeSession);
  window.addEventListener("beforeunload", writeSession);
}

// ---- draft persistence (localStorage) ----
// Props and graphs are only saved when the user saves them; without this, an
// unsaved scene or graph was lost on quit or relaunch. The draft mirrors the
// current workspace and is restored only onto the same robot (and task).
const DRAFT_KEY = "caliper.draft";

/** Unsaved workspace edits: the sim props and the graph, tied to the robot
 *  (and task file) they were made on. */
export interface Draft {
  urdfPath: string;
  taskPath?: string;
  props: SimProp[];
  /** `serializeGraph` output; absent when the canvas is empty */
  graphJson?: string;
  graphName: string;
}

const PROP_KINDS: readonly PropKind[] = ["box", "sphere", "cylinder"];

function finiteTuple(v: unknown, n: number): boolean {
  return (
    Array.isArray(v) &&
    v.length === n &&
    v.every((x) => typeof x === "number" && Number.isFinite(x))
  );
}

function finiteOrAbsent(v: unknown): boolean {
  return v == null || (typeof v === "number" && Number.isFinite(v));
}

function validProp(p: unknown): p is SimProp {
  if (typeof p !== "object" || p === null || Array.isArray(p)) return false;
  const o = p as Record<string, unknown>;
  return (
    typeof o.name === "string" &&
    o.name.length > 0 &&
    typeof o.kind === "string" &&
    (PROP_KINDS as readonly string[]).includes(o.kind) &&
    finiteTuple(o.pos, 3) &&
    (o.halfExtents == null || finiteTuple(o.halfExtents, 3)) &&
    finiteOrAbsent(o.radius) &&
    finiteOrAbsent(o.length) &&
    finiteOrAbsent(o.mass) &&
    (o.quat == null || finiteTuple(o.quat, 4)) &&
    (o.rgba == null || finiteTuple(o.rgba, 4)) &&
    (o.material === undefined || (typeof o.material === "object" && o.material !== null))
  );
}

/// Pure shape-check of a stored draft; anything malformed → null (nothing is
/// restored). Exported for unit testing.
export function validateDraft(raw: unknown): Draft | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const o = raw as Record<string, unknown>;
  if (typeof o.urdfPath !== "string" || o.urdfPath.length === 0) return null;
  if (!Array.isArray(o.props) || !o.props.every(validProp)) return null;
  if (typeof o.graphName !== "string") return null;
  if (o.graphJson !== undefined && typeof o.graphJson !== "string") return null;
  if (o.taskPath !== undefined && (typeof o.taskPath !== "string" || o.taskPath.length === 0)) {
    return null;
  }
  const d: Draft = { urdfPath: o.urdfPath, props: o.props as SimProp[], graphName: o.graphName };
  if (o.taskPath !== undefined) d.taskPath = o.taskPath as string;
  if (o.graphJson !== undefined) d.graphJson = o.graphJson as string;
  return d;
}

/// The draft worth saving right now, or null with no robot loaded.
export function draftSnapshot(s: StudioState): Draft | null {
  if (!s.robot || !s.urdfPath) return null;
  const d: Draft = { urdfPath: s.urdfPath, props: s.simProps, graphName: s.graphName };
  if (s.task) d.taskPath = s.task.path;
  if (s.graphNodes.length) {
    d.graphJson = serializeGraph(s.graphNodes, s.graphEdges, s.graphName, s.robot.name);
  }
  return d;
}

function readDraft(): Draft | null {
  try {
    return validateDraft(JSON.parse(localStorage.getItem(DRAFT_KEY) ?? "null"));
  } catch {
    return null;
  }
}

/// Put a stored draft back, when it was made on the workspace that is open
/// now: same URDF, same task file (or none). A graph that no longer parses for
/// this robot is dropped, not half-applied.
function restoreDraft(get: () => StudioState, set: (p: Partial<StudioState>) => void): void {
  const d = readDraft();
  const st = get();
  if (!d || !st.robot || st.error || st.urdfPath !== d.urdfPath) return;
  if ((d.taskPath ?? null) !== (st.task?.path ?? null)) return;
  set({ simProps: d.props });
  if (d.graphJson) {
    try {
      adoptGraphJson(d.graphJson, d.graphName, get, set);
    } catch {
      // stale/broken draft graph: keep the empty canvas
    }
  }
}

// Off until the startup restore has run: the robot load that precedes it
// resets props and graph, and saving that would overwrite the draft.
let draftArmed = false;
let draftTimer: ReturnType<typeof setTimeout> | undefined;
let lastDraftJson: string | null = null;

function writeDraft(): void {
  if (!draftArmed) return;
  const d = draftSnapshot(useStore.getState());
  if (!d) return;
  const json = JSON.stringify(d);
  if (json === lastDraftJson) return;
  lastDraftJson = json;
  try {
    localStorage.setItem(DRAFT_KEY, json);
  } catch {
    // storage unavailable — drafts degrade to "not kept", as before
  }
}

/** Write the draft now (cancelling a pending debounced write). */
export function flushDraft(): void {
  clearTimeout(draftTimer);
  writeDraft();
}

useStore.subscribe((s, prev) => {
  if (
    s.simProps === prev.simProps &&
    s.graphNodes === prev.graphNodes &&
    s.graphEdges === prev.graphEdges &&
    s.graphName === prev.graphName &&
    s.task === prev.task &&
    s.urdfPath === prev.urdfPath
  ) {
    return;
  }
  if (!draftArmed) return;
  clearTimeout(draftTimer);
  draftTimer = setTimeout(writeDraft, 800);
});

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", writeDraft);
  window.addEventListener("beforeunload", writeDraft);
}

/** Test helper: arm or disarm draft saving and forget the last write. */
export function _setDraftArmed(on: boolean): void {
  draftArmed = on;
  lastDraftJson = null;
}

// ---- test-only exports (no runtime behaviour change) ----
// These expose pure internal helpers so unit tests can drive them directly
// without going through the full Zustand store or the Tauri IPC boundary.
export { handleGraphError, bumpNodeSeq, canReach };
/** Reset the module-level node-id sequence counter to 0 (test helper only). */
export function _resetNodeSeq(): void {
  nodeSeq = 0;
}

// ---- trajectory playback clock (performance.now-driven; baked frames only) ----
let rafId = 0;
let t0 = 0;
let base = 0;
function stopClock() {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
}
/** A plan for the connected arm, from its reading to `goal`: a joint move with
 *  the gripper held where it is (a run drives the arm joints only), or a way
 *  around where that move breaks the rules a load checks. It never
 *  moves the 3D arm, which stays the real one: it plays as a preview, then is
 *  loaded to run (hwRunLoad). Dropped if it lands on another arm or after the
 *  arm stopped taking plans. */
// Plans for the arm asked for, in order: only the newest one's reply is shown
// and loaded (an older one landing after it would take the screen, and the
// arm, from the plan last asked for).
let armPlanSeq = 0;

/** `traj` with joint `j` at `v` in every sample (its frames as they were). */
function withJoint(traj: TrajectoryDto, j: number, v: number): TrajectoryDto {
  return { ...traj, q: traj.q.map((q) => q.map((x, i) => (i === j ? v : x))) };
}

/** Show `from`, a path that starts where it says and not where the arm is, and load
 *  it on the arm of session `sid`, unless another plan than `seq` was asked for. */
async function loadOnArm(
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
  { seq, sid }: { seq: number; sid: number },
  from: TrajectoryDto,
) {
  // a plan or program asked for meanwhile, a calibration begun, or the arm gone
  // (or another session's): not this one
  const mine = () => get().hwArmPlanning?.seq === seq && get().hw?.sessionId === sid && hwArmPlans(get());
  const drop = () => {
    if (get().hwArmPlanning?.seq === seq) set({ hwArmPlanning: null });
  };
  if (!mine()) return drop();
  const drive = planDrive(from);
  // a gripper it does not drive stays where it is (the session gives it no
  // goal): its value in the program is the arm's, or the start check would
  // refuse a gripper the program never moves, and Go to leaves it; the
  // preview's frames are made again for it, so the ghost's jaw is the arm's
  const g = get().q[GRIPPER];
  let traj = from;
  if (drive[GRIPPER] === false && from.q.some((q) => q[GRIPPER] !== g)) {
    traj = withJoint(from, GRIPPER, g);
    try {
      traj = { ...traj, frames: await invoke<TrajectoryDto["frames"]>("trajectory_frames", { qs: traj.q }) };
    } catch {
      // kept: only the jaw's frames differ, and the samples loaded are right
    }
    if (!mine()) return drop();
  }
  stopClock();
  set({ traj, simTraj: null, playhead: 0, playing: false, hwArmPlanning: null });
  get().play();
  await get().hwRunLoad(traj, drive);
}

/** Episode `episode` of the open dataset `dataset` as a plan. */
async function replayOf(dataset: number, episode: number): Promise<TrajectoryDto> {
  const traj = await invoke<TrajectoryDto>("rec_replay", { dataset, episode });
  return { ...traj, episode: { index: episode, task: "", ...traj.episode, dataset } };
}

/** The plan on the arm, or the one it leads to, to be loaded or led to again. An
 *  episode is read anew: its dataset may be closed by now, or the arm calibrated
 *  since, and its angles are not this arm's any more. Null when it is refused (the
 *  plan is then too, and says why), or when something else was asked for meanwhile. */
async function planAnew(get: () => StudioState, set: (p: Partial<StudioState>) => void): Promise<TrajectoryDto | null> {
  const plan = get().hwRunPlan;
  const sid = get().hw?.sessionId;
  if (!plan || sid === undefined) return null;
  const traj = plan.traj.then ?? plan.traj;
  const of = traj.episode;
  if (of?.dataset === undefined) return traj;
  const seq = ++armPlanSeq;
  set({ hwArmPlanning: { seq, sessionId: sid } });
  const mine = () => get().hwArmPlanning?.seq === seq && seq === armPlanSeq && get().hwRunPlan?.id === plan.id;
  let made: TrajectoryDto | null = null;
  try {
    const read = await replayOf(of.dataset, of.index);
    if (mine()) made = read;
  } catch (e) {
    if (mine()) set({ hwRunPlan: { ...get().hwRunPlan!, status: "refused", why: String(e) } });
  }
  if (get().hwArmPlanning?.seq === seq) set({ hwArmPlanning: null });
  return made;
}

async function planForArm(
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
  goal: number[],
  then?: TrajectoryDto,
) {
  const s = get();
  if (!hwArmPlans(s) || goal.length !== s.q.length) return;
  const sid = s.hw!.sessionId;
  const seq = ++armPlanSeq;
  const qStart = s.q.slice();
  // the arm joints; the gripper stays, as with Go to, but on the way to the start of
  // a plan that uses it (it may end closed, and begin open)
  const drive = then ? planDrive(then) : qStart.map((_, i) => i !== GRIPPER);
  const qGoal = goal.map((v, i) => (drive[i] ? v : qStart[i]));
  // the plan on screen is not the one asked for now: Run is off while this
  // one is made (a way around takes seconds; a run under way stops), and
  // this one's refusal is said on it
  set({ hwArmPlanning: { seq, sessionId: sid } });
  // this one's, still: not since replaced, nor dropped (the arm can no longer
  // jog), nor for another session
  const mine = () => get().hwArmPlanning?.seq === seq && seq === armPlanSeq && get().hw?.sessionId === sid;
  // not shown (asked for over, the arm stopped taking plans): Run as it was
  const drop = () => {
    if (get().hwArmPlanning?.seq === seq) set({ hwArmPlanning: null });
  };
  try {
    // the straight move, or a way around under the rules its load checks
    const made = await invoke<TrajectoryDto>("plan_for_arm", { req: { qStart, qGoal, drive, sessionId: sid } });
    if (!mine() || !hwArmPlans(get())) return drop();
    const traj = then ? { ...made, then } : made;
    stopClock();
    // a refusal said for an earlier one goes with it
    set({ traj, simTraj: null, playhead: 0, playing: false, hwArmPlanning: null, error: null });
    get().play();
    await get().hwRunLoad(traj, planDrive(traj));
  } catch (e) {
    if (!mine() || !hwArmPlans(get())) return drop();
    const cur = get().hwRunPlan;
    if (then && cur) {
      // the plan it leads to is still on the arm, and still off its start
      // (Deck's NO_WAY)
      const refusal = `no way to its start: ${String(e)}`;
      set({ hwArmPlanning: null, hwRunPlan: { ...cur, refusal } });
      return;
    }
    set({
      hwArmPlanning: null,
      error: String(e),
      ...(cur ? { hwRunPlan: { ...cur, status: "refused", why: String(e) } } : {}),
    });
  }
}

function tick(get: () => StudioState, set: (p: Partial<StudioState>) => void) {
  const traj = activeClip(get());
  const playing = get().playing;
  if (!traj || !playing) {
    rafId = 0;
    return;
  }
  const t = base + (performance.now() - t0) / 1000;
  if (t >= traj.duration) {
    set({ playhead: traj.duration, playing: false });
    get()._applyTrajAt(traj.duration);
    rafId = 0;
    return;
  }
  set({ playhead: t });
  get()._applyTrajAt(t);
  rafId = requestAnimationFrame(() => tick(get, set));
}

// ---- live-session stream coalescer (event-driven; deliberately SEPARATE from
// the playback clock above: nothing here is baked and there is no timeline to
// advance — the backend pushes state and this only rate-limits it to a frame) ----
let liveRafId = 0;
/** the newest un-applied "live://state" payload; REPLACED, never queued */
let liveLatest: LiveStateEvent | null = null;
/** unlisten handles for the two live channels (empty = not subscribed) */
let liveUnlisten: UnlistenFn[] = [];
/** set synchronously so a second subscribeLive can't race the awaits */
let liveSubscribed = false;
/** live_start invokes awaiting a reply — lets events that beat it be stashed */
let liveStartsInFlight = 0;
/** the stream has confirmed the running take (see liveRecPatch's `armed`) */
let liveRecArmed = false;
/** a live_record_stop is out: the take is ending because WE asked it to */
let liveRecStopping = false;
/** unlisten handle for "live://policy" (empty = not subscribed). Separate from
 *  `liveUnlisten` so a build/backend that never emits the channel cannot make
 *  `subscribeLive` — and with it every live session — fail; it dies with the
 *  live stream all the same (`stopLiveStream` drops it). */
let policyUnlisten: UnlistenFn[] = [];
/** set synchronously so a second subscribePolicy can't race the await */
let policySubscribed = false;
/** connect attempts, newest wins: a reply whose attempt was superseded (a
 *  stop, a terminal event, another connect) is dropped rather than adopted */
let policyAttempt = 0;

async function subscribeLive(
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): Promise<void> {
  if (liveSubscribed) return;
  liveSubscribed = true;
  try {
    // one at a time, each handle banked the moment it resolves: registering
    // both in parallel would strand the first listener when the second throws
    // (nothing would hold its unlisten, and the channel would stay live for
    // the rest of the process)
    liveUnlisten.push(
      await listen<LiveStateEvent>("live://state", (e) => onLiveState(e.payload, get, set)),
    );
    liveUnlisten.push(
      await listen<LiveEndedEvent>("live://ended", (e) => onLiveEnded(e.payload, get, set)),
    );
  } catch (e) {
    stopLiveStream(); // unlistens whatever DID register, and clears the guard
    throw e;
  }
}

/** Register the policy channel (idempotent). Its handle rides `policyUnlisten`
 *  and `stopLiveStream` drops it, so the subscription lives exactly as long as
 *  the session the policy is attached to. */
async function subscribePolicy(
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): Promise<void> {
  if (policySubscribed) return;
  policySubscribed = true;
  try {
    policyUnlisten.push(
      await listen<LivePolicyEvent>("live://policy", (e) => onLivePolicy(e.payload, get, set)),
    );
  } catch (e) {
    stopPolicyStream();
    throw e;
  }
}

/** "live://policy": the handshake landing, and the ONE terminal event that
 *  ends a drive. A terminal event is the only notice a policy died on its own
 *  (a crashed child, a checkpoint the runner choked on halfway), so it — not a
 *  command — is what clears the slice. */
function onLivePolicy(
  ev: LivePolicyEvent,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): void {
  if (classifyPolicyEvent(get().live, ev.sessionId) === "drop") return;
  const cur = get().livePolicy;
  if (ev.state === "driving") {
    // a stop raced the handshake, or the reply already painted it
    if (!cur || cur.state === "driving") return;
    set({ livePolicy: { ...cur, state: "driving", policyType: ev.detail ?? cur.policyType } });
    return;
  }
  // terminal either way: the child is gone, and a reply still in flight for
  // this attempt describes a policy that is no longer running
  policyAttempt += 1;
  const patch: Partial<StudioState> = { livePolicy: null };
  // "stopped" is what a stopPolicy (or a session end) looks like from here —
  // quiet by design. "error" is not: its detail carries the child's stderr.
  if (ev.state === "error") patch.error = `policy stopped — ${ev.detail ?? "no detail"}`;
  set(patch);
}

function onLiveState(
  ev: LiveStateEvent,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
) {
  if (classifyLiveState(get().live, ev.sessionId, liveStartsInFlight) === "drop") return;
  liveLatest = ev; // latest-wins: an unflushed older event is simply overwritten
  scheduleLiveFlush(get, set);
}

function onLiveEnded(
  ev: LiveEndedEvent,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
) {
  const cur = get().live;
  // an end for a session we already replaced (or never had) says nothing about
  // the one running now — the "superseded" end of a restarted session arrives
  // exactly this way, and so does the end of a session `endLiveNow` already
  // tore down (cur is null then, with no start in flight)
  if (cur ? ev.sessionId < cur.sessionId : liveStartsInFlight === 0) return;
  teardownLive(ev.reason, get, set);
}

/** THE live-session teardown: stream off, slice cleared, the dataset the take
 *  wrote left reachable. Every way a session can end lands here — the
 *  "live://ended" event above, a `live_stop` that could not be delivered, and
 *  the synchronous end `endLiveNow` forces — so there is one description of
 *  what "no session" means rather than three that drift apart. */
function teardownLive(
  reason: string,
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): void {
  const rec = get().liveRec;
  stopLiveStream();
  set({
    ...liveEndedPatch(reason),
    liveTarget: [],
    liveDriving: false,
    // a policy is attached to ONE session and the backend takes its child down
    // with it, so there is nothing left to stop and nothing left to show
    livePolicy: null,
    // the backend finalizes an open dataset when the session ends, so what it
    // wrote is a real dataset — keep the path reachable instead of dropping it
    liveRec: null,
    liveRecHint: rec?.recording ? "the session ended — the running take was discarded" : null,
    liveRecDone:
      rec && rec.episodesSaved > 0 ? { root: rec.root, episodes: rec.episodesSaved } : null,
  });
}

/** End the session NOW, because the thing it belongs to is going away: a new
 *  robot, a new task, a mode that is not simulate. `live_stop` still goes out,
 *  but the slice cannot wait for its "live://ended" reply — every frame in
 *  between is one the drive loop spends pairing the OLD session (its ndof, its
 *  props) with the NEW robot. The late event is a no-op by construction: the
 *  listeners are already gone, and onLiveEnded's stale filter drops it even if
 *  a fresh subscribe has brought them back. */
function endLiveNow(get: () => StudioState, set: (p: Partial<StudioState>) => void): void {
  if (!get().live && !liveSubscribed) return;
  teardownLive("stopped", get, set);
  // fire-and-forget, and deliberately quiet: this end is a side effect of the
  // load/mode change the human actually asked for, and the caller's own set()
  // is about to repaint the banner anyway
  void invoke("live_stop").catch(() => {});
}

function scheduleLiveFlush(get: () => StudioState, set: (p: Partial<StudioState>) => void) {
  if (!liveRafId) liveRafId = requestAnimationFrame(() => flushLive(get, set));
}

/** One frame's worth of streamed state AND of human input → one set().
 *
 *  This is the single per-frame rendezvous of the live session: the newest
 *  streamed event lands, then `driveLive` folds every input source (held jog
 *  keys, gamepad, slider/gizmo edits) into ONE hold target and sends at most
 *  one live_set_target. While a session is up the loop free-runs at frame rate
 *  rather than waiting on the stream — a frozen session emits no state events
 *  at all, and the gamepad still has to be polled to unfreeze it. */
function flushLive(get: () => StudioState, set: (p: Partial<StudioState>) => void) {
  liveRafId = 0;
  const cur = get().live;
  const ev = liveLatest;
  let patch: Partial<StudioState> = {};
  switch (liveFlushFate(cur, ev)) {
    case "apply": {
      liveLatest = null;
      // bump _reqId exactly like _applyTrajAt does: an in-flight get_frames or
      // solve_ik reply must not clobber the pose this event just installed
      const p = liveStatePatch(cur!, ev!);
      // an event emitted before our last live_gripper still reports the old
      // intent — hold ours until the stream catches up
      const grip = reconcileGripper(p.live.gripperState, liveGripIntent);
      if (grip.settled) liveGripIntent = null;
      if (grip.state !== p.live.gripperState) p.live = { ...p.live, gripperState: grip.state };
      patch = { ...p, _reqId: get()._reqId + 1 };
      // the backend's own view of the hold target is authoritative only while
      // we have none of our own (session start, and after a reset) — and while
      // a POLICY is writing it, which is every frame: without the re-seed the
      // mirror would still hold the pose the human left, and the first nudge
      // after connecting would yank every other joint back to it
      if (
        get().livePolicy?.state === "driving" ||
        !liveTargetMirror ||
        liveTargetMirror.length !== ev!.target.length
      ) {
        liveTargetMirror = ev!.target.slice();
        patch.liveTarget = liveTargetMirror;
      } else {
        const synced = adoptStreamedGripperSlot(cur!.gripper, grip.state, ev!.target);
        if (synced) patch.liveTarget = synced;
      }
      liveTipActual = ev!.tip;
      applyLiveRec(ev!, get, patch);
      break;
    }
    case "keep":
      // the owning session is still being adopted (live_start reply in flight);
      // startLive re-schedules too, but keep trying so no frame is dropped
      scheduleLiveFlush(get, set);
      return; // nothing to drive until the session it describes is ours
    case "drop":
      liveLatest = null;
      break;
  }
  const drive = driveLive(get, set);
  const merged = { ...patch, ...drive };
  if (Object.keys(merged).length > 0) set(merged);
  if (get().live) scheduleLiveFlush(get, set); // free-run for as long as it lives
}

/** Fold the event's recording fields into the frame's patch. A take can end
 *  with no command behind it — `live_reset` auto-discards it and a rejected
 *  frame kills it — so this transition IS the notification. */
function applyLiveRec(
  ev: LiveStateEvent,
  get: () => StudioState,
  patch: Partial<StudioState>,
): void {
  const prev = get().liveRec;
  const { rec, discarded } = liveRecPatch(prev, ev, liveRecArmed && !liveRecStopping);
  if (ev.recording) liveRecArmed = true;
  if (rec !== prev) patch.liveRec = rec;
  if (discarded) {
    // one-shot by construction: the slice is not `recording` any more
    liveRecArmed = false;
    patch.liveRecHint = "take discarded — a reset or a write error ended it";
  }
}

// ---- live input drive (keyboard · gamepad · sliders · gizmo) ----
// Every source writes into module state here and the per-frame step above
// reconciles them, so there is exactly ONE rAF and one invoke per frame no
// matter how many inputs move at once.

/** jog keys currently held (App's keydown/keyup feed this through the store) */
const livePressed = new Set<string>();
/** the hold target we believe the backend has; null = re-seed from the stream */
let liveTargetMirror: number[] | null = null;
/** a target edit from a slider or an IK reply, waiting for the next frame */
let livePending: number[] | null = null;
/** cartesian tip goal while the pad's sticks are pushed (URDF world, m) */
let liveTipGoal: [number, number, number] | null = null;
/** the tip the stream last reported — where a fresh tip goal starts from */
let liveTipActual: [number, number, number] | null = null;
/** previous frame's pad button state, for press-edge detection */
let livePrevButtons: boolean[] = [];
/** one tip-drive IK solve in flight (a second would only fight it) */
let liveIkBusy = false;
/** the tip pose asked for WHILE that solve was out — run last, latest wins */
let liveIkPending: Mat4 | null = null;
/** the last live_gripper intent we sent, until the stream reports it back */
let liveGripIntent: boolean | null = null;
/** performance.now() of the previous drive step — the integrators' dt */
let liveDriveT = 0;
/** performance.now() of the last target change (the "driving" indicator) */
let liveDriveAt = 0;
/** last live_set_target rejection already banner'd (identical ones dedupe) */
let liveDriveErr: string | null = null;

/** Teach the drive loop's target vectors the jaw slot a just-accepted
 *  `live_gripper` moved. `live_set_target` overwrites the WHOLE vector, so a
 *  mirror still holding the pre-toggle jaw value would have the very next
 *  slider / key / stick motion silently re-open a closed gripper. Returns the
 *  store patch when the mirror moved, so the jaw's own slider follows too. */
function syncGripperSlot(ch: GripperInfo, closed: boolean): Partial<StudioState> {
  const v = closed ? ch.closedTarget : ch.openTarget;
  // a slider edit queued for this frame carries the old jaw value as well
  livePending = withSlot(livePending, ch.index, v);
  const next = withSlot(liveTargetMirror, ch.index, v);
  if (next === liveTargetMirror) return {};
  liveTargetMirror = next;
  return { liveTarget: next! };
}

/** Belt-and-braces to the above: re-seed the jaw slot from the stream, which
 *  sees BOTH writers of the hold target. Two gates keep it from fighting the
 *  human — the intent must be one the stream has caught up on (an unsettled
 *  command still owns the slot, see reconcileGripper), and the value must be
 *  one `live_gripper` itself writes; any other value in that slot is a jog of
 *  the jaw joint echoing back to us a frame late. Returns the new mirror, or
 *  null when nothing moved. */
function adoptStreamedGripperSlot(
  ch: GripperInfo | null,
  st: GripperState | null,
  streamed: number[],
): number[] | null {
  if (!ch || !st || liveGripIntent !== null || !liveTargetMirror) return null;
  if (ch.index >= streamed.length || ch.index >= liveTargetMirror.length) return null;
  const want = st.closed ? ch.closedTarget : ch.openTarget;
  if (streamed[ch.index] !== want) return null;
  // …and a jaw the human is driving BY HAND (a slider, a jog) holds a value
  // neither end of the channel: that one is not the gripper command's to move
  const mine = liveTargetMirror[ch.index];
  if (mine !== ch.openTarget && mine !== ch.closedTarget) return null;
  const next = withSlot(liveTargetMirror, ch.index, want);
  if (next === liveTargetMirror) return null;
  liveTargetMirror = next;
  return next;
}

/** The first connected gamepad, or null (no pad, or no Gamepad API at all —
 *  jsdom and the odd webview). */
function readGamepad(): Gamepad | null {
  const pads = typeof navigator !== "undefined" ? navigator.getGamepads?.() : null;
  if (!pads) return null;
  for (const p of pads) if (p) return p;
  return null;
}

/** Fold one frame of human input into the live hold target. Returns the store
 *  patch for the caller's single set(); the invoke (if any) is fire-and-forget. */
function driveLive(
  get: () => StudioState,
  set: (p: Partial<StudioState>) => void,
): Partial<StudioState> {
  const st = get();
  const { live, robot } = st;
  if (!live || !robot) return {};
  const now = performance.now();
  const dt = liveDriveT > 0 ? Math.min((now - liveDriveT) / 1000, 0.1) : 1 / 60;
  liveDriveT = now;

  // the pad first: its buttons freeze/reset the session, and those must work
  // WHILE frozen (the physics thread is silent then — this loop is the only
  // thing still running)
  const pad = readGamepad();
  let intent: GamepadIntent | null = null;
  if (pad) {
    const buttons = pad.buttons.map((b) => b.pressed);
    intent = gamepadIntent(pad.axes, buttons, livePrevButtons);
    livePrevButtons = buttons;
    if (intent.togglePause) void get().pauseLive(!live.paused);
    if (intent.reset) void get().resetLive();
    // grasping is a "hold here" command like a slider edit — it lands frozen too
    if (intent.toggleGripper) void get().toggleGripper();
  } else if (livePrevButtons.length > 0) {
    livePrevButtons = []; // pad unplugged: no phantom press-edge on re-plug
  }

  const patch: Partial<StudioState> = {};
  // a slider/gizmo edit still lands while the session is frozen (an explicit
  // "hold here" the physics will honour on resume); the CONTINUOUS inputs —
  // held keys and sticks — go quiet instead of piling up motion behind the pause
  let target = livePending;
  livePending = null;
  // A policy owns the hold target while it drives. The CONTINUOUS inputs are
  // the ones that would fight it: a held jog key and a pushed stick re-assert a
  // target every frame, sixty times a second against the policy's own action
  // rate, and the arm would just judder between the two. They go quiet for as
  // long as it drives. The ONE-SHOT paths deliberately do not — a slider
  // commit, a gizmo drag, the gripper button and the pad's pause/reset/grip
  // buttons are each a single act the human meant, and the policy's next action
  // simply overwrites it (which is what "the human can still nudge" means).
  const policyDriving = st.livePolicy?.state === "driving";
  if (!live.paused && !policyDriving) {
    const base = target ?? liveTargetMirror;
    // keyboard jog moves ONE selected joint per frame
    const dir = jogDirection(livePressed);
    if (base && dir !== 0 && robot.ndof > 0) {
      const i = Math.min(Math.max(st.liveJoint, 0), robot.ndof - 1);
      const deltas = new Array<number>(robot.ndof).fill(0);
      deltas[i] = jogDelta(robot.jointKinds[i], dt, dir);
      target = applyJog(base, deltas, robot.limits, robot.jointKinds);
    }
    // the pad's sticks drive the TIP, so they go through IK; the solution
    // arrives asynchronously and lands in `livePending` for a later frame
    driveTipFromPad(intent, dt, get);
  } else {
    liveTipGoal = null;
  }

  // an unconfirmed live_gripper owns the jaw slot outright: a target built
  // before it landed — a slider edit queued across the toggle, an IK solution
  // seeded off the pre-toggle mirror — would otherwise ship the old jaw value
  // and drop what the gripper just took
  if (target && live.gripper && liveGripIntent !== null) {
    const ch = live.gripper;
    target = withSlot(target, ch.index, liveGripIntent ? ch.closedTarget : ch.openTarget)!;
  }

  if (target && (!liveTargetMirror || !sameVec(target, liveTargetMirror))) {
    liveTargetMirror = target;
    liveDriveAt = now;
    patch.liveTarget = target;
    sendLiveTarget(target, set);
  }
  const driving = liveDriveAt > 0 && now - liveDriveAt < DRIVE_IDLE_MS;
  if (driving !== st.liveDriving) patch.liveDriving = driving;
  return patch;
}

/** Integrate the pad's cartesian velocity into a tip goal and ask IK for a
 *  configuration that reaches it. The goal is seeded from the STREAMED tip and
 *  dropped the moment the sticks centre, so it can never drift away from the
 *  arm; orientation comes from the current tip frame (a position-only drive). */
function driveTipFromPad(
  intent: GamepadIntent | null,
  dt: number,
  get: () => StudioState,
): void {
  if (!intent || !intent.moving) {
    liveTipGoal = null;
    return;
  }
  const st = get();
  const tipFrame = st.robot ? st.frames[st.robot.tip] : undefined;
  if (!liveTipActual || !tipFrame || tipFrame.length !== 16) return;
  liveTipGoal = applyTipVelocity(liveTipGoal ?? liveTipActual, intent.tip, dt);
  if (liveIkBusy) return; // last frame's solve is still out — let it land first
  // column-major 4x4: elements 12..14 are the translation, so the tip frame's
  // CURRENT orientation rides along untouched
  const m = tipFrame.slice();
  m[12] = liveTipGoal[0];
  m[13] = liveTipGoal[1];
  m[14] = liveTipGoal[2];
  void get().driveTipLive(m);
}

/** Ship the target. Fire-and-forget by design (it must never gate the frame);
 *  a rejection banners ONCE per distinct message — at 60 Hz an unreachable
 *  session would otherwise repaint the same error every frame. */
function sendLiveTarget(q: number[], set: (p: Partial<StudioState>) => void): void {
  void invoke("live_set_target", { q }).then(
    () => {
      liveDriveErr = null;
    },
    (e: unknown) => {
      const msg = String(e);
      if (msg === liveDriveErr) return;
      liveDriveErr = msg;
      set({ error: msg });
    },
  );
}

/** Element-wise equality of two same-length joint vectors. */
function sameVec(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Drop every input-drive scrap (a session's target mirror outlives nothing). */
function resetLiveDrive(): void {
  livePressed.clear();
  liveTargetMirror = null;
  livePending = null;
  liveTipGoal = null;
  liveTipActual = null;
  livePrevButtons = [];
  liveGripIntent = null;
  liveIkBusy = false;
  liveIkPending = null;
  liveDriveT = 0;
  liveDriveAt = 0;
  liveDriveErr = null;
}

/** Tear the stream down: no pending flush, no stashed event, no listeners.
 *  Leaves the STORE alone — callers decide what the slice becomes. */
function stopLiveStream(): void {
  if (liveRafId) {
    cancelAnimationFrame(liveRafId);
    liveRafId = 0;
  }
  liveLatest = null;
  for (const un of liveUnlisten) un();
  liveUnlisten = [];
  liveSubscribed = false;
  liveRecArmed = false;
  liveRecStopping = false;
  stopPolicyStream();
  resetLiveDrive();
}

/** Drop the policy channel and abandon any handshake still in flight. Called
 *  only from `stopLiveStream`: the policy's lifetime IS the session's. */
function stopPolicyStream(): void {
  for (const un of policyUnlisten) un();
  policyUnlisten = [];
  policySubscribed = false;
  policyAttempt += 1;
}

/** Apply the stashed state event NOW instead of on the next frame (test helper
 *  only — the app path always goes through the rAF above). */
export function _flushLive(): void {
  flushLive(useStore.getState, useStore.setState);
}

/** Drop all module-level live stream state (test helper only). */
export function _resetLive(): void {
  stopLiveStream();
  liveStartsInFlight = 0;
}
