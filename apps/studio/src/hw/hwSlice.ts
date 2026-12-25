// ============================================================
// hw/hwSlice.ts — the store's hardware slice: state, actions, and the
// "hw://state" / "hw://ended" plumbing. Spread into the store by store.ts;
// the pure decisions live in hw.ts.
//
// The session belongs to Jog mode and to the robot it was connected on:
// leaving Jog or loading another robot ends it (the arm is left as it is),
// as leaving Simulate ends a live sim. While it runs, the arm owns the pose:
// every other writer of `q` / `frames` checks `hwOwnsPose` and stands down.
// ============================================================

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { UnlistenFn } from "@tauri-apps/api/event";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import type { IkSolution, Mat4, StudioState, TrajectoryDto } from "../store";
import { frameAt } from "../sim/props";
import { GRIPPER, tipDrag, type TipDrag } from "./tipDrag";
import { cartSpeed, cartTicker, type Axis, type Dir, type Ticker } from "./cartJog";
import { baseName } from "../commands";
import { FOLLOWING, isFollowing } from "./leader";
import { isPiloted, PILOTED } from "../pilot/pilot";
import { dropFollow, leaderSlice, type LeaderSlice } from "./leaderSlice";
import { calStamp, handTargets, type HandTo } from "./calflow";
import {
  classifyHwEvent,
  connectBlocker,
  hwEndedPatch,
  hwFlushFate,
  hwInfoFromConnect,
  hwStatePatch,
  isSo101,
  VIRTUAL_PORT,
  type HwConnectDto,
  type HwEndedEvent,
  type HwFinding,
  type HwInfo,
  type HwPort,
  type HwRunReport,
  type HwStateEvent,
  type HwTarget,
} from "./hw";

type Get = () => StudioState;
type Set = (p: Partial<StudioState>) => void;

const PORT_KEY = "caliper.hw.port";
const CAL_KEY = "caliper.hw.calibration";
/** how often the singularity HUD re-analyses the mirrored arm */
const ANALYZE_EVERY_MS = 200;

export interface HwSlice extends LeaderSlice {
  /** the connected arm, or null */
  hw: HwInfo | null;
  /** ports from the last refresh, the virtual SO-101 first */
  hwPorts: HwPort[];
  /** the port picked (remembered across launches) */
  hwPort: string | null;
  /** the arm's LeRobot calibration file (remembered across launches) */
  hwCalibration: string | null;
  hwConnecting: boolean;
  /** a torque / doctor request is out (Stop is never held back by it) */
  hwBusy: boolean;
  /** a refused connect, a lost arm, a refused request */
  hwError: string | null;
  /** the doctor's findings: null = nothing to show, [] = it ran and found
   *  nothing wrong */
  hwFindings: HwFinding[] | null;
  refreshHwPorts: () => Promise<void>;
  setHwPort: (port: string | null) => void;
  pickHwCalibration: () => Promise<void>;
  connectHw: () => Promise<void>;
  /** End the session; the arm is left as it is (holding if the torque is on). */
  disconnectHw: () => Promise<void>;
  /** On: hold where it is. Off: limp. */
  /** `keep`: take over the hold this app keeps, never the torque cycle */
  hwTorque: (on: boolean, keep?: boolean) => Promise<void>;
  /** Hold and latch. Never waits behind another request. */
  hwStop: () => Promise<void>;
  hwClearStop: () => Promise<void>;
  /** Run the hardware doctor (a limp arm only). */
  hwDoctor: () => Promise<void>;
  dismissHwFindings: () => void;
  /** Forget the remembered calibration file: a real arm then connects
   *  uncalibrated, to calibrate it or write a file to it. */
  clearHwCalibration: () => void;
  /** Calibrate: the arm goes limp; its motors' calibration is kept, and
   *  written back on every way out but finishing. */
  hwCalibrateStart: () => Promise<void>;
  /** Every joint held in the middle of its travel: recording starts (again). */
  hwCalibrateMiddle: () => Promise<void>;
  /** Write the recording to the motors; the backend keeps it in a new file. */
  hwCalibrateFinish: () => Promise<void>;
  hwCalibrateCancel: () => Promise<void>;
  /** Save the session's calibration where the user chooses. */
  hwSaveCalibration: () => Promise<void>;
  /** Write a calibration file to an uncalibrated arm's motors. */
  hwWriteCalibration: () => Promise<void>;
  /** The calibration check: the arm goes limp; each joint to both stops. */
  hwCheckStart: () => Promise<void>;
  /** Every joint has been to both stops: the rows become final. */
  hwCheckDone: () => Promise<void>;
  hwCheckEnd: () => Promise<void>;
  /** The virtual arm's hand: one joint, or every joint that can go there, in
   *  turn (a request out holds the next back, so each is awaited). */
  hwHand: (slot: number | "all", to: HandTo) => Promise<void>;
  hwLetGo: (slot: number) => Promise<void>;
  /** How fast a held jog control turns its joint, °/s: what the session
   *  accepted, JOG_SPEED.default at every connect. */
  hwJogSpeed: number;
  /** One press of a held jog control (holdToRun's heartbeat): never waits for
   *  the busy flag, never sets it. Resolves whether the hold is still on. */
  hwJogPress: (hold: number, joint: number, dir: 1 | -1) => Promise<boolean>;
  /** Press (or keep pressing) a "go to": the arm joints head for `target`
   *  (rad per joint; the gripper stays) while presses of `hold` keep coming.
   *  As hwJogPress otherwise; let go with hwJogRelease. */
  hwMovePress: (hold: number, target: number[]) => Promise<boolean>;
  /** The jog control let go: hold `hold`, and every one before it, is over. */
  hwJogRelease: (hold: number) => void;
  /** The plan last loaded to run on the arm, and how its load went. */
  hwRunPlan: HwRunPlan | null;
  /** A plan for the arm asked for (Motion's Plan, Plan home) and not back
   *  yet: Run is off until it lands or is refused. Cleared when the arm can
   *  no longer jog (a calibration, a lost session): it is then dropped. */
  hwArmPlanning: { seq: number; sessionId: number } | null;
  /** what the arm did over the last run's holds, fetched as each ends; kept
   *  when another plan loads (its export goes with its plan) */
  hwRunReport: HwRunReport | null;
  /** the last run report saved, and the file's name: said beside Export
   *  (the session writes it; nothing else showed it went through) */
  hwRunSaved: { id: number; rows: number; name: string } | null;
  /** Load `traj` (a Motion plan made from the arm's reading) to run on the
   *  arm: its path checked for the arm hitting itself, its arm joints against
   *  the soft limits; the gripper is not driven. Not through the busy flag
   *  (the check can take a while): Stop and the rest go on meanwhile. */
  /** Load `traj` on the arm, to run with Run held; `drive` = the joints it
   *  drives (the arm's when left out: the gripper stays, as with Go to). */
  hwRunLoad: (traj: TrajectoryDto, drive?: boolean[]) => Promise<void>;
  /** One press of Run (holdToRun's heartbeat) for the plan on screen, once it
   *  is loaded. As hwJogPress otherwise; let go with hwJogRelease. */
  hwRunPress: (hold: number) => Promise<boolean>;
  /** Fetch what the arm did over plan `id`'s holds (flush calls it as one
   *  ends). A plan gone from the arm meanwhile has nothing to report: not an
   *  error, the report shown stays. */
  hwRunReportFetch: (id: number) => Promise<void>;
  /** Save the shown report's rows to a file (CSV or JSON, by its extension).
   *  Only while its plan is still on the arm: the rows are the session's. */
  hwRunExport: () => Promise<void>;
  /** A new jog speed, °/s (clamped to JOG_SPEED); kept once the session took it. */
  hwSetJogSpeed: (degPerS: number) => Promise<void>;
  /** Clear a jog latch (a joint that did not follow). Nothing resumes. */
  hwJogClear: () => Promise<void>;
  /** Start dragging the arm's tip (hold-to-run), from where the arm is: it
   *  follows each dragged pose (hwDragTo) at the jog speed until hwDragEnd, a
   *  pointer let go anywhere, the window losing focus, a hidden tab, the hold
   *  dying (Stop, a latch, a lost heartbeat) or the session ending. `onEnd`
   *  runs once when it ends, however it ends. Nothing unless the arm can move
   *  now. */
  hwDragStart: (onEnd?: () => void) => void;
  /** A new dragged tip pose (column-major 4×4, URDF world). */
  hwDragTo: (target: number[]) => void;
  /** Move the tool along base axis `axis` (hold-to-run) at the jog speed's
   *  tool speed (cartJog.ts): a tip drag whose frames a timer makes, ended
   *  as a drag is (hwDragEnd, a let go, …). Nothing unless the arm can move. */
  hwCartStart: (axis: Axis, dir: Dir, onEnd?: () => void) => void;
  /** Let go of the tip: the arm stops where it is. */
  hwDragEnd: () => void;
}

/** The jog speed, °/s: 30 to start with (decision 6), up to 90. */
export const JOG_SPEED = { min: 5, default: 30, max: 90, step: 5 } as const;

export function clampJogSpeed(degPerS: number): number {
  if (!Number.isFinite(degPerS)) return JOG_SPEED.default;
  const stepped = Math.round(degPerS / JOG_SPEED.step) * JOG_SPEED.step;
  return Math.min(JOG_SPEED.max, Math.max(JOG_SPEED.min, stepped));
}

const CAL_FILTER = [{ name: "LeRobot calibration (*.json)", extensions: ["json"] }];
const RUN_FILTER = [
  { name: "Table (*.csv)", extensions: ["csv"] },
  { name: "JSON (*.json)", extensions: ["json"] },
];

// ---- module state (one Studio window, one session) ----
let rafId = 0;
/** The newest Run hold asked for, of the plan (in the session) keyed. */
let newestRunHold = { key: "", hold: 0 };
/** the tip drag on, if one is (tipDrag.ts), and how to stop listening for its end */
let drag: TipDrag | null = null;
let dragOff: (() => void) | null = null;
let dragEnded: (() => void) | null = null;
/** the timer of a Cartesian jog (a drag whose frames it makes), if one is on */
let cart: Ticker | null = null;

/** Start a tip drag (hold-to-run) from where the arm is, with everything that
 *  ends it; false (and `onEnd` at once) if the arm cannot move now. */
function beginDrag(get: Get, set: Set, onEnd?: () => void): boolean {
  endDrag();
  const { robot, q, hw } = get();
  if (!robot || !hwCanJog(hw) || q.length !== robot.ndof) {
    onEnd?.();
    return false;
  }
  const frame = robot.frames[robot.tip].name;
  drag = tipDrag(
    {
      solve: async (target, seed) => {
        const res = await invoke<IkSolution>("solve_ik_governed", {
          // position first: 5 joints cannot hold a 6-D pose while
          // the tip moves sideways (lib.rs governed_ik)
          req: { target, seed, frame, locked: [GRIPPER], positionFirst: true },
        });
        return res.q;
      },
      press: (h, at) => get().hwMovePress(h, at),
      release: (h) => {
        void get().hwJogRelease(h);
        // the hold may have died on its own: the drag goes with it
        endDrag();
      },
      refuse: (why) => set({ hwError: why }),
      armQ: () => get().q,
    },
    q,
  );
  dragEnded = onEnd ?? null;
  // the handle may never see its release (let go off the canvas, the
  // window losing focus): any of these ends the drag
  const end = () => endDrag();
  const hidden = () => {
    if (document.hidden) endDrag();
  };
  // capture: no handler below can stop a let go from reaching us
  window.addEventListener("pointerup", end, true);
  window.addEventListener("pointercancel", end, true);
  window.addEventListener("blur", end);
  document.addEventListener("visibilitychange", hidden);
  dragOff = () => {
    window.removeEventListener("pointerup", end, true);
    window.removeEventListener("pointercancel", end, true);
    window.removeEventListener("blur", end);
    document.removeEventListener("visibilitychange", hidden);
  };
  return true;
}

/** End the tip drag, if one is on: the arm stops where it is. Once: what it
 *  ends is taken first, so the hold's release coming back here is nothing. */
function endDrag(): void {
  const [off, d, ended, c] = [dragOff, drag, dragEnded, cart];
  dragOff = null;
  drag = null;
  dragEnded = null;
  cart = null;
  c?.stop();
  off?.();
  d?.end();
  ended?.();
}
/** the newest un-applied "hw://state" payload; replaced, never queued */
let latest: HwStateEvent | null = null;
let unlisten: UnlistenFn[] = [];
let subscribed = false;
/** bumped by every forced end: a connect from before it is abandoned */
let epoch = 0;
/** Everything a new connect must wait for: the last connect's run to its very
 *  end (an abandoned one still runs on, to disconnect what it opened) and every
 *  disconnect sent since. The backend runs each command on its own thread, so a
 *  connect sent while a disconnect is still on its way could be overtaken by it,
 *  and that disconnect would end the newer session. */
let settling: Promise<void> | null = null;
/** bumped by every port refresh: only the latest one's reply lands */
let portsSeq = 0;
/** ends that beat their connect reply, by session, for that reply to apply */
const endedEarly = new Map<number, HwEndedEvent>();
/** A disconnect's wait for its session's end, which can land after the reply
 *  (an event and a command's reply are not ordered): ended by the end, by a
 *  reset, or by the time running out. One per session, however many wait. */
const endWaits = new Map<number, { wait: Promise<boolean>; wake: (timedOut: boolean) => void }>();
const END_WAIT_MS = 500;
let lastAnalyze = 0;

/** A held − / + may move the arm: calibrated, under this session's torque on,
 *  not stopped, no check running, the jog not latched, not following a
 *  leader. The session refuses a
 *  press otherwise anyway. */
export function hwCanJog(hw: HwInfo | null): boolean {
  return (
    !!hw &&
    hw.seen &&
    hw.link === "arm" &&
    hw.holding &&
    hw.enabled &&
    !hw.estopped &&
    !hw.check &&
    !!hw.jog &&
    !hw.jog.latched &&
    !isFollowing(hw) &&
    !isPiloted(hw) &&
    // a motor that let go by itself (an overload trip): the session refuses a
    // press until the torque is turned on again
    !hw.motors.some((m) => m.torqueOn === false)
  );
}

/** The session's refusal of a press while Stop is latched. */
const STOP_LATCHED = "Stop is latched: clear it first";

/** Why the arm cannot be moved now (null: it can), first reason first, as
 *  the session would refuse a press. */
export function hwMoveBlocked(hw: HwInfo | null): string | null {
  if (hwCanJog(hw)) return null;
  if (!hw || !hw.seen) return "the arm is not read yet";
  if (hw.estopped) return STOP_LATCHED;
  if (hw.check) return "end the calibration check first";
  if (hw.link !== "arm") return "calibrate the arm first";
  if (hw.jog?.latched) return `${hw.jog.latched}: Clear it in Jog first`;
  if (isFollowing(hw)) return FOLLOWING;
  if (isPiloted(hw)) return PILOTED;
  if (!hw.holding) return "turn the torque on to move the arm";
  // it holds, but the torque was not turned on since a Stop (or this connect):
  // held as this app left it, Torque on takes it over (the Arm card offers it)
  if (!hw.enabled)
    return hw.keepsHold
      ? "the torque was not turned on since a Stop or the connect: Torque on in the Arm card takes the hold over"
      : "the torque was not turned on since a Stop or the connect: support the arm, Torque off, then on";
  return hw.notice ?? "the arm cannot be moved yet: see the Arm card";
}

/** A plan loaded (or being loaded) to run on the arm. `traj` is the store's
 *  plan it was loaded from: once the store shows another, this one is not run. */
export interface HwRunPlan {
  id: number;
  traj: TrajectoryDto;
  status: "checking" | "ready" | "refused";
  why: string | null;
  /** the session's state has carried this plan's id: missing from it later,
   *  the arm let the plan go */
  seen: boolean;
  /** why the last press of Run was refused (off the plan's start or path,
   *  latched…), until one goes through */
  refusal: string | null;
  /** the joints the run drives; the others are held where they are */
  drive: boolean[];
}

/** The joints a plan drives: the arm's always; the gripper only if the plan
 *  moves it (the session refuses a plan that moves a joint it does not drive,
 *  and one that drives a gripper it never moves would hold it to its start). */
export function planDrive(traj: Pick<TrajectoryDto, "q">): boolean[] {
  const q0 = traj.q[0] ?? [];
  return q0.map(
    (v, i) => i !== GRIPPER || traj.q.some((q) => Math.abs((q[i] ?? v) - v) > 1e-9),
  );
}

/** A plan can be made for the arm now: Motion, the arm calibrated and read
 *  (its jog up), so the store's pose is its reading. */
export function hwArmPlans(s: Pick<StudioState, "hw" | "hwConnecting" | "mode">): boolean {
  const hw = s.hw;
  return s.mode === "motion" && !s.hwConnecting && !!hw && hw.seen && hw.link === "arm" && !!hw.jog;
}

/** The plan for a connected arm, in Motion: the robot's frames at the
 *  playhead, drawn see-through while the solid robot stays the arm's reading.
 *  Null otherwise. */
export function hwGhostFrames(
  s: Pick<StudioState, "mode" | "hw" | "hwConnecting" | "traj" | "playhead" | "hwRunPlan" | "hwJogSpeed">,
): Mat4[] | null {
  if (s.mode !== "motion" || !hwOwnsPose(s) || !s.traj) return null;
  // run to its end, the arm is where the plan ends: nothing left to show
  if (hwRunView(s).state === "done") return null;
  const tr = s.traj;
  // the row the preview's clock is at, as the robot's playback reads it
  return tr.frames[frameAt(s.playhead, tr, tr.frames.length)] ?? null;
}

/** What the Run bar shows for the plan on screen. */
export type HwRunView =
  | { state: "none" }
  | { state: "checking" }
  | { state: "refused"; why: string }
  | { state: "dropped" }
  | {
      state: "ready" | "running" | "done";
      pct: number;
      secs: number;
      /** the run's speed, of the plan's own (1: as fast) */
      rate: number;
      refusal: string | null;
      /** ready, but a hold would be refused from where the arm is: the
       *  session's own words, before a press */
      off: string | null;
    };


/** Why the shown run report cannot be saved now, or null. Its rows are the
 *  session's, and go with its plan: another plan loaded (or the plan dropped,
 *  or the arm gone) leaves the report on screen, but nothing to save. Judged
 *  by the plan the session holds: a next one it refused (a collision) leaves
 *  this one, and its rows, on the arm (Codex 11 Dec). */
export function hwRunExportBlocked(s: Pick<StudioState, "hw" | "hwRunReport">): string | null {
  const r = s.hwRunReport;
  if (!r) return "no run yet";
  if (!s.hw) return "the arm is not connected: its rows went with the session";
  if (s.hw.jog?.run?.id !== r.id) return "its plan is no longer on the arm: export a run before planning the next";
  return null;
}

/** The Run bar's state for the plan on screen: none (no plan, or one not
 *  loaded for this arm), its load (checking, refused), dropped by the arm (a
 *  new link or new limits since), or how far along it is (0–1) and how long
 *  is left at the jog speed, s. */
export function hwRunView(
  s: Pick<StudioState, "hw" | "hwRunPlan" | "traj" | "hwJogSpeed"> & Partial<Pick<StudioState, "hwArmPlanning">>,
): HwRunView {
  const p = s.hwRunPlan;
  if (!p || p.traj !== s.traj) return { state: "none" };
  // another plan asked for: this one is not the one wanted now
  const asked = s.hwArmPlanning;
  if (asked && asked.sessionId === s.hw?.sessionId) return { state: "checking" };
  if (p.status === "checking") return { state: "checking" };
  if (p.status === "refused") return { state: "refused", why: p.why ?? "refused" };
  const run = s.hw?.jog?.run;
  // loaded, but no state since has said so: still on its way
  if (!run || run.id !== p.id) return p.seen ? { state: "dropped" } : { state: "checking" };
  // the session's own rate: the fastest joint at the jog speed, never faster
  // than the plan
  const rate = Math.min(1, (s.hwJogSpeed * Math.PI) / 180 / run.peak);
  const left = Math.max(0, run.duration - run.t);
  const pct = run.duration > 0 ? Math.min(1, run.t / run.duration) : 1;
  const state = left <= 0 ? "done" : run.running ? "running" : "ready";
  return {
    state,
    pct,
    secs: rate > 0 ? left / rate : 0,
    rate,
    // a press refused for a Stop since cleared is not said over what blocks
    // it now (driven 12 Dec: it stayed through Clear stop and the torque
    // cycle, until the next press)
    refusal: state === "ready" && !(p.refusal === STOP_LATCHED && !s.hw?.estopped) ? p.refusal : null,
    off: state === "ready" ? (run.off ?? null) : null,
  };
}

/** The "go to" held, if one is: arrived or not, and the joints that stop short. */
export function hwTarget(hw: HwInfo | null): HwTarget | null {
  return hw?.jog?.target ?? null;
}

/** What the deck says of a held "go to": there, or which joints stop short. */
export function goToNote(t: HwTarget, names: string[]): string {
  const short = t.short.map((i) => names[i] ?? `joint ${i + 1}`);
  if (short.length > 0) {
    const are = short.length === 1 ? "stops" : "stop";
    return `${short.join(", ")} ${are} short: past the arm's range${t.arrived ? " · there" : ""}`;
  }
  return t.arrived ? "there · let go" : "going…";
}

/** Why the jog latched (a joint stopped following, an alarm), with no Stop
 *  and no check over it (they say so elsewhere). Shown limp too, with its
 *  Clear: a press is told to clear it first either way, and Clear then only
 *  unlatches. */
export function hwJogLatch(hw: HwInfo | null): string | null {
  if (!hw || hw.estopped || hw.check) return null;
  return hw.jog?.latched ?? null;
}

/** The arm owns the pose: a session is up, or one is being connected. */

/** The modes a connected arm stays connected in: Jog (jog, tip drag,
 *  Cartesian) and Motion (Go to a pose, Go home). Leaving them disconnects. */
export function armMode(m: StudioState["mode"]): boolean {
  return m === "jog" || m === "motion";
}

export function hwOwnsPose(s: Pick<StudioState, "hw" | "hwConnecting">): boolean {
  // hwConnecting is the live connect only: a forced end clears it at once
  return s.hw !== null || s.hwConnecting;
}

function remembered(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function remember(key: string, v: string | null): void {
  try {
    if (v === null) localStorage.removeItem(key);
    else localStorage.setItem(key, v);
  } catch {
    // a private window / no storage: the pick lasts this run only
  }
}

/** Listen to the session's two channels. False if the connect was abandoned
 *  while a listener registered: that handle is dropped at once (the forced end
 *  already dropped the others), so nothing outlives the connect. */
async function subscribe(get: Get, set: Set, myEpoch: number): Promise<boolean> {
  if (subscribed) return true;
  subscribed = true;
  try {
    // one at a time, each handle banked as it resolves (see subscribeLive)
    const channels = [
      () => listen<HwStateEvent>("hw://state", (e) => onState(e.payload, get, set)),
      () => listen<HwEndedEvent>("hw://ended", (e) => onEnded(e.payload, get, set)),
    ];
    for (const open of channels) {
      const un = await open();
      if (epoch !== myEpoch) {
        un();
        return false;
      }
      unlisten.push(un);
    }
    return true;
  } catch (e) {
    stopStream();
    throw e;
  }
}

function stopStream(): void {
  endDrag(); // the session is going: so is any drag of it,
  dropFollow(); // and any following
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
  latest = null;
  for (const un of unlisten) un();
  unlisten = [];
  subscribed = false;
}

function onState(ev: HwStateEvent, get: Get, set: Set): void {
  const s = get();
  if (classifyHwEvent(s.hw, ev.sessionId, s.hwConnecting ? 1 : 0) === "drop") return;
  // the arm can no longer jog (a calibration began): a plan asked for is
  // dropped, made for the limits it had; at once, not at the next frame (a
  // reply landing between the two would load)
  if (!ev.jog && s.hwArmPlanning) set({ hwArmPlanning: null });
  latest = ev;
  scheduleFlush(get, set);
}

function onEnded(ev: HwEndedEvent, get: Get, set: Set): void {
  const cur = get().hw;
  if (cur) {
    if (ev.sessionId === cur.sessionId) teardown(hwEndedPatch(ev), set);
    endWaits.get(ev.sessionId)?.wake(false);
    return;
  }
  // a disconnect waiting for it: it is over
  const waiting = endWaits.get(ev.sessionId);
  if (waiting) {
    waiting.wake(false);
    return;
  }
  // no session yet: this may be the one a connect in flight is about to adopt
  if (get().hwConnecting) endedEarly.set(ev.sessionId, ev);
}

/** The session is gone: stream off, slice cleared (an old session's error and
 *  findings with it, unless `patch` brings the ones to show). */
/** Until session `sid` ends (or a reset), false; or `ms` pass, true. */
function endedWithin(sid: number, ms: number): Promise<boolean> {
  const had = endWaits.get(sid);
  if (had) return had.wait;
  let wake!: (timedOut: boolean) => void;
  const wait = new Promise<boolean>((resolve) => {
    const t = setTimeout(() => wake(true), ms);
    wake = (timedOut) => {
      clearTimeout(t);
      endWaits.delete(sid);
      resolve(timedOut);
    };
  });
  endWaits.set(sid, { wait, wake });
  return wait;
}

function teardown(patch: Partial<StudioState>, set: Set): void {
  stopStream();
  set({ hw: null, hwBusy: false, hwError: null, hwFindings: null, ...patch });
}

function scheduleFlush(get: Get, set: Set): void {
  if (!rafId) rafId = requestAnimationFrame(() => flush(get, set));
}

/** One frame's worth of the arm → one set(). */
function flush(get: Get, set: Set): void {
  rafId = 0;
  const cur = get().hw;
  const ev = latest;
  switch (hwFlushFate(cur, ev)) {
    case "apply": {
      latest = null;
      // a real arm's calibration in a file of its own (finished, saved,
      // written): the next connect uses it, not the one the motors no longer hold
      const file = ev!.file;
      const adopt = !!file && cur!.port !== VIRTUAL_PORT && file !== get().hwCalibration;
      if (adopt) remember(CAL_KEY, file);
      // bump _reqId as playback does: an in-flight get_frames / solve_ik reply
      // must not paint over the arm
      // the plan loaded to run, once the session's state carries it
      const rp = get().hwRunPlan;
      const carried = rp && !rp.seen && ev!.jog?.run?.id === rp.id;
      // a hold of it ended (let go, Stop, a lost heartbeat): what the arm did,
      // as the session logged it. Taken from the state, not the button: the
      // session logs until it sees the end. A hold begun and ended between two
      // frames shows only as the clock having moved.
      const was = cur!.jog?.run;
      const is = ev!.jog?.run;
      const ended = rp && was?.id === rp.id && is?.id === rp.id && !is.running && (was.running || was.t !== is.t);
      set({
        ...hwStatePatch(cur!, ev!),
        ...(adopt ? { hwCalibration: file } : {}),
        ...(carried ? { hwRunPlan: { ...rp, seen: true } } : {}),
        // and again as it is drawn: one asked for since it arrived saw the
        // jog it had before
        ...(get().hwArmPlanning && !ev!.jog ? { hwArmPlanning: null } : {}),
        _reqId: get()._reqId + 1,
      });
      if (ended) void get().hwRunReportFetch(rp.id);
      const now = performance.now();
      if (now - lastAnalyze >= ANALYZE_EVERY_MS) {
        lastAnalyze = now;
        void get().refreshAnalysis(); // the singularity HUD follows the arm
      }
      return;
    }
    case "keep":
      return; // the connect reply adopts it and schedules again
    case "drop":
      latest = null;
  }
}

/** End the session NOW, because what it belongs to is going away (a robot
 *  load, leaving Jog). The arm is left as it is; the late "hw://ended" finds no
 *  listener, and a connect in flight is disconnected rather than adopted. */
export function endHwNow(get: Get, set: Set): void {
  epoch += 1;
  const s = get();
  if (!s.hw && !subscribed && !s.hwConnecting) return;
  teardown({ hwConnecting: false }, set);
  afterSettling(invoke("hw_disconnect").catch(() => {}));
}

/** Make the next connect wait for `p` too. */
function afterSettling(p: Promise<unknown>): void {
  const prev = settling;
  settling = Promise.all([prev, p]).then(() => {});
}

/** Still the session `sid`: what a reply says belongs on screen. */
const still = (get: Get, sid: number) => get().hw?.sessionId === sid;

/** Ids of plans loaded to run, rising: a load that lands late is not taken
 *  for a newer one. */
let reportSeq = 0;
/** The newest hold of Run a take was asked for. */
let recordedHold = 0;
let runSeq = 0;

/** A hold-to-run press out to the session: never waits for busy (like Stop)
 *  and never holds it; on only while the session that took it is still the
 *  one connected. A refusal is shown, and the press is not on. */
async function pressOut(
  get: Get,
  set: Set,
  cmd: string,
  args: Record<string, unknown>,
): Promise<boolean> {
  const sid = get().hw?.sessionId;
  if (sid === undefined) return false;
  try {
    const on = await invoke<boolean>(cmd, { sessionId: sid, ...args });
    return still(get, sid) && on === true;
  } catch (e) {
    if (still(get, sid)) set({ hwError: String(e) });
    return false;
  }
}

/** A request to the session thread, one at a time, with the busy flag around
 *  it. Its reply lands only on the session that asked: an arm lost or
 *  disconnected meanwhile keeps the message it ended with. `undefined` = not
 *  sent (busy), refused, or no longer this session's; a command that answers
 *  nothing gives `null` when it went through. */
async function request<T>(
  get: Get,
  set: Set,
  cmd: string,
  args?: Record<string, unknown>,
): Promise<T | undefined> {
  const s = get();
  if (!s.hw || s.hwBusy) return undefined;
  const sid = s.hw.sessionId;
  set({ hwBusy: true, hwError: null });
  try {
    // named, so the backend refuses it on any later session
    const r = await invoke<T>(cmd, { ...args, sessionId: sid });
    return still(get, sid) ? (r ?? (null as T)) : undefined;
  } catch (e) {
    if (still(get, sid)) set({ hwError: String(e) });
    return undefined;
  } finally {
    if (still(get, sid)) set({ hwBusy: false });
  }
}

/** A file dialog, holding the busy flag while it is open: one dialog at a
 *  time (a second click, or Enter on the focused button, opens no other), and
 *  no request goes out from under it. Stop does not use the flag. Undefined
 *  when a request or dialog is already out. */
async function whileBusy<T>(get: Get, set: Set, open: () => Promise<T>): Promise<T | undefined> {
  const s = get();
  if (!s.hw || s.hwBusy) return undefined;
  const sid = s.hw.sessionId;
  set({ hwBusy: true });
  try {
    return await open();
  } finally {
    if (still(get, sid)) set({ hwBusy: false });
  }
}

export function hwSlice(set: Set, get: Get): HwSlice {
  return {
    ...leaderSlice(set, get, {
      request: (cmd, args) => request(get, set, cmd, args),
      pressOut: (cmd, args) => pressOut(get, set, cmd, args),
      whileBusy: (open) => whileBusy(get, set, open),
      moveBlocked: () => hwMoveBlocked(get().hw),
      remembered,
      remember,
    }),
    hw: null,
    hwPorts: [],
    hwPort: remembered(PORT_KEY),
    hwCalibration: remembered(CAL_KEY),
    hwConnecting: false,
    hwBusy: false,
    hwError: null,
    hwFindings: null,

    async refreshHwPorts() {
      // only the latest refresh lands; its error only on the connect form (a
      // connected or connecting arm's error is its own)
      const mine = ++portsSeq;
      try {
        const hwPorts = await invoke<HwPort[]>("hw_ports");
        if (mine !== portsSeq) return;
        const cur = get().hwPort;
        // a remembered port that is not plugged in now is not offered
        const hwPort = cur && hwPorts.some((p) => p.name === cur) ? cur : null;
        set({ hwPorts, hwPort });
      } catch (e) {
        const s = get();
        if (mine === portsSeq && !s.hw && !s.hwConnecting) set({ hwError: String(e) });
      }
    },

    setHwPort(port) {
      remember(PORT_KEY, port);
      set({ hwPort: port, hwError: null, hwFindings: null });
    },

    async pickHwCalibration() {
      const picked = await openDialog({
        multiple: false,
        filters: [{ name: "LeRobot calibration (*.json)", extensions: ["json"] }],
      });
      if (typeof picked !== "string") return; // cancelled
      remember(CAL_KEY, picked);
      set({ hwCalibration: picked, hwError: null, hwFindings: null });
    },

    async connectHw() {
      const s = get();
      const port = s.hwPort;
      // in Jog or Motion, onto a robot that has finished loading
      if (s.hw || s.hwConnecting || !armMode(s.mode) || s.loading) return;
      if (connectBlocker(port, isSo101(s.robot?.jointNames))) return;
      const myEpoch = epoch;
      const prev = settling;
      let settled!: () => void;
      settling = new Promise<void>((r) => (settled = r));
      // the arm owns the pose from here: stop a clip, and let any reply still
      // in flight (frames, IK) find itself superseded
      get().clearTraj();
      set({
        hwConnecting: true,
        hwError: null,
        hwFindings: null,
        ikOk: null,
        ikResidual: null,
        _reqId: get()._reqId + 1,
      });
      const abandoned = () => epoch !== myEpoch;
      try {
        if (prev) await prev; // an abandoned connect finishes first (see settling)
        if (abandoned()) return;
        endedEarly.clear();
        // listen first: the session's first events can beat the reply
        if (!(await subscribe(get, set, myEpoch))) return;
        const dto = await invoke<HwConnectDto>("hw_connect", {
          req: { port, calibration: port === VIRTUAL_PORT ? null : s.hwCalibration },
        });
        if (abandoned()) {
          // the robot or the mode changed while connecting: not this robot's
          // arm. Awaited, so no newer connect can reach the backend first.
          if (dto.sessionId !== null) await invoke("hw_disconnect").catch(() => {});
          return;
        }
        if (dto.sessionId === null) {
          stopStream();
          set({
            hwError: dto.error ?? "the arm refused to connect",
            hwFindings: dto.findings.length ? dto.findings : null,
          });
          return;
        }
        const early = endedEarly.get(dto.sessionId);
        if (early) {
          teardown(hwEndedPatch(early), set);
          return;
        }
        set({ hw: hwInfoFromConnect(dto.sessionId, port!), hwJogSpeed: JOG_SPEED.default });
        void get().hwTellGrip();
        scheduleFlush(get, set);
      } catch (e) {
        if (!abandoned()) {
          stopStream();
          set({ hwError: String(e) });
        }
      } finally {
        // abandoned: the forced end already cleared the flag, and a newer
        // connect may own it now
        if (!abandoned()) {
          endedEarly.clear();
          set({ hwConnecting: false });
        }
        settled();
      }
    },

    async disconnectHw() {
      const sid = get().hw?.sessionId;
      if (sid === undefined) return;
      dropFollow();
      let error: string | null = null;
      const sent = invoke("hw_disconnect");
      afterSettling(sent.catch(() => {}));
      try {
        await sent;
      } catch (e) {
        error = String(e);
      }
      // the end normally tears down, and can land after the reply: it may say
      // the arm is left uncalibrated, so it gets a moment; then, if it has
      // not landed, the teardown is done here
      if (still(get, sid) && (await endedWithin(sid, END_WAIT_MS)) && still(get, sid))
        teardown({ hwError: error }, set);
    },

    async hwTorque(on, keep) {
      await request(get, set, "hw_torque", keep ? { on, keep } : { on });
    },

    async hwStop() {
      // not through `request`: Stop goes out even while another request is
      // waiting, and does not touch the busy flag that request owns
      const sid = get().hw?.sessionId;
      if (sid === undefined) return;
      try {
        await invoke("hw_stop");
      } catch (e) {
        if (still(get, sid)) set({ hwError: String(e) });
      }
    },

    async hwClearStop() {
      await request(get, set, "hw_clear_stop");
    },

    async hwDoctor() {
      // a request already out: this one is not sent, and the findings on
      // screen stay
      const s = get();
      if (!s.hw || s.hwBusy) return;
      const sid = s.hw.sessionId;
      set({ hwFindings: null });
      const findings = await request<HwFinding[]>(get, set, "hw_doctor");
      if (findings && still(get, sid)) set({ hwFindings: findings });
    },

    dismissHwFindings() {
      set({ hwFindings: null, hwError: null });
    },

    clearHwCalibration() {
      remember(CAL_KEY, null);
      set({ hwCalibration: null, hwError: null, hwFindings: null });
    },

    async hwCalibrateStart() {
      await request(get, set, "hw_calibrate_start");
    },

    async hwCalibrateMiddle() {
      await request(get, set, "hw_calibrate_middle");
    },

    async hwCalibrateFinish() {
      await request(get, set, "hw_calibrate_finish", { stamp: calStamp(new Date()) });
    },

    async hwCalibrateCancel() {
      await request(get, set, "hw_calibrate_cancel");
    },

    async hwSaveCalibration() {
      const hw = get().hw;
      if (!hw) return;
      const path = await whileBusy(get, set, () =>
        saveDialog({ defaultPath: hw.file ? baseName(hw.file) : "so101.json", filters: CAL_FILTER }),
      );
      if (typeof path !== "string" || !still(get, hw.sessionId)) return; // cancelled, busy, or gone
      await request(get, set, "hw_calibration_save", { path });
    },

    async hwWriteCalibration() {
      const hw = get().hw;
      if (!hw) return;
      const picked = await whileBusy(get, set, () => openDialog({ multiple: false, filters: CAL_FILTER }));
      if (typeof picked !== "string" || !still(get, hw.sessionId)) return;
      await request(get, set, "hw_calibration_write", { path: picked });
    },

    async hwCheckStart() {
      await request(get, set, "hw_check_start");
    },

    async hwCheckDone() {
      await request(get, set, "hw_check_done");
    },

    async hwCheckEnd() {
      await request(get, set, "hw_check_end");
    },

    async hwHand(slot, to) {
      const slots = slot === "all" ? [0, 1, 2, 3, 4, 5].filter((i) => handTargets(i).includes(to)) : [slot];
      for (const i of slots) {
        // refused, busy or gone: the rest are not sent
        if ((await request(get, set, "hw_hand", { slot: i, to })) === undefined) return;
      }
    },

    async hwLetGo(slot) {
      await request(get, set, "hw_let_go", { slot });
    },

    hwJogSpeed: JOG_SPEED.default,

    hwJogPress(hold, joint, dir) {
      return pressOut(get, set, "hw_jog", { hold, joint, dir });
    },

    hwMovePress(hold, target) {
      return pressOut(get, set, "hw_move_to", { hold, target });
    },

    hwRunPlan: null,
    hwArmPlanning: null,
    hwRunReport: null,
    hwRunSaved: null,

    async hwRunLoad(traj, mask) {
      const sid = get().hw?.sessionId;
      if (sid === undefined || traj.q.length === 0) return;
      const id = ++runSeq;
      // a Motion plan runs the arm joints; the gripper stays, as with Go to
      const drive = mask ?? traj.q[0].map((_, i) => i !== GRIPPER);
      if (!traj.ok) {
        // the planner stopped short: what it has is not the move asked for
        const why = "the planner stopped short of the goal: this plan is not run";
        set({ hwRunPlan: { id, traj, status: "refused", why, seen: false, refusal: null, drive } });
        return;
      }
      // the last plan's refusal, if the Arm card still says it, goes with it
      const old = get().hwRunPlan?.refusal;
      set({
        hwRunPlan: { id, traj, status: "checking", why: null, seen: false, refusal: null, drive },
        ...(old && get().hwError === old ? { hwError: null } : {}),
      });
      // still the one checked: not since refused (a plan asked for after it)
      const mine = () => still(get, sid) && get().hwRunPlan?.id === id && get().hwRunPlan?.status === "checking";
      try {
        await invoke("hw_run_load", { sessionId: sid, id, samples: traj.q, dt: traj.dt, drive });
        if (mine()) set({ hwRunPlan: { ...get().hwRunPlan!, status: "ready" } });
      } catch (e) {
        if (mine()) set({ hwRunPlan: { ...get().hwRunPlan!, status: "refused", why: String(e) } });
      }
    },

    async hwRunPress(hold) {
      const s = get();
      const v = hwRunView(s);
      const plan = s.hwRunPlan;
      const sid = s.hw?.sessionId;
      if ((v.state !== "ready" && v.state !== "running") || !plan || sid === undefined) return false;
      // holds are numbered up: an answer for one older than the newest asked
      // for says nothing (a late refusal is not put over a newer hold's run)
      const key = `${sid}:${plan.id}`;
      if (newestRunHold.key !== key) newestRunHold = { key, hold: 0 };
      newestRunHold.hold = Math.max(newestRunHold.hold, hold);
      const older = () => newestRunHold.key === key && hold < newestRunHold.hold;
      // a press refused is said in the Run bar too (and in the Arm card, as any)
      const note = (refusal: string | null) => {
        const cur = get().hwRunPlan;
        if (older()) return;
        if (!still(get, sid) || cur?.id !== plan.id || cur.refusal === refusal) return;
        // its last refusal, said in the Arm card too, goes when a press is taken
        const said = refusal === null && cur.refusal !== null && get().hwError === cur.refusal;
        set({ hwRunPlan: { ...cur, refusal }, ...(said ? { hwError: null } : {}) });
      };
      try {
        // its first press: with every run a take, the take comes first, and
        // without one the arm does not move
        if (get().recRuns && recordedHold !== hold) {
          recordedHold = hold;
          const take = await get().recRunBegins(hold);
          if (take === "refused") note(get().recError ?? "the take could not begin");
          if (take !== "go") return false;
        }
        const on = await invoke<boolean>("hw_run", { sessionId: sid, hold, id: plan.id });
        if (on === true) note(null);
        else void get().recRunEnded(hold); // let go of before the arm heard of it
        return still(get, sid) && on === true;
      } catch (e) {
        // a reply for a plan since replaced, or an older hold, is not said
        // (nothing would clear it)
        if (!older() && still(get, sid) && get().hwRunPlan?.id === plan.id) set({ hwError: String(e) });
        note(String(e));
        void get().recRunEnded(hold);
        return false;
      }
    },

    async hwRunReportFetch(id) {
      const sid = get().hw?.sessionId;
      if (sid === undefined) return;
      // holds end one after another: only the newest reply is shown
      const seq = ++reportSeq;
      try {
        const r = await invoke<HwRunReport>("hw_run_report", { sessionId: sid, id });
        if (seq === reportSeq && still(get, sid) && get().hwRunPlan?.id === id) set({ hwRunReport: r });
      } catch {
        // gone from the arm meanwhile (another plan, a Stop that dropped it)
      }
    },

    async hwRunExport() {
      const s = get();
      const r = s.hwRunReport;
      if (!s.hw || !r || hwRunExportBlocked(s) !== null) return;
      const sid = s.hw.sessionId;
      const path = await whileBusy(get, set, () =>
        saveDialog({ defaultPath: `run-${r.id}.csv`, filters: RUN_FILTER }),
      );
      if (typeof path !== "string" || !still(get, sid)) return; // cancelled, busy, or gone
      const done = await request(get, set, "hw_run_export", { id: r.id, path });
      // undefined: refused (said in the Arm card) or the session gone
      // its rows as saved: a run held on afterwards (more rows) is not saved
      if (done !== undefined) set({ hwRunSaved: { id: r.id, rows: r.rows, name: path.split(/[\\/]/).pop() ?? path } });
    },

    hwJogRelease(hold) {
      // however a hold ends, it ends here: with it, the take it began
      void get().recRunEnded(hold);
      const sid = get().hw?.sessionId;
      if (sid === undefined) return;
      // a release lost on the way is covered by the heartbeat: the press dies
      invoke("hw_jog_release", { sessionId: sid, hold }).catch(() => {});
    },

    async hwSetJogSpeed(degPerS) {
      const v = clampJogSpeed(degPerS);
      if (!get().hw || v === get().hwJogSpeed) return;
      const sid = get().hw!.sessionId;
      if ((await request(get, set, "hw_jog_speed", { degPerS: v })) !== undefined && still(get, sid)) {
        set({ hwJogSpeed: v });
      }
    },

    async hwJogClear() {
      await request(get, set, "hw_jog_clear");
    },

    hwDragStart(onEnd) {
      beginDrag(get, set, onEnd);
    },

    hwCartStart(axis, dir, onEnd) {
      // the tool where the arm is: what the timer moves
      const { robot, frames, hwJogSpeed } = get();
      const from = robot ? frames[robot.tip] : undefined;
      if (from?.length !== 16) {
        endDrag();
        onEnd?.();
        return;
      }
      if (!beginDrag(get, set, onEnd)) return;
      cart = cartTicker(from, axis, dir, cartSpeed(hwJogSpeed), (t) => drag?.to(t));
    },

    hwDragTo(target) {
      drag?.to(target);
    },

    hwDragEnd() {
      endDrag();
    },
  };
}

// ---- test seams ----

/** Run the rAF flush now (test helper only). */
export function _flushHw(get: Get, set: Set): void {
  flush(get, set);
}

/** Drop all module-level stream state (test helper only). */
export function _resetHw(): void {
  endDrag();
  stopStream();
  settling = null;
  endedEarly.clear();
  for (const w of [...endWaits.values()]) w.wake(false);
  lastAnalyze = 0;
}
