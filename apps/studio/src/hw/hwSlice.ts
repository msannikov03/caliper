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
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type { StudioState } from "../store";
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
  type HwStateEvent,
} from "./hw";

type Get = () => StudioState;
type Set = (p: Partial<StudioState>) => void;

const PORT_KEY = "caliper.hw.port";
const CAL_KEY = "caliper.hw.calibration";
/** how often the singularity HUD re-analyses the mirrored arm */
const ANALYZE_EVERY_MS = 200;

export interface HwSlice {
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
  hwTorque: (on: boolean) => Promise<void>;
  /** Hold and latch. Never waits behind another request. */
  hwStop: () => Promise<void>;
  hwClearStop: () => Promise<void>;
  /** Run the hardware doctor (a limp arm only). */
  hwDoctor: () => Promise<void>;
  dismissHwFindings: () => void;
}

// ---- module state (one Studio window, one session) ----
let rafId = 0;
/** the newest un-applied "hw://state" payload; replaced, never queued */
let latest: HwStateEvent | null = null;
let unlisten: UnlistenFn[] = [];
let subscribed = false;
let connectsInFlight = 0;
/** bumped by every forced end: a connect reply from before it is not adopted */
let epoch = 0;
/** an end that beat its connect reply, for that reply to apply */
let endedEarly: HwEndedEvent | null = null;
let lastAnalyze = 0;

/** The end of session `id` that beat its connect reply, if one did. (A function,
 *  so the compiler does not take the reset at the top of connectHw as final:
 *  onEnded sets it while the reply is awaited.) */
function endedBefore(id: number): HwEndedEvent | null {
  return endedEarly?.sessionId === id ? endedEarly : null;
}

/** The arm owns the pose: a session is up, or one is being connected. */
export function hwOwnsPose(s: StudioState): boolean {
  return s.hw !== null || connectsInFlight > 0;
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

async function subscribe(get: Get, set: Set): Promise<void> {
  if (subscribed) return;
  subscribed = true;
  try {
    // one at a time, each handle banked as it resolves (see subscribeLive)
    unlisten.push(await listen<HwStateEvent>("hw://state", (e) => onState(e.payload, get, set)));
    unlisten.push(await listen<HwEndedEvent>("hw://ended", (e) => onEnded(e.payload, get, set)));
  } catch (e) {
    stopStream();
    throw e;
  }
}

function stopStream(): void {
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
  if (classifyHwEvent(get().hw, ev.sessionId, connectsInFlight) === "drop") return;
  latest = ev;
  scheduleFlush(get, set);
}

function onEnded(ev: HwEndedEvent, get: Get, set: Set): void {
  const cur = get().hw;
  if (cur) {
    if (ev.sessionId === cur.sessionId) teardown(hwEndedPatch(ev), set);
    return;
  }
  // no session yet: this may be the one a connect in flight is about to adopt
  if (connectsInFlight > 0) endedEarly = ev;
}

function teardown(patch: Partial<StudioState>, set: Set): void {
  stopStream();
  set({ hw: null, hwBusy: false, ...patch });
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
      // bump _reqId as playback does: an in-flight get_frames / solve_ik reply
      // must not paint over the arm
      set({ ...hwStatePatch(cur!, ev!), _reqId: get()._reqId + 1 });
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
  if (!get().hw && !subscribed && connectsInFlight === 0) return;
  teardown({}, set);
  void invoke("hw_disconnect").catch(() => {});
}

/** A request to the session thread, with the busy flag around it. */
async function request<T>(
  get: Get,
  set: Set,
  cmd: string,
  args?: Record<string, unknown>,
): Promise<T | undefined> {
  if (!get().hw) return undefined;
  set({ hwBusy: true, hwError: null });
  try {
    return await invoke<T>(cmd, args);
  } catch (e) {
    set({ hwError: String(e) });
    return undefined;
  } finally {
    set({ hwBusy: false });
  }
}

export function hwSlice(set: Set, get: Get): HwSlice {
  return {
    hw: null,
    hwPorts: [],
    hwPort: remembered(PORT_KEY),
    hwCalibration: remembered(CAL_KEY),
    hwConnecting: false,
    hwBusy: false,
    hwError: null,
    hwFindings: null,

    async refreshHwPorts() {
      try {
        const hwPorts = await invoke<HwPort[]>("hw_ports");
        const cur = get().hwPort;
        // a remembered port that is not plugged in now is not offered
        const hwPort = cur && hwPorts.some((p) => p.name === cur) ? cur : null;
        set({ hwPorts, hwPort });
      } catch (e) {
        set({ hwError: String(e) });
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
      if (s.hw || s.hwConnecting || s.mode !== "jog") return;
      if (connectBlocker(port, s.hwCalibration, isSo101(s.robot?.jointNames))) return;
      const myEpoch = epoch;
      connectsInFlight += 1;
      endedEarly = null;
      set({ hwConnecting: true, hwError: null, hwFindings: null });
      try {
        // listen first: the session's first events can beat the reply
        await subscribe(get, set);
        const dto = await invoke<HwConnectDto>("hw_connect", {
          req: { port, calibration: port === VIRTUAL_PORT ? null : s.hwCalibration },
        });
        if (dto.sessionId === null) {
          set({
            hwError: dto.error ?? "the arm refused to connect",
            hwFindings: dto.findings.length ? dto.findings : null,
          });
          if (!get().hw) stopStream();
          return;
        }
        if (epoch !== myEpoch) {
          // the robot or the mode changed while connecting: not this robot's arm
          void invoke("hw_disconnect").catch(() => {});
          return;
        }
        const early = endedBefore(dto.sessionId);
        if (early) {
          teardown(hwEndedPatch(early), set);
          return;
        }
        set({
          hw: hwInfoFromConnect(dto.sessionId, port!),
          // the arm owns the pose from here: no baked clip, no stale IK verdict
          traj: null,
          simTraj: null,
          playing: false,
          playhead: 0,
          ikOk: null,
          ikResidual: null,
        });
        scheduleFlush(get, set);
      } catch (e) {
        set({ hwError: String(e) });
        if (!get().hw) stopStream();
      } finally {
        connectsInFlight -= 1;
        endedEarly = null;
        set({ hwConnecting: false });
      }
    },

    async disconnectHw() {
      if (!get().hw) return;
      try {
        await invoke("hw_disconnect");
      } catch (e) {
        set({ hwError: String(e) });
      }
      // the "stopped" end normally tears down; if it has not landed, do it here
      if (get().hw) teardown({}, set);
    },

    async hwTorque(on) {
      await request(get, set, "hw_torque", { on });
    },

    async hwStop() {
      // not through `request`: Stop goes out even while another request is
      // waiting, and does not touch the busy flag that request owns
      if (!get().hw) return;
      try {
        await invoke("hw_stop");
      } catch (e) {
        set({ hwError: String(e) });
      }
    },

    async hwClearStop() {
      await request(get, set, "hw_clear_stop");
    },

    async hwDoctor() {
      set({ hwFindings: null });
      const findings = await request<HwFinding[]>(get, set, "hw_doctor");
      if (findings) set({ hwFindings: findings });
    },

    dismissHwFindings() {
      set({ hwFindings: null, hwError: null });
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
  stopStream();
  connectsInFlight = 0;
  endedEarly = null;
  lastAnalyze = 0;
}
