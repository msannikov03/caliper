// ============================================================
// hw/hw.ts — pure helpers for the hardware session (0.5): one SO-101, real
// or virtual, read by a backend thread (src-tauri/src/hw.rs). PURE and
// headless: no React, no Tauri, no store, so vitest drives every function.
//
// Wire discipline, as for the live sim: "hw://state" arrives ~33 times a
// second; the store stashes only the latest event and one rAF flush turns it
// into a single set(). Nothing here moves the arm: the session only reads it,
// holds it, lets it go, and stops it.
// ============================================================

import type { HwJointCheck } from "./calcheck";
import type { HwRangeRow } from "./calrecord";
import type { HwLeader } from "./leader";
import type { HwPolicy } from "../pilot/pilot";

/** The port name that stands for the virtual SO-101. */
export const VIRTUAL_PORT = "virtual";

export type HwSeverity = "error" | "warn" | "info";

/** Camel-case mirror of `HwPortDto`. */
export interface HwPort {
  /** the path to connect to, or "virtual" */
  name: string;
  /** the USB adapter's product or maker, when known */
  description: string | null;
}

/** Camel-case mirror of `HwFindingDto`: one hardware-doctor finding. */
export interface HwFinding {
  /** stable code, H001-H014 */
  code: string;
  severity: HwSeverity;
  /** "elbow_flex (id 3)", or null for the bus as a whole */
  motor: string | null;
  message: string;
  fixHint: string | null;
}

/** Camel-case mirror of `HwConnectDto`. A refused connect is not an error: it
 *  carries what the doctor found. */
export interface HwConnectDto {
  sessionId: number | null;
  error: string | null;
  findings: HwFinding[];
}

/** Camel-case mirror of `MotorDto`. */
export interface HwMotor {
  id: number;
  name: string;
  /** raw encoder steps */
  position: number;
  /** servo units, ±1000 = its torque limit */
  load: number;
  /** V */
  voltage: number;
  temperatureC: number;
  /** "voltage" | "encoder" | "overheating" | "overload" */
  alarms: string[];
  /** the motor's own torque flag, as last read; null until read */
  torqueOn: boolean | null;
}

/** Camel-case mirror of `HwStateEvent` ("hw://state"). */
/** What the session holds: only a calibrated arm has a pose. */
export type HwLink = "arm" | "uncalibrated" | "calibrating";

/** Camel-case mirror of `CalibDto`: the recording, while calibrating. */
export interface HwCalib {
  middleSet: boolean;
  /** each motor's lowest, present and highest position so far; null until
   *  the middle is set */
  rows: HwRangeRow[] | null;
  /** why the recording stopped (a joint wrapped): set the middle again */
  error: string | null;
}

/** Camel-case mirror of `CheckDto`: the calibration check. */
export interface HwCheck {
  /** every joint has been to both stops: the rows are the final ones */
  final: boolean;
  rows: HwJointCheck[];
  /** why the check ended (a reading jumped or failed): start it again */
  error: string | null;
}

export interface HwStateEvent {
  sessionId: number;
  tick: number;
  t: number;
  link: HwLink;
  /** null without a calibration (uncalibrated, calibrating) */
  q: number[] | null;
  qd: number[] | null;
  /** column-major world matrices of the model's frames at `q`, unclamped */
  frames: number[][] | null;
  motors: HwMotor[];
  /** some motor's torque is on, as the motors said */
  holding: boolean;
  /** torque on went through and Stop has not latched since */
  enabled: boolean;
  estopped: boolean;
  /** Torque on now keeps the torque on: this app has held the arm since its
   * own torque-on, this session or the one before (no limp window) */
  keepsHold: boolean;
  /** reads per second over the last second */
  readHz: number;
  /** state reads that failed this session */
  readErrors: number;
  calib: HwCalib | null;
  check: HwCheck | null;
  /** the file the session's calibration is in, once it is in one */
  file: string | null;
  /** the calibration is only in its autosave, not where the user chose */
  unsaved: boolean;
  /** something to know beyond the last request's error */
  notice: string | null;
  /** the jog, once a calibrated arm has been read */
  jog: HwJog | null;
  /** the leader arm it can follow, if one is connected (absent = none) */
  leader?: HwLeader | null;
  /** the policy given to it, if one is, and how running it goes */
  policy?: HwPolicy | null;
}

/** Camel-case mirror of `JogDto`. */
export interface HwJog {
  speedDeg: number;
  /** why jogging stopped and the arm is held where it is: Clear to go on */
  latched: string | null;
  /** the latch's hold went through and no motor is known off (false while it
   *  is tried again, or a motor let go); absent = held */
  held?: boolean;
  /** the joint being jogged, if one is */
  joint: number | null;
  /** the pose a held "go to" heads for, if one is held */
  target: HwTarget | null;
  /** the plan loaded to run on the arm, if one is */
  run: HwRun | null;
}

/** A plan loaded to run on the arm (hold-to-run along its path). */
export interface HwRun {
  id: number;
  /** how far along, s of the plan's own timing */
  t: number;
  /** s of the plan's own timing */
  duration: number;
  /** its button is held */
  running: boolean;
  /** its fastest driven joint, rad/s of its own timing: at a jog speed below
   *  it, the run takes its time × peak ÷ speed */
  peak: number;
  /** why a new hold would be refused from where the arm is, in the words a
   *  press is refused with (the session's own check); null when it would run,
   *  or it is held, or done */
  off?: string | null;
}

/** One joint's error over a run (goal against reading), rad. */
export interface HwJointError {
  /** the largest |goal − reading| */
  max: number;
  /** the root mean square over every row */
  rms: number;
  /** when the largest was: the time held, s */
  atHeld: number;
  /** when the largest was: the plan's clock, s */
  atT: number;
}

/** A run's rows thinned for a chart (the peaks, the hold starts and the end
 *  kept). */
export interface HwRunSeries {
  /** the time held at each, s */
  held: number[];
  /** the plan's clock at each, s */
  t: number[];
  /** per row, the goal of each joint, rad */
  goal: number[][];
  /** per row, the reading of each joint, rad */
  measured: number[][];
  /** the rows a hold began at */
  starts: number[];
}

/** What the arm did while a plan's Run was held: `hw_run_report`. */
export interface HwRunReport {
  /** the plan's id */
  id: number;
  /** rows logged (all, not only the series') */
  rows: number;
  /** the time held in all, s */
  held: number;
  /** rows past the log's cap were not kept: it covers the first ones */
  truncated: boolean;
  /** the joints the run drove; the others were held where they were */
  drive: boolean[];
  /** the gripper (0-based), if it stopped on something: its gap is its
   *  squeeze, no lag (absent = none) */
  gripped?: number | null;
  /** per joint, over every row */
  joints: HwJointError[];
  series: HwRunSeries;
}

/** A held "go to" (hold-to-run, a straight line in joint space). */
export interface HwTarget {
  /** the arm's goals are at the pose, as far as it reaches */
  arrived: boolean;
  /** joints (0-based) the pose takes past their soft limits: they stop short */
  short: number[];
}

/** Camel-case mirror of `HwEndedEvent` ("hw://ended"). */
export interface HwEndedEvent {
  sessionId: number;
  /** "stopped" | "superseded" | "error: <detail>" */
  reason: string;
  findings: HwFinding[];
}

/** The store's view of a connected arm. */
export interface HwInfo {
  sessionId: number;
  /** what it was connected as: a port path, or VIRTUAL_PORT */
  port: string;
  /** false until the first state event lands */
  seen: boolean;
  holding: boolean;
  enabled: boolean;
  estopped: boolean;
  keepsHold: boolean;
  motors: HwMotor[];
  readHz: number;
  readErrors: number;
  /** null until the first state event lands */
  link: HwLink | null;
  calib: HwCalib | null;
  check: HwCheck | null;
  file: string | null;
  unsaved: boolean;
  notice: string | null;
  jog: HwJog | null;
  leader?: HwLeader | null;
  policy?: HwPolicy | null;
}

export function hwInfoFromConnect(sessionId: number, port: string): HwInfo {
  return {
    sessionId,
    port,
    seen: false,
    holding: false,
    enabled: false,
    estopped: false,
    keepsHold: false,
    motors: [],
    readHz: 0,
    readErrors: 0,
    link: null,
    calib: null,
    check: null,
    file: null,
    unsaved: false,
    notice: null,
    jog: null,
    leader: null,
    policy: null,
  };
}

/** What the "hw://state" handler does with an event: stash it if it is of the
 *  current session, or of a newer one while a connect is in flight (its events
 *  can beat the hw_connect reply); drop anything else. */
export type HwEventFate = "stash" | "drop";
export function classifyHwEvent(
  cur: HwInfo | null,
  evSessionId: number,
  connectsInFlight: number,
): HwEventFate {
  if (cur && evSessionId === cur.sessionId) return "stash";
  if (connectsInFlight > 0 && (!cur || evSessionId > cur.sessionId)) return "stash";
  return "drop";
}

/** What the rAF flush does with the stashed event: apply it (current session),
 *  keep it (a session not adopted yet: the connect reply is in flight), or
 *  drop it (nothing stashed, or an older session). */
export type HwFlushFate = "apply" | "keep" | "drop";
export function hwFlushFate(cur: HwInfo | null, ev: HwStateEvent | null): HwFlushFate {
  if (!ev) return "drop";
  if (!cur) return "keep";
  if (ev.sessionId === cur.sessionId) return "apply";
  return ev.sessionId > cur.sessionId ? "keep" : "drop";
}

/** The single per-frame store patch for one state event: the pose and frames
 *  go through the fields every other pose source uses. */
export function hwStatePatch(
  prev: HwInfo,
  ev: HwStateEvent,
): { q?: number[]; frames?: number[][]; hw: HwInfo } {
  return {
    // no pose without a calibration: the model stays where it was
    ...(ev.q && ev.frames ? { q: ev.q, frames: ev.frames } : {}),
    hw: {
      ...prev,
      seen: true,
      holding: ev.holding,
      enabled: ev.enabled,
      estopped: ev.estopped,
      keepsHold: ev.keepsHold,
      motors: ev.motors,
      readHz: ev.readHz,
      readErrors: ev.readErrors,
      link: ev.link,
      calib: ev.calib,
      check: ev.check,
      file: ev.file,
      unsaved: ev.unsaved,
      notice: ev.notice,
      jog: ev.jog,
      leader: ev.leader ?? null,
      policy: ev.policy ?? null,
    },
  };
}

/** Store patch for "hw://ended": the session is gone either way. Only an
 *  error end says anything, with the doctor's findings on the way out. */
export function hwEndedPatch(ev: HwEndedEvent): {
  hw: null;
  hwError: string | null;
  hwFindings: HwFinding[] | null;
} {
  if (ev.reason === "stopped" || ev.reason === "superseded")
    return { hw: null, hwError: null, hwFindings: null };
  const detail = ev.reason.replace(/^error:\s*/, "");
  // a calibration that could not be undone: the motors are not as they were
  const left = /left uncalibrated/.test(detail);
  return {
    hw: null,
    hwError: left
      ? `The session ended: ${detail}.`
      : `The arm was lost: ${detail}. It is left as it was.`,
    hwFindings: ev.findings.length ? ev.findings : null,
  };
}

export type HwTone = "ok" | "warn" | "danger" | "idle";

/** What the connect card shows and offers for the arm's state. The torque
 *  button follows what the motors DO (`holding`), not `enabled`: after Stop and
 *  Clear stop the arm still holds while `enabled` is false. */
export interface HwControls {
  /** the status pill */
  label: string;
  tone: HwTone;
  /** one line under the pill, or null */
  detail: string | null;
  /** `keep`: Torque on takes over the hold this app keeps, refused (nothing
   *  done) if it is gone, never the torque cycle */
  torque: { label: string; on: boolean; keep?: boolean; disabled: boolean; title: string };
  stop: { label: string; clear: boolean };
  doctor: { disabled: boolean; title: string };
}

export function hwControls(hw: HwInfo): HwControls {
  const known = hw.motors.filter((m) => m.torqueOn !== null);
  const on = known.filter((m) => m.torqueOn).length;
  const unread = !hw.seen || known.length < hw.motors.length;
  // some motors hold and some let go: only when every flag is known (an
  // unread one is not a motor that let go)
  const partly = !unread && on > 0 && on < hw.motors.length;
  let label: string;
  let tone: HwTone;
  if (!hw.seen) {
    label = "Connecting";
    tone = "idle";
  } else if (hw.estopped) {
    // the latch outranks everything: it is what refuses Torque on
    label = unread ? "Stopped · torque unknown" : hw.holding ? "Stopped · holding" : "Stopped · limp";
    tone = "danger";
  } else if (hw.link === "calibrating") {
    label = "Calibrating";
    tone = "warn";
  } else if (hw.link === "uncalibrated") {
    label = "Uncalibrated";
    tone = "warn";
  } else if (hw.check) {
    label = "Checking";
    tone = "warn";
  } else if (unread) {
    // a torque read failed: the flags are unknown until the next one lands
    label = "Torque unknown";
    tone = "warn";
  } else if (partly) {
    label = `Holding ${on} of ${hw.motors.length}`;
    tone = "warn";
  } else if (hw.holding) {
    label = "Holding";
    tone = "ok";
  } else {
    label = "Limp";
    tone = "idle";
  }
  // what keeps the torque off, besides the latch: the arm is being calibrated
  // or checked by hand, or has no calibration to hold with
  const busyLink =
    hw.link === "calibrating"
      ? "finish or cancel the calibration first"
      : hw.link === "uncalibrated"
        ? "calibrate the arm first, or write its file to it"
        : hw.check
          ? "end the check first"
          : null;
  // held by this app since its own torque-on (decisions 14, 18b)
  const resume =
    hw.holding && !hw.enabled && hw.keepsHold && hw.link === "arm" && !hw.check && !hw.estopped && !partly;
  const detail = hw.estopped
    ? "Stop latched: Torque on is refused until it is cleared."
    : hw.link === "uncalibrated" || hw.link === "calibrating"
      ? "No pose without a calibration: the model on screen is not the arm."
      : partly
      ? "Some motors let go on their own (a reset or a voltage dip): turn the torque off, then on."
      : resume
      ? "Holding as this app left it: Torque on takes it over without letting go; if a motor let go or reports an alarm meanwhile, it changes nothing and says so. To let it go limp, Torque on, then off."
      : hw.holding && !hw.enabled && hw.link === "arm" && !hw.check
      ? "Holding, but the torque was not turned on since a Stop or the connect: nothing moves it until Torque off, then on (support the arm first)."
      : null;
  // holding (or partly) → offer to let go; limp → offer to hold. Held by this
  // app since its own torque-on → offer to take it over (nothing goes limp)
  const letGo = hw.holding && !resume;
  const torque = resume
    ? {
        label: "Torque on",
        on: true,
        keep: true,
        disabled: unread || busyLink !== null,
        title: busyLink ?? "keep holding the arm: the torque stays on (if the hold is gone, nothing changes)",
      }
    : letGo
    ? {
        label: "Torque off",
        on: false,
        disabled: false,
        title: "the arm goes limp: support it first",
      }
    : {
        label: "Torque on",
        on: true,
        disabled: hw.estopped || unread || busyLink !== null,
        title: hw.estopped
          ? "clear the stop first"
          : busyLink
            ? busyLink
            : unread
              ? "reading the motors' torque…"
              : "hold the arm where it is (a joint resting just past its range is moved to it)",
      };
  const doctorBlocked = hw.holding || unread || hw.link === "calibrating";
  return {
    label,
    tone,
    detail,
    torque,
    stop: hw.estopped ? { label: "Clear stop", clear: true } : { label: "Stop", clear: false },
    doctor: {
      disabled: doctorBlocked,
      title:
        hw.link === "calibrating"
          ? "finish or cancel the calibration first"
          : doctorBlocked
            ? "turn the torque off first: the doctor checks a limp arm"
            : "check every motor: wiring, ids, voltage, temperature, calibration, settings",
    },
  };
}

/** Motor readings worth a colour: alarms, heat, a sagging supply. Thresholds
 *  are the STS3215's: it trips at 70 °C by default and runs on 6-8.4 V (the
 *  doctor checks each servo's own limits; this is only the glance). */
export function motorTone(m: HwMotor): HwTone {
  if (m.alarms.length > 0 || m.temperatureC >= 65) return "danger";
  if (m.temperatureC >= 55 || m.voltage < 6.0) return "warn";
  return "ok";
}

/** The six motors in one line, for the folded motors card: the hottest and
 *  the lowest supply, coloured by the worst motor. */
export function motorsSummary(motors: HwMotor[]): { label: string; tone: HwTone } {
  if (motors.length === 0) return { label: "", tone: "idle" };
  const hot = Math.max(...motors.map((m) => m.temperatureC));
  const low = Math.min(...motors.map((m) => m.voltage));
  const rank: Record<HwTone, number> = { idle: 0, ok: 1, warn: 2, danger: 3 };
  const tone = motors.map(motorTone).reduce((a, b) => (rank[b] > rank[a] ? b : a), "ok" as HwTone);
  return { label: `${hot} °C · ${low.toFixed(1)} V`, tone };
}

/** A port as the picker lists it. */
export function portLabel(p: HwPort): string {
  if (p.name === VIRTUAL_PORT) return p.description ?? "Virtual SO-101";
  return p.description ? `${p.name} — ${p.description}` : p.name;
}

/** Why Connect cannot go yet, or null. A real port needs the arm's LeRobot
 *  calibration file; the virtual arm brings its own. */
export function connectBlocker(port: string | null, robotIsSo101: boolean): string | null {
  if (!robotIsSo101) return "load the SO-101 first: the arm is mirrored on it";
  if (!port) return "pick a port";
  return null;
}

/** What connecting a real arm without its calibration file gets you. */
export function connectNote(port: string | null, calibration: string | null): string | null {
  if (!port || port === VIRTUAL_PORT || calibration) return null;
  return "no calibration file: the arm connects uncalibrated (readings, no pose), to calibrate it or write its file to it";
}

/** The SO-101's joints, in order: what the backend's model check expects. */
export const SO101_JOINTS = [
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
  "gripper",
];

/** The backend's `check_so101_model`, mirrored: six joints, each named as the
 *  SO-101's or by its servo id ("1".."6"). */
export function isSo101(jointNames: readonly string[] | null | undefined): boolean {
  return (
    !!jointNames &&
    jointNames.length === SO101_JOINTS.length &&
    jointNames.every((n, i) => n === SO101_JOINTS[i] || n === String(i + 1))
  );
}
