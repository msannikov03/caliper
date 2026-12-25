// ============================================================
// pilot/pilot.ts — a trained policy that drives the arm: the backend's words
// (pilot.rs, pilot_cmd.rs) and what the card and the store slice decide from
// them. No I/O here.
// ============================================================

import { SO101_JOINTS, type HwInfo, type HwTone } from "../hw/hw";
import type { RecFeed, RecPick } from "../rec/rec";
import type { TrajectoryDto } from "../store";

/** A camera the checkpoint was trained with. */
export interface PilotCamera {
  /** the checkpoint's own key, "observation.images.camera1" */
  key: string;
  /** what the robot's camera was called, "top" */
  robot: string;
  width: number;
  height: number;
}

/** How its body joints are said: degrees, or LeRobot's older −100 to 100. */
export type PilotUnits = "degrees" | "hundred";

/** What a checkpoint says of itself. */
export interface PilotLook {
  dir: string;
  /** Without saying where it is. */
  name: string;
  kind: string;
  /** actions in one answer, and how many of them it was made to play */
  chunk: number;
  steps: number;
  takesTask: boolean;
  trainedOn: string | null;
  trainSteps: number | null;
  cameras: PilotCamera[];
  /** null: nothing in it tells */
  units: PilotUnits | null;
  /** certain of it, not only likely */
  unitsSure: boolean;
  /** actions a second; null: neither it nor its dataset tells */
  fps: number | null;
  /** its dataset's folder, if that is on this computer */
  dataset: string | null;
}

export interface PilotFinding {
  code: string;
  severity: "error" | "warning" | "info";
  message: string;
}

/** The process that runs it. */
export interface PilotReady {
  device: string;
  lerobot: string;
  /** how long an answer took, ms */
  warmMs: number;
  /** its weights, statistics and settings: any change is another one */
  print: string;
}

/** What a hold came to: mirror of `ReportDto`, s. */
export interface PilotReport {
  time: number;
  waited: number;
  blocked: number;
  slowed: number;
  answers: number;
  slowest: number;
  heldBack: number[];
  /** time each joint was where it never was in training, s */
  outside: number[];
  /** it has run for a while, and the arm hardly moved against what it did in training */
  still: boolean;
}

/** Mirror of `PolicyDto`: how running it goes, with every state of the arm. */
export interface HwPolicy {
  run: number;
  running: boolean;
  thinking: boolean;
  approaching: boolean;
  blocked: string | null;
  ended: string | null;
  report: PilotReport | null;
}

/** What it would do from where the arm is. */
export interface PilotPreview {
  traj: TrajectoryDto;
  /** the arm would stop there: how far into it, s, and why */
  cut: { at: number; why: string } | null;
  /** how long the answer took, s */
  took: number;
}

const KINDS: Record<string, string> = {
  act: "ACT",
  smolvla: "SmolVLA",
  pi0: "π0",
  pi05: "π0.5",
  diffusion: "Diffusion Policy",
  vqbet: "VQ-BeT",
  groot: "GR00T",
  xvla: "X-VLA",
};

export const kindLabel = (kind: string): string => KINDS[kind] ?? kind;

/** The line under its name. */
export function lookLine(l: PilotLook): string {
  const parts = [`${l.chunk} action${l.chunk === 1 ? "" : "s"} an answer`];
  if (l.trainedOn) parts.push(`trained on ${l.trainedOn}`);
  if (l.trainSteps) parts.push(`${l.trainSteps.toLocaleString("en-US")} steps`);
  return parts.join(" · ");
}

/** Which of the arm's cameras stands for each of the policy's: an id, or null for "none".
 *  Not in it: nobody has said. */
export type CameraMap = Record<string, string | null>;

/** The cameras that can be given to it: read now, and named in Record. */
export interface NamedFeed {
  id: string;
  name: string;
  width: number;
  height: number;
}

export function namedFeeds(picks: RecPick[], feeds: RecFeed[]): NamedFeed[] {
  return picks.flatMap((p) => {
    const f = feeds.find((x) => x.id === p.id);
    return f ? [{ id: p.id, name: p.name, width: f.format.width, height: f.format.height }] : [];
  });
}

/** What was said, where that camera is still there; else the camera of the same name. */
export function matchCameras(cameras: PilotCamera[], feeds: NamedFeed[], said: CameraMap): CameraMap {
  const out: CameraMap = {};
  for (const c of cameras) {
    const s = said[c.key];
    const id = s !== undefined && (s === null || feeds.some((f) => f.id === s)) ? s : undefined;
    const same = feeds.find((f) => f.name === c.robot)?.id;
    const m = id !== undefined ? id : same;
    if (m !== undefined) out[c.key] = m;
  }
  return out;
}

export const FPS = { min: 1, default: 30, max: 100 } as const;
/** How far below the surface its goals may go, mm: pressing on it is part of many tasks. */
export const FLOOR = { min: 0, default: 10, max: 40, step: 5 } as const;
/** The most a joint turns, °/s (hw_link.rs FOLLOW_SPEED_DEG). */
export const PILOT_SPEED = { min: 30, default: 60, max: 240, step: 10 } as const;

/** A whole number typed in a field, within `lo` to `hi`; null: not one. */
export function wholeNumber(text: string, lo: number, hi: number): number | null {
  const n = Number(text);
  return text.trim() !== "" && Number.isInteger(n) && n >= lo && n <= hi ? n : null;
}

/** How it is to be run: what `pilot_terms` is told. */
export interface PilotTerms {
  units: PilotUnits;
  fps: number;
  steps: number;
  task: string;
  floorMm: number;
  cameras: { key: string; id: string | null }[];
  /** the dataset at hand, in the Record card: it may be the one it was trained on */
  dataset: string | null;
}

export interface PilotSaid {
  look: PilotLook;
  units: PilotUnits | null;
  cameras: CameraMap;
  fps: number | null;
  steps: number | null;
  task: string;
  floorMm: number;
}

/** All of it said, or what is missing. */
export function termsOf(s: PilotSaid): Omit<PilotTerms, "dataset"> | string {
  const open = s.look.cameras.find((c) => !(c.key in s.cameras));
  if (open) return `say which camera is its "${open.robot}"`;
  if (!s.units) return "say how it counts its joints: degrees, or −100 to 100";
  if (s.fps === null) return `actions a second go from ${FPS.min} to ${FPS.max}`;
  if (s.steps === null) return `it looks again after 1 to ${s.look.chunk} actions`;
  if (s.look.takesTask && !s.task.trim()) return "say the task, in the words it was trained with";
  return {
    units: s.units,
    fps: s.fps,
    steps: s.steps,
    task: s.task.trim(),
    floorMm: s.floorMm,
    cameras: s.look.cameras.map((c) => ({ key: c.key, id: s.cameras[c.key] })),
  };
}

/** Why it cannot be run, or asked what it would do, now; null: it can. `terms`: what
 *  [`termsOf`] said. */
export function runBlocker(s: {
  loaded: boolean;
  terms: object | string;
  findings: PilotFinding[];
  moveBlocked: string | null;
}): string | null {
  if (!s.loaded) return "load the policy first";
  if (typeof s.terms === "string") return s.terms;
  const bad = s.findings.find((f) => f.severity === "error");
  return bad?.message ?? s.moveBlocked;
}

/** Said to a jog, a Go or a Run of a plan pressed meanwhile. */
export const PILOTED = "a policy drives the arm: let go of its Run first";

/** It drives the arm now. */
export const isPiloted = (hw: HwInfo | null): boolean => !!hw?.policy?.running;

/** The line under Run. */
export function pilotLine(p: HwPolicy | null | undefined): { text: string; tone: HwTone } {
  if (p?.running) {
    if (p.blocked) return { text: `stands: ${p.blocked}`, tone: "warn" };
    if (p.thinking) return { text: "it looks, and thinks", tone: "idle" };
    if (p.approaching) return { text: "slowly to where it starts", tone: "warn" };
    return { text: "it drives the arm", tone: "ok" };
  }
  if (p?.ended) return { text: `stopped: ${p.ended}`, tone: "danger" };
  return { text: "hold Run: the arm goes slowly to where it starts, then does what it says", tone: "idle" };
}

/** How long the arm stands after each answer, s. The next is asked for ahead only while less
 *  than half of it would be over by the time it came (`Player::wants` in caliper-policy,
 *  whose test has the numbers this one's has). */
export function pauseOf(chunk: number, steps: number, fps: number, takes: number): number {
  const acts = (chunk - 1) / fps;
  if (takes + 0.06 <= acts / 2) return 0;
  // (it goes on with what is left of the one before; on average, if it asks again at once)
  return Math.max(0, takes - Math.min(acts - Math.min(steps / fps, acts), acts / 2));
}

/** Said once it is loaded, of one whose answers come too late to go on without a stop;
 *  null: it keeps up. */
export function slowLine(look: PilotLook, warmMs: number, fps: number | null, steps: number | null): string | null {
  const [thinks, rate] = [warmMs / 1000, fps ?? FPS.default];
  const pause = pauseOf(look.chunk, steps ?? look.steps, rate, thinks);
  if (pause < 0.1) return null;
  const why = `An answer takes ${secs(thinks)} here and is ${secs(look.chunk / rate)} of motion: the arm will stand for about ${secs(pause)} after each.`;
  return look.kind === "diffusion"
    ? `${why} Fewer denoising steps are faster: in its config.json, "noise_scheduler_type": "DDIM" and "num_inference_steps": 10.`
    : `${why} A faster GPU helps.`;
}

/** A Python in its list: the environment it is of, not the way there. */
export function pythonName(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  const bin = Math.max(parts.lastIndexOf("bin"), parts.lastIndexOf("Scripts"));
  const env = bin > 0 ? parts.slice(0, bin) : parts;
  return env.slice(-2).join("/") || path;
}

const jointName = (j: number) => SO101_JOINTS[j] ?? `joint ${j + 1}`;
const secs = (s: number) => `${s.toFixed(1)} s`;

/** What is worth saying of a hold: how long, then only what went another way than the
 *  policy meant. */
export function reportLines(r: PilotReport): string[] {
  if (r.answers === 0) return [];
  const of = (s: number) => s >= 0.1 && s >= 0.02 * r.time;
  const answers = `${r.answers} answer${r.answers === 1 ? "" : "s"}, the slowest ${r.slowest.toFixed(2)} s`;
  const lines = [`${secs(r.time)}: ${answers}`];
  if (of(r.waited)) lines.push(`stood ${secs(r.waited)} waiting for its next answer`);
  if (of(r.blocked)) lines.push(`stood ${secs(r.blocked)} because its way was not clear`);
  if (of(r.slowed)) lines.push(`${secs(r.slowed)} behind it: it asked for more than the speed allows`);
  r.heldBack.forEach((s, j) => {
    if (of(s)) lines.push(`${jointName(j)} was held at its limit for ${secs(s)}`);
  });
  r.outside.forEach((s, j) => {
    if (of(s)) lines.push(`${jointName(j)} was for ${secs(s)} where it never was in training`);
  });
  if (r.still) {
    lines.push(
      "the arm hardly moved, against what it did in training: the policy may have collapsed to one pose, or not know what it sees",
    );
  }
  return lines;
}
