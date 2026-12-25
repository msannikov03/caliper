// ============================================================
// rec/rec.ts — recording demonstrations: the backend's words (rec.rs), and the
// decisions the card and the store slice make from them. No I/O here.
// ============================================================

import { plainKey } from "../keys";

export interface RecFormat {
  width: number;
  height: number;
  fps: number;
}

/** A camera that can be picked. */
export interface RecCamera {
  id: string;
  name: string;
  formats: RecFormat[];
}

/** A camera being read. */
export interface RecFeed {
  id: string;
  /** its name in the open dataset */
  name: string | null;
  format: RecFormat;
  /** pictures so far */
  seq: number;
  error: string | null;
}

/** The arm or a camera, as the recorder hears it. */
export interface RecSource {
  name: string;
  ageMs: number | null;
  /** per second, lately */
  rate: number;
  ok: boolean;
}

export interface RecFault {
  source: string;
  /** seconds into the take */
  at: number;
  what: string;
}

export type RecTakeState =
  | { is: "recording" }
  | { is: "waiting" }
  | { is: "saving" }
  | { is: "saved"; episode: number }
  | { is: "failed"; why: string };

export interface RecTake {
  id: number;
  task: string;
  state: RecTakeState;
  rows: number;
  seconds: number;
  /** why it is bad; a good one has none */
  faults: RecFault[];
  repeated: number[];
  missing: number[];
}

/** Something the dataset doctor has to say. */
export interface RecNote {
  code: string;
  severity: string;
  episode: number | null;
  message: string;
}

export interface RecDataset {
  /** Which opening it is: what is asked of an earlier one is refused. */
  id: number;
  root: string;
  sessionId: number;
  fps: number;
  episodes: number;
  sources: RecSource[];
  /** the arm holds a goal: without one there is no action to record */
  commanded: boolean;
  takes: RecTake[];
  checked: number;
  notes: RecNote[];
}

export interface RecStatus {
  cameras: RecFeed[];
  dataset: RecDataset | null;
}

/** A camera the person picked, and what it is to be called in the dataset. */
export interface RecPick {
  id: string;
  name: string;
  format: RecFormat;
}

export const sameFormat = (a: RecFormat, b: RecFormat): boolean =>
  a.width === b.width && a.height === b.height && a.fps === b.fps;

export const formatKey = (f: RecFormat): string => `${f.width}x${f.height}@${f.fps}`;

export const formatLabel = (f: RecFormat): string => `${f.width} × ${f.height} · ${f.fps}/s`;

/** What a camera starts at: 640 × 480 at 30, what most policies are trained on,
 *  or what comes nearest: the size first, then the rate. */
export function firstFormat(formats: RecFormat[]): RecFormat | null {
  const off = (f: RecFormat) =>
    Math.abs(Math.log((f.width * f.height) / (640 * 480))) * 10 + Math.abs(f.fps - 30) / 30;
  // (a picture's size has to be even to be a video)
  const can = formats.filter((f) => f.width % 2 === 0 && f.height % 2 === 0);
  return can.reduce<RecFormat | null>((best, f) => (best === null || off(f) < off(best) ? f : best), null);
}

const NAMES = ["front", "wrist", "top", "side"];

/** A name for the next camera: the ones LeRobot's SO-101 sets use. */
export function nextName(taken: string[]): string {
  const free = NAMES.find((n) => !taken.includes(n));
  if (free) return free;
  for (let i = NAMES.length + 1; ; i++) if (!taken.includes(`camera${i}`)) return `camera${i}`;
}

/** Why a camera cannot be called this, or null. */
export function nameProblem(name: string, others: string[]): string | null {
  if (!name) return "give the camera a name";
  if (!/^[A-Za-z0-9_-]+$/.test(name)) return "letters, digits, - and _ only";
  if (name === "arm" || name === "disk") return `a camera cannot be called ${name}`;
  if (others.some((o) => o.toLowerCase() === name.toLowerCase())) return `two cameras are called ${name}`;
  return null;
}

/** Why no dataset can be opened now, or null. */
export function openBlocker(p: {
  /** the arm is calibrated and connected */
  arm: boolean;
  root: string | null;
  picks: RecPick[];
  feeds: RecFeed[];
}): string | null {
  if (!p.arm) return "calibrate the arm first";
  if (!p.root) return "choose where the dataset goes";
  for (const [i, c] of p.picks.entries()) {
    const others = p.picks.filter((_, j) => j !== i).map((o) => o.name);
    const bad = nameProblem(c.name, others);
    if (bad) return bad;
    const feed = p.feeds.find((f) => f.id === c.id);
    if (!feed) return `${c.name} is not running`;
    if (feed.error) return `${c.name}: ${feed.error}`;
  }
  return null;
}

/** The take being recorded, if one is. */
export const recordingTake = (d: RecDataset): RecTake | null =>
  d.takes.find((t) => t.state.is === "recording") ?? null;

/** The take that waits for a word: the newest one not decided on. */
export function waitingTake(d: RecDataset): RecTake | null {
  const open = d.takes.filter((t) => t.state.is === "waiting" || t.state.is === "failed");
  return open[open.length - 1] ?? null;
}

/** Why no take can begin now, or null: said before the demonstration, not
 *  after it. */
export function startBlocker(d: RecDataset, task: string): string | null {
  if (!task.trim()) return "say what the task is first";
  const silent = d.sources.filter((s) => !s.ok).map((s) => s.name);
  if (d.sources.length === 0) return "nothing is coming in yet";
  if (silent.length > 0) return `nothing is coming from ${silent.join(", ")}`;
  if (!d.commanded) return "the arm holds no goal: turn its torque on first";
  return null;
}

/** Why no episode can be replayed now, or null. */
export function replayBlocker(p: {
  d: RecDataset;
  /** the arm is read, and can take a plan */
  arm: boolean;
  following: boolean;
  running: boolean;
}): string | null {
  if (recordingTake(p.d)) return "a take is being recorded: end it first";
  if (p.following) return "Follow is on: switch it off first";
  if (p.running) return "the arm is running a plan: let go of Run first";
  if (!p.arm) return "the arm is not read yet";
  return null;
}

/** How long a replay takes at the speed it runs at, and what that is of the speed it
 *  was recorded at. */
export function replayPace(secs: number, rate: number): string {
  const pct = Math.max(1, Math.round(rate * 100));
  return `${secs.toFixed(1)} s, ${pct === 100 ? "as fast as it was recorded" : `at ${pct}% of its speed`}`;
}

/** What is wrong with a take, one line per source. */
export const faultLines = (t: RecTake): string[] => [
  ...(t.state.is === "failed" ? [`not saved: ${t.state.why}`] : []),
  ...t.faults.map((f) => `${f.source}, at ${f.at.toFixed(1)} s: ${f.what}`),
];

/** Pictures lost here and there: no fault, but worth knowing. */
export function lostPictures(t: RecTake, cameras: string[]): string | null {
  const lost = t.missing
    .map((n, i) => ({ n, name: cameras[i] ?? `camera ${i + 1}` }))
    .filter((c) => c.n > 0)
    .map((c) => `${c.n} of ${c.name}`);
  return lost.length === 0 ? null : `pictures lost on the way: ${lost.join(", ")}`;
}

/** Rows that show a camera's last picture once more, for want of a new one. A few are
 *  how two clocks meet; more, and the camera gives fewer pictures than the dataset has
 *  rows (many do in the dark, whatever they are set to). */
export function repeatedPictures(t: RecTake, cameras: string[]): string | null {
  const slow = t.repeated
    .map((n, i) => ({ share: t.rows > 0 ? n / t.rows : 0, name: cameras[i] ?? `camera ${i + 1}` }))
    .filter((c) => c.share >= 0.05)
    .map((c) => `${Math.round(c.share * 100)}% of ${c.name}`);
  return slow.length === 0
    ? null
    : `rows with the same picture as the one before: ${slow.join(", ")}: too few pictures a second (more light, or another format)`;
}

export function takeLabel(t: RecTake): string {
  switch (t.state.is) {
    case "recording":
      return "recording";
    case "waiting":
      return t.faults.length > 0 ? "bad" : "good";
    case "saving":
      return "saving";
    case "saved":
      return `episode ${t.state.episode}`;
    case "failed":
      return "not saved";
  }
}

export function takeTone(t: RecTake): "ok" | "warn" | "danger" | "idle" {
  if (t.state.is === "failed") return "danger";
  if (t.state.is === "saving") return "idle";
  return t.faults.length > 0 ? "danger" : "ok";
}

/** What the doctor says, short enough for the card: the newest episode first,
 *  then the dataset; a kind of remark once (six joints that rest are one
 *  remark), with how many more there are of it. `rest`: kinds left out. */
export function newestNotes(d: RecDataset, most = 2): { notes: (RecNote & { more: number })[]; rest: number } {
  const kinds = new Map<string, RecNote & { more: number }>();
  for (const n of [...d.notes].sort((a, b) => (b.episode ?? -1) - (a.episode ?? -1))) {
    const kind = `${n.code} ${n.severity}`;
    const seen = kinds.get(kind);
    if (seen) seen.more += 1;
    else kinds.set(kind, { ...n, more: 0 });
  }
  const all = [...kinds.values()];
  return { notes: all.slice(0, most), rest: Math.max(0, all.length - most) };
}

export type RecKey = "record" | "keep" | "discard";

/** The recording keys, for hands that are busy with an arm: R begins and ends
 *  a take, K keeps the one that waits, X throws it away. Nothing while typing. */
export function recKey(e: Parameters<typeof plainKey>[0]): RecKey | null {
  const keys: Record<string, RecKey> = { r: "record", k: "keep", x: "discard" };
  return keys[plainKey(e) ?? ""] ?? null;
}
