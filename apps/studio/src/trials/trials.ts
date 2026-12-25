// Trials: the same thing run again and again on the arm, and a person saying of
// each try whether it worked. What counts as a try, and what so many tries can
// say, is decided here, without the store: a rate from a few tries is a range,
// and two rates that differ may well be the same.

import type { HwInfo } from "../hw/hw";
import type { TrajectoryDto } from "../store";

/** `void`: it does not count (the thing was not in its place…); it stays in the
 *  list, and how many there are is said. `null`: nobody has said yet. */
export type Verdict = "worked" | "failed" | "void" | null;

/** What a try was run with. */
export interface Conditions {
  /** What the plan was called, and its fingerprint: the same path and timing. */
  plan: string;
  print: string;
  speedDeg: number;
}

export interface Try {
  /** When it began, ISO. */
  at: string;
  /** From its first motion to its end, s. */
  seconds: number | null;
  /** How it ended: "done", or why it did not get there. Null: it still runs. */
  end: string | null;
  verdict: Verdict;
  with: Conditions;
}

export interface Series {
  id: string;
  name: string;
  tries: Try[];
}

export const DONE = "done";

// ===== what is a try =====

/** The try the arm is on: the plan loaded (each load has its own number). */
export interface OnArm {
  run: number;
  began: number;
}

/** What the arm's newest state means for the tries. `spent`: the plan loaded
 *  that had its try already: held on, or taken up again after a stop, it is not
 *  another one. */
export type Step = { is: "begins"; run: number } | { is: "ends"; end: string } | null;

export function step(on: OnArm | null, spent: number, hw: HwInfo | null): Step {
  const run = hw?.jog?.run ?? null;
  if (!on) return run?.running && run.id !== spent ? { is: "begins", run: run.id } : null;
  if (!hw) return { is: "ends", end: "the arm was disconnected" };
  if (hw.estopped) return { is: "ends", end: "Stop was pressed" };
  if (hw.jog?.latched) return { is: "ends", end: hw.jog.latched };
  if (run?.id !== on.run) return { is: "ends", end: "its plan was dropped before it was done" };
  return run.t >= run.duration ? { is: "ends", end: DONE } : null;
}

/** The same path at the same timing has the same print. */
export function fingerprint(traj: Pick<TrajectoryDto, "q" | "dt">): string {
  let h = 0x811c9dc5;
  const eat = (n: number) => {
    // (a tenth of a milliradian: nothing an arm could show)
    let v = Math.round(n * 1e4) | 0;
    for (let i = 0; i < 4; i++, v >>= 8) h = Math.imul(h ^ (v & 0xff), 0x01000193);
  };
  eat(traj.dt);
  for (const q of traj.q) q.forEach(eat);
  return (h >>> 0).toString(16).padStart(8, "0");
}

/** The try a verdict is asked for: the newest, if it has none. */
export function unjudged(s: Series): number | null {
  const last = s.tries.length - 1;
  return last >= 0 && s.tries[last].verdict === null ? last : null;
}

// ===== what the tries say =====

export interface Count {
  worked: number;
  judged: number;
  /** nobody has said, or it does not count */
  open: number;
  left: number;
}

export function count(s: Series): Count {
  const of = (v: Verdict) => s.tries.filter((t) => t.verdict === v).length;
  const worked = of("worked");
  return { worked, judged: worked + of("failed"), open: of(null), left: of("void") };
}

/** Where the true rate is, 95 times out of 100, after `k` of `n` (Wilson's
 *  interval: right for few tries, and for all or none of them too). */
export function range(k: number, n: number): [number, number] {
  if (n === 0) return [0, 1];
  const z = 1.959964;
  const p = k / n;
  const w = 1 + (z * z) / n;
  const mid = (p + (z * z) / (2 * n)) / w;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / w;
  return [k === 0 ? 0 : mid - half, k === n ? 1 : mid + half];
}

/** How often two things that work equally well would differ this much or more
 *  by chance (Fisher's exact test, both sides). */
export function chance(a: Pick<Count, "worked" | "judged">, b: Pick<Count, "worked" | "judged">): number {
  const n = a.judged + b.judged;
  const k = a.worked + b.worked;
  const logs = [0];
  for (let i = 1; i <= n; i++) logs.push(logs[i - 1] + Math.log(i));
  const choose = (m: number, r: number) => logs[m] - logs[r] - logs[m - r];
  const p = (x: number) => Math.exp(choose(a.judged, x) + choose(b.judged, k - x) - choose(n, k));
  const seen = p(a.worked);
  let sum = 0;
  for (let x = Math.max(0, k - b.judged); x <= Math.min(k, a.judged); x++) {
    // (equal ones differ in the last digits)
    if (p(x) <= seen * (1 + 1e-7)) sum += p(x);
  }
  return Math.min(1, sum);
}

const pct = (p: number) => `${Math.round(p * 100)} %`;

/** The rate, and how far to trust it. */
export function rateLines(c: Count): { rate: string; trust: string | null } {
  if (c.judged === 0) return { rate: "no try judged yet", trust: null };
  const [lo, hi] = range(c.worked, c.judged);
  const tries = c.judged === 1 ? "one try" : `${c.judged} tries`;
  return {
    rate: `${c.worked} of ${c.judged} worked: ${pct(c.worked / c.judged)}`,
    trust: `as far as ${tries} can tell, it works ${pct(lo)} to ${pct(hi)} of the time`,
  };
}

/** Two series side by side. */
export function compareLine(a: Series, b: Series): string {
  const [x, y] = [count(a), count(b)];
  if (x.judged === 0 || y.judged === 0) return "nothing to compare yet";
  const both = `${pct(x.worked / x.judged)} here, ${pct(y.worked / y.judged)} there`;
  const p = chance(x, y);
  if (p > 0.05) {
    const often = p > 0.995 ? "nearly always" : `${pct(p)} of the time`;
    return `${both}: not settled. Two equally good ones differ this much ${often}`;
  }
  const rare = p < 0.01 ? "less than 1 %" : pct(p);
  return `${both}: a real difference, most likely. Two equally good ones differ this much ${rare} of the time`;
}

/** What was not the same in every try that counts: such a rate is of a mixture. */
export function mixed(s: Series): string | null {
  const used = s.tries.filter((t) => t.verdict !== "void").map((t) => t.with);
  const plans = new Set(used.map((c) => c.print)).size;
  const speeds = [...new Set(used.map((c) => c.speedDeg))].sort((a, b) => a - b);
  const parts = [];
  if (plans > 1) parts.push(`${plans} different paths`);
  if (speeds.length > 1) parts.push(`speeds of ${speeds.join(", ")}°/s`);
  return parts.length > 0 ? `not all alike: ${parts.join(" and ")}` : null;
}

// ===== kept in a file =====

const VERDICTS: unknown[] = ["worked", "failed", "void", null];

/** The file's text for `series`, one try a row: for a spreadsheet. */
export function csv(s: Series): string {
  // a cell that begins like a formula is not to be run as one
  const cell = (v: string | number | null) => {
    const t = v === null ? "" : String(v);
    const safe = typeof v === "string" && /^[=+\-@\t\r]/.test(t) ? `'${t}` : t;
    return /[",\r\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
  };
  const rows = s.tries.map((t, i) =>
    [i + 1, t.at, t.seconds, t.verdict ?? "", t.end, t.with.plan, t.with.print, t.with.speedDeg].map(cell).join(","),
  );
  return ["try,began,seconds,verdict,end,plan,plan_print,speed_deg_per_s", ...rows, ""].join("\n");
}

const isTry = (t: Partial<Try> | null): t is Try =>
  typeof t?.at === "string" &&
  VERDICTS.includes(t.verdict) &&
  (t.end === null || typeof t.end === "string") &&
  (t.seconds === null || typeof t.seconds === "number") &&
  typeof t.with?.plan === "string" &&
  typeof t.with.print === "string" &&
  typeof t.with.speedDeg === "number";

/** What was kept, or null if it is not that. A try that still ran then has
 *  ended with the app. */
export function fromFile(doc: unknown): Series[] | null {
  const d = doc as { version?: unknown; series?: unknown } | null;
  if (d?.version !== 1 || !Array.isArray(d.series)) return null;
  const ok = (d.series as Partial<Series>[]).every(
    (s) => typeof s?.id === "string" && typeof s.name === "string" && Array.isArray(s.tries) && s.tries.every(isTry),
  );
  if (!ok) return null;
  return (d.series as Series[]).map((s) => ({
    ...s,
    tries: s.tries.map((t) => (t.end === null ? { ...t, end: "the app was closed" } : t)),
  }));
}

export const toFile = (series: Series[]) => ({ version: 1, series });

/** The verdict keys, for the hand that does not hold Run. */
export const VERDICT_KEYS: Record<string, Verdict> = { y: "worked", n: "failed" };
