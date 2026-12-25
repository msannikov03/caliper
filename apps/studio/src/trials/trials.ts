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
  /** What the plan was called, and its fingerprint: the same path and timing. Of a
   *  policy: its name, and the fingerprint of its files. */
  plan: string;
  print: string;
  /** How a policy was run: its rate, its steps, its task… */
  how?: string;
  /** The speed, °/s; more than one if it was changed on the way. */
  speeds: number[];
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

/** The try the arm is on: the plan loaded (each load has its own number), or the hold
 *  of a policy's Run. */
export interface OnArm {
  policy: boolean;
  run: number;
  began: number;
}

/** What the arm's newest state means for the tries. `spent`: the plan loaded
 *  that had its try already: held on, or taken up again after a stop, it is not
 *  another one. `shown`: the plan the Run bar offers, if it does. */
export type Step = { is: "begins"; run: number } | { is: "ends"; end: string } | null;

export function step(on: OnArm | null, spent: number, hw: HwInfo | null, shown: number | null): Step {
  const run = hw?.jog?.run ?? null;
  if (!on) {
    // (a hold shorter than the time between two states shows by how far it got)
    const moved = run !== null && (run.running || run.t > 0);
    return moved && run.id !== spent ? { is: "begins", run: run.id } : null;
  }
  if (!hw) return { is: "ends", end: "the arm was disconnected" };
  if (hw.estopped) return { is: "ends", end: "Stop was pressed" };
  if (hw.jog?.latched) return { is: "ends", end: hw.jog.latched };
  if (run?.id !== on.run) return { is: "ends", end: "its plan was dropped before it was done" };
  if (run.t >= run.duration) return { is: "ends", end: DONE };
  if (hw.policy?.running) return { is: "ends", end: "a policy ran before it was done" };
  // (nothing on screen goes on with it: another plan, or another mode)
  return shown !== on.run && !run.running ? { is: "ends", end: "it was left before it was done" } : null;
}

/** The same for a policy: each hold of its Run is a try, from when it moves the arm. Only
 *  a person knows when a policy is done, so letting go is how a try ends well.
 *  `spent`: the last hold that had its try. */
export function policyStep(on: OnArm | null, spent: number, hw: HwInfo | null): Step {
  const p = hw?.policy ?? null;
  if (!on) {
    const moved = p !== null && (p.report?.time ?? 0) > 0;
    return moved && p.run !== spent ? { is: "begins", run: p.run } : null;
  }
  if (!hw) return { is: "ends", end: "the arm was disconnected" };
  if (hw.estopped) return { is: "ends", end: "Stop was pressed" };
  if (hw.jog?.latched) return { is: "ends", end: hw.jog.latched };
  if (!p) return { is: "ends", end: "the policy was taken off" };
  if (p.running && p.run === on.run) return null;
  if (hw.leader?.follow) return { is: "ends", end: "taken over at the leader" };
  return { is: "ends", end: (p.run === on.run ? p.ended : null) ?? "Run was let go of" };
}

/** The same path at the same timing has the same print, whatever a joint it does not
 *  drive reads. */
export function fingerprint(traj: Pick<TrajectoryDto, "q" | "dt">, drive: boolean[]): string {
  let h = 0x811c9dc5;
  const eat = (n: number) => {
    // (a tenth of a milliradian: nothing an arm could show)
    let v = Math.round(n * 1e4) | 0;
    for (let i = 0; i < 4; i++, v >>= 8) h = Math.imul(h ^ (v & 0xff), 0x01000193);
  };
  eat(traj.dt);
  for (const q of traj.q) q.forEach((v, j) => drive[j] && eat(v));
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

/** Where the true rate is, about 95 times out of 100, after `k` of `n` (Wilson's
 *  interval: good for few tries, and for all or none of them too). */
export function range(k: number, n: number): [number, number] {
  if (n === 0) return [0, 1];
  const z = 1.959964;
  const p = k / n;
  const w = 1 + (z * z) / n;
  const mid = (p + (z * z) / (2 * n)) / w;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / w;
  return [k === 0 ? 0 : mid - half, k === n ? 1 : mid + half];
}

/** How often, at most, two things that work equally well would give rates this far
 *  apart or further: the most over every rate they could share. (Not Fisher's test:
 *  its number is about tables with this many successes in all, and for one try each
 *  it says "always".) */
export function chance(a: Pick<Count, "worked" | "judged">, b: Pick<Count, "worked" | "judged">): number {
  const [n, m] = [a.judged, b.judged];
  if (n === 0 || m === 0) return 1;
  // (equal ones differ in the last digits)
  const gap = Math.abs(a.worked / n - b.worked / m) - 1e-9;
  if (gap <= 0) return 1;
  const logs = [0];
  for (let i = 1; i <= Math.max(n, m); i++) logs.push(logs[i - 1] + Math.log(i));
  const of = (size: number, p: number) =>
    Array.from({ length: size + 1 }, (_, k) =>
      Math.exp(logs[size] - logs[k] - logs[size - k] + k * Math.log(p) + (size - k) * Math.log(1 - p)),
    );
  /** How often, if both work at rate `p`. */
  const at = (p: number) => {
    const upTo = [0];
    for (const v of of(m, p)) upTo.push(upTo[upTo.length - 1] + v);
    let sum = 0;
    of(n, p).forEach((v, i) => {
      const low = Math.floor(m * (i / n - gap)); // this many or fewer
      const high = Math.ceil(m * (i / n + gap)); // this many or more
      if (low >= 0) sum += v * upTo[low + 1];
      if (high <= m) sum += v * (upTo[m + 1] - upTo[high]);
    });
    return sum;
  };
  // (a rate and its opposite give the same)
  const grid = Array.from({ length: RATES + 1 }, (_, k) => (k === 0 ? 0 : at(k / (2 * RATES))));
  let most = Math.max(...grid);
  // the top is between two of them: closed in on, at every peak that could hold it
  grid.forEach((v, k) => {
    if (k === 0 || v < 0.98 * most || v < grid[k - 1] || v < (grid[k + 1] ?? 0)) return;
    let [lo, hi] = [(k - 1) / (2 * RATES), (k + 1) / (2 * RATES)];
    for (let turn = 0; turn < 24; turn++) {
      const [a, b] = [lo + (hi - lo) / 3, hi - (hi - lo) / 3];
      const [x, y] = [at(a), at(b)];
      most = Math.max(most, x, y);
      if (x < y) lo = a;
      else hi = b;
    }
  });
  return Math.min(1, most);
}
const RATES = 500;

const pct = (p: number) => `${Math.round(p * 100)} %`;
/** Rounded so that the range stays true. */
const down = (p: number) => `${Math.floor(p * 100 + 1e-9)} %`;
const up = (p: number) => `${Math.ceil(p * 100 - 1e-9)} %`;

/** The rate, and how far to trust it. */
export function rateLines(c: Count): { rate: string; trust: string | null } {
  if (c.judged === 0) return { rate: "no try judged yet", trust: null };
  const [lo, hi] = range(c.worked, c.judged);
  const tries = c.judged === 1 ? "one try" : `${c.judged} tries`;
  return {
    rate: `${c.worked} of ${c.judged} worked: ${pct(c.worked / c.judged)}`,
    trust: `as far as ${tries} can tell, it works ${down(lo)} to ${up(hi)} of the time`,
  };
}

/** Two series side by side. */
export function compareLine(a: Series, b: Series): string {
  const [x, y] = [count(a), count(b)];
  if (x.judged === 0 || y.judged === 0) return "nothing to compare yet";
  const both = `${pct(x.worked / x.judged)} here, ${pct(y.worked / y.judged)} there`;
  if (x.worked * y.judged === y.worked * x.judged) return `${both}: no difference seen`;
  const p = chance(x, y);
  const often = p < 0.01 ? "less than 1 % of the time" : `up to ${up(p)} of the time`;
  return p > 0.05
    ? `${both}: not settled. Two equally good ones can end up this far apart ${often}`
    : `${both}: hardly chance. Two equally good ones end up this far apart ${often}`;
}

/** What was not the same in every try that counts: such a rate is of a mixture. */
export function mixed(s: Series): string | null {
  const used = s.tries.filter((t) => t.verdict !== "void").map((t) => t.with);
  const plans = new Set(used.map((c) => c.print)).size;
  const ways = new Set(used.flatMap((c) => c.how ?? [])).size;
  const policies = used.some((c) => c.how !== undefined);
  const speeds = [...new Set(used.flatMap((c) => c.speeds))].sort((a, b) => a - b);
  const parts = [];
  if (plans > 1) parts.push(policies ? `${plans} different policies or plans` : `${plans} different paths`);
  if (ways > 1) parts.push(`a policy run in ${ways} different ways`);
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
    [i + 1, t.at, t.seconds, t.verdict ?? "", t.end, t.with.plan, t.with.print, t.with.speeds.join(" then "), t.with.how ?? ""].map(cell).join(","),
  );
  return ["try,began,seconds,verdict,end,plan,plan_print,speeds_deg_per_s,how", ...rows, ""].join("\n");
}

const isTry = (t: Partial<Try> | null): t is Try =>
  typeof t?.at === "string" &&
  VERDICTS.includes(t.verdict) &&
  (t.end === null || typeof t.end === "string") &&
  (t.seconds === null || typeof t.seconds === "number") &&
  typeof t.with?.plan === "string" &&
  typeof t.with.print === "string" &&
  (t.with.how === undefined || typeof t.with.how === "string") &&
  Array.isArray(t.with.speeds) &&
  t.with.speeds.every((v) => typeof v === "number");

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
