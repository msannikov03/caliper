// ============================================================
// doctor.ts — pure, headless logic for the two doctor surfaces
// (asset doctor in the error banner, dataset doctor in Data
// mode): wire types for `urdf_doctor` / `dataset_doctor`, the
// severity→chip mapping, the compact-list capping rule, the
// repair gate, and the finding→episode-row jump. No React, no
// Tauri, no store — the vitest suite drives everything here
// directly (Hud.tsx / DataMode.tsx are just renderers).
// ============================================================

/** Asset-doctor severities as the backend serializes them. */
export type AssetSeverity = "error" | "warn" | "info";
/** Dataset-doctor severities (the engine spells the middle one out). */
export type DataSeverity = "error" | "warning" | "info";

/** One `urdf_doctor` finding (stable codes A001…A017). */
export interface DoctorFinding {
  code: string;
  severity: AssetSeverity;
  message: string;
  fixHint: string | null;
  autoFixable: boolean;
}

/** `urdf_doctor` result. `repair`/`after` only present when repair ran. */
export interface DoctorReport {
  findings: DoctorFinding[];
  errors: number;
  warnings: number;
  infos: number;
  repair: { out: string; applied: string[]; skipped: string[] } | null;
  after: DoctorFinding[] | null;
}

/** One `dataset_doctor` finding (stable codes D001…D019). */
export interface DataDoctorFinding {
  code: string;
  severity: DataSeverity;
  feature: string | null;
  episode: number | null;
  dof: number | null;
  /** frame inside `episode` the check fired at, when it localizes one
   *  (D006/D010/D011); null when the check has nowhere to point */
  frame: number | null;
  message: string;
  fixHint: string;
}

/** `dataset_doctor` result: header facts + findings, most-severe first. */
export interface DataDoctorReport {
  totalEpisodes: number;
  totalFrames: number;
  fps: number;
  errors: number;
  warnings: number;
  infos: number;
  findings: DataDoctorFinding[];
  /** takes to watch first, furthest out first */
  reviewFirst: EpisodeReview[];
}

/** A take worth watching, and why. */
export interface EpisodeReview {
  episode: number;
  reasons: string[];
  /** nothing moves in it */
  motionless: boolean;
}

/** The dataset report as the panel shows it: the takes to watch in their own
 *  list, and the findings without D018 (the same takes, one row each) — with
 *  the tally of what is left. */
export function dataReportView(r: DataDoctorReport): {
  findings: DataDoctorFinding[];
  watch: EpisodeReview[];
  summary: string;
} {
  const findings = r.findings.filter((f) => f.code !== "D018");
  const n = (s: DataSeverity) => findings.filter((f) => f.severity === s).length;
  return {
    findings,
    watch: r.reviewFirst,
    summary: [
      ...(findings.length > 0 || r.reviewFirst.length === 0
        ? [doctorSummary(n("error"), n("warning"), n("info"))]
        : []),
      ...(r.reviewFirst.length > 0 ? [`${r.reviewFirst.length} to watch`] : []),
    ].join(" · "),
  };
}

/** CSS modifier class of a severity chip (both doctors share the chips). */
export function sevClass(sev: AssetSeverity | DataSeverity): string {
  return sev === "error" ? "sev-error" : sev === "info" ? "sev-info" : "sev-warn";
}

/** Chip label — short, fixed-width-friendly. */
export function sevLabel(sev: AssetSeverity | DataSeverity): string {
  return sev === "error" ? "ERR" : sev === "info" ? "INFO" : "WARN";
}

/** Cap a findings list for a compact banner/panel. The list arrives sorted
 *  most-severe-first from the engine, so a plain prefix keeps the worst;
 *  `hidden` feeds the "+N more" line. A non-positive cap shows everything. */
export function visibleFindings<T>(findings: T[], cap: number): { shown: T[]; hidden: number } {
  if (cap <= 0 || findings.length <= cap) return { shown: findings.slice(), hidden: 0 };
  return { shown: findings.slice(0, cap), hidden: findings.length - cap };
}

/** Findings that say the same thing about different subjects, as one entry:
 *  the first (the engine sorts worst-first, so order of first appearance is
 *  kept), how many there are, and the backtick-quoted subject of each (`L1`,
 *  `L2`… — a link or joint name) so the rest can be listed by name instead of
 *  repeated in full. Two findings fold only when their code matches AND their
 *  messages are identical once the first quoted name is set aside: one code
 *  has several message templates in the engine (A001, A002), and some carry
 *  per-finding numbers (A006 vertex counts) that must stay visible. */
export interface FindingGroup<T> {
  first: T;
  count: number;
  subjects: string[];
}
export function groupFindings<
  T extends { code: string; message: string; severity?: string; fixHint?: string | null; autoFixable?: boolean },
>(
  findings: T[],
): FindingGroup<T>[] {
  const groups = new Map<string, FindingGroup<T>>();
  for (const f of findings) {
    const subject = /`([^`]+)`/.exec(f.message)?.[1];
    // the hint and repairability are part of "the same finding": one message
    // can come with different advice (A016: auto-repair on a revolute joint,
    // fix-by-hand on a prismatic one)
    const key = [
      f.code,
      f.severity ?? "",
      f.fixHint ?? "",
      f.autoFixable ? "auto" : "",
      f.message.replace(/`[^`]+`/, "`…`"),
    ].join("\u0000");
    const g = groups.get(key);
    if (g) {
      g.count += 1;
      if (subject) g.subjects.push(subject);
    } else {
      groups.set(key, { first: f, count: 1, subjects: subject ? [subject] : [] });
    }
  }
  return [...groups.values()];
}

/** True when a repair run would actually change something — gates the
 *  "Repair & reload" button. */
export function canRepair(report: DoctorReport | null): boolean {
  return report !== null && report.findings.some((f) => f.autoFixable);
}

/** One-line severity tally, zero counts omitted: "2 errors · 1 warning".
 *  Empty report → "no findings". */
export function doctorSummary(errors: number, warnings: number, infos: number): string {
  const parts: string[] = [];
  const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
  if (errors > 0) parts.push(plural(errors, "error"));
  if (warnings > 0) parts.push(plural(warnings, "warning"));
  if (infos > 0) parts.push(plural(infos, "info"));
  return parts.length ? parts.join(" · ") : "no findings";
}

/** The episode-table row a finding jumps to when clicked: its episode ref,
 *  when present AND a valid row index (episode indices are contiguous 0-based
 *  after every caliper edit/rewrite); otherwise null (not clickable). */
export function findingEpisode(f: DataDoctorFinding, episodeCount: number): number | null {
  if (f.episode === null || !Number.isInteger(f.episode)) return null;
  return f.episode >= 0 && f.episode < episodeCount ? f.episode : null;
}

/** Machine refs of a dataset finding as short chips: "ep 3", "frame 21",
 *  "dof 1", and the feature name — in that order, empties skipped. */
export function findingRefs(f: DataDoctorFinding): string[] {
  const refs: string[] = [];
  if (f.episode !== null) refs.push(`ep ${f.episode}`);
  if (f.frame !== null) refs.push(`frame ${f.frame}`);
  if (f.dof !== null) refs.push(`dof ${f.dof}`);
  if (f.feature !== null && f.feature !== "") refs.push(f.feature);
  return refs;
}

/** The exact instant a finding points at — an episode AND a frame, both real
 *  for the dataset in hand — or null when the check does not localize one.
 *  Gates the "→ view" affordance: a jump to an invented frame would be worse
 *  than no jump at all, so an out-of-range ref disables it rather than clamps.
 *  (`rows` is the episode table; each row's `length` is its frame count.) */
export function findingLocation(
  f: DataDoctorFinding,
  rows: { length: number }[],
): { episode: number; frame: number } | null {
  const episode = findingEpisode(f, rows.length);
  if (episode === null) return null;
  const frame = f.frame;
  if (frame === null || !Number.isInteger(frame) || frame < 0) return null;
  return frame < rows[episode].length ? { episode, frame } : null;
}
