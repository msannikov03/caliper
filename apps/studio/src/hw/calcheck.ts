// ============================================================
// hw/calcheck.ts — what the calibration check's rows say (0.5, PR4c). PURE:
// no React, no Tauri, no store.
//
// The check (caliper-hal `CalibrationCheck`): with the calibration written and
// the arm limp, each joint is taken to both of its stops again, and each stop
// is measured against the one recorded, in degrees of motor rotation. A stop
// not yet taken near is "not reached", not an error. Both stops off alike is
// the whole joint shifted: a horn that slipped on its 25-tooth spline shifts by
// whole teeth (14.4° each).
// ============================================================

import { SO101_JOINTS, type HwTone } from "./hw";

/** Camel-case mirror of hal's `StopCheck`. */
export type HwStopCheck =
  { reached: true; errorDeg: number } | { reached: false; shortDeg: number };

/** Camel-case mirror of hal's `JointCheck`, with its `shift_deg()`. */
export interface HwJointCheck {
  low: HwStopCheck;
  high: HwStopCheck;
  /** both stops off alike: the whole joint shifted, degrees; else null */
  shiftDeg: number | null;
}

/** A stop within this of its recording checks out: STS3215 backlash and the
 *  give of a printed stop are about 1-2°. */
export const CHECK_TOLERANCE_DEG = 3;

/** One tooth of the STS3215 horn's 25-tooth spline. */
export const TOOTH_DEG = 360 / 25;

/** Whole teeth a shift amounts to (within 2° of a whole number of them), or
 *  null: a shift that is not a horn slip. */
export function teeth(shiftDeg: number): number | null {
  const k = Math.round(Math.abs(shiftDeg) / TOOTH_DEG);
  return k >= 1 && Math.abs(Math.abs(shiftDeg) - k * TOOTH_DEG) <= 2 ? k : null;
}

const signed = (d: number) => `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}°`;

export interface CheckRowView {
  tone: HwTone;
  /** short, in the row */
  label: string;
  /** what to do about it, or null */
  detail: string | null;
  /** this joint is done: both stops reached and within the tolerance */
  ok: boolean;
}

/** One joint's row. `slot` is the SO-101 slot: the wrist roll (4) has no
 *  stops and nothing to check. */
export function checkRowView(
  slot: number,
  row: HwJointCheck,
  tol: number = CHECK_TOLERANCE_DEG,
): CheckRowView {
  if (SO101_JOINTS[slot] === "wrist_roll") {
    return { tone: "idle", label: "no stops", detail: null, ok: true };
  }
  const { low, high, shiftDeg } = row;
  if (shiftDeg !== null && Math.abs(shiftDeg) > tol) {
    const k = teeth(shiftDeg);
    return {
      tone: "danger",
      label: `shifted ${signed(shiftDeg)}`,
      detail:
        k === null
          ? "both stops moved alike: calibrate it again"
          : `${k === 1 ? "one tooth" : `${k} teeth`} of the horn's spline: re-seat the horn, or calibrate it again`,
      ok: false,
    };
  }
  if (!low.reached || !high.reached) {
    // one line: the card says above to take each joint to both stops
    const away = [low, high]
      .map((s, i) =>
        s.reached
          ? null
          : `${i === 0 ? "low" : "high"} ${s.shortDeg.toFixed(0)}°`,
      )
      .filter((x) => x !== null)
      .join(", ");
    return { tone: "idle", label: `${away} away`, detail: null, ok: false };
  }
  const worst =
    Math.abs(low.errorDeg) >= Math.abs(high.errorDeg) ? "low" : "high";
  const err = worst === "low" ? low.errorDeg : high.errorDeg;
  if (Math.abs(err) <= tol) {
    const most = Math.max(Math.abs(low.errorDeg), Math.abs(high.errorDeg));
    return {
      tone: "ok",
      label: `within ${most.toFixed(1)}°`,
      detail: null,
      ok: true,
    };
  }
  // one stop off: past it, the recording fell short of it; short of it, the
  // stop was not pushed home now (or it moved)
  const past = worst === "low" ? err < 0 : err > 0;
  return {
    tone: "warn",
    label: `${worst} stop ${signed(err)}`,
    detail: past
      ? `it went ${Math.abs(err).toFixed(1)}° past the ${worst} stop recorded: the recording fell short of it. Calibrate it again`
      : `it stopped ${Math.abs(err).toFixed(1)}° before the ${worst} stop recorded: push it home, or calibrate it again`,
    ok: false,
  };
}

/** The check as a whole, for the card's pill. */
export function checkVerdict(
  rows: readonly HwJointCheck[],
  tol: number = CHECK_TOLERANCE_DEG,
): { tone: HwTone; label: string; passed: boolean } {
  if (rows.length < SO101_JOINTS.length)
    return { tone: "idle", label: "starting…", passed: false };
  const views = rows.map((r, i) => checkRowView(i, r, tol));
  const off = views.filter(
    (v) => v.tone === "danger" || v.tone === "warn",
  ).length;
  const todo = views.filter((v) => v.tone === "idle" && !v.ok).length;
  if (off > 0) {
    return {
      tone: views.some((v) => v.tone === "danger") ? "danger" : "warn",
      label: `${off} ${off === 1 ? "joint" : "joints"} off`,
      passed: false,
    };
  }
  if (todo > 0) {
    return {
      tone: "idle",
      label: `${todo} ${todo === 1 ? "joint" : "joints"} to go`,
      passed: false,
    };
  }
  return { tone: "ok", label: "checks out", passed: true };
}
