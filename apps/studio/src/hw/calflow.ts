// ============================================================
// hw/calflow.ts — where the calibration wizard is (0.5, PR4c). PURE: no
// React, no Tauri, no store.
//
// The step is read off the session's state alone (`link`, `calib`, `check`):
// Stop, a joint that wraps, a cancel, a lost arm all change it in the backend,
// so a step kept in the UI would go stale. The UI keeps only its two-click
// confirms.
// ============================================================

import type { HwCheck, HwInfo } from "./hw";
import type { HwRangeRow } from "./calrecord";

export type CalStep =
  /** a calibrated arm, nothing under way */
  | { kind: "arm" }
  /** no calibration: calibrate it, or write its file to it */
  | { kind: "uncalibrated" }
  /** calibrating, the middle not set (again, after a wrap: `error` says why) */
  | { kind: "middle"; error: string | null }
  /** recording each joint's stops; `rows` empty until the first sample lands */
  | { kind: "record"; rows: HwRangeRow[] }
  | { kind: "check"; check: HwCheck };

export function calStep(hw: HwInfo): CalStep | null {
  if (!hw.seen || hw.link === null) return null;
  if (hw.link === "uncalibrated") return { kind: "uncalibrated" };
  if (hw.link === "calibrating") {
    const c = hw.calib;
    if (!c || !c.middleSet) return { kind: "middle", error: c?.error ?? null };
    return { kind: "record", rows: c.rows ?? [] };
  }
  if (hw.check) return { kind: "check", check: hw.check };
  return { kind: "arm" };
}

/** The local time a finished calibration's file is named with:
 *  `so101-20261207-2300.json`. */
export function calStamp(d: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
}

/** Where the virtual hand can take a joint: the wrist roll has no stops. */
export type HandTo = "low" | "middle" | "high";

export function handTargets(slot: number): HandTo[] {
  return slot === 4 ? ["middle"] : ["low", "middle", "high"];
}

/** What the saved state of the session's calibration asks of the user, or
 *  null when it is where they chose. */
export function saveNote(hw: HwInfo): string | null {
  if (hw.link !== "arm" || !hw.unsaved) return null;
  return hw.file
    ? "kept in the app's data folder only: save it where you keep the arm's files"
    : "in no file yet: save it, or it is lost with the session";
}
