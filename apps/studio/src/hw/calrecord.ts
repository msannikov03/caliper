// ============================================================
// hw/calrecord.ts — what the calibration's recording rows say (0.5, PR4c).
// PURE: no React, no Tauri, no store.
//
// While a calibration records (caliper-hal `Calibrator::sample`), each motor
// reports its lowest, present and highest position so far, in encoder steps
// (4096 a turn; after "set the middle" the middle pose reads 2047 on every
// motor). Each joint is moved by hand to both of its stops. The wrist roll is
// not recorded: it gets the whole encoder. `Calibrator::finish` refuses a joint
// whose recorded travel is under 10° (jostled, not taken to its stops).
// ============================================================

import { SO101_JOINTS, type HwTone } from "./hw";

/** Camel-case mirror of hal's `RangeRow`: encoder steps. */
export interface HwRangeRow {
  min: number;
  present: number;
  max: number;
}

export const STEPS_PER_TURN = 4096;

/** hal's `MIN_TRAVEL_DEG`: under this, finishing refuses the joint. */
export const MIN_TRAVEL_DEG = 10;

const toDeg = (steps: number) => (steps * 360) / STEPS_PER_TURN;
const frac = (steps: number) => steps / (STEPS_PER_TURN - 1);

export interface RecordRowView {
  tone: HwTone;
  /** short, in the row */
  label: string;
  /** the travel recorded so far, degrees; null for the wrist roll */
  travelDeg: number | null;
  /** min, present and max as fractions of the encoder, for a gauge; null for
   *  the wrist roll */
  gauge: { min: number; present: number; max: number } | null;
  /** enough travel for finishing to take this joint */
  ok: boolean;
}

/** One joint's row. `slot` is the SO-101 slot. */
export function recordRowView(slot: number, row: HwRangeRow): RecordRowView {
  if (SO101_JOINTS[slot] === "wrist_roll") {
    return {
      tone: "idle",
      label: "whole turn",
      travelDeg: null,
      gauge: null,
      ok: true,
    };
  }
  const travelDeg = toDeg(row.max - row.min);
  const gauge = {
    min: frac(row.min),
    present: frac(row.present),
    max: frac(row.max),
  };
  if (travelDeg < MIN_TRAVEL_DEG) {
    return {
      tone: "idle",
      label: "move it to both stops",
      travelDeg,
      gauge,
      ok: false,
    };
  }
  return {
    tone: "ok",
    label: `${travelDeg.toFixed(0)}° recorded`,
    travelDeg,
    gauge,
    ok: true,
  };
}

/** The recording as a whole: finishing is offered once every joint has moved
 *  enough. Whether each reached both of its stops only the user knows; the
 *  check afterwards measures it. */
export function recordVerdict(rows: readonly HwRangeRow[]): {
  tone: HwTone;
  label: string;
  canFinish: boolean;
} {
  // no rows yet (the first sample is on its way): nothing to finish
  if (rows.length < SO101_JOINTS.length)
    return { tone: "idle", label: "recording…", canFinish: false };
  const todo = rows
    .map((r, i) => recordRowView(i, r))
    .filter((v) => !v.ok).length;
  if (todo > 0) {
    return {
      tone: "idle",
      label: `${todo} ${todo === 1 ? "joint" : "joints"} to go`,
      canFinish: false,
    };
  }
  return {
    tone: "ok",
    label: "finish once each joint has been to both stops",
    canFinish: true,
  };
}
