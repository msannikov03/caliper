// ============================================================
// deckMath.ts — pure helpers behind the joint deck's jog bars (ui/Deck.tsx):
// a joint's display range, the track geometry, typed-value parsing and the
// labels. Kept free of React so vitest pins them.
// ============================================================
import { create } from "zustand";
import { JOG_SPAN_PRISMATIC, JOG_SPAN_REVOLUTE } from "../sim/input";

export type Kind = "revolute" | "prismatic";

/** The nudge steps the deck offers, in the joint's own unit (rad or m). */
export const STEPS = [0.001, 0.01, 0.1] as const;

/** UI-only deck state (not part of the robot session). */
export const useDeck = create<{ step: number }>(() => ({ step: 0.01 }));

/** The range a joint's track spans: its URDF limits, or for an unlimited
 *  joint the span the jog clamp uses (one turn, or ±0.5 m). */
export function jointRange(lim: [number, number] | null | undefined, kind: Kind): [number, number] {
  if (lim) return lim;
  const s = kind === "prismatic" ? JOG_SPAN_PRISMATIC : JOG_SPAN_REVOLUTE;
  return [-s, s];
}

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);

/** Track geometry in percent of the rail: the thumb, the fill from zero
 *  (or from the nearer end when zero is outside the range), the zero mark. */
export function trackGeometry(v: number, lo: number, hi: number) {
  const span = hi - lo || 1;
  const pct = (x: number) => clamp01((x - lo) / span) * 100;
  const zero = Math.min(Math.max(0, lo), hi);
  const a = pct(Math.min(zero, v));
  const b = pct(Math.max(zero, v));
  return {
    thumb: pct(v),
    fillLeft: a,
    fillWidth: b - a,
    zero: lo <= 0 && 0 <= hi ? pct(0) : null,
    pct,
  };
}

/** Within half a percent of a URDF limit (an unlimited joint has none). */
export function atLimit(v: number, lim: [number, number] | null | undefined): boolean {
  if (!lim) return false;
  const tol = Math.max((lim[1] - lim[0]) * 0.005, 1e-4);
  return v - lim[0] <= tol || lim[1] - v <= tol;
}

/** A typed value in the joint's unit (rad or m). Also takes a unicode minus,
 *  a decimal comma, and a unit: "45°" / "45 deg" on a revolute joint, "12 mm"
 *  on a prismatic one. Anything else that is not a plain number → null. */
export function parseJointInput(raw: string, kind: Kind): number | null {
  let t = raw.trim().replace(/[−–]/g, "-").replace(",", ".");
  let scale = 1;
  if (kind === "revolute" && /(°|deg)$/i.test(t)) {
    t = t.replace(/(°|deg)$/i, "");
    scale = Math.PI / 180;
  } else if (kind === "prismatic" && /mm$/i.test(t)) {
    t = t.replace(/mm$/i, "");
    scale = 0.001;
  } else {
    t = t.replace(kind === "revolute" ? /rad$/i : /m$/i, "");
  }
  t = t.trim();
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t)) return null;
  const v = Number(t) * scale;
  return Number.isFinite(v) ? v : null;
}

/** "−0.420" — fixed decimals with a true minus, for read-outs. */
export function signed(x: number, decimals: number): string {
  const s = Math.abs(x).toFixed(decimals);
  return x < 0 && Number(s) !== 0 ? `−${s}` : s;
}

/** The secondary read-out under a joint's name: degrees, or millimetres. */
export function altUnit(v: number, kind: Kind): string {
  return kind === "prismatic" ? `${signed(v * 1000, 1)} mm` : `${signed((v * 180) / Math.PI, 1)}°`;
}

/** Rows the deck needs for `n` joints in `cols` columns. */
export function deckRows(n: number, cols: number): number {
  return Math.max(1, Math.ceil(n / Math.max(1, cols)));
}
