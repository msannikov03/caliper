// Shared severity / colour helpers for the conditioning card and the tip
// ellipsoid. One scale, so the card's words, its gauge and the 3D ellipsoid
// always agree with the engine's own singularity flag.

export function severity(sigmaMin: number, epsActivate: number): number {
  // 1 = safe (governor off), 0 = at the singularity.
  return Math.max(0, Math.min(1, sigmaMin / epsActivate));
}

export type Proximity = "ok" | "near" | "at";

/** ok: σ_min ≥ ε_activate (the engine reports no singularity, the governor
 *  is off). near: the governor is on. at: σ_min under a third of ε. */
export function proximity(f: number): Proximity {
  if (f >= 0.999) return "ok";
  if (f >= 1 / 3) return "near";
  return "at";
}

/** The proximity colour, in the colours of the theme on screen. */
export function rampColor(
  f: number,
  p: { good: string; caution: string; danger: string } = {
    good: "#4cc38a",
    caution: "#e5c84b",
    danger: "#ff5f6d",
  },
): string {
  const x = proximity(f);
  return x === "ok" ? p.good : x === "near" ? p.caution : p.danger;
}
