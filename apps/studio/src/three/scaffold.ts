// scaffold.ts — which synthetic helpers the robot view draws (pure; tested).
// The base plate and the cyan joint knuckles stand in for missing geometry.
// Drawn over real URDF <visual> geometry they z-fight with it (the base plate
// vs showcase6's identical base cylinder) or cover it (32 mm knuckles over the
// SO-101's motors), so each is drawn only where its link has no visual.

export interface ScaffoldFlags {
  /** draw the synthetic base plate (the root link has no visual) */
  plate: boolean;
  /** per frame: draw the joint knuckle (that link has no visual) */
  markers: boolean[];
}

export function scaffoldFlags(
  frames: readonly { parent: number }[],
  visuals: readonly { frame: number }[],
): ScaffoldFlags {
  const withVisual = new Set(visuals.map((v) => v.frame));
  return {
    plate: !frames.some((f, i) => f.parent < 0 && withVisual.has(i)),
    markers: frames.map((_, i) => !withVisual.has(i)),
  };
}
