import * as THREE from "three";

/**
 * URDF is Z-up; three.js / the drei <Grid> floor is Y-up (the XZ plane).
 *
 * We render the whole robot inside ONE group whose matrix is `DISPLAY_UP`, a
 * −90° rotation about X that maps URDF +Z → three +Y. Engine (get_frames) poses
 * are in URDF world; we set them as each frame group's LOCAL matrix, so a frame's
 * three-world matrix becomes `DISPLAY_UP · T_urdf` and it sits correctly on the
 * Y-up floor.
 *
 * The IK gizmo lives inside this SAME group, so:
 *   - the controlled `matrix` we feed it is the tip pose in URDF world (T_tip),
 *   - the world matrix it reports on drag is `DISPLAY_UP · T_target`,
 *   - so to recover the URDF-world target we left-multiply by `DISPLAY_UP⁻¹`.
 * Keeping the engine in pure URDF coordinates is what makes IK convention-safe.
 */
export const DISPLAY_UP = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
export const DISPLAY_UP_INV = DISPLAY_UP.clone().invert();

/** URDF roll-pitch-yaw (fixed-axis X, then Y, then Z) of a column-major 4×4
 *  pose, in radians. At pitch ±90° roll and yaw are not unique: roll is
 *  reported as 0 there and yaw carries the whole rotation. */
export function rpyFromColMajor(m: ArrayLike<number>): [number, number, number] {
  const r00 = m[0], r10 = m[1], r20 = m[2];
  const r21 = m[6], r22 = m[10];
  const r01 = m[4], r11 = m[5];
  const pitch = Math.asin(Math.max(-1, Math.min(1, -r20)));
  if (Math.abs(r20) > 1 - 1e-9) return [0, pitch, Math.atan2(-r01, r11)];
  return [Math.atan2(r21, r22), pitch, Math.atan2(r10, r00)];
}
