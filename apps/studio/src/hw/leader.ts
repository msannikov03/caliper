// ============================================================
// hw/leader.ts — pure helpers for the leader arm: a second SO-101 moved by
// hand, which the connected arm follows (src-tauri/src/leader.rs reads it,
// follow.rs decides where the arm goes). No React, no Tauri, no store.
// ============================================================

import { SO101_JOINTS, VIRTUAL_PORT, type HwInfo, type HwPort, type HwTone } from "./hw";
import { isPiloted } from "../pilot/pilot";

/** The port name that stands for the virtual leader. */
export const VIRTUAL_LEADER = "virtual-leader";

/** Camel-case mirror of `LeaderDto`: the leader connected to the session. */
export interface HwLeader {
  port: string;
  /** reads per second over the last second */
  readHz: number;
  /** why it cannot be followed now (silent, its torque on, gone); null when
   *  it can */
  problem: string | null;
  /** while the arm follows it */
  follow: HwFollow | null;
  /** why following ended by itself, until it begins again */
  ended: string | null;
}

/** Camel-case mirror of `FollowDto`. */
export interface HwFollow {
  /** it follows; until then it is on its way to the leader's pose */
  matched: boolean;
  /** the joint (0-based) farthest from the leader's pose, and how far */
  joint: number;
  toGoDeg: number;
}

/** Camel-case mirror of `LeaderFilesDto`: LeRobot's leader calibrations. */
export interface HwLeaderFiles {
  folder: string | null;
  files: string[];
}

/** The most a joint turns while following, °/s (hw_link.rs FOLLOW_SPEED_DEG). */
export const FOLLOW_SPEED = { min: 30, default: 120, max: 240, step: 10 } as const;
/** How far past the measured gripper it may be sent to close, degrees, whatever
 *  closes it (hw_link.rs GRIP_DEG): the more, the harder it squeezes. The default is a
 *  guess until a real arm is measured. */
export const GRIP = { min: 3, default: 5, max: 30, step: 1 } as const;

/** `v` within a slider's range, on its steps. */
export function onSlider(r: { min: number; default: number; max: number; step: number }, v: number): number {
  if (!Number.isFinite(v)) return r.default;
  return Math.min(r.max, Math.max(r.min, Math.round(v / r.step) * r.step));
}

/** The ports a leader may be on: not the arm's own; the virtual leader for the
 *  virtual arm only. */
export function leaderPorts(ports: HwPort[], armPort: string): HwPort[] {
  const real = ports.filter((p) => p.name !== armPort && p.name !== VIRTUAL_PORT);
  const made = { name: VIRTUAL_LEADER, description: "Virtual leader" };
  return armPort === VIRTUAL_PORT ? [made, ...real] : real;
}

/** Why the leader cannot be connected yet, or null. */
export function leaderBlocker(port: string | null, calibration: string | null): string | null {
  if (!port) return "pick the leader's port";
  if (port !== VIRTUAL_LEADER && !calibration) return "choose the leader's calibration file";
  return null;
}

/** Said to a jog, a Go or a Run pressed meanwhile: as the session says it
 *  (jog.rs FOLLOWING). */
export const FOLLOWING = "the arm follows the leader: switch Follow off first";

/** The arm follows (or is on its way to) the leader now. */
export const isFollowing = (hw: HwInfo | null): boolean => !!hw?.leader?.follow;

/** Why Follow cannot be switched on now, or null. `moveBlocked`: why the arm
 *  cannot be moved at all. */
export function followBlocked(hw: HwInfo | null, moveBlocked: string | null): string | null {
  // (from a policy that runs, the leader takes the arm over)
  if (moveBlocked && !isPiloted(hw)) return moveBlocked;
  if (!hw?.leader) return "connect the leader first";
  if (hw.leader.problem) return `leader: ${hw.leader.problem}`;
  const j = hw.jog;
  if (j && (j.joint !== null || j.target || j.run?.running)) return "let go of the arm's buttons first";
  return null;
}

/** The line under Follow. */
export function followLine(l: HwLeader): { text: string; tone: HwTone } {
  if (l.follow) {
    if (l.follow.matched) return { text: "following", tone: "ok" };
    const joint = SO101_JOINTS[l.follow.joint] ?? `joint ${l.follow.joint + 1}`;
    return { text: `matching: ${Math.round(l.follow.toGoDeg)}° to go (${joint})`, tone: "warn" };
  }
  if (l.ended) return { text: `stopped: ${l.ended}`, tone: "danger" };
  if (l.problem) return { text: l.problem, tone: "warn" };
  return { text: "ready: the arm goes to the leader's pose first", tone: "idle" };
}
