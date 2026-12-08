import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { PivotControls } from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import { useStore } from "../store";
import { hwCanJog } from "../hw/hwSlice";
import { DISPLAY_UP, DISPLAY_UP_INV } from "../coords";
import { usePalette } from "../theme";

/**
 * Drag-to-IK handle anchored at the tip frame.
 *
 * It sits inside a group carrying DISPLAY_UP (the same Z-up→Y-up rotation as the
 * robot), so the controlled `matrix` we feed PivotControls is the tip pose in
 * URDF world (T_tip). PivotControls reports its drag world matrix `w` =
 * DISPLAY_UP · T_target; we recover the URDF-world target with DISPLAY_UP_INV
 * and hand it to the engine. OrbitControls is disabled while dragging.
 *
 * Three destinations for that target:
 *   - normally solveIkGoverned, which poses the robot directly;
 *   - with a real arm that can move (Jog mode), hwDragTo: the drag is one
 *     hold-to-run hold (hwDragStart … hwDragEnd), the arm follows at the jog
 *     speed, and the handle stays where it is dragged meanwhile;
 *   - during a LIVE session driveTipLive, which turns it into the session's
 *     hold target and never touches `q` — the stream owns the pose, so the two
 *     can't fight. The handle also stops tracking the streamed tip for the
 *     duration of a live drag (the arm is still converging on it; a handle that
 *     chased the lagging tip would slide out from under the cursor).
 */
export function IkGizmo() {
  const axes = usePalette().axes;
  const robot = useStore((s) => s.robot);
  const frames = useStore((s) => s.frames);
  const playing = useStore((s) => s.playing);
  const mode = useStore((s) => s.mode);
  const live = useStore((s) => s.live);
  const armOwns = useStore((s) => s.hw !== null || s.hwConnecting);
  // a real arm the drag moves (hold-to-run), not merely mirrors
  const canDrag = useStore((s) => s.mode === "jog" && hwCanJog(s.hw));
  const solveIkGoverned = useStore((s) => s.solveIkGoverned);
  const driveTipLive = useStore((s) => s.driveTipLive);
  const controls = useThree((s) => s.controls) as unknown as
    | { enabled: boolean }
    | undefined;

  const groupMatrix = useMemo(() => DISPLAY_UP.clone(), []);
  const raf = useRef(0);
  const lastWorld = useRef(new THREE.Matrix4());
  const tmp = useMemo(() => new THREE.Matrix4(), []);
  // live drag only: the handle pose held still while the arm catches up
  const dragging = useRef(false);
  const held = useRef<THREE.Matrix4 | null>(null);
  const refs: DragRefs = { raf, dragging, held };

  const tip = robot?.tip ?? -1;
  const tipMat = tip >= 0 ? frames[tip] : undefined;

  // controlled pivot transform = tip pose in URDF world (group applies DISPLAY_UP).
  const pivotMatrix = useMemo(() => {
    const m = new THREE.Matrix4();
    if (tipMat && tipMat.length === 16) m.fromArray(tipMat);
    return m;
  }, [tipMat]);

  // hidden during playback, and in simulate mode UNLESS a live session is up
  // (then it retargets the running session instead of posing a static robot);
  const role = gizmoRole({
    robot: !!robot,
    tip: !!tipMat,
    playing,
    mode,
    live: !!live,
    armOwns,
    armDrags: canDrag,
  });
  const armDrags = role === "arm";
  const liveDrive = role === "live";
  const hidden = role === "hidden";

  // The handle going away IS a drag end, as far as everything a drag holds is
  // concerned — see releaseDrag. Written as a cleanup so the one path covers
  // every way it can happen: `hidden` flipping true, the unmount, and the
  // handle changing what it drives mid-drag (an arm disconnected: "arm" →
  // "pose"; the drag must not go on posing the model).
  useEffect(() => {
    if (hidden) return; // nothing can be dragging: there is no handle
    // `refs` is a fresh object each render over the SAME refs, so it carries no
    // state and is deliberately not a dep; `controls` is one, so a swapped
    // OrbitControls is never left disabled by a drag on the old one.
    return () => {
      releaseDrag(refs, controls);
      // a real arm's drag is a hold: the handle gone (Stop, torque off, the
      // mode left), it is let go of
      useStore.getState().hwDragEnd();
    };
  }, [role, controls]);

  if (hidden) return null;

  const send = (m: number[], snap: boolean) => {
    if (armDrags) useStore.getState().hwDragTo(m);
    else if (liveDrive) void driveTipLive(m);
    else void solveIkGoverned(m, snap);
  };

  // one send a frame, of the frame's last matrix (onDrag keeps it in
  // lastWorld): the first one's would leave the arm behind the handle once the
  // pointer stops
  const queue = () => {
    if (raf.current) return;
    raf.current = requestAnimationFrame(() => {
      raf.current = 0;
      // URDF-world target = DISPLAY_UP⁻¹ · (three-world gizmo matrix)
      tmp.copy(DISPLAY_UP_INV).multiply(lastWorld.current);
      send(tmp.toArray(), false); // damped live-follow, no snap
    });
  };

  return (
    <group matrixAutoUpdate={false} matrix={groupMatrix}>
      <PivotControls
        matrix={(liveDrive || armDrags) && dragging.current ? (held.current ?? pivotMatrix) : pivotMatrix}
        autoTransform={false}
        disableScaling
        depthTest={false}
        // screen-space size: the same ~72 px on a desk arm and a 2 m robot,
        // at any zoom (a fixed 0.18 m dwarfed small arms)
        fixed
        scale={72}
        lineWidth={2.5}
        axisColors={axes}
        onDragStart={() => {
          // a frame of a drag before must not land in this one
          if (raf.current) {
            cancelAnimationFrame(raf.current);
            raf.current = 0;
          }
          if (controls) controls.enabled = false;
          dragging.current = true;
          held.current = pivotMatrix;
          // ended by the slice (a let go off the canvas, blur, the hold
          // dying): the camera back, the handle back to the tip
          if (armDrags) useStore.getState().hwDragStart(() => releaseDrag(refs, controls));
        }}
        onDrag={(_l, _dl, w) => {
          lastWorld.current.copy(w);
          queue();
        }}
        onDragEnd={() => {
          releaseDrag(refs, controls);
          // a real arm stops where it is let go: no last word
          if (armDrags) {
            useStore.getState().hwDragEnd();
            return;
          }
          // exact final target from the last drag world matrix (same path as
          // queue); off-line that also snaps IK, live it is just the last word
          tmp.copy(DISPLAY_UP_INV).multiply(lastWorld.current);
          send(tmp.toArray(), true);
        }}
      />
    </group>
  );
}

/** What the handle does now: nothing (hidden: during playback, in simulate
 *  mode with no live session, while a connected arm owns the pose and cannot
 *  move), drag a real arm (hold-to-run, Jog mode), retarget a live sim
 *  session, or pose the robot. Exported for the unit test. */
export function gizmoRole(p: {
  robot: boolean;
  tip: boolean;
  playing: boolean;
  mode: string;
  live: boolean;
  /** an arm is connected (or connecting): it owns the pose */
  armOwns: boolean;
  /** that arm can move now, in Jog mode */
  armDrags: boolean;
}): "hidden" | "arm" | "live" | "pose" {
  if (!p.robot || !p.tip || p.playing) return "hidden";
  if (p.armOwns) return p.armDrags ? "arm" : "hidden";
  if (p.mode === "simulate") return p.live ? "live" : "hidden";
  return "pose";
}

/** The mutable half of a drag, as refs. Grouped so the release below is a plain
 *  function — the component's own `useRef`s satisfy it as they are. */
export interface DragRefs {
  /** queued drag-follow rAF handle, 0 when none is pending */
  raf: { current: number };
  /** a PivotControls drag is in progress (onDragStart → onDragEnd) */
  dragging: { current: boolean };
  /** the handle pose frozen for the duration of a live drag */
  held: { current: THREE.Matrix4 | null };
}

/** Undo everything `onDragStart` did, whether or not the drag ended normally.
 *
 *  OrbitControls is disabled for the duration of a drag, so SOMETHING has to
 *  re-enable it — and `onDragEnd` is not that something on its own: the handle
 *  can be taken off screen mid-drag (playback starts, the live session ends,
 *  the mode changes) and PivotControls then unmounts without ever firing it,
 *  leaving the camera dead for the rest of the app's life and the drag refs
 *  claiming a drag that no longer exists.
 *
 *  `controls.enabled` is only touched while a drag of OURS is up: otherwise
 *  whoever disabled it is not us. Exported for the unit test. */
export function releaseDrag(refs: DragRefs, controls: { enabled: boolean } | undefined): void {
  if (refs.raf.current) {
    cancelAnimationFrame(refs.raf.current);
    refs.raf.current = 0;
  }
  if (!refs.dragging.current) return;
  if (controls) controls.enabled = true;
  refs.dragging.current = false;
  refs.held.current = null;
}
