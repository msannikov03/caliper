import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useStore } from "../store";
import type { FrameInfo, VisualInfo } from "../store";
import { hwGhostFrames } from "../hw/hwSlice";
import { DISPLAY_UP } from "../coords";
import { Ellipsoid } from "./Ellipsoid";
import { TipPath } from "./TipPath";
import { Visuals, useMeshCacheOf } from "./Visuals";
import { scaffoldFlags } from "./scaffold";
import { usePalette } from "../theme";


/** Three short axis lines (frame-local RGB triad). */
function Triad({ size = 0.04, tip = false }: { size?: number; tip?: boolean }) {
  const [AX_X, AX_Y, AX_Z] = usePalette().axes;
  const obj = useMemo(() => {
    const grp = new THREE.Group();
    const mk = (dir: [number, number, number], c: string) => {
      const geo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(...dir).multiplyScalar(size),
      ]);
      const mat = new THREE.LineBasicMaterial({
        color: c,
        transparent: !tip,
        opacity: tip ? 1 : 0.45,
      });
      return new THREE.Line(geo, mat);
    };
    grp.add(mk([1, 0, 0], AX_X), mk([0, 1, 0], AX_Y), mk([0, 0, 1], AX_Z));
    return grp;
  }, [size, tip, AX_X, AX_Y, AX_Z]);
  // a theme switch rebuilds the triad: free the old one's GPU buffers
  useEffect(
    () => () =>
      obj.children.forEach((c) => {
        const l = c as THREE.Line;
        l.geometry.dispose();
        (l.material as THREE.Material).dispose();
      }),
    [obj],
  );
  return <primitive object={obj} />;
}

/** Joint marker oriented to the frame-local joint axis (parent group already
 *  applies the frame's world rotation). Revolute → hinge knuckle; prismatic → rail. */
/** A joint's axis marker. Neutral, except the joint selected in the Jog deck
 *  ([ ] or a click), which is amber, so the bar being jogged and the joint
 *  moving are visibly the same one. */
function JointMarker({ frame }: { frame: FrameInfo }) {
  const p = usePalette();
  const selected = useStore((s) => s.mode === "jog" && s.liveJoint === frame.jointIndex);
  const color = selected ? p.accent : p.rod;
  const quat = useMemo(() => {
    if (!frame.axis) return new THREE.Quaternion();
    const a = new THREE.Vector3(...frame.axis).normalize();
    // cylinder/box local long axis is +Y; rotate it onto the joint axis.
    return new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), a);
  }, [frame.axis]);

  if (frame.jointIndex < 0 || !frame.axis) return null;
  return (
    <group quaternion={quat} scale={selected ? 1.2 : 1}>
      {frame.jointKind === "prismatic" ? (
        <mesh>
          <boxGeometry args={[0.012, 0.05, 0.012]} />
          <meshStandardMaterial color={color} metalness={0.2} roughness={0.4} />
        </mesh>
      ) : (
        <mesh>
          <cylinderGeometry args={[0.016, 0.016, 0.03, 20]} />
          <meshStandardMaterial color={color} metalness={0.2} roughness={0.4} />
        </mesh>
      )}
    </group>
  );
}

/** One frame: a group whose LOCAL matrix is the engine's URDF-world pose. */
function FrameNode({ index, markers }: { index: number; markers: boolean }) {
  const ref = useRef<THREE.Group>(null!);
  const frame = useStore((s) => s.robot!.frames[index]);
  const m = useStore((s) => s.frames[index]);
  const isTip = useStore((s) => s.robot!.tip === index);

  useLayoutEffect(() => {
    if (!ref.current || !m || m.length !== 16) return;
    ref.current.matrix.fromArray(m); // THREE.Matrix4 is column-major: direct.
    ref.current.matrixWorldNeedsUpdate = true;
  }, [m]);

  return (
    <group ref={ref} matrixAutoUpdate={false}>
      <Triad tip={isTip} size={isTip ? 0.06 : 0.04} />
      {markers && <JointMarker frame={frame} />}
    </group>
  );
}

/** Rods: one line segment per non-root frame, from its origin to its parent's. */
function Rods() {
  const rod = usePalette().rod;
  const frames = useStore((s) => s.frames);
  const info = useStore((s) => s.robot!.frames);
  const ref = useRef<THREE.LineSegments>(null!);

  useLayoutEffect(() => {
    if (!ref.current || frames.length !== info.length) return;
    const pts: number[] = [];
    for (let i = 0; i < info.length; i++) {
      const p = info[i].parent;
      if (p < 0 || !frames[i] || !frames[p]) continue;
      const a = frames[i];
      const b = frames[p];
      // translation = column 3 of a column-major 4x4 = indices 12,13,14.
      pts.push(a[12], a[13], a[14], b[12], b[13], b[14]);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    ref.current.geometry.dispose();
    ref.current.geometry = geo;
    return () => geo.dispose(); // free the GPU buffer when this rod set is replaced/unmounted
  }, [frames, info]);

  return (
    <lineSegments ref={ref}>
      <bufferGeometry />
      <lineBasicMaterial color={rod} linewidth={2} />
    </lineSegments>
  );
}

/** Subscribes to the live frame matrices HERE (not in RobotView) so per-q FK
 *  updates re-render only this layer, mirroring how Rods/FrameNode subscribe. */
function VisualsLayer({ visuals, robotKey }: { visuals: VisualInfo[]; robotKey: string }) {
  useMeshCacheOf(robotKey);
  const frames = useStore((s) => s.frames);
  return <Visuals visuals={visuals} frames={frames} robotKey={robotKey} />;
}

/** The plan for a connected arm, see-through at the playhead (hwGhostFrames). */
function GhostLayer({ visuals, robotKey }: { visuals: VisualInfo[]; robotKey: string }) {
  const frames = useStore(hwGhostFrames);
  if (!frames) return null;
  return <Visuals visuals={visuals} frames={frames} robotKey={robotKey} ghost />;
}

/** Machined base plate at the root, for robots WITHOUT their own geometry
 *  (the rod-skeleton fallback). It floats 1 mm above the floor: a cap exactly
 *  on z = 0 would be coplanar with the grid and z-fight. */
function BasePlate() {
  const plate = usePalette().paintDark;
  return (
    <mesh position={[0, 0, 0.008]} rotation={[Math.PI / 2, 0, 0]}>
      <cylinderGeometry args={[0.09, 0.09, 0.014, 48]} />
      <meshStandardMaterial color={plate} metalness={0.6} roughness={0.35} />
    </mesh>
  );
}

/** The whole robot, rendered inside the Z-up→Y-up display group. */
export function RobotView() {
  const robot = useStore((s) => s.robot);
  const matrix = useMemo(() => DISPLAY_UP.clone(), []);
  const flags = useMemo(
    () => (robot ? scaffoldFlags(robot.frames, robot.visuals ?? []) : null),
    [robot],
  );
  if (!robot || !flags) return null;
  const visuals = robot.visuals ?? [];
  const hasVisuals = visuals.length > 0;
  return (
    <group matrixAutoUpdate={false} matrix={matrix}>
      {/* A robot whose root link has URDF <visual> geometry brings its own
          base. Drawing the plate as well put two coplanar discs in the same
          place (showcase6's base visual IS a 0.09 x 0.014 cylinder at z 0.007),
          which flickered. */}
      {flags.plate && <BasePlate />}
      {/* URDF <visual> geometry is the robot body when present; the plain rod
          skeleton remains the fallback. Triads stay as a thin overlay either
          way. A joint knuckle (32 mm cyan cylinder) is drawn only where the
          moving link has no geometry of its own: on a real-size arm such as
          the SO-101 the knuckles covered the actual motors. */}
      {hasVisuals ? <VisualsLayer visuals={visuals} robotKey={robot.name} /> : <Rods />}
      {/* a robot drawn as rods has no body to ghost: its tip path shows the plan */}
      {hasVisuals && <GhostLayer visuals={visuals} robotKey={robot.name} />}
      <TipPath />
      <Ellipsoid />
      {robot.frames.map((_, i) => (
        <FrameNode key={i} index={i} markers={flags.markers[i] ?? true} />
      ))}
    </group>
  );
}
