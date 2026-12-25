// GripSlider.tsx — how hard the gripper squeezes, wherever something may close it
// on things: Follow, and a run of a plan that drives it. One number for both.

import { useStore } from "../store";
import { FOLLOW_GRIP } from "../hw/leader";

export function GripSlider({ title }: { title?: string }) {
  const grip = useStore((s) => s.hwFollowGrip);
  const setGrip = useStore((s) => s.hwSetFollowGrip);
  return (
    <label className="deck-speed grip" title={title}>
      <span className="deck-label">Grip</span>
      <input
        type="range"
        min={FOLLOW_GRIP.min}
        max={FOLLOW_GRIP.max}
        step={FOLLOW_GRIP.step}
        value={grip}
        aria-label="grip, degrees"
        onChange={(e) => setGrip(Number(e.target.value))}
      />
      <span className="mono">{grip}°</span>
    </label>
  );
}
