// GripSlider.tsx — how hard the gripper squeezes, wherever something may close it
// on things: Follow, a run of a plan that drives it, its own button. One number.

import { useStore } from "../store";
import { GRIP } from "../hw/leader";

export function GripSlider({ title }: { title?: string }) {
  const grip = useStore((s) => s.hwGrip);
  const setGrip = useStore((s) => s.hwSetGrip);
  return (
    <label className="deck-speed grip" title={title}>
      <span className="deck-label">Grip</span>
      <input
        type="range"
        min={GRIP.min}
        max={GRIP.max}
        step={GRIP.step}
        value={grip}
        aria-label="grip, degrees"
        onChange={(e) => setGrip(Number(e.target.value))}
      />
      <span className="mono">{grip}°</span>
    </label>
  );
}
