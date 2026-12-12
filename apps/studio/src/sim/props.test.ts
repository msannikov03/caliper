// Headless unit tests for the pure contact-sim helpers (src/sim/props.ts):
// playback frame indexing for prop tracks, the default-prop builder (unique
// names, above-ground staggered spawns), the MAX_PROPS cap, and the engine-
// availability gate the whole contact UI hangs off.

import { describe, it, expect } from "vitest";
import { frameAt, frameIndexAt, defaultProp, withProp, hasContactEngine, MAX_PROPS } from "./props";
import type { SimProp, PropKind } from "./props";

describe("frameAt (the baked row shown at a playhead)", () => {
  it("goes by the clip's times: a short step inside or at the end, the last row reached", () => {
    // two moves joined: 0.004 s steps at each one's end
    const clip = { times: [0, 0.01, 0.014, 0.024, 0.028], dt: 0.01 };
    const at = (t: number) => frameAt(t, clip, 5);
    expect([0, 0.011, 0.013, 0.0275].map(at)).toEqual([0, 1, 2, 4]);
    // at the end (the playhead stops at the duration): the last row
    expect([0.028, 9, -1].map(at)).toEqual([4, 4, 0]);
    // no times to go by, or not one per row: t / dt, clamped
    expect(frameAt(0.016, { dt: 0.01 }, 3)).toBe(2);
    expect(frameAt(0.016, { times: [0, 0.01], dt: 0.01 }, 3)).toBe(2);
  });

  // (an exact half-step falls either way by rounding noise in `times`)
  it("on an even clip, the row t / dt picks", () => {
    const times = Array.from({ length: 50 }, (_, k) => k * 0.02);
    for (const t of [0, 0.011, 0.031, 0.029, 0.5, 0.969, 0.971, 0.98, 2]) {
      expect(frameAt(t, { times, dt: 0.02 }, 50), `t=${t}`).toBe(frameIndexAt(t, 0.02, 50));
    }
  });
});

describe("frameIndexAt", () => {
  it("maps t=0 to the first baked frame", () => {
    expect(frameIndexAt(0, 0.02, 100)).toBe(0);
  });

  it("rounds to the NEAREST baked frame (same rule as _applyTrajAt)", () => {
    expect(frameIndexAt(0.031, 0.02, 100)).toBe(2); // 1.55 → 2
    expect(frameIndexAt(0.029, 0.02, 100)).toBe(1); // 1.45 → 1
    expect(frameIndexAt(0.02, 0.02, 100)).toBe(1);
  });

  it("clamps past the end of the track and below zero", () => {
    expect(frameIndexAt(99, 0.02, 5)).toBe(4);
    expect(frameIndexAt(-1, 0.02, 5)).toBe(0);
  });

  it("pins degenerate inputs (dt<=0, n<=0, NaN dt) to 0", () => {
    expect(frameIndexAt(1, 0, 5)).toBe(0);
    expect(frameIndexAt(1, -0.02, 5)).toBe(0);
    expect(frameIndexAt(1, NaN, 5)).toBe(0);
    expect(frameIndexAt(1, 0.02, 0)).toBe(0);
  });
});

describe("defaultProp", () => {
  it("populates exactly the size fields of its kind", () => {
    const box = defaultProp("box", []);
    expect(box.halfExtents).not.toBeNull();
    expect(box.radius).toBeNull();
    expect(box.length).toBeNull();
    const sphere = defaultProp("sphere", []);
    expect(sphere.radius).not.toBeNull();
    expect(sphere.halfExtents).toBeNull();
    expect(sphere.length).toBeNull();
    const cyl = defaultProp("cylinder", []);
    expect(cyl.radius).not.toBeNull();
    expect(cyl.length).not.toBeNull();
    expect(cyl.halfExtents).toBeNull();
  });

  it("spawns dropped ABOVE the ground plane with a light default mass", () => {
    let list: SimProp[] = [];
    for (const kind of ["box", "sphere", "cylinder", "box", "sphere"] as PropKind[]) {
      const p = defaultProp(kind, list);
      expect(p.pos[2]).toBeGreaterThan(0); // z-up world, ground at z=0
      expect(p.mass).toBeCloseTo(0.1);
      expect(p.quat).toBeNull(); // identity orientation
      list = [...list, p];
    }
  });

  it("mints names unique within the existing list, per kind", () => {
    let list: SimProp[] = [];
    for (const kind of ["box", "box", "sphere", "box"] as PropKind[]) {
      list = [...list, defaultProp(kind, list)];
    }
    expect(list.map((p) => p.name)).toEqual(["box1", "box2", "sphere1", "box3"]);
  });

  it("staggers consecutive spawn positions so props never coincide", () => {
    let list: SimProp[] = [];
    for (let i = 0; i < MAX_PROPS; i++) list = withProp(list, "sphere");
    const seen = new Set(list.map((p) => p.pos.join(",")));
    expect(seen.size).toBe(MAX_PROPS);
  });
});

describe("withProp", () => {
  it("appends without mutating the input list", () => {
    const list: SimProp[] = [];
    const next = withProp(list, "box");
    expect(next).toHaveLength(1);
    expect(list).toHaveLength(0);
  });

  it("refuses past MAX_PROPS by returning the SAME list", () => {
    let list: SimProp[] = [];
    for (let i = 0; i < MAX_PROPS; i++) list = withProp(list, "box");
    expect(list).toHaveLength(MAX_PROPS);
    const capped = withProp(list, "sphere");
    expect(capped).toBe(list); // reference-equal → callers detect the refusal
  });
});

describe("hasContactEngine", () => {
  it("is true only when the mujoco engine is listed", () => {
    expect(hasContactEngine(["builtin"])).toBe(false); // release build baseline
    expect(hasContactEngine(["builtin", "mujoco"])).toBe(true);
    expect(hasContactEngine([])).toBe(false);
  });
});
