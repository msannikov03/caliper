import { describe, expect, it } from "vitest";
import { scaffoldFlags } from "./scaffold";

// base (root) -> link1 -> link2
const frames = [{ parent: -1 }, { parent: 0 }, { parent: 1 }];

describe("scaffoldFlags", () => {
  it("draws plate and every knuckle for a robot with no visuals (rod skeleton)", () => {
    expect(scaffoldFlags(frames, [])).toEqual({ plate: true, markers: [true, true, true] });
  });

  it("draws neither over a fully modelled robot (showcase6 / SO-101)", () => {
    const v = [{ frame: 0 }, { frame: 1 }, { frame: 2 }, { frame: 2 }];
    expect(scaffoldFlags(frames, v)).toEqual({ plate: false, markers: [false, false, false] });
  });

  it("keeps the knuckles of unmodelled links when only the base has a visual", () => {
    expect(scaffoldFlags(frames, [{ frame: 0 }])).toEqual({
      plate: false,
      markers: [false, true, true],
    });
  });

  it("keeps the plate when the base itself has no visual", () => {
    expect(scaffoldFlags(frames, [{ frame: 2 }]).plate).toBe(true);
  });
});
