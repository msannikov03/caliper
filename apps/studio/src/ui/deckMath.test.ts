import { describe, expect, it } from "vitest";
import { altUnit, atLimit, deckRows, jointRange, parseJointInput, signed, trackGeometry } from "./deckMath";

describe("jointRange", () => {
  it("uses the URDF limits, else the jog span", () => {
    expect(jointRange([-1, 2], "revolute")).toEqual([-1, 2]);
    expect(jointRange(null, "revolute")).toEqual([-Math.PI, Math.PI]);
    expect(jointRange(undefined, "prismatic")).toEqual([-0.5, 0.5]);
  });
});

describe("trackGeometry", () => {
  it("fills from zero toward the value", () => {
    const g = trackGeometry(1, -2, 2);
    expect(g.thumb).toBe(75);
    expect(g.zero).toBe(50);
    expect(g.fillLeft).toBe(50);
    expect(g.fillWidth).toBe(25);
    const n = trackGeometry(-1, -2, 2);
    expect(n.fillLeft).toBe(25);
    expect(n.fillWidth).toBe(25);
  });

  it("fills from the nearer end when zero is outside the range", () => {
    const g = trackGeometry(0.5, 0.2, 1.2);
    expect(g.zero).toBeNull();
    expect(g.fillLeft).toBe(0);
    expect(g.fillWidth).toBeCloseTo(30);
  });

  it("clamps a value outside the range onto the track", () => {
    expect(trackGeometry(9, -1, 1).thumb).toBe(100);
    expect(trackGeometry(-9, -1, 1).thumb).toBe(0);
  });

  it("survives a zero-width range", () => {
    const g = trackGeometry(0, 0, 0);
    expect(Number.isFinite(g.thumb)).toBe(true);
  });
});

describe("atLimit", () => {
  it("flags values within half a percent of a limit", () => {
    expect(atLimit(1.999, [-2, 2])).toBe(true);
    expect(atLimit(-2, [-2, 2])).toBe(true);
    expect(atLimit(1.9, [-2, 2])).toBe(false);
  });
  it("never flags an unlimited joint", () => {
    expect(atLimit(3.14, null)).toBe(false);
  });
});

describe("parseJointInput", () => {
  it("reads plain numbers, unicode minus and decimal commas", () => {
    expect(parseJointInput("0.5", "revolute")).toBe(0.5);
    expect(parseJointInput(" −1.25 ", "revolute")).toBe(-1.25);
    expect(parseJointInput("-.5", "revolute")).toBe(-0.5);
    expect(parseJointInput("0,25", "prismatic")).toBe(0.25);
    expect(parseJointInput("1e-3", "revolute")).toBe(0.001);
  });

  it("converts degrees on a revolute joint and millimetres on a prismatic one", () => {
    expect(parseJointInput("90°", "revolute")).toBeCloseTo(Math.PI / 2);
    expect(parseJointInput("-45 deg", "revolute")).toBeCloseTo(-Math.PI / 4);
    expect(parseJointInput("12 mm", "prismatic")).toBeCloseTo(0.012);
    expect(parseJointInput("0.3 rad", "revolute")).toBe(0.3);
    expect(parseJointInput("0.3m", "prismatic")).toBe(0.3);
  });

  it("refuses anything else", () => {
    for (const bad of ["", "abc", "1.2.3", "90°", "--1", "12 mm"])
      expect(parseJointInput(bad, bad === "90°" ? "prismatic" : "revolute")).toBeNull();
    expect(parseJointInput("12 mm", "revolute")).toBeNull();
    expect(parseJointInput("Infinity", "revolute")).toBeNull();
  });
});

describe("labels", () => {
  it("signed uses a true minus and never shows −0", () => {
    expect(signed(-0.42, 3)).toBe("−0.420");
    expect(signed(0.42, 2)).toBe("0.42");
    expect(signed(-0.0001, 2)).toBe("0.00");
  });
  it("altUnit shows degrees or millimetres", () => {
    expect(altUnit(Math.PI / 2, "revolute")).toBe("90.0°");
    expect(altUnit(-0.012, "prismatic")).toBe("−12.0 mm");
  });
  it("deckRows fills columns top to bottom", () => {
    expect(deckRows(6, 2)).toBe(3);
    expect(deckRows(7, 2)).toBe(4);
    expect(deckRows(1, 2)).toBe(1);
    expect(deckRows(0, 2)).toBe(1);
  });
});
