import { describe, expect, it } from "vitest";
import {
  MIN_TRAVEL_DEG,
  recordRowView,
  recordVerdict,
  type HwRangeRow,
} from "./calrecord";

const MID = 2047;
const STEPS_PER_DEG = 4096 / 360;
const span = (deg: number, lowDeg = deg / 2): HwRangeRow => ({
  min: Math.round(MID - lowDeg * STEPS_PER_DEG),
  present: MID,
  max:
    Math.round(MID - lowDeg * STEPS_PER_DEG) + Math.round(deg * STEPS_PER_DEG),
});
const still: HwRangeRow = { min: MID, present: MID, max: MID };

describe("recordRowView", () => {
  it("the wrist roll is not recorded and never holds finishing up", () => {
    const v = recordRowView(4, still);
    expect(v).toEqual({
      tone: "idle",
      label: "whole turn",
      travelDeg: null,
      gauge: null,
      ok: true,
    });
  });

  it("a joint not yet moved asks to be taken to both stops", () => {
    const v = recordRowView(1, still);
    expect(v.ok).toBe(false);
    expect(v.label).toBe("move it to both stops");
    expect(v.travelDeg).toBe(0);
  });

  it("finishing takes a joint from the hal's floor on, not below", () => {
    // 113 steps = 9.93°, 114 = 10.02°: either side of the 10° floor
    const under = recordRowView(0, { min: MID, present: MID, max: MID + 113 });
    const over = recordRowView(0, { min: MID, present: MID, max: MID + 114 });
    expect(under.travelDeg!).toBeLessThan(MIN_TRAVEL_DEG);
    expect(under.ok).toBe(false);
    expect(over.travelDeg!).toBeGreaterThanOrEqual(MIN_TRAVEL_DEG);
    expect(over.ok).toBe(true);
    expect(over.tone).toBe("ok");
  });

  it("reports the travel in degrees of motor rotation", () => {
    const v = recordRowView(2, span(120));
    expect(v.label).toBe("120° recorded");
    expect(v.travelDeg!).toBeCloseTo(120, 0);
  });

  it("travel to one side only counts too", () => {
    const v = recordRowView(3, {
      min: MID,
      present: MID + 1500,
      max: MID + 1500,
    });
    expect(v.ok).toBe(true);
    expect(v.travelDeg!).toBeCloseTo((1500 * 360) / 4096, 6);
  });

  it("places min, present and max on the encoder for the gauge", () => {
    const v = recordRowView(5, { min: 0, present: MID, max: 4095 });
    expect(v.gauge!.min).toBe(0);
    expect(v.gauge!.max).toBe(1);
    expect(v.gauge!.present).toBeCloseTo(0.5, 3);
    expect(v.gauge!.min).toBeLessThanOrEqual(v.gauge!.present);
  });
});

describe("recordVerdict", () => {
  const moved = [span(180), span(190), span(170), span(200), still, span(100)];

  it("offers finishing once every recorded joint moved, the wrist roll aside", () => {
    expect(recordVerdict(moved)).toEqual({
      tone: "ok",
      label: "finish once each joint has been to both stops",
      canFinish: true,
    });
  });

  it("counts the joints still to move", () => {
    const one = moved.map((r, i) => (i === 1 ? still : r));
    expect(recordVerdict(one)).toEqual({
      tone: "idle",
      label: "1 joint to go",
      canFinish: false,
    });
    const two = one.map((r, i) => (i === 5 ? still : r));
    expect(recordVerdict(two).label).toBe("2 joints to go");
  });

  it("right after the middle is set nothing is ready", () => {
    const v = recordVerdict(Array.from({ length: 6 }, () => still));
    expect(v.canFinish).toBe(false);
    expect(v.label).toBe("5 joints to go");
  });

  it("with no rows yet (the first sample on its way) nothing is ready", () => {
    expect(recordVerdict([])).toEqual({
      tone: "idle",
      label: "recording…",
      canFinish: false,
    });
  });
});
