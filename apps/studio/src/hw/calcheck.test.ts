import { describe, expect, it } from "vitest";
import {
  checkRowView,
  checkVerdict,
  teeth,
  TOOTH_DEG,
  type HwJointCheck,
} from "./calcheck";

const at = (
  lo: number,
  hi: number,
  shiftDeg: number | null = null,
): HwJointCheck => ({
  low: { reached: true, errorDeg: lo },
  high: { reached: true, errorDeg: hi },
  shiftDeg,
});
const short = (lo: number | null, hi: number | null): HwJointCheck => ({
  low:
    lo === null
      ? { reached: true, errorDeg: 0.2 }
      : { reached: false, shortDeg: lo },
  high:
    hi === null
      ? { reached: true, errorDeg: -0.3 }
      : { reached: false, shortDeg: hi },
  shiftDeg: null,
});
const clean = () => [0, 1, 2, 3, 4, 5].map(() => at(0.4, -0.6));

describe("teeth", () => {
  it("counts whole teeth of the spline, within 2°", () => {
    expect(teeth(TOOTH_DEG)).toBe(1);
    expect(teeth(-15.5)).toBe(1);
    expect(teeth(2 * TOOTH_DEG + 1.9)).toBe(2);
    expect(teeth(2 * TOOTH_DEG + 2.5)).toBeNull();
    expect(teeth(7)).toBeNull(); // half a tooth: not a horn slip
    expect(teeth(1)).toBeNull(); // no teeth at all
  });
});

describe("checkRowView", () => {
  it("a joint at both stops within the tolerance checks out, its worst error shown", () => {
    const v = checkRowView(2, at(0.4, -1.6));
    expect(v).toMatchObject({ tone: "ok", label: "within 1.6°", ok: true });
  });

  it("the tolerance is inclusive, and just past it is off", () => {
    expect(checkRowView(2, at(3, 0)).ok).toBe(true);
    expect(checkRowView(2, at(3.1, 0)).ok).toBe(false);
    expect(checkRowView(2, at(0, 2), 1).ok).toBe(false);
  });

  it("a stop not reached is a step to take, not an error", () => {
    const v = checkRowView(0, short(30, null));
    expect(v).toMatchObject({
      tone: "idle",
      label: "low 30° away",
      detail: null,
      ok: false,
    });
    expect(checkRowView(0, short(null, 25)).label).toBe("high 25° away");
    const both = checkRowView(0, short(40, 41));
    expect(both.label).toBe("low 40°, high 41° away");
  });

  it("a slipped horn names its teeth", () => {
    const one = checkRowView(2, at(14.2, 14.6, 14.4));
    expect(one).toMatchObject({
      tone: "danger",
      label: "shifted +14.4°",
      ok: false,
    });
    expect(one.detail).toMatch(/^one tooth of the horn's spline/);
    expect(checkRowView(2, at(-28.5, -29, -28.8)).detail).toMatch(/^2 teeth/);
    expect(checkRowView(2, at(-28.5, -29, -28.8)).label).toBe("shifted −28.8°");
    // alike but not whole teeth
    expect(checkRowView(2, at(7, 7.5, 7.25)).detail).toBe(
      "both stops moved alike: calibrate it again",
    );
  });

  it("a shift within the tolerance is no shift", () => {
    expect(checkRowView(2, at(2, 2.5, 2.25))).toMatchObject({
      tone: "ok",
      ok: true,
    });
  });

  it("a stop gone past says the recording fell short; one stopped before says push it home", () => {
    const past = checkRowView(1, at(-5.2, 0.3));
    expect(past).toMatchObject({
      tone: "warn",
      label: "low stop −5.2°",
      ok: false,
    });
    expect(past.detail).toMatch(
      /past the low stop recorded: the recording fell short/,
    );
    const pastHigh = checkRowView(1, at(0.1, 6));
    expect(pastHigh.label).toBe("high stop +6.0°");
    expect(pastHigh.detail).toMatch(/past the high stop/);
    const before = checkRowView(1, at(4.5, 0));
    expect(before.detail).toMatch(/before the low stop recorded: push it home/);
    expect(checkRowView(1, at(0, -4.5)).detail).toMatch(/before the high stop/);
  });

  it("the wrist roll has nothing to check", () => {
    expect(checkRowView(4, at(0, 0))).toMatchObject({
      label: "no stops",
      ok: true,
      tone: "idle",
    });
  });
});

describe("checkVerdict", () => {
  it("passes when every joint checks out", () => {
    expect(checkVerdict(clean())).toEqual({
      tone: "ok",
      label: "checks out",
      passed: true,
    });
  });

  it("does not pass with no rows", () => {
    expect(checkVerdict([]).passed).toBe(false);
  });

  it("counts the joints still to take to their stops", () => {
    const rows = clean();
    rows[0] = short(30, null);
    expect(checkVerdict(rows)).toEqual({
      tone: "idle",
      label: "1 joint to go",
      passed: false,
    });
    rows[3] = short(null, 22);
    expect(checkVerdict(rows).label).toBe("2 joints to go");
  });

  it("a joint off outranks joints to go, and a shift is danger", () => {
    const rows = clean();
    rows[0] = short(30, null);
    rows[1] = at(-5, 0);
    expect(checkVerdict(rows)).toEqual({
      tone: "warn",
      label: "1 joint off",
      passed: false,
    });
    rows[2] = at(14.4, 14.4, 14.4);
    expect(checkVerdict(rows)).toEqual({
      tone: "danger",
      label: "2 joints off",
      passed: false,
    });
  });

  it("the tolerance passes through to every row", () => {
    const rows = clean();
    rows[2] = at(2.5, 0);
    expect(checkVerdict(rows).passed).toBe(true);
    expect(checkVerdict(rows, 2).passed).toBe(false);
  });
});
