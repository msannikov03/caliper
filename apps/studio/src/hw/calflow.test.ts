import { describe, expect, it } from "vitest";
import { calStamp, calStep, handTargets, saveNote } from "./calflow";
import { hwInfoFromConnect, type HwInfo } from "./hw";

const info = (p: Partial<HwInfo> = {}): HwInfo => ({
  ...hwInfoFromConnect(3, "/dev/ttyACM0"),
  seen: true,
  link: "arm",
  ...p,
});
const row = { min: 2047, present: 2047, max: 2047 };

describe("calStep", () => {
  it("is nothing before the first state", () => {
    expect(calStep(info({ seen: false }))).toBeNull();
    expect(calStep(info({ link: null }))).toBeNull();
  });

  it("reads the step off the session's state alone", () => {
    expect(calStep(info())).toEqual({ kind: "arm" });
    expect(calStep(info({ link: "uncalibrated" }))).toEqual({ kind: "uncalibrated" });
    expect(calStep(info({ link: "calibrating", calib: null }))).toEqual({ kind: "middle", error: null });
    expect(
      calStep(info({ link: "calibrating", calib: { middleSet: false, rows: null, error: "wrapped" } })),
    ).toEqual({ kind: "middle", error: "wrapped" });
    expect(
      calStep(info({ link: "calibrating", calib: { middleSet: true, rows: [row], error: null } })),
    ).toEqual({ kind: "record", rows: [row] });
    // the first sample not landed yet
    expect(
      calStep(info({ link: "calibrating", calib: { middleSet: true, rows: null, error: null } })),
    ).toEqual({ kind: "record", rows: [] });
    const check = { final: false, rows: [], error: null };
    expect(calStep(info({ check }))).toEqual({ kind: "check", check });
  });

  it("calibrating outranks a check (the backend never has both)", () => {
    const check = { final: false, rows: [], error: null };
    expect(calStep(info({ link: "calibrating", check }))?.kind).toBe("middle");
  });
});

describe("calStamp", () => {
  it("is the local time to the minute, zero-padded", () => {
    expect(calStamp(new Date(2026, 0, 5, 7, 3))).toBe("20260105-0703");
    expect(calStamp(new Date(2026, 11, 7, 23, 59))).toBe("20261207-2359");
  });
});

describe("handTargets", () => {
  it("the wrist roll has no stops to take it to", () => {
    expect(handTargets(4)).toEqual(["middle"]);
    for (const slot of [0, 1, 2, 3, 5]) expect(handTargets(slot)).toEqual(["low", "middle", "high"]);
  });
});

describe("saveNote", () => {
  it("asks to save a calibration kept only in the app's folder, or in none", () => {
    expect(saveNote(info({ unsaved: true, file: "/d/so101-x.json" }))).toContain("data folder");
    expect(saveNote(info({ unsaved: true, file: null }))).toContain("no file");
    expect(saveNote(info({ unsaved: false, file: "/c/arm.json" }))).toBeNull();
    // only a calibrated arm has a calibration to save
    expect(saveNote(info({ link: "calibrating", unsaved: true }))).toBeNull();
  });
});
