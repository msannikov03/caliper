import { describe, expect, it } from "vitest";
import {
  classifyHwEvent,
  connectBlocker,
  connectNote,
  hwControls,
  hwEndedPatch,
  hwFlushFate,
  hwInfoFromConnect,
  hwStatePatch,
  isSo101,
  motorTone,
  motorsSummary,
  portLabel,
  SO101_JOINTS,
  VIRTUAL_PORT,
  type HwInfo,
  type HwMotor,
  type HwStateEvent,
} from "./hw";

const motor = (id: number, torqueOn: boolean | null, extra: Partial<HwMotor> = {}): HwMotor => ({
  id,
  name: SO101_JOINTS[id - 1],
  position: 2048,
  load: 0,
  voltage: 7.4,
  temperatureC: 30,
  alarms: [],
  torqueOn,
  ...extra,
});

const motors = (t: (boolean | null)[]) => t.map((on, i) => motor(i + 1, on));

const info = (p: Partial<HwInfo> = {}): HwInfo => ({
  ...hwInfoFromConnect(3, VIRTUAL_PORT),
  seen: true,
  motors: motors([false, false, false, false, false, false]),
  ...p,
});

const event = (p: Partial<HwStateEvent> = {}): HwStateEvent => ({
  link: "arm",
  calib: null,
  check: null,
  jog: null,
  file: null,
  unsaved: false,
  notice: null,
  sessionId: 3,
  tick: 10,
  t: 0.1,
  q: [0, 0.1, 0.2, 0.3, 0.4, 0.5],
  qd: [0, 0, 0, 0, 0, 0],
  frames: [[1]],
  motors: motors([true, true, true, true, true, true]),
  holding: true,
  enabled: true,
  estopped: false,
  keepsHold: false,
  readHz: 98,
  readErrors: 0,
  ...p,
});

describe("events", () => {
  it("stashes the current session's events and drops older ones", () => {
    const cur = info();
    expect(classifyHwEvent(cur, 3, 0)).toBe("stash");
    expect(classifyHwEvent(cur, 2, 0)).toBe("drop");
    expect(classifyHwEvent(cur, 2, 1)).toBe("drop");
  });

  it("stashes a newer session's events only while a connect is in flight", () => {
    expect(classifyHwEvent(null, 4, 0)).toBe("drop");
    expect(classifyHwEvent(null, 4, 1)).toBe("stash");
    expect(classifyHwEvent(info(), 4, 1)).toBe("stash");
    expect(classifyHwEvent(info(), 4, 0)).toBe("drop");
  });

  it("applies only the current session's event, keeps a newer one", () => {
    expect(hwFlushFate(info(), null)).toBe("drop");
    expect(hwFlushFate(null, event())).toBe("keep");
    expect(hwFlushFate(info(), event())).toBe("apply");
    expect(hwFlushFate(info(), event({ sessionId: 4 }))).toBe("keep");
    expect(hwFlushFate(info(), event({ sessionId: 2 }))).toBe("drop");
  });

  it("puts the pose where every pose source does, and the rest on hw", () => {
    const ev = event();
    const p = hwStatePatch(hwInfoFromConnect(3, "/dev/ttyACM0"), ev);
    expect(p.q).toBe(ev.q);
    expect(p.frames).toBe(ev.frames);
    expect(p.hw).toMatchObject({
      sessionId: 3,
      port: "/dev/ttyACM0",
      seen: true,
      holding: true,
      enabled: true,
      readHz: 98,
    });
  });

  it("says nothing on a plain end, and why on an error end", () => {
    expect(hwEndedPatch({ sessionId: 3, reason: "stopped", findings: [] })).toEqual({
      hw: null,
      hwError: null,
      hwFindings: null,
    });
    expect(hwEndedPatch({ sessionId: 3, reason: "superseded", findings: [] }).hwError).toBeNull();
    const f = {
      code: "H003",
      severity: "error" as const,
      motor: "elbow_flex (id 3)",
      message: "does not answer",
      fixHint: null,
    };
    const p = hwEndedPatch({ sessionId: 3, reason: "error: motor 3 timed out", findings: [f] });
    expect(p.hw).toBeNull();
    expect(p.hwError).toBe("The arm was lost: motor 3 timed out. It is left as it was.");
    expect(p.hwFindings).toEqual([f]);
  });
});

describe("controls", () => {
  it("a limp arm offers Torque on, Stop and the doctor", () => {
    const c = hwControls(info());
    expect(c.label).toBe("Limp");
    expect(c.torque).toMatchObject({ label: "Torque on", on: true, disabled: false });
    expect(c.stop).toEqual({ label: "Stop", clear: false });
    expect(c.doctor.disabled).toBe(false);
  });

  it("a holding arm offers Torque off and refuses the doctor", () => {
    const c = hwControls(info({ holding: true, enabled: true, motors: motors(Array(6).fill(true)) }));
    expect(c.label).toBe("Holding");
    expect(c.tone).toBe("ok");
    expect(c.torque).toMatchObject({ label: "Torque off", on: false });
    expect(c.torque.title).toContain("support it");
    expect(c.doctor.disabled).toBe(true);
    expect(c.detail).toBeNull();
  });

  // the case the backend's `enabled` gets wrong: Stop, then Clear — the motors
  // still hold while enabled is false; the button must offer to let go
  it("follows the motors, not `enabled`, after Stop and Clear", () => {
    const all = motors(Array(6).fill(true));
    const stopped = hwControls(info({ holding: true, enabled: false, estopped: true, motors: all }));
    expect(stopped.label).toBe("Stopped · holding");
    expect(stopped.tone).toBe("danger");
    expect(stopped.stop).toEqual({ label: "Clear stop", clear: true });
    expect(stopped.torque.label).toBe("Torque off");
    expect(stopped.detail).toContain("cleared");

    const cleared = hwControls(info({ holding: true, enabled: false, estopped: false, motors: all, link: "arm" }));
    expect(cleared.label).toBe("Holding");
    expect(cleared.torque.label).toBe("Torque off");
    // it holds, but nothing moves it until the torque is turned on again: said
    expect(cleared.detail).toMatch(/not turned on since a Stop.*Torque off, then on/);
    expect(cleared.doctor.disabled).toBe(true);
  });

  // held by this app since its own torque-on (after a Stop and Clear, or a
  // reconnect that took the hold over): Torque on takes it over, nothing limp
  it("offers Torque on for an arm this app holds since its own torque-on", () => {
    const all = motors(Array(6).fill(true));
    const kept = hwControls(info({ holding: true, enabled: false, keepsHold: true, motors: all, link: "arm" }));
    expect(kept.torque).toMatchObject({ label: "Torque on", on: true, disabled: false });
    expect(kept.torque.title).toContain("the torque stays on");
    expect(kept.detail).toMatch(/Torque on takes it over without letting go/);
    // stopped: Clear first, and the torque button lets go as before
    const stopped = hwControls(info({ holding: true, enabled: false, keepsHold: true, estopped: true, motors: all, link: "arm" }));
    expect(stopped.torque.label).toBe("Torque off");
    // enabled already, or partly holding: not offered
    const on = hwControls(info({ holding: true, enabled: true, keepsHold: true, motors: all, link: "arm" }));
    expect(on.torque.label).toBe("Torque off");
    const part = motors([true, true, false, true, true, true]);
    const partly = hwControls(info({ holding: true, enabled: false, keepsHold: true, motors: part, link: "arm" }));
    expect(partly.torque.label).toBe("Torque off");
  });

  it("refuses Torque on while stopped and limp", () => {
    const c = hwControls(info({ estopped: true }));
    expect(c.label).toBe("Stopped · limp");
    expect(c.torque).toMatchObject({ label: "Torque on", disabled: true });
    expect(c.torque.title).toContain("clear the stop");
  });

  it("names a partly holding arm", () => {
    const c = hwControls(
      info({ holding: true, enabled: true, motors: motors([true, true, false, true, true, true]) }),
    );
    expect(c.label).toBe("Holding 5 of 6");
    expect(c.tone).toBe("warn");
    expect(c.detail).toContain("let go on their own");
    expect(c.torque.label).toBe("Torque off");
  });

  it("before the first state, offers nothing it cannot know", () => {
    const c = hwControls(hwInfoFromConnect(3, VIRTUAL_PORT));
    expect(c.label).toBe("Connecting");
    expect(c.torque.disabled).toBe(true);
    expect(c.doctor.disabled).toBe(true);
  });

  it("offers nothing while a torque flag is unknown", () => {
    const c = hwControls(info({ motors: motors([false, false, null, false, false, false]) }));
    expect(c.label).toBe("Torque unknown");
    expect(c.doctor.disabled).toBe(true);
    expect(c.torque).toMatchObject({ label: "Torque on", disabled: true });
  });

  it("does not take an unread flag for a motor that let go", () => {
    const c = hwControls(
      info({ holding: true, enabled: true, motors: motors([true, true, null, true, true, true]) }),
    );
    expect(c.label).toBe("Torque unknown");
    expect(c.detail).toBeNull();
  });

  it("puts a latched stop above an unknown flag", () => {
    const c = hwControls(
      info({ holding: true, estopped: true, motors: motors([true, true, null, true, true, true]) }),
    );
    expect(c.label).toBe("Stopped · torque unknown");
    expect(c.tone).toBe("danger");
    expect(c.stop).toEqual({ label: "Clear stop", clear: true });
  });
});

describe("readouts", () => {
  it("sums the motors up by the worst of them", () => {
    const ms = motors(Array(6).fill(true));
    expect(motorsSummary(ms)).toEqual({ label: `${ms[0].temperatureC} °C · ${ms[0].voltage.toFixed(1)} V`, tone: "ok" });
    const hot = ms.map((m, i) => (i === 4 ? { ...m, temperatureC: 58 } : m));
    expect(motorsSummary(hot)).toMatchObject({ label: expect.stringContaining("58 °C"), tone: "warn" });
    const alarm = hot.map((m, i) => (i === 1 ? { ...m, alarms: ["overload"] } : m));
    expect(motorsSummary(alarm).tone).toBe("danger");
  });

  it("colours a motor by alarms, heat and supply", () => {
    expect(motorTone(motor(1, true))).toBe("ok");
    expect(motorTone(motor(1, true, { alarms: ["overload"] }))).toBe("danger");
    expect(motorTone(motor(1, true, { temperatureC: 66 }))).toBe("danger");
    expect(motorTone(motor(1, true, { temperatureC: 56 }))).toBe("warn");
    expect(motorTone(motor(1, true, { voltage: 5.8 }))).toBe("warn");
  });

  it("labels ports", () => {
    expect(portLabel({ name: VIRTUAL_PORT, description: "Virtual SO-101" })).toBe("Virtual SO-101");
    expect(portLabel({ name: "/dev/ttyACM0", description: "USB Single Serial" })).toBe(
      "/dev/ttyACM0 — USB Single Serial",
    );
    expect(portLabel({ name: "COM3", description: null })).toBe("COM3");
  });

  it("says what Connect is waiting for", () => {
    expect(connectBlocker(VIRTUAL_PORT, false)).toContain("load the SO-101");
    expect(connectBlocker(null, true)).toBe("pick a port");
    // a real arm without its file connects too: uncalibrated, to calibrate it
    expect(connectBlocker("/dev/ttyACM0", true)).toBeNull();
    expect(connectBlocker(VIRTUAL_PORT, true)).toBeNull();
    expect(connectNote("/dev/ttyACM0", null)).toContain("uncalibrated");
    expect(connectNote("/dev/ttyACM0", "/x/cal.json")).toBeNull();
    expect(connectNote(VIRTUAL_PORT, null)).toBeNull();
    expect(connectNote(null, null)).toBeNull();
  });

  it("recognises the SO-101 as the backend does", () => {
    expect(isSo101(SO101_JOINTS)).toBe(true);
    expect(isSo101(["1", "2", "3", "4", "5", "6"])).toBe(true);
    expect(isSo101(SO101_JOINTS.slice(0, 5))).toBe(false);
    expect(isSo101([...SO101_JOINTS].reverse())).toBe(false);
    expect(isSo101(null)).toBe(false);
  });
});

describe("the controls while calibrating, checking, uncalibrated", () => {
  const limp = { holding: false, enabled: false, motors: motors([false, false, false, false, false, false]) };
  it("keep the torque off with the reason, and say there is no pose", () => {
    const cal = hwControls(info({ ...limp, link: "calibrating" }));
    expect(cal.label).toBe("Calibrating");
    expect(cal.torque).toMatchObject({ label: "Torque on", disabled: true });
    expect(cal.torque.title).toContain("calibration");
    expect(cal.doctor.disabled).toBe(true);
    expect(cal.detail).toContain("No pose");
    const un = hwControls(info({ ...limp, link: "uncalibrated" }));
    expect(un.label).toBe("Uncalibrated");
    expect(un.torque.disabled).toBe(true);
    // the doctor runs on an uncalibrated arm: it is how to find out why
    expect(un.doctor.disabled).toBe(false);
    const chk = hwControls(info({ ...limp, link: "arm", check: { final: false, rows: [], error: null } }));
    expect(chk.label).toBe("Checking");
    expect(chk.torque.disabled).toBe(true);
    expect(chk.torque.title).toContain("check");
    expect(chk.detail).toBeNull();
  });

  it("letting go is never held back", () => {
    const c = hwControls(info({ link: "uncalibrated", holding: true, motors: motors([true, true, true, true, true, true]) }));
    expect(c.torque).toMatchObject({ label: "Torque off", disabled: false });
  });

  it("the latch still outranks them", () => {
    expect(hwControls(info({ ...limp, link: "calibrating", estopped: true })).label).toBe("Stopped · limp");
  });
});

describe("an end that left the arm uncalibrated", () => {
  it("does not say the arm is left as it was", () => {
    const p = hwEndedPatch({
      sessionId: 3,
      reason: "error: elbow_flex (id 3) did not answer; the arm is left uncalibrated: calibrate it again",
      findings: [],
    });
    expect(p.hwError).toContain("left uncalibrated");
    expect(p.hwError).not.toContain("as it was");
    const lost = hwEndedPatch({ sessionId: 3, reason: "error: elbow_flex (id 3) did not answer", findings: [] });
    expect(lost.hwError).toContain("It is left as it was");
  });
});

