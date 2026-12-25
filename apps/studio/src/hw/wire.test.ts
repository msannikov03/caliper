import { describe, expect, it } from "vitest";
import wire from "./wire.fixture.json";
import { goToNote, hwTarget } from "./hwSlice";
import { checkRowView, type HwJointCheck } from "./calcheck";
import { recordRowView, type HwRangeRow } from "./calrecord";
import { followLine, type HwFollow, type HwLeader, type HwLeaderFiles } from "./leader";
import {
  hwControls,
  hwEndedPatch,
  hwInfoFromConnect,
  hwStatePatch,
  type HwCalib,
  type HwCheck,
  type HwConnectDto,
  type HwEndedEvent,
  type HwFinding,
  type HwJog,
  type HwRun,
  type HwRunReport,
  type HwJointError,
  type HwRunSeries,
  HwTarget,
  type HwMotor,
  type HwPort,
  type HwStateEvent,
} from "./hw";
import type { HwPolicy, PilotReport } from "../pilot/pilot";

// wire.fixture.json is what the backend's DTOs serialize to (pinned by the Rust
// test the_wire_shapes_are_the_ones_the_ui_reads in src-tauri/src/hw.rs). These
// key lists are checked complete against the TS types by the compiler, and
// against the fixture here: a field renamed on either side fails one of them.
const STATE = {
  sessionId: 1,
  tick: 1,
  t: 1,
  link: 1,
  q: 1,
  qd: 1,
  frames: 1,
  motors: 1,
  holding: 1,
  enabled: 1,
  estopped: 1,
  keepsHold: 1,
  readHz: 1,
  readErrors: 1,
  calib: 1,
  check: 1,
  file: 1,
  unsaved: 1,
  notice: 1,
  jog: 1,
  leader: 1,
  policy: 1,
} satisfies Record<keyof HwStateEvent, 1>;
const LEADER = { port: 1, readHz: 1, problem: 1, follow: 1, ended: 1 } satisfies Record<keyof HwLeader, 1>;
const POLICY = { run: 1, running: 1, thinking: 1, approaching: 1, blocked: 1, ended: 1, report: 1 } satisfies Record<keyof HwPolicy, 1>;
const PILOT_REPORT = { time: 1, waited: 1, blocked: 1, slowed: 1, answers: 1, slowest: 1, heldBack: 1, outside: 1, still: 1 } satisfies Record<keyof PilotReport, 1>;
const FOLLOW = { matched: 1, joint: 1, toGoDeg: 1 } satisfies Record<keyof HwFollow, 1>;
const FILES = { folder: 1, files: 1 } satisfies Record<keyof HwLeaderFiles, 1>;
const JOG = { speedDeg: 1, latched: 1, held: 1, joint: 1, target: 1, run: 1 } satisfies Record<keyof HwJog, 1>;
const RUN = { id: 1, t: 1, duration: 1, running: 1, peak: 1, off: 1 } satisfies Record<keyof HwRun, 1>;
const REPORT = { id: 1, rows: 1, held: 1, truncated: 1, drive: 1, gripped: 1, joints: 1, series: 1 } satisfies Record<keyof HwRunReport, 1>;
const JOINT_ERROR = { max: 1, rms: 1, atHeld: 1, atT: 1 } satisfies Record<keyof HwJointError, 1>;
const SERIES = { held: 1, t: 1, goal: 1, measured: 1, starts: 1 } satisfies Record<keyof HwRunSeries, 1>;
const TARGET = { arrived: 1, short: 1 } satisfies Record<keyof HwTarget, 1>;
const CALIB = { middleSet: 1, rows: 1, error: 1 } satisfies Record<keyof HwCalib, 1>;
const RANGE = { min: 1, present: 1, max: 1 } satisfies Record<keyof HwRangeRow, 1>;
const CHECK = { final: 1, rows: 1, error: 1 } satisfies Record<keyof HwCheck, 1>;
const JOINT = { low: 1, high: 1, shiftDeg: 1 } satisfies Record<keyof HwJointCheck, 1>;
const MOTOR = {
  id: 1,
  name: 1,
  position: 1,
  load: 1,
  voltage: 1,
  temperatureC: 1,
  alarms: 1,
  torqueOn: 1,
} satisfies Record<keyof HwMotor, 1>;
const FINDING = { code: 1, severity: 1, motor: 1, message: 1, fixHint: 1 } satisfies Record<
  keyof HwFinding,
  1
>;
const ENDED = { sessionId: 1, reason: 1, findings: 1 } satisfies Record<keyof HwEndedEvent, 1>;
const CONNECT = { sessionId: 1, error: 1, findings: 1 } satisfies Record<keyof HwConnectDto, 1>;
const PORT = { name: 1, description: 1 } satisfies Record<keyof HwPort, 1>;

const keys = (o: object) => Object.keys(o).sort();

describe("the backend's wire shapes", () => {
  it("carry exactly the fields the UI types name", () => {
    const states = [wire.state, wire.calibrating, wire.checking, wire.uncalibrated, wire.following];
    expect(keys(wire.following.leader)).toEqual(keys(LEADER));
    expect(keys(wire.following.leader.follow)).toEqual(keys(FOLLOW));
    expect(keys(wire.following.policy)).toEqual(keys(POLICY));
    expect(keys(wire.following.policy.report)).toEqual(keys(PILOT_REPORT));
    expect(keys(wire.leaderFiles)).toEqual(keys(FILES));
    for (const st of states) expect(keys(st)).toEqual(keys(STATE));
    expect(keys(wire.calibrating.calib!)).toEqual(keys(CALIB));
    for (const r of wire.calibrating.calib!.rows!) expect(keys(r)).toEqual(keys(RANGE));
    expect(keys(wire.checking.check!)).toEqual(keys(CHECK));
    for (const j of wire.checking.check!.rows) {
      expect(keys(j)).toEqual(keys(JOINT));
      // a stop carries what its kind needs, and nothing else
      for (const s of [j.low, j.high] as Record<string, unknown>[]) {
        expect(keys(s)).toEqual(s.reached ? ["errorDeg", "reached"] : ["reached", "shortDeg"]);
      }
    }
    for (const m of wire.state.motors) expect(keys(m)).toEqual(keys(MOTOR));
    for (const j of [wire.state.jog, wire.checking.jog, wire.moving.jog, wire.running.jog]) expect(keys(j!)).toEqual(keys(JOG));
    expect(keys(wire.moving.jog!.target!)).toEqual(keys(TARGET));
    expect(keys(wire.running.jog!.run!)).toEqual(keys(RUN));
    expect(keys(wire.runReport)).toEqual(keys(REPORT));
    for (const j of wire.runReport.joints) expect(keys(j)).toEqual(keys(JOINT_ERROR));
    expect(keys(wire.runReport.series)).toEqual(keys(SERIES));
    // per row, one per joint: the chart reads goal[row][joint]
    expect(wire.runReport.series.goal.map((r) => r.length)).toEqual([2, 2]);
    expect(wire.runReport.joints).toHaveLength(2);
    for (const f of [...wire.doctor, ...wire.ended.findings, ...wire.refused.findings]) {
      expect(keys(f)).toEqual(keys(FINDING));
    }
    expect(keys(wire.ended)).toEqual(keys(ENDED));
    expect(keys(wire.refused)).toEqual(keys(CONNECT));
    expect(keys(wire.connected)).toEqual(keys(CONNECT));
    for (const p of wire.ports) expect(keys(p)).toEqual(keys(PORT));
  });

  it("go through the UI's handlers as the UI means them", () => {
    const ev = wire.state as HwStateEvent;
    const hw = hwInfoFromConnect((wire.connected as HwConnectDto).sessionId!, "/dev/ttyACM0");
    const p = hwStatePatch(hw, ev);
    expect(p.q).toEqual(wire.state.q);
    expect(p.frames).toEqual(wire.state.frames);
    expect(p.hw.motors[2]).toMatchObject({ temperatureC: 31, voltage: 7.4, alarms: ["overload"] });
    expect(p.hw.readHz).toBe(99.5);
    // the sixth motor's torque flag is unread (null on the wire)
    expect(hwControls(p.hw).label).toBe("Torque unknown");

    // without a calibration the model keeps its pose; the rest still lands
    for (const st of [wire.calibrating, wire.uncalibrated]) {
      const u = hwStatePatch(hw, st as HwStateEvent);
      expect(u).not.toHaveProperty("q");
      expect(u).not.toHaveProperty("frames");
      expect(u.hw.link).toBe(st.link);
    }
    const cal = hwStatePatch(hw, wire.calibrating as HwStateEvent).hw.calib!;
    expect(cal.middleSet).toBe(true);
    expect(recordRowView(0, cal.rows![0]).ok).toBe(true);
    expect(hwStatePatch(hw, wire.uncalibrated as HwStateEvent).hw.notice).toContain("uncalibrated");
    const chk = hwStatePatch(hw, wire.checking as HwStateEvent).hw.check!;
    expect(chk.final).toBe(false);
    // the elbow's high stop is still to go; the lift's horn slipped a tooth
    expect(checkRowView(2, chk.rows[2]).ok).toBe(false);
    expect(checkRowView(1, chk.rows[1]).detail).toMatch(/one tooth/);
    expect(p.hw.file).toBe("/c/arm.json");
    expect(p.hw.jog).toEqual({ speedDeg: 30, latched: null, held: true, joint: 2, target: null, run: null });
    expect(hwStatePatch(hw, wire.running as HwStateEvent).hw.jog?.run).toEqual({ id: 5, t: 0.25, duration: 1, running: true, peak: 2, off: null });
    const led = hwStatePatch(hw, wire.following as HwStateEvent).hw.leader!;
    expect(followLine(led).text).toBe("matching: 34° to go (elbow_flex)");
    // a "go to" held whose pose the shoulder lift cannot reach
    const moving = hwStatePatch(hw, wire.moving as HwStateEvent).hw;
    expect(hwTarget(moving)).toEqual({ arrived: false, short: [1] });
    expect(goToNote(hwTarget(moving)!, ["shoulder_pan", "shoulder_lift"])).toMatch(/^shoulder_lift stops short/);
    expect(hwStatePatch(hw, wire.checking as HwStateEvent).hw.jog?.latched).toMatch(/joint 2/);
    expect(hwStatePatch(hw, wire.uncalibrated as HwStateEvent).hw.jog).toBeNull();

    const end = hwEndedPatch(wire.ended as HwEndedEvent);
    expect(end.hwError).toContain("did not answer");
    expect(end.hwFindings?.[0].fixHint).toBe("check its cable");
  });
});
