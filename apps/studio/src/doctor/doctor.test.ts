// Headless unit tests for the pure doctor-surface logic (src/doctor/doctor.ts):
// severity chip mapping, banner capping, the repair gate, the severity tally,
// and the finding→episode-row jump. Every helper gets a positive AND a
// negative case (finds/acts vs clean/no-op).

import { describe, it, expect } from "vitest";
import {
  canRepair,
  dataReportView,
  doctorSummary,
  findingEpisode,
  findingLocation,
  findingRefs,
  sevClass,
  sevLabel,
  visibleFindings,
  groupFindings,
} from "./doctor";
import type {
  DataDoctorFinding,
  DataDoctorReport,
  DoctorFinding,
  DoctorReport,
} from "./doctor";

function assetFinding(p: Partial<DoctorFinding> = {}): DoctorFinding {
  return {
    code: "A001",
    severity: "error",
    message: "link `l1` has no <inertial>",
    fixHint: null,
    autoFixable: false,
    ...p,
  };
}

function dataFinding(p: Partial<DataDoctorFinding> = {}): DataDoctorFinding {
  return {
    code: "D001",
    severity: "warning",
    feature: "observation.state",
    episode: null,
    dof: null,
    frame: null,
    message: "dof never moves",
    fixHint: "check the pipeline",
    ...p,
  };
}

function report(findings: DoctorFinding[]): DoctorReport {
  const n = (s: string) => findings.filter((f) => f.severity === s).length;
  return {
    findings,
    errors: n("error"),
    warnings: n("warn"),
    infos: n("info"),
    repair: null,
    after: null,
  };
}

describe("sevClass / sevLabel", () => {
  it("maps every severity of BOTH doctors to a distinct chip", () => {
    expect(sevClass("error")).toBe("sev-error");
    expect(sevClass("warn")).toBe("sev-warn");
    expect(sevClass("warning")).toBe("sev-warn"); // dataset spelling, same chip
    expect(sevClass("info")).toBe("sev-info");
    expect(sevLabel("error")).toBe("ERR");
    expect(sevLabel("warn")).toBe("WARN");
    expect(sevLabel("warning")).toBe("WARN");
    expect(sevLabel("info")).toBe("INFO");
  });
});

describe("dataReportView", () => {
  const whole = (p: Partial<DataDoctorReport>): DataDoctorReport => ({
    totalEpisodes: 12,
    totalFrames: 1200,
    fps: 30,
    errors: 0,
    warnings: 0,
    infos: 0,
    findings: [],
    reviewFirst: [],
    ...p,
  });

  it("lists the takes to watch once, not again as findings", () => {
    const v = dataReportView(
      whole({
        warnings: 2,
        infos: 2,
        findings: [
          dataFinding({ code: "D017" }),
          dataFinding({ code: "D018", episode: 7 }),
          dataFinding({ code: "D018", severity: "info", episode: 3 }),
          dataFinding({ code: "D019", severity: "info" }),
        ],
        reviewFirst: [
          { episode: 7, reasons: ["nothing moves in it from start to end"], motionless: true },
          { episode: 3, reasons: ["jerky"], motionless: false },
        ],
      }),
    );
    expect(v.findings.map((f) => f.code)).toEqual(["D017", "D019"]);
    expect(v.watch.map((w) => w.episode)).toEqual([7, 3]);
    // the tally counts the rows shown under it
    expect(v.summary).toBe("1 warning · 1 info · 2 to watch");
    // takes to watch and nothing else is not "no findings"
    const only = { reviewFirst: [{ episode: 7, reasons: ["jerky"], motionless: false }] };
    expect(dataReportView(whole(only)).summary).toBe("1 to watch");
  });

  it("leaves a report with nothing to watch as it is", () => {
    const v = dataReportView(whole({ errors: 1, findings: [dataFinding({ severity: "error" })] }));
    expect(v.watch).toEqual([]);
    expect(v.findings).toHaveLength(1);
    expect(v.summary).toBe("1 error");
    expect(dataReportView(whole({})).summary).toBe("no findings");
  });
});

describe("visibleFindings", () => {
  const five = [1, 2, 3, 4, 5];

  it("caps an over-long list and counts the hidden tail", () => {
    const { shown, hidden } = visibleFindings(five, 3);
    expect(shown).toEqual([1, 2, 3]); // prefix = most severe (engine pre-sorts)
    expect(hidden).toBe(2);
  });

  it("passes a short list through untouched (negative)", () => {
    expect(visibleFindings(five, 5)).toEqual({ shown: five, hidden: 0 });
    expect(visibleFindings([], 3)).toEqual({ shown: [], hidden: 0 });
  });

  it("treats a non-positive cap as 'show everything'", () => {
    expect(visibleFindings(five, 0)).toEqual({ shown: five, hidden: 0 });
    expect(visibleFindings(five, -1)).toEqual({ shown: five, hidden: 0 });
  });

  it("never aliases the input array", () => {
    const { shown } = visibleFindings(five, 5);
    expect(shown).not.toBe(five);
  });
});

describe("canRepair", () => {
  it("is true when ANY finding is auto-fixable (positive)", () => {
    const r = report([assetFinding(), assetFinding({ code: "A009", autoFixable: true })]);
    expect(canRepair(r)).toBe(true);
  });

  it("is false with no auto-fixable findings, an empty report, or null", () => {
    expect(canRepair(report([assetFinding()]))).toBe(false);
    expect(canRepair(report([]))).toBe(false);
    expect(canRepair(null)).toBe(false);
  });
});

describe("doctorSummary", () => {
  it("tallies with correct plurals and drops zero counts", () => {
    expect(doctorSummary(2, 1, 0)).toBe("2 errors · 1 warning");
    expect(doctorSummary(1, 0, 3)).toBe("1 error · 3 infos");
    expect(doctorSummary(0, 0, 1)).toBe("1 info");
  });

  it("reports a clean bill of health (negative)", () => {
    expect(doctorSummary(0, 0, 0)).toBe("no findings");
  });
});

describe("findingEpisode", () => {
  it("returns a valid episode row (positive)", () => {
    expect(findingEpisode(dataFinding({ episode: 3 }), 6)).toBe(3);
    expect(findingEpisode(dataFinding({ episode: 0 }), 1)).toBe(0);
  });

  it("rejects missing, out-of-range, and non-integer refs (negative)", () => {
    expect(findingEpisode(dataFinding(), 6)).toBeNull(); // whole-dataset finding
    expect(findingEpisode(dataFinding({ episode: 6 }), 6)).toBeNull();
    expect(findingEpisode(dataFinding({ episode: -1 }), 6)).toBeNull();
    expect(findingEpisode(dataFinding({ episode: 2.5 }), 6)).toBeNull();
    expect(findingEpisode(dataFinding({ episode: 2 }), 0)).toBeNull(); // empty table
  });
});

describe("findingRefs", () => {
  it("renders every present ref, in ep/frame/dof/feature order (positive)", () => {
    const f = dataFinding({ episode: 4, frame: 21, dof: 1, feature: "action" });
    expect(findingRefs(f)).toEqual(["ep 4", "frame 21", "dof 1", "action"]);
  });

  it("skips absent refs, including dof 0 kept and episode 0 kept", () => {
    expect(findingRefs(dataFinding({ episode: 0, dof: 0, feature: null }))).toEqual([
      "ep 0",
      "dof 0",
    ]);
  });

  it("is empty for a dataset-wide finding (negative)", () => {
    expect(findingRefs(dataFinding({ feature: null }))).toEqual([]);
  });
});

describe("findingLocation", () => {
  const rows = [{ length: 40 }, { length: 26 }];

  it("returns the instant a localized finding points at (positive)", () => {
    expect(findingLocation(dataFinding({ episode: 1, frame: 21 }), rows)).toEqual({
      episode: 1,
      frame: 21,
    });
    // frame 0 is a location like any other
    expect(findingLocation(dataFinding({ episode: 0, frame: 0 }), rows)).toEqual({
      episode: 0,
      frame: 0,
    });
  });

  it("refuses to invent one (negative)", () => {
    // a whole-dataset statistic has nowhere to point
    expect(findingLocation(dataFinding({ episode: 0 }), rows)).toBeNull();
    // an episode ref alone is a row jump, not an instant
    expect(findingLocation(dataFinding({ frame: 3 }), rows)).toBeNull();
    // past the end of THAT episode: disabled, never clamped to the last frame
    expect(findingLocation(dataFinding({ episode: 1, frame: 26 }), rows)).toBeNull();
    expect(findingLocation(dataFinding({ episode: 1, frame: -1 }), rows)).toBeNull();
    expect(findingLocation(dataFinding({ episode: 1, frame: 2.5 }), rows)).toBeNull();
    expect(findingLocation(dataFinding({ episode: 9, frame: 1 }), rows)).toBeNull();
  });
});

describe("groupFindings", () => {
  const f = (code: string, message: string) => ({ code, message });
  it("folds repeats of a code into one entry, keeping first-seen order", () => {
    const g = groupFindings([
      f("A001", "link `L1` has no <inertial>"),
      f("A007", "mesh `base.stl` is huge"),
      f("A001", "link `L2` has no <inertial>"),
      f("A001", "link `L3` has no <inertial>"),
    ]);
    expect(g.map((x) => [x.first.code, x.count])).toEqual([
      ["A001", 3],
      ["A007", 1],
    ]);
    expect(g[0].first.message).toBe("link `L1` has no <inertial>");
    expect(g[0].subjects).toEqual(["L1", "L2", "L3"]);
  });
  it("keeps findings apart when the same code says something different", () => {
    const g = groupFindings([
      f("A001", "link `L1` has no <inertial>: massless"),
      f("A001", "moving link `L2` has no <inertial>; welded bodies carry mass"),
      f("A006", "collision mesh `a.stl` has 90000 vertices"),
      f("A006", "collision mesh `b.stl` has 120000 vertices"),
      f("A003", "mesh `a.stl` on link `L1` is missing"),
      f("A003", "mesh `b.stl` on link `L2` is missing"),
    ]);
    expect(g.map((x) => x.count)).toEqual([1, 1, 1, 1, 1, 1]);
  });
  it("keeps findings apart when the advice differs", () => {
    const msg = (j: string) => `joint \`${j}\` <limit lower="x"> is not a number`;
    const g = groupFindings([
      { code: "A016", message: msg("j1"), fixHint: "repair with inject_limits", autoFixable: true },
      { code: "A016", message: msg("j2"), fixHint: "fix the value by hand", autoFixable: false },
      { code: "A016", message: msg("j3"), fixHint: "fix the value by hand", autoFixable: false },
    ]);
    expect(g.map((x) => [x.first.fixHint, x.count, x.subjects])).toEqual([
      ["repair with inject_limits", 1, ["j1"]],
      ["fix the value by hand", 2, ["j2", "j3"]],
    ]);
  });
  it("counts findings without a quoted subject too", () => {
    const g = groupFindings([f("A002", "no root link"), f("A002", "no root link")]);
    expect(g).toHaveLength(1);
    expect(g[0].count).toBe(2);
    expect(g[0].subjects).toEqual([]);
  });
});
