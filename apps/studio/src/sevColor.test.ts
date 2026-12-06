import { describe, expect, it } from "vitest";
import { proximity, rampColor, severity } from "./sevColor";

describe("proximity", () => {
  it("is ok exactly when the engine reports no singularity (σ ≥ ε)", () => {
    expect(proximity(severity(1e-2, 1e-2))).toBe("ok");
    expect(proximity(severity(5e-2, 1e-2))).toBe("ok");
    // the SO-101 at home: σ 6.7e-3 < ε 1e-2 — the engine flags it, so must we
    expect(proximity(severity(6.71e-3, 1e-2))).toBe("near");
    expect(proximity(severity(2e-3, 1e-2))).toBe("at");
    expect(proximity(0)).toBe("at");
  });
  it("colours follow the same three steps", () => {
    const p = { good: "g", caution: "c", danger: "d" };
    expect([1, 0.5, 0.1].map((f) => rampColor(f, p))).toEqual(["g", "c", "d"]);
  });
});
