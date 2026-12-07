import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SingularityReport } from "../store";

const REPORT: SingularityReport = {
  manipulability: 2.03e-4,
  conditionNumber: 301,
  sigmaMin: 6.71e-3,
  sigma: [0.216, 0.05, 6.71e-3],
  kind: "boundary",
  offendingJoints: [2],
  epsActivate: 0.02,
  tipWorld: [0.3, 0, 0.1],
  ellipsoidAxes: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  ellipsoidRadii: [0.216, 0.05, 6.71e-3],
};
vi.mock("../store", () => ({
  useStore: (sel: (s: { report: SingularityReport }) => unknown) => sel({ report: REPORT }),
}));

import { SingularityHud } from "./SingularityHud";

describe("SingularityHud fold toggle", () => {
  let host: HTMLDivElement;
  let root: Root;
  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
  });
  afterEach(() => {
    act(() => root.unmount());
    host.remove();
  });

  // The fold itself is CSS (hud.css, narrow windows only); the component owns
  // the state the CSS reads: data-open on the card, aria-expanded on the button.
  it("starts folded and unfolds/refolds from the chevron", () => {
    act(() => root.render(<SingularityHud />));
    const card = host.querySelector(".sing-hud")!;
    const btn = host.querySelector<HTMLButtonElement>(".h-toggle")!;
    expect(card.hasAttribute("data-open")).toBe(false);
    expect(btn.getAttribute("aria-expanded")).toBe("false");
    act(() => btn.click());
    expect(card.hasAttribute("data-open")).toBe(true);
    expect(btn.getAttribute("aria-expanded")).toBe("true");
    act(() => btn.click());
    expect(card.hasAttribute("data-open")).toBe(false);
  });

  it("keeps the details and the way-out note in the DOM (hidden only by CSS)", () => {
    act(() => root.render(<SingularityHud />));
    expect(host.querySelector(".ellipse-wrap")).not.toBeNull();
    expect(host.querySelector(".note")?.textContent).toContain("Bring it closer to the base");
  });
});
