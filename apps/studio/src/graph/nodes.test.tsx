import { act, createElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { NodeProps } from "@xyflow/react";

// a plain object the mocked store reads from; each test sets what it needs
const S: Record<string, unknown> = {};
vi.mock("../store", () => {
  const useStore = (sel: (s: Record<string, unknown>) => unknown) => sel(S);
  useStore.getState = () => S;
  return { useStore };
});
// xyflow's handles need its provider (and a layout jsdom has not): drawn as nothing
vi.mock("@xyflow/react", () => ({
  Handle: () => null,
  Position: { Left: "left", Right: "right", Top: "top", Bottom: "bottom" },
}));
vi.mock("./ScopeChart", () => ({ ScopeChart: () => null }));

import { nodeTypes } from "./nodes";
import { KIND_ORDER } from "./spec";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
const update = vi.fn();

beforeEach(() => {
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
  update.mockClear();
  for (const k of Object.keys(S)) delete S[k];
  Object.assign(S, {
    robot: {
      ndof: 3,
      jointNames: ["a", "b", "c"],
      jointKinds: ["revolute", "revolute", "revolute"],
      limits: [null, null, null],
    },
    q: [0.1, -0.2, 0.3],
    updateNodeParams: update,
    graphScopes: [],
    graphLive: false,
  });
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

const draw = (kind: string, params: Record<string, unknown>) => {
  const C = nodeTypes[kind]!;
  const props = { id: "n1", data: { kind, params, status: "idle", error: null } } as unknown as NodeProps;
  act(() => root.render(createElement(C, props)));
};
const button = (name: string) =>
  [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === name);

describe("graph nodes", () => {
  // a program set from the pose on screen starts where the arm stands (the
  // store's pose stays the arm's last reading after its session ends)
  it("Start Config and Named Config take the robot's current pose", () => {
    for (const kind of ["startConfig", "namedConfig"]) {
      update.mockClear();
      draw(kind, { q: [0, 0, 0], name: "home" });
      act(() => button("Use current pose")!.click());
      expect(update).toHaveBeenCalledWith("n1", { q: [0.1, -0.2, 0.3] });
      // a copy, not the store's own array
      expect(((update.mock.calls[0] as unknown[])[1] as { q: number[] }).q).not.toBe(S.q);
    }
  });

  it("only the config sources have it", () => {
    for (const kind of KIND_ORDER.filter((k) => k !== "startConfig" && k !== "namedConfig")) {
      draw(kind, {});
      expect(button("Use current pose")).toBeUndefined();
    }
  });

  it("End Config and Sequence are drawn", () => {
    draw("endConfig", {});
    expect(host.textContent).toContain("End Config");
    draw("sequence", {});
    expect(host.textContent).toContain("Sequence");
    expect(host.textContent).toContain("then starts where first ends");
  });
});
