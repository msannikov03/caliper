import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// A recording stand-in for uPlot: the chart's contract with it is which
// methods it calls, and with what, as props change.
const calls: { m: string; args: unknown[] }[] = [];
vi.mock("uplot", () => {
  class FakePlot {
    width = 240;
    constructor() {
      calls.push({ m: "new", args: [] });
    }
    setData(...args: unknown[]) {
      calls.push({ m: "setData", args });
    }
    redraw(...args: unknown[]) {
      calls.push({ m: "redraw", args });
    }
    setSize() {}
    destroy() {}
  }
  return { default: FakePlot };
});
vi.mock("uplot/dist/uPlot.min.css", () => ({}));
vi.mock("../theme", () => ({ useTheme: () => "dark", usePalette: () => ({ accent: "#e8992f" }) }));
vi.mock("../chartTheme", () => ({ chartAxes: () => ({}) }));

import { EpisodeChart } from "./EpisodeChart";

describe("EpisodeChart", () => {
  let host: HTMLDivElement;
  let root: Root;
  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        disconnect() {}
      },
    );
    calls.length = 0;
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
  });
  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    vi.unstubAllGlobals();
  });

  // A bare redraw() re-applies uPlot's CURRENT x range, overwriting the range
  // setData() just queued: on mount that range is still null, and the chart drew
  // axes with no lines. Moving the split cursor must only repaint.
  it("repaints for the split cursor without resetting the x scale", () => {
    const times = [0, 0.5, 1];
    const series = [[1, 2, 3]];
    act(() => root.render(<EpisodeChart times={times} series={series} labels={["j1"]} cursorT={0.5} />));
    act(() => root.render(<EpisodeChart times={times} series={series} labels={["j1"]} cursorT={0.7} />));
    const redraws = calls.filter((c) => c.m === "redraw");
    expect(redraws.length).toBeGreaterThan(0);
    expect(redraws.every((c) => c.args[0] === false)).toBe(true);
  });

  it("hands each new episode's data to the existing plot", () => {
    act(() => root.render(<EpisodeChart times={[0, 1]} series={[[1, 2]]} labels={["j1"]} />));
    act(() => root.render(<EpisodeChart times={[0, 1, 2]} series={[[3, 4, 5]]} labels={["j1"]} />));
    expect(calls.filter((c) => c.m === "new")).toHaveLength(1);
    const sets = calls.filter((c) => c.m === "setData");
    expect(sets[sets.length - 1]?.args[0]).toEqual([
      [0, 1, 2],
      [3, 4, 5],
    ]);
  });
});
