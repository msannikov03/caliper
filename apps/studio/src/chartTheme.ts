// Axis colours for the uPlot charts (Graph scope, Data episodes). uPlot
// paints a canvas, so CSS variables can't reach it: charts read these and
// rebuild when the theme changes.
import type { Palette, Theme } from "./theme";

/** Call once PER AXIS: uPlot keeps per-axis state on the grid/ticks objects,
 *  and an x and y axis sharing them stop drawing after a setData. */
export function chartAxes(theme: Theme, p: Palette) {
  const ink = theme === "light" ? "20,22,26" : "255,255,255";
  return {
    stroke: p.muted,
    grid: { stroke: `rgba(${ink},${theme === "light" ? 0.07 : 0.05})`, width: 1 },
    ticks: { stroke: `rgba(${ink},${theme === "light" ? 0.12 : 0.08})`, width: 1 },
  };
}
