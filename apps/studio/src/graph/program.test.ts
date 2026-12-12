import { describe, expect, it } from "vitest";
import type { TrajectoryDto } from "../store";
import { graphKey, graphProgramFor } from "./program";
import { defaultParams } from "./spec";
import type { CEdge, CNode } from "./types";

const node = (id: string, kind: string, params: Record<string, unknown>, x = 0): CNode =>
  ({ id, type: kind, position: { x, y: 0 }, data: { kind, params, status: "idle" } }) as unknown as CNode;
const edge = (source: string, sh: string, target: string, th: string): CEdge => ({
  id: `${source}-${target}`,
  source,
  target,
  sourceHandle: sh,
  targetHandle: th,
});
const NODES = [
  node("s", "startConfig", { q: [0, 0] }),
  node("g", "startConfig", { q: [0.4, -0.3] }),
  node("m", "moveJ", defaultParams("moveJ", 2)),
  node("v", "view", {}),
];
const EDGES = [edge("s", "config", "m", "start"), edge("g", "config", "m", "goal"), edge("m", "clip", "v", "clip")];
const TRAJ = { kind: "graph", q: [[0, 0]] } as unknown as TrajectoryDto;

describe("the graph's program", () => {
  it("is what the graph computes: moving a node, its marks or the name leave it", () => {
    const key = graphKey(NODES, EDGES, "so101");
    const moved = NODES.map((n, i) => ({ ...n, position: { x: 100 * i, y: 7 } }));
    const marked = NODES.map((n) => ({ ...n, selected: true, data: { ...n.data, status: "ok" as const, error: "x" } }));
    expect(graphKey(moved, EDGES, "so101")).toBe(key);
    expect(graphKey(marked, EDGES, "so101")).toBe(key);
    // a setting, a wire, a node or the robot: another program
    const goal = NODES.map((n) => (n.id === "g" ? { ...n, data: { ...n.data, params: { q: [0.4, -0.2] } } } : n));
    expect(graphKey(goal, EDGES, "so101")).not.toBe(key);
    expect(graphKey(NODES, EDGES.slice(0, 2), "so101")).not.toBe(key);
    expect(graphKey([...NODES, node("e", "endConfig", {})], EDGES, "so101")).not.toBe(key);
    expect(graphKey(NODES, EDGES, "panda")).not.toBe(key);
  });

  it("loads only from the graph it ran from, with exactly one View; else says why", () => {
    const s = (over: Record<string, unknown> = {}) => ({
      graphProgram: { traj: TRAJ, key: graphKey(NODES, EDGES, "so101"), views: 1 },
      graphNodes: NODES,
      graphEdges: EDGES,
      robot: { name: "so101" },
      ...over,
    });
    expect(graphProgramFor(s())).toEqual({ traj: TRAJ });
    expect(graphProgramFor(s({ graphProgram: null }))).toMatchObject({ short: "none yet" });
    const two = s();
    two.graphProgram.views = 2;
    expect(graphProgramFor(two)).toMatchObject({ short: "needs one View" });
    expect(graphProgramFor(s({ graphEdges: EDGES.slice(1) }))).toMatchObject({
      why: "the graph changed since it ran: run it again in Graph",
    });
    expect(graphProgramFor(s({ robot: { name: "panda" } }))).toMatchObject({ short: "changed: run it again" });
    expect(graphProgramFor(s({ robot: null }))).toMatchObject({ short: "changed: run it again" });
    // a run with two Views, one deleted since: run it again, not "needs one"
    const twoViews = [...NODES, node("v2", "view", {})];
    const ran = { traj: TRAJ, key: graphKey(twoViews, EDGES, "so101"), views: 2 };
    expect(graphProgramFor(s({ graphProgram: ran }))).toMatchObject({ short: "changed: run it again" });
    expect(graphProgramFor(s({ graphProgram: ran, graphNodes: twoViews }))).toMatchObject({ short: "needs one View" });
  });
});
