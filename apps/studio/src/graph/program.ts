// The graph's program for the arm: the clip its last run made, kept with the
// graph it came from, so Motion runs it only while the graph is still that one.
import type { TrajectoryDto } from "../store";
import { serializeGraph } from "./serialize";
import type { CEdge, CNode } from "./types";

export interface GraphProgram {
  traj: TrajectoryDto;
  /** the graph it came from (graphKey) */
  key: string;
  /** View nodes in that graph: one says which clip is the program */
  views: number;
}

/** What a graph computes: its nodes' kinds and settings, its wires, its robot.
 *  Where the nodes sit, the graph's name and the last run's marks are left out:
 *  moving a node does not change the program. */
export function graphKey(nodes: CNode[], edges: CEdge[], robot?: string): string {
  const doc = JSON.parse(serializeGraph(nodes, edges, "", robot)) as { nodes: unknown; edges: unknown };
  return JSON.stringify({ nodes: doc.nodes, edges: doc.edges, robot: robot ?? null });
}

/** The program a run on the arm would load now, or why there is none. */
export function graphProgramFor(s: {
  graphProgram: GraphProgram | null;
  graphNodes: CNode[];
  graphEdges: CEdge[];
  robot: { name: string } | null;
}): { traj: TrajectoryDto } | { why: string; short: string } {
  const p = s.graphProgram;
  if (!p) {
    return { why: "run a graph with a View in Graph: the clip it shows is the program", short: "none yet" };
  }
  // changed first: a View deleted since a run with two is "run it again"
  if (p.key !== graphKey(s.graphNodes, s.graphEdges, s.robot?.name)) {
    return { why: "the graph changed since it ran: run it again in Graph", short: "changed: run it again" };
  }
  if (p.views !== 1) {
    return { why: "a program for the arm needs exactly one View: it says which clip runs", short: "needs one View" };
  }
  return { traj: p.traj };
}
