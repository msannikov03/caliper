import { useEffect, useState } from "react";
import { ReactFlow, Background, BackgroundVariant, Controls, MiniMap } from "@xyflow/react";
import type { ReactFlowInstance } from "@xyflow/react";
import { open, save } from "@tauri-apps/plugin-dialog";
import "@xyflow/react/dist/style.css";
import "./graph.css";
import { useStore } from "../store";
import { usePalette, useTheme } from "../theme";
import { IS_MAC } from "../keys";
import { Icon } from "../ui/icons";
import { nodeTypes } from "./nodes";
import { KIND_ORDER, NODE_SPECS } from "./spec";
import type { KindName, NodeCategory } from "./spec";
import type { CNode, CEdge } from "./types";

// The live ReactFlow instance (captured by onInit) — module-scope so the ⌘K
// palette can drive fitView without a React context, mirroring how Toolbar
// exposes openUrdf. Cleared when the editor unmounts.
let flow: ReactFlowInstance<CNode, CEdge> | null = null;

/** Re-frame the canvas around the whole graph (Fit button + palette command). */
export function fitGraphView(): void {
  void flow?.fitView({ ...FIT, duration: 220 });
}
/** Fit never zooms past 1:1: one node shouldn't fill the canvas. */
const FIT = { padding: 0.18, maxZoom: 1 };

/** Native save dialog → write the CURRENT canvas as a .caliper-graph.json. */
export async function exportGraphToFile(): Promise<void> {
  const st = useStore.getState();
  if (!st.robot) return;
  const stem = st.graphName.trim() || "graph";
  const path = await save({
    defaultPath: `${stem}.caliper-graph.json`,
    filters: [{ name: "Caliper graph", extensions: ["json"] }],
  });
  if (typeof path !== "string") return; // dialog cancelled
  await st.exportGraph(path);
}

/** Native open dialog → parse + adopt a .caliper-graph.json from disk. */
export async function importGraphFromFile(): Promise<void> {
  const picked = await open({
    multiple: false,
    directory: false,
    filters: [{ name: "Caliper graph", extensions: ["json"] }],
  });
  if (typeof picked !== "string") return; // dialog cancelled
  await useStore.getState().importGraph(picked);
}

const CATEGORY_LABEL: Record<NodeCategory, string> = {
  source: "Sources",
  compute: "Compute",
  sink: "Sinks",
};

/** The middle of the visible canvas right of the node palette, in flow
 *  coordinates, less half a node: where a new node lands. */
function viewMiddle(): { x: number; y: number } | undefined {
  const el = document.querySelector(".graph-editor .react-flow");
  if (!flow || !el) return undefined;
  const r = el.getBoundingClientRect();
  const left = r.left + 176; // the palette card covers the left edge
  const p = flow.screenToFlowPosition({
    x: left + (r.right - left) / 2,
    y: r.top + r.height * 0.42,
  });
  return { x: p.x - 120, y: p.y - 60 };
}

function Palette() {
  const addGraphNode = useStore((s) => s.addGraphNode);
  const cats: NodeCategory[] = ["source", "compute", "sink"];
  return (
    <div className="g-palette">
      <div className="g-palette-title">Add node</div>
      {cats.map((cat) => (
        <div className="g-palette-group" key={cat}>
          <div className="g-palette-cat">{CATEGORY_LABEL[cat]}</div>
          {KIND_ORDER.filter((k) => NODE_SPECS[k].category === cat).map((k: KindName) => (
            <button
              key={k}
              className={`g-palette-btn pb-${cat}`}
              title={NODE_SPECS[k].blurb}
              onClick={() => addGraphNode(k, viewMiddle())}
            >
              <i className="pb-dot" aria-hidden="true" />
              {NODE_SPECS[k].label}
            </button>
          ))}
        </div>
      ))}
    </div>
  );
}

export function GraphEditor() {
  const theme = useTheme();
  const palette = usePalette();
  const nodes = useStore((s) => s.graphNodes);
  const edges = useStore((s) => s.graphEdges);
  const onNodesChange = useStore((s) => s.onGraphNodesChange);
  const onEdgesChange = useStore((s) => s.onGraphEdgesChange);
  const onConnect = useStore((s) => s.onGraphConnect);
  const runGraph = useStore((s) => s.runGraph);
  const runGraphLive = useStore((s) => s.runGraphLive);
  const validateGraph = useStore((s) => s.validateGraph);
  const banner = useStore((s) => s.graphBanner);
  const graphName = useStore((s) => s.graphName);
  const setGraphName = useStore((s) => s.setGraphName);
  const saveGraph = useStore((s) => s.saveGraph);
  const loadGraph = useStore((s) => s.loadGraph);
  const refreshGraphList = useStore((s) => s.refreshGraphList);
  const saved = useStore((s) => s.graphSaved);
  const robot = useStore((s) => s.robot);
  const deleteSelection = useStore((s) => s.deleteGraphSelection);
  const hasSelection =
    nodes.some((n) => n.selected) || edges.some((e) => e.selected);
  const [loadSel, setLoadSel] = useState("");

  useEffect(() => {
    void refreshGraphList();
  }, [refreshGraphList]);

  // ⌘D duplicate — scoped to Graph mode by MOUNT (this editor only exists while
  // mode === "graph"), NOT via the global App keymap, so it can never fire in
  // Jog/Motion/Simulate. Typing in a param/name input is guarded explicitly here;
  // the Backspace/Delete path relies on xyflow's own isInputDOMNode guard
  // (useKeyPress ignores key events from input/textarea/select/contenteditable).
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (!(e.metaKey || e.ctrlKey) || (e.key !== "d" && e.key !== "D")) return;
      const t = e.target instanceof HTMLElement ? e.target : null;
      if (t?.closest("input, textarea, select, [contenteditable]")) return;
      e.preventDefault(); // the browser's bookmark chord
      useStore.getState().duplicateGraphSelection();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // publish the instance module-wide while this editor is mounted. State + an
  // effect, not a bare onInit assignment: a StrictMode remount runs the
  // cleanup again, and onInit is not called a second time.
  const [instance, setInstance] = useState<ReactFlowInstance<CNode, CEdge> | null>(null);
  useEffect(() => {
    flow = instance;
    return () => {
      if (flow === instance) flow = null;
    };
  }, [instance]);

  return (
    <div className="graph-editor">
      <div className="g-toolbar">
        <button className="btn primary" disabled={!robot} onClick={() => void runGraph()}>
          <Icon name="play" size={13} />
          Run
        </button>
        <button
          className="btn"
          disabled={!robot}
          title="Run, then stream the Scope traces in for a live feel (build-checked only)"
          onClick={() => void runGraphLive()}
        >
          <Icon name="record" size={13} />
          Run live
        </button>
        <button className="btn" disabled={!robot} onClick={() => void validateGraph()}>
          <Icon name="check" size={13} />
          Validate
        </button>
        <span className="g-sep" />
        <span className="g-save">
          <input
            className="g-name"
            placeholder="Graph name"
            aria-label="Graph name"
            value={graphName}
            onChange={(e) => setGraphName(e.target.value)}
          />
          <button
            className="btn"
            disabled={!graphName.trim()}
            title="Save this graph under the name"
            onClick={() => void saveGraph(graphName.trim())}
          >
            <Icon name="save" size={13} />
            Save
          </button>
        </span>
        <span className="g-saved">
          <span className="g-select">
            <select
              className="g-load"
              aria-label="Saved graphs"
              value={loadSel}
              disabled={saved.length === 0}
              onChange={(e) => setLoadSel(e.target.value)}
            >
              <option value="">{saved.length ? "Saved graphs" : "No saved graphs"}</option>
              {saved.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
            <Icon name="chevron" size={13} className="g-chev" />
          </span>
          <button className="btn" disabled={!loadSel} onClick={() => void loadGraph(loadSel)}>
            Load
          </button>
          <button
            className="icon-btn"
            title="Refresh the saved list"
            aria-label="Refresh the saved list"
            onClick={() => void refreshGraphList()}
          >
            <Icon name="reload" size={14} />
          </button>
        </span>
        <span className="g-sp" />
        <button
          className="icon-btn"
          title="Import a .caliper-graph.json file"
          aria-label="Import graph file"
          onClick={() => void importGraphFromFile()}
        >
          <Icon name="open" size={15} />
        </button>
        <button
          className="icon-btn"
          disabled={!robot}
          title="Export the canvas to a .caliper-graph.json file"
          aria-label="Export graph file"
          onClick={() => void exportGraphToFile()}
        >
          <Icon name="download" size={15} />
        </button>
        <button
          className="icon-btn"
          title="Fit the view to the graph"
          aria-label="Fit the view to the graph"
          onClick={fitGraphView}
        >
          <Icon name="fit" size={15} />
        </button>
        <button
          className="icon-btn danger"
          disabled={!hasSelection}
          title={`Delete selected nodes/edges (${IS_MAC ? "⌫ / ⌦" : "Backspace / Delete"})`}
          aria-label="Delete selection"
          onClick={deleteSelection}
        >
          <Icon name="trash" size={15} />
        </button>
      </div>
      {banner && <div className="g-banner">{banner}</div>}
      <div className="g-canvas">
        <Palette />
        <ReactFlow
          colorMode={theme}
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          onInit={setInstance}
          nodeTypes={nodeTypes}
          deleteKeyCode={["Backspace", "Delete"]}
          fitView
          fitViewOptions={FIT}
          minZoom={0.2}
          maxZoom={2.5}
          defaultEdgeOptions={{ animated: false }}
          proOptions={{ hideAttribution: false }}
        >
          <Background
            variant={BackgroundVariant.Dots}
            gap={22}
            size={1}
            color={theme === "light" ? "rgba(20,22,26,0.14)" : "rgba(255,255,255,0.07)"}
          />
          <Controls showInteractive={false} />
          {nodes.length > 0 && (
            <MiniMap
              pannable
              zoomable
              bgColor={palette.surface}
              nodeColor={theme === "light" ? "#e3e1dc" : "#30333a"}
              nodeStrokeColor={palette.border}
              maskColor={theme === "light" ? "rgba(236,235,231,0.7)" : "rgba(17,18,20,0.66)"}
            />
          )}
        </ReactFlow>
      </div>
    </div>
  );
}
