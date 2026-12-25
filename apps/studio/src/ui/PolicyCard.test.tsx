import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PilotLook } from "../pilot/pilot";

const sent: [string, unknown][] = [];
let then: () => Promise<ArrayBuffer>;
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (name: string, args: unknown) => {
    if (name === "pilot_then") {
      sent.push([name, args]);
      return then();
    }
    if (name === "rec_picture") return new ArrayBuffer(0);
    if (name === "pilot_pythons") return ["/lerobot/bin/python"];
    return [];
  },
}));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: vi.fn() }));

import { useStore } from "../store";
import { PolicyCard } from "./PolicyCard";

const camera = (robot: string) => ({ key: `observation.images.${robot}`, robot, width: 640, height: 480 });
const LOOK: PilotLook = {
  dir: "/p/act",
  name: "act",
  kind: "act",
  chunk: 100,
  steps: 100,
  takesTask: false,
  trainedOn: "someone/pick",
  trainSteps: 1000,
  cameras: [camera("front"), camera("wrist")],
  units: "degrees",
  unitsSure: true,
  fps: 30,
  dataset: "pick",
};
const format = { width: 640, height: 480, fps: 30 };

let host: HTMLDivElement;
let root: Root;
const was = useStore.getState();
beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  URL.createObjectURL = () => "blob:then";
  URL.revokeObjectURL = () => {};
  sent.length = 0;
  then = async () => new ArrayBuffer(4);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  useStore.setState({
    mode: "motion",
    hw: { sessionId: 1, link: "arm", estopped: false, jog: { latched: null, run: null } } as never,
    pilotLook: LOOK,
    pilotPython: "/lerobot/bin/python",
    recRoot: "/data/pick",
    // (only the front one is there)
    recPicks: [{ id: "cam:0", name: "front", format }],
    recStatus: { ...was.recStatus, cameras: [{ id: "cam:0", format, error: null }] } as never,
  });
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  useStore.setState(was, true);
});
const button = (text: string) =>
  [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent?.includes(text));
const shown = async () => {
  await act(async () => root.render(<PolicyCard />));
  await act(async () => host.querySelector<HTMLButtonElement>(".h-toggle")!.click());
};

describe("Run", () => {
  it("does not move under the pointer when it is pressed: what goes then is below it", async () => {
    useStore.setState({
      pilotReady: { device: "cpu", lerobot: "0.7.1", warmMs: 40, print: "abc" },
      pilotPreview: { traj: {}, cut: { at: 1.2, why: "action 5: below the surface" }, took: 0.2 } as never,
    });
    await act(async () => root.render(<PolicyCard />));
    const cut = [...host.querySelectorAll("p")].find((p) => p.textContent?.includes("The arm would stop 1.2 s"))!;
    const run = button("Hold to run")!;
    expect(run.compareDocumentPosition(cut) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
});

describe("whether a camera moved since training", () => {
  it("lays training's picture over what the camera sees", async () => {
    await shown();
    expect(sent).toEqual([]);
    await act(async () => button("Did a camera move")!.click());
    // for the camera that is there, from the dataset at hand
    expect(sent).toEqual([
      ["pilot_then", { dir: "/p/act", dataset: "/data/pick", key: "observation.images.front", python: "/lerobot/bin/python" }],
    ]);
    const laid = host.querySelector<HTMLImageElement>(".pilot-then")!;
    expect(laid.alt).toBe("what front saw in training");
    expect(laid.style.opacity).toBe("0.5");
    expect(host.querySelectorAll(".rec-view")).toHaveLength(1);
  });

  it("says why there is no picture", async () => {
    then = () => Promise.reject("its dataset \"pick\" has no video of it");
    await shown();
    await act(async () => button("Did a camera move")!.click());
    expect(host.textContent).toContain('front: its dataset "pick" has no video of it');
    expect(host.querySelector(".pilot-then")).toBeNull();
  });

  it("is not offered without the dataset", async () => {
    useStore.setState({ pilotLook: { ...LOOK, dataset: null } });
    await shown();
    expect(host.textContent).toContain("Its cameras");
    expect(button("Did a camera move")).toBeUndefined();
  });
});
