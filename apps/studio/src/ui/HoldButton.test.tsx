import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: async () => null }));

import { HoldButton } from "./HoldButton";

let host: HTMLDivElement;
let root: Root;
const holds = new Set<number>();
/** Whether the arm says the hold is still on. */
let on = true;
beforeEach(async () => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  holds.clear();
  on = true;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  const press = async (h: number) => (holds.add(h), on);
  await act(async () => root.render(<HoldButton press={press} label="run" className="btn">run</HoldButton>));
  host.querySelector("button")!.focus();
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});
const key = (type: "keydown" | "keyup", k: string, repeat = false) =>
  act(async () => void host.querySelector("button")!.dispatchEvent(new KeyboardEvent(type, { key: k, repeat, bubbles: true, cancelable: true })));

describe("a button held by a key", () => {
  // WebKitGTK calls the next press of a key that is still held a fresh one, once another
  // key is let go of: F, say, which gave the arm to the leader.
  it("begins no other hold when another key is let go of meanwhile", async () => {
    await key("keydown", " ");
    expect(holds.size).toBe(1);
    // the hold ends at the arm: someone took over
    on = false;
    await key("keydown", "f");
    await new Promise((r) => setTimeout(r, 150));
    await key("keyup", "f");
    on = true;
    await key("keydown", " ");
    await key("keydown", " ", true);
    expect(holds.size).toBe(1);
    // let go of, and pressed again: that is one
    await key("keyup", " ");
    await key("keydown", " ");
    expect(holds.size).toBe(2);
    await key("keyup", " ");
  });

  it("a press after a release that never came here is one", async () => {
    await key("keydown", " ");
    on = false;
    await new Promise((r) => setTimeout(r, 150));
    on = true;
    await key("keydown", " ");
    expect(holds.size).toBe(2);
    await key("keyup", " ");
  });
});
