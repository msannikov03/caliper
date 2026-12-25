import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: async () => null }));

import { HoldButton, LATE_KEYS_MS } from "./HoldButton";
import { useStore } from "../store";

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
/** A key event that was `late` ms on its way here. */
const key = (type: "keydown" | "keyup", k: string, repeat = false, late = 0) =>
  act(async () => {
    const e = new KeyboardEvent(type, { key: k, repeat, bubbles: true, cancelable: true });
    Object.defineProperty(e, "timeStamp", { value: performance.now() - late });
    host.querySelector("button")!.dispatchEvent(e);
  });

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

  // A held key repeats, and a page that draws slowly takes the repeats one by one: the
  // release waits behind them. A policy ran on for 7 s after Space was let go of.
  describe("whose events come late", () => {
    const released: number[] = [];
    const before = useStore.getState().hwJogRelease;
    beforeEach(() => {
      released.length = 0;
      useStore.setState({ hwJogRelease: (h: number) => void released.push(h) });
    });
    afterEach(() => useStore.setState({ hwJogRelease: before }));

    it("ends, and none of the line begins another", async () => {
      await key("keydown", " ");
      await key("keydown", " ", true, LATE_KEYS_MS - 100);
      expect(released).toHaveLength(0);
      await key("keydown", " ", true, LATE_KEYS_MS + 50);
      expect(released).toHaveLength(1);
      for (let k = 1; k < 5; k++) await key("keydown", " ", true, LATE_KEYS_MS + 100 * k);
      await key("keyup", " ", false, 900);
      expect(holds.size).toBe(1);
      expect(released).toHaveLength(1);
      // a new press is a new hold
      await key("keydown", " ");
      expect(holds.size).toBe(2);
      await key("keyup", " ");
    });

    it("ends on another key's line too", async () => {
      await key("keydown", " ");
      await key("keydown", "x", true, LATE_KEYS_MS + 50);
      expect(released).toHaveLength(1);
      await key("keyup", " ");
    });

    it("goes on where the clocks merely differ, or the press itself was slow", async () => {
      await key("keydown", " ", false, 5000);
      for (let k = 0; k < 5; k++) await key("keydown", " ", true, 5000 + 20 * k);
      expect(released).toHaveLength(0);
      await key("keyup", " ", false, 5000);
      expect(released).toHaveLength(1);
    });
  });
});
