import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Series, Try } from "../trials/trials";

vi.mock("@tauri-apps/api/core", () => ({ invoke: async () => null }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: vi.fn() }));

import { useStore } from "../store";
import { TrialsCard } from "./TrialsCard";

const tried = (verdict: Try["verdict"]): Try => ({
  at: "2026-12-24T21:00:00.000Z",
  seconds: 4.2,
  end: "done",
  verdict,
  with: { plan: "pick", print: "aa", speeds: [30] },
});
const slow: Series = { id: "a", name: "slow", tries: [...Array(6).fill(tried("worked")), tried("failed"), tried(null)] };
const fast: Series = { id: "b", name: "fast", tries: Array(8).fill(tried("failed")) };

let host: HTMLDivElement;
let root: Root;
const was = useStore.getState();
beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  useStore.setState({
    mode: "motion",
    hw: { sessionId: 1, link: "arm", estopped: false, jog: { latched: null, run: null } } as never,
    trials: [slow, fast],
    trialsShown: "a",
    trialsOn: true,
    trialsError: null,
  });
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  useStore.setState(was, true);
});
const render = () => act(() => root.render(<TrialsCard />));
const button = (text: string) =>
  [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent?.includes(text))!;
const press = (key: string) => act(() => void window.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })));
const verdicts = () => useStore.getState().trials![0].tries.map((t) => t.verdict);

describe("the Trials card", () => {
  it("is there in Motion with an arm", () => {
    render();
    expect(host.textContent).toContain("Trials");
    act(() => useStore.setState({ mode: "jog" }));
    expect(host.textContent).toBe("");
  });

  it("asks about the newest try, by button or key, and says what the tries can tell", () => {
    render();
    expect(host.querySelector(".trials-card")!.hasAttribute("data-asks")).toBe(true);
    expect(host.textContent).toContain("6 of 7 worked: 86 %");
    expect(host.textContent).toContain("1 not judged");
    press("n");
    expect(verdicts()[7]).toBe("failed");
    expect(host.querySelector(".trials-card")!.hasAttribute("data-asks")).toBe(false);
    expect(host.textContent).toContain("6 of 8 worked: 75 %");
    // nothing is asked: the key changes nothing; the button does
    press("y");
    expect(verdicts()[7]).toBe("failed");
    act(() => button("Worked").click());
    expect(verdicts()[7]).toBe("worked");
  });

  it("leaves the keys to a dialog", () => {
    render();
    const dialog = document.createElement("div");
    dialog.setAttribute("role", "dialog");
    document.body.append(dialog);
    press("y");
    expect(verdicts()[7]).toBeNull();
    dialog.remove();
    press("y");
    expect(verdicts()[7]).toBe("worked");
  });

  it("shows the new try, whichever was picked", () => {
    render();
    act(() => host.querySelectorAll<HTMLButtonElement>(".trials-try")[2].click());
    act(() => useStore.setState({ trials: [{ ...slow, tries: [...slow.tries, tried(null)] }, fast] }));
    expect(host.textContent).toContain("try 9: not said yet");
  });

  it("lets an earlier try be judged again", () => {
    render();
    act(() => host.querySelectorAll<HTMLButtonElement>(".trials-try")[2].click());
    expect(host.textContent).toContain("try 3: worked, done, 4.2 s");
    // (the keys mean the newest: not while another is shown)
    press("n");
    expect([verdicts()[2], verdicts()[7]]).toEqual(["worked", null]);
    act(() => button("Leave out").click());
    expect(verdicts()[2]).toBe("void");
    expect(host.textContent).toContain("1 left out");
  });

  it("compares with another series", () => {
    render();
    const select = host.querySelector<HTMLSelectElement>("select[aria-label='compare with']")!;
    act(() => {
      select.value = "b";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(host.textContent).toContain("86 % here, 0 % there: hardly chance");
  });

  it("counts into a new series under a name", () => {
    act(() => useStore.setState({ trialsOn: false }));
    render();
    act(() => host.querySelector<HTMLButtonElement>("[aria-expanded]")!.click());
    expect(button("Count").disabled).toBe(true);
    const input = host.querySelector("input")!;
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "new one");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    act(() => button("Count").click());
    const s = useStore.getState();
    expect([s.trialsOn, s.trials!.length, s.trials![2].name]).toEqual([true, 3, "new one"]);
    expect(host.textContent).toContain("no try yet");
    // a run of the arm's, through the store
    const run = { id: 9, t: 0.1, duration: 2, running: true, peak: 1 };
    act(() => useStore.setState({ hw: { ...s.hw!, jog: { latched: null, run } } as never }));
    expect(useStore.getState().trials![2].tries).toHaveLength(1);
  });
});
