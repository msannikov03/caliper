import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { holdToRun } from "./holdToRun";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

/** let the presses' answers land */
const settle = () => vi.advanceTimersByTimeAsync(0);

describe("holdToRun", () => {
  it("presses at once, then every period, and releases once", async () => {
    const press = vi.fn(async (_h: number) => true);
    const release = vi.fn();
    const h = holdToRun(press, release, 100);
    h.start();
    expect(press).toHaveBeenCalledTimes(1);
    expect(h.holding).toBe(true);
    await vi.advanceTimersByTimeAsync(350);
    expect(press).toHaveBeenCalledTimes(4);
    const id = press.mock.calls[0][0];
    expect(press.mock.calls.every(([x]) => x === id)).toBe(true);
    h.stop();
    h.stop();
    expect(release).toHaveBeenCalledTimes(1);
    expect(release).toHaveBeenCalledWith(id);
    expect(h.holding).toBe(false);
    await vi.advanceTimersByTimeAsync(500);
    expect(press).toHaveBeenCalledTimes(4);
  });

  it("gives each hold a new, higher id; a second start while holding is nothing", async () => {
    const press = vi.fn(async (_h: number) => true);
    const h = holdToRun(press, () => {}, 100);
    const other = holdToRun(press, () => {}, 100);
    h.start();
    h.start();
    expect(press).toHaveBeenCalledTimes(1);
    const first = press.mock.calls[0][0];
    h.stop();
    other.start();
    const second = press.mock.calls[1][0];
    other.stop();
    h.start();
    const third = press.mock.calls[2][0];
    expect(second).toBeGreaterThan(first);
    expect(third).toBeGreaterThan(second);
    h.stop();
  });

  it("ends the hold when a press is answered false or refused", async () => {
    for (const answer of [async () => false, async () => Promise.reject(new Error("latched"))]) {
      const press = vi.fn(answer);
      const release = vi.fn();
      const h = holdToRun(press, release, 100);
      h.start();
      await settle();
      expect(h.holding).toBe(false);
      expect(release).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(500);
      expect(press).toHaveBeenCalledTimes(1);
    }
  });

  it("a late answer for an earlier hold leaves the new hold alone", async () => {
    let answerFirst: (on: boolean) => void = () => {};
    const press = vi
      .fn<(h: number) => Promise<boolean>>()
      .mockImplementationOnce(() => new Promise((r) => (answerFirst = r)))
      .mockImplementation(async () => true);
    const release = vi.fn();
    const h = holdToRun(press, release, 100);
    h.start();
    h.stop();
    h.start();
    answerFirst(false);
    await settle();
    expect(h.holding).toBe(true);
    expect(release).toHaveBeenCalledTimes(1);
    h.stop();
  });
});
