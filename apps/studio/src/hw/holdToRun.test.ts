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

  // two presses of one hold out at once could land in either order, and the
  // older (an older target) last: one is out at a time, and a press that fell
  // due meanwhile goes as soon as it is answered
  it("never has two presses of a hold out at once", async () => {
    const answers: Array<(on: boolean) => void> = [];
    const press = vi.fn((_h: number) => new Promise<boolean>((r) => answers.push(r)));
    const h = holdToRun(press, () => {}, 100);
    h.start();
    await vi.advanceTimersByTimeAsync(250);
    expect(press).toHaveBeenCalledTimes(1);
    answers[0](true);
    await settle();
    expect(press).toHaveBeenCalledTimes(2);
    // answered before the next is due: it waits for its time
    answers[1](true);
    await settle();
    expect(press).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(100);
    expect(press).toHaveBeenCalledTimes(3);
    h.stop();
  });

  // a press that throws instead of answering is a refusal: the hold ends,
  // nothing is left waiting on it
  it("a press that throws ends the hold", async () => {
    let n = 0;
    const press = vi.fn((_h: number): Promise<boolean> => {
      n += 1;
      if (n === 2) throw new Error("no session");
      return Promise.resolve(true);
    });
    const release = vi.fn();
    const h = holdToRun(press, release, 100);
    h.start();
    await vi.advanceTimersByTimeAsync(100);
    expect(h.holding).toBe(false);
    expect(release).toHaveBeenCalledTimes(1);
    const again = holdToRun(press, release, 100);
    again.start();
    await vi.advanceTimersByTimeAsync(250);
    expect(press).toHaveBeenCalledTimes(5);
    again.stop();
  });

  it("a new hold does not wait on an earlier hold's press", async () => {
    const press = vi
      .fn<(h: number) => Promise<boolean>>()
      .mockImplementationOnce(() => new Promise(() => {}))
      .mockImplementation(async () => true);
    const h = holdToRun(press, () => {}, 100);
    h.start();
    h.stop();
    h.start();
    expect(press).toHaveBeenCalledTimes(2);
    h.stop();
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
