import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cartSpeed, cartTicker, moved, CART_TICK_MS } from "./cartJog";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const EYE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.2, -0.1, 0.3, 1];

describe("cartJog", () => {
  it("moves a pose along one base axis, the orientation kept", () => {
    const m = moved(EYE, 2, 0.05);
    expect(m.slice(12, 15)).toEqual([0.2, -0.1, 0.35]);
    expect(m.slice(0, 12)).toEqual(EYE.slice(0, 12));
    expect(EYE[14]).toBe(0.3); // not changed in place
    expect(moved(EYE, 0, -0.1)[12]).toBeCloseTo(0.1, 12);
  });

  it("30°/s is 50 mm/s, in proportion", () => {
    expect(cartSpeed(30)).toBeCloseTo(0.05, 12);
    expect(cartSpeed(90)).toBeCloseTo(0.15, 12);
  });

  it("each tick asks the press pose moved by speed × time held; stop ends it", async () => {
    const to = vi.fn();
    const t = cartTicker(EYE, 1, -1, 0.05, to);
    expect(to).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(CART_TICK_MS * 4);
    expect(to).toHaveBeenCalledTimes(4);
    // 4 ticks of 50 ms at 50 mm/s, down y
    expect(to.mock.calls[3][0][13]).toBeCloseTo(-0.1 - 0.01, 12);
    expect(to.mock.calls[0][0][13]).toBeCloseTo(-0.1 - 0.0025, 12);
    t.stop();
    t.stop();
    await vi.advanceTimersByTimeAsync(CART_TICK_MS * 4);
    expect(to).toHaveBeenCalledTimes(4);
  });
});
