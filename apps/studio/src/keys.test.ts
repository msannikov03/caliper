import { describe, expect, it } from "vitest";
import { IS_MAC, MOD, kbd } from "./keys";

describe("shortcut labels", () => {
  it("use ⌘ on macOS and Ctrl+ elsewhere", () => {
    expect(MOD).toBe(IS_MAC ? "⌘" : "Ctrl+");
    expect(kbd("K")).toBe(IS_MAC ? "⌘K" : "Ctrl+K");
  });
});
