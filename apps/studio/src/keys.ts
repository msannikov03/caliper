// keys.ts — shortcut labels for the current platform. The keymap itself
// accepts both ⌘ and Ctrl (App.tsx, GraphEditor.tsx); only the LABELS differ:
// "⌘K" on macOS, "Ctrl+K" on Linux.

/** True in the macOS webview (WKWebView reports a Mac platform). */
export const IS_MAC: boolean =
  typeof navigator !== "undefined" &&
  /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "");

/** Modifier prefix for shortcut labels: "⌘" on macOS, "Ctrl+" elsewhere. */
export const MOD: string = IS_MAC ? "⌘" : "Ctrl+";

/** A shortcut label, e.g. kbd("K") → "⌘K" on macOS, "Ctrl+K" on Linux. */
export const kbd = (key: string): string => `${MOD}${key}`;
