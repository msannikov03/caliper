// keys.ts — shortcut labels for the current platform. The keymap itself
// accepts both ⌘ and Ctrl (App.tsx, GraphEditor.tsx); only the LABELS differ:
// "⌘K" on macOS, "Ctrl+K" on Linux.

/** True in the macOS webview (WKWebView reports a Mac platform). */
export const IS_MAC: boolean =
  typeof navigator !== "undefined" &&
  /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "");

/** Modifier prefix for shortcut labels: "⌘" on macOS, "Ctrl+" elsewhere. */
export const MOD: string = IS_MAC ? "⌘" : "Ctrl+";

/** The key of a one-key shortcut (lower case), or null: not while typing, not
 *  with a modifier, not a held key's repeats, not one somebody else took. A
 *  slider or a checkbox is not typed in. */
export function plainKey(e: {
  key: string;
  repeat: boolean;
  metaKey: boolean;
  ctrlKey: boolean;
  altKey: boolean;
  defaultPrevented: boolean;
  isComposing: boolean;
  target: unknown;
}): string | null {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return null;
  if (e.defaultPrevented || e.isComposing) return null;
  const at = e.target as Partial<Element> | null;
  if (at?.closest?.("input:not([type=range], [type=checkbox]), textarea, select, [contenteditable]")) return null;
  return e.key.toLowerCase();
}

/** The palette or the tour is in front: a key means nothing behind it. */
export const behindDialog = (): boolean =>
  document.querySelector(".cmdk-backdrop, [role=dialog]") !== null;

/** A shortcut label, e.g. kbd("K") → "⌘K" on macOS, "Ctrl+K" on Linux. */
export const kbd = (key: string): string => `${MOD}${key}`;
