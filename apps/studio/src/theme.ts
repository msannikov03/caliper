// ============================================================
// theme.ts — dark / light, chosen by the user or following the OS.
// The resolved theme is <html data-theme>; CSS reads it through the tokens
// (design/tokens.css), and the 3D scene, charts and SVG read it through
// useTheme() + palette(). A UI preference, kept in localStorage — not part
// of the robot session, so a reset session never changes how the app looks.
// ============================================================
import { useSyncExternalStore } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";

export type Theme = "dark" | "light";
export type ThemePref = "system" | Theme;

export const THEME_KEY = "caliper.theme";

/** A stored value we don't recognise (or none) means "follow the system". */
export function parsePref(raw: string | null): ThemePref {
  return raw === "dark" || raw === "light" ? raw : "system";
}

export function resolveTheme(pref: ThemePref, systemLight: boolean): Theme {
  if (pref !== "system") return pref;
  return systemLight ? "light" : "dark";
}

/** The explicit choice the toggle makes: the opposite of what is showing. */
export function toggled(current: Theme): Theme {
  return current === "dark" ? "light" : "dark";
}

const media =
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-color-scheme: light)")
    : null;

function readPref(): ThemePref {
  try {
    return parsePref(localStorage.getItem(THEME_KEY));
  } catch {
    return "system";
  }
}

let pref: ThemePref = readPref();
let theme: Theme = resolveTheme(pref, media?.matches ?? false);
const listeners = new Set<() => void>();

function apply(next: Theme): void {
  const root = document.documentElement;
  // one frame with transitions off, so nothing fades through the switch
  root.setAttribute("data-theme-switching", "");
  root.dataset.theme = next;
  requestAnimationFrame(() =>
    requestAnimationFrame(() => root.removeAttribute("data-theme-switching")),
  );
}

/** The native title bar follows too (macOS: its appearance; Linux: the GTK
 *  dark preference). null hands it back to the OS. Best effort: a browser
 *  preview or a missing permission must not break the switch itself. */
function syncWindow(p: ThemePref): void {
  try {
    void getCurrentWindow()
      .setTheme(p === "system" ? null : p)
      .catch(() => {});
  } catch {
    /* not inside Tauri */
  }
}

function update(): void {
  const next = resolveTheme(pref, media?.matches ?? false);
  if (next !== theme) {
    theme = next;
    apply(theme);
  }
  listeners.forEach((l) => l());
}

media?.addEventListener("change", () => {
  if (pref === "system") update();
});

/** Call once before the first render (main.tsx): no flash of the wrong theme. */
export function initTheme(): void {
  document.documentElement.dataset.theme = theme;
  if (pref !== "system") syncWindow(pref);
}

export function setThemePref(next: ThemePref): void {
  pref = next;
  try {
    if (next === "system") localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, next);
  } catch {
    /* storage full or blocked: the choice still holds for this run */
  }
  syncWindow(next);
  update();
}

export function toggleTheme(): void {
  setThemePref(toggled(theme));
}

export function currentTheme(): Theme {
  return theme;
}

function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

/** The theme on screen now; re-renders the caller when it changes. */
export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, () => theme);
}

export function useThemePref(): ThemePref {
  return useSyncExternalStore(subscribe, () => pref);
}

/** Colours for things CSS can't reach (three.js materials, uPlot canvases,
 *  inline SVG fills). Mirrors design/tokens.css; keep the two in step. */
export interface Palette {
  view: string;
  surface: string;
  text: string;
  text2: string;
  muted: string;
  faint: string;
  border: string;
  accent: string;
  accentText: string;
  good: string;
  caution: string;
  danger: string;
  info: string;
  axes: [string, string, string];
  grid: { cell: string; section: string };
  /** robot body without URDF colours: light paint, dark parts */
  paint: string;
  paintDark: string;
  /** the rod skeleton of a robot without geometry */
  rod: string;
  /** a free prop without its own colour */
  prop: string;
  /** scene lights */
  ambient: number;
  key: number;
  fill: number;
  /** chart series, in order */
  series: string[];
}

const DARK: Palette = {
  view: "#111214",
  surface: "#1d1f23",
  text: "#f1f2f4",
  text2: "#c9cdd3",
  muted: "#8b919a",
  faint: "#60656e",
  border: "rgba(255,255,255,0.10)",
  accent: "#f2a93b",
  accentText: "#f6bd62",
  good: "#4cc38a",
  caution: "#e5c84b",
  danger: "#ff5f6d",
  info: "#5aa2ff",
  axes: ["#ff6b61", "#4cc38a", "#5aa2ff"],
  grid: { cell: "#25282d", section: "#3a3e46" },
  paint: "#d9dce1",
  paintDark: "#2a2d33",
  rod: "#8e939b",
  prop: "#5aa2ff",
  ambient: 0.55,
  key: 1.25,
  fill: 0.45,
  series: ["#f2a93b", "#5aa2ff", "#4cc38a", "#c58af9", "#ff8f6b", "#4fd1c5", "#e9e9a0", "#ff6b9a"],
};

const LIGHT: Palette = {
  view: "#ecebe7",
  surface: "#ffffff",
  text: "#1b1c1f",
  text2: "#3d4249",
  muted: "#6b717a",
  faint: "#a2a6ad",
  border: "rgba(20,22,26,0.12)",
  accent: "#f2a93b",
  accentText: "#9a5b00",
  good: "#1f9d62",
  caution: "#a88a00",
  danger: "#d63446",
  info: "#2f6feb",
  axes: ["#e5484d", "#2e9e5b", "#2f6feb"],
  grid: { cell: "#d9d7d1", section: "#bfbdb6" },
  paint: "#f4f4f2",
  paintDark: "#34373d",
  rod: "#4a4f57",
  prop: "#2f6feb",
  ambient: 0.75,
  key: 1.15,
  fill: 0.5,
  series: ["#d4861a", "#2f6feb", "#1f9d62", "#8a4fd8", "#e0603a", "#1a9c91", "#8f8a1f", "#d6407a"],
};

export function palette(t: Theme): Palette {
  return t === "light" ? LIGHT : DARK;
}

/** palette() for the theme on screen, re-rendering on a switch. */
export function usePalette(): Palette {
  return palette(useTheme());
}
