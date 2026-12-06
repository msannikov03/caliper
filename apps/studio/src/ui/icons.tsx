// ============================================================
// icons.tsx — the app's icons, drawn here as inline SVG (no icon package).
// 24-unit grid, 1.75 stroke, round caps; colour is currentColor.
// ============================================================
import type { ReactNode } from "react";

const PATHS = {
  // modes
  jog: (
    <>
      <path d="M12 13V4.5M12 13l7 4M12 13l-7 4" />
      <circle cx="12" cy="3.6" r="1.6" fill="currentColor" stroke="none" />
      <circle cx="19.8" cy="17.5" r="1.6" fill="currentColor" stroke="none" />
      <circle cx="4.2" cy="17.5" r="1.6" fill="currentColor" stroke="none" />
    </>
  ),
  motion: (
    <>
      <path d="M7 17.5c6 0 3.5-11 10-11" />
      <circle cx="5" cy="17.5" r="2.2" />
      <circle cx="19" cy="6.5" r="2.2" />
    </>
  ),
  simulate: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M10.2 8.6v6.8l5.4-3.4z" fill="currentColor" />
    </>
  ),
  graph: (
    <>
      <rect x="3" y="4" width="7" height="5.5" rx="1.6" />
      <rect x="14" y="14.5" width="7" height="5.5" rx="1.6" />
      <path d="M10 6.75h2.5a2 2 0 0 1 2 2v5.75" />
    </>
  ),
  data: (
    <>
      <ellipse cx="12" cy="5.8" rx="7" ry="2.6" />
      <path d="M5 5.8v12.4c0 1.45 3.13 2.6 7 2.6s7-1.15 7-2.6V5.8" />
      <path d="M5 12c0 1.45 3.13 2.6 7 2.6s7-1.15 7-2.6" />
    </>
  ),
  // theme
  sun: (
    <>
      <circle cx="12" cy="12" r="3.8" />
      <path d="M12 2.8v2M12 19.2v2M2.8 12h2M19.2 12h2M5.5 5.5l1.4 1.4M17.1 17.1l1.4 1.4M5.5 18.5l1.4-1.4M17.1 6.9l1.4-1.4" />
    </>
  ),
  moon: <path d="M19.5 14.6A7.8 7.8 0 1 1 9.4 4.5a6.2 6.2 0 0 0 10.1 10.1z" />,
  // actions
  open: (
    <path d="M3.5 7A1.5 1.5 0 0 1 5 5.5h4.2l2 2H19A1.5 1.5 0 0 1 20.5 9v8.5A1.5 1.5 0 0 1 19 19H5a1.5 1.5 0 0 1-1.5-1.5z" />
  ),
  task: (
    <>
      <rect x="4.5" y="3.5" width="15" height="17" rx="2" />
      <path d="M8.5 9.5l2 2 4-4M8.5 15.5h7" />
    </>
  ),
  reload: (
    <>
      <path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3" />
      <path d="M19.5 4.5v4h-4" />
    </>
  ),
  search: (
    <>
      <circle cx="10.8" cy="10.8" r="6.3" />
      <path d="M15.6 15.6l4.6 4.6" />
    </>
  ),
  minus: <path d="M5.5 12h13" />,
  plus: <path d="M5.5 12h13M12 5.5v13" />,
  home: <path d="M4 10.6 12 4l8 6.6V19a1 1 0 0 1-1 1h-4.6v-5.6H9.6V20H5a1 1 0 0 1-1-1z" />,
  save: (
    <>
      <path d="M5 4.5A1 1 0 0 1 6 3.5h10.2l3.3 3.3V19a1.5 1.5 0 0 1-1.5 1.5H6.5A1.5 1.5 0 0 1 5 19z" />
      <path d="M8.5 3.5V8h6.5V3.5M8.5 20.5v-6h7v6" />
    </>
  ),
  reset: (
    <>
      <path d="M4.5 12a7.5 7.5 0 1 0 2.2-5.3" />
      <path d="M4.5 4.5v4h4" />
    </>
  ),
  stop: <rect x="6.5" y="6.5" width="11" height="11" rx="2" fill="currentColor" stroke="none" />,
  pause: <path d="M9 6v12M15 6v12" strokeWidth="2.4" />,
  play: <path d="M8 5.5v13l10.5-6.5z" fill="currentColor" />,
  record: <circle cx="12" cy="12" r="5.5" fill="currentColor" stroke="none" />,
  grip: (
    <>
      <path d="M6.5 3.5v5.5a5.5 5.5 0 0 0 11 0V3.5" />
      <path d="M12 14.5v6M9.5 3.5v4M14.5 3.5v4" />
    </>
  ),
  trash: (
    <>
      <path d="M4.5 7h15M9.5 7V4.5h5V7" />
      <path d="M6.6 7l.8 12.1a1 1 0 0 0 1 .9h7.2a1 1 0 0 0 1-.9L17.4 7" />
    </>
  ),
  alert: (
    <>
      <path d="M10.3 4.6 3 17.4A2 2 0 0 0 4.7 20.4h14.6a2 2 0 0 0 1.7-3L13.7 4.6a2 2 0 0 0-3.4 0z" />
      <path d="M12 9.5v4.2M12 16.8h.01" />
    </>
  ),
  close: <path d="M6.5 6.5l11 11M17.5 6.5l-11 11" />,
  download: (
    <>
      <path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 20h14" />
    </>
  ),
  chevron: <path d="M6.5 9.5 12 15l5.5-5.5" />,
  check: <path d="M5 12.5l4.5 4.5L19 7.5" />,
  drop: (
    <>
      <path d="M12 3.5v10M8 9.5l4 4 4-4" />
      <path d="M4.5 19.5h15" />
    </>
  ),
  target: (
    <>
      <circle cx="12" cy="12" r="7.5" />
      <circle cx="12" cy="12" r="2.2" fill="currentColor" stroke="none" />
    </>
  ),
  hold: (
    <>
      <circle cx="12" cy="12" r="7.5" />
      <path d="M12 7.5v4.5l3 2" />
    </>
  ),
  box: (
    <>
      <path d="M12 3.2 4.2 7.6v8.8L12 20.8l7.8-4.4V7.6z" />
      <path d="M4.2 7.6 12 12l7.8-4.4M12 12v8.8" />
    </>
  ),
  sphere: (
    <>
      <circle cx="12" cy="12" r="8" />
      <ellipse cx="12" cy="12" rx="8" ry="3" />
    </>
  ),
  plug: (
    <>
      <path d="M9 3.5V8M15 3.5V8M6.5 8h11v3a5.5 5.5 0 0 1-11 0z" />
      <path d="M12 16.5v4" />
    </>
  ),
  collision: (
    <>
      <circle cx="9" cy="12" r="5.2" />
      <circle cx="15" cy="12" r="5.2" />
    </>
  ),
  dataset: (
    <>
      <rect x="3.5" y="4.5" width="17" height="15" rx="2" />
      <path d="M3.5 9.5h17M9 9.5v10" />
    </>
  ),
  fit: <path d="M4 9V5.5A1.5 1.5 0 0 1 5.5 4H9M15 4h3.5A1.5 1.5 0 0 1 20 5.5V9M20 15v3.5a1.5 1.5 0 0 1-1.5 1.5H15M9 20H5.5A1.5 1.5 0 0 1 4 18.5V15" />,
  dot: <circle cx="12" cy="12" r="4" fill="currentColor" stroke="none" />,
} satisfies Record<string, ReactNode>;

export type IconName = keyof typeof PATHS;

export function Icon({
  name,
  size = 16,
  stroke = 1.75,
  className,
  title,
}: {
  name: IconName;
  size?: number;
  stroke?: number;
  className?: string;
  title?: string;
}) {
  return (
    <svg
      className={className ? `icon ${className}` : "icon"}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={stroke}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={title ? undefined : true}
      role={title ? "img" : undefined}
    >
      {title && <title>{title}</title>}
      {PATHS[name]}
    </svg>
  );
}
