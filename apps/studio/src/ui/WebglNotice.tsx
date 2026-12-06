// WebglNotice.tsx — what the viewport shows when the 3D view cannot run:
// either the startup probe found no WebGL2 (src/webgl.ts), or the renderer
// failed anyway once the <Canvas> mounted (CanvasBoundary, App's gl factory).
// A scene bug that is not a WebGL failure gets its own message (ViewCrashed):
// telling the user to install GL libraries would send them the wrong way.
import { Component, type ReactNode } from "react";
import { error as logError } from "@tauri-apps/plugin-log";
import { isWebglError, webglHint } from "../webgl";

export function WebglNotice() {
  return (
    <div className="webgl-missing" role="alert">
      <div className="eyebrow">3D view unavailable</div>
      <p>This system could not start WebGL2, so the robot cannot be drawn.</p>
      <p>{webglHint(navigator.userAgent)}</p>
      <p className="faint">Joints, poses, planning, graphs and datasets still work.</p>
    </div>
  );
}

function ViewCrashed({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className="webgl-missing" role="alert">
      <div className="eyebrow">3D view crashed</div>
      <p className="mono">{message}</p>
      <p className="faint">Joints, poses, planning, graphs and datasets still work.</p>
      <button className="btn ghost" onClick={onRetry}>
        Redraw the 3D view
      </button>
    </div>
  );
}

/** Catches the 3D view failing after the probe passed, so the rest of the app
 *  keeps running: a WebGL failure (context limits, driver errors) shows the
 *  WebGL notice; any other error shows itself, with a way to redraw. */
export class CanvasBoundary extends Component<{ children: ReactNode }, { error: unknown }> {
  state = { error: null as unknown };
  static getDerivedStateFromError(error: unknown) {
    return { error: error ?? "unknown error" };
  }
  componentDidCatch(err: unknown) {
    const msg = isWebglError(err)
      ? `webgl unavailable: the 3D renderer failed: ${String(err)}`
      : `3D view crashed: ${String(err)}`;
    void logError(msg).catch(() => {});
  }
  render() {
    const { error } = this.state;
    if (error === null) return this.props.children;
    return isWebglError(error) ? (
      <WebglNotice />
    ) : (
      <ViewCrashed message={String(error)} onRetry={() => this.setState({ error: null })} />
    );
  }
}
