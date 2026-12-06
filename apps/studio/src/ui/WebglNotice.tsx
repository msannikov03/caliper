// WebglNotice.tsx — what the viewport shows when the 3D view cannot run:
// either the startup probe found no WebGL2 (src/webgl.ts), or the renderer
// failed anyway once the <Canvas> mounted (CanvasBoundary).
import { Component, type ReactNode } from "react";
import { error as logError } from "@tauri-apps/plugin-log";
import { webglHint } from "../webgl";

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

/** Catches a renderer that fails after the probe passed (context limits,
 *  driver errors), so the rest of the app keeps running. */
export class CanvasBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(err: unknown) {
    void logError(`webgl unavailable: the 3D renderer failed: ${String(err)}`).catch(() => {});
  }
  render() {
    return this.state.failed ? <WebglNotice /> : this.props.children;
  }
}
