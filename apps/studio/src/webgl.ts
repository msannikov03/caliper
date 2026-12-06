// webgl.ts — can this webview start WebGL at all? Probed once at startup.
// When it cannot, the 3D view would otherwise just be missing, silently (seen
// on Linux without libGLESv2: the WebKitGTK web process logs
// "Couldn't open libGLESv2.so.2" and the canvas stays empty). The app then shows
// a notice instead of the canvas, and the log says why.

export type WebglProbe = { ok: true; renderer: string } | { ok: false; reason: string };

/** Try a throwaway WebGL2 context; report the renderer or why not. WebGL2
 *  only: three.js (r163+) refuses WebGL 1, so a WebGL 1-only system cannot
 *  draw the scene either. */
export function probeWebgl(doc: Document = document): WebglProbe {
  try {
    const c = doc.createElement("canvas");
    const gl = c.getContext("webgl2") as WebGL2RenderingContext | null;
    if (!gl)
      return {
        ok: false,
        reason: "no WebGL2 context (getContext returned null)",
      };
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = String(gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    gl.getExtension("WEBGL_lose_context")?.loseContext(); // free it now
    return { ok: true, renderer };
  } catch (e) {
    return { ok: false, reason: `WebGL probe threw: ${String(e)}` };
  }
}

/** The fix to suggest for this platform (the user-facing notice). */
export function webglHint(userAgent: string): string {
  return /Linux/.test(userAgent) && !/Android/.test(userAgent)
    ? "On Linux, install the OpenGL ES and Mesa libraries (Debian/Ubuntu: " +
        "sudo apt install libgles2 libegl1 libgl1-mesa-dri) and restart Caliper Studio."
    : "Update the graphics driver and restart Caliper Studio.";
}
