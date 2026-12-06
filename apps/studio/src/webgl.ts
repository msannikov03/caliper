// webgl.ts — can this webview start WebGL at all? Decided once at startup;
// when it cannot, the app shows a notice instead of the canvas and logs why.
// Two layers: on Linux the Rust side first checks that libGLESv2 loads (without
// it, WebKitGTK's web process aborts as soon as a page asks for a WebGL
// context: a blank, dead window that no script can catch); then a throwaway
// WebGL2 context is tried here.
//
// The renderer string is whatever WebKit reports; WebKit masks it ("Apple GPU"
// on every platform), so it proves a context exists, nothing more.

export type WebglProbe = { ok: true; renderer: string } | { ok: false; reason: string };

/** Try a throwaway WebGL2 context; report the renderer or why not. WebGL2
 *  only: three.js (r163+) refuses WebGL 1, so a WebGL 1-only system cannot
 *  draw the scene either. */
export function probeWebgl(
  doc: Document = document,
  glMissing: unknown = (globalThis as { __CALIPER_GL_MISSING__?: unknown }).__CALIPER_GL_MISSING__,
): WebglProbe {
  // Set by the Rust side (lib.rs, gl_init_script) when the system's OpenGL ES
  // library cannot be loaded. Asking WebKitGTK for a context then would abort
  // its web process (a blank window that no script can catch), so don't.
  if (typeof glMissing === "string" && glMissing) {
    return { ok: false, reason: `${glMissing} cannot be loaded` };
  }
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

/** Is this error the GPU/WebGL layer failing (show the "3D view unavailable"
 *  notice), or a bug somewhere in the scene (show the error itself)? three.js
 *  reports a failed context as "Error creating WebGL context." */
export function isWebglError(err: unknown): boolean {
  return /webgl/i.test(String(err));
}
