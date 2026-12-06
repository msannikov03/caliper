import { describe, expect, it } from "vitest";
import { isWebglError, probeWebgl, webglHint } from "./webgl";

function fakeDoc(getContext: (kind: string) => unknown): Document {
  return { createElement: () => ({ getContext }) } as unknown as Document;
}

describe("probeWebgl", () => {
  it("reports no context when both webgl2 and webgl return null", () => {
    const p = probeWebgl(fakeDoc(() => null));
    expect(p.ok).toBe(false);
  });

  it("reports the unmasked renderer and frees the probe context", () => {
    let lost = false;
    const gl = {
      RENDERER: 1,
      getExtension: (n: string) =>
        n === "WEBGL_debug_renderer_info"
          ? { UNMASKED_RENDERER_WEBGL: 2 }
          : n === "WEBGL_lose_context"
            ? { loseContext: () => (lost = true) }
            : null,
      getParameter: (k: number) => (k === 2 ? "llvmpipe (LLVM 15.0.7, 256 bits)" : "WebKit WebGL"),
    };
    const p = probeWebgl(fakeDoc((kind) => (kind === "webgl2" ? gl : null)));
    expect(p).toEqual({
      ok: true,
      renderer: "llvmpipe (LLVM 15.0.7, 256 bits)",
    });
    expect(lost).toBe(true);
  });

  it("treats WebGL 1 only as unavailable (three.js needs WebGL2) and survives a throwing getContext", () => {
    const gl1 = {
      RENDERER: 1,
      getExtension: () => null,
      getParameter: () => "WebKit WebGL",
    };
    expect(probeWebgl(fakeDoc((k) => (k === "webgl" ? gl1 : null))).ok).toBe(false);
    const p = probeWebgl(
      fakeDoc(() => {
        throw new Error("boom");
      }),
    );
    expect(p.ok).toBe(false);
  });
});

describe("probeWebgl with the system flag", () => {
  it("never asks for a context when the Rust side found no OpenGL ES", () => {
    let asked = false;
    const doc = fakeDoc(() => {
      asked = true;
      return null;
    });
    expect(probeWebgl(doc, "libGLESv2.so.2")).toEqual({
      ok: false,
      reason: "libGLESv2.so.2 cannot be loaded",
    });
    expect(asked).toBe(false);
  });
});

describe("webglHint", () => {
  it("names the Linux packages on Linux only", () => {
    expect(webglHint("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15")).toMatch(/libgles2/);
    expect(webglHint("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)")).not.toMatch(/libgles2/);
  });
});

describe("isWebglError", () => {
  it("is true for three.js context failures, false for scene bugs", () => {
    expect(isWebglError(new Error("Error creating WebGL context."))).toBe(true);
    expect(isWebglError("THREE.WebGLRenderer: A WebGL context could not be created")).toBe(true);
    expect(
      isWebglError(new TypeError("Cannot read properties of undefined (reading 'frames')")),
    ).toBe(false);
  });
});
