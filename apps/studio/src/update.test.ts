import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Update } from "@tauri-apps/plugin-updater";

vi.mock("@tauri-apps/plugin-updater", () => ({ check: vi.fn() }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch: vi.fn(async () => {}) }));
vi.mock("@tauri-apps/plugin-log", () => ({ info: vi.fn(async () => {}), warn: vi.fn(async () => {}) }));

import { relaunch } from "@tauri-apps/plugin-process";
import {
  DOWNLOAD_TIMEOUT_MS,
  UpdateCancelled,
  _resetUpdate,
  installPendingUpdate,
  updateErrorText,
} from "./update";

type Ev = Parameters<NonNullable<Parameters<Update["download"]>[0]>>[0];

/** a fake Update whose download is released by hand */
function fakeUpdate(events: Ev[] = []) {
  const order: string[] = [];
  let release!: () => void;
  let fail!: (e: unknown) => void;
  const download = vi.fn(
    (onEvent?: (e: Ev) => void, opts?: { timeout?: number }) =>
      new Promise<void>((res, rej) => {
        order.push(`download(timeout=${opts?.timeout})`);
        events.forEach((e) => onEvent?.(e));
        release = () => res();
        fail = rej;
      }),
  );
  const install = vi.fn(async () => {
    order.push("install");
  });
  const u = { version: "9.9.9", currentVersion: "0.3.1", download, install } as unknown as Update;
  return { u, download, install, order, release: () => release(), fail: (e: unknown) => fail(e) };
}

beforeEach(() => {
  vi.mocked(relaunch).mockClear();
  _resetUpdate(null);
});

describe("installPendingUpdate", () => {
  it("rejects when nothing is pending", async () => {
    await expect(installPendingUpdate()).rejects.toThrow(/no update pending/);
  });

  it("a second call while one runs joins it instead of starting another", async () => {
    const f = fakeUpdate();
    _resetUpdate(f.u);
    const a = installPendingUpdate();
    const b = installPendingUpdate();
    expect(b).toBe(a);
    f.release();
    await a;
    expect(f.download).toHaveBeenCalledTimes(1);
    expect(f.install).toHaveBeenCalledTimes(1);
    expect(relaunch).toHaveBeenCalledTimes(1);
  });

  it("downloads with a timeout, then runs beforeInstall, then installs", async () => {
    const f = fakeUpdate();
    _resetUpdate(f.u);
    const p = installPendingUpdate({ beforeInstall: () => void f.order.push("beforeInstall") });
    f.release();
    await p;
    expect(f.order).toEqual([`download(timeout=${DOWNLOAD_TIMEOUT_MS})`, "beforeInstall", "install"]);
  });

  it("reports progress as a fraction, or null without a content length", async () => {
    const seen: (number | null)[] = [];
    const f = fakeUpdate([
      { event: "Started", data: { contentLength: 200 } },
      { event: "Progress", data: { chunkLength: 50 } },
      { event: "Progress", data: { chunkLength: 150 } },
      { event: "Finished" },
    ]);
    _resetUpdate(f.u);
    const p = installPendingUpdate({ onProgress: (x) => seen.push(x) });
    f.release();
    await p;
    expect(seen).toEqual([0, 0.25, 1]);

    const unknown: (number | null)[] = [];
    const g = fakeUpdate([
      { event: "Started", data: {} },
      { event: "Progress", data: { chunkLength: 10 } },
    ]);
    _resetUpdate(g.u);
    const q = installPendingUpdate({ onProgress: (x) => unknown.push(x) });
    g.release();
    await q;
    expect(unknown).toEqual([null, null]);
  });

  it("a cancel in beforeInstall stops before installing", async () => {
    const f = fakeUpdate();
    _resetUpdate(f.u);
    const p = installPendingUpdate({
      beforeInstall: () => {
        throw new UpdateCancelled();
      },
    });
    f.release();
    await expect(p).rejects.toBeInstanceOf(UpdateCancelled);
    expect(f.install).not.toHaveBeenCalled();
    expect(relaunch).not.toHaveBeenCalled();
  });

  it("a failed run can be retried", async () => {
    const f = fakeUpdate();
    _resetUpdate(f.u);
    const p = installPendingUpdate();
    f.fail(new Error("connection reset"));
    await expect(p).rejects.toThrow(/connection reset/);
    const again = installPendingUpdate();
    expect(again).not.toBe(p);
    f.release();
    await again;
    expect(f.download).toHaveBeenCalledTimes(2);
    expect(f.install).toHaveBeenCalledTimes(1);
  });
});

describe("updateErrorText", () => {
  it("says what to do when the app can't replace itself", () => {
    for (const m of ["Permission denied (os error 13)", "Read-only file system (os error 30)"]) {
      const t = updateErrorText(new Error(m), "0.4.0");
      expect(t).toMatch(/can't replace itself/);
      expect(t).toMatch(/download v0\.4\.0 from the release page/);
    }
  });

  it("passes other errors through", () => {
    expect(updateErrorText(new Error("signature mismatch"), "0.4.0")).toBe("update failed: Error: signature mismatch");
  });
});
