// ============================================================
// update.ts — auto-update surface over the tauri updater plugin.
// The plugin fetches latest.json over HTTPS and verifies the downloaded
// artifact's minisign signature against the pubkey baked into
// tauri.conf.json before installing it. A manifest without this platform
// is a failed check (logged below), never an error shown to the user. This
// module only sequences it: one silent check shortly after launch
// (result logged, so headless runs can prove the loop), then install
// strictly on the user's click. Nothing updates without consent.
// ============================================================
import { check, type Update } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { info, warn } from "@tauri-apps/plugin-log";

export interface UpdateOffer {
  version: string;
  /** release notes body, if the manifest carries one */
  notes: string | null;
}

// Module-scope: the Update object holds the download handle; the offer is
// the render-safe projection of it.
let pending: Update | null = null;

/** One launch-time check. Network/manifest failures are logged, never thrown —
 *  an unreachable update endpoint must not degrade the app. */
export async function checkForUpdate(): Promise<UpdateOffer | null> {
  try {
    const u = await check();
    if (u) {
      pending = u;
      void info(`update check: v${u.version} available (running ${u.currentVersion})`);
      return { version: u.version, notes: u.body ?? null };
    }
    void info("update check: up to date");
    return null;
  } catch (e) {
    // offline, endpoint down, a manifest without this platform, a bad
    // version string: the plugin's own message says which
    void warn(`update check failed: ${String(e)}`);
    return null;
  }
}

/** A whole download may take this long before the plugin gives up (92 MB
 *  AppImage: ~50 KB/s still makes it). Without it a stalled connection
 *  leaves the chip on "updating…" until the app is restarted. */
export const DOWNLOAD_TIMEOUT_MS = 30 * 60_000;

/** Thrown by a `beforeInstall` hook to stop quietly (the user said no). */
export class UpdateCancelled extends Error {
  constructor() {
    super("update cancelled");
  }
}

export interface InstallHooks {
  /** download progress: 0…1, or null when the server sent no length */
  onProgress?: (fraction: number | null) => void;
  /** runs after the verified download, right before the install: the user
   *  may have kept working during a long download, so the session is saved
   *  here, not at click time; throw UpdateCancelled to stop */
  beforeInstall?: () => void | Promise<void>;
}

let inflight: Promise<void> | null = null;

/** Download (progress, timeout), verify (plugin-side signature check),
 *  install, relaunch. One at a time: a second call while one runs gets the
 *  same promise, so a double click never starts two installs. Throws on
 *  failure so the caller can surface it; a failed run can be retried. */
export function installPendingUpdate(hooks: InstallHooks = {}): Promise<void> {
  if (inflight) return inflight;
  const u = pending;
  if (!u) return Promise.reject(new Error("no update pending — check first"));
  const run = async () => {
    void info(`update: downloading v${u.version}`);
    let total = 0;
    let got = 0;
    await u.download(
      (ev) => {
        if (ev.event === "Started") {
          total = ev.data.contentLength ?? 0;
          hooks.onProgress?.(total > 0 ? 0 : null);
        } else if (ev.event === "Progress") {
          got += ev.data.chunkLength;
          hooks.onProgress?.(total > 0 ? Math.min(1, got / total) : null);
        }
      },
      { timeout: DOWNLOAD_TIMEOUT_MS },
    );
    await hooks.beforeInstall?.();
    await u.install();
    void info("update: installed, relaunching");
    await relaunch();
  };
  inflight = run().finally(() => {
    inflight = null;
  });
  return inflight;
}

/** The message the toolbar shows for a failed update: the cases that would
 *  fail the same way on every retry say what to do instead. */
export function updateErrorText(e: unknown, version: string): string {
  const msg = String(e);
  if (/permission denied|EACCES|os error 13|read-only file system|EROFS|os error 30/i.test(msg))
    return (
      `update failed: Caliper Studio can't replace itself where it is (${msg}). ` +
      `Move it to a folder you own, or download v${version} from the release page.`
    );
  return `update failed: ${msg}`;
}

/** test seam */
export function _resetUpdate(u: Update | null = null): void {
  pending = u;
  inflight = null;
}
