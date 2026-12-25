// ============================================================
// DataMode.tsx — the "Data" Studio mode: a LeRobotDataset browser
// and offline episode editor. Left: dataset panel (open/refresh,
// info header, episode table). Right: episode detail (per-channel
// uPlot series, tag chips, delete/split/merge edit bar with an
// INLINE confirm — never a browser dialog).
//
// Deliberately robot-independent: everything here talks to the
// dataset_* backend commands and touches none of the robot state,
// so Data mode is reachable with no URDF loaded. All pure logic
// lives in ./episodes.ts (vitest-covered); this file renders.
// ============================================================

import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { replayingEpisode, useStore } from "../store";
import type { DatasetEpisodeSeries, DatasetSummary } from "../store";
import {
  dataReportView,
  findingEpisode,
  findingLocation,
  findingRefs,
  sevClass,
  sevLabel,
} from "../doctor/doctor";
import { EpisodeChart } from "./EpisodeChart";
import { openVerdictDialog, VerdictPanel } from "../verdicts/VerdictPanel";
import {
  addTag,
  alignChannel,
  clampSplitFrame,
  clipFrame,
  cursorIndex,
  decodeThumbs,
  dimLabels,
  fmtDuration,
  mergePartner,
  removeTag,
  replayBlockedReason,
  rowView,
  seriesColor,
  THUMB_COUNT,
  thumbFrameIndices,
} from "./episodes";
import { Icon } from "../ui/icons";
import "./data.css";

/** Native FOLDER picker → open the dataset + switch to Data mode. Module-scope
 *  (mirrors Toolbar.openUrdf) so the ⌘K palette shares this one implementation. */
export async function openDatasetDialog(): Promise<void> {
  const picked = await open({ multiple: false, directory: true, title: "Open dataset folder" });
  if (typeof picked !== "string") return; // dialog cancelled
  const st = useStore.getState();
  if (st.mode !== "data") st.setMode("data");
  await useStore.getState().openDataset(picked);
}

/** Dataset-doctor findings panel: severity-chipped rows with machine refs;
 *  a row carrying a valid episode ref jumps the table selection to it. The
 *  jump/ref/summary logic is pure (doctor.ts, vitest-covered). */
function DataDoctorPanel({ ds }: { ds: DatasetSummary }) {
  const dd = useStore((s) => s.dataDoctor);
  const clear = useStore((s) => s.clearDataDoctor);
  const selectEpisode = useStore((s) => s.selectDatasetEpisode);
  const viewFrame = useStore((s) => s.viewFindingFrame);
  if (!dd) return null;
  const { findings, watch, summary } = dataReportView(dd);

  return (
    <div className="data-doctor">
      <div className="dd-head">
        <span className="eyebrow strong">Doctor</span>
        <span className="dd-sum">{summary}</span>
        <button className="dd-close" aria-label="dismiss doctor report" onClick={clear}>
          ×
        </button>
      </div>
      <div className="dd-list">
        {watch.length > 0 && (
          <div className="dd-watch">
            <div className="dd-watch-head">
              Watch {watch.length === 1 ? "this take" : `these ${watch.length} takes`} first
            </div>
            {watch.map((w) => (
              <button
                className={`dd-watch-row${w.motionless ? " bad" : ""}`}
                key={w.episode}
                disabled={w.episode < 0 || w.episode >= ds.episodes.length}
                onClick={() => void selectEpisode(w.episode)}
              >
                <span className="dd-watch-ep">
                  ep {ds.episodes[w.episode]?.number ?? "?"}
                </span>
                <span className="dd-msg">{w.reasons.join("; ")}</span>
              </button>
            ))}
          </div>
        )}
        {findings.length === 0 && watch.length === 0 && (
          <div className="data-empty">
            No problems found — {dd.totalEpisodes} episodes / {dd.totalFrames} frames look
            healthy for training.
          </div>
        )}
        {findings.map((f, i) => {
          const jump = findingEpisode(f, ds.episodes.length);
          const at = findingLocation(f, ds.episodes);
          return (
            <div className="dd-item" key={`${f.code}-${i}`}>
              <button
                className={`dd-row${jump !== null ? " jump" : ""}`}
                disabled={jump === null}
                title={f.fixHint}
                onClick={() => jump !== null && void selectEpisode(jump)}
              >
                <span className={`sev-chip ${sevClass(f.severity)}`}>{sevLabel(f.severity)}</span>
                <span className="dd-code">{f.code}</span>
                <span className="dd-msg">{f.message}</span>
                <span className="dd-refs">
                  {findingRefs(f).map((r) => (
                    <span className="dd-ref" key={r}>
                      {r}
                    </span>
                  ))}
                </span>
              </button>
              {/* only findings that KNOW an instant offer to show it — the
                  rest are whole-dataset statistics with nowhere to point */}
              {at && (
                <button
                  className="dd-view"
                  title={`pose the robot at episode ${at.episode} frame ${at.frame}`}
                  onClick={() => void viewFrame(at.episode, at.frame)}
                >
                  → view
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function DatasetInfo({ ds }: { ds: DatasetSummary }) {
  const rows: [string, string][] = [
    ["Robot", ds.robotType ?? "—"],
    ["FPS", String(ds.fps)],
    ["Version", ds.codebaseVersion],
    ["Episodes", String(ds.totalEpisodes)],
    ["Frames", String(ds.totalFrames)],
    ["Tasks", String(ds.totalTasks)],
  ];
  return (
    <div className="data-info">
      {rows.map(([k, v]) => (
        <div className="di-metric" key={k}>
          <span className="di-key">{k}</span>
          <span className="di-val">{v}</span>
        </div>
      ))}
      <div className="di-path" title={ds.path}>
        <bdi dir="ltr">{ds.path}</bdi>
      </div>
    </div>
  );
}

function EpisodeTable({
  ds,
  sel,
  onSelect,
}: {
  ds: DatasetSummary;
  sel: number | null;
  onSelect: (i: number) => void;
}) {
  return (
    <div className="data-table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Frames</th>
            <th>Length</th>
            <th>Tasks</th>
            <th>Tags</th>
          </tr>
        </thead>
        <tbody>
          {ds.episodes.map((r) => {
            const v = rowView(r);
            return (
              <tr
                key={r.index}
                className={sel === r.index ? "sel" : ""}
                onClick={() => onSelect(r.index)}
              >
                <td className="num">{v.number}</td>
                <td className="num">{v.length}</td>
                <td className="num">{v.duration}</td>
                <td className="tasks" title={v.tasks}>
                  {v.tasks || "—"}
                </td>
                <td className="tags">
                  {v.tags.map((t) => (
                    <span className="tag-chip sm" key={t}>
                      {t}
                    </span>
                  ))}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Camera thumbnail strip for the selected episode: `THUMB_COUNT` evenly
 *  spaced frames fetched as one binary payload (`dataset_episode_thumbs`),
 *  decoded to object URLs that are ALWAYS revoked when the strip re-fetches
 *  or unmounts (episode/camera switch — no Blob-URL leaks). Clicking a thumb
 *  seeks the split cursor (the dashed line on every channel plot) to that
 *  frame. Rendered only when the dataset declares image features. */
function ThumbStrip({
  ds,
  sel,
  onSeek,
}: {
  ds: DatasetSummary;
  sel: number;
  onSeek: (frame: number) => void;
}) {
  const [feature, setFeature] = useState(ds.imageFeatures[0] ?? "");
  const [thumbs, setThumbs] = useState<string[]>([]);
  const [failed, setFailed] = useState(false);
  const len = ds.episodes[sel]?.length ?? 0;
  const frames = thumbFrameIndices(len, THUMB_COUNT);

  // keep the selected camera valid across dataset reloads
  useEffect(() => {
    if (!ds.imageFeatures.includes(feature)) setFeature(ds.imageFeatures[0] ?? "");
  }, [ds, feature]);

  useEffect(() => {
    if (!feature) return;
    let cancelled = false;
    let urls: string[] = [];
    void (async () => {
      try {
        // binary tauri::ipc::Response → ArrayBuffer (older bridges: number[])
        const raw = await invoke<ArrayBuffer | number[]>("dataset_episode_thumbs", {
          path: ds.path,
          episode: sel,
          feature,
          count: THUMB_COUNT,
        });
        const buf: ArrayBuffer = raw instanceof ArrayBuffer ? raw : new Uint8Array(raw).buffer;
        const blobs = decodeThumbs(buf);
        if (cancelled) return; // too late — the cleanup already ran
        urls = blobs.map((b) => URL.createObjectURL(b));
        setThumbs(urls);
        setFailed(false);
      } catch {
        if (!cancelled) {
          setThumbs([]);
          setFailed(true);
        }
      }
    })();
    return () => {
      cancelled = true;
      for (const u of urls) URL.revokeObjectURL(u);
      urls = [];
      setThumbs([]);
    };
  }, [ds, sel, feature]);

  return (
    <div className="data-thumbs">
      <div className="dt-head">
        <span className="eyebrow">Camera</span>
        {ds.imageFeatures.length > 1 ? (
          <select
            className="dt-select"
            value={feature}
            onChange={(e) => setFeature(e.target.value)}
          >
            {ds.imageFeatures.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        ) : (
          <span className="dc-meta">{feature}</span>
        )}
      </div>
      <div className="dt-strip">
        {thumbs.map((u, i) => (
          <button
            key={u}
            className="dt-thumb"
            title={`seek split cursor to frame ${frames[i] ?? 0}`}
            onClick={() => onSeek(frames[i] ?? 0)}
          >
            <img src={u} alt={`frame ${frames[i] ?? 0}`} />
            <span className="dt-frame">{frames[i] ?? 0}</span>
          </button>
        ))}
        {thumbs.length === 0 && (
          <div className="data-empty dt-empty">
            {failed ? "could not load thumbnails" : "loading thumbnails…"}
          </div>
        )}
      </div>
    </div>
  );
}

/** Compact transport for episode replay, INSIDE the Data panel: the global
 *  one lives over the 3D stage, which Data mode docks down to a strip too
 *  narrow for a scrubber. Same store clock (play/pause/seek), so the robot
 *  view, the transport and the split cursor never disagree. Renders only
 *  while the active clip IS a replayed episode. */
function ReplayTransport({ ds }: { ds: DatasetSummary }) {
  const clip = useStore((s) => s.simTraj);
  const episode = useStore(replayingEpisode);
  const playing = useStore((s) => s.playing);
  const playhead = useStore((s) => s.playhead);
  const play = useStore((s) => s.play);
  const pause = useStore((s) => s.pause);
  const seek = useStore((s) => s.seek);
  const clearTraj = useStore((s) => s.clearTraj);
  if (!clip || episode === null) return null;
  const frame = clipFrame(playhead, clip.dt, clip.frames.length);
  return (
    <div className="data-replay">
      <button
        className="dr-play"
        aria-label={playing ? "pause replay" : "play replay"}
        onClick={() => (playing ? pause() : play())}
      >
        {playing ? "❚❚" : "▶"}
      </button>
      <span className="eyebrow strong">Replay ep {episode}</span>
      <input
        type="range"
        min={0}
        max={clip.duration}
        step={0.001}
        value={playhead}
        aria-label="replay position"
        // grabbing the scrubber takes the transport (same rule as the global
        // one): pause so the clock stops fighting the drag
        onPointerDown={() => pause()}
        onChange={(e) => seek(parseFloat(e.target.value))}
      />
      <span className="dr-read">
        frame {frame} / {clip.frames.length - 1} · {playhead.toFixed(2)}s
      </span>
      <span className="dr-meta">{ds.fps} fps</span>
      <button className="dr-close" aria-label="clear replay" onClick={clearTraj}>
        ×
      </button>
    </div>
  );
}

function EpisodeDetail({
  ds,
  sel,
  series,
  loading,
}: {
  ds: DatasetSummary;
  sel: number;
  series: DatasetEpisodeSeries | null;
  loading: boolean;
}) {
  const row = ds.episodes[sel];
  const robot = useStore((s) => s.robot);
  const baking = useStore((s) => s.datasetClipLoading);
  const [splitFrame, setSplitFrame] = useState(0);
  const [tagDraft, setTagDraft] = useState("");
  // inline destructive-op confirm (small strip in the edit bar area)
  const [confirm, setConfirm] = useState<{ label: string; run: () => void } | null>(null);
  const len = row?.length ?? 0;

  // a new selection (or a re-listed episode) resets the local edit state
  useEffect(() => {
    setSplitFrame(Math.floor(len / 2));
    setTagDraft("");
    setConfirm(null);
  }, [sel, len]);

  if (!row) return null;

  const partner = mergePartner(sel, ds.episodes.length);
  // why replay is unavailable (no robot / wrong ndof / nothing to play), or
  // null when it is — the same rule the backend enforces
  const blocked = replayBlockedReason(ds.features, robot);
  const split = clampSplitFrame(splitFrame, row.length);
  const live = series && series.episode === sel ? series : null;
  const cursorT =
    live && split !== null
      ? (live.times[cursorIndex(split, live.stride, live.times.length)] ?? null)
      : null;

  const commitTags = (tags: string[]) => {
    if (tags !== row.tags) void useStore.getState().setDatasetTags(sel, tags);
  };

  return (
    <div className="data-detail-body">
      <div className="data-editbar">
        <span className="eyebrow strong">Episode {sel}</span>
        <span className="de-meta">
          {row.length} frames · {fmtDuration(row.durationS)}
        </span>
        <span className="de-spacer" />
        <label className="de-split">
          <span>Split at</span>
          <input
            type="number"
            min={1}
            max={Math.max(1, row.length - 1)}
            value={splitFrame}
            onChange={(e) => setSplitFrame(Number(e.target.value))}
          />
        </label>
        <button
          className="btn ghost"
          disabled={loading || split === null}
          title={split === null ? "episode too short to split" : ""}
          onClick={() =>
            split !== null &&
            setConfirm({
              label: `Split episode ${sel} at frame ${split}?`,
              run: () => void useStore.getState().splitDatasetEpisode(sel, split),
            })
          }
        >
          Split
        </button>
        <button
          className="btn ghost"
          disabled={loading || partner === null}
          title={partner === null ? "no adjacent episode" : ""}
          onClick={() =>
            partner !== null &&
            setConfirm({
              label: `Merge episodes ${sel} + ${partner}?`,
              run: () => void useStore.getState().mergeDatasetEpisodes(sel, partner),
            })
          }
        >
          Merge with next
        </button>
        <button
          className="btn ghost de-danger"
          disabled={loading}
          onClick={() =>
            setConfirm({
              label: `Delete episode ${sel}? This rewrites the dataset on disk.`,
              run: () => void useStore.getState().deleteDatasetEpisodes([sel]),
            })
          }
        >
          Delete
        </button>
        <button
          className="btn"
          disabled={loading || baking || blocked !== null}
          title={blocked ?? "play this take back on the loaded robot"}
          onClick={() => void useStore.getState().replayEpisode(sel)}
        >
          {baking ? "Baking…" : "Replay on robot"}
        </button>
      </div>

      <ReplayTransport ds={ds} />

      {/* draggable split cursor — mirrored as the dashed line on every chart */}
      <input
        className="de-split-range"
        type="range"
        min={1}
        max={Math.max(1, row.length - 1)}
        value={split ?? 1}
        disabled={row.length < 2}
        onChange={(e) => setSplitFrame(Number(e.target.value))}
      />

      {confirm && (
        <div className="data-confirm">
          <span>{confirm.label}</span>
          <button
            className="btn de-danger"
            onClick={() => {
              confirm.run();
              setConfirm(null);
            }}
          >
            Confirm
          </button>
          <button className="btn ghost" onClick={() => setConfirm(null)}>
            Cancel
          </button>
        </div>
      )}

      <div className="data-tags">
        <span className="eyebrow">Tags</span>
        <div className="tag-edit">
          {row.tags.map((t) => (
            <span className="tag-chip" key={t}>
              {t}
              <button
                aria-label={`remove tag ${t}`}
                onClick={() => commitTags(removeTag(row.tags, t))}
              >
                ×
              </button>
            </span>
          ))}
          <input
            value={tagDraft}
            placeholder="add tag ⏎"
            spellCheck={false}
            onChange={(e) => setTagDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key !== "Enter") return;
              e.preventDefault();
              commitTags(addTag(row.tags, tagDraft));
              setTagDraft("");
            }}
          />
        </div>
      </div>

      {ds.imageFeatures.length > 0 && (
        <ThumbStrip ds={ds} sel={sel} onSeek={(f) => setSplitFrame(Math.max(1, f))} />
      )}

      <div className="data-charts">
        {!live && <div className="data-empty">loading series…</div>}
        {live &&
          live.channels.map((ch) => {
            const feat = ds.features.find((f) => f.name === ch.name);
            const aligned = alignChannel(live.times, ch);
            const dims = aligned.slice(1);
            const labels = dimLabels(ch.name, ch.series.length, feat?.names ?? null).slice(
              0,
              dims.length,
            );
            if (dims.length === 0) return null;
            return (
              <div className="data-chart-card" key={ch.name}>
                <div className="dc-head">
                  <span className="eyebrow">{ch.name}</span>
                  <span className="dc-meta">
                    {dims.length}d · stride {live.stride}
                  </span>
                </div>
                <EpisodeChart times={live.times} series={dims} labels={labels} cursorT={cursorT} />
                <div className="dc-legend">
                  {labels.map((l, i) => (
                    <span className="dc-key" key={l}>
                      <i style={{ background: seriesColor(i) }} />
                      {l}
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
      </div>
    </div>
  );
}

export function DataMode() {
  const ds = useStore((s) => s.dataset);
  const loading = useStore((s) => s.datasetLoading);
  const error = useStore((s) => s.datasetError);
  const sel = useStore((s) => s.datasetEpisode);
  const series = useStore((s) => s.datasetSeries);
  const selectEpisode = useStore((s) => s.selectDatasetEpisode);
  const refreshDataset = useStore((s) => s.refreshDataset);
  const doctorLoading = useStore((s) => s.dataDoctorLoading);
  const runDataDoctor = useStore((s) => s.runDataDoctor);

  return (
    <div className="data-root">
      <aside className="data-side">
        <div className="data-actions">
          <button
            className="btn"
            disabled={loading}
            title="Open a LeRobotDataset v3.0 folder"
            onClick={() => void openDatasetDialog()}
          >
            <Icon name="open" size={14} />
            Open…
          </button>
          <button
            className="btn"
            disabled={!ds || loading || doctorLoading}
            title="pre-training diagnostics (streams every episode)"
            onClick={() => void runDataDoctor()}
          >
            {doctorLoading ? "Doctor…" : "Doctor"}
          </button>
          {/* a verdict is a run's own report — readable with no dataset open */}
          <button
            className="btn"
            title="open a caliper-learn eval / autopsy / profile / debug --json report"
            onClick={() => void openVerdictDialog()}
          >
            Verdict…
          </button>
          <span className="de-spacer" />
          <button
            className="icon-btn"
            disabled={!ds || loading}
            title="Re-read the dataset from disk"
            aria-label="Refresh dataset"
            onClick={() => void refreshDataset()}
          >
            <Icon name="reload" size={15} />
          </button>
        </div>
        {error && <div className="data-banner">{error}</div>}
        {ds ? (
          <>
            <DataDoctorPanel ds={ds} />
            <DatasetInfo ds={ds} />
            <EpisodeTable ds={ds} sel={sel} onSelect={(i) => void selectEpisode(i)} />
          </>
        ) : (
          !error && (
            <div className="data-empty start">
              <Icon name="dataset" size={22} className="de-icon" />
              <b>No dataset open</b>
              <span>
                Open a LeRobotDataset v3.0 folder to browse, plot and edit its episodes. Works with
                no robot loaded.
              </span>
              <button
                className="btn primary"
                disabled={loading}
                onClick={() => void openDatasetDialog()}
              >
                <Icon name="open" size={14} />
                Open dataset…
              </button>
            </div>
          )
        )}
      </aside>
      <section className="data-detail">
        {/* the run's verdict above the take it was trained on; dismissing it
            with × puts the episode detail back at the top */}
        <VerdictPanel />
        {ds && sel !== null ? (
          <EpisodeDetail ds={ds} sel={sel} series={series} loading={loading} />
        ) : (
          <div className="data-empty center">
            {ds ? "Select an episode to plot and edit it." : "Episodes plot here."}
          </div>
        )}
      </section>
    </div>
  );
}
