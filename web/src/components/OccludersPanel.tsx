import { useState } from "react";
import { Eye, Layers, Sparkles, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type { OccluderTrackSummary } from "../types";

interface OccludersPanelProps {
  projectId: string;
  occluders: OccluderTrackSummary[];
  currentFrame: number;
  onSeekFrame: (frameIdx: number) => void;
  onOccludersMutated: () => Promise<void>;
}

export function OccludersPanel({
  projectId,
  occluders,
  currentFrame,
  onSeekFrame,
  onOccludersMutated,
}: OccludersPanelProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [testFrame, setTestFrame] = useState<number | null>(null);
  const [cacheBust, setCacheBust] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const handleToggleHoldout = async (occ: OccluderTrackSummary) => {
    setBusyId(occ.occluder_id);
    setError(null);
    try {
      await api.updateOccluder(projectId, occ.occluder_id, {
        holdout_enabled: !occ.holdout_enabled,
      });
      await onOccludersMutated();
      setCacheBust((v) => v + 1);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (occ: OccluderTrackSummary) => {
    setBusyId(occ.occluder_id);
    setError(null);
    try {
      await api.updateOccluder(projectId, occ.occluder_id, { deleted: true });
      await onOccludersMutated();
      setCacheBust((v) => v + 1);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const enabledCount = occluders.filter((o) => o.holdout_enabled).length;

  return (
    <section className="bg-studio-panel border border-studio-border rounded-xl p-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="w-4 h-4 text-fuchsia-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Foreground Occluders &amp; Holdout Layer (V4.2)
          </h3>
          <span className="px-1.5 py-0.5 rounded bg-fuchsia-500/15 border border-fuchsia-500/35 text-[10px] font-mono text-fuchsia-200">
            {enabledCount}/{occluders.length} holdout active
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            setTestFrame(currentFrame);
            setCacheBust((v) => v + 1);
          }}
          className="px-2.5 py-1 rounded-md bg-fuchsia-500/20 hover:bg-fuchsia-500/30 border border-fuchsia-400/40 text-[11px] font-medium text-fuchsia-100 inline-flex items-center gap-1.5 transition"
        >
          <Sparkles className="w-3 h-3" />
          Test Holdout Cutout (Frame #{currentFrame})
        </button>
      </div>

      {error && <p className="text-xs text-rose-400">{error}</p>}

      {testFrame !== null && (
        <div className="bg-studio-bg border border-fuchsia-500/35 rounded-lg p-2.5 space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-medium text-fuchsia-200">
              Stage 1 Holdout Verification — Frame #{testFrame} (Foreground Cutout | Greenscreen Removal)
            </span>
            <button
              type="button"
              onClick={() => setTestFrame(null)}
              className="text-slate-400 hover:text-white text-[11px]"
            >
              Close
            </button>
          </div>
          <img
            src={api.occluderCutoutTestUrl(projectId, testFrame, cacheBust)}
            alt={`Holdout cutout test frame ${testFrame}`}
            className="w-full rounded border border-studio-border bg-black"
          />
        </div>
      )}

      {occluders.length === 0 ? (
        <p className="text-xs text-slate-400 bg-studio-bg/60 border border-dashed border-studio-border rounded-lg p-3">
          No foreground objects overlapping tracked faces yet. Re-run Stage 1 to auto-detect hands, hair,
          glasses &amp; props, or click <strong>+ Pick Occluder</strong> in the video player above to click-select
          any foreground object with SAM 2.1.
        </p>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
          {occluders.map((occ) => (
            <div
              key={occ.occluder_id}
              className={`rounded-lg p-2.5 border transition space-y-2 ${
                occ.holdout_enabled
                  ? "bg-studio-card border-fuchsia-500/35"
                  : "bg-studio-bg/50 border-studio-border opacity-70"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="text-xs font-semibold text-slate-100 truncate">{occ.label}</span>
                    <span className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-slate-300">
                      {occ.kind}
                    </span>
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                        occ.source === "manual"
                          ? "bg-sky-500/20 text-sky-300"
                          : "bg-fuchsia-500/20 text-fuchsia-200"
                      }`}
                    >
                      {occ.source === "manual" ? "SAM 2 Pick" : "Auto"}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-0.5">
                    {occ.frame_count} frame(s) · peak {Math.round(occ.max_overlap_ratio * 100)}% face overlap
                  </p>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <label className="inline-flex items-center gap-1 text-[11px] text-slate-200 cursor-pointer">
                    <input
                      type="checkbox"
                      disabled={busyId === occ.occluder_id}
                      checked={occ.holdout_enabled}
                      onChange={() => handleToggleHoldout(occ)}
                      className="accent-fuchsia-400"
                    />
                    <span>Hold Out</span>
                  </label>
                  <button
                    type="button"
                    disabled={busyId === occ.occluder_id}
                    onClick={() => handleDelete(occ)}
                    title="Remove occluder"
                    className="p-1 rounded hover:bg-rose-500/20 text-slate-400 hover:text-rose-300"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {occ.spans.slice(0, 6).map((sp, idx) => (
                  <button
                    key={`${sp.start_frame}-${idx}`}
                    type="button"
                    onClick={() => onSeekFrame(sp.start_frame)}
                    className="px-1.5 py-0.5 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-[10px] font-mono text-fuchsia-200"
                  >
                    f{sp.start_frame}–{sp.end_frame}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => {
                    onSeekFrame(occ.best_frame);
                    setTestFrame(occ.best_frame);
                    setCacheBust((v) => v + 1);
                  }}
                  className="ml-auto inline-flex items-center gap-1 px-2 py-0.5 rounded bg-fuchsia-500/15 hover:bg-fuchsia-500/25 border border-fuchsia-400/30 text-[10px] text-fuchsia-200"
                >
                  <Eye className="w-3 h-3" />
                  Test Peak (f{occ.best_frame})
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
