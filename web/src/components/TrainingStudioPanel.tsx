import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Play,
  RefreshCw,
  RotateCw,
  Scissors,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import type {
  JobTarget,
  ProjectManifest,
  SourceDiversityReport,
  TracksIndex,
  TrainingPresetName,
  TrainingRunDetailResponse,
  TrainingRunMeta,
  TrimWindow,
} from "../types";
import {
  buildLossSparklinePoints,
  clampTrimWindow,
  formatDurationMMSS,
  MAX_V2_DURATION_SEC,
  TRAINING_PRESETS,
  validateTrimWindow,
} from "../utils/v2Studio";

interface TrainingStudioPanelProps {
  project: ProjectManifest;
  index: TracksIndex | null;
  datasets: SourceDiversityReport[];
  selectedDatasetId: string | null;
  runs: TrainingRunMeta[];
  selectedRunId: string | null;
  trimWindow: TrimWindow | null;
  colabOnline: boolean;
  onSelectRun: (runId: string) => void;
  onChangeTrimWindow: (trim: TrimWindow | null) => void;
  onStartTraining: (payload: {
    track_id: number;
    source_dataset_id: string;
    preset: TrainingPresetName;
    total_steps?: number;
    trim_window?: TrimWindow | null;
    target: JobTarget;
  }) => Promise<void>;
  onExtendTraining: (
    runId: string,
    payload: {
      extend_steps: number;
      force_stage: "auto" | "A" | "B" | "C";
      target: JobTarget;
    },
  ) => Promise<void>;
  onRefreshRuns: () => Promise<void>;
}

export function TrainingStudioPanel({
  project,
  index,
  datasets,
  selectedDatasetId,
  runs,
  selectedRunId,
  trimWindow,
  colabOnline,
  onSelectRun,
  onChangeTrimWindow,
  onStartTraining,
  onExtendTraining,
  onRefreshRuns,
}: TrainingStudioPanelProps) {
  const activeTracks = useMemo(
    () => (index?.tracks ?? []).filter((t) => !t.ignored),
    [index],
  );
  const [trackId, setTrackId] = useState<number>(activeTracks[0]?.track_id ?? 1);
  const [preset, setPreset] = useState<TrainingPresetName>("standard_256");
  const [customSteps, setCustomSteps] = useState<string>("");
  const [target, setTarget] = useState<JobTarget>(colabOnline ? "colab" : "local");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Live run monitor state
  const [runDetail, setRunDetail] = useState<TrainingRunDetailResponse | null>(null);
  const [previewIdx, setPreviewIdx] = useState(0);
  const [extendSteps, setExtendSteps] = useState(15000);
  const [extendStage, setExtendStage] = useState<"auto" | "A" | "B" | "C">("C");
  const [extending, setExtending] = useState(false);

  useEffect(() => {
    if (activeTracks.length > 0 && !activeTracks.some((t) => t.track_id === trackId)) {
      setTrackId(activeTracks[0].track_id);
    }
  }, [activeTracks, trackId]);

  const activeRunId = selectedRunId ?? runs[0]?.run_id ?? null;

  useEffect(() => {
    if (!activeRunId) {
      setRunDetail(null);
      return;
    }
    let cancelled = false;
    const loadDetail = async () => {
      try {
        const d = await api.getTrainingRun(project.project_id, activeRunId);
        if (!cancelled) {
          setRunDetail(d);
          setPreviewIdx((prev) =>
            d.preview_rel_paths.length > 0 ? Math.min(prev, d.preview_rel_paths.length - 1) : 0,
          );
        }
      } catch {
        // Ignore transient poll error
      }
    };
    loadDetail();
    const timer = window.setInterval(loadDetail, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeRunId, project.project_id]);

  const videoDur = project.video.duration_sec;
  const trimCheck = validateTrimWindow(videoDur, trimWindow);
  const effectiveDatasetId = selectedDatasetId ?? datasets[0]?.dataset_id ?? null;

  const enableTrimWindow = () => {
    onChangeTrimWindow(clampTrimWindow(videoDur, 0, Math.min(videoDur, MAX_V2_DURATION_SEC)));
  };

  const handleStart = async () => {
    if (!effectiveDatasetId) {
      setError("Upload or select a Source Identity dataset above first.");
      return;
    }
    if (!trimCheck.valid) {
      setError(trimCheck.error ?? "Invalid trim window.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const parsedSteps = customSteps.trim() ? Number(customSteps) : undefined;
      await onStartTraining({
        track_id: trackId,
        source_dataset_id: effectiveDatasetId,
        preset,
        total_steps: parsedSteps && Number.isFinite(parsedSteps) && parsedSteps > 0 ? parsedSteps : undefined,
        trim_window: trimWindow,
        target,
      });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleExtend = async () => {
    if (!runDetail) return;
    setExtending(true);
    setError(null);
    try {
      await onExtendTraining(runDetail.run_id, {
        extend_steps: Math.max(100, extendSteps),
        force_stage: extendStage,
        target,
      });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExtending(false);
    }
  };

  const spark = useMemo(
    () => buildLossSparklinePoints(runDetail?.metrics ?? [], 300, 78),
    [runDetail?.metrics],
  );
  const previewList = runDetail?.preview_rel_paths ?? [];
  const activePreviewRel = previewList[previewIdx] ?? runDetail?.latest_preview_rel_path ?? null;

  return (
    <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Sparkles className="w-4 h-4 text-emerald-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            LIAE-UD Neural Training Studio (Stages A → B → C)
          </h3>
        </div>
        <button
          type="button"
          onClick={onRefreshRuns}
          title="Refresh training runs"
          className="p-1 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
        >
          <RefreshCw className="w-3 h-3" />
        </button>
      </div>

      {/* 5-Minute Cap / Trim Window Guard */}
      <div
        className={`rounded-lg border p-2.5 space-y-2 text-xs ${
          !trimCheck.valid
            ? "bg-rose-950/30 border-rose-500/40"
            : "bg-studio-bg border-studio-border"
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
            <Scissors className="w-3.5 h-3.5 text-sky-400" />
            V2 5-Min Window ({formatDurationMMSS(trimCheck.spanSec)} / 5:00 max)
          </span>
          {trimWindow ? (
            <button
              type="button"
              disabled={trimCheck.requiresTrim}
              onClick={() => onChangeTrimWindow(null)}
              className="text-[11px] text-slate-400 hover:text-slate-200 disabled:opacity-40"
            >
              Use Full Clip
            </button>
          ) : (
            <button
              type="button"
              onClick={enableTrimWindow}
              className="text-[11px] text-sky-400 hover:text-sky-300"
            >
              Set Trim Window
            </button>
          )}
        </div>

        {!trimCheck.valid && (
          <p className="text-[11px] text-rose-300 flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            {trimCheck.error}
          </p>
        )}

        {trimWindow && (
          <div className="grid grid-cols-2 gap-2">
            <label className="text-[11px] text-slate-400 space-y-1">
              <span>Start (sec)</span>
              <input
                type="number"
                min={0}
                max={Math.max(0, videoDur - 1)}
                step={1}
                value={trimWindow.start_sec}
                onChange={(e) =>
                  onChangeTrimWindow(
                    clampTrimWindow(videoDur, Number(e.target.value), trimWindow.end_sec),
                  )
                }
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              />
            </label>
            <label className="text-[11px] text-slate-400 space-y-1">
              <span>End (sec)</span>
              <input
                type="number"
                min={1}
                max={videoDur}
                step={1}
                value={trimWindow.end_sec}
                onChange={(e) =>
                  onChangeTrimWindow(
                    clampTrimWindow(videoDur, trimWindow.start_sec, Number(e.target.value)),
                  )
                }
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              />
            </label>
          </div>
        )}
      </div>

      {/* Target Track & Preset Cards */}
      <div className="space-y-2">
        <label className="text-[11px] text-slate-400 block">Target Face Track to Replace</label>
        <select
          value={trackId}
          onChange={(e) => setTrackId(Number(e.target.value))}
          className="w-full bg-studio-bg border border-studio-border rounded-md px-2.5 py-1.5 text-xs text-slate-100"
        >
          {activeTracks.length > 0 ? (
            activeTracks.map((t) => (
              <option key={t.track_id} value={t.track_id}>
                Track #{t.track_id} — {t.label} ({t.frame_count} frames)
              </option>
            ))
          ) : (
            <option value={1}>Track #1 (run Stage 1 first)</option>
          )}
        </select>

        <div className="grid grid-cols-3 gap-1.5">
          {TRAINING_PRESETS.map((card) => {
            const active = preset === card.id;
            return (
              <button
                key={card.id}
                type="button"
                onClick={() => setPreset(card.id)}
                className={`text-left p-2 rounded-lg border transition ${
                  active
                    ? "bg-emerald-500/15 border-emerald-400 text-white"
                    : "bg-studio-bg border-studio-border text-slate-300 hover:border-slate-600"
                }`}
              >
                <div className="text-xs font-semibold">{card.label}</div>
                <div className="text-[10px] text-slate-400 mt-0.5">{card.defaultSteps.toLocaleString()} steps</div>
                <div className="text-[10px] text-emerald-300/90 mt-0.5">{card.estimatedTime}</div>
              </button>
            );
          })}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <label className="text-[11px] text-slate-400 space-y-1">
            <span>Custom Steps (optional)</span>
            <input
              type="number"
              min={100}
              placeholder="Preset default"
              value={customSteps}
              onChange={(e) => setCustomSteps(e.target.value)}
              className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
            />
          </label>
          <label className="text-[11px] text-slate-400 space-y-1">
            <span>Compute Target</span>
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value as JobTarget)}
              className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
            >
              <option value="colab">Colab Pro GPU {colabOnline ? "(Online)" : "(Queued)"}</option>
              <option value="local">Local CPU (Test Only)</option>
            </select>
          </label>
        </div>

        <button
          type="button"
          disabled={submitting || !effectiveDatasetId || !trimCheck.valid}
          onClick={handleStart}
          className="w-full py-2 px-3 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
        >
          <Play className="w-3.5 h-3.5" />
          {submitting ? "Queuing LIAE-UD Run..." : "Train Cinema LIAE-UD Model"}
        </button>

        {error && <p className="text-xs text-rose-400">{error}</p>}
      </div>

      {/* Active Training Runs Monitor */}
      {runs.length > 0 && (
        <div className="border-t border-studio-border pt-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <label className="text-[11px] font-semibold text-slate-300 inline-flex items-center gap-1">
              <Activity className="w-3.5 h-3.5 text-sky-400" />
              Training Run Monitor
            </label>
            <select
              value={activeRunId ?? ""}
              onChange={(e) => onSelectRun(e.target.value)}
              className="bg-studio-bg border border-studio-border rounded px-2 py-1 text-[11px] text-slate-100 max-w-[200px]"
            >
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} (T#{r.track_id} · {r.config.preset} · {r.status})
                </option>
              ))}
            </select>
          </div>

          {runDetail && (
            <div className="bg-studio-bg border border-studio-border rounded-lg p-2.5 space-y-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono text-slate-200">
                  Step {runDetail.current_step.toLocaleString()} / {runDetail.target_steps.toLocaleString()}
                </span>
                <div className="flex items-center gap-1.5">
                  <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 font-semibold">
                    Stage {runDetail.current_stage}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-200 capitalize">
                    {runDetail.status}
                  </span>
                </div>
              </div>

              {/* SVG Loss Curve */}
              {spark.path && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10px] text-slate-400">
                    <span>Loss Curve ({runDetail.metrics.length} pts)</span>
                    <span className="font-mono text-emerald-300">
                      Latest: {spark.latestLoss?.toFixed(4)}
                    </span>
                  </div>
                  <svg
                    viewBox="0 0 300 78"
                    className="w-full h-20 rounded bg-slate-950/80 border border-slate-800"
                  >
                    <path
                      d={spark.path}
                      fill="none"
                      stroke="#34d399"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </div>
              )}

              {/* 4-Column Live Preview Grid + Step Scrubber */}
              {activePreviewRel && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[10px] text-slate-400">
                    <span>Live 4-Col Preview (Orig | Recon | Swap | Mask)</span>
                    <span className="font-mono text-slate-300">
                      {previewIdx + 1}/{Math.max(1, previewList.length)}
                    </span>
                  </div>
                  <img
                    src={`${api.assetUrl(project.project_id, activePreviewRel)}?t=${runDetail.current_step}`}
                    alt="Training live preview grid"
                    className="w-full rounded border border-studio-border bg-black"
                  />
                  {previewList.length > 1 && (
                    <input
                      type="range"
                      min={0}
                      max={previewList.length - 1}
                      value={previewIdx}
                      onChange={(e) => setPreviewIdx(Number(e.target.value))}
                      className="w-full accent-emerald-400"
                    />
                  )}
                </div>
              )}

              {/* Extend / Retrain Batch */}
              {runDetail.checkpoint_rel_path && (
                <div className="border-t border-studio-border pt-2 space-y-2">
                  <p className="text-[11px] font-semibold text-slate-200 inline-flex items-center gap-1">
                    <RotateCw className="w-3 h-3 text-amber-400" />
                    Extend / Retrain Batch (Resume Checkpoint)
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="text-[10px] text-slate-400 space-y-0.5">
                      <span>Additional Steps</span>
                      <input
                        type="number"
                        min={100}
                        max={200000}
                        step={1000}
                        value={extendSteps}
                        onChange={(e) => setExtendSteps(Number(e.target.value))}
                        className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
                      />
                    </label>
                    <label className="text-[10px] text-slate-400 space-y-0.5">
                      <span>Curriculum Stage</span>
                      <select
                        value={extendStage}
                        onChange={(e) => setExtendStage(e.target.value as "auto" | "A" | "B" | "C")}
                        className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
                      >
                        <option value="C">Stage C (Fine Lighting Polish)</option>
                        <option value="B">Stage B (VGG + PatchGAN Sharpness)</option>
                        <option value="auto">Auto Curriculum</option>
                        <option value="A">Stage A (Warp Generalization)</option>
                      </select>
                    </label>
                  </div>
                  <button
                    type="button"
                    disabled={extending}
                    onClick={handleExtend}
                    className="w-full py-1.5 px-2.5 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5"
                  >
                    <Cpu className="w-3.5 h-3.5" />
                    {extending ? "Queuing Retrain Batch..." : `Extend +${extendSteps.toLocaleString()} Steps`}
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
