import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Download,
  Play,
  RefreshCw,
  RotateCw,
  Scissors,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DFLPretrainedItem,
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
  computeStageProgress,
  formatDurationMMSS,
  MAX_V2_DURATION_SEC,
  TRAINING_PRESETS,
  validateTrimWindow,
} from "../utils/v2Studio";

export interface StartDFLTrainingPayload {
  track_id: number;
  source_dataset_id: string;
  preset: TrainingPresetName;
  pretrained_model?: string;
  total_steps?: number;
  eyes_mouth_prio?: boolean;
  uniform_yaw?: boolean;
  true_face_power?: number;
  gan_power?: number;
  ct_mode?: "lct" | "rct" | "sot" | "mkl" | "none";
  use_xseg?: boolean;
  trim_window?: TrimWindow | null;
  target: JobTarget;
}

export interface ExtendDFLTrainingPayload {
  extend_steps: number;
  force_stage: "auto" | "A" | "B" | "C";
  true_face_power?: number;
  gan_power?: number;
  target: JobTarget;
}

interface TrainingStudioPanelProps {
  project: ProjectManifest;
  index: TracksIndex | null;
  datasets: SourceDiversityReport[];
  selectedDatasetId: string | null;
  runs: TrainingRunMeta[];
  selectedRunId: string | null;
  dflPretrained: DFLPretrainedItem[];
  trimWindow: TrimWindow | null;
  awsOnline: boolean;
  onSelectRun: (runId: string) => void;
  onChangeTrimWindow: (trim: TrimWindow | null) => void;
  onStartTraining: (payload: StartDFLTrainingPayload) => Promise<void>;
  onExtendTraining: (runId: string, payload: ExtendDFLTrainingPayload) => Promise<void>;
  onRefreshRuns: () => Promise<void>;
}

export function TrainingStudioPanel({
  project,
  index,
  datasets,
  selectedDatasetId,
  runs,
  selectedRunId,
  dflPretrained,
  trimWindow,
  awsOnline,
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
  const [preset, setPreset] = useState<TrainingPresetName>("dfl_wf_256_rtm");
  const [pretrainedModel, setPretrainedModel] = useState<string>("dfl_wf_256_rtm");
  const [customSteps, setCustomSteps] = useState<string>("");
  const [trueFacePower, setTrueFacePower] = useState<number>(0.01);
  const [ganPower, setGanPower] = useState<number>(0.1);
  const [eyesMouthPrio, setEyesMouthPrio] = useState<boolean>(true);
  const [uniformYaw, setUniformYaw] = useState<boolean>(true);
  const [useXseg, setUseXseg] = useState<boolean>(true);
  const [ctMode, setCtMode] = useState<"lct" | "rct" | "sot" | "mkl" | "none">("lct");
  const [target, setTarget] = useState<JobTarget>(awsOnline ? "aws" : "local");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Live run monitor state
  const [runDetail, setRunDetail] = useState<TrainingRunDetailResponse | null>(null);
  const [previewIdx, setPreviewIdx] = useState(0);
  const [extendSteps, setExtendSteps] = useState(10000);
  const [extendStage, setExtendStage] = useState<"auto" | "A" | "B" | "C">("C");
  const [extending, setExtending] = useState(false);
  const [downloadingArtifacts, setDownloadingArtifacts] = useState(false);
  const [downloadNote, setDownloadNote] = useState<string | null>(null);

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

  const handleSelectPreset = (nextPreset: TrainingPresetName) => {
    setPreset(nextPreset);
    // Keep pretrained model aligned with chosen preset unless user picked a custom Drive drop-in
    const isCustom = dflPretrained.some((m) => m.key === pretrainedModel && m.source === "custom");
    if (!isCustom) {
      setPretrainedModel(nextPreset);
    }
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
        pretrained_model: pretrainedModel,
        total_steps: parsedSteps && Number.isFinite(parsedSteps) && parsedSteps > 0 ? parsedSteps : undefined,
        eyes_mouth_prio: eyesMouthPrio,
        uniform_yaw: uniformYaw,
        true_face_power: trueFacePower,
        gan_power: ganPower,
        ct_mode: ctMode,
        use_xseg: useXseg,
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
        true_face_power: trueFacePower,
        gan_power: ganPower,
        target,
      });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExtending(false);
    }
  };

  const handleDownloadArtifacts = async () => {
    if (!runDetail) return;
    setDownloadingArtifacts(true);
    setDownloadNote(null);
    setError(null);
    try {
      const res = await api.downloadTrainingRunArtifacts(project.project_id, runDetail.run_id, {
        include_aligned: true,
        include_checkpoint: true,
      });
      setDownloadNote(
        `Synced to local workspace: ${res.src_aligned_count} src + ${res.dst_aligned_count} dst aligned faces, ${res.model_file_count} model file(s).`,
      );
      await onRefreshRuns();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingArtifacts(false);
    }
  };

  const spark = useMemo(
    () => buildLossSparklinePoints(runDetail?.metrics ?? [], 300, 78),
    [runDetail?.metrics],
  );
  const stageProg = useMemo(
    () =>
      runDetail
        ? computeStageProgress(
            runDetail.current_step,
            runDetail.target_steps,
            runDetail.config,
            runDetail.current_stage,
          )
        : null,
    [runDetail],
  );
  const latestSps = useMemo(() => {
    const pts = runDetail?.metrics ?? [];
    for (let i = pts.length - 1; i >= 0; i--) {
      if (typeof pts[i].steps_per_sec === "number" && (pts[i].steps_per_sec ?? 0) > 0) {
        return pts[i].steps_per_sec ?? null;
      }
    }
    return null;
  }, [runDetail?.metrics]);
  const stageEtaSec =
    stageProg && latestSps && latestSps > 0 && stageProg.stageTotal > stageProg.stageDone
      ? Math.round((stageProg.stageTotal - stageProg.stageDone) / latestSps)
      : null;
  const previewList = runDetail?.preview_rel_paths ?? [];
  const activePreviewRel = previewList[previewIdx] ?? runDetail?.latest_preview_rel_path ?? null;
  const canExtend = Boolean(
    runDetail && (runDetail.checkpoint_rel_path || runDetail.dfm_rel_path || runDetail.current_step > 0),
  );

  return (
    <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Sparkles className="w-4 h-4 text-emerald-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Real DeepFaceLab WF SAEHD Studio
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
            5-Min Window ({formatDurationMMSS(trimCheck.spanSec)} / 5:00 max)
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

      {/* Target Track, DFL Presets & Pretrained WF Base Model Selector */}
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
                onClick={() => handleSelectPreset(card.id)}
                className={`text-left p-2 rounded-lg border transition ${
                  active
                    ? "bg-emerald-500/15 border-emerald-400 text-white"
                    : "bg-studio-bg border-studio-border text-slate-300 hover:border-slate-600"
                }`}
              >
                <div className="text-xs font-semibold">{card.label}</div>
                <div className="text-[10px] text-slate-400 mt-0.5">
                  {card.archi.toUpperCase()} · {card.defaultSteps.toLocaleString()} total
                </div>
                <div className="text-[9px] text-slate-500 mt-0.5">{card.stageBreakdown}</div>
                <div className="text-[10px] text-emerald-300/90 mt-0.5">{card.estimatedTime}</div>
              </button>
            );
          })}
        </div>

        {/* Pretrained Whole-Face Base Model (Catalog + Custom Drive Drop-Ins) */}
        <label className="text-[11px] text-slate-400 block space-y-1">
          <span>Pretrained Whole-Face Base Model (Auto-Cached or Drive Drop-In)</span>
          <select
            value={pretrainedModel}
            onChange={(e) => setPretrainedModel(e.target.value)}
            className="w-full bg-studio-bg border border-studio-border rounded-md px-2.5 py-1.5 text-xs text-slate-100"
          >
            {dflPretrained.length > 0 ? (
              dflPretrained.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label} ({m.source === "custom" ? "Custom Drive" : m.installed ? "Cached" : `~${m.size_mb_approx}MB`})
                </option>
              ))
            ) : (
              <>
                <option value="dfl_wf_224_fast">DFL WF 224 Fast (LIAE-UD)</option>
                <option value="dfl_wf_256_rtm">DFL WF 256 RTM (LIAE-UDT)</option>
                <option value="dfl_wf_320_cinema">DFL WF 320 Cinema (LIAE-UDT)</option>
              </>
            )}
          </select>
        </label>

        {/* SAEHD Tuning Controls */}
        <div className="bg-studio-bg border border-studio-border rounded-lg p-2.5 space-y-2 text-[11px]">
          <div className="grid grid-cols-2 gap-2.5">
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>True Face Power</span>
                <span className="font-mono">{trueFacePower.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.25}
                step={0.01}
                value={trueFacePower}
                onChange={(e) => setTrueFacePower(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            </label>
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>GAN Detail Power</span>
                <span className="font-mono">{ganPower.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.5}
                step={0.05}
                value={ganPower}
                onChange={(e) => setGanPower(Number(e.target.value))}
                className="w-full accent-emerald-400"
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-x-3 gap-y-1.5 text-slate-200">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={eyesMouthPrio}
                onChange={(e) => setEyesMouthPrio(e.target.checked)}
                className="accent-emerald-400"
              />
              <span>Eyes &amp; Mouth Priority</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={uniformYaw}
                onChange={(e) => setUniformYaw(e.target.checked)}
                className="accent-emerald-400"
              />
              <span>Uniform Yaw</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={useXseg}
                onChange={(e) => setUseXseg(e.target.checked)}
                className="accent-emerald-400"
              />
              <span>XSeg Masking</span>
            </label>
          </div>

          <div className="grid grid-cols-3 gap-2 pt-0.5">
            <label className="text-[11px] text-slate-400 space-y-1">
              <span>Color Mode</span>
              <select
                value={ctMode}
                onChange={(e) => setCtMode(e.target.value as typeof ctMode)}
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              >
                <option value="lct">LCT</option>
                <option value="sot">SOT</option>
                <option value="rct">RCT</option>
                <option value="mkl">MKL</option>
                <option value="none">None</option>
              </select>
            </label>
            <label className="text-[11px] text-slate-400 space-y-1">
              <span>Custom Steps</span>
              <input
                type="number"
                min={100}
                placeholder="Default"
                value={customSteps}
                onChange={(e) => setCustomSteps(e.target.value)}
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              />
            </label>
            <label className="text-[11px] text-slate-400 space-y-1">
              <span>Compute</span>
              <select
                value={target}
                onChange={(e) => setTarget(e.target.value as JobTarget)}
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              >
                <option value="aws">
                  AWS EC2 GPU {awsOnline ? "(Active Instance)" : "(Uses AWS Drawer Mode)"}
                </option>
                <option value="local">Local (CPU · ₱0)</option>
              </select>
            </label>
          </div>
        </div>

        <button
          type="button"
          disabled={submitting || !effectiveDatasetId || !trimCheck.valid}
          onClick={handleStart}
          className="w-full py-2 px-3 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
        >
          <Play className="w-3.5 h-3.5" />
          {submitting ? "Queuing DFL SAEHD Run..." : "Train Real DeepFaceLab WF Model (.dfm)"}
        </button>

        {error && <p className="text-xs text-rose-400">{error}</p>}
      </div>

      {/* Active Training Runs Monitor */}
      {runs.length > 0 && (
        <div className="border-t border-studio-border pt-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <label className="text-[11px] font-semibold text-slate-300 inline-flex items-center gap-1">
              <Activity className="w-3.5 h-3.5 text-sky-400" />
              DFL Run Monitor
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
                  {stageProg ? (
                    <>
                      Stage {stageProg.stage}: {stageProg.stageDone.toLocaleString()} /{" "}
                      {stageProg.stageTotal.toLocaleString()}
                    </>
                  ) : (
                    <>
                      Step {runDetail.current_step.toLocaleString()} /{" "}
                      {runDetail.target_steps.toLocaleString()}
                    </>
                  )}
                </span>
                <div className="flex items-center gap-1.5">
                  {runDetail.dfm_rel_path && (
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-semibold">
                      .dfm Ready
                    </span>
                  )}
                  <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 font-semibold">
                    Stage {runDetail.current_stage}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-200 capitalize">
                    {runDetail.status}
                  </span>
                </div>
              </div>

              {/* Active Stage Progress Bar + Overall A/B/C Total */}
              {stageProg && (
                <div className="space-y-1">
                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full bg-sky-400 transition-all duration-300"
                      style={{ width: `${Math.max(2, stageProg.stagePct)}%` }}
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-400 font-mono">
                    <span>
                      Stage {stageProg.stage} ({stageProg.stagePct}%)
                      {latestSps ? ` · ${latestSps.toFixed(2)} it/s` : ""}
                      {stageEtaSec !== null ? ` · Stage ETA ${formatDurationMMSS(stageEtaSec)}` : ""}
                    </span>
                    <span>
                      Total {runDetail.current_step.toLocaleString()} /{" "}
                      {runDetail.target_steps.toLocaleString()} ({stageProg.overallPct}%)
                    </span>
                  </div>
                </div>
              )}

              {/* Aligned Faceset Contact Sheet (cropped & rotated data_src + data_dst) */}
              {runDetail.aligned_gallery_rel_path && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10px] text-slate-400">
                    <span>Aligned Faceset Gallery (data_src &amp; data_dst)</span>
                    <span className="text-emerald-300">Cached in S3</span>
                  </div>
                  <img
                    src={`${api.assetUrl(project.project_id, runDetail.aligned_gallery_rel_path)}?t=${runDetail.updated_at}`}
                    alt="Aligned faceset contact sheet"
                    className="w-full rounded border border-studio-border bg-black"
                  />
                </div>
              )}

              {/* On-Demand S3 Artifact Pull (Aligned JPEGs + SAEHD Checkpoints) */}
              <div className="space-y-1">
                <button
                  type="button"
                  disabled={downloadingArtifacts}
                  onClick={handleDownloadArtifacts}
                  className="w-full py-1.5 px-2.5 rounded-md bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-studio-border text-slate-200 text-[11px] font-medium inline-flex items-center justify-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5 text-sky-400" />
                  {downloadingArtifacts
                    ? "Downloading Aligned Faces & Checkpoints from S3..."
                    : "Download Aligned & Checkpoint to Local"}
                </button>
                {downloadNote && <p className="text-[10px] text-emerald-300">{downloadNote}</p>}
              </div>

              {/* SVG Loss Curve */}
              {spark.path && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10px] text-slate-400">
                    <span>SAEHD Loss Curve ({runDetail.metrics.length} pts)</span>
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
                    <span>Live DFL 4-Col Preview (Src | Dst | Swap | Mask)</span>
                    <span className="font-mono text-slate-300">
                      {previewIdx + 1}/{Math.max(1, previewList.length)}
                    </span>
                  </div>
                  <img
                    src={`${api.assetUrl(project.project_id, activePreviewRel)}?t=${runDetail.current_step}`}
                    alt="DFL live preview grid"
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
              {canExtend && (
                <div className="border-t border-studio-border pt-2 space-y-2">
                  <p className="text-[11px] font-semibold text-slate-200 inline-flex items-center gap-1">
                    <RotateCw className="w-3 h-3 text-amber-400" />
                    Extend / Retrain Batch (Resume DFL Workspace)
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
                        <option value="C">Stage C (Fine Polish + Re-export .dfm)</option>
                        <option value="B">Stage B (Unwarp + True Face + GAN)</option>
                        <option value="auto">Auto Curriculum</option>
                        <option value="A">Stage A (Warp + Eyes/Mouth Lock)</option>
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
