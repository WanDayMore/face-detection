import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookmarkPlus,
  Cpu,
  Download,
  FastForward,
  Lock,
  Play,
  Plus,
  RefreshCw,
  RotateCw,
  Scissors,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DFLPretrainedItem,
  FaceCompatibilityReport,
  FinetuneMode,
  JobTarget,
  LibraryModelEntry,
  ProjectManifest,
  SourceDiversityReport,
  TracksIndex,
  TrainingPresetName,
  TrainingRunDetailResponse,
  TrainingRunMeta,
  TrimWindow,
} from "../types";
import {
  describeCompatibilityGrade,
  findActiveDatasetReport,
  findMatchingPretrainedForArchi,
  formatDflPretrainedMetaBadge,
  type TrainingMitigationPatch,
} from "../utils/compatibility";
import { DFLPretrainedImportModal } from "./DFLPretrainedImportModal";
import {
  buildLossSparklinePoints,
  clampTrimWindow,
  computeStageProgress,
  FINETUNE_PRESET_CARDS,
  formatDurationMMSS,
  MAX_V2_DURATION_SEC,
  TRAINING_PRESETS,
  validateTrimWindow,
} from "../utils/v2Studio";

export interface StartDFLTrainingPayload {
  track_id: number;
  source_dataset_id?: string | null;
  preset: TrainingPresetName;
  pretrained_model?: string;
  face_type?: "wf" | "f" | "head";
  archi?: "liae-ud" | "liae-udt" | "df-ud" | "df-udt";
  total_steps?: number;
  eyes_mouth_prio?: boolean;
  uniform_yaw?: boolean;
  true_face_power?: number;
  gan_power?: number;
  ct_mode?: "lct" | "rct" | "sot" | "mkl" | "none";
  use_xseg?: boolean;
  trim_window?: TrimWindow | null;
  target: JobTarget;
  base_run_project_id?: string | null;
  base_run_id?: string | null;
  inherit_base_src_aligned?: boolean;
  finetune_mode?: FinetuneMode;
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
  compatibilityReports?: FaceCompatibilityReport[];
  appliedMitigation?: { patch: TrainingMitigationPatch; nonce: number } | null;
  onApplyCompatibilityReport?: (report: FaceCompatibilityReport) => Promise<void>;
  onSelectTrackId?: (trackId: number) => void;
  onSelectRun: (runId: string) => void;
  onChangeTrimWindow: (trim: TrimWindow | null) => void;
  onStartTraining: (payload: StartDFLTrainingPayload) => Promise<void>;
  onExtendTraining: (runId: string, payload: ExtendDFLTrainingPayload) => Promise<void>;
  onRefreshRuns: () => Promise<void>;
  onWorkspaceMutated?: () => void | Promise<void>;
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
  compatibilityReports = [],
  appliedMitigation = null,
  onApplyCompatibilityReport,
  onSelectTrackId,
  onSelectRun,
  onChangeTrimWindow,
  onStartTraining,
  onExtendTraining,
  onRefreshRuns,
  onWorkspaceMutated,
}: TrainingStudioPanelProps) {
  const activeTracks = useMemo(
    () => (index?.tracks ?? []).filter((t) => !t.ignored),
    [index],
  );
  const [trackId, setTrackId] = useState<number>(activeTracks[0]?.track_id ?? 1);
  const [trainingMode, setTrainingMode] = useState<"fresh" | "finetune">("fresh");
  const [libraryModels, setLibraryModels] = useState<LibraryModelEntry[]>([]);
  const [selectedBaseModelId, setSelectedBaseModelId] = useState<string>("");
  const [finetuneMode, setFinetuneMode] = useState<Exclude<FinetuneMode, "none">>("same_target_new_scene");
  const [inheritBaseSrc, setInheritBaseSrc] = useState<boolean>(true);
  const [appendExtraSrc, setAppendExtraSrc] = useState<boolean>(false);
  const [preset, setPreset] = useState<TrainingPresetName>("dfl_wf_256_rtm");
  const [archi, setArchi] = useState<"liae-ud" | "liae-udt" | "df-ud" | "df-udt">("liae-udt");
  const [pretrainedModel, setPretrainedModel] = useState<string>("dfl_wf_256_rtm");
  const [customSteps, setCustomSteps] = useState<string>("");
  const [mitigationAppliedNote, setMitigationAppliedNote] = useState<string | null>(null);
  const [trueFacePower, setTrueFacePower] = useState<number>(0.01);
  const [ganPower, setGanPower] = useState<number>(0.1);
  const [eyesMouthPrio, setEyesMouthPrio] = useState<boolean>(true);
  const [uniformYaw, setUniformYaw] = useState<boolean>(true);
  const [useXseg, setUseXseg] = useState<boolean>(true);
  const [ctMode, setCtMode] = useState<"lct" | "rct" | "sot" | "mkl" | "none">("lct");
  const [target, setTarget] = useState<JobTarget>(awsOnline ? "aws" : "local");
  const [submitting, setSubmitting] = useState(false);
  const [savingToLib, setSavingToLib] = useState(false);
  const [importModalOpen, setImportModalOpen] = useState(false);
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

  const loadLibrary = async () => {
    try {
      const res = await api.listModelLibrary();
      setLibraryModels(res.models);
    } catch {
      // Non-fatal
    }
  };

  useEffect(() => {
    loadLibrary();
  }, [project.project_id]);

  const finetunableModels = useMemo(
    () => libraryModels.filter((m) => m.can_finetune && m.base_project_id && m.base_run_id),
    [libraryModels],
  );
  const inferenceOnlyModels = useMemo(
    () => libraryModels.filter((m) => !m.can_finetune && m.has_dfm),
    [libraryModels],
  );

  useEffect(() => {
    if (
      finetunableModels.length > 0 &&
      !finetunableModels.some((m) => m.model_id === selectedBaseModelId)
    ) {
      setSelectedBaseModelId(finetunableModels[0].model_id);
    }
  }, [finetunableModels, selectedBaseModelId]);

  const selectedBaseModel =
    finetunableModels.find((m) => m.model_id === selectedBaseModelId) ?? null;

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

  const selectedPretrainedItem = useMemo(
    () =>
      pretrainedModel && pretrainedModel !== "scratch"
        ? (dflPretrained.find((m) => m.key === pretrainedModel) ?? null)
        : null,
    [dflPretrained, pretrainedModel],
  );

  const handleSelectPreset = (nextPreset: TrainingPresetName) => {
    setPreset(nextPreset);
    const presetMeta = TRAINING_PRESETS.find((p) => p.id === nextPreset);
    const nextArchi = (presetMeta?.archi ?? "liae-udt") as "liae-ud" | "liae-udt";
    setArchi(nextArchi);
    setPretrainedModel(nextPreset);
  };

  const handleSelectArchi = (nextArchi: "liae-ud" | "liae-udt" | "df-ud" | "df-udt") => {
    setArchi(nextArchi);
    const matched = findMatchingPretrainedForArchi(nextArchi, dflPretrained, preset);
    setPretrainedModel(matched);
    if (nextArchi.startsWith("df")) {
      if (trueFacePower <= 0) setTrueFacePower(0.01);
      if (matched === "scratch" && !customSteps.trim()) setCustomSteps("80000");
    }
  };

  const handleSelectPretrained = (nextKey: string) => {
    setPretrainedModel(nextKey);
    if (nextKey === "scratch") return;
    const picked = dflPretrained.find((m) => m.key === nextKey);
    if (!picked) return;
    const normArchi = picked.archi.toLowerCase();
    if (
      normArchi === "liae-ud" ||
      normArchi === "liae-udt" ||
      normArchi === "df-ud" ||
      normArchi === "df-udt"
    ) {
      setArchi(normArchi);
      if (normArchi.startsWith("df") && trueFacePower <= 0) {
        setTrueFacePower(0.01);
      }
    }
  };

  const handleImportedPretrained = async (imported: DFLPretrainedItem) => {
    await onWorkspaceMutated?.();
    const normArchi = imported.archi.toLowerCase();
    if (
      normArchi === "liae-ud" ||
      normArchi === "liae-udt" ||
      normArchi === "df-ud" ||
      normArchi === "df-udt"
    ) {
      setArchi(normArchi);
      if (normArchi.startsWith("df") && trueFacePower <= 0) {
        setTrueFacePower(0.01);
      }
    }
    setPretrainedModel(imported.key);
    setImportModalOpen(false);
  };

  useEffect(() => {
    if (!appliedMitigation) return;
    const p = appliedMitigation.patch;
    setTrainingMode("fresh");
    setArchi(p.archi);
    setPretrainedModel(p.pretrainedModel);
    setTrueFacePower(p.trueFacePower);
    setCtMode(p.ctMode);
    if (p.customSteps) setCustomSteps(p.customSteps);
    setMitigationAppliedNote(p.summary);
  }, [appliedMitigation]);

  const activeCompatReport = useMemo(
    () => findActiveDatasetReport(compatibilityReports, effectiveDatasetId, trackId),
    [compatibilityReports, effectiveDatasetId, trackId],
  );

  const canStartTraining =
    trimCheck.valid &&
    (trainingMode === "fresh"
      ? Boolean(effectiveDatasetId)
      : Boolean(
          selectedBaseModel &&
            ((inheritBaseSrc && selectedBaseModel.has_inherited_src_aligned) || effectiveDatasetId),
        ));

  const handleStart = async () => {
    if (!trimCheck.valid) {
      setError(trimCheck.error ?? "Invalid trim window.");
      return;
    }
    if (trainingMode === "fresh") {
      if (!effectiveDatasetId) {
        setError("Upload or select a Source Identity dataset above first.");
        return;
      }
    } else {
      if (!selectedBaseModel || !selectedBaseModel.base_project_id || !selectedBaseModel.base_run_id) {
        setError("Select a fine-tunable base model (with SAEHD checkpoint) first.");
        return;
      }
      if (!inheritBaseSrc && !effectiveDatasetId) {
        setError("Enable 'Inherit source faces' or select a Source Identity dataset above.");
        return;
      }
    }
    setSubmitting(true);
    setError(null);
    try {
      const parsedSteps = customSteps.trim() ? Number(customSteps) : undefined;
      const validSteps =
        parsedSteps && Number.isFinite(parsedSteps) && parsedSteps > 0 ? parsedSteps : undefined;
      if (trainingMode === "finetune" && selectedBaseModel) {
        const sendDatasetId =
          !inheritBaseSrc || appendExtraSrc ? effectiveDatasetId : null;
        await onStartTraining({
          track_id: trackId,
          source_dataset_id: sendDatasetId,
          preset,
          total_steps: validSteps,
          eyes_mouth_prio: eyesMouthPrio,
          uniform_yaw: uniformYaw,
          true_face_power: trueFacePower,
          gan_power: ganPower,
          ct_mode: ctMode,
          use_xseg: useXseg,
          trim_window: trimWindow,
          target,
          base_run_project_id: selectedBaseModel.base_project_id,
          base_run_id: selectedBaseModel.base_run_id,
          inherit_base_src_aligned: inheritBaseSrc,
          finetune_mode: finetuneMode,
        });
      } else {
        const effFaceType =
          selectedPretrainedItem &&
          (selectedPretrainedItem.face_type === "wf" ||
            selectedPretrainedItem.face_type === "f" ||
            selectedPretrainedItem.face_type === "head")
            ? selectedPretrainedItem.face_type
            : "wf";
        await onStartTraining({
          track_id: trackId,
          source_dataset_id: effectiveDatasetId!,
          preset,
          pretrained_model: pretrainedModel,
          face_type: effFaceType,
          archi,
          total_steps: validSteps,
          eyes_mouth_prio: eyesMouthPrio,
          uniform_yaw: uniformYaw,
          true_face_power: trueFacePower,
          gan_power: ganPower,
          ct_mode: ctMode,
          use_xseg: useXseg,
          trim_window: trimWindow,
          target,
        });
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSaveRunToLibrary = async () => {
    if (!runDetail) return;
    const defaultName = `${project.name} · ${runDetail.config.archi.toUpperCase()} ${runDetail.config.resolution}px ${runDetail.config.face_type.toUpperCase()}`;
    const chosen = window.prompt("Save this trained model to the Shared Model Library as:", defaultName);
    if (!chosen || !chosen.trim()) return;
    setSavingToLib(true);
    setDownloadNote(null);
    setError(null);
    try {
      const saved = await api.saveRunToLibrary({
        project_id: project.project_id,
        run_id: runDetail.run_id,
        name: chosen.trim(),
      });
      await loadLibrary();
      setDownloadNote(`Saved "${saved.name}" to Shared Model Library for reuse on other videos.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingToLib(false);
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
          onClick={() => {
            onRefreshRuns();
            loadLibrary();
          }}
          title="Refresh training runs & model library"
          className="p-1 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
        >
          <RefreshCw className="w-3 h-3" />
        </button>
      </div>

      {/* V4.4 Training Mode Toggle: New Training vs Fast Cross-Video Fine-Tune */}
      <div className="inline-flex w-full rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
        <button
          type="button"
          onClick={() => setTrainingMode("fresh")}
          className={`flex-1 py-1.5 px-2 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
            trainingMode === "fresh"
              ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <Sparkles className="w-3 h-3" />
          New Training (Pretrained)
        </button>
        <button
          type="button"
          onClick={() => setTrainingMode("finetune")}
          className={`flex-1 py-1.5 px-2 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
            trainingMode === "finetune"
              ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <FastForward className="w-3 h-3" />
          Fast Fine-Tune ({finetunableModels.length})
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
          onChange={(e) => {
            const nextId = Number(e.target.value);
            setTrackId(nextId);
            onSelectTrackId?.(nextId);
          }}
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

        {trainingMode === "fresh" ? (
          <>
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

            {/* Architecture Override (LIAE-UDT vs DF-UDT) & Pretrained Base Model */}
            <div className="grid grid-cols-2 gap-2">
              <label className="text-[11px] text-slate-400 block space-y-1">
                <span>Architecture</span>
                <select
                  value={archi}
                  onChange={(e) => handleSelectArchi(e.target.value as typeof archi)}
                  className="w-full bg-studio-bg border border-studio-border rounded-md px-2 py-1.5 text-xs text-slate-100"
                >
                  <option value="liae-udt">LIAE-UDT (Seamless · Default)</option>
                  <option value="liae-ud">LIAE-UD (Fast · 224)</option>
                  <option value="df-udt">DF-UDT (Preserves Ref Eye/Bone Ratios)</option>
                  <option value="df-ud">DF-UD (Lighter DF)</option>
                </select>
              </label>

              <div className="text-[11px] text-slate-400 space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <span>Pretrained Base</span>
                  <button
                    type="button"
                    onClick={() => setImportModalOpen(true)}
                    className="inline-flex items-center gap-0.5 text-[10px] font-medium text-indigo-300 hover:text-indigo-200"
                  >
                    <Plus className="w-3 h-3" />
                    Import .zip / Folder
                  </button>
                </div>
                <select
                  value={pretrainedModel}
                  onChange={(e) => handleSelectPretrained(e.target.value)}
                  className="w-full bg-studio-bg border border-studio-border rounded-md px-2 py-1.5 text-xs text-slate-100"
                >
                  <option value="scratch">From Scratch (No Pretrained · ~80k steps)</option>
                  {dflPretrained.length > 0 ? (
                    <>
                      <optgroup label={`Matching ${archi.toUpperCase()} Bases`}>
                        {dflPretrained
                          .filter((m) =>
                            archi.startsWith("df")
                              ? m.archi.toLowerCase().startsWith("df")
                              : !m.archi.toLowerCase().startsWith("df"),
                          )
                          .map((m) => (
                            <option key={m.key} value={m.key}>
                              {m.label} ({m.resolution}px {m.face_type.toUpperCase()} ·{" "}
                              {m.source === "custom"
                                ? "Imported"
                                : m.installed
                                  ? "Cached"
                                  : `~${m.size_mb_approx}MB`}
                              )
                            </option>
                          ))}
                      </optgroup>
                      {dflPretrained.some((m) =>
                        archi.startsWith("df")
                          ? !m.archi.toLowerCase().startsWith("df")
                          : m.archi.toLowerCase().startsWith("df"),
                      ) && (
                        <optgroup label="Other Architecture (Auto-Switches)">
                          {dflPretrained
                            .filter((m) =>
                              archi.startsWith("df")
                                ? !m.archi.toLowerCase().startsWith("df")
                                : m.archi.toLowerCase().startsWith("df"),
                            )
                            .map((m) => (
                              <option key={m.key} value={m.key}>
                                {m.label} ({m.archi.toUpperCase()} · {m.resolution}px{" "}
                                {m.face_type.toUpperCase()})
                              </option>
                            ))}
                        </optgroup>
                      )}
                    </>
                  ) : (
                    !archi.startsWith("df") && (
                      <>
                        <option value="dfl_wf_224_fast">DFL WF 224 Fast (LIAE-UD)</option>
                        <option value="dfl_wf_256_rtm">DFL WF 256 RTM (LIAE-UDT)</option>
                        <option value="dfl_wf_320_cinema">DFL WF 320 Cinema (LIAE-UDT)</option>
                      </>
                    )
                  )}
                </select>
              </div>
            </div>

            {selectedPretrainedItem && (
              <div className="flex flex-wrap items-center justify-between gap-1.5 px-2 py-1.5 rounded-md bg-slate-900/80 border border-slate-700/80 text-[10px]">
                <span className="inline-flex items-center gap-1 text-slate-200 font-mono">
                  <Lock className="w-3 h-3 text-indigo-400 shrink-0" />
                  Locked to Pretrained: {formatDflPretrainedMetaBadge(selectedPretrainedItem)}
                </span>
                {selectedPretrainedItem.face_type === "f" && (
                  <span className="text-amber-300">
                    Full-Face (brows→chin) · import WF 320/224 for forehead
                  </span>
                )}
              </div>
            )}

            {archi.startsWith("df") && (
              <div className="p-2 rounded-md bg-indigo-500/10 border border-indigo-500/35 text-[10px] text-indigo-200 leading-snug">
                <strong>DF-UDT active:</strong> Uses separate SRC/DST decoders + <code>true_face_power</code> to preserve the reference&apos;s real eye size and skull ratios.{" "}
                {pretrainedModel === "scratch" ? (
                  <span>
                    Training from scratch (~80,000 steps) — select <strong>DF-UDT 256 Full-Face</strong> or click{" "}
                    <strong>+ Import .zip / Folder</strong> to load a DeepfakeVFX WF 320 / 224 base.
                  </span>
                ) : selectedPretrainedItem?.source === "custom" ? (
                  <span>Custom imported base will auto-sync to S3 at ₱0 before EC2 starts.</span>
                ) : null}
              </div>
            )}
          </>
        ) : (
          <div className="bg-sky-950/20 border border-sky-500/35 rounded-lg p-2.5 space-y-2.5 text-xs">
            <label className="text-[11px] text-sky-200 block space-y-1">
              <span>Warm-Start From Existing Trained Model (SAEHD Checkpoint)</span>
              <select
                value={selectedBaseModelId}
                onChange={(e) => setSelectedBaseModelId(e.target.value)}
                className="w-full bg-studio-bg border border-studio-border rounded-md px-2.5 py-1.5 text-xs text-slate-100"
              >
                {finetunableModels.length === 0 ? (
                  <option value="">No fine-tunable SAEHD checkpoints found yet</option>
                ) : (
                  <optgroup label="Fine-Tunable Models (SAEHD Checkpoint Available)">
                    {finetunableModels.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.name} ({m.resolution ?? 256}px · {(m.archi ?? "liae-udt").toUpperCase()} · {m.steps_trained.toLocaleString()} steps)
                      </option>
                    ))}
                  </optgroup>
                )}
                {inferenceOnlyModels.length > 0 && (
                  <optgroup label="Inference-Only .dfm (Use directly in Step 3 Merge)">
                    {inferenceOnlyModels.map((m) => (
                      <option key={m.model_id} value={m.model_id} disabled>
                        {m.name} — Inference-only .dfm (cannot fine-tune)
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </label>

            {selectedBaseModel && (
              <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                <span className="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-200 font-mono">
                  Locked: {selectedBaseModel.resolution ?? 256}px · {(selectedBaseModel.archi ?? "liae-udt").toUpperCase()} · {(selectedBaseModel.face_type ?? "wf").toUpperCase()}
                </span>
                {selectedBaseModel.has_inherited_src_aligned && (
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/35 text-emerald-300">
                    data_src/aligned ready in S3/local
                  </span>
                )}
              </div>
            )}

            {/* Two Smart Adaptation Presets */}
            <div className="grid grid-cols-2 gap-1.5">
              {FINETUNE_PRESET_CARDS.map((card) => {
                const active = finetuneMode === card.id;
                return (
                  <button
                    key={card.id}
                    type="button"
                    onClick={() => setFinetuneMode(card.id)}
                    className={`text-left p-2 rounded-lg border transition ${
                      active
                        ? "bg-sky-500/20 border-sky-400 text-white"
                        : "bg-studio-bg border-studio-border text-slate-300 hover:border-slate-600"
                    }`}
                  >
                    <div className="text-[11px] font-semibold">{card.label}</div>
                    <div className="text-[10px] text-sky-300 mt-0.5">
                      {card.steps.toLocaleString()} steps ({card.stageBreakdown})
                    </div>
                    <div className="text-[9px] text-slate-400 mt-0.5">{card.estimatedTime}</div>
                  </button>
                );
              })}
            </div>

            <div className="space-y-1.5 text-[11px] text-slate-200">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={inheritBaseSrc}
                  onChange={(e) => setInheritBaseSrc(e.target.checked)}
                  className="accent-sky-400"
                />
                <span>Inherit source faces (<code>data_src/aligned</code>) from base model — skip source re-upload</span>
              </label>
              {inheritBaseSrc && datasets.length > 0 && (
                <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-300 pl-4 block">
                  <input
                    type="checkbox"
                    checked={appendExtraSrc}
                    onChange={(e) => setAppendExtraSrc(e.target.checked)}
                    className="accent-sky-400"
                  />
                  <span>Also merge extra source photos/videos from this project&apos;s selected dataset</span>
                </label>
              )}
              <p className="text-[10px] text-slate-400 leading-snug">
                Copies base SAEHD weights into this project&apos;s isolated workspace (never modifies the original model) and extracts only this new video&apos;s target faces.
              </p>
            </div>
          </div>
        )}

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

        {/* Inline Non-Blocking Compatibility Advisory Banner */}
        {trainingMode === "fresh" &&
          activeCompatReport &&
          (activeCompatReport.grade === "moderate" || activeCompatReport.grade === "high_risk") && (
            <div
              className={`p-2.5 rounded-lg border text-[11px] space-y-1.5 ${
                activeCompatReport.grade === "high_risk"
                  ? "bg-rose-500/10 border-rose-500/45 text-rose-200"
                  : "bg-amber-500/10 border-amber-500/45 text-amber-200"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-start gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <div>
                    <div className="font-semibold">
                      Compatibility {activeCompatReport.overall_score.toFixed(0)}/100 ·{" "}
                      {describeCompatibilityGrade(activeCompatReport.grade).label}
                    </div>
                    <p className="text-[10px] opacity-90 leading-snug mt-0.5">
                      {activeCompatReport.third_person_risk_summary}
                    </p>
                  </div>
                </div>
              </div>
              {onApplyCompatibilityReport && archi !== activeCompatReport.mitigation.recommended_archi && (
                <button
                  type="button"
                  onClick={() => onApplyCompatibilityReport(activeCompatReport)}
                  className="px-2.5 py-1 rounded bg-indigo-500 hover:bg-indigo-400 text-white font-semibold text-[10px] transition"
                >
                  Apply Recommended ({activeCompatReport.mitigation.recommended_archi.toUpperCase()} + Merge VFX)
                </button>
              )}
            </div>
          )}

        {mitigationAppliedNote && (
          <div className="px-2.5 py-1.5 rounded-md bg-indigo-500/10 border border-indigo-500/35 text-[10px] text-indigo-200">
            Applied compatibility tuning: {mitigationAppliedNote}
          </div>
        )}

        <button
          type="button"
          disabled={submitting || !canStartTraining}
          onClick={handleStart}
          className={`w-full py-2 px-3 rounded-lg disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition ${
            trainingMode === "finetune"
              ? "bg-sky-400 hover:bg-sky-300"
              : "bg-emerald-500 hover:bg-emerald-400"
          }`}
        >
          {trainingMode === "finetune" ? (
            <FastForward className="w-3.5 h-3.5" />
          ) : (
            <Play className="w-3.5 h-3.5" />
          )}
          {submitting
            ? "Queuing DFL SAEHD Run..."
            : trainingMode === "finetune"
              ? `Start Fast Fine-Tune (${finetuneMode === "same_target_new_scene" ? "8k" : "15k"} Steps)`
              : "Train Real DeepFaceLab WF Model (.dfm)"}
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
                  {r.run_id} (T#{r.track_id} · {r.config.archi.toUpperCase()} {r.config.resolution}px {r.config.face_type.toUpperCase()} · {r.status})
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

              {/* On-Demand S3 Artifact Pull & Save to Shared Model Library */}
              <div className="space-y-1.5">
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    disabled={downloadingArtifacts}
                    onClick={handleDownloadArtifacts}
                    className="py-1.5 px-2 rounded-md bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-studio-border text-slate-200 text-[11px] font-medium inline-flex items-center justify-center gap-1"
                  >
                    <Download className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                    <span className="truncate">
                      {downloadingArtifacts ? "Syncing S3..." : "Pull S3 Ckpt"}
                    </span>
                  </button>
                  <button
                    type="button"
                    disabled={savingToLib || (!runDetail.dfm_rel_path && runDetail.current_step === 0)}
                    onClick={handleSaveRunToLibrary}
                    className="py-1.5 px-2 rounded-md bg-emerald-500/15 hover:bg-emerald-500/25 disabled:opacity-45 border border-emerald-500/35 text-emerald-200 text-[11px] font-medium inline-flex items-center justify-center gap-1"
                  >
                    <BookmarkPlus className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    <span className="truncate">
                      {savingToLib ? "Saving..." : "Save to Library"}
                    </span>
                  </button>
                </div>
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

      <DFLPretrainedImportModal
        open={importModalOpen}
        onClose={() => setImportModalOpen(false)}
        onImported={handleImportedPretrained}
      />
    </section>
  );
}
