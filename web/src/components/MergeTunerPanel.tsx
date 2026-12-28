import { useEffect, useMemo, useRef, useState } from "react";
import {
  BookmarkPlus,
  ChevronLeft,
  ChevronRight,
  Eye,
  Film,
  Sliders,
  Sparkles,
  Upload,
  Wand2,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import type {
  JobTarget,
  LibraryModelEntry,
  MergePreviewItem,
  ProjectManifest,
  TracksIndex,
  TrackSwapAssignment,
  TrainingRunMeta,
  TrimWindow,
  VFXBlendConfig,
} from "../types";
import { CROSS_VIDEO_VFX_CONFIG, DEFAULT_VFX_CONFIG, validateTrimWindow } from "../utils/v2Studio";

interface MergeTunerPanelProps {
  project: ProjectManifest;
  index: TracksIndex | null;
  runs: TrainingRunMeta[];
  trimWindow: TrimWindow | null;
  awsOnline: boolean;
  onQueueFinalRender: (
    target: JobTarget,
    assignments: TrackSwapAssignment[],
    vfxConfig: VFXBlendConfig,
    trimWindow: TrimWindow | null,
  ) => Promise<void>;
  onOpenJobs: () => void;
}

export function MergeTunerPanel({
  project,
  index,
  runs,
  trimWindow,
  awsOnline,
  onQueueFinalRender,
  onOpenJobs,
}: MergeTunerPanelProps) {
  const readyRuns = useMemo(
    () => runs.filter((r) => Boolean(r.dfm_rel_path || r.inference_rel_path)),
    [runs],
  );
  const activeTracks = useMemo(
    () => (index?.tracks ?? []).filter((t) => !t.ignored),
    [index],
  );

  const [libraryModels, setLibraryModels] = useState<LibraryModelEntry[]>([]);
  const [selectedModelKey, setSelectedModelKey] = useState<string>(
    readyRuns[0] ? `local:${readyRuns[0].run_id}` : "",
  );
  const [trackId, setTrackId] = useState<number>(
    readyRuns[0]?.track_id ?? activeTracks[0]?.track_id ?? 1,
  );
  const [uploadingDfm, setUploadingDfm] = useState(false);
  const [savingToLib, setSavingToLib] = useState(false);
  const dfmFileInputRef = useRef<HTMLInputElement | null>(null);
  const [vfx, setVfx] = useState<VFXBlendConfig>(() => ({
    ...DEFAULT_VFX_CONFIG,
    ...(project.recommended_vfx_config ?? {}),
  }));
  const [target, setTarget] = useState<JobTarget>(awsOnline ? "aws" : "local");
  const [previews, setPreviews] = useState<MergePreviewItem[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [previewMode, setPreviewMode] = useState<"compare" | "mask_debug">("compare");
  const [previewBusy, setPreviewBusy] = useState(false);
  const [renderBusy, setRenderBusy] = useState(false);
  const [cacheBust, setCacheBust] = useState(0);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const reusableDfmEntries = useMemo(
    () =>
      libraryModels.filter(
        (m) =>
          m.has_dfm &&
          Boolean(m.dfm_workspace_rel_path) &&
          !(m.source_kind === "project_run" && m.base_project_id === project.project_id),
      ),
    [libraryModels, project.project_id],
  );

  const refreshLibrary = async () => {
    try {
      const res = await api.listModelLibrary();
      setLibraryModels(res.models);
    } catch {
      // Non-fatal
    }
  };

  useEffect(() => {
    refreshLibrary();
  }, [project.project_id]);

  useEffect(() => {
    if (project.recommended_vfx_config) {
      setVfx((prev) => ({ ...prev, ...project.recommended_vfx_config }));
      setStatusMsg(
        `Applied compatibility VFX tuning (CT=${project.recommended_vfx_config.color_transfer_mode.toUpperCase()}, LaMa jaw=${project.recommended_vfx_config.jaw_inpaint_dilate_px}px, relight=${Math.round(project.recommended_vfx_config.directional_relight_strength * 100)}%).`,
      );
    }
  }, [project.recommended_vfx_config]);

  useEffect(() => {
    if (selectedModelKey) {
      if (selectedModelKey.startsWith("local:")) {
        const rid = selectedModelKey.slice("local:".length);
        if (readyRuns.some((r) => r.run_id === rid)) return;
      } else if (selectedModelKey.startsWith("lib:")) {
        const mid = selectedModelKey.slice("lib:".length);
        if (reusableDfmEntries.some((m) => m.model_id === mid)) return;
      }
    }
    if (readyRuns.length > 0) {
      setSelectedModelKey(`local:${readyRuns[0].run_id}`);
      setTrackId(readyRuns[0].track_id);
    } else if (reusableDfmEntries.length > 0) {
      setSelectedModelKey(`lib:${reusableDfmEntries[0].model_id}`);
    }
  }, [readyRuns, reusableDfmEntries, selectedModelKey]);

  useEffect(() => {
    if (activeTracks.length > 0 && !activeTracks.some((t) => t.track_id === trackId)) {
      setTrackId(activeTracks[0].track_id);
    }
  }, [activeTracks, trackId]);

  useEffect(() => {
    let cancelled = false;
    api
      .listMergePreviews(project.project_id)
      .then((res) => {
        if (!cancelled) {
          setPreviews(res.previews);
          setActiveIdx(0);
        }
      })
      .catch(() => {
        // Ignore if none exist yet
      });
    return () => {
      cancelled = true;
    };
  }, [project.project_id]);

  const activeLocalRun = selectedModelKey.startsWith("local:")
    ? readyRuns.find((r) => r.run_id === selectedModelKey.slice("local:".length)) ?? null
    : null;
  const activeLibraryModel = selectedModelKey.startsWith("lib:")
    ? reusableDfmEntries.find((m) => m.model_id === selectedModelKey.slice("lib:".length)) ?? null
    : null;
  const activeModelPath = activeLocalRun
    ? (activeLocalRun.dfm_rel_path ?? activeLocalRun.inference_rel_path ?? null)
    : (activeLibraryModel?.dfm_workspace_rel_path ?? null);
  const isCrossVideoModel = Boolean(activeLibraryModel);
  const hasSelectedModel = Boolean(activeModelPath);
  const trimCheck = validateTrimWindow(project.video.duration_sec, trimWindow);

  const handleUploadDfm = async (file: File) => {
    setUploadingDfm(true);
    setError(null);
    setStatusMsg(null);
    try {
      const cleanName = file.name.replace(/\.dfm$/i, "") || "Uploaded DFM";
      const created = await api.uploadDfmToLibrary(file, cleanName);
      await refreshLibrary();
      setSelectedModelKey(`lib:${created.model_id}`);
      setStatusMsg(`Uploaded "${created.name}" to Shared Model Library — ready for instant Merge.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadingDfm(false);
    }
  };

  const handleSaveCurrentRunToLibrary = async () => {
    if (!activeLocalRun) return;
    const defaultName = `${project.name} · ${activeLocalRun.config.preset}`;
    const chosen = window.prompt("Save this trained model to the Shared Model Library as:", defaultName);
    if (!chosen || !chosen.trim()) return;
    setSavingToLib(true);
    setError(null);
    setStatusMsg(null);
    try {
      const saved = await api.saveRunToLibrary({
        project_id: project.project_id,
        run_id: activeLocalRun.run_id,
        name: chosen.trim(),
      });
      await refreshLibrary();
      setStatusMsg(`Saved "${saved.name}" to Shared Model Library for cross-video reuse.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingToLib(false);
    }
  };

  const buildAssignments = (): TrackSwapAssignment[] => {
    if (!activeModelPath) return [];
    return [
      {
        track_id: trackId,
        enabled: true,
        mode: "trained_model",
        ref_set_id: null,
        trained_backend: "dfm",
        trained_model_path: activeModelPath,
      },
    ];
  };

  const handleRenderSamples = async (runOnAws: boolean) => {
    const assigns = buildAssignments();
    if (assigns.length === 0) {
      setError("Complete at least one Real DeepFaceLab (.dfm) training run in Step 2 first.");
      return;
    }
    setPreviewBusy(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.renderMergePreview(project.project_id, {
        assignments: assigns,
        vfx_config: vfx,
        trim_window: trimWindow,
        num_samples: 6,
        target: runOnAws ? "aws" : "local",
        sync: !runOnAws,
      });
      if (res.mode === "sync" && res.previews) {
        setPreviews(res.previews);
        setActiveIdx(0);
        setCacheBust((v) => v + 1);
        setStatusMsg(`Rendered ${res.previews.length} tuned VFX + LaMa sample frame(s).`);
      } else {
        setStatusMsg("Queued sample preview render on AWS EC2 GPU — refresh previews when job finishes.");
        onOpenJobs();
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewBusy(false);
    }
  };

  const handleFinalRender = async () => {
    const assigns = buildAssignments();
    if (assigns.length === 0) {
      setError("Select an exported DeepFaceLive (.dfm) model run first.");
      return;
    }
    if (!trimCheck.valid) {
      setError(trimCheck.error ?? "Trim window exceeds 5:00 cap.");
      return;
    }
    setRenderBusy(true);
    setError(null);
    try {
      await onQueueFinalRender(target, assigns, vfx, trimWindow);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRenderBusy(false);
    }
  };

  const currentPreview = previews[activeIdx] ?? null;
  const hasMaskDebug = Boolean(currentPreview?.mask_debug_rel_path);
  const showingMaskDebug = previewMode === "mask_debug" && hasMaskDebug;
  const currentPreviewSrc = currentPreview
    ? showingMaskDebug && currentPreview.mask_debug_rel_path
      ? currentPreview.mask_debug_rel_path
      : currentPreview.compare_rel_path
    : null;

  return (
    <div className="space-y-3">
      {/* Exported DFL .dfm Model Selector (This Project + Shared Library + Upload) */}
      <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-emerald-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              DeepFaceLive (.dfm) Model Selection
            </h3>
          </div>
          <div className="flex items-center gap-1.5">
            {activeLocalRun && (
              <button
                type="button"
                disabled={savingToLib}
                onClick={handleSaveCurrentRunToLibrary}
                title="Bookmark this trained model for reuse across other videos"
                className="px-2 py-0.5 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-[10px] text-emerald-300 inline-flex items-center gap-1"
              >
                <BookmarkPlus className="w-3 h-3" />
                {savingToLib ? "Saving..." : "Save to Library"}
              </button>
            )}
            <input
              ref={dfmFileInputRef}
              type="file"
              accept=".dfm"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadDfm(f);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={uploadingDfm}
              onClick={() => dfmFileInputRef.current?.click()}
              className="px-2 py-0.5 rounded bg-studio-bg hover:bg-slate-800 border border-sky-500/40 text-[10px] text-sky-300 inline-flex items-center gap-1"
            >
              <Upload className="w-3 h-3" />
              {uploadingDfm ? "Uploading..." : "Upload .dfm"}
            </button>
          </div>
        </div>

        {readyRuns.length === 0 && reusableDfmEntries.length === 0 ? (
          <p className="text-xs text-amber-300/90 bg-amber-950/30 border border-amber-500/30 rounded-md p-2.5">
            No exported <code>model.dfm</code> yet. Train a subject in Step 2, click <strong>Upload .dfm</strong> above,
            or switch to Fast Draft (<code>inswapper_128</code>).
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2">
            <label className="text-[11px] text-slate-400 space-y-1">
              <span>Trained DFL .dfm Model (This Project or Shared Library)</span>
              <select
                value={selectedModelKey}
                onChange={(e) => {
                  const key = e.target.value;
                  setSelectedModelKey(key);
                  if (key.startsWith("local:")) {
                    const found = readyRuns.find((r) => r.run_id === key.slice("local:".length));
                    if (found) setTrackId(found.track_id);
                  }
                }}
                className="w-full bg-studio-bg border border-studio-border rounded px-2.5 py-1.5 text-xs text-slate-100"
              >
                {readyRuns.length > 0 && (
                  <optgroup label="This Project's .dfm Models">
                    {readyRuns.map((r) => (
                      <option key={`local:${r.run_id}`} value={`local:${r.run_id}`}>
                        {r.run_id} — {r.config.preset} ({r.current_step.toLocaleString()} steps · Track #{r.track_id})
                      </option>
                    ))}
                  </optgroup>
                )}
                {reusableDfmEntries.length > 0 && (
                  <optgroup label="Shared Model Library & Other Projects (.dfm)">
                    {reusableDfmEntries.map((m) => (
                      <option key={`lib:${m.model_id}`} value={`lib:${m.model_id}`}>
                        {m.name}
                        {m.resolution ? ` (${m.resolution}px)` : ""}
                        {m.source_kind === "library_uploaded"
                          ? " [External .dfm]"
                          : m.can_finetune
                            ? ` [${m.steps_trained.toLocaleString()} steps]`
                            : " [.dfm]"}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </label>

            {isCrossVideoModel && (
              <div className="space-y-2 rounded-md bg-sky-950/25 border border-sky-500/35 p-2 text-[11px]">
                <label className="block space-y-1 text-slate-300">
                  <span>Apply Cross-Video .dfm to Track</span>
                  <select
                    value={trackId}
                    onChange={(e) => setTrackId(Number(e.target.value))}
                    className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
                  >
                    {activeTracks.length > 0 ? (
                      activeTracks.map((t) => (
                        <option key={t.track_id} value={t.track_id}>
                          Track #{t.track_id} — {t.label} ({t.frame_count} frames)
                        </option>
                      ))
                    ) : (
                      <option value={trackId}>Track #{trackId}</option>
                    )}
                  </select>
                </label>
                <p className="text-[10px] text-sky-200/90 leading-snug">
                  Reusing a <code>.dfm</code> trained on another video (₱0 training). Click{" "}
                  <strong>Cross-Video Compensation</strong> below to boost SOT color transfer, directional relighting &amp; jaw inpainting — or run a 15-min <strong>Fast Fine-Tune</strong> in Step 2 if angles/expressions differ.
                </p>
              </div>
            )}
          </div>
        )}
      </section>

      {/* 6-Frame Before/After Sample Viewer */}
      <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Eye className="w-4 h-4 text-sky-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              Sample-Frame Merge Viewer ({previews.length} frames)
            </h3>
          </div>
          <div className="flex items-center gap-1.5">
            {currentPreview && (
              <div className="inline-flex rounded-md bg-studio-bg p-0.5 border border-studio-border text-[10px]">
                <button
                  type="button"
                  onClick={() => setPreviewMode("compare")}
                  className={`px-2 py-0.5 rounded font-medium transition ${
                    !showingMaskDebug
                      ? "bg-sky-500 text-slate-950"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  Compare
                </button>
                <button
                  type="button"
                  disabled={!hasMaskDebug}
                  title={
                    hasMaskDebug
                      ? "Inspect green swap region vs crisp red protected occluder cutouts"
                      : "Re-render 6-frame preview to generate mask debug overlays"
                  }
                  onClick={() => setPreviewMode("mask_debug")}
                  className={`px-2 py-0.5 rounded font-medium transition disabled:opacity-40 ${
                    showingMaskDebug
                      ? "bg-rose-500 text-slate-950"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  Mask Debug
                </button>
              </div>
            )}
            {previews.length > 1 && (
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setActiveIdx((i) => (i - 1 + previews.length) % previews.length)}
                  className="p-1 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-200"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <span className="text-[11px] font-mono text-slate-300 px-1">
                  {activeIdx + 1}/{previews.length}
                </span>
                <button
                  type="button"
                  onClick={() => setActiveIdx((i) => (i + 1) % previews.length)}
                  className="p-1 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-200"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
          </div>
        </div>

        {currentPreview && currentPreviewSrc ? (
          <div className="space-y-1.5">
            <img
              src={`${api.assetUrl(project.project_id, currentPreviewSrc)}?v=${cacheBust}`}
              alt={
                showingMaskDebug
                  ? `Mask debug overlay frame ${currentPreview.frame_idx}`
                  : `Merge preview frame ${currentPreview.frame_idx}`
              }
              className="w-full rounded-md border border-studio-border bg-black"
            />
            <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
              <span>
                Frame #{currentPreview.frame_idx}
                {showingMaskDebug ? " · Green=Swap / Red=Protected Occluder" : ""}
              </span>
              {currentPreview.pts_sec !== undefined && <span>{currentPreview.pts_sec.toFixed(2)}s</span>}
            </div>
          </div>
        ) : (
          <div className="h-28 rounded-md border border-dashed border-studio-border flex items-center justify-center text-xs text-slate-400 px-4 text-center">
            Tune LaMa jaw shape, relighting &amp; temporal sliders below, then click &quot;Preview 6 Frames&quot; before full render.
          </div>
        )}

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={previewBusy || !hasSelectedModel}
            onClick={() => handleRenderSamples(false)}
            className="py-1.5 px-2.5 rounded-md bg-sky-500 hover:bg-sky-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1"
          >
            <Eye className="w-3.5 h-3.5" />
            {previewBusy ? "Rendering..." : "Preview 6 Frames (Local)"}
          </button>
          <button
            type="button"
            disabled={previewBusy || !hasSelectedModel}
            onClick={() => handleRenderSamples(true)}
            className="py-1.5 px-2.5 rounded-md bg-slate-800 hover:bg-slate-700 disabled:opacity-45 border border-studio-border text-slate-100 font-medium text-xs inline-flex items-center justify-center gap-1"
          >
            <Zap className="w-3.5 h-3.5 text-amber-400" />
            Preview on AWS EC2 GPU
          </button>
        </div>
      </section>

      {/* VFX Relighting, LaMa Jaw Inpainting & Temporal Stabilization Tuner */}
      <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Sliders className="w-4 h-4 text-emerald-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              V3 VFX, LaMa Jaw Shape &amp; Temporal Tuner
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setVfx({ ...CROSS_VIDEO_VFX_CONFIG });
                setStatusMsg("Applied Cross-Video Compensation preset (SOT + 75% Relight + LaMa Jaw + XSeg v3 + 15% CodeFormer).");
              }}
              className="px-2 py-0.5 rounded bg-sky-500/15 hover:bg-sky-500/25 border border-sky-400/40 text-[10px] font-medium text-sky-200 inline-flex items-center gap-1"
            >
              <Wand2 className="w-3 h-3" />
              Cross-Video Compensation
            </button>
            <button
              type="button"
              onClick={() => setVfx({ ...DEFAULT_VFX_CONFIG })}
              className="text-[11px] text-slate-400 hover:text-slate-200"
            >
              Reset Defaults
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2 text-xs">
          <label className="space-y-1">
            <span className="text-[11px] text-slate-400">Blend Mode</span>
            <select
              value={vfx.blend_mode}
              onChange={(e) =>
                setVfx((p) => ({ ...p, blend_mode: e.target.value as VFXBlendConfig["blend_mode"] }))
              }
              className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
            >
              <option value="laplacian">Laplacian Pyramid (5-Lvl)</option>
              <option value="poisson">Poisson Seamless</option>
              <option value="feathered">Feathered Alpha</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-slate-400">Color Transfer</span>
            <select
              value={vfx.color_transfer_mode}
              onChange={(e) =>
                setVfx((p) => ({
                  ...p,
                  color_transfer_mode: e.target.value as VFXBlendConfig["color_transfer_mode"],
                }))
              }
              className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
            >
              <option value="lct">3D LCT (Covariance)</option>
              <option value="sot">SOT (Optimal Transport)</option>
              <option value="lab">LAB Basic</option>
              <option value="none">None</option>
            </select>
          </label>
        </div>

        {/* Sliders */}
        <div className="space-y-2 text-[11px]">
          <label className="block space-y-0.5">
            <div className="flex justify-between text-slate-300">
              <span>Directional Relighting (Shadows / Key Light)</span>
              <span className="font-mono">{Math.round(vfx.directional_relight_strength * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={vfx.directional_relight_strength}
              onChange={(e) => setVfx((p) => ({ ...p, directional_relight_strength: Number(e.target.value) }))}
              className="w-full accent-emerald-400"
            />
          </label>

          {/* V4.3 Sharp Dual-Edge Occlusion & Skin-Interaction Masking */}
          <div className="bg-emerald-950/20 border border-emerald-500/30 rounded-md p-2.5 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-emerald-200 font-semibold">
                Sharp Occlusion &amp; Skin-Interaction Masking (V4.3)
              </span>
              <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/35 text-[10px] font-mono text-emerald-200">
                Hard Clamp ON
              </span>
            </div>

            <div className="flex flex-wrap gap-3">
              <label className="inline-flex items-center gap-1.5 text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={vfx.use_xseg_occluder}
                  onChange={(e) => setVfx((p) => ({ ...p, use_xseg_occluder: e.target.checked }))}
                  className="accent-emerald-400"
                />
                <span>XSeg Occlusion</span>
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={vfx.use_bisenet_parsing}
                  onChange={(e) => setVfx((p) => ({ ...p, use_bisenet_parsing: e.target.checked }))}
                  className="accent-emerald-400"
                />
                <span>BiSeNet Hair &amp; Glasses</span>
              </label>
            </div>

            {(vfx.use_xseg_occluder || vfx.use_bisenet_parsing) && (
              <div className="space-y-2 pt-0.5">
                {vfx.use_xseg_occluder && (
                  <label className="block space-y-1">
                    <span className="text-slate-400">XSeg Occlusion Model</span>
                    <select
                      value={vfx.xseg_model}
                      onChange={(e) =>
                        setVfx((p) => ({
                          ...p,
                          xseg_model: e.target.value as VFXBlendConfig["xseg_model"],
                        }))
                      }
                      className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
                    >
                      <option value="xseg_3">XSeg v3 (Recommended — Crisp Hands/Fingers)</option>
                      <option value="xseg_2">XSeg v2 (Balanced)</option>
                      <option value="dfl_xseg">DFL XSeg v1 (Classic)</option>
                    </select>
                  </label>
                )}

                <div className="grid grid-cols-2 gap-2.5">
                  <label className="block space-y-0.5">
                    <div className="flex justify-between text-slate-300">
                      <span>Occluder Edge Blur</span>
                      <span className="font-mono text-emerald-200">
                        {vfx.occluder_edge_blur_px === 0 ? "0px (Razor)" : `${vfx.occluder_edge_blur_px}px`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={5}
                      step={1}
                      value={vfx.occluder_edge_blur_px}
                      onChange={(e) =>
                        setVfx((p) => ({ ...p, occluder_edge_blur_px: Number(e.target.value) }))
                      }
                      className="w-full accent-emerald-400"
                    />
                  </label>
                  <label className="block space-y-0.5">
                    <div className="flex justify-between text-slate-300">
                      <span>Hand / Occluder Margin</span>
                      <span className="font-mono text-emerald-200">
                        {vfx.occluder_erode_px > 0 ? `+${vfx.occluder_erode_px}px` : `${vfx.occluder_erode_px}px`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-12}
                      max={12}
                      step={1}
                      value={vfx.occluder_erode_px}
                      onChange={(e) =>
                        setVfx((p) => ({ ...p, occluder_erode_px: Number(e.target.value) }))
                      }
                      className="w-full accent-emerald-400"
                    />
                  </label>
                </div>

                {vfx.use_xseg_occluder && (
                  <label className="block space-y-0.5">
                    <div className="flex justify-between text-slate-300">
                      <span>Occluder Cutout Threshold</span>
                      <span className="font-mono text-emerald-200">{vfx.occluder_threshold.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={vfx.occluder_threshold}
                      onChange={(e) =>
                        setVfx((p) => ({ ...p, occluder_threshold: Number(e.target.value) }))
                      }
                      className="w-full accent-emerald-400"
                    />
                  </label>
                )}

                <p className="text-[10px] text-slate-400 leading-snug">
                  Keeps soft 5-level Laplacian blending on the outer cheek/jaw seam while hands, fingers, hair &amp; glasses cut cleanly with zero temporal smear and hard-clamped original pixels. Toggle <strong className="text-slate-200">Mask Debug</strong> above to verify.
                </p>
              </div>
            )}
          </div>

          {/* V3 LaMa Face-Shape / Jaw Silhouette Inpainting */}
          <div className="bg-studio-bg border border-studio-border rounded-md p-2 space-y-1.5">
            <label className="inline-flex items-center gap-1.5 text-slate-100 font-medium cursor-pointer">
              <input
                type="checkbox"
                checked={vfx.jaw_inpaint_enabled}
                onChange={(e) => setVfx((p) => ({ ...p, jaw_inpaint_enabled: e.target.checked }))}
                className="accent-emerald-400"
              />
              <span>LaMa Jaw / Neck Shape Inpainting (Narrower / Pointed Chin)</span>
            </label>
            {vfx.jaw_inpaint_enabled && (
              <label className="block space-y-0.5">
                <div className="flex justify-between text-slate-400">
                  <span>Jaw Inpaint Dilate Margin</span>
                  <span className="font-mono text-slate-200">{vfx.jaw_inpaint_dilate_px}px</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={30}
                  step={1}
                  value={vfx.jaw_inpaint_dilate_px}
                  onChange={(e) => setVfx((p) => ({ ...p, jaw_inpaint_dilate_px: Number(e.target.value) }))}
                  className="w-full accent-emerald-400"
                />
              </label>
            )}
          </div>

          {/* V3 Optical-Flow Temporal Deflicker & Skin-Tone Color Stabilizer */}
          <div className="grid grid-cols-2 gap-2.5">
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>Optical-Flow Deflicker</span>
                <span className="font-mono">{Math.round(vfx.temporal_deflicker_strength * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.85}
                step={0.05}
                value={vfx.temporal_deflicker_strength}
                onChange={(e) => setVfx((p) => ({ ...p, temporal_deflicker_strength: Number(e.target.value) }))}
                className="w-full accent-sky-400"
              />
            </label>
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>Skin-Tone Stabilizer</span>
                <span className="font-mono">{Math.round(vfx.temporal_color_stabilize * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.9}
                step={0.05}
                value={vfx.temporal_color_stabilize}
                onChange={(e) => setVfx((p) => ({ ...p, temporal_color_stabilize: Number(e.target.value) }))}
                className="w-full accent-sky-400"
              />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>Mask Erode / Dilate</span>
                <span className="font-mono">{vfx.mask_erode_px}px</span>
              </div>
              <input
                type="range"
                min={-20}
                max={20}
                step={1}
                value={vfx.mask_erode_px}
                onChange={(e) => setVfx((p) => ({ ...p, mask_erode_px: Number(e.target.value) }))}
                className="w-full accent-sky-400"
              />
            </label>
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>Mask Feather Blur</span>
                <span className="font-mono">{vfx.mask_blur_px}px</span>
              </div>
              <input
                type="range"
                min={1}
                max={41}
                step={2}
                value={vfx.mask_blur_px}
                onChange={(e) => setVfx((p) => ({ ...p, mask_blur_px: Number(e.target.value) }))}
                className="w-full accent-sky-400"
              />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>Sensor Grain Match</span>
                <span className="font-mono">{Math.round(vfx.grain_match_strength * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={vfx.grain_match_strength}
                onChange={(e) => setVfx((p) => ({ ...p, grain_match_strength: Number(e.target.value) }))}
                className="w-full accent-emerald-400"
              />
            </label>
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>CodeFormer Polish</span>
                <span className="font-mono">{Math.round(vfx.codeformer_strength * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.6}
                step={0.05}
                value={vfx.codeformer_strength}
                onChange={(e) => setVfx((p) => ({ ...p, codeformer_strength: Number(e.target.value) }))}
                className="w-full accent-amber-400"
              />
            </label>
          </div>
        </div>

        {/* Final Render Bar */}
        <div className="border-t border-studio-border pt-2.5 flex items-center gap-2">
          <select
            value={target}
            onChange={(e) => setTarget(e.target.value as JobTarget)}
            className="bg-studio-bg border border-studio-border rounded px-2 py-2 text-xs text-slate-100"
          >
            <option value="aws">AWS EC2 GPU (Uses AWS Drawer Mode)</option>
            <option value="local">Local CPU</option>
          </select>
          <button
            type="button"
            disabled={renderBusy || !hasSelectedModel || !trimCheck.valid}
            onClick={handleFinalRender}
            className="flex-1 py-2 px-3 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
          >
            <Film className="w-3.5 h-3.5" />
            {renderBusy ? "Queuing Render..." : "Render Final Cinema MP4"}
          </button>
        </div>

        {statusMsg && <p className="text-xs text-emerald-300">{statusMsg}</p>}
        {error && <p className="text-xs text-rose-400">{error}</p>}
      </section>
    </div>
  );
}
