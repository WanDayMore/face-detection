import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cloud,
  Cpu,
  Database,
  Film,
  ImagePlus,
  Loader2,
  RefreshCw,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react";
import type {
  JobTarget,
  ProjectManifest,
  ReferenceSetMeta,
  Stage2Config,
  SwapperBackendInfo,
  TracksIndex,
  TrackSwapAssignment,
} from "../types";
import { reconcileAssignments, validateSwapAssignments } from "../utils/swapValidation";

interface SwapConfiguratorPanelProps {
  project: ProjectManifest;
  index: TracksIndex | null;
  referenceSets: ReferenceSetMeta[];
  swapperBackends: SwapperBackendInfo[];
  awsOnline: boolean;
  onUploadReferenceSet: (name: string, files: File[]) => Promise<void>;
  onReanalyzeReferenceSet: (refSetId: string) => Promise<void>;
  onDeleteReferenceSet: (refSetId: string) => Promise<void>;
  onQueueStage2Swap: (
    target: JobTarget,
    assignments: TrackSwapAssignment[],
    config: Partial<Stage2Config>,
  ) => Promise<void>;
  onQueueRenderQa: (target: JobTarget) => Promise<void>;
  onQueueExportFaceset: (target: JobTarget, imageSize: 256 | 512) => Promise<void>;
}

export function SwapConfiguratorPanel({
  project,
  index,
  referenceSets,
  swapperBackends,
  awsOnline,
  onUploadReferenceSet,
  onReanalyzeReferenceSet,
  onDeleteReferenceSet,
  onQueueStage2Swap,
  onQueueRenderQa,
  onQueueExportFaceset,
}: SwapConfiguratorPanelProps) {
  const [refName, setRefName] = useState("");
  const [refFiles, setRefFiles] = useState<File[]>([]);
  const [uploadingRef, setUploadingRef] = useState(false);
  const [refError, setRefError] = useState<string | null>(null);

  const [assignments, setAssignments] = useState<Record<number, TrackSwapAssignment>>({});
  const [stage2Cfg, setStage2Cfg] = useState<Stage2Config>(project.stage2_config);
  const [facesetSize, setFacesetSize] = useState<256 | 512>(256);
  const [submitting, setSubmitting] = useState(false);
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [actionIsError, setActionIsError] = useState(false);

  const activeTracks = (index?.tracks ?? []).filter((t) => !t.ignored);

  // Reset local map only when switching to a different project
  useEffect(() => {
    setAssignments({});
    setStage2Cfg(project.stage2_config);
  }, [project.project_id]);

  // Reconcile assignments non-destructively: preserve user toggles & backfill newly uploaded reference sets
  useEffect(() => {
    setAssignments((prev) =>
      reconcileAssignments(
        prev,
        project.swap_assignments,
        activeTracks,
        referenceSets,
        swapperBackends,
      ),
    );
  }, [project.project_id, project.swap_assignments, index?.tracks, referenceSets, swapperBackends]);

  const updateAssign = (trackId: number, patch: Partial<TrackSwapAssignment>) => {
    setActionMsg(null);
    setActionIsError(false);
    setAssignments((prev) => {
      const current = prev[trackId] ?? {
        track_id: trackId,
        enabled: true,
        mode: "reference_set" as const,
        ref_set_id: referenceSets[0]?.ref_set_id ?? null,
        trained_backend: swapperBackends[0]?.name ?? "inswapper_128",
        trained_model_path: null,
      };
      const merged: TrackSwapAssignment = { ...current, ...patch };
      if (merged.enabled && merged.mode === "reference_set" && !merged.ref_set_id && referenceSets[0]) {
        merged.ref_set_id = referenceSets[0].ref_set_id;
      }
      return { ...prev, [trackId]: merged };
    });
  };

  const handleUploadRef = async (e: React.FormEvent) => {
    e.preventDefault();
    if (refFiles.length === 0) {
      setRefError("Select one or more reference photos.");
      return;
    }
    setRefError(null);
    setUploadingRef(true);
    try {
      await onUploadReferenceSet(refName.trim() || `Identity ${referenceSets.length + 1}`, refFiles);
      setRefName("");
      setRefFiles([]);
    } catch (err: unknown) {
      setRefError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadingRef(false);
    }
  };

  const handleQueueSwap = async (target: JobTarget) => {
    const check = validateSwapAssignments(assignments, activeTracks, referenceSets);
    if (!check.ok) {
      setActionIsError(true);
      setActionMsg(check.error);
      return;
    }
    setSubmitting(true);
    setActionIsError(false);
    setActionMsg(null);
    try {
      await onQueueStage2Swap(target, check.enabled, stage2Cfg);
      setActionIsError(false);
      setActionMsg(`Queued Stage 2 swap job on ${target === "aws" ? "AWS EC2 GPU" : "Local (CPU · ₱0)"}.`);
    } catch (err: unknown) {
      setActionIsError(true);
      setActionMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-4 text-xs">
      {/* 1. Reference Photo Sets (Multi-Reference Fusion) */}
      <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-200 flex items-center gap-1.5">
            <ImagePlus className="w-3.5 h-3.5 text-sky-400" />
            Reference Photo Sets ({referenceSets.length})
          </h3>
        </div>

        <form onSubmit={handleUploadRef} className="space-y-2">
          <input
            type="text"
            value={refName}
            onChange={(e) => setRefName(e.target.value)}
            placeholder="Target identity name (e.g. Actor A)"
            className="w-full px-2.5 py-1.5 rounded-lg bg-studio-panel border border-studio-border text-slate-100"
          />
          <div className="flex items-center gap-2">
            <input
              type="file"
              accept="image/*"
              multiple
              onChange={(e) => setRefFiles(Array.from(e.target.files ?? []))}
              className="flex-1 text-[11px] text-slate-400 file:mr-2 file:py-1 file:px-2 file:rounded file:border-0 file:bg-sky-500/20 file:text-sky-300"
            />
            <button
              type="submit"
              disabled={uploadingRef || refFiles.length === 0}
              className="px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold disabled:opacity-40 inline-flex items-center gap-1"
            >
              {uploadingRef && <Loader2 className="w-3 h-3 animate-spin" />}
              Upload ({refFiles.length})
            </button>
          </div>
          {refError && <p className="text-[11px] text-rose-400">{refError}</p>}
        </form>

        {referenceSets.length > 0 && (
          <div className="space-y-2 pt-1 max-h-40 overflow-y-auto pr-1">
            {referenceSets.map((rs) => (
              <div
                key={rs.ref_set_id}
                className="p-2 rounded-lg bg-studio-panel border border-studio-border space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <span className="font-semibold text-slate-100 truncate block">{rs.name}</span>
                    <span className="text-[10px] text-slate-400">
                      {rs.accepted_count}/{rs.photo_count} photos fused
                      {rs.centroid_embedding ? " · Ready" : " · Needs Analysis"}
                    </span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      title="Re-analyze reference photos"
                      onClick={() => onReanalyzeReferenceSet(rs.ref_set_id)}
                      className="p-1 rounded text-slate-400 hover:text-sky-300"
                    >
                      <RefreshCw className="w-3 h-3" />
                    </button>
                    <button
                      type="button"
                      title="Delete reference set"
                      onClick={() => onDeleteReferenceSet(rs.ref_set_id)}
                      className="p-1 rounded text-slate-400 hover:text-rose-400"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1">
                  {rs.photos.map((p) => (
                    <span
                      key={p.filename}
                      title={`${p.filename}: ${p.reason} (det ${(p.det_score * 100).toFixed(0)}%, sharp ${p.sharpness})`}
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] border ${
                        p.accepted
                          ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                          : "bg-rose-500/10 border-rose-500/30 text-rose-300"
                      }`}
                    >
                      {p.accepted ? (
                        <CheckCircle2 className="w-2.5 h-2.5" />
                      ) : (
                        <XCircle className="w-2.5 h-2.5" />
                      )}
                      {p.filename.slice(0, 14)}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 2. Per-Track Target Assignment */}
      <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2">
        <h3 className="font-semibold text-slate-200">Per-Track Swap Mapping</h3>
        {activeTracks.length === 0 ? (
          <p className="text-[11px] text-slate-500">No active tracks available.</p>
        ) : (
          <div className="space-y-2">
            {activeTracks.map((t) => {
              const a = assignments[t.track_id];
              if (!a) return null;
              return (
                <div
                  key={t.track_id}
                  className="p-2 rounded-lg bg-studio-panel border border-studio-border space-y-2"
                >
                  <label className="flex items-center justify-between gap-2 cursor-pointer">
                    <span className="inline-flex items-center gap-2 font-medium text-slate-100">
                      <input
                        type="checkbox"
                        checked={a.enabled}
                        onChange={(e) => updateAssign(t.track_id, { enabled: e.target.checked })}
                      />
                      {t.label} (#{t.track_id})
                    </span>
                    <select
                      value={a.mode}
                      onChange={(e) =>
                        updateAssign(t.track_id, {
                          mode: e.target.value as "reference_set" | "trained_model",
                        })
                      }
                      className="px-1.5 py-0.5 rounded bg-studio-bg border border-studio-border text-[10px] text-slate-300"
                    >
                      <option value="reference_set">Reference Set (2A)</option>
                      <option value="trained_model">Trained Model (2B)</option>
                    </select>
                  </label>

                  {a.enabled && a.mode === "reference_set" && (
                    <select
                      value={a.ref_set_id ?? ""}
                      onChange={(e) => updateAssign(t.track_id, { ref_set_id: e.target.value || null })}
                      className={`w-full px-2 py-1 rounded bg-studio-bg border text-slate-200 ${
                        !a.ref_set_id ? "border-rose-500/70" : "border-studio-border"
                      }`}
                    >
                      <option value="">-- Select Reference Photo Set --</option>
                      {referenceSets.map((rs) => (
                        <option key={rs.ref_set_id} value={rs.ref_set_id}>
                          {rs.name} ({rs.accepted_count}/{rs.photo_count} photos)
                        </option>
                      ))}
                    </select>
                  )}

                  {a.enabled && a.mode === "trained_model" && (
                    <div className="space-y-1.5">
                      <select
                        value={a.trained_backend ?? "inswapper_128"}
                        onChange={(e) => updateAssign(t.track_id, { trained_backend: e.target.value })}
                        className="w-full px-2 py-1 rounded bg-studio-bg border border-studio-border text-slate-200"
                      >
                        {swapperBackends.map((b) => (
                          <option key={b.name} value={b.name}>
                            Plugin: {b.name} ({b.input_size}px)
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        value={a.trained_model_path ?? ""}
                        onChange={(e) =>
                          updateAssign(t.track_id, { trained_model_path: e.target.value || null })
                        }
                        placeholder="Checkpoint path (.onnx / .dfm / .pt)"
                        className="w-full px-2 py-1 rounded bg-studio-bg border border-studio-border text-slate-100 font-mono text-[11px]"
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 3. Enhancer & Blending Controls */}
      <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2.5">
        <h3 className="font-semibold text-slate-200">Restoration &amp; Blending</h3>
        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="text-[11px] text-slate-400">Face Enhancer</span>
            <select
              value={stage2Cfg.enhancer_backend}
              onChange={(e) =>
                setStage2Cfg((c) => ({
                  ...c,
                  enhancer_backend: e.target.value as Stage2Config["enhancer_backend"],
                }))
              }
              className="w-full px-2 py-1 rounded bg-studio-panel border border-studio-border text-slate-100"
            >
              <option value="none">None (Fastest)</option>
              <option value="gfpgan">GFPGAN v1.4</option>
              <option value="codeformer">CodeFormer</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-slate-400">
              Enhancer Blend ({Math.round(stage2Cfg.enhancer_blend * 100)}%)
            </span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={stage2Cfg.enhancer_blend}
              onChange={(e) =>
                setStage2Cfg((c) => ({ ...c, enhancer_blend: Number(e.target.value) }))
              }
              className="w-full"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-slate-400">
              Landmark Smoothing ({stage2Cfg.landmark_smoothing.toFixed(2)})
            </span>
            <input
              type="range"
              min={0}
              max={0.9}
              step={0.05}
              value={stage2Cfg.landmark_smoothing}
              onChange={(e) =>
                setStage2Cfg((c) => ({ ...c, landmark_smoothing: Number(e.target.value) }))
              }
              className="w-full"
            />
          </label>
          <div className="space-y-1 pt-1">
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={stage2Cfg.use_occlusion_mask}
                onChange={(e) =>
                  setStage2Cfg((c) => ({ ...c, use_occlusion_mask: e.target.checked }))
                }
              />
              Occlusion Masking
            </label>
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={stage2Cfg.color_transfer}
                onChange={(e) =>
                  setStage2Cfg((c) => ({ ...c, color_transfer: e.target.checked }))
                }
              />
              LAB Color Matching
            </label>
          </div>
        </div>
      </div>

      {/* 4. Proceed to Stage 2 & Auxiliary Export Buttons */}
      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleQueueSwap("aws")}
            className="flex-1 py-2 px-3 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" />
            Swap on AWS EC2 GPU {awsOnline ? "(Active)" : "(AWS Drawer Mode)"}
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleQueueSwap("local")}
            className="py-2 px-3 rounded-lg bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 font-medium inline-flex items-center gap-1.5 disabled:opacity-50"
          >
            <Cpu className="w-3.5 h-3.5" />
            Local (CPU · ₱0)
          </button>
        </div>

        <div className="grid grid-cols-2 gap-2 pt-1">
          <button
            type="button"
            onClick={() => onQueueRenderQa(awsOnline ? "aws" : "local")}
            className="py-1.5 px-2.5 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300 inline-flex items-center justify-center gap-1.5"
          >
            <Film className="w-3.5 h-3.5 text-sky-400" />
            Re-Render QA MP4
          </button>

          <div className="flex items-center gap-1">
            <select
              value={facesetSize}
              onChange={(e) => setFacesetSize(Number(e.target.value) as 256 | 512)}
              className="px-1.5 py-1.5 rounded-lg bg-studio-bg border border-studio-border text-slate-300"
            >
              <option value={256}>256px</option>
              <option value={512}>512px</option>
            </select>
            <button
              type="button"
              onClick={() => onQueueExportFaceset(awsOnline ? "aws" : "local", facesetSize)}
              className="flex-1 py-1.5 px-2 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300 inline-flex items-center justify-center gap-1"
            >
              <Database className="w-3.5 h-3.5 text-violet-400" />
              Faceset
            </button>
          </div>
        </div>

        {actionMsg && (
          <p
            className={`text-[11px] rounded-lg px-2.5 py-1.5 flex items-center gap-1.5 border ${
              actionIsError
                ? "text-rose-300 bg-rose-500/10 border-rose-500/40"
                : "text-sky-300 bg-sky-500/10 border-sky-500/30"
            }`}
          >
            <Cloud className="w-3.5 h-3.5 shrink-0" />
            {actionMsg}
          </p>
        )}
      </div>
    </div>
  );
}
