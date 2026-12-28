import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, Sliders, Sparkles, Volume2, Wrench } from "lucide-react";
import { api } from "../api/client";
import type {
  DFLPretrainedItem,
  FaceCompatibilityReport,
  FrameRecord,
  JobTarget,
  ProjectManifest,
  ProjectObservationsReport,
  ReferenceSetMeta,
  SourceDiversityReport,
  Stage2Config,
  SwapperBackendInfo,
  TrackEditFile,
  TrackEditOp,
  TracksIndex,
  TrackSwapAssignment,
  TrainingRunMeta,
  TrimWindow,
  VFXBlendConfig,
} from "../types";
import type { NewTrackEditPayload } from "../utils/editBuilders";
import { computeFetchWindow } from "../utils/overlayMath";
import { clampTrimWindow, MAX_V2_DURATION_SEC } from "../utils/v2Studio";
import {
  buildTrainingMitigationPatch,
  type TrainingMitigationPatch,
} from "../utils/compatibility";
import { ClassificationsPanel } from "./ClassificationsPanel";
import { FaceCompatibilityPanel } from "./FaceCompatibilityPanel";
import { MergeTunerPanel } from "./MergeTunerPanel";
import { MultiTrackTimeline } from "./MultiTrackTimeline";
import { SourceDatasetPanel } from "./SourceDatasetPanel";
import { SwapConfiguratorPanel } from "./SwapConfiguratorPanel";
import { TrackInspectorPanel } from "./TrackInspectorPanel";
import {
  type ExtendDFLTrainingPayload,
  type StartDFLTrainingPayload,
  TrainingStudioPanel,
} from "./TrainingStudioPanel";
import { VideoCanvasPlayer } from "./VideoCanvasPlayer";
import { VoiceStudioPanel } from "./VoiceStudioPanel";

interface ReviewStudioProps {
  project: ProjectManifest;
  awsOnline: boolean;
  swapperBackends: SwapperBackendInfo[];
  dflPretrained: DFLPretrainedItem[];
  onProjectMutated: () => void;
  onOpenJobs: () => void;
}

const WINDOW_SIZE = 600;

export function ReviewStudio({
  project,
  awsOnline,
  swapperBackends,
  dflPretrained,
  onProjectMutated,
  onOpenJobs,
}: ReviewStudioProps) {
  const [rightTab, setRightTab] = useState<"repair" | "train" | "merge" | "voice">("repair");
  const [mergeMode, setMergeMode] = useState<"v2_cinema" | "v1_draft">("v2_cinema");
  const [tracksIndex, setTracksIndex] = useState<TracksIndex | null>(null);
  const [observations, setObservations] = useState<ProjectObservationsReport | null>(null);
  const [edits, setEdits] = useState<TrackEditFile | null>(null);
  const [redoStack, setRedoStack] = useState<TrackEditOp[]>([]);
  const [referenceSets, setReferenceSets] = useState<ReferenceSetMeta[]>([]);
  const [sourceDatasets, setSourceDatasets] = useState<SourceDiversityReport[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [trainingRuns, setTrainingRuns] = useState<TrainingRunMeta[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [compatibilityReports, setCompatibilityReports] = useState<FaceCompatibilityReport[]>([]);
  const [appliedMitigation, setAppliedMitigation] = useState<{
    patch: TrainingMitigationPatch;
    nonce: number;
  } | null>(null);
  const [trimWindow, setTrimWindow] = useState<TrimWindow | null>(() =>
    project.video.duration_sec > MAX_V2_DURATION_SEC
      ? clampTrimWindow(project.video.duration_sec, 0, MAX_V2_DURATION_SEC)
      : null,
  );
  const [loading, setLoading] = useState(true);
  const [editBusy, setEditBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [currentFrame, setCurrentFrame] = useState(0);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);

  // Windowed frame detection cache for instant O(1) live canvas overlays
  const [frameCache, setFrameCache] = useState<Map<number, FrameRecord>>(() => new Map());
  const [trackLabels, setTrackLabels] = useState<Record<string, string>>({});
  const [ignoredTracks, setIgnoredTracks] = useState<Set<number>>(() => new Set());
  const fetchedBucketsRef = useRef<Set<number>>(new Set());

  const totalFrames = Math.max(1, project.video.frame_count);

  const fetchWindowForFrame = useCallback(
    async (frameIdx: number, force = false) => {
      const { start, end } = computeFetchWindow(frameIdx, totalFrames, WINDOW_SIZE);
      const bucket = Math.floor(start / WINDOW_SIZE);
      if (!force && fetchedBucketsRef.current.has(bucket)) return;
      fetchedBucketsRef.current.add(bucket);
      try {
        const res = await api.getFrameWindow(project.project_id, start, end, false);
        setTrackLabels(res.labels);
        setIgnoredTracks(new Set(res.ignored_tracks));
        setFrameCache((prev) => {
          const next = new Map(prev);
          for (const rec of res.frames) {
            next.set(rec.frame_idx, rec);
          }
          return next;
        });
      } catch {
        fetchedBucketsRef.current.delete(bucket);
      }
    },
    [project.project_id, totalFrames],
  );

  const invalidateAndRefetchOverlay = useCallback(
    async (frameIdx: number) => {
      fetchedBucketsRef.current.clear();
      setFrameCache(new Map());
      await fetchWindowForFrame(frameIdx, true);
    },
    [fetchWindowForFrame],
  );

  const loadStudioData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [tracksRes, obsRes, refsRes, srcDsRes, runsRes, compatRes] = await Promise.all([
        api.getTracks(project.project_id),
        api.getObservations(project.project_id).catch(() => ({ observations: null })),
        api.listReferenceSets(project.project_id),
        api.listSourceDatasets(project.project_id),
        api.listTrainingRuns(project.project_id),
        api.listCompatibilityReports(project.project_id).catch(() => ({ reports: [] })),
      ]);
      setTracksIndex(tracksRes.index);
      setObservations(obsRes.observations);
      setEdits(tracksRes.edits);
      setReferenceSets(refsRes.reference_sets);
      setSourceDatasets(srcDsRes.datasets);
      setTrainingRuns(runsRes.runs);
      setCompatibilityReports(compatRes.reports);
      if (srcDsRes.datasets.length > 0) {
        setSelectedDatasetId((prev) => prev ?? srcDsRes.datasets[0].dataset_id);
      }
      if (runsRes.runs.length > 0) {
        setSelectedRunId((prev) => prev ?? runsRes.runs[0].run_id);
      }
      if (tracksRes.index && tracksRes.index.tracks.length > 0) {
        setSelectedTrackId((prev) => prev ?? tracksRes.index!.tracks[0].track_id);
        await invalidateAndRefetchOverlay(0);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [invalidateAndRefetchOverlay, project.project_id]);

  useEffect(() => {
    loadStudioData();
  }, [loadStudioData]);

  useEffect(() => {
    if (!tracksIndex) return;
    fetchWindowForFrame(currentFrame);
    if (currentFrame + Math.floor(WINDOW_SIZE * 0.7) < totalFrames) {
      fetchWindowForFrame(currentFrame + WINDOW_SIZE);
    }
  }, [currentFrame, fetchWindowForFrame, totalFrames, tracksIndex]);

  // --- Non-Destructive Track Edit Handlers ---
  const refreshObservations = useCallback(async () => {
    try {
      const obsRes = await api.getObservations(project.project_id);
      setObservations(obsRes.observations);
    } catch {
      // Non-fatal if observations not generated yet
    }
  }, [project.project_id]);

  const reconcileSelectedTrack = useCallback(
    (nextIndex: TracksIndex, preferredId?: number | null) => {
      const validIds = new Set(nextIndex.tracks.map((t) => t.track_id));
      if (preferredId != null && validIds.has(preferredId)) {
        setSelectedTrackId(preferredId);
        return;
      }
      setSelectedTrackId((prev) => {
        if (prev != null && validIds.has(prev)) return prev;
        return nextIndex.tracks[0]?.track_id ?? null;
      });
    },
    [],
  );

  const handleApplyEdit = async (op: NewTrackEditPayload) => {
    setEditBusy(true);
    try {
      const res = await api.appendTrackEdit(project.project_id, op);
      setTracksIndex(res.index);
      setEdits(res.edits);
      setRedoStack([]);
      reconcileSelectedTrack(
        res.index,
        op.op === "merge" ? op.target_track_id : op.op === "split" ? op.new_track_id : null,
      );
      await Promise.all([invalidateAndRefetchOverlay(currentFrame), refreshObservations()]);
    } finally {
      setEditBusy(false);
    }
  };

  const handleUndo = async () => {
    setEditBusy(true);
    try {
      const res = await api.undoTrackEdit(project.project_id);
      setTracksIndex(res.index);
      setEdits(res.edits);
      reconcileSelectedTrack(res.index);
      if (res.removed) {
        setRedoStack((prev) => [...prev, res.removed!]);
      }
      await Promise.all([invalidateAndRefetchOverlay(currentFrame), refreshObservations()]);
    } finally {
      setEditBusy(false);
    }
  };

  const handleRedo = async () => {
    if (redoStack.length === 0 || !edits) return;
    const opToRestore = redoStack[redoStack.length - 1];
    setEditBusy(true);
    try {
      const nextOps = [...edits.operations, opToRestore];
      const res = await api.replaceTrackEdits(project.project_id, nextOps);
      setTracksIndex(res.index);
      setEdits(res.edits);
      reconcileSelectedTrack(res.index);
      setRedoStack((prev) => prev.slice(0, -1));
      await Promise.all([invalidateAndRefetchOverlay(currentFrame), refreshObservations()]);
    } finally {
      setEditBusy(false);
    }
  };

  const handleInspectClassifications = useCallback((trackId: number) => {
    setSelectedTrackId(trackId);
    document
      .getElementById("classifications-panel")
      ?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, []);

  // --- V2 Source Dataset, Training & Merge Tuner Handlers ---
  const handleUploadSourceDataset = async (name: string, files: File[]) => {
    const created = await api.uploadSourceDataset(project.project_id, name, files, true);
    const res = await api.listSourceDatasets(project.project_id);
    setSourceDatasets(res.datasets);
    setSelectedDatasetId(created.dataset_id);
    return created;
  };

  const handleAppendSourceDatasetMedia = async (datasetId: string, files: File[]) => {
    const updated = await api.appendSourceDatasetMedia(project.project_id, datasetId, files, true);
    const res = await api.listSourceDatasets(project.project_id);
    setSourceDatasets(res.datasets);
    return updated;
  };

  const handleRefreshRuns = async () => {
    const res = await api.listTrainingRuns(project.project_id);
    setTrainingRuns(res.runs);
  };

  const handleRefreshCompatibility = async () => {
    const res = await api.listCompatibilityReports(project.project_id);
    setCompatibilityReports(res.reports);
  };

  const handleApplyCompatibilityMitigation = async (
    patch: TrainingMitigationPatch,
    report: FaceCompatibilityReport,
  ) => {
    setAppliedMitigation({ patch, nonce: Date.now() });
    await api.applyCompatibilityVfxMitigation(project.project_id, report.report_id);
    onProjectMutated();
  };

  const handleApplyCompatibilityReportFromBanner = async (report: FaceCompatibilityReport) => {
    const patch = buildTrainingMitigationPatch(report.mitigation, dflPretrained, "dfl_wf_256_rtm");
    await handleApplyCompatibilityMitigation(patch, report);
  };

  const handleStartTraining = async (payload: StartDFLTrainingPayload) => {
    const res = await api.createTrainingRun(project.project_id, {
      ...payload,
      auto_run_local: true,
    });
    await handleRefreshRuns();
    setSelectedRunId(res.run.run_id);
    onProjectMutated();
    onOpenJobs();
  };

  const handleExtendTraining = async (
    runId: string,
    payload: ExtendDFLTrainingPayload,
  ) => {
    await api.extendTrainingRun(project.project_id, runId, {
      ...payload,
      auto_run_local: true,
    });
    await handleRefreshRuns();
    onProjectMutated();
    onOpenJobs();
  };

  const handleQueueV2FinalRender = async (
    target: JobTarget,
    assignments: TrackSwapAssignment[],
    vfxConfig: VFXBlendConfig,
    win: TrimWindow | null,
  ) => {
    await api.enqueueJob({
      project_id: project.project_id,
      job_type: "stage2_swap",
      target,
      swap_assignments: assignments,
      vfx_config: vfxConfig,
      trim_window: win,
    });
    onProjectMutated();
    onOpenJobs();
  };

  // --- V1 Fast Draft Reference Set & Stage 2 Handlers ---
  const handleUploadRefSet = async (name: string, files: File[]) => {
    await api.uploadReferenceSet(project.project_id, name, files, true);
    const res = await api.listReferenceSets(project.project_id);
    setReferenceSets(res.reference_sets);
  };

  const handleReanalyzeRefSet = async (refSetId: string) => {
    await api.reanalyzeReferenceSet(project.project_id, refSetId);
    const res = await api.listReferenceSets(project.project_id);
    setReferenceSets(res.reference_sets);
  };

  const handleDeleteRefSet = async (refSetId: string) => {
    await api.deleteReferenceSet(project.project_id, refSetId);
    const res = await api.listReferenceSets(project.project_id);
    setReferenceSets(res.reference_sets);
  };

  const handleQueueStage2Swap = async (
    target: JobTarget,
    assignments: TrackSwapAssignment[],
    config: Partial<Stage2Config>,
  ) => {
    await api.enqueueJob({
      project_id: project.project_id,
      job_type: "stage2_swap",
      target,
      stage2_config: config,
      swap_assignments: assignments,
    });
    onProjectMutated();
    onOpenJobs();
  };

  const handleQueueRenderQa = async (target: JobTarget) => {
    await api.enqueueJob({
      project_id: project.project_id,
      job_type: "render_qa",
      target,
    });
    onProjectMutated();
    onOpenJobs();
  };

  const handleQueueExportFaceset = async (target: JobTarget, imageSize: 256 | 512) => {
    await api.enqueueJob({
      project_id: project.project_id,
      job_type: "export_faceset",
      target,
      faceset_config: { image_size: imageSize },
    });
    onProjectMutated();
    onOpenJobs();
  };

  return (
    <main className="max-w-[1600px] w-full mx-auto px-4 py-4 grid grid-cols-1 xl:grid-cols-12 gap-4">
      {/* Left/Center: Video Player + Multi-Track Timeline */}
      <div className="xl:col-span-8 space-y-4">
        <VideoCanvasPlayer
          project={project}
          currentFrame={currentFrame}
          frameCache={frameCache}
          trackLabels={trackLabels}
          ignoredTracks={ignoredTracks}
          selectedTrackId={selectedTrackId}
          onFrameChange={setCurrentFrame}
          onSelectTrack={setSelectedTrackId}
        />

        <MultiTrackTimeline
          index={tracksIndex}
          attireSpans={observations?.scene_attire_spans}
          totalFrames={totalFrames}
          fps={project.video.fps || 30}
          currentFrame={currentFrame}
          selectedTrackId={selectedTrackId}
          onSeekFrame={setCurrentFrame}
          onSelectTrack={setSelectedTrackId}
        />

        <ClassificationsPanel
          projectId={project.project_id}
          observations={observations}
          currentFrame={currentFrame}
          currentFrameRecord={frameCache.get(currentFrame)}
          selectedTrackId={selectedTrackId}
          trackLabels={trackLabels}
          onSelectTrack={setSelectedTrackId}
          onSeekFrame={setCurrentFrame}
        />
      </div>

      {/* Right Rail: 3-Step V2 Neural Studio (1. Track Repair -> 2. Source & Train -> 3. Merge Tuner & Render) */}
      <aside className="xl:col-span-4">
        <div className="bg-studio-panel border border-studio-border rounded-xl p-3.5 space-y-3">
          <div className="flex items-center justify-between gap-2 pb-2 border-b border-studio-border">
            <div className="inline-flex rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px] flex-1">
              <button
                type="button"
                onClick={() => setRightTab("repair")}
                className={`flex-1 py-1.5 px-1.5 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
                  rightTab === "repair"
                    ? "bg-sky-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                <Wrench className="w-3 h-3" />
                1. Repair
              </button>
              <button
                type="button"
                onClick={() => setRightTab("train")}
                className={`flex-1 py-1.5 px-1.5 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
                  rightTab === "train"
                    ? "bg-emerald-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                <Sparkles className="w-3 h-3" />
                2. Train (DFL)
              </button>
              <button
                type="button"
                onClick={() => setRightTab("merge")}
                className={`flex-1 py-1.5 px-1.5 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
                  rightTab === "merge"
                    ? "bg-amber-400 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                <Sliders className="w-3 h-3" />
                3. Merge
              </button>
              <button
                type="button"
                onClick={() => setRightTab("voice")}
                className={`flex-1 py-1.5 px-1.5 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
                  rightTab === "voice"
                    ? "bg-violet-400 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                <Volume2 className="w-3 h-3" />
                4. Voice
              </button>
            </div>
            <button
              type="button"
              onClick={loadStudioData}
              title="Reload tracks, datasets & training runs"
              className="p-1.5 rounded-lg bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-300"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>

          {error && <p className="text-xs text-rose-400">{error}</p>}

          {rightTab === "repair" && (
            <TrackInspectorPanel
              projectId={project.project_id}
              index={tracksIndex}
              edits={edits}
              currentFrame={currentFrame}
              selectedTrackId={selectedTrackId}
              redoStack={redoStack}
              busy={editBusy}
              onSelectTrack={setSelectedTrackId}
              onSeekFrame={setCurrentFrame}
              onApplyEdit={handleApplyEdit}
              onUndo={handleUndo}
              onRedo={handleRedo}
              onInspectClassifications={handleInspectClassifications}
            />
          )}

          {rightTab === "train" && (
            <div className="space-y-3">
              <SourceDatasetPanel
                datasets={sourceDatasets}
                selectedDatasetId={selectedDatasetId}
                onSelectDataset={setSelectedDatasetId}
                onUploadSourceDataset={handleUploadSourceDataset}
                onAppendSourceDatasetMedia={handleAppendSourceDatasetMedia}
              />
              <FaceCompatibilityPanel
                projectId={project.project_id}
                index={tracksIndex}
                datasets={sourceDatasets}
                selectedDatasetId={selectedDatasetId}
                selectedTrackId={selectedTrackId ?? 1}
                dflPretrained={dflPretrained}
                reports={compatibilityReports}
                onReportsChanged={handleRefreshCompatibility}
                onApplyTrainingMitigation={handleApplyCompatibilityMitigation}
              />
              <TrainingStudioPanel
                project={project}
                index={tracksIndex}
                datasets={sourceDatasets}
                selectedDatasetId={selectedDatasetId}
                runs={trainingRuns}
                selectedRunId={selectedRunId}
                dflPretrained={dflPretrained}
                trimWindow={trimWindow}
                awsOnline={awsOnline}
                compatibilityReports={compatibilityReports}
                appliedMitigation={appliedMitigation}
                onApplyCompatibilityReport={handleApplyCompatibilityReportFromBanner}
                onSelectTrackId={setSelectedTrackId}
                onSelectRun={setSelectedRunId}
                onChangeTrimWindow={setTrimWindow}
                onStartTraining={handleStartTraining}
                onExtendTraining={handleExtendTraining}
                onRefreshRuns={handleRefreshRuns}
                onWorkspaceMutated={onProjectMutated}
              />
            </div>
          )}

          {rightTab === "merge" && (
            <div className="space-y-3">
              {/* Primary Cinema V2 vs Secondary Fast Draft Toggle */}
              <div className="inline-flex w-full rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
                <button
                  type="button"
                  onClick={() => setMergeMode("v2_cinema")}
                  className={`flex-1 py-1.5 px-2 rounded-md font-medium transition ${
                    mergeMode === "v2_cinema"
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Cinema V3 (DFL .dfm + VFX)
                </button>
                <button
                  type="button"
                  onClick={() => setMergeMode("v1_draft")}
                  className={`flex-1 py-1.5 px-2 rounded-md font-medium transition ${
                    mergeMode === "v1_draft"
                      ? "bg-slate-800 text-slate-100 border border-slate-600"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Fast Draft (inswapper_128)
                </button>
              </div>

              {mergeMode === "v2_cinema" ? (
                <MergeTunerPanel
                  project={project}
                  index={tracksIndex}
                  runs={trainingRuns}
                  trimWindow={trimWindow}
                  awsOnline={awsOnline}
                  onQueueFinalRender={handleQueueV2FinalRender}
                  onOpenJobs={onOpenJobs}
                />
              ) : (
                <SwapConfiguratorPanel
                  project={project}
                  index={tracksIndex}
                  referenceSets={referenceSets}
                  swapperBackends={swapperBackends}
                  awsOnline={awsOnline}
                  onUploadReferenceSet={handleUploadRefSet}
                  onReanalyzeReferenceSet={handleReanalyzeRefSet}
                  onDeleteReferenceSet={handleDeleteRefSet}
                  onQueueStage2Swap={handleQueueStage2Swap}
                  onQueueRenderQa={handleQueueRenderQa}
                  onQueueExportFaceset={handleQueueExportFaceset}
                />
              )}
            </div>
          )}

          {rightTab === "voice" && (
            <VoiceStudioPanel
              project={project}
              sourceDatasets={sourceDatasets}
              awsOnline={awsOnline}
              onProjectMutated={onProjectMutated}
              onOpenJobs={onOpenJobs}
            />
          )}
        </div>
      </aside>
    </main>
  );
}
