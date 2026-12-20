import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, Sparkles, Wrench } from "lucide-react";
import { api } from "../api/client";
import type {
  FrameRecord,
  JobTarget,
  ProjectManifest,
  ReferenceSetMeta,
  Stage2Config,
  SwapperBackendInfo,
  TrackEditFile,
  TrackEditOp,
  TracksIndex,
  TrackSwapAssignment,
} from "../types";
import type { NewTrackEditPayload } from "../utils/editBuilders";
import { computeFetchWindow } from "../utils/overlayMath";
import { MultiTrackTimeline } from "./MultiTrackTimeline";
import { SwapConfiguratorPanel } from "./SwapConfiguratorPanel";
import { TrackInspectorPanel } from "./TrackInspectorPanel";
import { VideoCanvasPlayer } from "./VideoCanvasPlayer";

interface ReviewStudioProps {
  project: ProjectManifest;
  colabOnline: boolean;
  swapperBackends: SwapperBackendInfo[];
  onProjectMutated: () => void;
  onOpenJobs: () => void;
}

const WINDOW_SIZE = 600;

export function ReviewStudio({
  project,
  colabOnline,
  swapperBackends,
  onProjectMutated,
  onOpenJobs,
}: ReviewStudioProps) {
  const [rightTab, setRightTab] = useState<"repair" | "swap">("repair");
  const [tracksIndex, setTracksIndex] = useState<TracksIndex | null>(null);
  const [edits, setEdits] = useState<TrackEditFile | null>(null);
  const [redoStack, setRedoStack] = useState<TrackEditOp[]>([]);
  const [referenceSets, setReferenceSets] = useState<ReferenceSetMeta[]>([]);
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
      const [tracksRes, refsRes] = await Promise.all([
        api.getTracks(project.project_id),
        api.listReferenceSets(project.project_id),
      ]);
      setTracksIndex(tracksRes.index);
      setEdits(tracksRes.edits);
      setReferenceSets(refsRes.reference_sets);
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
  const handleApplyEdit = async (op: NewTrackEditPayload) => {
    setEditBusy(true);
    try {
      const res = await api.appendTrackEdit(project.project_id, op);
      setTracksIndex(res.index);
      setEdits(res.edits);
      setRedoStack([]);
      await invalidateAndRefetchOverlay(currentFrame);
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
      if (res.removed) {
        setRedoStack((prev) => [...prev, res.removed!]);
      }
      await invalidateAndRefetchOverlay(currentFrame);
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
      setRedoStack((prev) => prev.slice(0, -1));
      await invalidateAndRefetchOverlay(currentFrame);
    } finally {
      setEditBusy(false);
    }
  };

  // --- Reference Photo Set & Stage 2 Handlers ---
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
          totalFrames={totalFrames}
          fps={project.video.fps || 30}
          currentFrame={currentFrame}
          selectedTrackId={selectedTrackId}
          onSeekFrame={setCurrentFrame}
          onSelectTrack={setSelectedTrackId}
        />
      </div>

      {/* Right Rail: Track Repair Toolbar & Stage 2 Swap Configurator */}
      <aside className="xl:col-span-4">
        <div className="bg-studio-panel border border-studio-border rounded-xl p-3.5 space-y-3">
          <div className="flex items-center justify-between gap-2 pb-2 border-b border-studio-border">
            <div className="inline-flex rounded-lg bg-studio-bg p-0.5 border border-studio-border text-xs flex-1">
              <button
                type="button"
                onClick={() => setRightTab("repair")}
                className={`flex-1 py-1.5 px-2.5 rounded-md font-medium inline-flex items-center justify-center gap-1.5 transition ${
                  rightTab === "repair"
                    ? "bg-sky-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                <Wrench className="w-3.5 h-3.5" />
                Track Repair
              </button>
              <button
                type="button"
                onClick={() => setRightTab("swap")}
                className={`flex-1 py-1.5 px-2.5 rounded-md font-medium inline-flex items-center justify-center gap-1.5 transition ${
                  rightTab === "swap"
                    ? "bg-emerald-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                <Sparkles className="w-3.5 h-3.5" />
                Stage 2 Swap
              </button>
            </div>
            <button
              type="button"
              onClick={loadStudioData}
              title="Reload tracks & references"
              className="p-1.5 rounded-lg bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-300"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>

          {error && <p className="text-xs text-rose-400">{error}</p>}

          {rightTab === "repair" ? (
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
            />
          ) : (
            <SwapConfiguratorPanel
              project={project}
              index={tracksIndex}
              referenceSets={referenceSets}
              swapperBackends={swapperBackends}
              colabOnline={colabOnline}
              onUploadReferenceSet={handleUploadRefSet}
              onReanalyzeReferenceSet={handleReanalyzeRefSet}
              onDeleteReferenceSet={handleDeleteRefSet}
              onQueueStage2Swap={handleQueueStage2Swap}
              onQueueRenderQa={handleQueueRenderQa}
              onQueueExportFaceset={handleQueueExportFaceset}
            />
          )}
        </div>
      </aside>
    </main>
  );
}
