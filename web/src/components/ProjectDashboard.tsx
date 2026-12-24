import { useState } from "react";
import {
  Cloud,
  Cpu,
  Film,
  FolderOpen,
  Loader2,
  Play,
  Plus,
  Search,
  SlidersHorizontal,
  Trash2,
  Upload,
  Volume2,
} from "lucide-react";
import type { JobSpec, JobTarget, ProjectManifest, Stage1Config } from "../types";
import { activeJobForProject, filterAndSortProjects, formatDuration } from "../utils/studioState";

interface ProjectDashboardProps {
  projects: ProjectManifest[];
  jobs: JobSpec[];
  awsOnline: boolean;
  onCreateFromPath: (videoPath: string, name?: string, copyIntoWorkspace?: boolean) => Promise<void>;
  onUploadVideo: (file: File, name?: string) => Promise<void>;
  onDeleteProject: (projectId: string) => Promise<void>;
  onOpenProject: (projectId: string) => void;
  onQueueStage1: (
    projectId: string,
    target: JobTarget,
    config: Partial<Stage1Config>,
  ) => Promise<void>;
}

const STATUS_STYLE: Record<string, string> = {
  not_started: "bg-slate-800 text-slate-400 border-slate-700",
  queued: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  running: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  failed: "bg-rose-500/15 text-rose-300 border-rose-500/40",
};

export function ProjectDashboard({
  projects,
  jobs,
  awsOnline,
  onCreateFromPath,
  onUploadVideo,
  onDeleteProject,
  onOpenProject,
  onQueueStage1,
}: ProjectDashboardProps) {
  const [importMode, setImportMode] = useState<"path" | "upload">("path");
  const [videoPath, setVideoPath] = useState("");
  const [projectName, setProjectName] = useState("");
  const [copyIntoWs, setCopyIntoWs] = useState(true);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [configProjectId, setConfigProjectId] = useState<string | null>(null);
  const [stage1Cfg, setStage1Cfg] = useState<Partial<Stage1Config>>({
    expected_primary_faces: 2,
    det_thresh: 0.45,
    chunk_frames: 4500,
    render_annotated_qa: true,
  });
  const [busyProjectId, setBusyProjectId] = useState<string | null>(null);

  const filtered = filterAndSortProjects(projects, search);

  const handleImport = async (e: React.FormEvent) => {
    e.preventDefault();
    setCreateError(null);
    setCreating(true);
    try {
      if (importMode === "path") {
        if (!videoPath.trim()) {
          setCreateError("Enter a local or Google Drive video file path.");
          return;
        }
        await onCreateFromPath(videoPath.trim(), projectName.trim() || undefined, copyIntoWs);
        setVideoPath("");
        setProjectName("");
      } else {
        if (!uploadFile) {
          setCreateError("Select a video file to upload.");
          return;
        }
        await onUploadVideo(uploadFile, projectName.trim() || undefined);
        setUploadFile(null);
        setProjectName("");
      }
    } catch (err: unknown) {
      setCreateError(err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleDispatchStage1 = async (projectId: string, target: JobTarget) => {
    setBusyProjectId(projectId);
    try {
      await onQueueStage1(projectId, target, stage1Cfg);
      setConfigProjectId(null);
    } finally {
      setBusyProjectId(null);
    }
  };

  return (
    <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
      {/* New Project Import Card */}
      <section className="bg-studio-panel border border-studio-border rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-100 flex items-center gap-2">
              <Plus className="w-4 h-4 text-sky-400" />
              New Video Project
            </h2>
            <p className="text-xs text-slate-400">
              Import any length MP4, MKV, or MOV video for Stage 1 per-frame SCRFD + ArcFace Re-ID tracking.
            </p>
          </div>
          <div className="inline-flex rounded-lg bg-studio-bg p-1 border border-studio-border">
            <button
              type="button"
              onClick={() => setImportMode("path")}
              className={`px-3 py-1 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition ${
                importMode === "path" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              <FolderOpen className="w-3.5 h-3.5" />
              Local / Drive Path
            </button>
            <button
              type="button"
              onClick={() => setImportMode("upload")}
              className={`px-3 py-1 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition ${
                importMode === "upload" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              Upload File
            </button>
          </div>
        </div>

        <form onSubmit={handleImport} className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          {importMode === "path" ? (
            <div className="md:col-span-6 space-y-1">
              <label className="text-xs text-slate-400">Video File Path</label>
              <input
                type="text"
                value={videoPath}
                onChange={(e) => setVideoPath(e.target.value)}
                placeholder="C:\Videos\interview.mp4 or G:\My Drive\clips\scene01.mp4"
                className="w-full px-3 py-2 text-sm font-mono bg-studio-bg border border-studio-border rounded-lg text-slate-100 focus:outline-none focus:border-sky-400"
              />
            </div>
          ) : (
            <div className="md:col-span-6 space-y-1">
              <label className="text-xs text-slate-400">Video File</label>
              <input
                type="file"
                accept="video/*"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                className="w-full px-3 py-1.5 text-sm bg-studio-bg border border-studio-border rounded-lg text-slate-300 file:mr-3 file:py-1 file:px-2.5 file:rounded file:border-0 file:text-xs file:font-medium file:bg-sky-500/20 file:text-sky-300"
              />
            </div>
          )}

          <div className="md:col-span-3 space-y-1">
            <label className="text-xs text-slate-400">Project Name (optional)</label>
            <input
              type="text"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              placeholder="e.g. Interview Take 2"
              className="w-full px-3 py-2 text-sm bg-studio-bg border border-studio-border rounded-lg text-slate-100 focus:outline-none focus:border-sky-400"
            />
          </div>

          <div className="md:col-span-3 flex items-center gap-2">
            <button
              type="submit"
              disabled={creating}
              className="w-full px-4 py-2 rounded-lg text-sm font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 disabled:opacity-50 inline-flex items-center justify-center gap-2 transition"
            >
              {creating ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
              {creating ? "Probing Video..." : "Import Project"}
            </button>
          </div>

          {importMode === "path" && (
            <label className="md:col-span-12 inline-flex items-center gap-2 text-xs text-slate-400 select-none">
              <input
                type="checkbox"
                checked={copyIntoWs}
                onChange={(e) => setCopyIntoWs(e.target.checked)}
                className="rounded border-studio-border bg-studio-bg text-sky-500"
              />
              Copy video into workspace folder (recommended so AWS S3 pre-staging can sync it reliably)
            </label>
          )}
        </form>

        {createError && <p className="text-xs text-rose-400">{createError}</p>}
      </section>

      {/* Projects List Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-sm font-semibold text-slate-200 uppercase tracking-wider">
          Projects ({filtered.length})
        </h2>
        <div className="relative w-full sm:w-64">
          <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter projects..."
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-studio-panel border border-studio-border rounded-lg text-slate-100 focus:outline-none focus:border-sky-400"
          />
        </div>
      </div>

      {/* Empty State or Cards */}
      {filtered.length === 0 ? (
        <div className="bg-studio-panel/60 border border-dashed border-studio-border rounded-xl p-12 text-center space-y-2">
          <Film className="w-8 h-8 text-slate-500 mx-auto" />
          <p className="text-sm text-slate-300 font-medium">No video projects yet</p>
          <p className="text-xs text-slate-500">
            Import a video above to start Stage 1 detection &amp; persistent Re-ID face tracking.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {filtered.map((proj) => {
            const activeJob = activeJobForProject(jobs, proj.project_id);
            const showCfg = configProjectId === proj.project_id;
            const isBusy = busyProjectId === proj.project_id;

            return (
              <article
                key={proj.project_id}
                className="bg-studio-panel border border-studio-border rounded-xl p-4 flex flex-col justify-between gap-4 hover:border-slate-600 transition"
              >
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="text-sm font-semibold text-slate-100 truncate">{proj.name}</h3>
                      <p className="text-xs font-mono text-slate-400 truncate">
                        {proj.video.filename}
                      </p>
                    </div>
                    <button
                      type="button"
                      title="Delete Project"
                      onClick={() => onDeleteProject(proj.project_id)}
                      className="p-1.5 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 transition"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  {/* Metadata Badges */}
                  <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-300">
                    <span className="px-2 py-0.5 rounded bg-studio-card border border-studio-border">
                      {proj.video.width}×{proj.video.height}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-studio-card border border-studio-border">
                      {proj.video.fps.toFixed(1)} fps
                    </span>
                    <span className="px-2 py-0.5 rounded bg-studio-card border border-studio-border">
                      {formatDuration(proj.video.duration_sec)} ({proj.video.frame_count} frames)
                    </span>
                    {proj.video.has_audio && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-studio-card border border-studio-border text-emerald-300">
                        <Volume2 className="w-3 h-3" />
                        Audio
                      </span>
                    )}
                  </div>

                  {/* Stage 1 & Stage 2 Statuses */}
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    <span
                      className={`px-2 py-0.5 rounded-full border ${
                        STATUS_STYLE[proj.stage1_status] ?? STATUS_STYLE.not_started
                      }`}
                    >
                      Stage 1 Track: {proj.stage1_status.replace("_", " ")}
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full border ${
                        STATUS_STYLE[proj.stage2_status] ?? STATUS_STYLE.not_started
                      }`}
                    >
                      Stage 2 Swap: {proj.stage2_status.replace("_", " ")}
                    </span>
                  </div>

                  {/* Active Job Progress Bar */}
                  {activeJob && (
                    <div className="p-2.5 rounded-lg bg-studio-bg border border-sky-500/30 space-y-1.5">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-sky-300 font-medium truncate">{activeJob.message}</span>
                        <span className="text-slate-400 shrink-0">
                          {Math.round(activeJob.progress * 100)}%
                          {activeJob.fps > 0 ? ` · ${activeJob.fps.toFixed(1)} fps` : ""}
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-sky-400 transition-all duration-300"
                          style={{ width: `${Math.max(4, Math.round(activeJob.progress * 100))}%` }}
                        />
                      </div>
                    </div>
                  )}

                  {/* Inline Stage 1 Config Panel */}
                  {showCfg && (
                    <div className="p-3 rounded-lg bg-studio-bg border border-studio-border space-y-3 text-xs">
                      <div className="grid grid-cols-2 gap-2.5">
                        <label className="space-y-1">
                          <span className="text-slate-400">Primary Faces (1–2)</span>
                          <input
                            type="number"
                            min={1}
                            max={10}
                            value={stage1Cfg.expected_primary_faces ?? 2}
                            onChange={(e) =>
                              setStage1Cfg((c) => ({
                                ...c,
                                expected_primary_faces: Number(e.target.value),
                              }))
                            }
                            className="w-full px-2 py-1 rounded bg-studio-panel border border-studio-border text-slate-100"
                          />
                        </label>
                        <label className="space-y-1">
                          <span className="text-slate-400">Chunk Frames</span>
                          <input
                            type="number"
                            min={30}
                            step={300}
                            value={stage1Cfg.chunk_frames ?? 4500}
                            onChange={(e) =>
                              setStage1Cfg((c) => ({ ...c, chunk_frames: Number(e.target.value) }))
                            }
                            className="w-full px-2 py-1 rounded bg-studio-panel border border-studio-border text-slate-100"
                          />
                        </label>
                        <label className="space-y-1">
                          <span className="text-slate-400">Detection Threshold</span>
                          <input
                            type="number"
                            min={0.1}
                            max={0.95}
                            step={0.05}
                            value={stage1Cfg.det_thresh ?? 0.45}
                            onChange={(e) =>
                              setStage1Cfg((c) => ({ ...c, det_thresh: Number(e.target.value) }))
                            }
                            className="w-full px-2 py-1 rounded bg-studio-panel border border-studio-border text-slate-100"
                          />
                        </label>
                        <label className="flex items-center gap-2 pt-5 text-slate-300">
                          <input
                            type="checkbox"
                            checked={stage1Cfg.render_annotated_qa ?? true}
                            onChange={(e) =>
                              setStage1Cfg((c) => ({ ...c, render_annotated_qa: e.target.checked }))
                            }
                          />
                          Render Annotated QA MP4
                        </label>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => handleDispatchStage1(proj.project_id, "aws")}
                          className="flex-1 py-1.5 px-3 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
                        >
                          <Cloud className="w-3.5 h-3.5" />
                          AWS EC2 GPU {awsOnline ? "(Active)" : "(Uses AWS Drawer Mode)"}
                        </button>
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => handleDispatchStage1(proj.project_id, "local")}
                          className="py-1.5 px-3 rounded-lg bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 font-medium inline-flex items-center gap-1.5 disabled:opacity-50"
                        >
                          <Cpu className="w-3.5 h-3.5" />
                          Local (CPU · ₱0)
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {/* Action Footer */}
                <div className="flex items-center justify-between gap-2 pt-2 border-t border-studio-border/60">
                  <button
                    type="button"
                    onClick={() =>
                      setConfigProjectId(showCfg ? null : proj.project_id)
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 transition"
                  >
                    <SlidersHorizontal className="w-3.5 h-3.5 text-sky-400" />
                    {showCfg ? "Hide Stage 1 Setup" : "Run Stage 1 Track"}
                  </button>

                  <button
                    type="button"
                    onClick={() => onOpenProject(proj.project_id)}
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 transition"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Open Review Studio
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </main>
  );
}
