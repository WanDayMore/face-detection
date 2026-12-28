import { Activity, Ban, CheckCircle2, Clock, Cloud, Cpu, X, XCircle } from "lucide-react";
import type { JobSpec } from "../types";
import { estimateJobEtaSec } from "../utils/editBuilders";
import { formatDuration } from "../utils/studioState";

interface JobMonitorDrawerProps {
  open: boolean;
  jobs: JobSpec[];
  onClose: () => void;
  onCancelJob: (jobId: string) => Promise<void>;
}

const JOB_LABELS: Record<JobSpec["job_type"], string> = {
  stage1_track: "Stage 1 · Detection & Re-ID Tracking",
  render_qa: "Render Annotated QA MP4",
  stage2_swap: "Stage 2 · Face Swapping & VFX Render",
  export_faceset: "Stage 2B · Aligned Faceset Export",
  extract_dense_faceset: "V3 · 478-pt Dense Faceset Extraction",
  train_dfl_model: "V3 · Real DFL Whole-Face SAEHD Training",
  render_merge_preview: "V3 · Sample-Frame VFX + LaMa Previews",
  voice_prepare_stems: "V5 · Voice Stem Separation & Diarization",
  voice_train_model: "V5 · Applio RVC v2 Voice Training",
  voice_convert_audio: "V5 · Voice Conversion & Audio Take",
};

export function JobMonitorDrawer({ open, jobs, onClose, onCancelJob }: JobMonitorDrawerProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/60 flex justify-end">
      <div className="bg-studio-panel border-l border-studio-border w-full max-w-md h-full flex flex-col shadow-2xl">
        <div className="px-5 py-4 border-b border-studio-border flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-sky-400" />
            <h2 className="text-sm font-semibold text-slate-100">Live Job Queue ({jobs.length})</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-200"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {jobs.length === 0 ? (
            <p className="text-xs text-slate-500 text-center py-8">No jobs queued yet.</p>
          ) : (
            jobs.map((job) => {
              const eta = estimateJobEtaSec(job);
              const pct = Math.round(job.progress * 100);
              const canCancel = job.status === "pending" || job.status === "running";

              return (
                <div
                  key={job.job_id}
                  className="p-3.5 rounded-xl bg-studio-card border border-studio-border space-y-2 text-xs"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="font-semibold text-slate-100 truncate">
                        {JOB_LABELS[job.job_type] ?? job.job_type}
                      </p>
                      <p className="text-[10px] font-mono text-slate-400">
                        {job.job_id} · Project {job.project_id}
                      </p>
                    </div>

                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] border bg-studio-bg border-studio-border text-slate-300 shrink-0">
                      {job.target === "aws" ? (
                        <Cloud className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <Cpu className="w-3 h-3 text-sky-400" />
                      )}
                      {job.target === "aws" ? "AWS EC2" : "Local CPU"}
                    </span>
                  </div>

                  {/* Progress bar */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-slate-300 truncate">{job.message}</span>
                      <span className="font-mono text-slate-400 shrink-0">{pct}%</span>
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className={`h-full transition-all duration-300 ${
                          job.status === "completed"
                            ? "bg-emerald-400"
                            : job.status === "failed" || job.status === "cancelled"
                              ? "bg-rose-400"
                              : "bg-sky-400"
                        }`}
                        style={{ width: `${Math.max(job.status === "pending" ? 5 : 2, pct)}%` }}
                      />
                    </div>
                  </div>

                  {/* Stats Footer */}
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-400">
                    <div className="flex items-center gap-2 font-mono">
                      {job.total_chunks > 0 && (
                        <span>
                          {job.job_type === "train_dfl_model"
                            ? `Step ${job.current_chunk.toLocaleString()}/${job.total_chunks.toLocaleString()}`
                            : `Chunk ${job.current_chunk}/${job.total_chunks}`}
                        </span>
                      )}
                      {job.fps > 0 && (
                        <span>
                          {job.job_type === "train_dfl_model"
                            ? `${job.fps.toFixed(2)} it/s`
                            : `${job.fps.toFixed(1)} fps`}
                        </span>
                      )}
                      {eta !== null && (
                        <span className="inline-flex items-center gap-0.5 text-sky-300">
                          <Clock className="w-3 h-3" />
                          ETA {formatDuration(eta)}
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {job.status === "completed" && (
                        <span className="inline-flex items-center gap-1 text-emerald-400">
                          <CheckCircle2 className="w-3 h-3" /> Done
                        </span>
                      )}
                      {job.status === "failed" && (
                        <span className="inline-flex items-center gap-1 text-rose-400">
                          <XCircle className="w-3 h-3" /> Failed
                        </span>
                      )}
                      {canCancel && (
                        <button
                          type="button"
                          onClick={() => onCancelJob(job.job_id)}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30"
                        >
                          <Ban className="w-3 h-3" /> Cancel
                        </button>
                      )}
                    </div>
                  </div>

                  {job.error && (
                    <pre className="p-2 rounded bg-studio-bg text-[10px] text-rose-300 overflow-x-auto max-h-24">
                      {job.error}
                    </pre>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
