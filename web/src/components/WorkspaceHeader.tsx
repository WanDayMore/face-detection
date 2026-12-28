import { useState } from "react";
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  Cpu,
  Download,
  FolderSync,
  HardDrive,
  Layers,
  Loader2,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type { JobSpec, WorkspaceInfo } from "../types";
import { formatDflPretrainedMetaBadge } from "../utils/compatibility";
import { computeModelReadiness, formatBytes } from "../utils/studioState";
import { AWSComputeBar } from "./AWSComputeBar";
import { DFLPretrainedImportModal } from "./DFLPretrainedImportModal";

interface WorkspaceHeaderProps {
  workspace: WorkspaceInfo | null;
  jobs: JobSpec[];
  activeProjectName?: string | null;
  onBackToDashboard?: () => void;
  onSwitchWorkspace: (newRoot: string) => Promise<void>;
  onDownloadModel: (key: string) => Promise<void>;
  onRefreshWorkspace?: () => Promise<void>;
  onOpenJobs?: () => void;
  onOpenAws?: () => void;
}

export function WorkspaceHeader({
  workspace,
  jobs,
  activeProjectName,
  onBackToDashboard,
  onSwitchWorkspace,
  onDownloadModel,
  onRefreshWorkspace,
  onOpenJobs,
  onOpenAws,
}: WorkspaceHeaderProps) {
  const [wsModalOpen, setWsModalOpen] = useState(false);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [importDflOpen, setImportDflOpen] = useState(false);
  const [rootInput, setRootInput] = useState("");
  const [switching, setSwitching] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [deletingDflKey, setDeletingDflKey] = useState<string | null>(null);
  const [dflActionError, setDflActionError] = useState<string | null>(null);

  const modelReadiness = computeModelReadiness(workspace?.models ?? []);
  const activeJobsCount = jobs.filter((j) => j.status === "running" || j.status === "pending").length;

  const openWsModal = () => {
    setRootInput(workspace?.root ?? "");
    setWsError(null);
    setWsModalOpen(true);
  };

  const handleSwitch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rootInput.trim()) return;
    setSwitching(true);
    setWsError(null);
    try {
      await onSwitchWorkspace(rootInput.trim());
      setWsModalOpen(false);
    } catch (err: unknown) {
      setWsError(err instanceof Error ? err.message : String(err));
    } finally {
      setSwitching(false);
    }
  };

  const handleModelDownload = async (key: string) => {
    setDownloadingKey(key);
    try {
      await onDownloadModel(key);
    } finally {
      setDownloadingKey(null);
    }
  };

  const handleDflDownload = async (key: string) => {
    setDownloadingKey(`dfl:${key}`);
    setDflActionError(null);
    try {
      await api.downloadDflPretrained(key);
      await onRefreshWorkspace?.();
    } catch (err: unknown) {
      setDflActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingKey(null);
    }
  };

  const handleDflDelete = async (key: string, label: string) => {
    if (!window.confirm(`Delete custom pretrained base "${label}" from models_cache/dfl_pretrained/?`)) {
      return;
    }
    setDeletingDflKey(key);
    setDflActionError(null);
    try {
      await api.deleteDflPretrained(key);
      await onRefreshWorkspace?.();
    } catch (err: unknown) {
      setDflActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingDflKey(null);
    }
  };

  return (
    <>
      <header className="sticky top-0 z-30 border-b border-studio-border bg-studio-panel/95 backdrop-blur px-4 py-2.5 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          {activeProjectName && onBackToDashboard ? (
            <button
              type="button"
              onClick={onBackToDashboard}
              className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 transition"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Projects
            </button>
          ) : null}

          <div className="flex items-center gap-2 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-sky-500/15 border border-sky-400/30 flex items-center justify-center text-sky-400 shrink-0">
              <Layers className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-semibold text-slate-100 truncate">
                  FaceTrack &amp; Swap Studio
                </h1>
                {activeProjectName && (
                  <span className="text-xs text-slate-400 truncate">/ {activeProjectName}</span>
                )}
              </div>
              <button
                type="button"
                onClick={openWsModal}
                title="Switch Workspace Folder (Local or Google Drive for Desktop)"
                className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-sky-400 transition max-w-md truncate"
              >
                <FolderSync className="w-3 h-3 shrink-0" />
                <span className="font-mono truncate">{workspace?.root ?? "Loading workspace..."}</span>
              </button>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {/* Live AWS EC2 GPU Spot Compute & Tailscale Bar */}
          {onOpenAws && (
            <AWSComputeBar session={workspace?.aws_session} onOpenDrawer={onOpenAws} />
          )}

          {/* Local CPU Badge */}
          <div className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border bg-studio-card text-slate-300 border-studio-border">
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
            <span>Local (CPU · ₱0)</span>
          </div>

          {/* Model Cache Button */}
          <button
            type="button"
            onClick={() => setModelsOpen(true)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 transition"
          >
            <HardDrive className="w-3.5 h-3.5 text-sky-400" />
            <span>
              Models ({modelReadiness.installedCount}/{modelReadiness.totalCount})
            </span>
          </button>

          {/* Jobs Button */}
          {onOpenJobs && (
            <button
              type="button"
              onClick={onOpenJobs}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 transition"
            >
              <Activity className={`w-3.5 h-3.5 ${activeJobsCount > 0 ? "text-amber-400 animate-pulse" : "text-slate-400"}`} />
              <span>Jobs</span>
              {activeJobsCount > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-amber-500/20 text-amber-300 text-[10px]">
                  {activeJobsCount}
                </span>
              )}
            </button>
          )}
        </div>
      </header>

      {/* Workspace Path Switcher Modal */}
      {wsModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4">
          <div className="bg-studio-panel border border-studio-border rounded-xl max-w-lg w-full p-5 space-y-4 shadow-2xl">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                <FolderSync className="w-4 h-4 text-sky-400" />
                Switch Shared Workspace Folder
              </h2>
              <button
                type="button"
                onClick={() => setWsModalOpen(false)}
                className="text-slate-400 hover:text-slate-200"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              Point to a local workspace folder (e.g.{" "}
              <code className="text-sky-300">C:\workspace_data</code>). When launching GPU jobs,
              inputs are automatically pre-staged to your S3 bucket at ₱0 before booting an
              ephemeral AWS EC2 Spot worker.
            </p>
            <form onSubmit={handleSwitch} className="space-y-3">
              <input
                type="text"
                value={rootInput}
                onChange={(e) => setRootInput(e.target.value)}
                placeholder="G:\My Drive\face-pipeline"
                className="w-full px-3 py-2 text-sm font-mono bg-studio-bg border border-studio-border rounded-lg text-slate-100 focus:outline-none focus:border-sky-400"
              />
              {wsError && <p className="text-xs text-rose-400">{wsError}</p>}
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setWsModalOpen(false)}
                  className="px-3 py-1.5 text-xs rounded-lg bg-studio-card text-slate-300 hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={switching}
                  className="px-3.5 py-1.5 text-xs font-medium rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 disabled:opacity-50 inline-flex items-center gap-1.5"
                >
                  {switching && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  Apply Workspace
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Model Cache Slide-Over Drawer */}
      {modelsOpen && (
        <div className="fixed inset-0 z-50 bg-black/60 flex justify-end">
          <div className="bg-studio-panel border-l border-studio-border w-full max-w-md h-full flex flex-col shadow-2xl">
            <div className="px-5 py-4 border-b border-studio-border flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Shared Model Cache</h2>
                <p className="text-[11px] font-mono text-slate-400 truncate max-w-xs">
                  {workspace?.models_dir}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setModelsOpen(false)}
                className="text-slate-400 hover:text-slate-200"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {/* V5.2 DeepFaceLab Pretrained Bases (LIAE-UDT & DF-UDT) */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold text-indigo-300 uppercase tracking-wide">
                      DeepFaceLab Pretrained Bases
                    </h3>
                    <p className="text-[10px] text-slate-400">
                      LIAE-UDT &amp; DF-UDT weights · auto-synced to S3 before EC2 boots
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setImportDflOpen(true)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-indigo-500/20 hover:bg-indigo-500/30 text-indigo-200 border border-indigo-400/40 shrink-0"
                  >
                    <Plus className="w-3 h-3" />
                    Import .zip / Folder
                  </button>
                </div>

                {dflActionError && (
                  <p className="text-[11px] text-rose-400 bg-rose-500/10 border border-rose-500/30 rounded-lg px-2.5 py-1.5">
                    {dflActionError}
                  </p>
                )}

                {(workspace?.dfl_pretrained ?? []).map((pt) => {
                  const dlKey = `dfl:${pt.key}`;
                  const dl = workspace?.downloads?.[dlKey];
                  const isDownloading = dl?.status === "downloading" || downloadingKey === dlKey;
                  const isDf = pt.archi.toLowerCase().startsWith("df");
                  return (
                    <div
                      key={pt.key}
                      className="p-3 rounded-xl bg-studio-card border border-studio-border space-y-1.5"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            <span className="text-xs font-semibold text-slate-100 truncate">
                              {pt.label}
                            </span>
                            <span
                              className={`text-[9px] uppercase px-1.5 py-0.5 rounded font-medium ${
                                pt.source === "custom"
                                  ? "bg-indigo-500/20 text-indigo-200 border border-indigo-400/40"
                                  : "bg-slate-800 text-slate-300"
                              }`}
                            >
                              {pt.source}
                            </span>
                          </div>
                          <div
                            className={`inline-block mt-1 px-1.5 py-0.5 rounded text-[10px] font-mono ${
                              isDf
                                ? "bg-indigo-500/15 text-indigo-200 border border-indigo-500/30"
                                : "bg-slate-800/90 text-slate-300 border border-slate-700"
                            }`}
                          >
                            {formatDflPretrainedMetaBadge(pt)}
                          </div>
                          <p className="text-[11px] text-slate-400 mt-1">{pt.description}</p>
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          {pt.installed ? (
                            <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              Cached
                            </span>
                          ) : (
                            <button
                              type="button"
                              disabled={isDownloading}
                              onClick={() => handleDflDownload(pt.key)}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-sky-500/20 hover:bg-sky-500/30 text-sky-300 border border-sky-500/40 disabled:opacity-50"
                            >
                              {isDownloading ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Download className="w-3 h-3" />
                              )}
                              {isDownloading ? "Downloading" : `Get (~${pt.size_mb_approx}MB)`}
                            </button>
                          )}
                          {pt.source === "custom" && (
                            <button
                              type="button"
                              disabled={deletingDflKey === pt.key}
                              onClick={() => handleDflDelete(pt.key, pt.label)}
                              title="Delete custom pretrained base"
                              className="p-1 rounded-md text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 disabled:opacity-50"
                            >
                              {deletingDflKey === pt.key ? (
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                              ) : (
                                <Trash2 className="w-3.5 h-3.5" />
                              )}
                            </button>
                          )}
                        </div>
                      </div>
                      <div className="flex items-center justify-between text-[10px] text-slate-500">
                        <span className="font-mono">{pt.key}</span>
                        <span>~{pt.size_mb_approx} MB</span>
                      </div>
                      {dl?.error && <p className="text-[11px] text-rose-400">{dl.error}</p>}
                    </div>
                  );
                })}
              </div>

              {/* ONNX & MediaPipe Shared Pipeline Weights */}
              <div className="space-y-2.5 pt-2 border-t border-studio-border">
                <h3 className="text-xs font-semibold text-sky-300 uppercase tracking-wide">
                  ONNX &amp; MediaPipe Pipeline Weights
                </h3>
                {(workspace?.models ?? []).map((m) => {
                const dl = workspace?.downloads?.[m.key];
                const isDownloading = dl?.status === "downloading" || downloadingKey === m.key;
                return (
                  <div
                    key={m.key}
                    className="p-3.5 rounded-xl bg-studio-card border border-studio-border space-y-2"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-semibold text-slate-100 font-mono">
                            {m.key}
                          </span>
                          <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                            {m.stage}
                          </span>
                          {m.optional && (
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800/60 text-slate-400">
                              Optional
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-slate-400 mt-1">{m.description}</p>
                      </div>

                      {m.installed ? (
                        <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400 shrink-0">
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          Cached
                        </span>
                      ) : m.key === "buffalo_l" ? (
                        <span className="text-[11px] text-sky-300 shrink-0">Auto on Stage 1</span>
                      ) : (
                        <button
                          type="button"
                          disabled={isDownloading}
                          onClick={() => handleModelDownload(m.key)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-sky-500/20 hover:bg-sky-500/30 text-sky-300 border border-sky-500/40 disabled:opacity-50 shrink-0"
                        >
                          {isDownloading ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : (
                            <Download className="w-3 h-3" />
                          )}
                          {isDownloading ? "Downloading" : `Get (~${m.size_mb_approx}MB)`}
                        </button>
                      )}
                    </div>

                    <div className="flex items-center justify-between text-[11px] text-slate-500">
                      <span>{m.license_note}</span>
                      {m.installed && m.size_bytes ? <span>{formatBytes(m.size_bytes)}</span> : null}
                    </div>
                    {dl?.error && <p className="text-[11px] text-rose-400">{dl.error}</p>}
                  </div>
                );
              })}
              </div>
            </div>
          </div>
        </div>
      )}

      <DFLPretrainedImportModal
        open={importDflOpen}
        onClose={() => setImportDflOpen(false)}
        onImported={async () => {
          await onRefreshWorkspace?.();
        }}
      />
    </>
  );
}
