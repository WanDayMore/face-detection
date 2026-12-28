import { useState } from "react";
import { FolderOpen, Loader2, Sparkles, Upload, X } from "lucide-react";
import { api } from "../api/client";
import type { DFLPretrainedItem } from "../types";
import { formatDflPretrainedMetaBadge } from "../utils/compatibility";

interface DFLPretrainedImportModalProps {
  open: boolean;
  onClose: () => void;
  onImported: (model: DFLPretrainedItem) => void | Promise<void>;
}

export function DFLPretrainedImportModal({
  open,
  onClose,
  onImported,
}: DFLPretrainedImportModalProps) {
  const [mode, setMode] = useState<"path" | "upload">("path");
  const [sourcePath, setSourcePath] = useState("");
  const [name, setName] = useState("");
  const [zipFile, setZipFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resultModel, setResultModel] = useState<DFLPretrainedItem | null>(null);

  if (!open) return null;

  const handleClose = () => {
    if (submitting) return;
    setError(null);
    setResultModel(null);
    onClose();
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResultModel(null);

    if (mode === "path") {
      if (!sourcePath.trim()) {
        setError("Enter a local Windows path to a .zip archive or extracted DFL model folder.");
        return;
      }
    } else if (!zipFile) {
      setError("Select a .zip archive containing DeepFaceLab SAEHD weights (.npy / .dat).");
      return;
    }

    setSubmitting(true);
    try {
      const res =
        mode === "path"
          ? await api.importDflPretrainedPath(sourcePath.trim(), name.trim())
          : await api.importDflPretrainedUpload(zipFile!, name.trim());
      setResultModel(res.model);
      await onImported(res.model);
      setSourcePath("");
      setName("");
      setZipFile(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
      <div className="bg-studio-panel border border-studio-border rounded-xl max-w-lg w-full p-5 space-y-4 shadow-2xl">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Import Pretrained DFL Base (DF-UDT / LIAE-UDT)
            </h2>
          </div>
          <button
            type="button"
            onClick={handleClose}
            className="text-slate-400 hover:text-slate-200"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Mode Switcher */}
        <div className="inline-flex w-full rounded-lg bg-studio-bg p-0.5 border border-studio-border text-xs">
          <button
            type="button"
            onClick={() => {
              setMode("path");
              setError(null);
            }}
            className={`flex-1 py-1.5 px-2.5 rounded-md font-medium inline-flex items-center justify-center gap-1.5 transition ${
              mode === "path"
                ? "bg-indigo-500/25 text-indigo-200 border border-indigo-400/50"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <FolderOpen className="w-3.5 h-3.5" />
            Local Path (Fast · 1–2 GB)
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("upload");
              setError(null);
            }}
            className={`flex-1 py-1.5 px-2.5 rounded-md font-medium inline-flex items-center justify-center gap-1.5 transition ${
              mode === "upload"
                ? "bg-indigo-500/25 text-indigo-200 border border-indigo-400/50"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Upload className="w-3.5 h-3.5" />
            Upload .zip File
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          {mode === "path" ? (
            <label className="block space-y-1 text-xs">
              <span className="text-slate-300 font-medium">
                Local .zip Archive or Extracted Model Folder Path
              </span>
              <input
                type="text"
                value={sourcePath}
                onChange={(e) => setSourcePath(e.target.value)}
                placeholder="C:\Users\IsaiahQ\Downloads\DF-UDT-WF-320.zip"
                className="w-full px-3 py-2 text-xs font-mono bg-studio-bg border border-studio-border rounded-lg text-slate-100 focus:outline-none focus:border-indigo-400"
              />
              <span className="text-[10px] text-slate-400 block">
                Unpacks or copies directly on disk (skips browser HTTP upload overhead) and reads{" "}
                <code>*_SAEHD_data.dat</code> automatically.
              </span>
            </label>
          ) : (
            <label className="block space-y-1 text-xs">
              <span className="text-slate-300 font-medium">Select .zip Pretrained Archive</span>
              <input
                type="file"
                accept=".zip,application/zip"
                onChange={(e) => setZipFile(e.target.files?.[0] ?? null)}
                className="w-full text-xs text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-medium file:bg-indigo-500/20 file:text-indigo-200 hover:file:bg-indigo-500/30"
              />
              <span className="text-[10px] text-slate-400 block">
                Streamed to disk in 4 MB chunks. Must contain DFL SAEHD weights (<code>.npy</code> /{" "}
                <code>*_SAEHD_data.dat</code>).
              </span>
            </label>
          )}

          <label className="block space-y-1 text-xs">
            <span className="text-slate-300 font-medium">Display Name (optional)</span>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. DF-UDT WF 320 (DeepfakeVFX)"
              className="w-full px-3 py-2 text-xs bg-studio-bg border border-studio-border rounded-lg text-slate-100 focus:outline-none focus:border-indigo-400"
            />
          </label>

          {/* Reference note for top DeepfakeVFX WF DF-UDT bases */}
          <div className="p-2.5 rounded-lg bg-slate-900/70 border border-slate-700/70 text-[11px] text-slate-300 space-y-1">
            <div className="font-semibold text-indigo-300">
              Recommended Whole-Face DF-UDT Pretrains (DeepfakeVFX, Free Login)
            </div>
            <ul className="list-disc pl-4 space-y-0.5 text-[10px] text-slate-400">
              <li>
                <strong className="text-slate-200">DF-UDT WF 320</strong> (540k iters ·{" "}
                <code>ae360/e90/d90</code>) — Best 24 GB cinema quality (<code>g6.2xlarge</code>)
              </li>
              <li>
                <strong className="text-slate-200">DF-UDT WF 224</strong> (1M iters ·{" "}
                <code>ae256/e64/d64</code>) — Fastest &amp; lowest AWS Spot cost
              </li>
              <li>
                <strong className="text-slate-200">DF-UDT WF 384</strong> (1M iters ·{" "}
                <code>ae384/e84/d84</code>) — Ultra detail (tight 24 GB VRAM, batch 4)
              </li>
            </ul>
            <p className="text-[10px] text-slate-500 pt-0.5">
              Imported models are auto-synced to S3 at ₱0 before EC2 boots (ETag-skipped on subsequent runs).
            </p>
          </div>

          {resultModel && (
            <div className="p-2.5 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-xs text-emerald-200 space-y-1">
              <div className="font-semibold">Imported: {resultModel.label}</div>
              <div className="font-mono text-[11px] text-emerald-300">
                {formatDflPretrainedMetaBadge(resultModel)}
              </div>
            </div>
          )}

          {error && (
            <p className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/30 rounded-lg p-2">
              {error}
            </p>
          )}

          <div className="flex justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={handleClose}
              disabled={submitting}
              className="px-3 py-1.5 text-xs rounded-lg bg-studio-card text-slate-300 hover:bg-slate-800 disabled:opacity-50"
            >
              {resultModel ? "Done" : "Cancel"}
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="px-3.5 py-1.5 text-xs font-medium rounded-lg bg-indigo-500 hover:bg-indigo-400 text-white disabled:opacity-50 inline-flex items-center gap-1.5"
            >
              {submitting && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              {mode === "path" ? "Import From Local Path" : "Upload & Import .zip"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
