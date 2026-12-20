import { useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Film, Images, Plus, UploadCloud, X } from "lucide-react";
import type { SourceDiversityReport } from "../types";
import { describeReadiness } from "../utils/v2Studio";

interface SourceDatasetPanelProps {
  datasets: SourceDiversityReport[];
  selectedDatasetId: string | null;
  onSelectDataset: (datasetId: string) => void;
  onUploadSourceDataset: (name: string, files: File[]) => Promise<SourceDiversityReport>;
  onAppendSourceDatasetMedia: (datasetId: string, files: File[]) => Promise<SourceDiversityReport>;
}

function CoverageBar({ label, value }: { label: string; value: number }) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  const barColor =
    pct >= 75 ? "bg-emerald-400" : pct >= 45 ? "bg-amber-400" : "bg-rose-400";
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-300">{label}</span>
        <span className="font-mono text-slate-200">{pct}%</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div className={`h-full rounded-full transition-all ${barColor}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function mergeUniqueFiles(prev: File[], incoming: File[]): File[] {
  const seen = new Set(prev.map((f) => `${f.name}:${f.size}:${f.lastModified}`));
  const next = [...prev];
  for (const f of incoming) {
    const key = `${f.name}:${f.size}:${f.lastModified}`;
    if (!seen.has(key)) {
      seen.add(key);
      next.push(f);
    }
  }
  return next;
}

export function SourceDatasetPanel({
  datasets,
  selectedDatasetId,
  onSelectDataset,
  onUploadSourceDataset,
  onAppendSourceDatasetMedia,
}: SourceDatasetPanelProps) {
  const [name, setName] = useState("Lead Actor");
  const [stagedFiles, setStagedFiles] = useState<File[]>([]);
  const [uploading, setUploading] = useState(false);
  const [appending, setAppending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const appendInputRef = useRef<HTMLInputElement | null>(null);

  const activeReport =
    datasets.find((d) => d.dataset_id === selectedDatasetId) ?? datasets[0] ?? null;

  const photoFiles = stagedFiles.filter(
    (f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp)$/i.test(f.name),
  );
  const videoFiles = stagedFiles.filter(
    (f) => f.type.startsWith("video/") || /\.(mp4|mov|mkv|webm|avi)$/i.test(f.name),
  );

  const handleUpload = async () => {
    if (stagedFiles.length === 0) return;
    setUploading(true);
    setError(null);
    try {
      const created = await onUploadSourceDataset(name.trim() || "Source Identity", stagedFiles);
      onSelectDataset(created.dataset_id);
      setStagedFiles([]);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  };

  const handleAppendToActive = async (files: File[]) => {
    if (!activeReport || files.length === 0) return;
    setAppending(true);
    setError(null);
    try {
      await onAppendSourceDatasetMedia(activeReport.dataset_id, files);
      if (appendInputRef.current) appendInputRef.current.value = "";
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAppending(false);
    }
  };

  return (
    <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Images className="w-4 h-4 text-sky-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Source Identity Intake (Photos + Multiple Videos)
          </h3>
        </div>
        <span className="text-[10px] text-slate-400">Multi-clip ready</span>
      </div>

      {/* Upload Controls (appends selections across multiple folders) */}
      <div className="space-y-2">
        <div className="flex gap-2">
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Actor / Identity Name"
            className="flex-1 bg-studio-bg border border-studio-border rounded-md px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-2.5 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 border border-studio-border text-xs text-slate-200 inline-flex items-center gap-1.5"
          >
            <UploadCloud className="w-3.5 h-3.5" />
            {stagedFiles.length > 0 ? "Add More Files" : "Choose Media"}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept="image/*,video/mp4,video/quicktime,video/webm,.mkv,.avi"
            className="hidden"
            onChange={(e) => {
              const picked = Array.from(e.target.files ?? []);
              if (picked.length > 0) {
                setStagedFiles((prev) => mergeUniqueFiles(prev, picked));
              }
              e.target.value = "";
            }}
          />
        </div>

        {stagedFiles.length > 0 && (
          <div className="bg-studio-bg border border-studio-border rounded-md px-2.5 py-2 text-xs space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-3 text-slate-300">
                <span className="inline-flex items-center gap-1">
                  <Images className="w-3.5 h-3.5 text-sky-400" />
                  {photoFiles.length} photo(s)
                </span>
                <span className="inline-flex items-center gap-1">
                  <Film className="w-3.5 h-3.5 text-emerald-400" />
                  {videoFiles.length} video(s)
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setStagedFiles([])}
                  title="Clear staged files"
                  className="p-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-slate-200"
                >
                  <X className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  disabled={uploading}
                  onClick={handleUpload}
                  className="px-3 py-1 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-xs"
                >
                  {uploading ? "Auditing..." : "Upload & Audit"}
                </button>
              </div>
            </div>
            {videoFiles.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-0.5">
                {videoFiles.map((vf) => (
                  <span
                    key={`${vf.name}:${vf.size}`}
                    className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[10px] text-emerald-200 truncate max-w-[180px]"
                  >
                    {vf.name}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {error && <p className="text-xs text-rose-400">{error}</p>}
      </div>

      {/* Dataset Selector */}
      {datasets.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label className="text-[11px] text-slate-400 block">Active Source Dataset</label>
            {activeReport && (
              <>
                <button
                  type="button"
                  disabled={appending}
                  onClick={() => appendInputRef.current?.click()}
                  className="text-[11px] text-sky-400 hover:text-sky-300 disabled:opacity-50 inline-flex items-center gap-1 font-medium"
                >
                  <Plus className="w-3 h-3" />
                  {appending ? "Adding Media..." : "Add Photos / Videos"}
                </button>
                <input
                  ref={appendInputRef}
                  type="file"
                  multiple
                  accept="image/*,video/mp4,video/quicktime,video/webm,.mkv,.avi"
                  className="hidden"
                  onChange={(e) => {
                    const picked = Array.from(e.target.files ?? []);
                    if (picked.length > 0) {
                      void handleAppendToActive(picked);
                    }
                  }}
                />
              </>
            )}
          </div>
          <select
            value={activeReport?.dataset_id ?? ""}
            onChange={(e) => onSelectDataset(e.target.value)}
            className="w-full bg-studio-bg border border-studio-border rounded-md px-2.5 py-1.5 text-xs text-slate-100"
          >
            {datasets.map((ds) => (
              <option key={ds.dataset_id} value={ds.dataset_id}>
                {ds.name} — {ds.photo_count} photos
                {(ds.video_count ?? 0) > 0 ? `, ${ds.video_count} vid(s)` : ""} · {ds.accepted_count} accepted (
                {Math.round(ds.overall_score * 100)}%)
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Live Diversity Coverage Meter */}
      {activeReport &&
        (() => {
          const info = describeReadiness(activeReport);
          const badgeStyle =
            info.tone === "emerald"
              ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
              : info.tone === "amber"
                ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                : "bg-rose-500/20 text-rose-300 border-rose-500/40";
          const vidCount = activeReport.video_count ?? 0;
          const vidNames = activeReport.video_filenames ?? [];
          return (
            <div className="bg-studio-bg border border-studio-border rounded-lg p-2.5 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border inline-flex items-center gap-1 ${badgeStyle}`}
                >
                  {info.tone === "emerald" ? (
                    <CheckCircle2 className="w-3 h-3" />
                  ) : (
                    <AlertTriangle className="w-3 h-3" />
                  )}
                  {info.badge}
                </span>
                <span className="text-[11px] text-slate-400">
                  {activeReport.photo_count} photos
                  {vidCount > 0
                    ? ` + ${vidCount} video(s) (${activeReport.video_frames_extracted} frames)`
                    : activeReport.video_frames_extracted > 0
                      ? ` + ${activeReport.video_frames_extracted} clip frames`
                      : ""}
                </span>
              </div>

              {vidNames.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {vidNames.map((vn) => (
                    <span
                      key={vn}
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-800 border border-studio-border text-[10px] text-slate-300 max-w-[200px] truncate"
                    >
                      <Film className="w-2.5 h-2.5 text-emerald-400 shrink-0" />
                      {vn}
                    </span>
                  ))}
                </div>
              )}

              <p className="text-[11px] text-slate-300">{info.summary}</p>

              <div className="grid grid-cols-2 gap-2.5">
                <CoverageBar label="Yaw Angles (L/C/R)" value={activeReport.yaw_coverage} />
                <CoverageBar label="Pitch (Up/Mid/Down)" value={activeReport.pitch_coverage} />
                <CoverageBar label="Expressions" value={activeReport.expression_coverage} />
                <CoverageBar label="Lighting Variety" value={activeReport.lighting_coverage} />
              </div>

              {activeReport.missing_tips.length > 0 && (
                <div className="border-t border-studio-border pt-2 space-y-1">
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-amber-300">
                    Coverage Tips
                  </p>
                  <ul className="space-y-0.5 text-[11px] text-slate-300 list-disc list-inside">
                    {activeReport.missing_tips.map((tip, i) => (
                      <li key={i}>{tip}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          );
        })()}
    </section>
  );
}
