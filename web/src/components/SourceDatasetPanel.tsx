import { useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Film, Images, UploadCloud } from "lucide-react";
import type { SourceDiversityReport } from "../types";
import { describeReadiness } from "../utils/v2Studio";

interface SourceDatasetPanelProps {
  datasets: SourceDiversityReport[];
  selectedDatasetId: string | null;
  onSelectDataset: (datasetId: string) => void;
  onUploadSourceDataset: (name: string, files: File[]) => Promise<SourceDiversityReport>;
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

export function SourceDatasetPanel({
  datasets,
  selectedDatasetId,
  onSelectDataset,
  onUploadSourceDataset,
}: SourceDatasetPanelProps) {
  const [name, setName] = useState("Lead Actor");
  const [stagedFiles, setStagedFiles] = useState<File[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeReport =
    datasets.find((d) => d.dataset_id === selectedDatasetId) ?? datasets[0] ?? null;

  const photoFiles = stagedFiles.filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp)$/i.test(f.name));
  const videoFiles = stagedFiles.filter((f) => f.type.startsWith("video/") || /\.(mp4|mov|mkv|webm|avi)$/i.test(f.name));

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

  return (
    <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Images className="w-4 h-4 text-sky-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Source Identity Intake (30–50 Photos + Optional Clip)
          </h3>
        </div>
        <span className="text-[10px] text-slate-400">Min 20 varied photos</span>
      </div>

      {/* Upload Controls */}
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
            Choose Media
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept="image/*,video/mp4,video/quicktime,video/webm,.mkv"
            className="hidden"
            onChange={(e) => setStagedFiles(Array.from(e.target.files ?? []))}
          />
        </div>

        {stagedFiles.length > 0 && (
          <div className="flex items-center justify-between gap-2 bg-studio-bg border border-studio-border rounded-md px-2.5 py-2 text-xs">
            <div className="flex items-center gap-3 text-slate-300">
              <span className="inline-flex items-center gap-1">
                <Images className="w-3.5 h-3.5 text-sky-400" />
                {photoFiles.length} photo(s)
              </span>
              {videoFiles.length > 0 && (
                <span className="inline-flex items-center gap-1">
                  <Film className="w-3.5 h-3.5 text-emerald-400" />
                  {videoFiles.length} clip(s)
                </span>
              )}
            </div>
            <button
              type="button"
              disabled={uploading}
              onClick={handleUpload}
              className="px-3 py-1 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-xs"
            >
              {uploading ? "Auditing..." : "Upload & Audit Diversity"}
            </button>
          </div>
        )}

        {error && <p className="text-xs text-rose-400">{error}</p>}
      </div>

      {/* Dataset Selector */}
      {datasets.length > 0 && (
        <div className="space-y-1.5">
          <label className="text-[11px] text-slate-400 block">Active Source Dataset</label>
          <select
            value={activeReport?.dataset_id ?? ""}
            onChange={(e) => onSelectDataset(e.target.value)}
            className="w-full bg-studio-bg border border-studio-border rounded-md px-2.5 py-1.5 text-xs text-slate-100"
          >
            {datasets.map((ds) => (
              <option key={ds.dataset_id} value={ds.dataset_id}>
                {ds.name} — {ds.accepted_count} accepted ({Math.round(ds.overall_score * 100)}% coverage)
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Live Diversity Coverage Meter */}
      {activeReport && (() => {
        const info = describeReadiness(activeReport);
        const badgeStyle =
          info.tone === "emerald"
            ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
            : info.tone === "amber"
              ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
              : "bg-rose-500/20 text-rose-300 border-rose-500/40";
        return (
          <div className="bg-studio-bg border border-studio-border rounded-lg p-2.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border inline-flex items-center gap-1 ${badgeStyle}`}>
                {info.tone === "emerald" ? (
                  <CheckCircle2 className="w-3 h-3" />
                ) : (
                  <AlertTriangle className="w-3 h-3" />
                )}
                {info.badge}
              </span>
              <span className="text-[11px] text-slate-400">
                {activeReport.photo_count} photos
                {activeReport.video_frames_extracted > 0
                  ? ` + ${activeReport.video_frames_extracted} clip frames`
                  : ""}
              </span>
            </div>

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
