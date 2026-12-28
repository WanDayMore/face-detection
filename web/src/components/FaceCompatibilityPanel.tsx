import { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ScanFace,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
  Users,
  Wand2,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DFLPretrainedItem,
  FaceCompatibilityReport,
  SourceDiversityReport,
  TracksIndex,
} from "../types";
import {
  buildTrainingMitigationPatch,
  describeCompatibilityGrade,
  sortCompatibilityLeaderboard,
  type TrainingMitigationPatch,
} from "../utils/compatibility";

interface FaceCompatibilityPanelProps {
  projectId: string;
  index: TracksIndex | null;
  datasets: SourceDiversityReport[];
  selectedDatasetId: string | null;
  selectedTrackId: number;
  dflPretrained: DFLPretrainedItem[];
  reports: FaceCompatibilityReport[];
  onReportsChanged: () => Promise<void>;
  onApplyTrainingMitigation: (patch: TrainingMitigationPatch, report: FaceCompatibilityReport) => Promise<void>;
}

export function FaceCompatibilityPanel({
  projectId,
  index,
  datasets,
  selectedDatasetId,
  selectedTrackId,
  dflPretrained,
  reports,
  onReportsChanged,
  onApplyTrainingMitigation,
}: FaceCompatibilityPanelProps) {
  const activeTracks = (index?.tracks ?? []).filter((t) => !t.ignored);
  const effectiveDatasetId = selectedDatasetId ?? datasets[0]?.dataset_id ?? null;
  const effectiveDataset = datasets.find((d) => d.dataset_id === effectiveDatasetId) ?? null;
  const effectiveTrackId =
    activeTracks.some((t) => t.track_id === selectedTrackId)
      ? selectedTrackId
      : (activeTracks[0]?.track_id ?? 1);

  const [tab, setTab] = useState<"dataset" | "screener">("dataset");
  const [candidateName, setCandidateName] = useState("Candidate A");
  const [candidateFiles, setCandidateFiles] = useState<File[]>([]);
  const [useTargetOverride, setUseTargetOverride] = useState(activeTracks.length === 0);
  const [targetFiles, setTargetFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [applyingId, setApplyingId] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const candInputRef = useRef<HTMLInputElement | null>(null);
  const tgtInputRef = useRef<HTMLInputElement | null>(null);

  const leaderboard = sortCompatibilityLeaderboard(reports);
  const activeReport =
    leaderboard.find((r) => r.report_id === expandedId) ?? leaderboard[0] ?? null;

  const handleEvaluateDataset = async () => {
    if (!effectiveDatasetId) {
      setBanner({ kind: "err", text: "Upload or select a Source Dataset above first." });
      return;
    }
    setBusy(true);
    setBanner(null);
    try {
      const created = await api.evaluateDatasetCompatibility(projectId, {
        source_dataset_id: effectiveDatasetId,
        track_id: effectiveTrackId,
      });
      await onReportsChanged();
      setExpandedId(created.report_id);
      setBanner({
        kind: "ok",
        text: `Compatibility scored ${created.overall_score.toFixed(0)}/100 (${describeCompatibilityGrade(created.grade).label}) on local CPU (₱0).`,
      });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleScreenCandidate = async () => {
    if (candidateFiles.length === 0) {
      setBanner({ kind: "err", text: "Select 1–5 clear frontal photos of the candidate to screen." });
      return;
    }
    if (useTargetOverride && targetFiles.length === 0) {
      setBanner({ kind: "err", text: "Upload 1–3 Target override photos or switch back to a Stage 1 Track." });
      return;
    }
    setBusy(true);
    setBanner(null);
    try {
      const created = await api.screenCandidateCompatibility(projectId, {
        candidate_name: candidateName.trim() || `Candidate ${leaderboard.length + 1}`,
        track_id: useTargetOverride ? null : effectiveTrackId,
        candidate_photos: candidateFiles.slice(0, 5),
        target_photos: useTargetOverride ? targetFiles.slice(0, 3) : undefined,
      });
      await onReportsChanged();
      setExpandedId(created.report_id);
      setCandidateFiles([]);
      if (candInputRef.current) candInputRef.current.value = "";
      setCandidateName(`Candidate ${String.fromCharCode(65 + ((leaderboard.length + 1) % 26))}`);
      setBanner({
        kind: "ok",
        text: `Screened "${created.candidate_name}" → ${created.overall_score.toFixed(0)}/100 (${describeCompatibilityGrade(created.grade).label}) at ₱0 CPU.`,
      });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteReport = async (reportId: string) => {
    try {
      await api.deleteCompatibilityReport(projectId, reportId);
      if (expandedId === reportId) setExpandedId(null);
      await onReportsChanged();
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    }
  };

  const handleApplyMitigation = async (report: FaceCompatibilityReport) => {
    setApplyingId(report.report_id);
    setBanner(null);
    try {
      const patch = buildTrainingMitigationPatch(report.mitigation, dflPretrained, "dfl_wf_256_rtm");
      await onApplyTrainingMitigation(patch, report);
      setBanner({
        kind: "ok",
        text: `Applied 1-click tuning: ${patch.archi.toUpperCase()} (${patch.pretrainedModel}), CT=${patch.ctMode.toUpperCase()}, and saved Stage 2 LaMa/relight defaults.`,
      });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setApplyingId(null);
    }
  };

  return (
    <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <ScanFace className="w-4 h-4 text-cyan-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Face Ratio Compatibility Check
          </h3>
        </div>
        <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/15 border border-cyan-500/35 text-cyan-200 font-mono">
          Local CPU · ₱0
        </span>
      </div>

      {/* Mode Tabs */}
      <div className="inline-flex w-full rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
        <button
          type="button"
          onClick={() => setTab("dataset")}
          className={`flex-1 py-1 px-2 rounded-md font-medium transition ${
            tab === "dataset"
              ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          Active Dataset
        </button>
        <button
          type="button"
          onClick={() => setTab("screener")}
          className={`flex-1 py-1 px-2 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
            tab === "screener"
              ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <Users className="w-3 h-3" />
          Quick Screener (1–5 Photos)
        </button>
      </div>

      {tab === "dataset" ? (
        <div className="space-y-2 text-[11px]">
          <p className="text-slate-400 leading-snug">
            Compares resting 478-pt eye, skull, nose, jaw &amp; skin ratios between{" "}
            <strong className="text-slate-200">{effectiveDataset?.name ?? "Source Dataset"}</strong> and{" "}
            <strong className="text-slate-200">Track #{effectiveTrackId}</strong> to catch &ldquo;third-person&rdquo; stretch risk before AWS training.
          </p>
          <button
            type="button"
            disabled={busy || !effectiveDatasetId || activeTracks.length === 0}
            onClick={handleEvaluateDataset}
            className="w-full py-1.5 px-3 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
          >
            <ScanFace className="w-3.5 h-3.5" />
            {busy ? "Analyzing 478-pt Ratios (~3s)..." : "Check Dataset Compatibility (₱0 CPU)"}
          </button>
        </div>
      ) : (
        <div className="space-y-2 text-[11px]">
          <p className="text-slate-400 leading-snug">
            Drop 1–5 clear frontal photos per candidate to rank who fits best before collecting 50+ photos.
          </p>
          <div className="flex gap-2">
            <input
              type="text"
              value={candidateName}
              onChange={(e) => setCandidateName(e.target.value)}
              placeholder="Candidate Name (e.g. Actress A)"
              className="flex-1 bg-studio-bg border border-studio-border rounded-md px-2 py-1 text-xs text-slate-100"
            />
            <button
              type="button"
              onClick={() => candInputRef.current?.click()}
              className="px-2.5 py-1 rounded-md bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-200 inline-flex items-center gap-1"
            >
              <Upload className="w-3 h-3" />
              {candidateFiles.length > 0 ? `${candidateFiles.length} photo(s)` : "1–5 Photos"}
            </button>
            <input
              ref={candInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => setCandidateFiles(Array.from(e.target.files ?? []).slice(0, 5))}
            />
          </div>

          <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={useTargetOverride}
              onChange={(e) => setUseTargetOverride(e.target.checked)}
              className="accent-cyan-400"
            />
            <span>Use Target Photo Override (1–3 photos, if Stage 1 hasn&apos;t run yet)</span>
          </label>

          {useTargetOverride && (
            <div className="flex items-center gap-2 bg-studio-bg border border-studio-border rounded-md p-2">
              <button
                type="button"
                onClick={() => tgtInputRef.current?.click()}
                className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 inline-flex items-center gap-1"
              >
                <Upload className="w-3 h-3" />
                {targetFiles.length > 0 ? `${targetFiles.length} Target Photo(s)` : "Pick 1–3 Target Photos"}
              </button>
              <input
                ref={tgtInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => setTargetFiles(Array.from(e.target.files ?? []).slice(0, 3))}
              />
              <span className="text-[10px] text-slate-400 truncate">
                {targetFiles.map((f) => f.name).join(", ") || "Frontal neutral target frames"}
              </span>
            </div>
          )}

          <button
            type="button"
            disabled={busy || candidateFiles.length === 0 || (useTargetOverride && targetFiles.length === 0)}
            onClick={handleScreenCandidate}
            className="w-full py-1.5 px-3 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {busy ? "Screening Candidate (~3s)..." : "Screen & Add to Leaderboard (₱0 CPU)"}
          </button>
        </div>
      )}

      {banner && (
        <div
          className={`p-2 rounded-md border text-[11px] flex items-start gap-1.5 ${
            banner.kind === "ok"
              ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-200"
              : "bg-rose-500/10 border-rose-500/35 text-rose-200"
          }`}
        >
          {banner.kind === "ok" ? (
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          ) : (
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          )}
          <span>{banner.text}</span>
        </div>
      )}

      {/* Ranked Multi-Candidate Leaderboard */}
      {leaderboard.length > 0 && (
        <div className="space-y-1.5 pt-1 border-t border-studio-border">
          <div className="flex items-center justify-between text-[10px] uppercase tracking-wide text-slate-400">
            <span>Ranked Fit Leaderboard ({leaderboard.length})</span>
            <span>Higher = Less Morph</span>
          </div>
          <div className="space-y-1 max-h-40 overflow-y-auto pr-0.5">
            {leaderboard.map((rep, idx) => {
              const meta = describeCompatibilityGrade(rep.grade);
              const isSelected = activeReport?.report_id === rep.report_id;
              const worst = [...rep.criteria].sort((a, b) => a.score - b.score)[0];
              return (
                <div
                  key={rep.report_id}
                  onClick={() => setExpandedId(rep.report_id)}
                  className={`p-2 rounded-md border cursor-pointer transition flex items-center justify-between gap-2 text-[11px] ${
                    isSelected
                      ? `bg-slate-800/80 ${meta.borderClass}`
                      : "bg-studio-bg border-studio-border hover:border-slate-600"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[10px] text-slate-400">#{idx + 1}</span>
                      <span className="font-semibold text-slate-100 truncate">{rep.candidate_name}</span>
                      <span className="text-[9px] px-1 py-0.2 rounded bg-slate-800 text-slate-400">
                        {rep.mode === "source_dataset" ? "Dataset" : "Quick"}
                      </span>
                    </div>
                    {worst && (
                      <div className="text-[10px] text-slate-400 truncate mt-0.5">
                        Key bottleneck: {worst.label} ({worst.score.toFixed(0)}/100)
                      </div>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <span className={`px-1.5 py-0.5 rounded border font-mono text-[11px] font-semibold ${meta.badgeClass}`}>
                      {rep.overall_score.toFixed(0)}
                    </span>
                    <button
                      type="button"
                      title="Remove from leaderboard"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteReport(rep.report_id);
                      }}
                      className="p-1 text-slate-500 hover:text-rose-400"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Selected Report Detail: Wireframe Overlay + 8-Criterion Breakdown + 1-Click Mitigation */}
      {activeReport && (
        <ActiveReportDetail
          projectId={projectId}
          report={activeReport}
          applying={applyingId === activeReport.report_id}
          onApply={() => handleApplyMitigation(activeReport)}
        />
      )}
    </section>
  );
}

function ActiveReportDetail({
  projectId,
  report,
  applying,
  onApply,
}: {
  projectId: string;
  report: FaceCompatibilityReport;
  applying: boolean;
  onApply: () => void;
}) {
  const [showOverlay, setShowOverlay] = useState(true);
  const [showCriteria, setShowCriteria] = useState(true);
  const gradeMeta = describeCompatibilityGrade(report.grade);

  return (
    <div className={`rounded-lg border bg-studio-bg p-2.5 space-y-2.5 text-[11px] ${gradeMeta.borderClass}`}>
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="font-semibold text-slate-100">{report.candidate_name}</span>
            <span className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold ${gradeMeta.badgeClass}`}>
              {report.overall_score.toFixed(0)}/100 · {gradeMeta.label}
            </span>
          </div>
          <p className="text-[10px] text-slate-400 mt-0.5">
            Ref: {report.ref_neutral_used}/{report.ref_samples_used} neutral · Target:{" "}
            {report.target_neutral_used}/{report.target_samples_used} neutral (
            {report.target_source === "track" ? `Track #${report.track_id}` : "Target Photos"})
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowOverlay((v) => !v)}
          className="text-[10px] text-cyan-300 hover:text-cyan-200 inline-flex items-center gap-0.5 shrink-0"
        >
          {showOverlay ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          Overlay
        </button>
      </div>

      <p className="text-[11px] text-slate-200 leading-snug">{report.third_person_risk_summary}</p>

      {/* Canonical 478-pt Wireframe Overlay */}
      {showOverlay && report.overlay_rel_path && (
        <div className="rounded-md overflow-hidden border border-studio-border bg-black/50">
          <img
            src={`${api.compatibilityOverlayUrl(projectId, report.report_id)}?t=${encodeURIComponent(report.created_at)}`}
            alt={`478-pt compatibility wireframe overlay for ${report.candidate_name}`}
            className="w-full h-auto block"
          />
        </div>
      )}

      {/* 8-Criterion Breakdown */}
      <div className="space-y-1.5">
        <button
          type="button"
          onClick={() => setShowCriteria((v) => !v)}
          className="w-full flex items-center justify-between text-[10px] uppercase tracking-wide text-slate-400 hover:text-slate-200"
        >
          <span>8-Criterion Anthropometric Breakdown</span>
          {showCriteria ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
        </button>
        {showCriteria && (
          <div className="space-y-1.5">
            {report.criteria.map((c) => {
              const barColor =
                c.status === "good"
                  ? "bg-emerald-400"
                  : c.status === "warn"
                    ? "bg-amber-400"
                    : "bg-rose-400";
              return (
                <div key={c.key} className="space-y-0.5">
                  <div className="flex items-center justify-between gap-2 text-[10px]">
                    <span className="text-slate-200 font-medium truncate">
                      {c.label} <span className="text-slate-500">({Math.round(c.weight * 100)}%)</span>
                    </span>
                    <span className="font-mono text-slate-200 shrink-0">{c.score.toFixed(0)}/100</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all ${barColor}`}
                      style={{ width: `${Math.max(4, Math.min(100, c.score))}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[9px] text-slate-400 font-mono">
                    <span>Ref: {c.ref_value_summary}</span>
                    <span>Target: {c.target_value_summary}</span>
                  </div>
                  <p className="text-[10px] text-slate-400 leading-snug">{c.explanation}</p>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Warnings */}
      {report.warnings.length > 0 && (
        <div className="p-2 rounded bg-amber-500/10 border border-amber-500/30 space-y-1 text-[10px] text-amber-200">
          {report.warnings.map((w, i) => (
            <div key={i} className="flex items-start gap-1">
              <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {/* Actionable Mitigation Card + 1-Click Apply */}
      <div className="p-2 rounded-md bg-slate-900/70 border border-studio-border space-y-1.5">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-100">
          <ShieldAlert className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span>{report.mitigation.summary}</span>
        </div>
        {report.mitigation.rationale.length > 0 && (
          <ul className="list-disc pl-4 space-y-0.5 text-[10px] text-slate-300">
            {report.mitigation.rationale.map((line, idx) => (
              <li key={idx}>{line}</li>
            ))}
          </ul>
        )}
        <button
          type="button"
          disabled={applying}
          onClick={onApply}
          className="w-full py-1.5 px-2.5 rounded-md bg-indigo-500 hover:bg-indigo-400 disabled:opacity-50 text-white font-semibold text-[11px] inline-flex items-center justify-center gap-1.5 transition"
        >
          <Wand2 className="w-3.5 h-3.5" />
          {applying ? "Applying Recommended Settings..." : "1-Click Apply Recommended Training & Merge Settings"}
        </button>
      </div>
    </div>
  );
}
