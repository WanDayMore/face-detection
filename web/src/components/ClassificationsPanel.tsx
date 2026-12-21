import { useMemo, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Download,
  Eye,
  ScanFace,
  Search,
  ShieldCheck,
  Shirt,
  Tag,
  UserCheck,
} from "lucide-react";
import { api } from "../api/client";
import type {
  FrameRecord,
  ProjectObservationsReport,
  TrackObservationProfile,
} from "../types";
import {
  attireBadgeMeta,
  filterTagOccurrences,
  formatDemographicsBadge,
  type ObservationTagCategory,
  sortedProbabilityEntries,
} from "../utils/classifications";
import { trackHexColor } from "../utils/overlayMath";
import { formatDuration } from "../utils/studioState";

interface ClassificationsPanelProps {
  projectId: string;
  observations: ProjectObservationsReport | null;
  currentFrame: number;
  currentFrameRecord: FrameRecord | undefined;
  selectedTrackId: number | null;
  trackLabels: Record<string, string>;
  onSelectTrack: (trackId: number) => void;
  onSeekFrame: (frameIdx: number) => void;
}

type SubView = "profiles" | "live_frame" | "tag_explorer";

export function ClassificationsPanel({
  projectId,
  observations,
  currentFrame,
  currentFrameRecord,
  selectedTrackId,
  trackLabels,
  onSelectTrack,
  onSeekFrame,
}: ClassificationsPanelProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [subView, setSubView] = useState<SubView>("profiles");
  const [tagQuery, setTagQuery] = useState("");
  const [tagCategory, setTagCategory] = useState<ObservationTagCategory>("all");

  const activeProfiles = useMemo(
    () => (observations?.tracks ?? []).filter((t) => !t.ignored),
    [observations?.tracks],
  );

  const activeProfile: TrackObservationProfile | null = useMemo(() => {
    if (activeProfiles.length === 0) return null;
    if (selectedTrackId != null) {
      const found = activeProfiles.find((p) => p.track_id === selectedTrackId);
      if (found) return found;
    }
    return activeProfiles[0];
  }, [activeProfiles, selectedTrackId]);

  const filteredTags = useMemo(
    () => filterTagOccurrences(observations?.tag_index ?? [], tagQuery, tagCategory),
    [observations?.tag_index, tagCategory, tagQuery],
  );

  const handleExportJson = () => {
    if (!observations) return;
    const blob = new Blob([JSON.stringify(observations, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${projectId}_stage1_observations.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const sceneRatios = observations?.scene_attire_ratios ?? {};
  const clothedPct = Math.round((sceneRatios.clothed ?? 0) * 100);
  const partialPct = Math.round((sceneRatios.partially_clothed ?? 0) * 100);
  const nakedPct = Math.round((sceneRatios.naked ?? 0) * 100);

  return (
    <section
      id="classifications-panel"
      className="bg-studio-panel border border-studio-border rounded-xl overflow-hidden"
    >
      {/* Header Bar */}
      <div className="px-3.5 py-2.5 border-b border-studio-border bg-studio-card/60 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <ScanFace className="w-4 h-4 text-sky-400" />
          <h3 className="text-xs font-semibold text-slate-100">
            Classifications &amp; Scene Observations
          </h3>
          <span
            title="All demographic, body-part, clothing, and attire/nudity tags are strictly observational and have zero effect on tracking, training, or swapping."
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] bg-slate-800/90 border border-slate-700 text-slate-300"
          >
            <ShieldCheck className="w-3 h-3 text-emerald-400" />
            Read-Only Observation · No Pipeline Effect
          </span>
        </div>

        <div className="flex items-center gap-2">
          {observations && (
            <div className="hidden sm:flex items-center gap-1.5 text-[10px] text-slate-300 bg-studio-bg px-2.5 py-1 rounded-lg border border-studio-border">
              <span className="text-emerald-300 font-medium">Clothed {clothedPct}%</span>
              <span className="text-slate-600">·</span>
              <span className="text-amber-300 font-medium">Partial {partialPct}%</span>
              <span className="text-slate-600">·</span>
              <span className="text-rose-300 font-medium">Naked {nakedPct}%</span>
            </div>
          )}

          <button
            type="button"
            disabled={!observations}
            onClick={handleExportJson}
            title="Export full observations & classifications JSON report"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-200 disabled:opacity-40"
          >
            <Download className="w-3 h-3 text-sky-400" />
            Export JSON
          </button>

          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            className="p-1 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
          >
            {collapsed ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="p-3.5 space-y-3.5">
          {!observations ? (
            <div className="py-6 text-center text-xs text-slate-400 bg-studio-bg/60 rounded-xl border border-dashed border-studio-border">
              Run Stage 1 tracking to populate 106-point landmarks, subject demographics (gender, age, apparent race), body-part detections (hands, stomach, feet), wardrobe tags, and attire classifications.
            </div>
          ) : (
            <>
              {/* Sub-View Tabs */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
                  <button
                    type="button"
                    onClick={() => setSubView("profiles")}
                    className={`px-3 py-1.5 rounded-md font-medium inline-flex items-center gap-1.5 transition ${
                      subView === "profiles"
                        ? "bg-sky-500 text-slate-950"
                        : "text-slate-300 hover:text-white"
                    }`}
                  >
                    <UserCheck className="w-3.5 h-3.5" />
                    Subject Profiles ({activeProfiles.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setSubView("live_frame")}
                    className={`px-3 py-1.5 rounded-md font-medium inline-flex items-center gap-1.5 transition ${
                      subView === "live_frame"
                        ? "bg-sky-500 text-slate-950"
                        : "text-slate-300 hover:text-white"
                    }`}
                  >
                    <Activity className="w-3.5 h-3.5" />
                    Live Frame #{currentFrame}
                  </button>
                  <button
                    type="button"
                    onClick={() => setSubView("tag_explorer")}
                    className={`px-3 py-1.5 rounded-md font-medium inline-flex items-center gap-1.5 transition ${
                      subView === "tag_explorer"
                        ? "bg-sky-500 text-slate-950"
                        : "text-slate-300 hover:text-white"
                    }`}
                  >
                    <Tag className="w-3.5 h-3.5" />
                    Tag &amp; Attire Explorer ({observations.tag_index.length})
                  </button>
                </div>

                {/* Overall Video Attire Bar */}
                <div className="flex items-center gap-2 text-[11px] text-slate-400">
                  <span>Dominant Scene Attire:</span>
                  <span
                    className={`px-2 py-0.5 rounded border font-semibold ${
                      attireBadgeMeta(observations.dominant_scene_attire).pillClass
                    }`}
                  >
                    {attireBadgeMeta(observations.dominant_scene_attire).label}
                  </span>
                </div>
              </div>

              {/* VIEW 1: SUBJECT PROFILES */}
              {subView === "profiles" && (
                <div className="space-y-3">
                  {/* Subject Selector Bar */}
                  {activeProfiles.length > 0 && (
                    <div className="flex flex-wrap items-center gap-2">
                      {activeProfiles.map((prof) => {
                        const isSel = activeProfile?.track_id === prof.track_id;
                        const tColor = trackHexColor(prof.track_id);
                        const demoSummary = formatDemographicsBadge(prof.demographics);
                        return (
                          <button
                            key={prof.track_id}
                            type="button"
                            onClick={() => onSelectTrack(prof.track_id)}
                            className={`px-2.5 py-1.5 rounded-xl border flex items-center gap-2 text-left transition ${
                              isSel
                                ? "bg-studio-card border-sky-500/70 shadow-sm"
                                : "bg-studio-bg/70 border-studio-border hover:border-slate-600"
                            }`}
                          >
                            {prof.thumbnail_rel_path ? (
                              <img
                                src={api.assetUrl(projectId, prof.thumbnail_rel_path)}
                                alt={prof.label}
                                className="w-8 h-8 rounded-lg object-cover border border-studio-border"
                              />
                            ) : (
                              <div className="w-8 h-8 rounded-lg bg-slate-800 border border-studio-border" />
                            )}
                            <div>
                              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                                <span
                                  className="w-2 h-2 rounded-full"
                                  style={{ backgroundColor: tColor }}
                                />
                                {prof.label}
                              </div>
                              <p className="text-[10px] text-slate-400">
                                {demoSummary || `${prof.frame_count} frames`}
                              </p>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {activeProfile ? (
                    <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
                      {/* Column 1: Demographic Classifications */}
                      <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2.5">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-slate-200">
                            Demographics Profile
                          </span>
                          {activeProfile.demographics && (
                            <span className="text-[10px] font-mono text-slate-400">
                              {activeProfile.demographics.sample_count} samples
                            </span>
                          )}
                        </div>

                        {activeProfile.demographics ? (
                          <div className="space-y-2.5 text-xs">
                            <div className="grid grid-cols-2 gap-2">
                              <div className="p-2 rounded-lg bg-studio-panel border border-studio-border">
                                <p className="text-[10px] text-slate-400">Gender</p>
                                <p className="font-semibold text-slate-100 capitalize mt-0.5">
                                  {activeProfile.demographics.gender}{" "}
                                  <span className="text-[10px] text-sky-400 font-mono">
                                    {(activeProfile.demographics.gender_score * 100).toFixed(0)}%
                                  </span>
                                </p>
                              </div>
                              <div className="p-2 rounded-lg bg-studio-panel border border-studio-border">
                                <p className="text-[10px] text-slate-400">Estimated Age</p>
                                <p className="font-semibold text-slate-100 mt-0.5">
                                  {activeProfile.demographics.age != null
                                    ? `~${activeProfile.demographics.age} yrs`
                                    : "—"}
                                  {activeProfile.demographics.age_bracket && (
                                    <span className="text-[10px] text-slate-400 ml-1">
                                      ({activeProfile.demographics.age_bracket})
                                    </span>
                                  )}
                                </p>
                              </div>
                            </div>

                            {/* Apparent Race / Ethnicity Distribution */}
                            <div className="space-y-1.5">
                              <div className="flex items-center justify-between text-[11px]">
                                <span className="text-slate-400">Apparent Race / Ethnicity</span>
                                <span className="font-medium text-slate-200">
                                  {activeProfile.demographics.apparent_race?.replace(/_/g, "/") ??
                                    "Not evaluated"}
                                </span>
                              </div>
                              {sortedProbabilityEntries(
                                activeProfile.demographics.race_probs,
                                4,
                              ).map((entry) => (
                                <div key={entry.label} className="space-y-0.5">
                                  <div className="flex justify-between text-[10px] text-slate-300">
                                    <span>{entry.label}</span>
                                    <span className="font-mono">
                                      {(entry.prob * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                                    <div
                                      style={{ width: `${Math.min(100, entry.prob * 100)}%` }}
                                      className="h-full bg-sky-400 rounded-full"
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>

                            {/* Top Age Brackets */}
                            {sortedProbabilityEntries(
                              activeProfile.demographics.age_bracket_probs,
                              3,
                            ).length > 0 && (
                              <div className="pt-1.5 border-t border-studio-border/60 space-y-1">
                                <p className="text-[10px] text-slate-400">Age Bracket Confidence</p>
                                <div className="flex flex-wrap gap-1.5">
                                  {sortedProbabilityEntries(
                                    activeProfile.demographics.age_bracket_probs,
                                    3,
                                  ).map((ab) => (
                                    <span
                                      key={ab.label}
                                      className="px-2 py-0.5 rounded bg-studio-panel border border-studio-border text-[10px] text-slate-300 font-mono"
                                    >
                                      {ab.label}y: {(ab.prob * 100).toFixed(0)}%
                                    </span>
                                  ))}
                                </div>
                              </div>
                            )}
                          </div>
                        ) : (
                          <p className="text-[11px] text-slate-500 py-3">
                            No demographic samples collected for this track yet.
                          </p>
                        )}
                      </div>

                      {/* Column 2: Attire / Nudity Classification & Clickable Time-Spans */}
                      <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2.5">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-slate-200">
                            Attire / Exposure Observation
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded border text-[10px] font-semibold ${
                              attireBadgeMeta(activeProfile.dominant_attire).pillClass
                            }`}
                          >
                            {attireBadgeMeta(activeProfile.dominant_attire).label}
                          </span>
                        </div>

                        {/* Stacked Attire Ratio Bar */}
                        <div className="space-y-1">
                          <div className="h-2.5 rounded-full bg-slate-800 overflow-hidden flex">
                            {(["clothed", "partially_clothed", "naked"] as const).map((st) => {
                              const pct = (activeProfile.attire_ratios[st] ?? 0) * 100;
                              if (pct <= 0) return null;
                              return (
                                <div
                                  key={st}
                                  title={`${attireBadgeMeta(st).label}: ${pct.toFixed(1)}%`}
                                  style={{
                                    width: `${pct}%`,
                                    backgroundColor: attireBadgeMeta(st).colorHex,
                                  }}
                                />
                              );
                            })}
                          </div>
                          <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                            <span>
                              Clothed {Math.round((activeProfile.attire_ratios.clothed ?? 0) * 100)}%
                            </span>
                            <span>
                              Partial{" "}
                              {Math.round(
                                (activeProfile.attire_ratios.partially_clothed ?? 0) * 100,
                              )}
                              %
                            </span>
                            <span>
                              Naked {Math.round((activeProfile.attire_ratios.naked ?? 0) * 100)}%
                            </span>
                          </div>
                        </div>

                        {/* Clickable Attire Spans */}
                        <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                          <p className="text-[10px] text-slate-400">
                            Observed Segments (click to seek playhead)
                          </p>
                          {activeProfile.attire_spans.length === 0 ? (
                            <p className="text-[11px] text-slate-500">
                              No body/attire segments associated with this track.
                            </p>
                          ) : (
                            activeProfile.attire_spans.map((sp, idx) => {
                              const meta = attireBadgeMeta(sp.state);
                              return (
                                <button
                                  key={`${sp.start_frame}-${idx}`}
                                  type="button"
                                  onClick={() => onSeekFrame(sp.start_frame)}
                                  className="w-full px-2.5 py-1.5 rounded-lg bg-studio-panel hover:bg-slate-800 border border-studio-border flex items-center justify-between gap-2 text-left text-[11px] transition"
                                >
                                  <span className="inline-flex items-center gap-1.5">
                                    <span
                                      className="w-2 h-2 rounded-full shrink-0"
                                      style={{ backgroundColor: meta.colorHex }}
                                    />
                                    <span className="font-medium text-slate-200">{meta.label}</span>
                                  </span>
                                  <span className="font-mono text-[10px] text-sky-300">
                                    {formatDuration(sp.start_sec)} – {formatDuration(sp.end_sec)}
                                  </span>
                                </button>
                              );
                            })
                          )}
                        </div>
                      </div>

                      {/* Column 3: Body Parts (Hands, Stomach, Feet) & Wardrobe Inventory */}
                      <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-3">
                        <div className="space-y-1.5">
                          <span className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
                            <Eye className="w-3.5 h-3.5 text-cyan-400" />
                            Body Parts &amp; Exposure
                          </span>
                          {activeProfile.body_parts.length === 0 ? (
                            <p className="text-[11px] text-slate-500">
                              No body parts associated with this track.
                            </p>
                          ) : (
                            <div className="grid grid-cols-2 gap-1.5">
                              {activeProfile.body_parts.map((bp) => (
                                <button
                                  key={bp.kind}
                                  type="button"
                                  onClick={() => onSeekFrame(bp.best_frame)}
                                  title={`Jump to best ${bp.kind} frame (#${bp.best_frame})`}
                                  className="p-2 rounded-lg bg-studio-panel hover:bg-slate-800 border border-studio-border text-left transition"
                                >
                                  <div className="flex items-center justify-between text-[11px]">
                                    <span className="font-semibold text-slate-100 capitalize">
                                      {bp.kind}
                                    </span>
                                    <span className="font-mono text-[10px] text-cyan-300">
                                      {Math.round(bp.presence_ratio * 100)}%
                                    </span>
                                  </div>
                                  {(bp.covered_frames > 0 || bp.exposed_frames > 0) && (
                                    <p className="text-[10px] text-slate-400 mt-0.5 font-mono">
                                      cov:{bp.covered_frames}f · exp:{bp.exposed_frames}f
                                    </p>
                                  )}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>

                        <div className="pt-2 border-t border-studio-border/60 space-y-1.5">
                          <span className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
                            <Shirt className="w-3.5 h-3.5 text-indigo-400" />
                            Detected Clothes / Wardrobe
                          </span>
                          {activeProfile.wardrobe.length === 0 ? (
                            <p className="text-[11px] text-slate-500">
                              No specific garments detected on this subject.
                            </p>
                          ) : (
                            <div className="flex flex-wrap gap-1.5">
                              {activeProfile.wardrobe.map((cl) => (
                                <button
                                  key={cl.category}
                                  type="button"
                                  onClick={() => onSeekFrame(cl.best_frame)}
                                  title={`Seek best ${cl.category} frame (#${cl.best_frame})`}
                                  className="px-2 py-1 rounded-lg bg-indigo-500/10 hover:bg-indigo-500/20 border border-indigo-500/30 text-[11px] text-indigo-200 inline-flex items-center gap-1 transition"
                                >
                                  <span>{cl.category}</span>
                                  <span className="text-[10px] font-mono text-indigo-300/80">
                                    {Math.round(cl.presence_ratio * 100)}%
                                  </span>
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-400 py-3">
                      All tracked subjects are currently ignored, or only scene-level body observations exist. Switch to{" "}
                      <button
                        type="button"
                        onClick={() => setSubView("tag_explorer")}
                        className="text-sky-400 underline"
                      >
                        Tag &amp; Attire Explorer
                      </button>{" "}
                      to inspect scene-wide detections.
                    </p>
                  )}
                </div>
              )}

              {/* VIEW 2: LIVE PLAYHEAD FRAME INSPECTOR */}
              {subView === "live_frame" && (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                  {/* Active Faces & Demographics */}
                  <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2">
                    <span className="font-semibold text-slate-200">
                      Faces on Frame #{currentFrame} ({currentFrameRecord?.faces.length ?? 0})
                    </span>
                    {!currentFrameRecord || currentFrameRecord.faces.length === 0 ? (
                      <p className="text-[11px] text-slate-500">No tracked faces on this frame.</p>
                    ) : (
                      currentFrameRecord.faces.map((f) => (
                        <div
                          key={f.track_id}
                          onClick={() => onSelectTrack(f.track_id)}
                          className="p-2 rounded-lg bg-studio-panel border border-studio-border cursor-pointer hover:border-sky-500/50"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-slate-100">
                              {trackLabels[String(f.track_id)] ?? `Face ${f.track_id}`}
                            </span>
                            <span className="text-[10px] font-mono text-emerald-300">
                              {f.kps_106?.length === 106 ? "106-pt mesh" : "5-pt kps"} ·{" "}
                              {(f.det_score * 100).toFixed(0)}%
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-300 mt-0.5">
                            {formatDemographicsBadge(f.demographics) || "Demographics pending"}
                          </p>
                        </div>
                      ))
                    )}
                  </div>

                  {/* Active Body Parts */}
                  <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2">
                    <span className="font-semibold text-slate-200">
                      Body Parts ({currentFrameRecord?.body_parts?.length ?? 0})
                    </span>
                    {!currentFrameRecord?.body_parts ||
                    currentFrameRecord.body_parts.length === 0 ? (
                      <p className="text-[11px] text-slate-500">
                        No hands, stomach, or feet detected on this frame.
                      </p>
                    ) : (
                      <div className="space-y-1.5 max-h-44 overflow-y-auto pr-1">
                        {currentFrameRecord.body_parts.map((bp, i) => (
                          <div
                            key={`${bp.kind}-${i}`}
                            className="px-2.5 py-1.5 rounded-lg bg-studio-panel border border-studio-border flex items-center justify-between"
                          >
                            <div>
                              <span className="font-medium text-cyan-200">{bp.kind}</span>
                              {bp.exposure !== "unknown" && (
                                <span
                                  className={`ml-1.5 px-1.5 py-0.5 rounded text-[10px] ${
                                    bp.exposure === "exposed"
                                      ? "bg-amber-500/20 text-amber-300"
                                      : "bg-emerald-500/15 text-emerald-300"
                                  }`}
                                >
                                  {bp.exposure}
                                </span>
                              )}
                            </div>
                            <span className="text-[10px] font-mono text-slate-400">
                              {bp.track_id != null
                                ? trackLabels[String(bp.track_id)] ?? `#${bp.track_id}`
                                : "scene"}{" "}
                              · {(bp.score * 100).toFixed(0)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Active Clothes & Attire State */}
                  <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-2">
                    <span className="font-semibold text-slate-200">
                      Clothes &amp; Attire Observation
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {(currentFrameRecord?.attire ?? []).map((at, idx) => (
                        <span
                          key={idx}
                          className={`px-2 py-0.5 rounded border text-[11px] font-semibold ${
                            attireBadgeMeta(at.state).pillClass
                          }`}
                        >
                          {at.track_id != null
                            ? `${trackLabels[String(at.track_id)] ?? `#${at.track_id}`}: `
                            : ""}
                          {attireBadgeMeta(at.state).label}
                        </span>
                      ))}
                    </div>

                    {currentFrameRecord?.clothes && currentFrameRecord.clothes.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {currentFrameRecord.clothes.map((cl, idx) => (
                          <span
                            key={`${cl.category}-${idx}`}
                            className="px-2 py-0.5 rounded bg-indigo-500/15 border border-indigo-500/30 text-[11px] text-indigo-200"
                          >
                            {cl.category} ({(cl.area_ratio * 100).toFixed(1)}%)
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="text-[11px] text-slate-500">No garments segmented on frame.</p>
                    )}

                    {currentFrameRecord?.scene_tags && currentFrameRecord.scene_tags.length > 0 && (
                      <div className="pt-1.5 border-t border-studio-border/60 flex flex-wrap gap-1">
                        {currentFrameRecord.scene_tags.map((tg) => (
                          <span
                            key={tg}
                            className="px-1.5 py-0.5 rounded bg-studio-panel text-[10px] font-mono text-slate-400"
                          >
                            {tg}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* VIEW 3: TAG & ATTIRE EXPLORER */}
              {subView === "tag_explorer" && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="inline-flex flex-wrap rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
                      {(
                        [
                          ["all", "All Tags"],
                          ["attire", "Attire / Nudity"],
                          ["body", "Body & Exposure"],
                          ["clothes", "Clothes"],
                          ["demographics", "Demographics"],
                        ] as const
                      ).map(([cat, label]) => (
                        <button
                          key={cat}
                          type="button"
                          onClick={() => setTagCategory(cat)}
                          className={`px-2.5 py-1 rounded-md transition ${
                            tagCategory === cat
                              ? "bg-sky-500 text-slate-950 font-semibold"
                              : "text-slate-300 hover:text-white"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>

                    <div className="relative flex-1 min-w-[180px] max-w-xs">
                      <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={tagQuery}
                        onChange={(e) => setTagQuery(e.target.value)}
                        placeholder="Filter tags (e.g. stomach, naked, dress)…"
                        className="w-full pl-8 pr-2.5 py-1 rounded-lg bg-studio-bg border border-studio-border text-xs text-slate-100"
                      />
                    </div>
                  </div>

                  {filteredTags.length === 0 ? (
                    <p className="text-xs text-slate-500 py-3 text-center">
                      No matching observation tags found.
                    </p>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2 max-h-60 overflow-y-auto pr-1">
                      {filteredTags.map((item) => (
                        <div
                          key={item.tag}
                          className="p-2.5 rounded-xl bg-studio-bg border border-studio-border space-y-1.5"
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-mono font-semibold text-sky-300">{item.tag}</span>
                            <span className="text-[10px] font-mono text-slate-400">
                              {item.total_frames} frames
                            </span>
                          </div>
                          <div className="flex flex-wrap gap-1">
                            {item.spans.slice(0, 8).map((sp, idx) => (
                              <button
                                key={`${sp.start_frame}-${idx}`}
                                type="button"
                                onClick={() => onSeekFrame(sp.start_frame)}
                                className="px-2 py-0.5 rounded bg-studio-panel hover:bg-slate-800 border border-studio-border text-[10px] font-mono text-slate-200 transition"
                              >
                                {formatDuration(sp.start_sec)}–{formatDuration(sp.end_sec)}
                              </button>
                            ))}
                            {item.spans.length > 8 && (
                              <span className="text-[10px] text-slate-500 self-center">
                                +{item.spans.length - 8} more
                              </span>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}
