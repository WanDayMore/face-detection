import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Scissors,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { AttireSpan, TracksIndex, WarningMarker } from "../types";
import { attireBadgeMeta } from "../utils/classifications";
import { trackHexColor } from "../utils/overlayMath";
import { formatDuration } from "../utils/studioState";

interface MultiTrackTimelineProps {
  index: TracksIndex | null;
  attireSpans?: AttireSpan[];
  totalFrames: number;
  fps: number;
  currentFrame: number;
  selectedTrackId: number | null;
  onSeekFrame: (frameIdx: number) => void;
  onSelectTrack: (trackId: number) => void;
}

const WARNING_COLORS: Record<WarningMarker["kind"], string> = {
  low_confidence: "bg-amber-400",
  scene_cut_handoff: "bg-sky-400",
  overlap: "bg-rose-400",
  track_birth: "bg-violet-400",
  steep_angle_bridge: "bg-orange-400",
  occluder_overlap: "bg-fuchsia-400",
};

export function MultiTrackTimeline({
  index,
  attireSpans = [],
  totalFrames,
  fps,
  currentFrame,
  selectedTrackId,
  onSeekFrame,
  onSelectTrack,
}: MultiTrackTimelineProps) {
  const [zoom, setZoom] = useState(1);
  const [showMinor, setShowMinor] = useState(false);
  const [warningFilter, setWarningFilter] = useState<WarningMarker["kind"] | "all">("all");

  const safeTotal = Math.max(1, totalFrames);
  const tracks = index?.tracks ?? [];
  const primaryTracks = tracks.filter((t) => t.role === "primary" && !t.ignored);
  const minorTracks = tracks.filter((t) => t.role !== "primary" || t.ignored);
  const visibleTracks = showMinor ? [...primaryTracks, ...minorTracks] : primaryTracks;

  const warnings = useMemo(() => {
    const all = index?.warnings ?? [];
    if (warningFilter === "all") return all;
    return all.filter((w) => w.kind === warningFilter);
  }, [index?.warnings, warningFilter]);

  const jumpWarning = (dir: -1 | 1) => {
    if (warnings.length === 0) return;
    if (dir === 1) {
      const next = warnings.find((w) => w.frame_idx > currentFrame) ?? warnings[0];
      onSeekFrame(next.frame_idx);
    } else {
      const prevs = warnings.filter((w) => w.frame_idx < currentFrame);
      const prev = prevs.length > 0 ? prevs[prevs.length - 1] : warnings[warnings.length - 1];
      onSeekFrame(prev.frame_idx);
    }
  };

  const handleTrackBarClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    onSeekFrame(Math.round(ratio * (safeTotal - 1)));
  };

  const playheadPct = (currentFrame / Math.max(1, safeTotal - 1)) * 100;

  return (
    <section className="bg-studio-panel border border-studio-border rounded-xl p-3 space-y-3">
      {/* Timeline Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-slate-200">Multi-Track Presence Timeline</span>
          {minorTracks.length > 0 && (
            <button
              type="button"
              onClick={() => setShowMinor((v) => !v)}
              className="px-2 py-0.5 rounded bg-studio-card border border-studio-border text-[11px] text-slate-300 hover:text-white"
            >
              {showMinor ? "Hide" : "Show"} {minorTracks.length} Minor/Ignored
            </button>
          )}
        </div>

        {/* Warning Marker Jump Controls */}
        <div className="flex flex-wrap items-center gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
          <select
            value={warningFilter}
            onChange={(e) => setWarningFilter(e.target.value as WarningMarker["kind"] | "all")}
            className="px-2 py-1 rounded bg-studio-bg border border-studio-border text-[11px] text-slate-200"
          >
            <option value="all">All Markers ({index?.warnings.length ?? 0})</option>
            <option value="low_confidence">Low Confidence</option>
            <option value="scene_cut_handoff">Scene Cuts</option>
            <option value="overlap">Face Overlaps</option>
            <option value="occluder_overlap">Foreground Occluders</option>
            <option value="steep_angle_bridge">Steep-Angle Bridges</option>
            <option value="track_birth">Track Births</option>
          </select>
          <button
            type="button"
            disabled={warnings.length === 0}
            onClick={() => jumpWarning(-1)}
            title="Jump to previous warning"
            className="p-1 rounded bg-studio-card border border-studio-border text-slate-300 hover:text-white disabled:opacity-40"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={warnings.length === 0}
            onClick={() => jumpWarning(1)}
            title="Jump to next warning"
            className="p-1 rounded bg-studio-card border border-studio-border text-slate-300 hover:text-white disabled:opacity-40"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>

          {/* Zoom Controls */}
          <div className="flex items-center gap-1 ml-2 pl-2 border-l border-studio-border">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(1, z / 2))}
              className="p-1 rounded bg-studio-card border border-studio-border text-slate-300 hover:text-white"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-[11px] text-slate-400 w-7 text-center">{zoom}x</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(16, z * 2))}
              className="p-1 rounded bg-studio-card border border-studio-border text-slate-300 hover:text-white"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Scrollable Zoomed Timeline Lanes */}
      <div className="overflow-x-auto pb-1">
        <div style={{ width: `${zoom * 100}%`, minWidth: "100%" }} className="space-y-1.5">
          {/* Scrubber + Warning Markers Ruler */}
          <div
            onClick={handleTrackBarClick}
            className="relative h-7 rounded-lg bg-studio-bg border border-studio-border cursor-pointer overflow-hidden"
          >
            {/* Tick labels */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => (
              <span
                key={frac}
                style={{ left: `${frac * 100}%` }}
                className="absolute top-1 -translate-x-1/2 text-[9px] font-mono text-slate-500 pointer-events-none select-none"
              >
                {formatDuration((frac * (safeTotal - 1)) / Math.max(1, fps))}
              </span>
            ))}

            {/* Clickable Warning Dots */}
            {warnings.map((w, idx) => {
              const leftPct = (w.frame_idx / Math.max(1, safeTotal - 1)) * 100;
              return (
                <button
                  key={`${w.frame_idx}-${w.kind}-${idx}`}
                  type="button"
                  title={`${w.message} (frame ${w.frame_idx})`}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    onSeekFrame(w.frame_idx);
                  }}
                  style={{ left: `${leftPct}%` }}
                  className={`absolute bottom-1 -translate-x-1/2 w-2 h-2 rounded-full ${WARNING_COLORS[w.kind]} hover:scale-150 transition`}
                />
              );
            })}

            {/* Playhead line */}
            <div
              style={{ left: `${playheadPct}%` }}
              className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_6px_#38bdf8] pointer-events-none"
            />
          </div>

          {/* Per-Track Presence Lanes */}
          {visibleTracks.length === 0 ? (
            <div className="py-4 text-center text-xs text-slate-500 bg-studio-bg/60 rounded-lg border border-dashed border-studio-border">
              {index
                ? "All tracks are currently hidden or ignored."
                : "Run Stage 1 face tracking to populate the multi-track timeline."}
            </div>
          ) : (
            visibleTracks.map((track) => {
              const color = track.ignored ? "#64748b" : trackHexColor(track.track_id);
              const isSelected = selectedTrackId === track.track_id;
              return (
                <div
                  key={track.track_id}
                  onClick={() => onSelectTrack(track.track_id)}
                  className={`flex items-center gap-2 rounded-lg p-1 border cursor-pointer transition ${
                    isSelected
                      ? "bg-studio-card border-sky-500/60"
                      : "bg-studio-bg/70 border-studio-border/70 hover:border-slate-600"
                  }`}
                >
                  <div className="w-32 shrink-0 px-1.5 flex items-center justify-between gap-1 text-[11px]">
                    <span className="truncate font-medium text-slate-200 flex items-center gap-1.5">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: color }}
                      />
                      <span className={track.ignored ? "line-through text-slate-500" : ""}>
                        {track.label}
                      </span>
                    </span>
                    <span className="text-[10px] font-mono text-slate-500">{track.frame_count}f</span>
                  </div>

                  <div
                    onClick={handleTrackBarClick}
                    className="relative flex-1 h-5 rounded bg-slate-900/90 overflow-hidden"
                  >
                    {track.spans.map((sp, sIdx) => {
                      const left = (sp.start_frame / Math.max(1, safeTotal - 1)) * 100;
                      const width = Math.max(
                        0.4,
                        ((sp.end_frame - sp.start_frame + 1) / safeTotal) * 100,
                      );
                      return (
                        <div
                          key={`${sp.start_frame}-${sIdx}`}
                          title={`${track.label}: frames ${sp.start_frame}–${sp.end_frame}`}
                          style={{
                            left: `${left}%`,
                            width: `${width}%`,
                            backgroundColor: color,
                            opacity: track.ignored ? 0.35 : 0.8,
                          }}
                          className="absolute inset-y-1 rounded-sm"
                        />
                      );
                    })}
                    {/* Playhead indicator */}
                    <div
                      style={{ left: `${playheadPct}%` }}
                      className="absolute inset-y-0 w-0.5 bg-white/90 pointer-events-none"
                    />
                  </div>
                </div>
              );
            })
          )}

          {/* V4.2 Foreground Occluders Holdout Lane */}
          {(index?.occluders?.length ?? 0) > 0 && (
            <div className="flex items-center gap-2 rounded-lg p-1 border bg-fuchsia-950/20 border-fuchsia-500/30">
              <div className="w-32 shrink-0 px-1.5 flex items-center justify-between gap-1 text-[10px] text-fuchsia-200">
                <span className="truncate font-semibold">Fg Occluders</span>
                <span className="font-mono text-fuchsia-300/80">{index!.occluders!.length}obj</span>
              </div>
              <div
                onClick={handleTrackBarClick}
                className="relative flex-1 h-5 rounded bg-slate-900/90 overflow-hidden cursor-pointer"
              >
                {index!.occluders!.flatMap((occ) =>
                  occ.spans.map((sp, sIdx) => {
                    const left = (sp.start_frame / Math.max(1, safeTotal - 1)) * 100;
                    const width = Math.max(
                      0.5,
                      ((sp.end_frame - sp.start_frame + 1) / safeTotal) * 100,
                    );
                    return (
                      <button
                        key={`${occ.occluder_id}-${sp.start_frame}-${sIdx}`}
                        type="button"
                        title={`${occ.label} (${occ.holdout_enabled ? "Holdout ON" : "Holdout OFF"}): frames ${sp.start_frame}–${sp.end_frame}`}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          onSeekFrame(sp.start_frame);
                        }}
                        style={{
                          left: `${left}%`,
                          width: `${width}%`,
                          backgroundColor: occ.holdout_enabled ? "#e879f9" : "#64748b",
                          opacity: occ.holdout_enabled ? 0.88 : 0.4,
                        }}
                        className="absolute inset-y-1 rounded-sm hover:brightness-125 transition"
                      />
                    );
                  }),
                )}
                <div
                  style={{ left: `${playheadPct}%` }}
                  className="absolute inset-y-0 w-0.5 bg-white/90 pointer-events-none"
                />
              </div>
            </div>
          )}

          {/* Scene Attire / Exposure Observation Lane (Read-Only Telemetry) */}
          {attireSpans.length > 0 && (
            <div className="flex items-center gap-2 rounded-lg p-1 border bg-studio-bg/50 border-studio-border/60">
              <div className="w-32 shrink-0 px-1.5 flex items-center justify-between gap-1 text-[10px] text-slate-300">
                <span className="truncate font-medium">Attire Observe</span>
                <span className="font-mono text-slate-500">{attireSpans.length}s</span>
              </div>
              <div
                onClick={handleTrackBarClick}
                className="relative flex-1 h-4 rounded bg-slate-900/90 overflow-hidden cursor-pointer"
              >
                {attireSpans.map((sp, sIdx) => {
                  const meta = attireBadgeMeta(sp.state);
                  const left = (sp.start_frame / Math.max(1, safeTotal - 1)) * 100;
                  const width = Math.max(
                    0.4,
                    ((sp.end_frame - sp.start_frame + 1) / safeTotal) * 100,
                  );
                  return (
                    <div
                      key={`${sp.start_frame}-${sp.state}-${sIdx}`}
                      title={`Observed Attire: ${meta.label} (frames ${sp.start_frame}–${sp.end_frame})`}
                      style={{
                        left: `${left}%`,
                        width: `${width}%`,
                        backgroundColor: meta.colorHex,
                        opacity: 0.78,
                      }}
                      className="absolute inset-y-0.5 rounded-sm"
                    />
                  );
                })}
                <div
                  style={{ left: `${playheadPct}%` }}
                  className="absolute inset-y-0 w-0.5 bg-white/90 pointer-events-none"
                />
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-4 text-[10px] text-slate-400 pt-1 border-t border-studio-border/50">
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-amber-400" /> Low Confidence
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-sky-400" /> Scene Cut
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-rose-400" /> Face Overlap
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-fuchsia-400" /> Fg Occluder
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-orange-400" /> Steep Bridge
        </span>
        <span className="inline-flex items-center gap-1">
          <Scissors className="w-3 h-3 text-slate-500" /> Click any bar or marker to jump playhead
        </span>
      </div>
    </section>
  );
}
