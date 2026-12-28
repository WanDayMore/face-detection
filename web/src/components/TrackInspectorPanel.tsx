import { useEffect, useMemo, useState } from "react";
import {
  ArrowRightLeft,
  Check,
  Eye,
  EyeOff,
  GitMerge,
  Pencil,
  Redo2,
  Scissors,
  Undo2,
} from "lucide-react";
import { api } from "../api/client";
import type { TrackEditFile, TrackEditOp, TracksIndex } from "../types";
import { attireBadgeMeta, formatDemographicsBadge } from "../utils/classifications";
import {
  buildIgnoreOp,
  buildMergeOp,
  buildReassignRangeOp,
  buildRenameOp,
  buildSplitOp,
  resolveMergeTarget,
  type NewTrackEditPayload,
} from "../utils/editBuilders";
import { trackHexColor } from "../utils/overlayMath";

interface TrackInspectorPanelProps {
  projectId: string;
  index: TracksIndex | null;
  edits: TrackEditFile | null;
  currentFrame: number;
  selectedTrackId: number | null;
  redoStack: TrackEditOp[];
  busy: boolean;
  onSelectTrack: (trackId: number) => void;
  onSeekFrame: (frameIdx: number) => void;
  onApplyEdit: (op: NewTrackEditPayload) => Promise<void>;
  onUndo: () => Promise<void>;
  onRedo: () => Promise<void>;
  onInspectClassifications?: (trackId: number) => void;
}

export function TrackInspectorPanel({
  projectId,
  index,
  edits,
  currentFrame,
  selectedTrackId,
  redoStack,
  busy,
  onSelectTrack,
  onSeekFrame,
  onApplyEdit,
  onUndo,
  onRedo,
  onInspectClassifications,
}: TrackInspectorPanelProps) {
  const [roleFilter, setRoleFilter] = useState<"all" | "primary" | "minor">("all");
  const [checkedIds, setCheckedIds] = useState<number[]>([]);
  const [mergeTargetChoice, setMergeTargetChoice] = useState<number | null>(null);
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameText, setRenameText] = useState("");

  const [rangeStart, setRangeStart] = useState(0);
  const [rangeEnd, setRangeEnd] = useState(30);
  const [reassignTargetId, setReassignTargetId] = useState<number>(1);
  const [localError, setLocalError] = useState<string | null>(null);

  const tracks = useMemo(() => index?.tracks ?? [], [index]);
  const visibleTracks = tracks.filter((t) => {
    if (roleFilter === "primary") return t.role === "primary" && !t.ignored;
    if (roleFilter === "minor") return t.role === "minor" || t.ignored;
    return true;
  });

  // Drop stale checked IDs whenever tracks change (e.g. after merge/undo)
  useEffect(() => {
    const valid = new Set(tracks.map((t) => t.track_id));
    setCheckedIds((prev) => {
      const next = prev.filter((id) => valid.has(id));
      return next.length === prev.length ? prev : next;
    });
  }, [tracks]);

  const selectedTrack = tracks.find((t) => t.track_id === selectedTrackId) ?? null;
  const effectiveMergeTarget = useMemo(
    () => resolveMergeTarget(checkedIds, mergeTargetChoice, selectedTrackId, tracks),
    [checkedIds, mergeTargetChoice, selectedTrackId, tracks],
  );
  const checkedTrackObjs = useMemo(
    () => tracks.filter((t) => checkedIds.includes(t.track_id)),
    [tracks, checkedIds],
  );
  const effectiveTargetTrack =
    tracks.find((t) => t.track_id === effectiveMergeTarget) ?? null;

  const runEdit = async (fn: () => NewTrackEditPayload) => {
    setLocalError(null);
    try {
      const op = fn();
      await onApplyEdit(op);
    } catch (err: unknown) {
      setLocalError(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleCheck = (tid: number) => {
    setCheckedIds((prev) =>
      prev.includes(tid) ? prev.filter((id) => id !== tid) : [...prev, tid],
    );
  };

  const handleMergeChecked = async () => {
    if (effectiveMergeTarget == null) return;
    const validChecked = checkedTrackObjs.map((t) => t.track_id);
    if (validChecked.length < 2) return;
    await runEdit(() => buildMergeOp(validChecked, effectiveMergeTarget));
    setCheckedIds([]);
    setMergeTargetChoice(null);
    onSelectTrack(effectiveMergeTarget);
  };

  const handleRenameSubmit = async (tid: number) => {
    await runEdit(() => buildRenameOp(tid, renameText));
    setRenamingId(null);
  };

  return (
    <div className="space-y-4">
      {/* Undo / Redo & Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
          {(["all", "primary", "minor"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setRoleFilter(tab)}
              className={`px-2 py-1 rounded-md capitalize transition ${
                roleFilter === tab
                  ? "bg-sky-500 text-slate-950 font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={busy || !edits || edits.operations.length === 0}
            onClick={onUndo}
            title="Undo last track edit"
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 disabled:opacity-40"
          >
            <Undo2 className="w-3 h-3" />
            Undo ({edits?.operations.length ?? 0})
          </button>
          <button
            type="button"
            disabled={busy || redoStack.length === 0}
            onClick={onRedo}
            title="Redo undone edit"
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 disabled:opacity-40"
          >
            <Redo2 className="w-3 h-3" />
            Redo
          </button>
        </div>
      </div>

      {localError && <p className="text-xs text-rose-400">{localError}</p>}

      {/* Merge Checked Action */}
      {checkedTrackObjs.length >= 2 && effectiveMergeTarget != null && (
        <div className="p-2.5 rounded-lg bg-sky-500/10 border border-sky-500/40 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="inline-flex items-center gap-1.5 text-[11px] text-sky-200 flex-1 min-w-0">
              <span className="shrink-0">Merge {checkedTrackObjs.length} into</span>
              <select
                value={effectiveMergeTarget}
                onChange={(e) => setMergeTargetChoice(Number(e.target.value))}
                className="bg-studio-bg border border-sky-500/40 rounded px-1.5 py-0.5 text-[11px] font-semibold text-white min-w-0 flex-1"
              >
                {checkedTrackObjs.map((t) => (
                  <option key={t.track_id} value={t.track_id}>
                    {t.label} (#{t.track_id} · {t.frame_count}f{t.ignored ? " · ignored" : ""})
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              disabled={busy}
              onClick={handleMergeChecked}
              className="px-2.5 py-1 rounded-md text-[11px] font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 inline-flex items-center gap-1 shrink-0"
            >
              <GitMerge className="w-3 h-3" />
              Merge
            </button>
          </div>
          {effectiveTargetTrack?.ignored && (
            <p className="text-[10px] text-amber-300">
              Note: {effectiveTargetTrack.label} is currently ignored — un-ignore it after merging to see it on the timeline.
            </p>
          )}
        </div>
      )}

      {/* Track Thumbnail Cards */}
      {visibleTracks.length === 0 ? (
        <p className="text-xs text-slate-400 py-4 text-center">
          No tracks in this view. Run Stage 1 tracking first.
        </p>
      ) : (
        <div className="space-y-2 max-h-[38vh] overflow-y-auto pr-1">
          {visibleTracks.map((t) => {
            const isSelected = t.track_id === selectedTrackId;
            const isChecked = checkedIds.includes(t.track_id);
            const color = t.ignored ? "#64748b" : trackHexColor(t.track_id);
            const isRenaming = renamingId === t.track_id;

            return (
              <div
                key={t.track_id}
                onClick={() => onSelectTrack(t.track_id)}
                className={`p-2.5 rounded-xl border flex items-center gap-2.5 cursor-pointer transition ${
                  isSelected
                    ? "bg-studio-card border-sky-500/60"
                    : "bg-studio-bg/70 border-studio-border hover:border-slate-600"
                }`}
              >
                <input
                  type="checkbox"
                  checked={isChecked}
                  onClick={(e) => e.stopPropagation()}
                  onChange={() => toggleCheck(t.track_id)}
                  title="Select for merging"
                  className="rounded border-studio-border bg-studio-bg text-sky-500"
                />

                {t.thumbnail_rel_path ? (
                  <img
                    src={api.assetUrl(projectId, t.thumbnail_rel_path)}
                    alt={t.label}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectTrack(t.track_id);
                      onSeekFrame(t.best_frame);
                    }}
                    title={`Jump to best frame #${t.best_frame}`}
                    className={`w-11 h-11 rounded-lg object-cover border border-studio-border shrink-0 ${
                      t.ignored ? "opacity-40 grayscale" : ""
                    }`}
                  />
                ) : (
                  <div className="w-11 h-11 rounded-lg bg-slate-800 border border-studio-border shrink-0" />
                )}

                <div className="min-w-0 flex-1">
                  {isRenaming ? (
                    <div
                      className="flex items-center gap-1"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="text"
                        value={renameText}
                        autoFocus
                        onChange={(e) => setRenameText(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") handleRenameSubmit(t.track_id);
                          if (e.key === "Escape") setRenamingId(null);
                        }}
                        className="w-full px-1.5 py-0.5 text-xs bg-studio-bg border border-sky-400 rounded text-slate-100"
                      />
                      <button
                        type="button"
                        onClick={() => handleRenameSubmit(t.track_id)}
                        className="p-1 rounded bg-sky-500 text-slate-950"
                      >
                        <Check className="w-3 h-3" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: color }}
                      />
                      <span
                        className={`text-xs font-semibold truncate ${
                          t.ignored ? "line-through text-slate-500" : "text-slate-100"
                        }`}
                      >
                        {t.label}
                      </span>
                      <span
                        className={`text-[9px] px-1.5 py-0.5 rounded uppercase ${
                          t.role === "primary"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {t.role}
                      </span>
                    </div>
                  )}
                  <p className="text-[10px] font-mono text-slate-400 mt-0.5">
                    ID #{t.track_id} · {t.frame_count}f · avg {(t.mean_det_score * 100).toFixed(0)}%
                  </p>
                  {(t.demographics || (t.dominant_attire && t.dominant_attire !== "unknown")) && (
                    <div className="flex flex-wrap items-center gap-1 mt-1">
                      {formatDemographicsBadge(t.demographics) && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-800/90 border border-slate-700 text-[9px] text-slate-300 truncate">
                          {formatDemographicsBadge(t.demographics)}
                        </span>
                      )}
                      {t.dominant_attire && t.dominant_attire !== "unknown" && (
                        <span
                          className={`px-1.5 py-0.5 rounded border text-[9px] font-medium ${
                            attireBadgeMeta(t.dominant_attire).pillClass
                          }`}
                        >
                          {attireBadgeMeta(t.dominant_attire).label}
                        </span>
                      )}
                      {onInspectClassifications && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onInspectClassifications(t.track_id);
                          }}
                          className="text-[9px] text-sky-400 hover:underline ml-0.5"
                        >
                          Dossier
                        </button>
                      )}
                    </div>
                  )}
                </div>

                <div className="flex items-center gap-1 shrink-0" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    title="Rename track"
                    onClick={() => {
                      setRenamingId(t.track_id);
                      setRenameText(t.label);
                    }}
                    className="p-1.5 rounded-lg text-slate-400 hover:text-sky-300 hover:bg-slate-800"
                  >
                    <Pencil className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    title={t.ignored ? "Restore track" : "Ignore track"}
                    onClick={() => runEdit(() => buildIgnoreOp(t.track_id, !t.ignored))}
                    className={`p-1.5 rounded-lg hover:bg-slate-800 ${
                      t.ignored ? "text-amber-400" : "text-slate-400 hover:text-rose-300"
                    }`}
                  >
                    {t.ignored ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Split & Range Reassignment Repair Box */}
      {selectedTrack && (
        <div className="p-3 rounded-xl bg-studio-bg border border-studio-border space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-200">
              Repair: {selectedTrack.label} (#{selectedTrack.track_id})
            </span>
            <span className="font-mono text-[10px] text-sky-400">Playhead #{currentFrame}</span>
          </div>

          {/* Split at Playhead */}
          <button
            type="button"
            disabled={busy}
            onClick={() => runEdit(() => buildSplitOp(selectedTrack.track_id, currentFrame, tracks))}
            className="w-full py-1.5 px-3 rounded-lg bg-studio-card hover:bg-slate-800 border border-studio-border text-slate-200 font-medium inline-flex items-center justify-center gap-1.5 disabled:opacity-40"
          >
            <Scissors className="w-3.5 h-3.5 text-amber-400" />
            Split Track at Playhead (Frame {currentFrame})
          </button>

          {/* Reassign Frame Range */}
          <div className="pt-2 border-t border-studio-border/60 space-y-2">
            <p className="text-[11px] text-slate-400 font-medium flex items-center gap-1">
              <ArrowRightLeft className="w-3 h-3 text-sky-400" />
              Reassign Frame Range to Another Track
            </p>
            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1">
                <div className="flex justify-between text-[10px] text-slate-400">
                  <span>Start</span>
                  <button
                    type="button"
                    onClick={() => setRangeStart(currentFrame)}
                    className="text-sky-400 hover:underline"
                  >
                    Use Playhead
                  </button>
                </div>
                <input
                  type="number"
                  min={0}
                  value={rangeStart}
                  onChange={(e) => setRangeStart(Number(e.target.value))}
                  className="w-full px-2 py-1 rounded bg-studio-panel border border-studio-border text-slate-100 font-mono"
                />
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[10px] text-slate-400">
                  <span>End</span>
                  <button
                    type="button"
                    onClick={() => setRangeEnd(currentFrame)}
                    className="text-sky-400 hover:underline"
                  >
                    Use Playhead
                  </button>
                </div>
                <input
                  type="number"
                  min={0}
                  value={rangeEnd}
                  onChange={(e) => setRangeEnd(Number(e.target.value))}
                  className="w-full px-2 py-1 rounded bg-studio-panel border border-studio-border text-slate-100 font-mono"
                />
              </div>
            </div>

            <div className="flex items-center gap-2">
              <select
                value={reassignTargetId}
                onChange={(e) => setReassignTargetId(Number(e.target.value))}
                className="flex-1 px-2 py-1.5 rounded bg-studio-panel border border-studio-border text-slate-100 text-xs"
              >
                {tracks
                  .filter((t) => t.track_id !== selectedTrack.track_id)
                  .map((t) => (
                    <option key={t.track_id} value={t.track_id}>
                      To {t.label} (#{t.track_id})
                    </option>
                  ))}
              </select>
              <button
                type="button"
                disabled={busy || tracks.length < 2}
                onClick={() =>
                  runEdit(() =>
                    buildReassignRangeOp(
                      selectedTrack.track_id,
                      rangeStart,
                      rangeEnd,
                      reassignTargetId,
                    ),
                  )
                }
                className="px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold disabled:opacity-40"
              >
                Reassign
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
