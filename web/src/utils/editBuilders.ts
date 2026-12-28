import type { JobSpec, TrackEditOp, TrackSummary } from "../types";

export type NewTrackEditPayload = Omit<TrackEditOp, "id" | "created_at">;

export function buildRenameOp(trackId: number, label: string): NewTrackEditPayload {
  const clean = label.trim();
  if (!clean) {
    throw new Error("Track label cannot be empty.");
  }
  return {
    op: "rename",
    track_id: trackId,
    label: clean,
  };
}

export function buildIgnoreOp(trackId: number, ignored: boolean): NewTrackEditPayload {
  return {
    op: "ignore",
    track_id: trackId,
    ignored,
  };
}

export function resolveMergeTarget(
  checkedIds: number[],
  preferredTargetId: number | null,
  selectedTrackId: number | null,
  tracks: TrackSummary[],
): number | null {
  const validTrackMap = new Map(tracks.map((t) => [t.track_id, t]));
  const validChecked = Array.from(new Set(checkedIds)).filter((id) => validTrackMap.has(id));
  if (validChecked.length < 2) return null;

  if (preferredTargetId != null && validChecked.includes(preferredTargetId)) {
    return preferredTargetId;
  }
  if (selectedTrackId != null && validChecked.includes(selectedTrackId)) {
    const sel = validTrackMap.get(selectedTrackId);
    if (sel && !sel.ignored) return selectedTrackId;
  }

  // Prefer non-ignored checked track with the largest frame count so surviving track never vanishes
  const nonIgnored = validChecked.filter((id) => !validTrackMap.get(id)?.ignored);
  const pool = nonIgnored.length > 0 ? nonIgnored : validChecked;
  let best = pool[0];
  let bestFrames = validTrackMap.get(best)?.frame_count ?? -1;
  for (const id of pool.slice(1)) {
    const fc = validTrackMap.get(id)?.frame_count ?? -1;
    if (fc > bestFrames) {
      best = id;
      bestFrames = fc;
    }
  }
  return best;
}

export function buildMergeOp(
  selectedTrackIds: number[],
  targetTrackId: number,
): NewTrackEditPayload {
  const sources = Array.from(new Set(selectedTrackIds)).filter((id) => id !== targetTrackId);
  if (sources.length === 0) {
    throw new Error("Select at least one other track to merge into the target track.");
  }
  return {
    op: "merge",
    source_track_ids: sources,
    target_track_id: targetTrackId,
  };
}

export function nextAvailableTrackId(tracks: TrackSummary[]): number {
  const maxId = tracks.reduce((acc, t) => Math.max(acc, t.track_id), 0);
  return maxId + 1;
}

export function buildSplitOp(
  trackId: number,
  atFrame: number,
  existingTracks: TrackSummary[],
): NewTrackEditPayload {
  const frame = Math.max(0, Math.round(atFrame));
  return {
    op: "split",
    track_id: trackId,
    at_frame: frame,
    new_track_id: nextAvailableTrackId(existingTracks),
  };
}

export function buildReassignRangeOp(
  sourceTrackId: number,
  startFrame: number,
  endFrame: number,
  targetTrackId: number,
): NewTrackEditPayload {
  if (sourceTrackId === targetTrackId) {
    throw new Error("Source and target tracks must be different.");
  }
  const s = Math.max(0, Math.round(Math.min(startFrame, endFrame)));
  const e = Math.max(s, Math.round(Math.max(startFrame, endFrame)));
  return {
    op: "reassign_range",
    source_track_id: sourceTrackId,
    start_frame: s,
    end_frame: e,
    target_track_id: targetTrackId,
  };
}

export function estimateJobEtaSec(job: JobSpec): number | null {
  if (job.status !== "running" || job.fps <= 0 || job.total_frames <= 0) {
    return null;
  }
  const remaining = Math.max(0, job.total_frames - job.processed_frames);
  return Math.round(remaining / job.fps);
}
