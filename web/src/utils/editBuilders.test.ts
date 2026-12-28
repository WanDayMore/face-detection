import { describe, expect, it } from "vitest";
import type { JobSpec, TrackSummary } from "../types";
import {
  buildIgnoreOp,
  buildMergeOp,
  buildReassignRangeOp,
  buildRenameOp,
  buildSplitOp,
  estimateJobEtaSec,
  resolveMergeTarget,
} from "./editBuilders";

describe("editBuilders utilities", () => {
  it("builds rename, ignore, and merge payloads safely", () => {
    expect(buildRenameOp(1, "  Host  ")).toEqual({ op: "rename", track_id: 1, label: "Host" });
    expect(() => buildRenameOp(1, "   ")).toThrow();

    expect(buildIgnoreOp(3, true)).toEqual({ op: "ignore", track_id: 3, ignored: true });

    expect(buildMergeOp([1, 2, 3, 2], 1)).toEqual({
      op: "merge",
      source_track_ids: [2, 3],
      target_track_id: 1,
    });
    expect(() => buildMergeOp([1], 1)).toThrow();
  });

  it("auto-computes next Track ID for split and normalizes reassign_range bounds", () => {
    const tracks = [{ track_id: 1 }, { track_id: 4 }] as TrackSummary[];
    expect(buildSplitOp(1, 150.4, tracks)).toEqual({
      op: "split",
      track_id: 1,
      at_frame: 150,
      new_track_id: 5,
    });

    // Reversed bounds get normalized automatically
    expect(buildReassignRangeOp(2, 500, 320, 1)).toEqual({
      op: "reassign_range",
      source_track_id: 2,
      start_frame: 320,
      end_frame: 500,
      target_track_id: 1,
    });
    expect(() => buildReassignRangeOp(2, 10, 20, 2)).toThrow();
  });

  it("estimates ETA in seconds for running jobs", () => {
    const running = {
      status: "running",
      fps: 25,
      processed_frames: 500,
      total_frames: 1500,
    } as JobSpec;
    expect(estimateJobEtaSec(running)).toBe(40);
    expect(estimateJobEtaSec({ ...running, status: "pending" })).toBeNull();
  });

  it("never lets an unchecked, ignored, or stale selectedTrackId hijack a merge target", () => {
    const tracks = [
      { track_id: 1, frame_count: 500, ignored: false },
      { track_id: 2, frame_count: 1200, ignored: false },
      { track_id: 3, frame_count: 80, ignored: false },
      { track_id: 7, frame_count: 90, ignored: true },
    ] as TrackSummary[];

    // Unchecked selectedTrackId (7) MUST NOT hijack merge of [1, 2, 3]; picks highest frame_count (2)
    expect(resolveMergeTarget([1, 2, 3], null, 7, tracks)).toBe(2);

    // Ignored selectedTrackId (7) even when checked prefers non-ignored checked track (2) unless explicitly chosen
    expect(resolveMergeTarget([2, 7], null, 7, tracks)).toBe(2);

    // Explicit user dropdown choice is always respected when checked
    expect(resolveMergeTarget([1, 2, 3], 3, 1, tracks)).toBe(3);

    // Stale/deleted selectedTrackId (99) is ignored
    expect(resolveMergeTarget([1, 3], null, 99, tracks)).toBe(1);
  });
});
