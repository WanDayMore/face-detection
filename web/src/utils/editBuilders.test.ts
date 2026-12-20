import { describe, expect, it } from "vitest";
import type { JobSpec, TrackSummary } from "../types";
import {
  buildIgnoreOp,
  buildMergeOp,
  buildReassignRangeOp,
  buildRenameOp,
  buildSplitOp,
  estimateJobEtaSec,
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
});
