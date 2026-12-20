import { describe, expect, it } from "vitest";
import type { ReferenceSetMeta, SwapperBackendInfo, TrackSummary, TrackSwapAssignment } from "../types";
import { reconcileAssignments, validateSwapAssignments } from "./swapValidation";

const tracks = [
  { track_id: 1, label: "Host", ignored: false },
  { track_id: 2, label: "Guest", ignored: false },
] as TrackSummary[];

const backends: SwapperBackendInfo[] = [
  {
    name: "inswapper_128",
    input_size: 128,
    supports_multi_reference: true,
    requires_trained_checkpoint: false,
  },
];

const refA = { ref_set_id: "ref_a", name: "Actor A" } as ReferenceSetMeta;

describe("swapValidation", () => {
  it("preserves user toggles and backfills ref_set_id when a reference set is uploaded later", () => {
    // User enabled Track 1 BEFORE uploading any reference set -> ref_set_id started null
    const prev: Record<number, TrackSwapAssignment> = {
      1: {
        track_id: 1,
        enabled: true,
        mode: "reference_set",
        ref_set_id: null,
        trained_backend: "inswapper_128",
        trained_model_path: null,
      },
    };

    const next = reconcileAssignments(prev, [], tracks, [refA], backends);
    expect(next[1].enabled).toBe(true);
    expect(next[1].ref_set_id).toBe("ref_a");
    expect(next[2].enabled).toBe(false);
    expect(next[2].ref_set_id).toBe("ref_a");
  });

  it("blocks submission when an enabled track is missing ref_set_id or checkpoint path", () => {
    const missingRef: Record<number, TrackSwapAssignment> = {
      1: {
        track_id: 1,
        enabled: true,
        mode: "reference_set",
        ref_set_id: null,
        trained_backend: "inswapper_128",
        trained_model_path: null,
      },
    };
    const r1 = validateSwapAssignments(missingRef, tracks, []);
    expect(r1.ok).toBe(false);
    if (!r1.ok) expect(r1.error).toContain("Host (#1)");

    const missingCkpt: Record<number, TrackSwapAssignment> = {
      2: {
        track_id: 2,
        enabled: true,
        mode: "trained_model",
        ref_set_id: null,
        trained_backend: "inswapper_128",
        trained_model_path: "",
      },
    };
    const r2 = validateSwapAssignments(missingCkpt, tracks, [refA]);
    expect(r2.ok).toBe(false);
    if (!r2.ok) expect(r2.error).toContain("checkpoint");

    const valid: Record<number, TrackSwapAssignment> = {
      1: {
        track_id: 1,
        enabled: true,
        mode: "reference_set",
        ref_set_id: "ref_a",
        trained_backend: "inswapper_128",
        trained_model_path: null,
      },
    };
    const r3 = validateSwapAssignments(valid, tracks, [refA]);
    expect(r3.ok).toBe(true);
  });
});
