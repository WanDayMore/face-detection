import type {
  ReferenceSetMeta,
  SwapperBackendInfo,
  TrackSummary,
  TrackSwapAssignment,
} from "../types";

export function reconcileAssignments(
  prev: Record<number, TrackSwapAssignment>,
  manifestAssignments: TrackSwapAssignment[],
  activeTracks: TrackSummary[],
  referenceSets: ReferenceSetMeta[],
  swapperBackends: SwapperBackendInfo[],
): Record<number, TrackSwapAssignment> {
  const validRefIds = new Set(referenceSets.map((r) => r.ref_set_id));
  const defaultRefId = referenceSets[0]?.ref_set_id ?? null;
  const defaultBackend = swapperBackends[0]?.name ?? "inswapper_128";

  const fromManifest = new Map(manifestAssignments.map((a) => [a.track_id, a]));
  const next: Record<number, TrackSwapAssignment> = {};

  for (const t of activeTracks) {
    const existing = prev[t.track_id] ?? fromManifest.get(t.track_id);
    if (existing) {
      const refStillValid = existing.ref_set_id !== null && validRefIds.has(existing.ref_set_id);
      next[t.track_id] = {
        ...existing,
        ref_set_id: refStillValid ? existing.ref_set_id : defaultRefId,
        trained_backend: existing.trained_backend ?? defaultBackend,
      };
    } else {
      next[t.track_id] = {
        track_id: t.track_id,
        enabled: false,
        mode: "reference_set",
        ref_set_id: defaultRefId,
        trained_backend: defaultBackend,
        trained_model_path: null,
      };
    }
  }
  return next;
}

export function validateSwapAssignments(
  assignments: Record<number, TrackSwapAssignment>,
  activeTracks: TrackSummary[],
  referenceSets: ReferenceSetMeta[],
): { ok: true; enabled: TrackSwapAssignment[] } | { ok: false; error: string } {
  const enabled = Object.values(assignments).filter((a) => a.enabled);
  if (enabled.length === 0) {
    return {
      ok: false,
      error: "Enable at least one tracked face above before starting Stage 2.",
    };
  }

  const labelById = new Map(activeTracks.map((t) => [t.track_id, t.label]));
  const validRefIds = new Set(referenceSets.map((r) => r.ref_set_id));

  for (const a of enabled) {
    const label = labelById.get(a.track_id) ?? `Face ${a.track_id}`;
    if (a.mode === "reference_set") {
      if (!a.ref_set_id || !validRefIds.has(a.ref_set_id)) {
        return {
          ok: false,
          error: `${label} (#${a.track_id}) needs a Reference Photo Set selected. Upload photos above first.`,
        };
      }
    } else if (!a.trained_model_path?.trim()) {
      return {
        ok: false,
        error: `${label} (#${a.track_id}) is in Trained Model (2B) mode and needs a checkpoint path.`,
      };
    }
  }

  return { ok: true, enabled };
}
