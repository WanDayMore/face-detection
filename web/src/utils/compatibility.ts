import type {
  CompatibilityGrade,
  CompatibilityMitigation,
  DFLPretrainedItem,
  FaceCompatibilityReport,
} from "../types";

export interface CompatibilityGradeMeta {
  label: string;
  shortLabel: string;
  badgeClass: string;
  barClass: string;
  borderClass: string;
}

export function describeCompatibilityGrade(grade: CompatibilityGrade): CompatibilityGradeMeta {
  switch (grade) {
    case "excellent":
      return {
        label: "Excellent Fit",
        shortLabel: "Excellent",
        badgeClass: "bg-emerald-500/20 border-emerald-400/50 text-emerald-200",
        barClass: "bg-emerald-400",
        borderClass: "border-emerald-500/40",
      };
    case "good":
      return {
        label: "Good Fit",
        shortLabel: "Good",
        badgeClass: "bg-sky-500/20 border-sky-400/50 text-sky-200",
        barClass: "bg-sky-400",
        borderClass: "border-sky-500/40",
      };
    case "moderate":
      return {
        label: "Moderate Morph Risk",
        shortLabel: "Moderate Risk",
        badgeClass: "bg-amber-500/20 border-amber-400/50 text-amber-200",
        barClass: "bg-amber-400",
        borderClass: "border-amber-500/45",
      };
    default:
      return {
        label: 'High "Third-Person" Risk',
        shortLabel: "High Risk",
        badgeClass: "bg-rose-500/20 border-rose-400/50 text-rose-200",
        barClass: "bg-rose-400",
        borderClass: "border-rose-500/50",
      };
  }
}

export function sortCompatibilityLeaderboard(
  reports: FaceCompatibilityReport[],
): FaceCompatibilityReport[] {
  return [...reports].sort((a, b) => {
    if (b.overall_score !== a.overall_score) return b.overall_score - a.overall_score;
    return b.created_at.localeCompare(a.created_at);
  });
}

export function formatDflPretrainedMetaBadge(item: DFLPretrainedItem): string {
  const parts: string[] = [
    item.archi.toUpperCase(),
    `${item.resolution}px`,
    item.face_type.toUpperCase(),
  ];
  if (typeof item.iterations === "number" && item.iterations > 0) {
    parts.push(`${Math.round(item.iterations / 1000)}k iters`);
  }
  const dims: string[] = [];
  if (typeof item.ae_dims === "number") dims.push(`ae${item.ae_dims}`);
  if (typeof item.e_dims === "number") dims.push(`e${item.e_dims}`);
  if (typeof item.d_dims === "number") dims.push(`d${item.d_dims}`);
  if (dims.length > 0) parts.push(dims.join("/"));
  return parts.join(" · ");
}

export function findMatchingPretrainedForArchi(
  archi: "liae-ud" | "liae-udt" | "df-ud" | "df-udt",
  dflPretrained: DFLPretrainedItem[],
  fallbackPreset: string,
): string {
  const wantsDf = archi.startsWith("df");
  if (!wantsDf) {
    const exact = dflPretrained.find((m) => m.key === fallbackPreset && !m.archi.toLowerCase().startsWith("df"));
    return exact?.key ?? fallbackPreset;
  }
  const dfItems = dflPretrained.filter((m) => m.archi.toLowerCase().startsWith("df"));
  if (dfItems.length === 0) return "scratch";

  const resRank = (r: number) =>
    r === 320 ? 0 : r === 256 ? 1 : r === 224 ? 2 : r === 192 ? 3 : 4;
  const rankItem = (m: DFLPretrainedItem): [number, number, number] => {
    const ft = (m.face_type || "wf").toLowerCase();
    const tier = m.installed
      ? ft === "wf"
        ? 0
        : ft === "f"
          ? 1
          : 2
      : m.source === "catalog"
        ? ft === "wf"
          ? 3
          : 4
        : 5;
    return [tier, resRank(m.resolution), m.source === "custom" ? 0 : 1];
  };

  const sorted = [...dfItems].sort((a, b) => {
    const ra = rankItem(a);
    const rb = rankItem(b);
    return ra[0] - rb[0] || ra[1] - rb[1] || ra[2] - rb[2];
  });
  return sorted[0]?.key ?? "scratch";
}

export interface TrainingMitigationPatch {
  archi: "liae-udt" | "df-udt";
  pretrainedModel: string;
  trueFacePower: number;
  ctMode: "lct" | "rct" | "sot" | "mkl" | "none";
  customSteps: string;
  summary: string;
}

export function buildTrainingMitigationPatch(
  mitigation: CompatibilityMitigation,
  dflPretrained: DFLPretrainedItem[],
  currentPreset: string,
): TrainingMitigationPatch {
  const pretrainedModel =
    mitigation.recommended_archi === "df-udt"
      ? mitigation.recommended_pretrained_model ||
        findMatchingPretrainedForArchi("df-udt", dflPretrained, currentPreset)
      : findMatchingPretrainedForArchi("liae-udt", dflPretrained, currentPreset);
  return {
    archi: mitigation.recommended_archi,
    pretrainedModel,
    trueFacePower: mitigation.recommended_true_face_power,
    ctMode: mitigation.recommended_ct_mode,
    customSteps:
      mitigation.recommended_archi === "df-udt" && mitigation.uses_scratch_df
        ? String(mitigation.recommended_total_steps)
        : "",
    summary: mitigation.summary,
  };
}

export function findActiveDatasetReport(
  reports: FaceCompatibilityReport[],
  sourceDatasetId: string | null,
  trackId: number,
): FaceCompatibilityReport | null {
  if (!sourceDatasetId) return null;
  const matches = reports.filter(
    (r) =>
      r.mode === "source_dataset" &&
      r.source_dataset_id === sourceDatasetId &&
      (r.track_id === trackId || r.target_source === "target_photos"),
  );
  if (matches.length === 0) return null;
  return [...matches].sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
}
