import type {
  FinetuneMode,
  SourceDiversityReport,
  TrainingConfig,
  TrainingMetricPoint,
  TrainingPresetName,
  TrimWindow,
  VFXBlendConfig,
} from "../types";

export const MAX_V2_DURATION_SEC = 300;

export interface TrainingPresetCardInfo {
  id: TrainingPresetName;
  label: string;
  resolution: 224 | 256 | 320;
  archi: "liae-ud" | "liae-udt";
  defaultSteps: number;
  stageBreakdown: string;
  estimatedTime: string;
  vramHint: string;
  summary: string;
}

export const TRAINING_PRESETS: TrainingPresetCardInfo[] = [
  {
    id: "dfl_wf_224_fast",
    label: "DFL WF 224 Fast",
    resolution: 224,
    archi: "liae-ud",
    defaultSteps: 35000,
    stageBreakdown: "12.25k A · 15.75k B · 7k C",
    estimatedTime: "~1.2–1.8 hrs (g6.2xl)",
    vramHint: "T4 / L4 (12GB+)",
    summary: "Fast Pretrained Whole-Face SAEHD fine-tuning for rapid lip/eye/expression checks.",
  },
  {
    id: "dfl_wf_256_rtm",
    label: "DFL WF 256 RTM",
    resolution: 256,
    archi: "liae-udt",
    defaultSteps: 50000,
    stageBreakdown: "17.5k A · 22.5k B · 10k C",
    estimatedTime: "~2.2–3.2 hrs (g6.2xl)",
    vramHint: "L4 / A10G (16GB+)",
    summary: "Recommended cinema balance: Pretrained LIAE-UDT Whole-Face with sharp teeth, gaze & chin shape.",
  },
  {
    id: "dfl_wf_320_cinema",
    label: "DFL WF 320 Cinema",
    resolution: 320,
    archi: "liae-udt",
    defaultSteps: 80000,
    stageBreakdown: "28k A · 36k B · 16k C",
    estimatedTime: "~4.5–6.5 hrs (L4/A100)",
    vramHint: "L4 / A10G / A100 (24GB+)",
    summary: "Maximum close-up realism at 320px Whole-Face with extended GAN & micro-expression polish.",
  },
];

export interface StageProgressSummary {
  stage: "A" | "B" | "C";
  stageDone: number;
  stageTotal: number;
  stagePct: number;
  stageATotal: number;
  stageBTotal: number;
  stageCTotal: number;
  overallPct: number;
}

export function computeStageProgress(
  currentStep: number,
  targetSteps: number,
  config?: Pick<TrainingConfig, "stage_a_frac" | "stage_b_frac" | "force_stage"> | null,
  currentStage?: "A" | "B" | "C",
): StageProgressSummary {
  const safeTotal = Math.max(1, targetSteps);
  const clampedStep = Math.max(0, Math.min(safeTotal, currentStep));
  const aFrac = config?.stage_a_frac ?? 0.35;
  const bFrac = config?.stage_b_frac ?? 0.45;
  const forceStage = config?.force_stage ?? "auto";

  if (forceStage === "A" || forceStage === "B" || forceStage === "C") {
    const pct = Math.min(100, Math.round((clampedStep / safeTotal) * 100));
    return {
      stage: forceStage,
      stageDone: clampedStep,
      stageTotal: safeTotal,
      stagePct: pct,
      stageATotal: forceStage === "A" ? safeTotal : 0,
      stageBTotal: forceStage === "B" ? safeTotal : 0,
      stageCTotal: forceStage === "C" ? safeTotal : 0,
      overallPct: pct,
    };
  }

  const stageAEnd = aFrac > 0 ? Math.max(1, Math.round(safeTotal * aFrac)) : 0;
  const stageBEnd = Math.max(stageAEnd, Math.min(safeTotal, Math.round(safeTotal * (aFrac + bFrac))));
  const stageATotal = stageAEnd;
  const stageBTotal = Math.max(1, stageBEnd - stageAEnd);
  const stageCTotal = Math.max(1, safeTotal - stageBEnd);

  const stage: "A" | "B" | "C" =
    currentStage ?? (clampedStep < stageAEnd ? "A" : clampedStep < stageBEnd ? "B" : "C");

  let stageDone = clampedStep;
  let stageTotal = stageATotal;
  if (stage === "B") {
    stageDone = Math.max(0, Math.min(stageBTotal, clampedStep - stageAEnd));
    stageTotal = stageBTotal;
  } else if (stage === "C") {
    stageDone = Math.max(0, Math.min(stageCTotal, clampedStep - stageBEnd));
    stageTotal = stageCTotal;
  } else {
    stageDone = Math.max(0, Math.min(stageATotal, clampedStep));
    stageTotal = stageATotal;
  }

  return {
    stage,
    stageDone,
    stageTotal,
    stagePct: Math.min(100, Math.round((stageDone / Math.max(1, stageTotal)) * 100)),
    stageATotal,
    stageBTotal,
    stageCTotal,
    overallPct: Math.min(100, Math.round((clampedStep / safeTotal) * 100)),
  };
}

export const DEFAULT_VFX_CONFIG: VFXBlendConfig = {
  blend_mode: "laplacian",
  color_transfer_mode: "lct",
  directional_relight_strength: 0.65,
  mask_erode_px: 0,
  mask_blur_px: 11,
  use_bisenet_parsing: true,
  use_xseg_occluder: true,
  xseg_model: "xseg_3",
  occluder_threshold: 0.5,
  occluder_erode_px: 0,
  occluder_edge_blur_px: 2,
  jaw_inpaint_enabled: true,
  jaw_inpaint_dilate_px: 10,
  grain_match_strength: 0.35,
  temporal_mask_smoothing: 0.35,
  temporal_deflicker_strength: 0.35,
  temporal_color_stabilize: 0.45,
  codeformer_strength: 0.0,
};

export const CROSS_VIDEO_VFX_CONFIG: VFXBlendConfig = {
  blend_mode: "laplacian",
  color_transfer_mode: "sot",
  directional_relight_strength: 0.75,
  mask_erode_px: 0,
  mask_blur_px: 13,
  use_bisenet_parsing: true,
  use_xseg_occluder: true,
  xseg_model: "xseg_3",
  occluder_threshold: 0.5,
  occluder_erode_px: 0,
  occluder_edge_blur_px: 2,
  jaw_inpaint_enabled: true,
  jaw_inpaint_dilate_px: 12,
  grain_match_strength: 0.4,
  temporal_mask_smoothing: 0.35,
  temporal_deflicker_strength: 0.45,
  temporal_color_stabilize: 0.55,
  codeformer_strength: 0.15,
};

export interface FinetunePresetCardInfo {
  id: Exclude<FinetuneMode, "none">;
  label: string;
  steps: number;
  stageBreakdown: string;
  estimatedTime: string;
  summary: string;
}

export const FINETUNE_PRESET_CARDS: FinetunePresetCardInfo[] = [
  {
    id: "same_target_new_scene",
    label: "Same Target · New Scene",
    steps: 8000,
    stageBreakdown: "5k Stage B · 3k Stage C",
    estimatedTime: "~15–20 min (g6.2xl / g5.2xl)",
    summary: "Skips warp; adapts existing model to new lighting, camera & expressions while preserving sharp detail.",
  },
  {
    id: "new_target_person",
    label: "New Target Person",
    steps: 15000,
    stageBreakdown: "4k Stage A · 7k B · 4k C",
    estimatedTime: "~30–40 min (g6.2xl / g5.2xl)",
    summary: "Short Stage A warp aligns new target face geometry, then sharpens & polishes in Stages B & C.",
  },
];

export function formatDurationMMSS(sec: number): string {
  const safe = Math.max(0, Math.round(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function clampTrimWindow(
  videoDurationSec: number,
  startSec: number,
  endSec: number,
): TrimWindow {
  const dur = Math.max(1, videoDurationSec);
  const s = Math.max(0, Math.min(startSec, Math.max(0, dur - 1)));
  let e = Math.min(dur, Math.max(s + 1, endSec));
  if (e - s > MAX_V2_DURATION_SEC) {
    e = Math.min(dur, s + MAX_V2_DURATION_SEC);
  }
  return { start_sec: Number(s.toFixed(1)), end_sec: Number(e.toFixed(1)) };
}

export function validateTrimWindow(
  videoDurationSec: number,
  trim: TrimWindow | null,
): { valid: boolean; requiresTrim: boolean; spanSec: number; error: string | null } {
  const requiresTrim = videoDurationSec > MAX_V2_DURATION_SEC + 1e-3;
  if (!trim) {
    if (requiresTrim) {
      return {
        valid: false,
        requiresTrim: true,
        spanSec: videoDurationSec,
        error: `Video is ${formatDurationMMSS(videoDurationSec)} (> 5:00 V2 cap). Select a <= 5:00 trim window.`,
      };
    }
    return { valid: true, requiresTrim: false, spanSec: videoDurationSec, error: null };
  }
  if (trim.end_sec <= trim.start_sec) {
    return {
      valid: false,
      requiresTrim,
      spanSec: 0,
      error: "Trim end time must be strictly greater than start time.",
    };
  }
  const span = Math.min(trim.end_sec, videoDurationSec) - Math.max(0, trim.start_sec);
  if (span <= 0) {
    return {
      valid: false,
      requiresTrim,
      spanSec: 0,
      error: "Trim window falls outside the video duration.",
    };
  }
  if (span > MAX_V2_DURATION_SEC + 1e-3) {
    return {
      valid: false,
      requiresTrim,
      spanSec: span,
      error: `Selected trim window (${formatDurationMMSS(span)}) exceeds the 5:00 (300s) hard cap.`,
    };
  }
  return { valid: true, requiresTrim, spanSec: span, error: null };
}

export function describeReadiness(report: SourceDiversityReport): {
  badge: string;
  tone: "emerald" | "amber" | "rose";
  summary: string;
} {
  const pct = Math.round(report.overall_score * 100);
  if (report.readiness === "ready") {
    return {
      badge: `Ready (${pct}%)`,
      tone: "emerald",
      summary: `${report.accepted_count} strong faces across angles, expressions & lighting.`,
    };
  }
  if (report.readiness === "fair") {
    return {
      badge: `Fair (${pct}%)`,
      tone: "amber",
      summary: `${report.accepted_count} usable faces — adding the suggested angles will sharpen realism.`,
    };
  }
  return {
    badge: `Needs More Variety (${pct}%)`,
    tone: "rose",
    summary: `Only ${report.accepted_count} accepted samples (aim for 20–50 varied photos or add a 15–60s clip).`,
  };
}

export function buildLossSparklinePoints(
  metrics: TrainingMetricPoint[],
  width = 320,
  height = 96,
): { path: string; minLoss: number; maxLoss: number; latestLoss: number | null } {
  const getLoss = (m: TrainingMetricPoint): number =>
    typeof m.loss_total === "number" ? m.loss_total : (m.total_loss ?? Number.NaN);
  const valid = metrics.filter((m) => Number.isFinite(getLoss(m)));
  if (valid.length === 0) {
    return { path: "", minLoss: 0, maxLoss: 0, latestLoss: null };
  }
  const losses = valid.map((m) => getLoss(m));
  const minLoss = Math.min(...losses);
  const maxLoss = Math.max(...losses);
  const span = Math.max(1e-5, maxLoss - minLoss);
  const padX = 6;
  const padY = 8;
  const innerW = Math.max(1, width - padX * 2);
  const innerH = Math.max(1, height - padY * 2);

  const coords = valid.map((m, idx) => {
    const x =
      valid.length === 1 ? padX + innerW / 2 : padX + (idx / (valid.length - 1)) * innerW;
    const norm = (getLoss(m) - minLoss) / span;
    const y = padY + (1 - norm) * innerH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  return {
    path: `M ${coords.join(" L ")}`,
    minLoss,
    maxLoss,
    latestLoss: getLoss(valid[valid.length - 1]),
  };
}
