import type {
  SourceDiversityReport,
  TrainingMetricPoint,
  TrainingPresetName,
  TrimWindow,
  VFXBlendConfig,
} from "../types";

export const MAX_V2_DURATION_SEC = 300;

export interface TrainingPresetCardInfo {
  id: TrainingPresetName;
  label: string;
  resolution: 192 | 256 | 384;
  defaultSteps: number;
  estimatedTime: string;
  vramHint: string;
  summary: string;
}

export const TRAINING_PRESETS: TrainingPresetCardInfo[] = [
  {
    id: "quick_192",
    label: "Quick 192",
    resolution: 192,
    defaultSteps: 25000,
    estimatedTime: "~45–75 min (L4/T4)",
    vramHint: "T4 / L4 (12GB+)",
    summary: "Fast expression & lighting check before committing to a full cinema run.",
  },
  {
    id: "standard_256",
    label: "Standard 256",
    resolution: 256,
    defaultSteps: 50000,
    estimatedTime: "~2–3.5 hrs (L4)",
    vramHint: "L4 / A100 (16GB+)",
    summary: "Recommended cinema balance: sharp eyes, teeth, skin pores & full relighting.",
  },
  {
    id: "cinema_384",
    label: "Cinema 384",
    resolution: 384,
    defaultSteps: 90000,
    estimatedTime: "~5–8 hrs (L4/A100)",
    vramHint: "A100 / L4 (24GB+)",
    summary: "Maximum close-up realism with 384px decoder & extended multi-stage refinement.",
  },
];

export const DEFAULT_VFX_CONFIG: VFXBlendConfig = {
  blend_mode: "laplacian",
  color_transfer_mode: "lct",
  directional_relight_strength: 0.65,
  mask_erode_px: 0,
  mask_blur_px: 11,
  use_bisenet_parsing: true,
  use_xseg_occluder: true,
  grain_match_strength: 0.35,
  temporal_mask_smoothing: 0.35,
  codeformer_strength: 0.0,
};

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
  const valid = metrics.filter((m) => Number.isFinite(m.total_loss));
  if (valid.length === 0) {
    return { path: "", minLoss: 0, maxLoss: 0, latestLoss: null };
  }
  const losses = valid.map((m) => m.total_loss);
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
    const norm = (m.total_loss - minLoss) / span;
    const y = padY + (1 - norm) * innerH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  return {
    path: `M ${coords.join(" L ")}`,
    minLoss,
    maxLoss,
    latestLoss: valid[valid.length - 1].total_loss,
  };
}
