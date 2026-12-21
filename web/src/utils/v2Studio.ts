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
  resolution: 224 | 256 | 320;
  archi: "liae-ud" | "liae-udt";
  defaultSteps: number;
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
    defaultSteps: 15000,
    estimatedTime: "~25–45 min (T4/L4)",
    vramHint: "T4 / L4 (12GB+)",
    summary: "Fast Pretrained Whole-Face SAEHD fine-tuning for rapid lip/eye/expression checks.",
  },
  {
    id: "dfl_wf_256_rtm",
    label: "DFL WF 256 RTM",
    resolution: 256,
    archi: "liae-udt",
    defaultSteps: 25000,
    estimatedTime: "~1–2 hrs (L4)",
    vramHint: "L4 / A100 (16GB+)",
    summary: "Recommended cinema balance: Pretrained LIAE-UDT Whole-Face with sharp teeth, gaze & chin shape.",
  },
  {
    id: "dfl_wf_320_cinema",
    label: "DFL WF 320 Cinema",
    resolution: 320,
    archi: "liae-udt",
    defaultSteps: 35000,
    estimatedTime: "~2.5–4 hrs (L4/A100)",
    vramHint: "A100 / L4 (24GB+)",
    summary: "Maximum close-up realism at 320px Whole-Face with extended GAN & micro-expression polish.",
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
  jaw_inpaint_enabled: true,
  jaw_inpaint_dilate_px: 10,
  grain_match_strength: 0.35,
  temporal_mask_smoothing: 0.35,
  temporal_deflicker_strength: 0.35,
  temporal_color_stabilize: 0.45,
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
