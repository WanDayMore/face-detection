import { describe, expect, it } from "vitest";
import type { SourceDiversityReport } from "../types";
import {
  buildLossSparklinePoints,
  clampTrimWindow,
  computeStageProgress,
  DEFAULT_VFX_CONFIG,
  describeReadiness,
  formatDurationMMSS,
  MAX_V2_DURATION_SEC,
  TRAINING_PRESETS,
  validateTrimWindow,
} from "./v2Studio";

describe("v2Studio utilities", () => {
  it("enforces the <= 300s (5-minute) trim window cap accurately", () => {
    // Under 5 minutes needs no trim
    expect(validateTrimWindow(180, null)).toEqual({
      valid: true,
      requiresTrim: false,
      spanSec: 180,
      error: null,
    });

    // Over 5 minutes without trim is rejected
    const over = validateTrimWindow(420, null);
    expect(over.valid).toBe(false);
    expect(over.requiresTrim).toBe(true);
    expect(over.error).toContain("5:00");

    // Over 5 minutes with a <= 300s trim window is valid
    const ok = validateTrimWindow(420, { start_sec: 60, end_sec: 300 });
    expect(ok.valid).toBe(true);
    expect(ok.spanSec).toBe(240);

    // Trim span > 300s is rejected
    const tooWide = validateTrimWindow(420, { start_sec: 0, end_sec: 350 });
    expect(tooWide.valid).toBe(false);

    // clampTrimWindow caps span to MAX_V2_DURATION_SEC
    const clamped = clampTrimWindow(600, 100, 550);
    expect(clamped.end_sec - clamped.start_sec).toBeLessThanOrEqual(MAX_V2_DURATION_SEC);
    expect(formatDurationMMSS(125)).toBe("2:05");
  });

  it("maps diversity readiness states and builds loss sparklines cleanly", () => {
    const baseReport: SourceDiversityReport = {
      dataset_id: "src_1",
      name: "Lead",
      created_at: "",
      updated_at: "",
      photo_count: 35,
      video_count: 2,
      video_filenames: ["clip_a.mp4", "clip_b.mov"],
      video_frames_extracted: 40,
      accepted_count: 60,
      yaw_coverage: 0.9,
      pitch_coverage: 0.85,
      expression_coverage: 0.8,
      lighting_coverage: 0.75,
      overall_score: 0.84,
      readiness: "ready",
      missing_tips: [],
      samples: [],
    };
    expect(describeReadiness(baseReport).tone).toBe("emerald");
    expect(describeReadiness({ ...baseReport, readiness: "fair", overall_score: 0.62 }).tone).toBe("amber");
    expect(describeReadiness({ ...baseReport, readiness: "insufficient", overall_score: 0.3 }).tone).toBe("rose");

    const spark = buildLossSparklinePoints([
      { step: 100, stage: "A", loss_total: 1.8 },
      { step: 200, stage: "A", loss_total: 1.2 },
      { step: 300, stage: "B", loss_total: 0.9 },
    ]);
    expect(spark.path.startsWith("M ")).toBe(true);
    expect(spark.minLoss).toBe(0.9);
    expect(spark.maxLoss).toBe(1.8);
    expect(spark.latestLoss).toBe(0.9);

    expect(TRAINING_PRESETS.map((p) => p.id)).toEqual([
      "dfl_wf_224_fast",
      "dfl_wf_256_rtm",
      "dfl_wf_320_cinema",
    ]);
    expect(DEFAULT_VFX_CONFIG.blend_mode).toBe("laplacian");
    expect(DEFAULT_VFX_CONFIG.color_transfer_mode).toBe("lct");
    expect(DEFAULT_VFX_CONFIG.jaw_inpaint_enabled).toBe(true);
    expect(DEFAULT_VFX_CONFIG.jaw_inpaint_dilate_px).toBe(10);
    expect(DEFAULT_VFX_CONFIG.temporal_deflicker_strength).toBe(0.35);
    expect(DEFAULT_VFX_CONFIG.temporal_color_stabilize).toBe(0.45);
  });

  it("computes stage-scoped progress denominators (17.5k A / 22.5k B / 10k C on 50k Mid)", () => {
    const cfg = { stage_a_frac: 0.35, stage_b_frac: 0.45, force_stage: "auto" as const };
    const stA = computeStageProgress(3650, 50000, cfg, "A");
    expect(stA.stage).toBe("A");
    expect(stA.stageDone).toBe(3650);
    expect(stA.stageTotal).toBe(17500);
    expect(stA.stagePct).toBe(21);
    expect(stA.overallPct).toBe(7);

    const stB = computeStageProgress(20000, 50000, cfg, "B");
    expect(stB.stageDone).toBe(2500);
    expect(stB.stageTotal).toBe(22500);

    const stC = computeStageProgress(45000, 50000, cfg, "C");
    expect(stC.stageDone).toBe(5000);
    expect(stC.stageTotal).toBe(10000);
    expect(stC.stagePct).toBe(50);

    // Preset cards match backend DFL_PRETRAINED_SPECS totals
    expect(TRAINING_PRESETS.map((p) => p.defaultSteps)).toEqual([35000, 50000, 80000]);
  });
});
