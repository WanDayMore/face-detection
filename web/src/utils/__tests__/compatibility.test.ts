import { describe, expect, it } from "vitest";
import type { DFLPretrainedItem, FaceCompatibilityReport } from "../../types";
import {
  buildTrainingMitigationPatch,
  describeCompatibilityGrade,
  findActiveDatasetReport,
  findMatchingPretrainedForArchi,
  formatDflPretrainedMetaBadge,
  sortCompatibilityLeaderboard,
} from "../compatibility";

function makeReport(overrides: Partial<FaceCompatibilityReport>): FaceCompatibilityReport {
  return {
    report_id: "compat_1",
    project_id: "proj_1",
    mode: "quick_candidate",
    candidate_name: "Candidate A",
    source_dataset_id: null,
    target_source: "track",
    track_id: 1,
    ref_samples_used: 4,
    ref_neutral_used: 3,
    target_samples_used: 20,
    target_neutral_used: 15,
    overall_score: 78,
    grade: "good",
    third_person_risk_summary: "Good fit.",
    criteria: [],
    warnings: [],
    mitigation: {
      recommended_archi: "liae-udt",
      recommended_pretrained_model: "dfl_wf_256_rtm",
      recommended_true_face_power: 0,
      recommended_total_steps: 50000,
      recommended_ct_mode: "lct",
      recommended_jaw_inpaint_dilate_px: 10,
      recommended_relight_strength: 0.65,
      uses_scratch_df: false,
      summary: "Keep LIAE-UDT",
      rationale: [],
    },
    overlay_rel_path: "compatibility/compat_1/overlay.png",
    ref_thumb_rel_path: null,
    target_thumb_rel_path: null,
    created_at: "2026-12-27T00:00:00Z",
    ...overrides,
  };
}

describe("V5.1 face compatibility helpers", () => {
  it("sorts candidate leaderboard descending by overall_score", () => {
    const sorted = sortCompatibilityLeaderboard([
      makeReport({ report_id: "low", candidate_name: "Low", overall_score: 48, grade: "high_risk" }),
      makeReport({ report_id: "top", candidate_name: "Top", overall_score: 89, grade: "excellent" }),
      makeReport({ report_id: "mid", candidate_name: "Mid", overall_score: 64, grade: "moderate" }),
    ]);
    expect(sorted.map((r) => r.report_id)).toEqual(["top", "mid", "low"]);
    expect(describeCompatibilityGrade("high_risk").shortLabel).toBe("High Risk");
  });

  it("picks DF-UDT custom drop-in when installed, or falls back to scratch safely", () => {
    const liaeOnly: DFLPretrainedItem[] = [
      {
        key: "dfl_wf_256_rtm",
        label: "256 RTM",
        resolution: 256,
        archi: "liae-udt",
        face_type: "wf",
        description: "",
        size_mb_approx: 1501,
        default_batch_size: 8,
        default_steps: 50000,
        source: "catalog",
        installed: true,
        path: "/models/dfl_wf_256_rtm",
      },
    ];
    expect(findMatchingPretrainedForArchi("df-udt", liaeOnly, "dfl_wf_256_rtm")).toBe("scratch");

    const withDfDropIn: DFLPretrainedItem[] = [
      ...liaeOnly,
      {
        ...liaeOnly[0],
        key: "custom_df_udt_256",
        archi: "df-udt",
        source: "custom",
      },
    ];
    expect(findMatchingPretrainedForArchi("df-udt", withDfDropIn, "dfl_wf_256_rtm")).toBe(
      "custom_df_udt_256",
    );

    // V5.2: Prioritizes installed WF DF-UDT > installed F DF-UDT > catalog F DF-UDT
    const rankedPool: DFLPretrainedItem[] = [
      ...liaeOnly,
      {
        ...liaeOnly[0],
        key: "dfl_df_256_f",
        archi: "df-udt",
        face_type: "f",
        resolution: 256,
        source: "catalog",
        installed: false,
        iterations: 447515,
        ae_dims: 256,
        e_dims: 64,
        d_dims: 64,
      },
      {
        ...liaeOnly[0],
        key: "df_udt_wf_320",
        archi: "df-udt",
        face_type: "wf",
        resolution: 320,
        source: "custom",
        installed: true,
        iterations: 540000,
        ae_dims: 360,
        e_dims: 90,
        d_dims: 90,
      },
    ];
    expect(findMatchingPretrainedForArchi("df-udt", rankedPool, "dfl_wf_256_rtm")).toBe(
      "df_udt_wf_320",
    );
    expect(
      findMatchingPretrainedForArchi(
        "df-udt",
        rankedPool.filter((m) => m.key !== "df_udt_wf_320"),
        "dfl_wf_256_rtm",
      ),
    ).toBe("dfl_df_256_f");
    expect(formatDflPretrainedMetaBadge(rankedPool[2])).toBe(
      "DF-UDT · 320px · WF · 540k iters · ae360/e90/d90",
    );
  });

  it("builds 1-click DF-UDT mitigation patch and resolves active dataset report", () => {
    const highRisk = makeReport({
      report_id: "compat_ds",
      mode: "source_dataset",
      source_dataset_id: "src_1",
      track_id: 4,
      overall_score: 49,
      grade: "high_risk",
      mitigation: {
        recommended_archi: "df-udt",
        recommended_pretrained_model: "scratch",
        recommended_true_face_power: 0.01,
        recommended_total_steps: 80000,
        recommended_ct_mode: "sot",
        recommended_jaw_inpaint_dilate_px: 14,
        recommended_relight_strength: 0.75,
        uses_scratch_df: true,
        summary: "Use DF-UDT",
        rationale: ["Eye ratio mismatch"],
      },
    });
    const patch = buildTrainingMitigationPatch(highRisk.mitigation, [], "dfl_wf_256_rtm");
    expect(patch.archi).toBe("df-udt");
    expect(patch.pretrainedModel).toBe("scratch");
    expect(patch.trueFacePower).toBe(0.01);
    expect(patch.ctMode).toBe("sot");
    expect(patch.customSteps).toBe("80000");

    expect(findActiveDatasetReport([highRisk], "src_1", 4)?.report_id).toBe("compat_ds");
    expect(findActiveDatasetReport([highRisk], "src_other", 4)).toBeNull();
  });
});
