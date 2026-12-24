import { describe, expect, it } from "vitest";
import {
  computeBudgetLevel,
  formatAwsStatusPill,
  formatPhp,
  formatUsd,
  instanceTierLabel,
} from "../awsCompute";
import type { AWSSessionState } from "../../types";

const BASE_SESSION: AWSSessionState = {
  session_id: "sess_1",
  status: "stopped",
  region: "ap-northeast-2",
  availability_zone: null,
  instance_id: null,
  instance_type: null,
  market_type: "spot",
  hourly_usd: 0,
  hourly_php: 0,
  elapsed_sec: 0,
  estimated_cost_usd: 0,
  estimated_cost_php: 0,
  max_budget_php: 200,
  tailscale_hostname: null,
  tailscale_ip: null,
  tailscale_latency_ms: null,
  gpu_util_pct: null,
  vram_used_mb: null,
  vram_total_mb: null,
  gpu_temp_c: null,
  gpu_power_w: null,
  active_job_id: null,
  termination_reason: null,
  started_at: null,
  updated_at: "2026-12-24T00:00:00Z",
};

describe("awsCompute utilities", () => {
  it("formats PHP and USD amounts cleanly", () => {
    expect(formatPhp(33.06)).toBe("₱33.06");
    expect(formatPhp(-1)).toBe("₱0.00");
    expect(formatUsd(0.57)).toBe("$0.57");
    expect(formatUsd(0.045)).toBe("$0.045");
  });

  it("classifies PHP budget thresholds into ok, warning, and critical", () => {
    expect(computeBudgetLevel(40, 200)).toEqual({ pct: 20, level: "ok" });
    expect(computeBudgetLevel(150, 200)).toEqual({ pct: 75, level: "warning" });
    expect(computeBudgetLevel(185, 200)).toEqual({ pct: 93, level: "critical" });
  });

  it("formats instance tier labels and live status pills", () => {
    expect(instanceTierLabel("g6.2xlarge")).toContain("NVIDIA L4");
    expect(instanceTierLabel("g4dn.2xlarge")).toContain("NVIDIA T4");
    expect(formatAwsStatusPill(BASE_SESSION)).toEqual({
      label: "Stopped · ₱0/hr",
      tone: "idle",
    });
    expect(
      formatAwsStatusPill({
        ...BASE_SESSION,
        status: "running",
        instance_type: "g6.2xlarge",
        gpu_util_pct: 94.2,
      }),
    ).toEqual({
      label: "Running g6.2xlarge · 94% GPU",
      tone: "running",
    });
  });
});
