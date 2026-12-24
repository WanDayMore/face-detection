import type { AWSSessionState } from "../types";

export function formatPhp(amount: number): string {
  if (!Number.isFinite(amount) || amount < 0) return "₱0.00";
  return `₱${amount.toFixed(2)}`;
}

export function formatUsd(amount: number): string {
  if (!Number.isFinite(amount) || amount < 0) return "$0.00";
  return `$${amount.toFixed(amount < 0.1 && amount > 0 ? 3 : 2)}`;
}

export type BudgetLevel = "ok" | "warning" | "critical";

export function computeBudgetLevel(costPhp: number, maxBudgetPhp: number): {
  pct: number;
  level: BudgetLevel;
} {
  if (!Number.isFinite(maxBudgetPhp) || maxBudgetPhp <= 0) {
    return { pct: 0, level: "ok" };
  }
  const pct = Math.min(100, Math.max(0, (costPhp / maxBudgetPhp) * 100));
  if (pct >= 90) return { pct: Math.round(pct), level: "critical" };
  if (pct >= 70) return { pct: Math.round(pct), level: "warning" };
  return { pct: Math.round(pct), level: "ok" };
}

export function instanceTierLabel(instanceType: string | null | undefined): string {
  switch (instanceType) {
    case "g6.2xlarge":
      return "g6.2xlarge (NVIDIA L4 · 24 GB)";
    case "g6.xlarge":
      return "g6.xlarge (NVIDIA L4 · 24 GB · 4 vCPU)";
    case "g4dn.2xlarge":
      return "g4dn.2xlarge (NVIDIA T4 · 16 GB)";
    case "g4dn.xlarge":
      return "g4dn.xlarge (NVIDIA T4 · 16 GB · 4 vCPU)";
    case "g5.2xlarge":
      return "g5.2xlarge (NVIDIA A10G · 24 GB)";
    default:
      return instanceType || "GPU Spot";
  }
}

export function formatAwsStatusPill(session: AWSSessionState | null | undefined): {
  label: string;
  tone: "idle" | "busy" | "running" | "danger";
} {
  if (!session || session.status === "stopped" || session.status === "terminated") {
    return { label: "Stopped · ₱0/hr", tone: "idle" };
  }
  if (session.status === "prestaging") {
    return { label: "Pre-Staging S3 (₱0)…", tone: "busy" };
  }
  if (session.status === "booting") {
    return { label: `Booting ${session.instance_type ?? "Spot"}…`, tone: "busy" };
  }
  if (session.status === "flushing" || session.status === "terminating") {
    return { label: "Flushing & Terminating…", tone: "danger" };
  }
  if (session.status === "error") {
    return { label: "AWS Error", tone: "danger" };
  }
  const gpuTxt = session.gpu_util_pct !== null ? ` · ${Math.round(session.gpu_util_pct)}% GPU` : "";
  return {
    label: `Running ${session.instance_type ?? "EC2"}${gpuTxt}`,
    tone: "running",
  };
}
