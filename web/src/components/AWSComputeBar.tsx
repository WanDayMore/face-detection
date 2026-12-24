import { Cloud, Cpu, ShieldCheck } from "lucide-react";
import type { AWSSessionState } from "../types";
import { computeBudgetLevel, formatAwsStatusPill, formatPhp } from "../utils/awsCompute";

interface AWSComputeBarProps {
  session: AWSSessionState | null | undefined;
  onOpenDrawer: () => void;
}

export function AWSComputeBar({ session, onOpenDrawer }: AWSComputeBarProps) {
  const pill = formatAwsStatusPill(session);
  const isActive =
    session &&
    (session.status === "prestaging" ||
      session.status === "booting" ||
      session.status === "running" ||
      session.status === "flushing");
  const budget = computeBudgetLevel(
    session?.estimated_cost_php ?? 0,
    session?.max_budget_php ?? 200,
  );

  const pillClasses =
    pill.tone === "running"
      ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
      : pill.tone === "busy"
        ? "bg-amber-500/15 border-amber-500/40 text-amber-300"
        : pill.tone === "danger"
          ? "bg-rose-500/15 border-rose-500/40 text-rose-300"
          : "bg-slate-800/70 border-studio-border text-slate-300 hover:text-slate-100";

  return (
    <button
      type="button"
      onClick={onOpenDrawer}
      title="Open AWS EC2 GPU Spot Compute & Tailscale Control Drawer"
      className={`flex items-center gap-2 px-2.5 py-1.5 rounded-lg border text-xs transition ${pillClasses}`}
    >
      <Cloud className="w-3.5 h-3.5 shrink-0" />
      <span className="font-medium whitespace-nowrap">{pill.label}</span>

      {isActive && session && (
        <>
          <span className="text-slate-500">|</span>
          <span
            className={`font-mono ${
              budget.level === "critical"
                ? "text-rose-300"
                : budget.level === "warning"
                  ? "text-amber-300"
                  : "text-emerald-300"
            }`}
          >
            {formatPhp(session.estimated_cost_php)} / {formatPhp(session.max_budget_php)}
          </span>
          {session.tailscale_latency_ms !== null && (
            <span className="hidden lg:inline-flex items-center gap-1 text-[11px] text-sky-300 font-mono">
              <ShieldCheck className="w-3 h-3" />
              {Math.round(session.tailscale_latency_ms)}ms
            </span>
          )}
          {session.vram_used_mb !== null && session.vram_total_mb !== null && (
            <span className="hidden xl:inline-flex items-center gap-1 text-[11px] text-slate-300 font-mono">
              <Cpu className="w-3 h-3" />
              {(session.vram_used_mb / 1024).toFixed(1)}/{(session.vram_total_mb / 1024).toFixed(0)}G
            </span>
          )}
        </>
      )}
    </button>
  );
}
