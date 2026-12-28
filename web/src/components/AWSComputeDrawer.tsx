import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Cpu,
  Play,
  PowerOff,
  RefreshCw,
  ShieldCheck,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { api, FallbackConfirmationError } from "../api/client";
import type {
  AWSConfig,
  AWSFallbackConfirmationPayload,
  AWSFallbackOption,
  AWSPreflightReport,
  AWSSessionState,
} from "../types";
import {
  computeBudgetLevel,
  formatAwsStatusPill,
  formatPhp,
  formatUsd,
  instanceTierLabel,
} from "../utils/awsCompute";

interface AWSComputeDrawerProps {
  open: boolean;
  session: AWSSessionState | null | undefined;
  activeProjectId: string | null;
  onClose: () => void;
  onSessionUpdated: (session: AWSSessionState) => void;
}

const REGION_OPTIONS = [
  { value: "ap-northeast-2", label: "ap-northeast-2 — Seoul (Primary · 55–70ms)" },
  { value: "ap-northeast-1", label: "ap-northeast-1 — Tokyo (Fallback A · 48–60ms)" },
  { value: "ap-southeast-1", label: "ap-southeast-1 — Singapore (Fallback B · 35–45ms)" },
];

const TIER_OPTIONS = [
  { value: "g6.2xlarge", label: "g6.2xlarge — NVIDIA L4 24GB · 8 vCPU (Recommended)" },
  { value: "g5.2xlarge", label: "g5.2xlarge — NVIDIA A10G 24GB · 8 vCPU (Fast Alt)" },
  { value: "g6.xlarge", label: "g6.xlarge — NVIDIA L4 24GB · 4 vCPU (Budget / Slower)" },
  { value: "g4dn.2xlarge", label: "g4dn.2xlarge — NVIDIA T4 16GB · 8 vCPU" },
];

export function AWSComputeDrawer({
  open,
  session,
  activeProjectId,
  onClose,
  onSessionUpdated,
}: AWSComputeDrawerProps) {
  const [config, setConfig] = useState<AWSConfig | null>(null);
  const [preflight, setPreflight] = useState<AWSPreflightReport | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [fallbackModal, setFallbackModal] = useState<AWSFallbackConfirmationPayload | null>(null);
  const onSessionUpdatedRef = useRef(onSessionUpdated);
  onSessionUpdatedRef.current = onSessionUpdated;
  const statusInFlightRef = useRef(false);

  const loadConfigAndStatus = useCallback(async () => {
    if (statusInFlightRef.current) return;
    statusInFlightRef.current = true;
    try {
      const [cfgRes, statRes] = await Promise.all([api.getAwsConfig(), api.getAwsStatus()]);
      setConfig(cfgRes.config);
      onSessionUpdatedRef.current(statRes);
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      statusInFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    loadConfigAndStatus();
    const timer = window.setInterval(() => {
      if (statusInFlightRef.current) return;
      statusInFlightRef.current = true;
      api
        .getAwsStatus()
        .then((statRes) => {
          if (!cancelled) onSessionUpdatedRef.current(statRes);
        })
        .catch(() => {})
        .finally(() => {
          statusInFlightRef.current = false;
        });
    }, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, loadConfigAndStatus]);

  const isRunning =
    session?.status === "booting" ||
    session?.status === "running" ||
    session?.status === "flushing";

  useEffect(() => {
    if (!open || !isRunning) return;
    const unsub = api.subscribeAwsLogs((line) => {
      setLogs((prev) => [...prev.slice(-120), line]);
    });
    return unsub;
  }, [open, isRunning]);

  if (!open) return null;

  const pill = formatAwsStatusPill(session);
  const budget = computeBudgetLevel(
    session?.estimated_cost_php ?? 0,
    session?.max_budget_php ?? config?.max_session_budget_php ?? 200,
  );
  const vramPct =
    session?.vram_used_mb != null && session?.vram_total_mb
      ? Math.min(100, Math.round((session.vram_used_mb / session.vram_total_mb) * 100))
      : 0;

  const handleSaveConfig = async () => {
    if (!config) return;
    setBusyAction("save");
    setBanner(null);
    try {
      const res = await api.updateAwsConfig(config);
      setConfig(res.config);
      setBanner({ kind: "ok", text: "Saved AWS EC2 configuration." });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyAction(null);
    }
  };

  const handlePreflight = async () => {
    setBusyAction("preflight");
    setBanner(null);
    try {
      if (config) await api.updateAwsConfig(config);
      const report = await api.runAwsPreflight();
      setPreflight(report);
      setBanner({
        kind: report.ok ? "ok" : "err",
        text: report.ok
          ? `Pre-flight passed: ${report.recommended_tier ?? "Spot"} in ${report.recommended_az ?? report.region}.`
          : `Pre-flight found ${report.errors.length} issue(s).`,
      });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyAction(null);
    }
  };

  const persistConfigPatch = async (patch: Partial<AWSConfig>) => {
    if (!config) return;
    const next = { ...config, ...patch };
    setConfig(next);
    try {
      const res = await api.updateAwsConfig(next);
      setConfig(res.config);
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    }
  };

  const handleLaunch = async (override?: {
    instance_type_override?: string;
    market_type_override?: "spot" | "on_demand";
    confirmed_fallback?: boolean;
  }) => {
    setBusyAction("launch");
    setBanner(null);
    setFallbackModal(null);
    try {
      if (config) await api.updateAwsConfig(config);
      const launched = await api.launchAwsSession({
        project_id: activeProjectId,
        instance_type_override: override?.instance_type_override ?? null,
        market_type_override: override?.market_type_override ?? null,
        confirmed_fallback: override?.confirmed_fallback ?? false,
      });
      onSessionUpdated(launched);
      const marketLabel = launched.market_type === "on_demand" ? "Dedicated On-Demand" : "Spot";
      setBanner({
        kind: "ok",
        text: `Launched ${launched.instance_type} ${marketLabel} (${launched.instance_id}) in ${launched.availability_zone ?? launched.region} (${formatPhp(launched.hourly_php)}/hr).`,
      });
    } catch (err: unknown) {
      if (err instanceof FallbackConfirmationError) {
        setFallbackModal(err.payload);
      } else {
        setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleConfirmFallbackOption = async (opt: AWSFallbackOption) => {
    await handleLaunch({
      instance_type_override: opt.instance_type,
      market_type_override: opt.market_type,
      confirmed_fallback: true,
    });
  };

  const handleKillSwitch = async () => {
    setBusyAction("kill");
    setBanner(null);
    try {
      const res = await api.cancelAndTerminateAws();
      onSessionUpdated(res.session);
      setBanner({ kind: "ok", text: "Checkpoint requested and EC2 instance terminated." });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyAction(null);
    }
  };

  const handleCleanupOrphans = async () => {
    setBusyAction("orphans");
    setBanner(null);
    try {
      const res = await api.cleanupAwsOrphans();
      setBanner({
        kind: "ok",
        text:
          res.count > 0
            ? `Terminated ${res.count} orphaned EC2 instance(s): ${res.terminated_instance_ids.join(", ")}`
            : "Zero orphaned ephemeral EC2 instances found.",
      });
    } catch (err: unknown) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
      <div className="w-full max-w-xl bg-studio-panel border-l border-studio-border h-full flex flex-col shadow-2xl">
        {/* Header */}
        <div className="px-5 py-4 border-b border-studio-border flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <Cloud className="w-5 h-5 text-sky-400" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                AWS EC2 GPU Compute &amp; Tailscale Tunnel
              </h2>
              <p className="text-[11px] text-slate-400">{pill.label}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {banner && (
            <div
              className={`p-3 rounded-lg text-xs border ${
                banner.kind === "ok"
                  ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-300"
                  : "bg-rose-500/10 border-rose-500/40 text-rose-300"
              }`}
            >
              {banner.text}
            </div>
          )}

          {/* Live Session Cost, GPU Gauges & Emergency Kill Switch */}
          <div className="rounded-xl bg-slate-900/70 border border-studio-border p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                <Cpu className="w-4 h-4 text-emerald-400" />
                Live Session Meter
              </div>
              {session?.tailscale_ip && (
                <span className="inline-flex items-center gap-1 text-[11px] font-mono text-sky-300 bg-sky-500/10 border border-sky-500/30 px-2 py-0.5 rounded-full">
                  <ShieldCheck className="w-3 h-3" />
                  {session.tailscale_ip}
                  {session.tailscale_latency_ms !== null
                    ? ` · ${Math.round(session.tailscale_latency_ms)}ms`
                    : ""}
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="p-2.5 rounded-lg bg-slate-950/70 border border-studio-border">
                <div className="text-[11px] text-slate-400">Session Cost (PHP / USD)</div>
                <div className="text-base font-mono font-semibold text-slate-100 mt-0.5">
                  {formatPhp(session?.estimated_cost_php ?? 0)}{" "}
                  <span className="text-xs text-slate-400">
                    ({formatUsd(session?.estimated_cost_usd ?? 0)})
                  </span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-slate-800 mt-2 overflow-hidden">
                  <div
                    className={`h-full ${
                      budget.level === "critical"
                        ? "bg-rose-500"
                        : budget.level === "warning"
                          ? "bg-amber-400"
                          : "bg-emerald-500"
                    }`}
                    style={{ width: `${budget.pct}%` }}
                  />
                </div>
                <div className="text-[10px] text-slate-400 mt-1">
                  Cap: {formatPhp(session?.max_budget_php ?? config?.max_session_budget_php ?? 200)} ({budget.pct}%)
                </div>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-950/70 border border-studio-border">
                <div className="text-[11px] text-slate-400">GPU Saturation &amp; VRAM</div>
                <div className="text-base font-mono font-semibold text-slate-100 mt-0.5">
                  {session?.gpu_util_pct != null ? `${Math.round(session.gpu_util_pct)}% GPU` : "Idle"}
                </div>
                <div className="w-full h-1.5 rounded-full bg-slate-800 mt-2 overflow-hidden">
                  <div className="h-full bg-sky-400" style={{ width: `${vramPct}%` }} />
                </div>
                <div className="text-[10px] text-slate-400 mt-1">
                  {session?.vram_used_mb != null && session?.vram_total_mb != null
                    ? `${(session.vram_used_mb / 1024).toFixed(1)} / ${(session.vram_total_mb / 1024).toFixed(1)} GB VRAM`
                    : instanceTierLabel(session?.instance_type)}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                disabled={busyAction !== null || Boolean(isRunning)}
                onClick={() => handleLaunch()}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white"
              >
                <Play className="w-3.5 h-3.5" />
                {config?.use_spot === false
                  ? `Pre-Stage & Launch Dedicated ${config?.preferred_instance_type ?? "g6.2xlarge"}`
                  : `Pre-Stage & Launch ${config?.preferred_instance_type ?? "g6.2xlarge"} Spot`}
              </button>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleKillSwitch}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-white"
              >
                <PowerOff className="w-3.5 h-3.5" />
                Checkpoint &amp; Terminate Now
              </button>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleCleanupOrphans}
                title="Scan for and terminate any lingering ephemeral EC2 instances"
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-studio-border"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Cleanup Orphans
              </button>
            </div>
          </div>

          {/* AWS Configuration */}
          {config && (
            <div className="rounded-xl bg-slate-900/50 border border-studio-border p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-200">
                  AWS EC2 &amp; Budget Settings
                </span>
                <label className="inline-flex items-center gap-1.5 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={config.enabled}
                    onChange={(e) => setConfig({ ...config, enabled: e.target.checked })}
                  />
                  Enable AWS EC2
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">AWS Region</label>
                  <select
                    value={config.region}
                    onChange={(e) => setConfig({ ...config, region: e.target.value })}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-studio-border text-slate-100"
                  >
                    {REGION_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">S3 Workspace Bucket</label>
                  <input
                    type="text"
                    value={config.s3_bucket}
                    placeholder="e.g. my-face-pipeline-seoul"
                    onChange={(e) => setConfig({ ...config, s3_bucket: e.target.value })}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-studio-border text-slate-100 font-mono"
                  />
                </div>

                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">
                    Max Session Budget (PHP)
                  </label>
                  <input
                    type="number"
                    min={10}
                    step={10}
                    value={config.max_session_budget_php}
                    onChange={(e) =>
                      setConfig({ ...config, max_session_budget_php: Number(e.target.value) || 200 })
                    }
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-studio-border text-slate-100 font-mono"
                  />
                </div>

                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">
                    Golden AMI ID (optional)
                  </label>
                  <input
                    type="text"
                    value={config.golden_ami_id}
                    placeholder="Auto-resolve SSM AL2023 DLAMI"
                    onChange={(e) => setConfig({ ...config, golden_ami_id: e.target.value })}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-studio-border text-slate-100 font-mono"
                  />
                </div>
              </div>

              {/* Compute Mode & Preferred GPU Tier */}
              <div className="rounded-lg bg-slate-950/70 border border-studio-border p-3 space-y-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-slate-300">Compute Mode</span>
                  <div className="inline-flex rounded-lg bg-slate-900 p-0.5 border border-studio-border">
                    <button
                      type="button"
                      onClick={() => persistConfigPatch({ use_spot: true })}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition ${
                        config.use_spot
                          ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Spot (Cheapest)
                    </button>
                    <button
                      type="button"
                      onClick={() => persistConfigPatch({ use_spot: false })}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition ${
                        !config.use_spot
                          ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Dedicated On-Demand
                    </button>
                  </div>
                </div>

                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Preferred GPU Tier</label>
                  <select
                    value={config.preferred_instance_type ?? "g6.2xlarge"}
                    onChange={(e) => persistConfigPatch({ preferred_instance_type: e.target.value })}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-studio-border text-slate-100"
                  >
                    {TIER_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="flex flex-wrap gap-4 text-xs text-slate-300 pt-1">
                <label className="inline-flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={config.auto_launch_ec2}
                    onChange={(e) => setConfig({ ...config, auto_launch_ec2: e.target.checked })}
                  />
                  Auto Pre-Stage &amp; Boot on AWS Job Queue
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={config.require_fallback_confirmation ?? true}
                    onChange={(e) =>
                      persistConfigPatch({ require_fallback_confirmation: e.target.checked })
                    }
                  />
                  Ask Confirmation Before GPU Fallback
                </label>
              </div>

              <div className="flex gap-2 pt-1">
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={handleSaveConfig}
                  className="px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-600 hover:bg-sky-500 text-white"
                >
                  Save Settings
                </button>
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={handlePreflight}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-studio-border"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${busyAction === "preflight" ? "animate-spin" : ""}`} />
                  Check Quotas &amp; Live Spot Prices
                </button>
              </div>
            </div>
          )}

          {/* Pre-Flight Report & Live Spot Table */}
          {preflight && (
            <div className="rounded-xl bg-slate-900/50 border border-studio-border p-4 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                  {preflight.ok ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 text-amber-400" />
                  )}
                  Pre-Flight Report ({preflight.region})
                </span>
                <span className="font-mono text-[11px] text-slate-400">
                  Spot G/VT Quota: {preflight.spot_g_vcpu_quota} vCPUs
                </span>
              </div>

              {preflight.errors.length > 0 && (
                <ul className="list-disc pl-4 text-rose-300 space-y-1">
                  {preflight.errors.map((e, i) => (
                    <li key={i}>{e}</li>
                  ))}
                </ul>
              )}

              {preflight.quota_help_cmd && !preflight.quota_ok && (
                <pre className="p-2 rounded bg-slate-950 text-[10px] text-amber-300 overflow-x-auto">
                  {preflight.quota_help_cmd}
                </pre>
              )}

              {preflight.tier_quotes.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead className="text-slate-400 border-b border-studio-border">
                      <tr>
                        <th className="py-1">Tier</th>
                        <th className="py-1">AZ</th>
                        <th className="py-1">Spot/hr</th>
                        <th className="py-1">PHP/hr</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-studio-border/50 font-mono">
                      {preflight.tier_quotes.map((q) => (
                        <tr key={q.instance_type} className={!q.eligible_for_quota ? "opacity-45" : ""}>
                          <td className="py-1 text-slate-200">{q.instance_type}</td>
                          <td className="py-1 text-slate-400">{q.cheapest_az ?? "—"}</td>
                          <td className="py-1 text-emerald-300">
                            {q.spot_usd_hr != null ? formatUsd(q.spot_usd_hr) : "—"}
                          </td>
                          <td className="py-1 text-sky-300">
                            {q.spot_php_hr != null ? formatPhp(q.spot_php_hr) : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* Live Tailscale SSE Log Stream */}
          <div className="rounded-xl bg-slate-950 border border-studio-border p-3 space-y-2">
            <div className="flex items-center justify-between text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5 font-medium">
                <Terminal className="w-3.5 h-3.5 text-sky-400" />
                Live EC2 Worker Stream (Tailscale WireGuard)
              </span>
              <span className="text-[10px] text-slate-500 font-mono">
                {isRunning ? "Streaming" : "Idle"}
              </span>
            </div>
            <pre className="h-36 overflow-y-auto text-[11px] font-mono text-slate-300 whitespace-pre-wrap">
              {logs.length > 0
                ? logs.join("\n")
                : "No live log output yet. Launch an AWS Spot session to stream driver.log here."}
            </pre>
          </div>
        </div>
      </div>
      {/* Interactive GPU Capacity Fallback Confirmation Modal */}
      {fallbackModal && (
        <div className="fixed inset-0 z-60 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-lg rounded-xl bg-studio-panel border border-amber-500/40 shadow-2xl p-5 space-y-4">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-slate-100">
                  {fallbackModal.requested_tier}{" "}
                  {fallbackModal.requested_market === "on_demand" ? "On-Demand" : "Spot"} Unavailable
                  in {fallbackModal.region}
                </h3>
                <p className="text-xs text-slate-300">
                  No silent GPU downgrade was performed. Choose how you want to proceed, or cancel to
                  stay at ₱0/hr:
                </p>
              </div>
            </div>

            <div className="space-y-2">
              {fallbackModal.fallback_options.map((opt) => (
                <button
                  key={`${opt.instance_type}-${opt.market_type}`}
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() => handleConfirmFallbackOption(opt)}
                  className="w-full text-left p-3 rounded-lg bg-slate-900 hover:bg-slate-800 border border-studio-border hover:border-sky-400/60 transition disabled:opacity-50"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-100">{opt.label}</span>
                    <span
                      className={`text-xs font-mono font-semibold ${
                        opt.market_type === "on_demand" ? "text-amber-300" : "text-emerald-300"
                      }`}
                    >
                      ~{formatPhp(opt.hourly_php)}/hr ({formatUsd(opt.hourly_usd)})
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">{opt.note}</p>
                </button>
              ))}
            </div>

            <div className="flex justify-end pt-1">
              <button
                type="button"
                onClick={() => setFallbackModal(null)}
                className="px-3.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-studio-border"
              >
                Cancel (Stay Stopped · ₱0/hr)
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
