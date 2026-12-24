"""V4 Ephemeral AWS EC2 Spot Orchestrator with AZ-aware 5-tier cascade & 3-layer auto-termination."""

from __future__ import annotations

import logging
import shlex
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from face_pipeline.config import AWSConfig
from face_pipeline.storage.schemas import AWSSessionState, SpotTierQuote, utc_now_iso

from .aws_config import (
    GPU_INSTANCE_SPECS,
    cloudwatch_terminate_arn,
    estimate_session_cost,
    usd_to_php,
)
from .preflight import query_az_spot_quotes, resolve_latest_dlami

logger = logging.getLogger(__name__)

EPHEMERAL_TAG_KEY = "face-pipeline:ephemeral"
EPHEMERAL_TAG_VALUE = "true"
CLOUDWATCH_ALARM_PREFIX = "face-pipeline-idle-"

# AWS EC2 error codes that justify cascading to the next AZ or GPU tier
CAPACITY_FALLBACK_ERROR_CODES: frozenset[str] = frozenset(
    {
        "InsufficientInstanceCapacity",
        "SpotMaxPriceTooLow",
        "MaxSpotInstanceCountExceeded",
        "Unsupported",
        "InstanceLimitExceeded",
    }
)


class CapacityFallbackRequiredError(RuntimeError):
    """Raised when the requested GPU tier lacks capacity and explicit user confirmation is required."""

    def __init__(
        self,
        message: str,
        *,
        requested_tier: str,
        requested_market: Literal["spot", "on_demand"],
        region: str,
        fallback_options: list[dict[str, Any]],
        attempts_summary: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.requested_tier = requested_tier
        self.requested_market = requested_market
        self.region = region
        self.fallback_options = fallback_options
        self.attempts_summary = attempts_summary or []


def _extract_aws_error_code(exc: Exception) -> str:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        err = resp.get("Error")
        if isinstance(err, dict) and err.get("Code"):
            return str(err["Code"])
    return exc.__class__.__name__


def build_worker_user_data(
    *,
    session_id: str,
    s3_bucket: str,
    s3_prefix: str,
    region: str,
    tailscale_auth_key: str,
    hourly_usd: float,
    php_per_usd: float,
    max_budget_php: float,
    idle_terminate_sec: int,
    max_session_hours: float = 4.0,
    tailscale_hostname: str | None = None,
    alarm_name: str | None = None,
    extra_worker_args: list[str] | None = None,
) -> str:
    """Generate an ephemeral EC2 bootstrap script with NVMe mount, Tailscale WireGuard & fail-safe shutdown."""
    hostname = tailscale_hostname or f"fp-gpu-{session_id}"
    extra = " ".join(shlex.quote(a) for a in (extra_worker_args or []))
    alarm_env = shlex.quote(alarm_name or "")
    clean_ts_key = tailscale_auth_key.strip()
    if clean_ts_key:
        tailscale_block = [
            "# 2. Join Tailscale WireGuard mesh ephemerally (0 public inbound ports)",
            "sudo systemctl enable --now tailscaled || true",
            (
                "sudo tailscale up "
                f"--authkey={shlex.quote(clean_ts_key)} "
                f"--hostname={shlex.quote(hostname)} "
                "--ephemeral --accept-routes=false "
                '|| echo "[fp-userdata] WARN: tailscale up failed; continuing in S3-backed mode"'
            ),
        ]
    else:
        tailscale_block = [
            "# 2. Tailscale auth key not set; running in S3-backed headless mode",
            'echo "[fp-userdata] No Tailscale auth key provided; using S3 control & telemetry sync."',
        ]

    s3_log_key = f"{s3_prefix.strip('/')}/sessions/{session_id}/userdata.log"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "exec > >(tee -a /var/log/face-pipeline-userdata.log /dev/console) 2>&1",
        'echo "[fp-userdata] Booting ephemeral GPU worker session ' + session_id + '"',
        "",
        "# Layer-1 fail-safe: upload session log to S3 and guarantee OS shutdown -> EC2 termination on any exit/crash",
        "cleanup_and_halt() {",
        "  local rc=$?",
        '  echo "[fp-userdata] Worker exited (rc=$rc); uploading userdata.log to S3 and halting..."',
        "  if [ -x /opt/face-pipeline/venv/bin/python ]; then",
        (
            "    /opt/face-pipeline/venv/bin/python -c "
            f"\"import boto3; boto3.client('s3', region_name={region!r}).upload_file('/var/log/face-pipeline-userdata.log', {s3_bucket!r}, {s3_log_key!r})\" "
            "|| true"
        ),
        "  fi",
        "  sync || true",
        "  sudo shutdown -h now || shutdown -h now || true",
        "}",
        "trap cleanup_and_halt EXIT",
        "",
        "# 1. Mount local NVMe instance store (225-450 GB ephemeral scratchpad)",
        "if [ -x /usr/local/bin/mount-nvme-scratch.sh ]; then",
        "  sudo /usr/local/bin/mount-nvme-scratch.sh /mnt/nvme_scratch",
        "else",
        "  sudo mkdir -p /mnt/nvme_scratch",
        "  sudo chmod 1777 /mnt/nvme_scratch",
        "fi",
        "mkdir -p /mnt/nvme_scratch/workspace /mnt/nvme_scratch/scratch",
        "",
        "# 1b. Fast-forward editable repo on Golden AMI if newer commits exist on main",
        "if [ -d /opt/face-pipeline/face-detection/.git ]; then",
        "  git -C /opt/face-pipeline/face-detection pull --ff-only origin main || true",
        "fi",
        "",
        "# 1c. Ensure CUDA 12 / cuDNN 9 shared libraries & unversioned .so symlinks exist for onnxruntime-gpu",
        "if [ -x /opt/face-pipeline/venv/bin/pip ]; then",
        "  if ! ls /opt/face-pipeline/venv/lib*/python*/site-packages/nvidia/cudnn/lib/libcudnn.so* >/dev/null 2>&1; then",
        '    echo "[fp-userdata] Installing CUDA 12 / cuDNN runtime wheels into main venv..."',
        "    /opt/face-pipeline/venv/bin/pip install --prefer-binary -q nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12",
        "  fi",
        "  for libdir in /opt/face-pipeline/venv/lib*/python*/site-packages/nvidia/*/lib; do",
        '    if [ -d "$libdir" ]; then',
        '      for f in "$libdir"/lib*.so.[0-9]*; do',
        '        [ -e "$f" ] || continue',
        '        base="${f%%.so.*}.so"',
        '        [ -e "$base" ] || ln -sf "$(basename "$f")" "$base" || true',
        "      done",
        '      export LD_LIBRARY_PATH="${libdir}:${LD_LIBRARY_PATH:-}"',
        "    fi",
        "  done",
        "fi",
        "",
        *tailscale_block,
        "",
        "# 3. Export runtime environment for AWS batch-chaining worker & watchdog",
        "export FACE_PIPELINE_SCRATCH_DIR=/mnt/nvme_scratch/scratch",
        f"export FACE_PIPELINE_AWS_SESSION_ID={shlex.quote(session_id)}",
        f"export FACE_PIPELINE_AWS_REGION={shlex.quote(region)}",
        f"export FACE_PIPELINE_S3_BUCKET={shlex.quote(s3_bucket)}",
        f"export FACE_PIPELINE_S3_PREFIX={shlex.quote(s3_prefix)}",
        f"export FACE_PIPELINE_HOURLY_USD={hourly_usd:.4f}",
        f"export FACE_PIPELINE_PHP_PER_USD={php_per_usd:.2f}",
        f"export FACE_PIPELINE_MAX_BUDGET_PHP={max_budget_php:.2f}",
        f"export FACE_PIPELINE_MAX_SESSION_HOURS={max_session_hours:.2f}",
        f"export FACE_PIPELINE_IDLE_TERMINATE_SEC={int(idle_terminate_sec)}",
        "export FACE_PIPELINE_CHECKPOINT_GRACE_SEC=75",
        f"export FACE_PIPELINE_ALARM_NAME={alarm_env}",
        "export FACE_PIPELINE_DFL_PYTHON=/opt/face-pipeline/micromamba/envs/dfl/bin/python",
        "export FACE_PIPELINE_DFL_REPO=/opt/face-pipeline/DeepFaceLab",
        "",
        "# 4. Launch batch-chaining AWS worker (forward SIGTERM cleanly for Spot graceful checkpointing)",
        "if [ -x /opt/face-pipeline/venv/bin/face-pipeline ]; then",
        "  FP_BIN=/opt/face-pipeline/venv/bin/face-pipeline",
        "elif [ -x /opt/face-pipeline/.venv/bin/face-pipeline ]; then",
        "  FP_BIN=/opt/face-pipeline/.venv/bin/face-pipeline",
        "else",
        "  FP_BIN=face-pipeline",
        "fi",
        "WORKER_PID=''",
        'trap \'if [ -n "$WORKER_PID" ]; then kill -TERM "$WORKER_PID" 2>/dev/null || true; wait "$WORKER_PID" 2>/dev/null || true; fi\' TERM INT',
        (
            '"$FP_BIN" worker '
            "--workspace /mnt/nvme_scratch/workspace "
            "--backend aws "
            "--target aws "
            "--device cuda "
            f"--worker-id {shlex.quote(hostname)} "
            f"--s3-bucket {shlex.quote(s3_bucket)} "
            f"--s3-prefix {shlex.quote(s3_prefix)} "
            f"--region {shlex.quote(region)} "
            f"--session-id {shlex.quote(session_id)}"
            + (f" {extra}" if extra else "")
            + " &"
        ),
        "WORKER_PID=$!",
        'wait "$WORKER_PID"',
        "",
    ]
    return "\n".join(lines)


class EC2ComputeManager:
    """Manages ephemeral GPU Spot EC2 sessions with AZ-aware cascade, CloudWatch kill-switch & orphan cleanup."""

    def __init__(
        self,
        config: AWSConfig,
        *,
        ec2_client: Any | None = None,
        cw_client: Any | None = None,
        ssm_client: Any | None = None,
    ) -> None:
        self.config = config
        self._ec2_client = ec2_client
        self._cw_client = cw_client
        self._ssm_client = ssm_client

    @property
    def ec2(self) -> Any:
        if self._ec2_client is None:
            import boto3

            self._ec2_client = boto3.client("ec2", region_name=self.config.region)
        return self._ec2_client

    @property
    def cw(self) -> Any:
        if self._cw_client is None:
            import boto3

            self._cw_client = boto3.client("cloudwatch", region_name=self.config.region)
        return self._cw_client

    @property
    def ssm(self) -> Any:
        if self._ssm_client is None:
            import boto3

            self._ssm_client = boto3.client("ssm", region_name=self.config.region)
        return self._ssm_client

    def verify_zero_inbound_security_group(self, security_group_id: str) -> None:
        """Raise ValueError if `security_group_id` exposes any public/inbound rules."""
        resp = self.ec2.describe_security_groups(GroupIds=[security_group_id])
        groups = resp.get("SecurityGroups", [])
        if not groups:
            raise ValueError(f"Security Group {security_group_id} not found in {self.config.region}.")
        inbound = groups[0].get("IpPermissions", [])
        if inbound:
            raise ValueError(
                f"Security Group {security_group_id} has {len(inbound)} inbound rule(s); "
                "V4 Tailscale-only architecture requires 0 inbound rules."
            )

    def attach_idle_terminate_alarm(
        self,
        instance_id: str,
        *,
        region: str | None = None,
        threshold_cpu_pct: float = 5.0,
        period_sec: int = 300,
        evaluation_periods: int = 3,
    ) -> str:
        """Attach Layer-3 CloudWatch dead-man's-switch alarm (`CPUUtilization < 5%` for 15 min -> terminate)."""
        target_region = region or self.config.region
        alarm_name = f"{CLOUDWATCH_ALARM_PREFIX}{instance_id}"
        self.cw.put_metric_alarm(
            AlarmName=alarm_name,
            AlarmDescription=(
                f"Auto-terminate ephemeral face-pipeline GPU instance {instance_id} "
                f"if CPU < {threshold_cpu_pct}% for {(period_sec * evaluation_periods) // 60} min."
            ),
            ActionsEnabled=True,
            AlarmActions=[cloudwatch_terminate_arn(target_region)],
            MetricName="CPUUtilization",
            Namespace="AWS/EC2",
            Statistic="Average",
            Dimensions=[{"Name": "InstanceId", "Value": instance_id}],
            Period=int(period_sec),
            EvaluationPeriods=int(evaluation_periods),
            Threshold=float(threshold_cpu_pct),
            ComparisonOperator="LessThanThreshold",
            TreatMissingData="notBreaching",
        )
        return alarm_name

    def delete_idle_alarm(self, alarm_name: str) -> None:
        """Best-effort delete of a CloudWatch idle auto-terminate alarm."""
        if not alarm_name:
            return
        try:
            self.cw.delete_alarms(AlarmNames=[alarm_name])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to delete CloudWatch alarm %s: %s", alarm_name, exc)

    def _ordered_tiers(self, primary_tier: str | None = None) -> list[str]:
        tiers: list[str] = []
        if primary_tier and primary_tier in GPU_INSTANCE_SPECS:
            tiers.append(primary_tier)
        for t in self.config.instance_cascade:
            if t in GPU_INSTANCE_SPECS and t not in tiers:
                tiers.append(t)
        return tiers

    def _build_fallback_options(
        self,
        tier_quotes: list[SpotTierQuote],
        *,
        requested_tier: str,
        requested_market: Literal["spot", "on_demand"],
    ) -> list[dict[str, Any]]:
        """Build ranked user-confirmable GPU fallback choices (prioritizing 8-vCPU tiers & Dedicated On-Demand)."""
        quote_by_type = {q.instance_type: q for q in tier_quotes}
        candidates: list[tuple[str, Literal["spot", "on_demand"], str]] = []

        # 1. Recommended 8-vCPU Spot alternatives (e.g. g5.2xlarge A10G 24GB in same region/bucket/AMI)
        for itype in ("g5.2xlarge", "g6.2xlarge"):
            if (itype, "spot") != (requested_tier, requested_market) and itype in GPU_INSTANCE_SPECS:
                note = (
                    "24 GB VRAM · 8 vCPU · Same Seoul S3 & Golden AMI (fast Spot alternative)"
                    if itype == "g5.2xlarge"
                    else "24 GB VRAM · 8 vCPU · Primary L4 Spot tier"
                )
                candidates.append((itype, "spot", note))

        # 2. Dedicated On-Demand for the requested tier (zero Spot interruptions!)
        if requested_tier in GPU_INSTANCE_SPECS and requested_market != "on_demand":
            candidates.append(
                (
                    requested_tier,
                    "on_demand",
                    "Dedicated On-Demand — zero Spot interruptions, full 8-vCPU speed",
                )
            )
        elif "g6.2xlarge" in GPU_INSTANCE_SPECS and ("g6.2xlarge", "on_demand") != (
            requested_tier,
            requested_market,
        ):
            candidates.append(
                (
                    "g6.2xlarge",
                    "on_demand",
                    "Dedicated On-Demand L4 24GB · 8 vCPU — zero Spot interruptions",
                )
            )

        # 3. Remaining cascade Spot tiers (4-vCPU g6.xlarge, 16GB g4dn.2xlarge)
        for itype in self._ordered_tiers(requested_tier):
            if (itype, "spot") == (requested_tier, requested_market):
                continue
            if any(c[0] == itype and c[1] == "spot" for c in candidates):
                continue
            if itype == "g6.xlarge":
                note = "4 vCPU (2 cores) — ~2x slower CPU augmentation than 8-vCPU tiers"
            elif itype == "g4dn.2xlarge":
                note = "T4 16 GB VRAM · 8 vCPU — cheaper but older Turing GPU"
            else:
                note = "Alternative Spot GPU tier"
            candidates.append((itype, "spot", note))

        options: list[dict[str, Any]] = []
        for itype, market, note in candidates:
            spec = GPU_INSTANCE_SPECS[itype]
            q = quote_by_type.get(itype)
            hourly_usd = (
                float(q.spot_usd_hr)
                if (market == "spot" and q is not None and q.spot_usd_hr is not None)
                else float(spec.fallback_spot_usd_hr if market == "spot" else spec.ondemand_usd_hr)
            )
            hourly_php = usd_to_php(hourly_usd, self.config.php_per_usd)
            options.append(
                {
                    "instance_type": itype,
                    "market_type": market,
                    "gpu_name": spec.gpu_name,
                    "vcpus": spec.vcpus,
                    "vram_gb": spec.vram_gb,
                    "hourly_usd": round(hourly_usd, 4),
                    "hourly_php": hourly_php,
                    "available_azs": list(q.available_azs) if q else [],
                    "recommended_az": q.cheapest_az if q else None,
                    "label": (
                        f"Dedicated {itype} On-Demand ({spec.gpu_name} {spec.vram_gb}GB · {spec.vcpus} vCPU)"
                        if market == "on_demand"
                        else f"{itype} Spot ({spec.gpu_name} {spec.vram_gb}GB · {spec.vcpus} vCPU)"
                    ),
                    "note": note,
                }
            )
        return options

    def _build_launch_attempts(
        self,
        tier_quotes: list[SpotTierQuote],
        *,
        spot_vcpu_quota: int | None = None,
        ondemand_vcpu_quota: int | None = None,
        primary_tier: str | None = None,
        market_type_override: Literal["spot", "on_demand"] | None = None,
        strict_single_tier: bool = False,
    ) -> list[tuple[str, str | None, str, float]]:
        """Build ordered `(instance_type, az, market_type, hourly_usd)` attempts respecting mode & confirmation gate."""
        quote_by_type = {q.instance_type: q for q in tier_quotes}
        attempts: list[tuple[str, str | None, str, float]] = []

        ordered_tiers = self._ordered_tiers(primary_tier)
        if strict_single_tier and primary_tier and primary_tier in GPU_INSTANCE_SPECS:
            ordered_tiers = [primary_tier]

        use_spot = (
            (market_type_override == "spot")
            if market_type_override is not None
            else bool(self.config.use_spot)
        )
        try_ondemand = (
            (market_type_override == "on_demand")
            if market_type_override is not None
            else ((not use_spot) or (self.config.allow_ondemand_fallback and not strict_single_tier))
        )

        # 1. Spot attempts (cheapest AZ first per tier)
        if use_spot:
            for itype in ordered_tiers:
                spec = GPU_INSTANCE_SPECS.get(itype)
                if spec is None:
                    continue
                if spot_vcpu_quota is not None and spot_vcpu_quota > 0 and spec.vcpus > spot_vcpu_quota:
                    continue
                q = quote_by_type.get(itype)
                az_candidates: list[str | None] = []
                if q and q.cheapest_az:
                    az_candidates.append(q.cheapest_az)
                if q:
                    for az in q.available_azs:
                        if az not in az_candidates:
                            az_candidates.append(az)
                if not az_candidates:
                    az_candidates = [None]
                hourly_usd = (
                    q.spot_usd_hr
                    if (q is not None and q.spot_usd_hr is not None)
                    else spec.fallback_spot_usd_hr
                )
                for az in az_candidates:
                    attempts.append((itype, az, "spot", float(hourly_usd)))

        # 2. On-Demand attempts (direct when Dedicated On-Demand selected, or opt-in silent fallback)
        if try_ondemand:
            for itype in ordered_tiers:
                spec = GPU_INSTANCE_SPECS.get(itype)
                if spec is None:
                    continue
                if (
                    ondemand_vcpu_quota is not None
                    and ondemand_vcpu_quota > 0
                    and spec.vcpus > ondemand_vcpu_quota
                ):
                    continue
                q = quote_by_type.get(itype)
                az_candidates = list(q.available_azs) if (q and q.available_azs) else [None]
                for az in az_candidates:
                    attempts.append((itype, az, "on_demand", float(spec.ondemand_usd_hr)))

        return attempts

    def launch_session(
        self,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
        tailscale_auth_key: str = "",
        tier_quotes: list[SpotTierQuote] | None = None,
        spot_vcpu_quota: int | None = None,
        ondemand_vcpu_quota: int | None = None,
        instance_type_override: str | None = None,
        market_type_override: Literal["spot", "on_demand"] | None = None,
        allow_silent_fallback: bool | None = None,
        root_ebs_gb: int = 80,
        root_device_name: str = "/dev/xvda",
        verify_sg: bool = True,
        attach_alarm: bool = True,
        dry_run: bool = False,
    ) -> AWSSessionState:
        """Launch an ephemeral GPU instance via modern `ec2:RunInstances` with confirmation-gated fallback."""
        if not self.config.s3_bucket:
            raise ValueError("AWSConfig.s3_bucket must be configured before launching an EC2 session.")
        resolved_sg_id = self.config.security_group_id.strip()
        if verify_sg and resolved_sg_id:
            self.verify_zero_inbound_security_group(resolved_sg_id)

        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        ts_hostname = f"fp-gpu-{sid}"

        # Resolve Golden AMI or dynamic non-deprecated SSM DLAMI
        ami_id = self.config.golden_ami_id.strip()
        if not ami_id:
            resolved_ami, _ssm_path = resolve_latest_dlami(
                self.ssm,
                os_preference=self.config.ami_os_preference,
            )
            if not resolved_ami:
                raise RuntimeError(
                    f"Could not resolve an active Deep Learning Base AMI in {self.config.region}."
                )
            ami_id = resolved_ami

        requested_tier = (
            (instance_type_override or "").strip()
            or (self.config.preferred_instance_type or "").strip()
            or (self.config.instance_cascade[0] if self.config.instance_cascade else "g6.2xlarge")
        )
        if requested_tier not in GPU_INSTANCE_SPECS:
            raise ValueError(
                f"Unknown GPU instance tier '{requested_tier}'. Supported: {sorted(GPU_INSTANCE_SPECS)}"
            )
        requested_market: Literal["spot", "on_demand"] = (
            market_type_override
            if market_type_override is not None
            else ("spot" if self.config.use_spot else "on_demand")
        )
        strict_single_tier = (
            (instance_type_override is not None)
            or (market_type_override is not None)
            or (
                self.config.require_fallback_confirmation
                if allow_silent_fallback is None
                else (not allow_silent_fallback)
            )
        )

        quote_tiers = list(
            dict.fromkeys(
                [requested_tier, *self.config.instance_cascade, "g5.2xlarge", "g6.2xlarge", "g6.xlarge"]
            )
        )
        quotes = (
            tier_quotes
            if tier_quotes is not None
            else query_az_spot_quotes(
                self.ec2,
                [t for t in quote_tiers if t in GPU_INSTANCE_SPECS],
                php_per_usd=self.config.php_per_usd,
                spot_vcpu_quota=spot_vcpu_quota,
            )
        )
        attempts = self._build_launch_attempts(
            quotes,
            spot_vcpu_quota=spot_vcpu_quota,
            ondemand_vcpu_quota=ondemand_vcpu_quota,
            primary_tier=requested_tier,
            market_type_override=market_type_override,
            strict_single_tier=strict_single_tier,
        )
        if not attempts:
            raise RuntimeError(
                f"No eligible GPU instance tiers available for {requested_tier} ({requested_market}) "
                f"in {self.config.region}."
            )

        last_errors: list[str] = []
        for itype, az, market_type, hourly_usd in attempts:
            user_data = build_worker_user_data(
                session_id=sid,
                s3_bucket=self.config.s3_bucket,
                s3_prefix=self.config.s3_prefix,
                region=self.config.region,
                tailscale_auth_key=tailscale_auth_key,
                hourly_usd=hourly_usd,
                php_per_usd=self.config.php_per_usd,
                max_budget_php=self.config.max_session_budget_php,
                idle_terminate_sec=self.config.idle_terminate_sec,
                max_session_hours=self.config.max_session_hours,
                tailscale_hostname=ts_hostname,
            )

            tags = [
                {"Key": "Name", "Value": ts_hostname},
                {"Key": EPHEMERAL_TAG_KEY, "Value": EPHEMERAL_TAG_VALUE},
                {"Key": "face-pipeline:session", "Value": sid},
                {"Key": "face-pipeline:market", "Value": market_type},
            ]
            if project_id:
                tags.append({"Key": "face-pipeline:project", "Value": project_id})

            run_kwargs: dict[str, Any] = {
                "ImageId": ami_id,
                "InstanceType": itype,
                "MinCount": 1,
                "MaxCount": 1,
                "InstanceInitiatedShutdownBehavior": "terminate",
                "MetadataOptions": {
                    "HttpTokens": "required",
                    "HttpEndpoint": "enabled",
                    "HttpPutResponseHopLimit": 1,
                },
                "BlockDeviceMappings": [
                    {
                        "DeviceName": root_device_name,
                        "Ebs": {
                            "VolumeSize": int(root_ebs_gb),
                            "VolumeType": "gp3",
                            "DeleteOnTermination": True,
                        },
                    }
                ],
                "TagSpecifications": [
                    {"ResourceType": "instance", "Tags": tags},
                    {"ResourceType": "volume", "Tags": tags},
                ],
                "UserData": user_data,
                "DryRun": dry_run,
            }
            if market_type == "spot":
                run_kwargs["InstanceMarketOptions"] = {
                    "MarketType": "spot",
                    "SpotOptions": {
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                }
            if az:
                run_kwargs["Placement"] = {"AvailabilityZone": az}
            if self.config.security_group_id:
                run_kwargs["SecurityGroupIds"] = [self.config.security_group_id]
            if self.config.subnet_id:
                run_kwargs["SubnetId"] = self.config.subnet_id
            if self.config.iam_instance_profile:
                run_kwargs["IamInstanceProfile"] = {"Name": self.config.iam_instance_profile}

            try:
                resp = self.ec2.run_instances(**run_kwargs)
                instances = resp.get("Instances", [])
                if not instances:
                    raise RuntimeError("ec2:RunInstances returned an empty Instances list.")
                inst = instances[0]
                instance_id = str(inst["InstanceId"])
                actual_az = str(inst.get("Placement", {}).get("AvailabilityZone") or az or "")
                now_iso = utc_now_iso()

                if attach_alarm and not dry_run:
                    try:
                        self.attach_idle_terminate_alarm(instance_id, region=self.config.region)
                    except Exception as alarm_exc:  # noqa: BLE001
                        logger.warning(
                            "CloudWatch idle alarm skipped for %s (%s); UserData EXIT trap & SpotAndBudgetWatchdog remain active.",
                            instance_id,
                            alarm_exc,
                        )

                return AWSSessionState(
                    session_id=sid,
                    status="booting",
                    region=self.config.region,
                    availability_zone=actual_az or None,
                    instance_id=instance_id,
                    instance_type=itype,
                    market_type="spot" if market_type == "spot" else "on_demand",
                    hourly_usd=round(hourly_usd, 4),
                    hourly_php=usd_to_php(hourly_usd, self.config.php_per_usd),
                    elapsed_sec=0.0,
                    estimated_cost_usd=0.0,
                    estimated_cost_php=0.0,
                    max_budget_php=self.config.max_session_budget_php,
                    tailscale_hostname=ts_hostname,
                    started_at=now_iso,
                    updated_at=now_iso,
                )
            except Exception as exc:
                code = _extract_aws_error_code(exc)
                if dry_run and code == "DryRunOperation":
                    now_iso = utc_now_iso()
                    return AWSSessionState(
                        session_id=sid,
                        status="stopped",
                        region=self.config.region,
                        availability_zone=az,
                        instance_id="i-dryrun",
                        instance_type=itype,
                        market_type="spot" if market_type == "spot" else "on_demand",
                        hourly_usd=round(hourly_usd, 4),
                        hourly_php=usd_to_php(hourly_usd, self.config.php_per_usd),
                        max_budget_php=self.config.max_session_budget_php,
                        tailscale_hostname=ts_hostname,
                        started_at=now_iso,
                        updated_at=now_iso,
                    )
                if code in CAPACITY_FALLBACK_ERROR_CODES:
                    msg = f"{itype} ({market_type}, az={az or 'any'}): {code}"
                    logger.warning("Spot/EC2 capacity fallback triggered — %s", msg)
                    last_errors.append(msg)
                    continue
                raise

        if strict_single_tier:
            fallback_options = self._build_fallback_options(
                quotes,
                requested_tier=requested_tier,
                requested_market=requested_market,
            )
            raise CapacityFallbackRequiredError(
                (
                    f"{requested_tier} ({requested_market}) currently has no available capacity in "
                    f"{self.config.region}. Confirm an alternative GPU tier or Dedicated On-Demand "
                    f"to proceed. Attempts: {'; '.join(last_errors)}"
                ),
                requested_tier=requested_tier,
                requested_market=requested_market,
                region=self.config.region,
                fallback_options=fallback_options,
                attempts_summary=last_errors,
            )

        ondemand_hint = (
            ""
            if self.config.allow_ondemand_fallback
            else " On-Demand fallback is disabled (set allow_ondemand_fallback=True to opt in)."
        )
        raise RuntimeError(
            f"All EC2 GPU launch tiers exhausted in {self.config.region}.{ondemand_hint} "
            f"Attempts: {'; '.join(last_errors)}"
        )

    def refresh_session_cost(
        self,
        state: AWSSessionState,
        *,
        now: datetime | None = None,
    ) -> AWSSessionState:
        """Return an updated copy of `state` with live elapsed seconds and USD/PHP session cost."""
        if not state.started_at:
            return state
        started = datetime.fromisoformat(state.started_at)
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        ref_now = now or datetime.now(timezone.utc)
        elapsed = max(0.0, (ref_now - started).total_seconds())
        cost_usd, cost_php = estimate_session_cost(
            elapsed, state.hourly_usd, self.config.php_per_usd
        )
        return state.model_copy(
            update={
                "elapsed_sec": round(elapsed, 2),
                "estimated_cost_usd": cost_usd,
                "estimated_cost_php": cost_php,
                "updated_at": ref_now.isoformat(),
            }
        )

    def terminate_instance(
        self,
        instance_id: str,
        *,
        alarm_name: str | None = None,
        reason: str = "completed",
    ) -> dict[str, Any]:
        """Delete the instance's CloudWatch alarm, cancel any Spot request (freeing vCPU quota immediately), and terminate EC2."""
        resolved_alarm = alarm_name or f"{CLOUDWATCH_ALARM_PREFIX}{instance_id}"
        self.delete_idle_alarm(resolved_alarm)
        try:
            desc = self.ec2.describe_instances(InstanceIds=[instance_id])
            sir_ids = [
                str(inst["SpotInstanceRequestId"])
                for res in desc.get("Reservations", [])
                for inst in res.get("Instances", [])
                if inst.get("SpotInstanceRequestId")
            ]
            if sir_ids and hasattr(self.ec2, "cancel_spot_instance_requests"):
                self.ec2.cancel_spot_instance_requests(SpotInstanceRequestIds=sir_ids)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Spot request cancel skipped for %s: %s", instance_id, exc)
        resp = self.ec2.terminate_instances(InstanceIds=[instance_id])
        logger.info("Terminated ephemeral EC2 instance %s (reason=%s)", instance_id, reason)
        return {
            "instance_id": instance_id,
            "alarm_deleted": resolved_alarm,
            "reason": reason,
            "terminating_instances": resp.get("TerminatingInstances", []),
        }

    def describe_instance_state(self, instance_id: str) -> str | None:
        """Return live EC2 state name (`pending`, `running`, `shutting-down`, `terminated`, etc.) or None."""
        if not instance_id or instance_id == "i-dryrun":
            return None
        try:
            resp = self.ec2.describe_instances(InstanceIds=[instance_id])
            for res in resp.get("Reservations", []):
                for inst in res.get("Instances", []):
                    return str(inst.get("State", {}).get("Name", "")) or None
        except Exception as exc:  # noqa: BLE001
            logger.debug("describe_instances(%s) failed: %s", instance_id, exc)
        return None

    def list_ephemeral_instances(self) -> list[dict[str, Any]]:
        """List all active (`pending`/`running`) instances tagged `face-pipeline:ephemeral=true`."""
        resp = self.ec2.describe_instances(
            Filters=[
                {"Name": f"tag:{EPHEMERAL_TAG_KEY}", "Values": [EPHEMERAL_TAG_VALUE]},
                {"Name": "instance-state-name", "Values": ["pending", "running"]},
            ]
        )
        found: list[dict[str, Any]] = []
        for res in resp.get("Reservations", []):
            for inst in res.get("Instances", []):
                tags = {t["Key"]: t["Value"] for t in inst.get("Tags", [])}
                found.append(
                    {
                        "instance_id": str(inst["InstanceId"]),
                        "instance_type": str(inst.get("InstanceType", "")),
                        "state": str(inst.get("State", {}).get("Name", "")),
                        "availability_zone": str(
                            inst.get("Placement", {}).get("AvailabilityZone", "")
                        ),
                        "session_id": tags.get("face-pipeline:session"),
                        "project_id": tags.get("face-pipeline:project"),
                    }
                )
        return found

    def cleanup_orphans(
        self,
        *,
        exclude_instance_ids: set[str] | None = None,
    ) -> list[str]:
        """Terminate all lingering ephemeral GPU instances (and remove their CloudWatch alarms)."""
        excluded = exclude_instance_ids or set()
        terminated: list[str] = []
        for inst in self.list_ephemeral_instances():
            iid = inst["instance_id"]
            if iid in excluded:
                continue
            self.terminate_instance(iid, reason="orphan_cleanup")
            terminated.append(iid)
        return terminated
