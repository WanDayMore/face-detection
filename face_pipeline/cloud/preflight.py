"""AWS pre-flight verifier for credentials, G/VT vCPU quotas, SSM DLAMI resolution, AZ Spot quotes & S3."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

from face_pipeline.config import AWSConfig
from face_pipeline.storage.schemas import AWSPreflightReport, SpotTierQuote

from .aws_config import (
    GPU_INSTANCE_SPECS,
    QUOTA_CODE_ONDEMAND_G_VT,
    QUOTA_CODE_SPOT_G_VT,
    SSM_DLAMI_FALLBACK_ORDER,
    SSM_DLAMI_PATHS,
    quota_increase_cli_command,
    usd_to_php,
)

logger = logging.getLogger(__name__)


def resolve_latest_dlami(
    ssm_client: Any,
    os_preference: str = "al2023",
) -> tuple[str | None, str | None]:
    """Resolve the latest active, non-deprecated AWS Deep Learning Base AMI ID via SSM Parameter Store."""
    order = SSM_DLAMI_FALLBACK_ORDER.get(os_preference, ("al2023", "ubuntu22", "al2023_proprietary"))
    for key in order:
        ssm_path = SSM_DLAMI_PATHS[key]
        try:
            resp = ssm_client.get_parameter(Name=ssm_path)
            ami_id = str(resp.get("Parameter", {}).get("Value", "")).strip()
            if ami_id.startswith("ami-"):
                return ami_id, ssm_path
        except Exception as exc:  # noqa: BLE001 — fallback to next active DLAMI branch
            logger.debug("SSM DLAMI lookup failed for %s: %s", ssm_path, exc)
            continue
    return None, None


def query_gpu_vcpu_quotas(sq_client: Any) -> tuple[int, int]:
    """Return `(spot_g_vcpu_quota, ondemand_g_vcpu_quota)` from AWS Service Quotas."""
    def _read_quota(code: str) -> int:
        try:
            resp = sq_client.get_service_quota(ServiceCode="ec2", QuotaCode=code)
            val = resp.get("Quota", {}).get("Value")
            return max(0, int(float(val))) if val is not None else 0
        except Exception as exc:  # noqa: BLE001
            logger.debug("Service Quota query failed for %s: %s", code, exc)
            return 0

    return _read_quota(QUOTA_CODE_SPOT_G_VT), _read_quota(QUOTA_CODE_ONDEMAND_G_VT)


def query_az_spot_quotes(
    ec2_client: Any,
    instance_types: list[str],
    php_per_usd: float = 58.0,
    spot_vcpu_quota: int | None = None,
) -> list[SpotTierQuote]:
    """Query live AZ offerings and Spot price history across `instance_types` in the configured region."""
    known_types = [t for t in instance_types if t in GPU_INSTANCE_SPECS]
    if not known_types:
        return []

    az_by_type: dict[str, set[str]] = {t: set() for t in known_types}
    try:
        off_resp = ec2_client.describe_instance_type_offerings(
            LocationType="availability-zone",
            Filters=[{"Name": "instance-type", "Values": known_types}],
        )
        for item in off_resp.get("InstanceTypeOfferings", []):
            it = str(item.get("InstanceType", ""))
            az = str(item.get("Location", ""))
            if it in az_by_type and az:
                az_by_type[it].add(az)
    except Exception as exc:  # noqa: BLE001
        logger.debug("describe_instance_type_offerings failed: %s", exc)

    # Query recent Spot prices (last 3 hours) across all AZs for the requested types
    latest_spot: dict[tuple[str, str], tuple[datetime, float]] = {}
    try:
        start_time = datetime.now(timezone.utc) - timedelta(hours=3)
        hist_resp = ec2_client.describe_spot_price_history(
            InstanceTypes=known_types,
            ProductDescriptions=["Linux/UNIX"],
            StartTime=start_time,
        )
        for rec in hist_resp.get("SpotPriceHistory", []):
            it = str(rec.get("InstanceType", ""))
            az = str(rec.get("AvailabilityZone", ""))
            ts = rec.get("Timestamp")
            price = float(rec.get("SpotPrice", 0.0))
            if not it or not az or price <= 0.0:
                continue
            ts_dt = ts if isinstance(ts, datetime) else datetime.now(timezone.utc)
            prev = latest_spot.get((it, az))
            if prev is None or ts_dt >= prev[0]:
                latest_spot[(it, az)] = (ts_dt, price)
    except Exception as exc:  # noqa: BLE001
        logger.debug("describe_spot_price_history failed: %s", exc)

    quotes: list[SpotTierQuote] = []
    for it in known_types:
        spec = GPU_INSTANCE_SPECS[it]
        azs = sorted(az_by_type.get(it, set()))
        cheapest_az: str | None = None
        cheapest_usd: float | None = None

        candidate_azs = azs if azs else sorted({az for (t, az) in latest_spot if t == it})
        for az in candidate_azs:
            entry = latest_spot.get((it, az))
            if entry is not None:
                p_usd = entry[1]
                if cheapest_usd is None or p_usd < cheapest_usd:
                    cheapest_usd = p_usd
                    cheapest_az = az

        if cheapest_az is None and azs:
            cheapest_az = azs[0]

        eligible = True
        note = ""
        if spot_vcpu_quota is not None and spot_vcpu_quota < spec.vcpus:
            eligible = False
            note = f"Requires {spec.vcpus} Spot vCPUs (current quota: {spot_vcpu_quota})."
        elif not azs and cheapest_usd is None:
            note = "No active AZ offerings reported in this region."

        quotes.append(
            SpotTierQuote(
                instance_type=it,
                gpu_name=spec.gpu_name,
                vcpus=spec.vcpus,
                ram_gb=spec.ram_gb,
                vram_gb=spec.vram_gb,
                nvme_gb=spec.nvme_gb,
                available_azs=azs,
                cheapest_az=cheapest_az,
                spot_usd_hr=round(cheapest_usd, 4) if cheapest_usd is not None else None,
                spot_php_hr=usd_to_php(cheapest_usd, php_per_usd) if cheapest_usd is not None else None,
                ondemand_usd_hr=spec.ondemand_usd_hr,
                ondemand_php_hr=usd_to_php(spec.ondemand_usd_hr, php_per_usd),
                eligible_for_quota=eligible,
                notes=note,
            )
        )
    return quotes


def run_aws_preflight(
    cfg: AWSConfig,
    *,
    sts_client: Any | None = None,
    sq_client: Any | None = None,
    ec2_client: Any | None = None,
    ssm_client: Any | None = None,
    s3_client: Any | None = None,
) -> AWSPreflightReport:
    """Verify AWS credentials, G/VT quotas, active SSM DLAMI, AZ Spot quotes, S3 bucket, and Tailscale key."""
    import boto3

    report = AWSPreflightReport(region=cfg.region)
    sts = sts_client or boto3.client("sts", region_name=cfg.region)
    sq = sq_client or boto3.client("service-quotas", region_name=cfg.region)
    ec2 = ec2_client or boto3.client("ec2", region_name=cfg.region)
    ssm = ssm_client or boto3.client("ssm", region_name=cfg.region)
    s3 = s3_client or boto3.client("s3", region_name=cfg.region)

    # 1. Verify AWS credentials via STS
    try:
        ident = sts.get_caller_identity()
        report.account_id = str(ident.get("Account", "")) or None
        report.caller_arn = str(ident.get("Arn", "")) or None
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"AWS credentials check failed (STS): {exc}")
        return report

    # 2. Check G/VT vCPU Service Quotas
    spot_q, od_q = query_gpu_vcpu_quotas(sq)
    report.spot_g_vcpu_quota = spot_q
    report.ondemand_g_vcpu_quota = od_q
    active_q = spot_q if cfg.use_spot else max(spot_q, od_q)
    report.quota_ok = active_q >= 4
    if not report.quota_ok:
        report.quota_help_cmd = quota_increase_cli_command(cfg.region, desired_vcpus=8, spot=cfg.use_spot)
        report.errors.append(
            f"AWS G/VT {'Spot' if cfg.use_spot else 'On-Demand'} vCPU quota in {cfg.region} is {active_q} "
            f"(minimum 4 for g6.xlarge, 8 recommended for g6.2xlarge). Run: {report.quota_help_cmd}"
        )
    elif active_q < 8:
        report.quota_help_cmd = quota_increase_cli_command(cfg.region, desired_vcpus=8, spot=cfg.use_spot)
        report.warnings.append(
            f"G/VT Spot quota is {active_q} vCPUs; V4 will auto-step down to 4-vCPU tiers (e.g. g6.xlarge)."
        )

    # 3. Resolve latest active OSS Nvidia Driver DLAMI via SSM + verify Golden AMI if configured
    ami_id, ssm_path = resolve_latest_dlami(ssm, os_preference=cfg.ami_os_preference)
    report.resolved_base_ami_id = ami_id
    report.resolved_base_ami_ssm_path = ssm_path
    if cfg.golden_ami_id:
        try:
            imgs = ec2.describe_images(ImageIds=[cfg.golden_ami_id]).get("Images", [])
            report.golden_ami_ready = bool(imgs and imgs[0].get("State") == "available")
            if not report.golden_ami_ready:
                report.warnings.append(f"Configured Golden AMI '{cfg.golden_ami_id}' is not available in {cfg.region}.")
        except Exception as exc:  # noqa: BLE001
            report.warnings.append(f"Could not verify Golden AMI '{cfg.golden_ami_id}': {exc}")
    else:
        report.warnings.append("No Golden AMI configured yet; run `infra/aws/setup_aws_infra.py` for ~45s boot speed.")

    # 4. Live AZ offerings & Spot price quotes across the cascade
    quotes = query_az_spot_quotes(
        ec2,
        cfg.instance_cascade,
        php_per_usd=cfg.php_per_usd,
        spot_vcpu_quota=spot_q if cfg.use_spot else None,
    )
    report.tier_quotes = quotes
    for q in quotes:
        if q.eligible_for_quota and (q.available_azs or q.cheapest_az):
            report.recommended_tier = q.instance_type
            report.recommended_az = q.cheapest_az or (q.available_azs[0] if q.available_azs else None)
            break
    if report.recommended_tier is None:
        report.warnings.append(
            f"No eligible GPU Spot tier found in {cfg.region}. Consider fallback region: {', '.join(cfg.fallback_regions)}."
        )

    # 5. Verify S3 bucket reachability
    if cfg.s3_bucket:
        try:
            s3.head_bucket(Bucket=cfg.s3_bucket)
            report.s3_bucket_ready = True
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"S3 bucket '{cfg.s3_bucket}' is unreachable: {exc}")
    else:
        report.errors.append("S3 bucket is not configured (`AWSConfig.s3_bucket` is empty).")

    # 6. Check ephemeral Tailscale auth key environment variable
    ts_val = os.environ.get(cfg.tailscale_auth_key_env, "").strip()
    report.tailscale_key_configured = bool(ts_val)
    if not report.tailscale_key_configured:
        report.warnings.append(
            f"Environment variable '{cfg.tailscale_auth_key_env}' is not set; required for ephemeral Tailscale tunnel."
        )

    report.ok = (
        len(report.errors) == 0
        and report.quota_ok
        and report.s3_bucket_ready
        and (report.golden_ami_ready or report.resolved_base_ami_id is not None)
    )
    return report
