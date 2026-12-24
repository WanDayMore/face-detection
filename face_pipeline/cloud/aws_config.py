"""V4 AWS EC2 (`ap-northeast-2` Seoul) pricing tables, non-deprecated SSM DLAMI paths, and PHP cost utilities."""

from __future__ import annotations

from dataclasses import dataclass

from face_pipeline.config import AWSConfig


@dataclass(frozen=True)
class GPUInstanceSpec:
    instance_type: str
    gpu_name: str
    vcpus: int
    ram_gb: int
    vram_gb: int
    nvme_gb: int
    fallback_spot_usd_hr: float
    ondemand_usd_hr: float
    recommended_dfl_batch_256: int


@dataclass(frozen=True)
class AWSRegionProfile:
    region: str
    label: str
    est_ph_latency_ms: str
    notes: str


# Active, non-deprecated AWS Deep Learning Base AMI SSM public parameter paths.
# NOTE: Legacy "Deep Learning Base AMI with Single CUDA" was deprecated by AWS and is intentionally excluded.
SSM_DLAMI_PATHS: dict[str, str] = {
    "al2023": "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id",
    "ubuntu22": "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id",
    "al2023_proprietary": "/aws/service/deeplearning/ami/x86_64/base-proprietary-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id",
}

# Ordered fallback list when resolving an active DLAMI via SSM Parameter Store
SSM_DLAMI_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "al2023": ("al2023", "ubuntu22", "al2023_proprietary"),
    "ubuntu22": ("ubuntu22", "al2023", "al2023_proprietary"),
    "al2023_proprietary": ("al2023_proprietary", "al2023", "ubuntu22"),
}

# AWS Service Quotas codes for EC2 G and VT GPU instance families
QUOTA_CODE_SPOT_G_VT = "L-3819A6DF"       # All G and VT Spot Instance Requests (vCPUs)
QUOTA_CODE_ONDEMAND_G_VT = "L-DB2E81BA"   # Running On-Demand G and VT instances (vCPUs)

# Verified APAC regions accessible from the Philippines with G6 / G5 / G4dn support
APAC_REGIONS: dict[str, AWSRegionProfile] = {
    "ap-northeast-2": AWSRegionProfile(
        region="ap-northeast-2",
        label="Asia Pacific (Seoul)",
        est_ph_latency_ms="55-70 ms",
        notes="Primary default: strong g6/g4dn/g5 Spot capacity and competitive Seoul Spot rates.",
    ),
    "ap-northeast-1": AWSRegionProfile(
        region="ap-northeast-1",
        label="Asia Pacific (Tokyo)",
        est_ph_latency_ms="48-60 ms",
        notes="Fallback A: deepest APAC GPU Spot pool via direct Luzon-Japan submarine cables.",
    ),
    "ap-southeast-1": AWSRegionProfile(
        region="ap-southeast-1",
        label="Asia Pacific (Singapore)",
        est_ph_latency_ms="35-45 ms",
        notes="Fallback B: lowest latency from PH; g6/g5/g4dn available with tighter Spot contention.",
    ),
}

# Verified x86_64 GPU instance specs & baseline Seoul (ap-northeast-2) rates
GPU_INSTANCE_SPECS: dict[str, GPUInstanceSpec] = {
    "g6.2xlarge": GPUInstanceSpec(
        instance_type="g6.2xlarge",
        gpu_name="NVIDIA L4",
        vcpus=8,
        ram_gb=32,
        vram_gb=24,
        nvme_gb=450,
        fallback_spot_usd_hr=0.57,
        ondemand_usd_hr=1.202,
        recommended_dfl_batch_256=12,
    ),
    "g6.xlarge": GPUInstanceSpec(
        instance_type="g6.xlarge",
        gpu_name="NVIDIA L4",
        vcpus=4,
        ram_gb=16,
        vram_gb=24,
        nvme_gb=250,
        fallback_spot_usd_hr=0.47,
        ondemand_usd_hr=0.9896,
        recommended_dfl_batch_256=12,
    ),
    "g4dn.2xlarge": GPUInstanceSpec(
        instance_type="g4dn.2xlarge",
        gpu_name="NVIDIA T4",
        vcpus=8,
        ram_gb=32,
        vram_gb=16,
        nvme_gb=225,
        fallback_spot_usd_hr=0.325,
        ondemand_usd_hr=0.925,
        recommended_dfl_batch_256=8,
    ),
    "g4dn.xlarge": GPUInstanceSpec(
        instance_type="g4dn.xlarge",
        gpu_name="NVIDIA T4",
        vcpus=4,
        ram_gb=16,
        vram_gb=16,
        nvme_gb=125,
        fallback_spot_usd_hr=0.22,
        ondemand_usd_hr=0.654,
        recommended_dfl_batch_256=8,
    ),
    "g5.2xlarge": GPUInstanceSpec(
        instance_type="g5.2xlarge",
        gpu_name="NVIDIA A10G",
        vcpus=8,
        ram_gb=32,
        vram_gb=24,
        nvme_gb=450,
        fallback_spot_usd_hr=0.71,
        ondemand_usd_hr=1.490,
        recommended_dfl_batch_256=12,
    ),
    "g5.xlarge": GPUInstanceSpec(
        instance_type="g5.xlarge",
        gpu_name="NVIDIA A10G",
        vcpus=4,
        ram_gb=16,
        vram_gb=24,
        nvme_gb=250,
        fallback_spot_usd_hr=0.61,
        ondemand_usd_hr=1.237,
        recommended_dfl_batch_256=12,
    ),
}


def usd_to_php(usd: float, php_per_usd: float = 58.0) -> float:
    return round(float(usd) * float(php_per_usd), 2)


def estimate_session_cost(
    elapsed_sec: float,
    hourly_usd: float,
    php_per_usd: float = 58.0,
) -> tuple[float, float]:
    """Return `(cost_usd, cost_php)` for an elapsed EC2 session duration."""
    hours = max(0.0, float(elapsed_sec)) / 3600.0
    cost_usd = round(hours * max(0.0, float(hourly_usd)), 4)
    cost_php = round(cost_usd * float(php_per_usd), 2)
    return cost_usd, cost_php


def select_eligible_tiers(
    cascade: list[str],
    vcpu_quota: int,
    min_vram_gb: int = 16,
) -> list[GPUInstanceSpec]:
    """Filter an ordered GPU instance cascade by account vCPU quota and minimum VRAM."""
    eligible: list[GPUInstanceSpec] = []
    for itype in cascade:
        spec = GPU_INSTANCE_SPECS.get(itype)
        if spec is None:
            continue
        if spec.vram_gb < min_vram_gb:
            continue
        if vcpu_quota > 0 and spec.vcpus > vcpu_quota:
            continue
        eligible.append(spec)
    return eligible


def cloudwatch_terminate_arn(region: str) -> str:
    """Return the official CloudWatch EC2 auto-terminate alarm action ARN for `region`."""
    return f"arn:aws:automate:{region}:ec2:terminate"


def quota_increase_cli_command(region: str, desired_vcpus: int = 8, spot: bool = True) -> str:
    """Return a ready-to-run AWS CLI command to request a G/VT vCPU Service Quota increase."""
    code = QUOTA_CODE_SPOT_G_VT if spot else QUOTA_CODE_ONDEMAND_G_VT
    return (
        f"aws service-quotas request-service-quota-increase "
        f"--region {region} --service-code ec2 --quota-code {code} --desired-value {desired_vcpus}"
    )


def default_aws_config() -> AWSConfig:
    return AWSConfig()
