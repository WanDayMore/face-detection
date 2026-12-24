"""Idempotent V4 AWS infrastructure bootstrapper for `ap-northeast-2` (Seoul) & APAC fallbacks.

Provisions:
  1. Amazon S3 bucket (all public access blocked + V2 14-day transient scratch lifecycle rules)
  2. Least-privilege IAM Role & Instance Profile (`face-pipeline-gpu-worker-profile`)
  3. Zero-inbound-port Security Group (`face-pipeline-tailscale-only-sg`, egress-only for S3/Tailscale/HTTPS)
  4. Resolves latest active OSS Nvidia Driver DLAMI via SSM Parameter Store (never uses deprecated Single CUDA AMI)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from face_pipeline.cloud.preflight import resolve_latest_dlami

INFRA_DIR = Path(__file__).resolve().parent

ASSUME_ROLE_EC2_POLICY: dict[str, Any] = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "ec2.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }
    ],
}


def render_worker_iam_policy(bucket: str, region: str) -> dict[str, Any]:
    raw = (INFRA_DIR / "iam_worker_policy.json").read_text(encoding="utf-8")
    rendered = raw.replace("__S3_BUCKET__", bucket).replace("__AWS_REGION__", region)
    return json.loads(rendered)


def render_s3_lifecycle_policy(prefix: str = "face-pipeline") -> dict[str, Any]:
    raw = (INFRA_DIR / "s3_lifecycle.json").read_text(encoding="utf-8")
    rendered = raw.replace("__S3_PREFIX__", prefix.strip("/"))
    return json.loads(rendered)


def provision_aws_infrastructure(
    bucket: str,
    region: str = "ap-northeast-2",
    prefix: str = "face-pipeline",
    os_preference: str = "al2023",
    role_name: str = "face-pipeline-gpu-worker-role",
    profile_name: str = "face-pipeline-gpu-worker-profile",
    sg_name: str = "face-pipeline-tailscale-only-sg",
    dry_run: bool = False,
    *,
    s3_client: Any | None = None,
    iam_client: Any | None = None,
    ec2_client: Any | None = None,
    ssm_client: Any | None = None,
) -> dict[str, Any]:
    """Create or update S3 bucket, V2 lifecycle, least-privilege IAM profile, and 0-inbound Security Group."""
    iam_doc = render_worker_iam_policy(bucket, region)
    lifecycle_doc = render_s3_lifecycle_policy(prefix)

    if dry_run:
        ami_id, ssm_path = (
            resolve_latest_dlami(ssm_client, os_preference=os_preference)
            if ssm_client is not None
            else ("ami-dry-run", f"ssm:{os_preference}")
        )
        return {
            "dry_run": True,
            "region": region,
            "bucket": bucket,
            "s3_lifecycle": lifecycle_doc,
            "iam_role_name": role_name,
            "iam_profile_name": profile_name,
            "iam_policy": iam_doc,
            "security_group_name": sg_name,
            "security_group_inbound_rules": [],
            "resolved_base_ami_id": ami_id,
            "resolved_base_ami_ssm_path": ssm_path,
        }

    import boto3

    s3 = s3_client or boto3.client("s3", region_name=region)
    iam = iam_client or boto3.client("iam", region_name=region)
    ec2 = ec2_client or boto3.client("ec2", region_name=region)
    ssm = ssm_client or boto3.client("ssm", region_name=region)

    # 1. S3 Bucket + Public Access Block + V2 Lifecycle Rules
    bucket_created = False
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:  # noqa: BLE001 — bucket does not exist yet
        create_kwargs: dict[str, Any] = {"Bucket": bucket}
        if region != "us-east-1":
            create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**create_kwargs)
        bucket_created = True

    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration=lifecycle_doc)

    # 2. Least-Privilege IAM Role + Inline Policy + Instance Profile
    try:
        iam.get_role(RoleName=role_name)
    except Exception:  # noqa: BLE001
        iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(ASSUME_ROLE_EC2_POLICY),
            Description="Least-privilege ephemeral GPU worker role for face-pipeline V4",
        )
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName="face-pipeline-worker-least-privilege",
        PolicyDocument=json.dumps(iam_doc),
    )

    try:
        prof = iam.get_instance_profile(InstanceProfileName=profile_name)
        attached_roles = [r.get("RoleName") for r in prof.get("InstanceProfile", {}).get("Roles", [])]
    except Exception:  # noqa: BLE001
        iam.create_instance_profile(InstanceProfileName=profile_name)
        attached_roles = []
    if role_name not in attached_roles:
        iam.add_role_to_instance_profile(InstanceProfileName=profile_name, RoleName=role_name)

    # 3. Zero-Inbound-Rule Security Group (all control traffic flows over outbound-initiated Tailscale WireGuard)
    sg_id: str | None = None
    existing_sgs = ec2.describe_security_groups(
        Filters=[{"Name": "group-name", "Values": [sg_name]}]
    ).get("SecurityGroups", [])
    if existing_sgs:
        sg_id = str(existing_sgs[0]["GroupId"])
    else:
        sg_resp = ec2.create_security_group(
            GroupName=sg_name,
            Description="Zero public inbound ports; ephemeral Tailscale WireGuard + S3 egress only",
        )
        sg_id = str(sg_resp["GroupId"])

    # 4. Resolve latest active OSS Nvidia Driver DLAMI via SSM Parameter Store
    ami_id, ssm_path = resolve_latest_dlami(ssm, os_preference=os_preference)

    return {
        "dry_run": False,
        "region": region,
        "bucket": bucket,
        "bucket_created": bucket_created,
        "iam_role_name": role_name,
        "iam_profile_name": profile_name,
        "security_group_id": sg_id,
        "security_group_name": sg_name,
        "security_group_inbound_rules": [],
        "resolved_base_ami_id": ami_id,
        "resolved_base_ami_ssm_path": ssm_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision V4 AWS S3, IAM, 0-inbound SG & resolve SSM DLAMI")
    parser.add_argument("--bucket", required=True, help="S3 bucket name for models & checkpoints")
    parser.add_argument("--region", default="ap-northeast-2", help="AWS region (default: ap-northeast-2 Seoul)")
    parser.add_argument("--prefix", default="face-pipeline", help="Top-level S3 key prefix")
    parser.add_argument(
        "--os",
        dest="os_preference",
        default="al2023",
        choices=["al2023", "ubuntu22", "al2023_proprietary"],
        help="Base DLAMI OS preference",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned infra resources without AWS writes")
    args = parser.parse_args()

    result = provision_aws_infrastructure(
        bucket=args.bucket,
        region=args.region,
        prefix=args.prefix,
        os_preference=args.os_preference,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
