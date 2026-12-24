"""Phase 19.2 unit, smoke, and integration tests: IAM policy, S3 V2 lifecycle, Golden AMI script & setup_aws_infra."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

INFRA_AWS_DIR = Path(__file__).resolve().parent.parent / "infra" / "aws"
if str(INFRA_AWS_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_AWS_DIR))

from setup_aws_infra import (  # type: ignore[import-not-found]
    provision_aws_infrastructure,
    render_s3_lifecycle_policy,
    render_worker_iam_policy,
)


def test_iam_policy_s3_v2_lifecycle_and_golden_ami_script_integrity():
    # 1. Least-privilege IAM policy scoped to single S3 bucket + self-tagged EC2 termination only
    iam_doc = render_worker_iam_policy(bucket="my-fp-seoul", region="ap-northeast-2")
    assert iam_doc["Version"] == "2012-10-17"
    sids = {st["Sid"]: st for st in iam_doc["Statement"]}
    assert sids["S3WorkspaceBucketList"]["Resource"] == "arn:aws:s3:::my-fp-seoul"
    assert sids["S3WorkspaceObjectsRW"]["Resource"] == "arn:aws:s3:::my-fp-seoul/*"
    term_stmt = sids["EC2SelfTerminateEphemeralOnly"]
    assert term_stmt["Action"] == ["ec2:TerminateInstances"]
    assert term_stmt["Condition"]["StringEquals"]["aws:ResourceTag/face-pipeline:ephemeral"] == "true"
    assert "ap-northeast-2" in term_stmt["Resource"]

    # 2. S3 V2 Lifecycle policy uses `Filter` (not deprecated V1 root `Prefix`) and retains models_cache
    lc_doc = render_s3_lifecycle_policy(prefix="face-pipeline")
    assert "Rules" in lc_doc and len(lc_doc["Rules"]) >= 4
    for rule in lc_doc["Rules"]:
        assert "Filter" in rule and "Prefix" not in rule
        assert rule["Status"] == "Enabled"
        assert "models_cache" not in rule["Filter"].get("Prefix", "")

    # 3. Golden AMI builder script checks: NVENC ffmpeg, Ubuntu 22.04 fallback, onnx==1.16.2, zero deprecated Single CUDA
    sh_text = (INFRA_AWS_DIR / "build_golden_ami.sh").read_text(encoding="utf-8")
    assert "h264_nvenc" in sh_text
    assert "ubuntu22" in sh_text
    assert "onnx==1.16.2" in sh_text
    assert "tensorflow[and-cuda]==2.15.1" in sh_text
    assert "mount-nvme-scratch.sh" in sh_text
    assert "tailscale" in sh_text
    assert "base-with-single-cuda" not in sh_text.lower()


def test_setup_aws_infra_dry_run_and_idempotent_mocked_provisioning():
    class _FakeSSM:
        def get_parameter(self, Name: str) -> dict[str, Any]:
            assert "base-oss-nvidia-driver-gpu-amazon-linux-2023" in Name
            return {"Parameter": {"Value": "ami-0abc123seoul"}}

    # 1. Dry-run smoke test
    dry = provision_aws_infrastructure(
        bucket="fp-seoul-budget",
        region="ap-northeast-2",
        dry_run=True,
        ssm_client=_FakeSSM(),
    )
    assert dry["dry_run"] is True
    assert dry["security_group_inbound_rules"] == []
    assert dry["resolved_base_ami_id"] == "ami-0abc123seoul"

    # 2. Full idempotent provisioning against mocked S3, IAM, EC2 & SSM clients
    class _FakeS3:
        def __init__(self) -> None:
            self.buckets: set[str] = set()
            self.public_blocked: set[str] = set()
            self.lifecycles: dict[str, dict[str, Any]] = {}

        def head_bucket(self, Bucket: str) -> None:
            if Bucket not in self.buckets:
                raise RuntimeError("404")

        def create_bucket(self, Bucket: str, **kwargs: Any) -> None:
            assert kwargs["CreateBucketConfiguration"]["LocationConstraint"] == "ap-northeast-2"
            self.buckets.add(Bucket)

        def put_public_access_block(self, Bucket: str, PublicAccessBlockConfiguration: dict[str, Any]) -> None:
            assert PublicAccessBlockConfiguration["BlockPublicAcls"] is True
            self.public_blocked.add(Bucket)

        def put_bucket_lifecycle_configuration(self, Bucket: str, LifecycleConfiguration: dict[str, Any]) -> None:
            self.lifecycles[Bucket] = LifecycleConfiguration

    class _FakeIAM:
        def __init__(self) -> None:
            self.roles: dict[str, dict[str, Any]] = {}
            self.profiles: dict[str, list[str]] = {}

        def get_role(self, RoleName: str) -> dict[str, Any]:
            if RoleName not in self.roles:
                raise RuntimeError("NoSuchEntity")
            return {"Role": {"RoleName": RoleName}}

        def create_role(self, RoleName: str, AssumeRolePolicyDocument: str, **kwargs: Any) -> None:
            _ = kwargs
            self.roles[RoleName] = {"assume": json.loads(AssumeRolePolicyDocument)}

        def put_role_policy(self, RoleName: str, PolicyName: str, PolicyDocument: str) -> None:
            self.roles[RoleName][PolicyName] = json.loads(PolicyDocument)

        def get_instance_profile(self, InstanceProfileName: str) -> dict[str, Any]:
            if InstanceProfileName not in self.profiles:
                raise RuntimeError("NoSuchEntity")
            return {"InstanceProfile": {"Roles": [{"RoleName": r} for r in self.profiles[InstanceProfileName]]}}

        def create_instance_profile(self, InstanceProfileName: str) -> None:
            self.profiles[InstanceProfileName] = []

        def add_role_to_instance_profile(self, InstanceProfileName: str, RoleName: str) -> None:
            self.profiles[InstanceProfileName].append(RoleName)

    class _FakeEC2:
        def __init__(self) -> None:
            self.sgs: dict[str, str] = {}

        def describe_security_groups(self, Filters: list[dict[str, Any]]) -> dict[str, Any]:
            name = Filters[0]["Values"][0]
            if name in self.sgs:
                return {"SecurityGroups": [{"GroupId": self.sgs[name], "GroupName": name}]}
            return {"SecurityGroups": []}

        def create_security_group(self, GroupName: str, Description: str) -> dict[str, str]:
            _ = Description
            gid = f"sg-{len(self.sgs) + 1:06d}"
            self.sgs[GroupName] = gid
            return {"GroupId": gid}

    s3 = _FakeS3()
    iam = _FakeIAM()
    ec2 = _FakeEC2()
    ssm = _FakeSSM()

    res1 = provision_aws_infrastructure(
        bucket="fp-seoul-budget",
        region="ap-northeast-2",
        s3_client=s3,
        iam_client=iam,
        ec2_client=ec2,
        ssm_client=ssm,
    )
    assert res1["bucket_created"] is True
    assert res1["security_group_id"] == "sg-000001"
    assert res1["security_group_inbound_rules"] == []
    assert "fp-seoul-budget" in s3.public_blocked
    assert "fp-seoul-budget" in s3.lifecycles

    # Second call is 100% idempotent (reuses bucket, role, profile, and 0-inbound SG)
    res2 = provision_aws_infrastructure(
        bucket="fp-seoul-budget",
        region="ap-northeast-2",
        s3_client=s3,
        iam_client=iam,
        ec2_client=ec2,
        ssm_client=ssm,
    )
    assert res2["bucket_created"] is False
    assert res2["security_group_id"] == "sg-000001"
    assert iam.profiles["face-pipeline-gpu-worker-profile"] == ["face-pipeline-gpu-worker-role"]
