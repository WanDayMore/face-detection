"""Phase 19.1 unit, smoke, and integration tests: AWSConfig, pre-flight quota/AZ checker & S3WorkspaceSyncer."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from face_pipeline.cloud import (
    APAC_REGIONS,
    GPU_INSTANCE_SPECS,
    QUOTA_CODE_ONDEMAND_G_VT,
    QUOTA_CODE_SPOT_G_VT,
    SSM_DLAMI_PATHS,
    AsyncS3CheckpointSyncer,
    S3WorkspaceSyncer,
    cloudwatch_terminate_arn,
    estimate_session_cost,
    resolve_latest_dlami,
    run_aws_preflight,
    select_eligible_tiers,
    usd_to_php,
)
from face_pipeline.config import AWSConfig
from face_pipeline.storage.schemas import VideoMetadata
from face_pipeline.storage.workspace import WorkspaceManager


class _FakeS3Client:
    """In-memory S3 mock supporting head_bucket, list_objects_v2, upload_file & download_file."""

    def __init__(self, buckets: set[str] | None = None) -> None:
        self.buckets: set[str] = set(buckets or {"fp-seoul-test"})
        self.objects: dict[tuple[str, str], bytes] = {}
        self.upload_calls: int = 0
        self.download_calls: int = 0

    def head_bucket(self, Bucket: str) -> dict[str, Any]:
        if Bucket not in self.buckets:
            raise RuntimeError(f"404 Not Found: {Bucket}")
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.upload_calls += 1
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.download_calls += 1
        data = self.objects[(bucket, key)]
        Path(filename).write_bytes(data)

    def list_objects_v2(self, Bucket: str, Prefix: str = "", **kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        contents = []
        for (b, k), data in sorted(self.objects.items()):
            if b == Bucket and k.startswith(Prefix):
                etag = hashlib.md5(data).hexdigest()
                contents.append({"Key": k, "Size": len(data), "ETag": f'"{etag}"'})
        return {"Contents": contents, "IsTruncated": False}


def test_aws_config_defaults_php_cost_math_and_quota_tier_selection():
    cfg = AWSConfig()
    assert cfg.region == "ap-northeast-2"
    assert cfg.fallback_regions == ["ap-northeast-1", "ap-southeast-1"]
    assert cfg.instance_cascade == ["g6.2xlarge", "g5.2xlarge", "g6.xlarge", "g4dn.2xlarge"]
    assert cfg.preferred_instance_type == "g6.2xlarge"
    assert cfg.require_fallback_confirmation is True
    assert cfg.use_spot is True
    assert cfg.allow_ondemand_fallback is False
    assert cfg.idle_terminate_sec == 120
    assert set(APAC_REGIONS.keys()) == {"ap-northeast-2", "ap-northeast-1", "ap-southeast-1"}
    assert "g6.2xlarge" in GPU_INSTANCE_SPECS and GPU_INSTANCE_SPECS["g6.2xlarge"].nvme_gb == 450

    # Zero deprecated "Single CUDA" SSM paths
    for path in SSM_DLAMI_PATHS.values():
        assert "single-cuda" not in path.lower()

    assert usd_to_php(0.57, 58.0) == 33.06
    c_usd, c_php = estimate_session_cost(elapsed_sec=1800, hourly_usd=0.58, php_per_usd=58.0)
    assert c_usd == 0.29
    assert c_php == 16.82
    assert cloudwatch_terminate_arn("ap-northeast-2") == "arn:aws:automate:ap-northeast-2:ec2:terminate"

    # Quota=4 filters out 8-vCPU tiers and auto-selects 4-vCPU g6.xlarge
    tiers_4 = select_eligible_tiers(cfg.instance_cascade, vcpu_quota=4, min_vram_gb=16)
    assert [t.instance_type for t in tiers_4] == ["g6.xlarge"]
    # Quota=8 + min_vram_gb=24 filters out 16GB T4 g4dn.2xlarge (8-vCPU tiers prioritized ahead of 4-vCPU g6.xlarge)
    tiers_24 = select_eligible_tiers(cfg.instance_cascade, vcpu_quota=8, min_vram_gb=24)
    assert [t.instance_type for t in tiers_24] == ["g6.2xlarge", "g5.2xlarge", "g6.xlarge"]


def test_aws_preflight_quotas_ssm_fallback_and_cheapest_az_selection(monkeypatch):
    class _FakeSTS:
        def get_caller_identity(self) -> dict[str, str]:
            return {"Account": "123456789012", "Arn": "arn:aws:iam::123456789012:user/dev"}

    class _FakeSQ:
        def __init__(self, spot_vcpus: int, od_vcpus: int) -> None:
            self.spot = spot_vcpus
            self.od = od_vcpus

        def get_service_quota(self, ServiceCode: str, QuotaCode: str) -> dict[str, Any]:
            _ = ServiceCode
            if QuotaCode == QUOTA_CODE_SPOT_G_VT:
                return {"Quota": {"Value": float(self.spot)}}
            if QuotaCode == QUOTA_CODE_ONDEMAND_G_VT:
                return {"Quota": {"Value": float(self.od)}}
            return {"Quota": {"Value": 0.0}}

    class _FakeSSM:
        def __init__(self, fail_al2023: bool = False) -> None:
            self.fail_al2023 = fail_al2023

        def get_parameter(self, Name: str) -> dict[str, Any]:
            if self.fail_al2023 and "amazon-linux-2023" in Name:
                raise RuntimeError("ParameterNotFound")
            if "ubuntu-22.04" in Name:
                return {"Parameter": {"Value": "ami-ubuntu22oss"}}
            return {"Parameter": {"Value": "ami-al2023oss"}}

    class _FakeEC2:
        def describe_images(self, ImageIds: list[str]) -> dict[str, Any]:
            return {"Images": [{"ImageId": ImageIds[0], "State": "available"}]}

        def describe_instance_type_offerings(self, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            return {
                "InstanceTypeOfferings": [
                    {"InstanceType": "g6.2xlarge", "Location": "ap-northeast-2a"},
                    {"InstanceType": "g6.2xlarge", "Location": "ap-northeast-2c"},
                    {"InstanceType": "g6.xlarge", "Location": "ap-northeast-2a"},
                    {"InstanceType": "g4dn.2xlarge", "Location": "ap-northeast-2b"},
                ]
            }

        def describe_spot_price_history(self, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            now = datetime.now(timezone.utc)
            return {
                "SpotPriceHistory": [
                    {"InstanceType": "g6.2xlarge", "AvailabilityZone": "ap-northeast-2a", "SpotPrice": "0.59", "Timestamp": now},
                    {"InstanceType": "g6.2xlarge", "AvailabilityZone": "ap-northeast-2c", "SpotPrice": "0.55", "Timestamp": now},
                    {"InstanceType": "g6.xlarge", "AvailabilityZone": "ap-northeast-2a", "SpotPrice": "0.46", "Timestamp": now},
                    {"InstanceType": "g4dn.2xlarge", "AvailabilityZone": "ap-northeast-2b", "SpotPrice": "0.32", "Timestamp": now},
                ]
            }

    monkeypatch.setenv("TAILSCALE_AUTH_KEY", "tskey-auth-ephemeral-test")
    s3 = _FakeS3Client({"fp-seoul-test"})
    cfg = AWSConfig(
        enabled=True,
        region="ap-northeast-2",
        s3_bucket="fp-seoul-test",
        golden_ami_id="ami-golden123",
    )

    # 1. Full happy path (8 Spot vCPUs -> picks cheapest AZ ap-northeast-2c for g6.2xlarge)
    rep = run_aws_preflight(
        cfg,
        sts_client=_FakeSTS(),
        sq_client=_FakeSQ(8, 8),
        ec2_client=_FakeEC2(),
        ssm_client=_FakeSSM(fail_al2023=False),
        s3_client=s3,
    )
    assert rep.ok is True
    assert rep.account_id == "123456789012"
    assert rep.resolved_base_ami_id == "ami-al2023oss"
    assert rep.golden_ami_ready is True
    assert rep.tailscale_key_configured is True
    assert rep.recommended_tier == "g6.2xlarge"
    assert rep.recommended_az == "ap-northeast-2c"
    assert rep.tier_quotes[0].spot_usd_hr == 0.55
    assert rep.tier_quotes[0].spot_php_hr == usd_to_php(0.55, 58.0)

    # 2. SSM AL2023 unavailable -> cleanly falls back to Ubuntu 22.04 OSS Nvidia Driver DLAMI
    fb_ami, fb_path = resolve_latest_dlami(_FakeSSM(fail_al2023=True), os_preference="al2023")
    assert fb_ami == "ami-ubuntu22oss"
    assert fb_path is not None and "ubuntu-22.04" in fb_path

    # 3. 4-vCPU Spot quota auto-steps down to g6.xlarge
    rep_4 = run_aws_preflight(
        cfg,
        sts_client=_FakeSTS(),
        sq_client=_FakeSQ(4, 0),
        ec2_client=_FakeEC2(),
        ssm_client=_FakeSSM(),
        s3_client=s3,
    )
    assert rep_4.ok is True
    assert rep_4.recommended_tier == "g6.xlarge"
    by_type = {q.instance_type: q for q in rep_4.tier_quotes}
    assert by_type["g6.2xlarge"].eligible_for_quota is False
    assert by_type["g5.2xlarge"].eligible_for_quota is False
    assert by_type["g6.xlarge"].eligible_for_quota is True

    # 4. 0-vCPU new account fails cleanly with actionable AWS CLI quota request command
    rep_0 = run_aws_preflight(
        cfg,
        sts_client=_FakeSTS(),
        sq_client=_FakeSQ(0, 0),
        ec2_client=_FakeEC2(),
        ssm_client=_FakeSSM(),
        s3_client=s3,
    )
    assert rep_0.ok is False
    assert rep_0.quota_ok is False
    assert QUOTA_CODE_SPOT_G_VT in rep_0.quota_help_cmd


def test_s3_workspace_syncer_prestage_etag_skip_and_lightweight_pull(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "local_ws")
    meta = VideoMetadata(
        filename="clip.mp4",
        relative_path="source/clip.mp4",
        width=640,
        height=360,
        fps=30.0,
        frame_count=90,
        duration_sec=3.0,
    )
    proj = ws.create_project("SeoulSyncTest", meta)
    pid = proj.project_id
    (ws.source_dir(pid) / "clip.mp4").write_bytes(b"FAKE_MP4_STREAM_PAYLOAD")
    ds_dir = ws.source_dataset_dir(pid, "src_01")
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "ref_01.jpg").write_bytes(b"FAKE_JPEG_DATA")
    (ws.stage1_chunks_dir(pid) / "chunk_0000.jsonl").write_text('{"frame_idx":0}\n', encoding="utf-8")

    fake_s3 = _FakeS3Client({"fp-seoul-test"})
    syncer = S3WorkspaceSyncer(bucket="fp-seoul-test", prefix="face-pipeline", region="ap-northeast-2", s3_client=fake_s3)

    # 1. Pre-Stage-Before-Boot uploads project files once
    st1 = syncer.prestage_project_for_aws(ws, pid, source_dataset_id="src_01")
    assert st1.uploaded == 5  # project.json, track_edits.json, clip.mp4, ref_01.jpg, chunk_0000.jsonl
    assert st1.skipped == 0

    # 2. Second Pre-Stage skips 100% of unchanged files via ETag/MD5 check
    uploads_before = fake_s3.upload_calls
    st2 = syncer.prestage_project_for_aws(ws, pid, source_dataset_id="src_01")
    assert st2.uploaded == 0
    assert st2.skipped == 5
    assert fake_s3.upload_calls == uploads_before

    # 3. Simulate EC2 pushing lightweight outputs + heavy multi-GB DFL `.npy` checkpoints via AsyncS3CheckpointSyncer
    ec2_scratch = tmp_path / "ec2_nvme"
    run_id = "run_seoul_01"
    (ec2_scratch / "model_ckpt").mkdir(parents=True)
    (ec2_scratch / "model_ckpt" / "256RTMLiaeUDT_SAEHD_decoder.npy").write_bytes(b"HEAVY_200MB_NPY")
    (ec2_scratch / "model_ckpt" / "256RTMLiaeUDT_SAEHD_data.dat").write_bytes(b"HEAVY_135MB_DAT")
    (ec2_scratch / "model.dfm").write_bytes(b"COMPACT_DFM_ONNX")
    (ec2_scratch / "step_001000.png").write_bytes(b"PNG_PREVIEW")
    (ec2_scratch / "observations.json").write_text('{"version":1}', encoding="utf-8")
    (ec2_scratch / "output_swapped.mp4").write_bytes(b"FINAL_SWAPPED_MP4")

    async_sync = AsyncS3CheckpointSyncer(syncer)
    async_sync.enqueue_dir(ec2_scratch / "model_ckpt", f"projects/{pid}/training_runs/{run_id}/dfl_workspace/model")
    async_sync.enqueue_file(ec2_scratch / "model.dfm", f"projects/{pid}/training_runs/{run_id}/model.dfm")
    async_sync.enqueue_file(ec2_scratch / "step_001000.png", f"projects/{pid}/training_runs/{run_id}/previews/step_001000.png")
    async_sync.enqueue_file(ec2_scratch / "observations.json", f"projects/{pid}/stage1/observations.json")
    async_sync.enqueue_file(ec2_scratch / "output_swapped.mp4", f"projects/{pid}/stage2/output_swapped.mp4")
    async_sync.flush()
    async_sync.close()

    # 4. pull_lightweight_results downloads compact outputs & skips heavy `.npy`/`.dat` checkpoints (saves $0.126/GB egress!)
    pull_stats = syncer.pull_lightweight_results(ws, pid, training_run_id=run_id)
    assert pull_stats.downloaded >= 4
    assert (ws.training_run_dir(pid, run_id) / "model.dfm").read_bytes() == b"COMPACT_DFM_ONNX"
    assert (ws.training_run_dir(pid, run_id) / "previews" / "step_001000.png").read_bytes() == b"PNG_PREVIEW"
    assert (ws.stage1_dir(pid) / "observations.json").is_file()
    assert (ws.stage2_dir(pid) / "output_swapped.mp4").read_bytes() == b"FINAL_SWAPPED_MP4"
    # Heavy raw DFL checkpoints MUST NOT be downloaded to the local PC
    assert not (ws.training_run_dir(pid, run_id) / "dfl_workspace").exists()
