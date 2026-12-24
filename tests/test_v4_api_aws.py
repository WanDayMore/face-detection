"""Phase 23.1 Unit, Smoke & Integration Tests: /api/aws/* Control Plane Routes & Legacy Colab Alias."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from face_pipeline.cloud.ec2_manager import EC2ComputeManager
from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.config import AWSConfig
from face_pipeline.storage.schemas import (
    AWSPreflightReport,
    JobSpec,
    JobTarget,
    JobType,
    SpotTierQuote,
    VideoMetadata,
)
from server.app import create_app


class _MockS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        contents = []
        for (b, k), data in sorted(self.objects.items()):
            if b == Bucket and k.startswith(Prefix):
                etag = hashlib.md5(data).hexdigest()
                contents.append({"Key": k, "Size": len(data), "ETag": f'"{etag}"'})
        return {"Contents": contents, "IsTruncated": False}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])


class _MockEC2:
    def __init__(self) -> None:
        self.launched: list[dict[str, Any]] = []
        self.terminated: list[str] = []

    def describe_security_groups(self, **kwargs: Any) -> dict[str, Any]:
        return {"SecurityGroups": [{"GroupId": kwargs["GroupIds"][0], "IpPermissions": []}]}

    def describe_instance_type_offerings(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "InstanceTypeOfferings": [
                {"InstanceType": "g6.2xlarge", "Location": "ap-northeast-2a"},
            ]
        }

    def describe_spot_price_history(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "SpotPriceHistory": [
                {
                    "InstanceType": "g6.2xlarge",
                    "AvailabilityZone": "ap-northeast-2a",
                    "SpotPrice": "0.5700",
                }
            ]
        }

    def run_instances(self, **kwargs: Any) -> dict[str, Any]:
        self.launched.append(kwargs)
        return {
            "Instances": [
                {
                    "InstanceId": "i-0api23001",
                    "InstanceType": kwargs["InstanceType"],
                    "Placement": {"AvailabilityZone": "ap-northeast-2a"},
                }
            ]
        }

    def terminate_instances(self, **kwargs: Any) -> dict[str, Any]:
        ids = list(kwargs.get("InstanceIds", []))
        self.terminated.extend(ids)
        return {"TerminatingInstances": [{"InstanceId": iid} for iid in ids]}

    def describe_instances(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "Reservations": [
                {
                    "Instances": [
                        {
                            "InstanceId": "i-0orphan99",
                            "InstanceType": "g6.xlarge",
                            "State": {"Name": "running"},
                            "Placement": {"AvailabilityZone": "ap-northeast-2c"},
                            "Tags": [{"Key": "face-pipeline:ephemeral", "Value": "true"}],
                        }
                    ]
                }
            ]
        }


class _MockCW:
    def __init__(self) -> None:
        self.alarms: list[str] = []
        self.deleted: list[str] = []

    def put_metric_alarm(self, **kwargs: Any) -> dict[str, Any]:
        self.alarms.append(kwargs["AlarmName"])
        return {}

    def delete_alarms(self, **kwargs: Any) -> dict[str, Any]:
        self.deleted.extend(kwargs.get("AlarmNames", []))
        return {}


class _MockSSM:
    def get_parameter(self, **kwargs: Any) -> dict[str, Any]:
        return {"Parameter": {"Value": "ami-0seoul23"}}


class _MockTailscaleClient:
    def __init__(self) -> None:
        self._peer_ip = "100.77.88.99"
        self.cancelled = False

    def get_telemetry(self) -> dict[str, Any]:
        return {
            "status": "running",
            "gpu_util_pct": 93.5,
            "vram_used_mb": 17800,
            "vram_total_mb": 23034,
            "gpu_temp_c": 64,
            "gpu_power_w": 68.0,
            "active_job_id": "job_demo",
        }

    def iter_log_lines(self, *, tail: int = 50, once: bool = False) -> Any:
        yield "Step 1000 | loss=0.142"
        yield "Step 2000 | loss=0.098"

    def request_cancel(self) -> dict[str, Any]:
        self.cancelled = True
        return {"ok": True, "action": "cancel"}


# ---------------------------------------------------------------------------
# Unit + Smoke Tests
# ---------------------------------------------------------------------------


def test_legacy_colab_job_target_alias_and_app_smoke_endpoints(tmp_path: Path) -> None:
    # Legacy "colab" JSON deserializes transparently as JobTarget.AWS ("aws")
    legacy_job = JobSpec.model_validate(
        {
            "job_id": "job_legacy_1",
            "project_id": "proj_1",
            "job_type": "stage1_track",
            "target": "colab",
        }
    )
    assert legacy_job.target == JobTarget.AWS
    assert legacy_job.target.value == "aws"
    assert JobTarget.COLAB is JobTarget.AWS

    app = create_app(tmp_path / "ws")
    client = TestClient(app)

    r_cfg = client.get("/api/aws/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["config"]["region"] == "ap-northeast-2"

    r_status = client.get("/api/aws/status")
    assert r_status.status_code == 200
    assert r_status.json()["status"] == "stopped"

    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    ws_data = r_ws.json()
    assert "aws_online" in ws_data
    assert "aws_session" in ws_data

    # HTTP 400 validation when launching without S3 bucket configured
    r_bad_launch = client.post("/api/aws/launch", json={})
    assert r_bad_launch.status_code == 400
    assert "S3 bucket" in r_bad_launch.json()["detail"]


# ---------------------------------------------------------------------------
# Integration Test: Full V4 AWS API Flow (Config -> Preflight -> Auto-Stage & Launch -> Telemetry -> Logs -> Kill -> Orphans)
# ---------------------------------------------------------------------------


def test_full_aws_control_plane_api_integration_flow(tmp_path: Path) -> None:
    s3_mock = _MockS3()
    ec2_mock = _MockEC2()
    cw_mock = _MockCW()
    ssm_mock = _MockSSM()
    ts_mock = _MockTailscaleClient()

    def _preflight_stub(cfg: AWSConfig) -> AWSPreflightReport:
        return AWSPreflightReport(
            ok=True,
            region=cfg.region,
            account_id="123456789012",
            spot_g_vcpu_quota=8,
            ondemand_g_vcpu_quota=0,
            quota_ok=True,
            resolved_base_ami_id="ami-0seoul23",
            s3_bucket_ready=True,
            tailscale_key_configured=True,
            recommended_tier="g6.2xlarge",
            recommended_az="ap-northeast-2a",
            tier_quotes=[
                SpotTierQuote(
                    instance_type="g6.2xlarge",
                    gpu_name="NVIDIA L4",
                    vcpus=8,
                    ram_gb=32,
                    vram_gb=24,
                    nvme_gb=450,
                    available_azs=["ap-northeast-2a"],
                    cheapest_az="ap-northeast-2a",
                    spot_usd_hr=0.57,
                    spot_php_hr=33.06,
                    ondemand_usd_hr=1.202,
                    ondemand_php_hr=69.72,
                )
            ],
        )

    app = create_app(
        tmp_path / "ws_int",
        ec2_manager_factory=lambda cfg: EC2ComputeManager(
            cfg, ec2_client=ec2_mock, cw_client=cw_mock, ssm_client=ssm_mock
        ),
        s3_syncer_factory=lambda cfg: S3WorkspaceSyncer(
            bucket=cfg.s3_bucket, prefix=cfg.s3_prefix, region=cfg.region, s3_client=s3_mock
        ),
        tailscale_client_factory=lambda sess, cfg: ts_mock,  # type: ignore[return-value]
        preflight_fn=_preflight_stub,
    )
    client = TestClient(app)

    # Create a project in workspace so POST /api/jobs can pre-stage it
    ws = app.state.pipeline.ws
    proj = ws.create_project(
        "seoul_demo",
        VideoMetadata(
            filename="clip.mp4",
            relative_path="source/clip.mp4",
            width=640,
            height=360,
            fps=30.0,
            frame_count=90,
            duration_sec=3.0,
        ),
    )
    (ws.source_dir(proj.project_id) / "clip.mp4").write_bytes(b"mp4-bytes")

    # 1. PUT /api/aws/config (enable AWS + auto_launch_ec2)
    cfg_payload = AWSConfig(
        enabled=True,
        region="ap-northeast-2",
        s3_bucket="fp-seoul-api",
        max_session_budget_php=180.0,
        auto_launch_ec2=True,
    ).model_dump()
    r_put = client.put("/api/aws/config", json=cfg_payload)
    assert r_put.status_code == 200
    assert r_put.json()["config"]["s3_bucket"] == "fp-seoul-api"

    # 2. GET /api/aws/preflight
    r_pre = client.get("/api/aws/preflight")
    assert r_pre.status_code == 200
    assert r_pre.json()["ok"] is True
    assert r_pre.json()["recommended_tier"] == "g6.2xlarge"

    # 3. POST /api/jobs with target="aws" -> auto Pre-Stage-to-S3 + EC2 Spot launch!
    r_job = client.post(
        "/api/jobs",
        json={
            "project_id": proj.project_id,
            "job_type": JobType.STAGE1_TRACK.value,
            "target": "aws",
        },
    )
    assert r_job.status_code == 201
    assert r_job.json()["target"] == "aws"
    assert len(ec2_mock.launched) == 1
    # Verify source video was pre-staged to S3
    assert ("fp-seoul-api", f"face-pipeline/projects/{proj.project_id}/source/clip.mp4") in s3_mock.objects

    # 4. GET /api/aws/status -> live GPU telemetry merged over Tailscale
    r_stat = client.get("/api/aws/status")
    assert r_stat.status_code == 200
    stat = r_stat.json()
    assert stat["status"] == "running"
    assert stat["instance_id"] == "i-0api23001"
    assert stat["gpu_util_pct"] == 93.5
    assert stat["tailscale_ip"] == "100.77.88.99"

    # 5. GET /api/aws/logs/stream?once=1 -> SSE proxy
    r_logs = client.get("/api/aws/logs/stream?once=1")
    assert r_logs.status_code == 200
    lines = [
        json.loads(ln[6:])["line"]
        for ln in r_logs.text.splitlines()
        if ln.startswith("data: ")
    ]
    assert lines == ["Step 1000 | loss=0.142", "Step 2000 | loss=0.098"]

    # 6. POST /api/aws/cancel-and-terminate
    r_kill = client.post("/api/aws/cancel-and-terminate")
    assert r_kill.status_code == 200
    assert r_kill.json()["cancel_sent"] is True
    assert ts_mock.cancelled is True
    assert "i-0api23001" in ec2_mock.terminated
    assert r_kill.json()["session"]["status"] == "terminated"

    # 7. POST /api/aws/cleanup-orphans
    r_orph = client.post("/api/aws/cleanup-orphans")
    assert r_orph.status_code == 200
    assert r_orph.json()["terminated_instance_ids"] == ["i-0orphan99"]


def test_v41_api_fallback_409_and_download_artifacts(tmp_path: Path) -> None:
    s3_mock = _MockS3()

    class _CapacityFailEC2(_MockEC2):
        def run_instances(self, **kwargs: Any) -> dict[str, Any]:
            market = kwargs.get("InstanceMarketOptions", {}).get("MarketType", "on_demand")
            if kwargs["InstanceType"] == "g6.2xlarge" and market == "spot":
                err = RuntimeError("InsufficientInstanceCapacity")
                err.response = {"Error": {"Code": "InsufficientInstanceCapacity"}}  # type: ignore[attr-defined]
                raise err
            return super().run_instances(**kwargs)

    ec2_mock = _CapacityFailEC2()
    app = create_app(
        tmp_path / "ws_v41",
        ec2_manager_factory=lambda cfg: EC2ComputeManager(
            cfg, ec2_client=ec2_mock, cw_client=_MockCW(), ssm_client=_MockSSM()
        ),
        s3_syncer_factory=lambda cfg: S3WorkspaceSyncer(
            bucket=cfg.s3_bucket, prefix=cfg.s3_prefix, region=cfg.region, s3_client=s3_mock
        ),
    )
    client = TestClient(app)

    cfg = AWSConfig(
        enabled=True,
        region="ap-northeast-2",
        s3_bucket="fp-seoul-v41",
        golden_ami_id="ami-0seoul41",
        preferred_instance_type="g6.2xlarge",
        use_spot=True,
        require_fallback_confirmation=True,
    )
    assert client.put("/api/aws/config", json=cfg.model_dump()).status_code == 200

    # 1. Spot capacity failure returns HTTP 409 FALLBACK_CONFIRMATION_REQUIRED
    r_409 = client.post("/api/aws/launch", json={})
    assert r_409.status_code == 409
    body = r_409.json()
    assert body["code"] == "FALLBACK_CONFIRMATION_REQUIRED"
    assert body["requested_tier"] == "g6.2xlarge"
    assert any(o["instance_type"] == "g5.2xlarge" for o in body["fallback_options"])
    assert any(o["market_type"] == "on_demand" for o in body["fallback_options"])

    # Session stays cleanly "stopped" (not "error")
    assert client.get("/api/aws/status").json()["status"] == "stopped"

    # 2. User confirms Dedicated g6.2xlarge On-Demand -> launches cleanly!
    r_ok = client.post(
        "/api/aws/launch",
        json={
            "instance_type_override": "g6.2xlarge",
            "market_type_override": "on_demand",
            "confirmed_fallback": True,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["market_type"] == "on_demand"
    assert r_ok.json()["instance_type"] == "g6.2xlarge"

    # 3. On-demand download-artifacts pulls aligned_cache.tar & model files from S3
    from face_pipeline.dfl.runner import pack_aligned_cache_tar
    from face_pipeline.storage.schemas import TrainingRunMeta

    ws = app.state.pipeline.ws
    proj = ws.create_project(
        "dl_demo",
        VideoMetadata(
            filename="clip.mp4",
            relative_path="source/clip.mp4",
            width=640,
            height=360,
            fps=30.0,
            frame_count=90,
            duration_sec=3.0,
        ),
    )
    run_id = "run_dl01"
    ws.save_training_run(
        TrainingRunMeta(
            run_id=run_id,
            project_id=proj.project_id,
            track_id=1,
            source_dataset_id="src_1",
            status="running",
            current_step=2000,
            target_steps=50_000,
        )
    )
    # Seed S3 with aligned_cache.tar and model weights
    staging_ws = tmp_path / "staging_ws"
    (staging_ws / "data_src" / "aligned").mkdir(parents=True)
    (staging_ws / "data_dst" / "aligned").mkdir(parents=True)
    (staging_ws / "export_manifest.json").write_text('{"ok": true}', encoding="utf-8")
    (staging_ws / "data_src" / "aligned" / "src_00001.jpg").write_bytes(b"jpg-src")
    (staging_ws / "data_dst" / "aligned" / "dst_00001.jpg").write_bytes(b"jpg-dst")
    tar_path = pack_aligned_cache_tar(staging_ws, tmp_path / "aligned_cache.tar")
    prefix = f"face-pipeline/projects/{proj.project_id}/training_runs/{run_id}"
    s3_mock.objects[("fp-seoul-v41", f"{prefix}/dfl_workspace/aligned_cache.tar")] = tar_path.read_bytes()
    s3_mock.objects[("fp-seoul-v41", f"{prefix}/dfl_workspace/model/new_SAEHD_data.dat")] = b"dat-bytes"

    r_dl = client.post(
        f"/api/projects/{proj.project_id}/training/runs/{run_id}/download-artifacts",
        json={"include_aligned": True, "include_checkpoint": True},
    )
    assert r_dl.status_code == 200
    dl = r_dl.json()
    assert dl["aligned_unpacked"] is True
    assert dl["src_aligned_count"] == 1
    assert dl["dst_aligned_count"] == 1
    assert dl["model_file_count"] == 1
    local_ws = ws.training_run_dir(proj.project_id, run_id) / "dfl_workspace"
    assert (local_ws / "data_src" / "aligned" / "src_00001.jpg").is_file()
    assert (local_ws / "model" / "new_SAEHD_data.dat").is_file()


def test_stage1_manifest_reconciliation_heals_stale_queued_and_qa_tab(tmp_path: Path) -> None:
    """When annotated_qa.mp4 & tracks_index.json exist on disk without active Stage 1 jobs, API heals status & QA tab."""
    app = create_app(tmp_path / "ws_heal")
    client = TestClient(app)
    ws = app.state.pipeline.ws

    proj = ws.create_project(
        "qa_heal_demo",
        VideoMetadata(
            filename="clip.mp4",
            relative_path="source/clip.mp4",
            width=640,
            height=360,
            fps=30.0,
            frame_count=90,
            duration_sec=3.0,
        ),
    )
    # Simulate stale project.json left at "queued" with annotated_qa_rel_path=None even though Stage 1 outputs arrived
    proj.stage1_status = "queued"
    proj.annotated_qa_rel_path = None
    ws.save_project(proj)
    (ws.stage1_dir(proj.project_id) / "annotated_qa.mp4").write_bytes(b"fake-mp4-bytes")
    ws.tracks_index_path(proj.project_id).write_text("{}", encoding="utf-8")

    r_list = client.get("/api/projects")
    assert r_list.status_code == 200
    items = r_list.json()["projects"]
    assert len(items) == 1
    assert items[0]["stage1_status"] == "completed"
    assert items[0]["annotated_qa_rel_path"] == "stage1/annotated_qa.mp4"

    # Also verify persisted back to disk
    reloaded = ws.load_project(proj.project_id)
    assert reloaded.stage1_status == "completed"
    assert reloaded.annotated_qa_rel_path == "stage1/annotated_qa.mp4"
