"""Phase 24.2 Full Mocked V4 AWS E2E Regression Test.

Exercises the complete V4 AWS EC2 (`ap-northeast-2` Seoul) + S3 + Tailscale pipeline end-to-end:
  1. Pre-Flight Quota Check & AZ Spot Quotes (`ap-northeast-2`)
  2. Pre-Stage-Before-Boot to S3 at ₱0
  3. AZ-Aware Multi-Tier Spot Cascade Launch (`g6.2xlarge` capacity error -> `g6.xlarge` Spot)
  4. Encrypted WireGuard TailscaleAgent Telemetry & Live SSE Log Stream
  5. Batch-Chaining AWS Worker on NVMe Scratchpad + IMDSv2 2-Min Spot Interruption Checkpoint Resume
  6. Lightweight Result Pull (skipping multi-GB `.npy`/`.dat` egress) + Self-Termination & Orphan Check
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from face_pipeline.cloud.ec2_manager import (
    CapacityFallbackRequiredError,
    EC2ComputeManager,
)
from face_pipeline.cloud.preflight import run_aws_preflight
from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.cloud.spot_watchdog import IMDSv2Client, SpotAndBudgetWatchdog
from face_pipeline.cloud.tailscale_agent import TailscaleAgent, TailscaleWorkerClient
from face_pipeline.config import AWSConfig
from face_pipeline.storage import (
    JobQueue,
    JobSpec,
    JobTarget,
    JobType,
    VideoMetadata,
    WorkspaceManager,
)
from face_pipeline.worker import AWSBatchWorker


class _ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code, "Message": code}}


class _E2ES3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def head_bucket(self, *, Bucket: str) -> dict[str, Any]:
        return {}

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
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def delete_object(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}


class _E2EEC2:
    def __init__(self) -> None:
        self.active: dict[str, dict[str, Any]] = {}
        self.terminated: list[str] = []

    def describe_security_groups(self, **kwargs: Any) -> dict[str, Any]:
        return {"SecurityGroups": [{"GroupId": kwargs["GroupIds"][0], "IpPermissions": []}]}

    def describe_instance_type_offerings(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "InstanceTypeOfferings": [
                {"InstanceType": "g6.2xlarge", "Location": "ap-northeast-2a"},
                {"InstanceType": "g6.xlarge", "Location": "ap-northeast-2c"},
            ]
        }

    def describe_spot_price_history(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "SpotPriceHistory": [
                {"InstanceType": "g6.2xlarge", "AvailabilityZone": "ap-northeast-2a", "SpotPrice": "0.57"},
                {"InstanceType": "g6.xlarge", "AvailabilityZone": "ap-northeast-2c", "SpotPrice": "0.47"},
            ]
        }

    def run_instances(self, **kwargs: Any) -> dict[str, Any]:
        itype = kwargs["InstanceType"]
        # Force cascade fallback from g6.2xlarge -> g6.xlarge
        if itype == "g6.2xlarge":
            raise _ClientError("InsufficientInstanceCapacity")
        iid = "i-0e2eg6xl001"
        az = kwargs.get("Placement", {}).get("AvailabilityZone", "ap-northeast-2c")
        self.active[iid] = {
            "InstanceId": iid,
            "InstanceType": itype,
            "State": {"Name": "running"},
            "Placement": {"AvailabilityZone": az},
            "Tags": [{"Key": "face-pipeline:ephemeral", "Value": "true"}],
        }
        return {"Instances": [self.active[iid]]}

    def terminate_instances(self, **kwargs: Any) -> dict[str, Any]:
        ids = list(kwargs.get("InstanceIds", []))
        for iid in ids:
            self.active.pop(iid, None)
            self.terminated.append(iid)
        return {"TerminatingInstances": [{"InstanceId": iid} for iid in ids]}

    def describe_instances(self, **kwargs: Any) -> dict[str, Any]:
        return {"Reservations": [{"Instances": list(self.active.values())}]}


class _E2ECW:
    def __init__(self) -> None:
        self.alarms: set[str] = set()

    def put_metric_alarm(self, **kwargs: Any) -> dict[str, Any]:
        self.alarms.add(kwargs["AlarmName"])
        return {}

    def delete_alarms(self, **kwargs: Any) -> dict[str, Any]:
        for name in kwargs.get("AlarmNames", []):
            self.alarms.discard(name)
        return {}


class _E2ESSM:
    def get_parameter(self, **kwargs: Any) -> dict[str, Any]:
        return {"Parameter": {"Value": "ami-0e2eal2023oss"}}


class _E2ESTS:
    def get_caller_identity(self) -> dict[str, Any]:
        return {"Account": "111122223333", "Arn": "arn:aws:iam::111122223333:role/ec2-launcher"}


class _E2ESQ:
    def get_service_quota(self, *, ServiceCode: str, QuotaCode: str) -> dict[str, Any]:
        return {"Quota": {"Value": 8.0 if QuotaCode == "L-3819A6DF" else 0.0}}


def _start_imds_with_delayed_spot_notice() -> tuple[HTTPServer, str, threading.Event]:
    trigger_spot = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_PUT(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"tok-e2e")

        def do_GET(self) -> None:
            if self.path == "/latest/meta-data/instance-id":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"i-0e2eg6xl001")
                return
            if self.path == "/latest/meta-data/spot/instance-action":
                if trigger_spot.is_set():
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"action": "terminate"}).encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", trigger_spot


def test_full_v4_aws_end_to_end_lifecycle(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("TAILSCALE_AUTH_KEY", "tskey-auth-e2e-ephemeral")
    cfg = AWSConfig(
        enabled=True,
        region="ap-northeast-2",
        s3_bucket="fp-seoul-e2e",
        security_group_id="sg-0zeroinbound",
        max_session_budget_php=200.0,
    )
    s3_mock = _E2ES3()
    ec2_mock = _E2EEC2()
    cw_mock = _E2ECW()
    ssm_mock = _E2ESSM()

    # 1. Pre-Flight Quota & Live Spot Check
    report = run_aws_preflight(
        cfg,
        sts_client=_E2ESTS(),
        sq_client=_E2ESQ(),
        ec2_client=ec2_mock,
        ssm_client=ssm_mock,
        s3_client=s3_mock,
    )
    assert report.ok is True
    assert report.spot_g_vcpu_quota == 8
    assert report.resolved_base_ami_id == "ami-0e2eal2023oss"

    # 2. Local Pre-Stage-Before-Boot to S3 at ₱0
    local_ws = WorkspaceManager(tmp_path / "local_pc")
    proj = local_ws.create_project(
        "e2e_clip",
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
    (local_ws.source_dir(proj.project_id) / "clip.mp4").write_bytes(b"mp4-src")
    local_q = JobQueue(local_ws)
    local_q.create_and_enqueue(project_id=proj.project_id, job_type=JobType.STAGE1_TRACK, target=JobTarget.AWS)

    syncer = S3WorkspaceSyncer(bucket=cfg.s3_bucket, prefix=cfg.s3_prefix, s3_client=s3_mock)
    stage_stats = syncer.prestage_project_for_aws(local_ws, proj.project_id)
    syncer.sync_dir_to_s3(local_ws.jobs_dir, "jobs")
    assert stage_stats.uploaded >= 2

    # 3. Confirmation-gated Spot Launch (g6.2xlarge InsufficientInstanceCapacity -> user confirms g6.xlarge Spot)
    mgr = EC2ComputeManager(cfg, ec2_client=ec2_mock, cw_client=cw_mock, ssm_client=ssm_mock)
    try:
        mgr.launch_session(
            project_id=proj.project_id,
            session_id="sess_e2e",
            tailscale_auth_key="tskey-auth-e2e-ephemeral",
            tier_quotes=report.tier_quotes,
        )
        raise AssertionError("Expected CapacityFallbackRequiredError before fallback")
    except CapacityFallbackRequiredError as exc:
        assert exc.requested_tier == "g6.2xlarge"
        assert any(opt["instance_type"] == "g6.xlarge" for opt in exc.fallback_options)

    session = mgr.launch_session(
        project_id=proj.project_id,
        session_id="sess_e2e",
        tailscale_auth_key="tskey-auth-e2e-ephemeral",
        tier_quotes=report.tier_quotes,
        instance_type_override="g6.xlarge",
        market_type_override="spot",
    )
    assert session.instance_id == "i-0e2eg6xl001"
    assert session.instance_type == "g6.xlarge"
    assert f"face-pipeline-idle-{session.instance_id}" in cw_mock.alarms

    # 4. TailscaleAgent Telemetry & Live SSE Logs + IMDSv2 Spot Interruption Watchdog
    imds_srv, imds_url, trigger_spot = _start_imds_with_delayed_spot_notice()
    driver_log = tmp_path / "driver.log"
    driver_log.write_text("[e2e] NVMe mounted\n[e2e] Stage 1 started\n", encoding="utf-8")

    wd = SpotAndBudgetWatchdog(
        hourly_usd=session.hourly_usd,
        max_budget_php=cfg.max_session_budget_php,
        idle_terminate_sec=120.0,
        poll_interval_sec=0.05,
        imds_client=IMDSv2Client(base_url=imds_url, timeout_sec=1.0),
        instance_id=session.instance_id,
        region=cfg.region,
        ec2_client=ec2_mock,
        cw_client=cw_mock,
        enable_os_shutdown=False,
    )
    agent = TailscaleAgent(
        bind_host="127.0.0.1",
        port=0,
        allow_loopback=True,
        session_id=session.session_id,
        hourly_usd=session.hourly_usd,
        log_path=driver_log,
        gpu_telemetry_fn=lambda: {"gpu_util_pct": 94.0, "vram_used_mb": 18200, "vram_total_mb": 23034},
        on_cancel=lambda: wd.trigger_shutdown("user_cancel"),
    )
    agent.start()
    try:
        ts_client = TailscaleWorkerClient(peer_ip="127.0.0.1", port=agent.port)
        telem = ts_client.get_telemetry()
        assert telem["gpu_util_pct"] == 94.0
        assert list(ts_client.iter_log_lines(tail=10, once=True)) == [
            "[e2e] NVMe mounted",
            "[e2e] Stage 1 started",
        ]

        # 5. Run AWSBatchWorker on NVMe scratchpad producing lightweight outputs + heavy cloud-only checkpoint
        def _fake_exec(ws: WorkspaceManager, queue: JobQueue, job: JobSpec, **kw: Any) -> JobSpec:
            pdir = ws.project_dir(job.project_id)
            (pdir / "stage1").mkdir(parents=True, exist_ok=True)
            (pdir / "stage1" / "tracks_index.json").write_text('{"tracks": []}', encoding="utf-8")
            (pdir / "stage1" / "observations.json").write_text('{"tracks": []}', encoding="utf-8")
            (pdir / "training_runs" / "r1" / "dfl_workspace").mkdir(parents=True, exist_ok=True)
            (pdir / "training_runs" / "r1" / "dfl_workspace" / "weights.npy").write_bytes(b"HEAVY" * 200)
            (pdir / "training_runs" / "r1" / "model.dfm").write_bytes(b"dfm-export")
            return queue.complete_job(job, message="E2E Stage 1 + DFM ready")

        monkeypatch.setattr("face_pipeline.worker.execute_pipeline_job", _fake_exec)

        nvme_ws = tmp_path / "nvme_scratch"
        worker = AWSBatchWorker(
            nvme_ws,
            s3_syncer=syncer,
            session_id=session.session_id,
            target=JobTarget.AWS,
            device="cpu",
            watchdog=wd,
            tailscale_agent=agent,
            auto_terminate_on_drain=False,
        )
        wd.on_checkpoint = lambda _r: worker.push_state_to_s3(proj.project_id)
        ran = worker.run_batch(once=False)
        assert len(ran) == 1

        # Trigger IMDSv2 2-min Spot interruption notice -> flushes checkpoint & self-terminates!
        wd.start()
        trigger_spot.set()
        deadline = time.monotonic() + 3.0
        while wd.shutdown_result is None and time.monotonic() < deadline:
            time.sleep(0.02)
        wd.stop()

        assert wd.shutdown_result is not None
        assert wd.shutdown_result.reason == "spot_interruption"
        assert session.instance_id in ec2_mock.terminated
        assert len(cw_mock.alarms) == 0

        # 6. Lightweight Pull to Local PC skips heavy .npy / dfl_workspace (zero wasted $0.126/GB egress)
        pull_stats = syncer.pull_lightweight_results(local_ws, proj.project_id, training_run_id="r1")
        assert pull_stats.downloaded >= 3
        assert (local_ws.project_dir(proj.project_id) / "stage1" / "tracks_index.json").is_file()
        assert (local_ws.project_dir(proj.project_id) / "training_runs" / "r1" / "model.dfm").is_file()
        assert not (
            local_ws.project_dir(proj.project_id) / "training_runs" / "r1" / "dfl_workspace" / "weights.npy"
        ).exists()

        # Zero orphans remaining
        assert mgr.cleanup_orphans() == []
    finally:
        agent.stop()
        imds_srv.shutdown()
        imds_srv.server_close()
