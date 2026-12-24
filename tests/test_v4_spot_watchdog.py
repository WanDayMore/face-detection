"""Phase 20.2 Unit, Smoke & Integration Tests: IMDSv2 Spot Interruption, Idle & PHP Budget Watchdog."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.cloud.spot_watchdog import (
    IMDSv2Client,
    SpotAndBudgetWatchdog,
    reason_to_job_status,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class _StubIMDS:
    def __init__(self, notice: dict[str, Any] | None = None, instance_id: str = "i-0stub") -> None:
        self.notice = notice
        self.instance_id = instance_id

    def check_spot_interruption(self) -> dict[str, Any] | None:
        return self.notice

    def get_instance_id(self) -> str | None:
        return self.instance_id


class _FakeEC2Term:
    def __init__(self) -> None:
        self.terminated: list[str] = []

    def terminate_instances(self, **kwargs: Any) -> dict[str, Any]:
        self.terminated.extend(kwargs.get("InstanceIds", []))
        return {}


class _FakeCWDel:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_alarms(self, **kwargs: Any) -> dict[str, Any]:
        self.deleted.extend(kwargs.get("AlarmNames", []))
        return {}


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


def _start_mock_imds_server(spot_after_polls: int = 2) -> tuple[HTTPServer, str, dict[str, int]]:
    state = {"token_reqs": 0, "spot_polls": 0}
    valid_token = "mock-imdsv2-token-xyz"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_PUT(self) -> None:
            if self.path == "/latest/api/token":
                state["token_reqs"] += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(valid_token.encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:
            if self.headers.get("X-aws-ec2-metadata-token") != valid_token:
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/latest/meta-data/instance-id":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"i-0mockimds999")
                return
            if self.path == "/latest/meta-data/spot/instance-action":
                state["spot_polls"] += 1
                if state["spot_polls"] >= spot_after_polls:
                    payload = json.dumps(
                        {"action": "terminate", "time": "2026-12-24T01:02:00Z"}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


def test_php_budget_cap_idle_timeout_and_checkpoint_before_terminate_order() -> None:
    clock = _FakeClock()
    events: list[str] = []

    # 1. PHP budget cap trip: $1.00/hr * 58 PHP/USD = PHP 58/hr -> 1 hour hits PHP 50 cap
    wd_budget = SpotAndBudgetWatchdog(
        hourly_usd=1.0,
        php_per_usd=58.0,
        max_budget_php=50.0,
        idle_terminate_sec=0,
        imds_client=_StubIMDS(notice=None),  # type: ignore[arg-type]
        instance_id="i-budget-1",
        on_checkpoint=lambda r: events.append(f"checkpoint:{r}"),
        on_job_status=lambda r, s: events.append(f"status:{r}:{s}"),
        on_terminate=lambda r, iid: events.append(f"terminate:{r}:{iid}"),
        enable_os_shutdown=False,
        clock=clock,
    )
    wd_budget.mark_active()
    assert wd_budget.check_once() is None

    clock.advance(3600.0)  # 1 hour -> PHP 58.00 >= PHP 50.00
    res = wd_budget.check_once()
    assert res is not None
    assert res.reason == "budget_exceeded"
    assert res.estimated_cost_php == pytest.approx(58.0, abs=0.1)
    assert events == [
        "checkpoint:budget_exceeded",
        "status:budget_exceeded:paused",
        "terminate:budget_exceeded:i-budget-1",
    ]
    assert reason_to_job_status("user_cancel") == "cancelled"
    assert reason_to_job_status("queue_drained") == "completed"

    # 2. Idle timeout does NOT fire while busy, fires after 120s idle, and still terminates even if checkpoint fails
    idle_events: list[str] = []
    clock2 = _FakeClock()

    def _flaky_checkpoint(reason: str) -> None:
        idle_events.append(f"checkpoint:{reason}")
        raise RuntimeError("simulated disk flush error")

    wd_idle = SpotAndBudgetWatchdog(
        hourly_usd=0.57,
        max_budget_php=500.0,
        idle_terminate_sec=120.0,
        imds_client=_StubIMDS(notice=None),  # type: ignore[arg-type]
        instance_id="i-idle-2",
        on_checkpoint=_flaky_checkpoint,
        on_terminate=lambda r, iid: idle_events.append(f"terminate:{r}:{iid}"),
        enable_os_shutdown=False,
        clock=clock2,
    )
    wd_idle.mark_active()
    clock2.advance(300.0)
    assert wd_idle.check_once() is None  # Still busy -> no idle timeout

    wd_idle.mark_idle()
    clock2.advance(119.0)
    assert wd_idle.check_once() is None
    clock2.advance(2.0)
    res_idle = wd_idle.check_once()
    assert res_idle is not None
    assert res_idle.reason == "idle_timeout"
    assert res_idle.checkpoint_ok is False
    assert res_idle.self_terminated is True
    assert idle_events == ["checkpoint:idle_timeout", "terminate:idle_timeout:i-idle-2"]


# ---------------------------------------------------------------------------
# Smoke Test: Real local mock IMDSv2 HTTP server (404 -> 200 Spot JSON)
# ---------------------------------------------------------------------------


def test_imdsv2_local_http_server_spot_interruption_smoke() -> None:
    server, base_url, stats = _start_mock_imds_server(spot_after_polls=2)
    try:
        imds = IMDSv2Client(base_url=base_url, timeout_sec=1.0)
        assert imds.get_instance_id() == "i-0mockimds999"
        assert stats["token_reqs"] == 1

        done = threading.Event()
        order: list[str] = []

        wd = SpotAndBudgetWatchdog(
            hourly_usd=0.57,
            max_budget_php=200.0,
            idle_terminate_sec=0,
            poll_interval_sec=0.05,
            imds_client=imds,
            instance_id="i-0mockimds999",
            on_checkpoint=lambda r: order.append(f"ckpt:{r}"),
            on_terminate=lambda r, iid: (order.append(f"term:{r}:{iid}"), done.set()),
            enable_os_shutdown=False,
        )
        wd.mark_active()
        wd.start()
        assert done.wait(timeout=3.0), "Watchdog did not react to mocked IMDSv2 Spot notice in time"
        wd.stop()

        assert stats["spot_polls"] >= 2
        assert wd.shutdown_result is not None
        assert wd.shutdown_result.reason == "spot_interruption"
        assert order == ["ckpt:spot_interruption", "term:spot_interruption:i-0mockimds999"]
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Integration Test: Spot Notice -> Atomic Checkpoint Flush to S3 -> Self-Terminate (<5s)
# ---------------------------------------------------------------------------


def test_spot_notice_flushes_atomic_checkpoint_to_s3_and_self_terminates(tmp_path: Path) -> None:
    server, base_url, _stats = _start_mock_imds_server(spot_after_polls=1)
    try:
        s3_mock = _MockS3()
        syncer = S3WorkspaceSyncer(bucket="fp-seoul-int", s3_client=s3_mock)
        ec2_mock = _FakeEC2Term()
        cw_mock = _FakeCWDel()

        ckpt_file = tmp_path / "run_meta.json"
        flushed_event = threading.Event()
        t0 = time.monotonic()

        def flush_checkpoint_to_s3(reason: str) -> None:
            ckpt_file.write_text(
                json.dumps({"step": 12500, "interrupted_reason": reason}), encoding="utf-8"
            )
            syncer.upload_file(ckpt_file, "projects/proj_1/training_runs/run_1/run_meta.json")
            flushed_event.set()

        imds = IMDSv2Client(base_url=base_url, timeout_sec=1.0)
        wd = SpotAndBudgetWatchdog(
            hourly_usd=0.57,
            max_budget_php=200.0,
            idle_terminate_sec=0,
            poll_interval_sec=0.05,
            imds_client=imds,
            region="ap-northeast-2",
            on_checkpoint=flush_checkpoint_to_s3,
            ec2_client=ec2_mock,
            cw_client=cw_mock,
            enable_os_shutdown=False,
        )
        wd.mark_active()
        wd.start()
        assert flushed_event.wait(timeout=3.0)
        # Wait briefly for self-termination to finish right after checkpoint
        deadline = time.monotonic() + 3.0
        while wd.shutdown_result is None and time.monotonic() < deadline:
            time.sleep(0.02)
        wd.stop()

        elapsed_reaction = time.monotonic() - t0
        assert elapsed_reaction < 5.0
        assert wd.shutdown_result is not None
        assert wd.shutdown_result.checkpoint_ok is True
        assert wd.shutdown_result.self_terminated is True

        # Verify atomic checkpoint landed in S3 BEFORE self-termination
        s3_key = ("fp-seoul-int", "face-pipeline/projects/proj_1/training_runs/run_1/run_meta.json")
        assert s3_key in s3_mock.objects
        saved = json.loads(s3_mock.objects[s3_key].decode("utf-8"))
        assert saved["step"] == 12500
        assert saved["interrupted_reason"] == "spot_interruption"

        # Verify self-termination & CloudWatch alarm cleanup used IMDSv2-discovered instance ID
        assert ec2_mock.terminated == ["i-0mockimds999"]
        assert cw_mock.deleted == ["face-pipeline-idle-i-0mockimds999"]
    finally:
        server.shutdown()
        server.server_close()
