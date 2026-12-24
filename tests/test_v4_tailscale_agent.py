"""Phase 21.1 Unit, Smoke & Integration Tests: WireGuard TailscaleAgent & TailscaleWorkerClient."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from face_pipeline.cloud.spot_watchdog import SpotAndBudgetWatchdog
from face_pipeline.cloud.tailscale_agent import (
    TailscaleAgent,
    TailscaleWorkerClient,
    discover_tailscale_peer_ip,
    parse_nvidia_smi_csv,
    validate_tailscale_bind_host,
)


class _FakeClock:
    def __init__(self, start: float = 500.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, sec: float) -> None:
        self.t += sec


class _NoSpotIMDS:
    def check_spot_interruption(self) -> None:
        return None

    def get_instance_id(self) -> str:
        return "i-0tsint"


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


def test_strict_tailscale_bind_validation_nvidia_smi_parser_and_peer_discovery() -> None:
    # Public/wildcard bind addresses MUST be rejected
    for bad in ("0.0.0.0", "::", "*", "", "8.8.8.8", "192.168.1.10"):
        with pytest.raises(ValueError):
            validate_tailscale_bind_host(bad, allow_loopback=True)

    # Loopback rejected unless explicitly allowed for test mode
    with pytest.raises(ValueError):
        validate_tailscale_bind_host("127.0.0.1", allow_loopback=False)
    assert validate_tailscale_bind_host("127.0.0.1", allow_loopback=True) == "127.0.0.1"

    # Valid Tailscale CGNAT 100.64.0.0/10 IPv4 accepted
    assert validate_tailscale_bind_host("100.101.42.7") == "100.101.42.7"

    # nvidia-smi CSV parsing
    parsed = parse_nvidia_smi_csv("94, 18432, 23034, 67, 68.4\n")
    assert parsed == {
        "gpu_util_pct": 94.0,
        "vram_used_mb": 18432,
        "vram_total_mb": 23034,
        "gpu_temp_c": 67,
        "gpu_power_w": 68.4,
    }
    assert parse_nvidia_smi_csv("") == {}

    # tailscale status --json peer discovery
    fake_status = {
        "Peer": {
            "nodekey:aaa": {
                "HostName": "fp-gpu-sess_abc",
                "DNSName": "fp-gpu-sess_abc.tail1234.ts.net.",
                "TailscaleIPs": ["100.88.12.34", "fd7a:115c:a1e0::1"],
            }
        }
    }
    assert discover_tailscale_peer_ip("fp-gpu-sess_abc", status_json=fake_status) == "100.88.12.34"
    assert discover_tailscale_peer_ip("fp-gpu-missing", status_json=fake_status) is None


# ---------------------------------------------------------------------------
# Smoke Test: TailscaleAgent on 127.0.0.1 serving /telemetry, /logs/stream, /preview/latest, /cancel
# ---------------------------------------------------------------------------


def test_tailscale_agent_http_endpoints_and_client_smoke(tmp_path: Path) -> None:
    clock = _FakeClock()
    log_file = tmp_path / "driver.log"
    log_file.write_text("line 1: init L4\nline 2: step 1000\n", encoding="utf-8")
    preview_file = tmp_path / "preview.png"
    preview_file.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")

    cancelled = threading.Event()

    agent = TailscaleAgent(
        bind_host="127.0.0.1",
        port=0,
        allow_loopback=True,
        session_id="sess_smoke",
        hourly_usd=0.57,
        php_per_usd=58.0,
        max_budget_php=200.0,
        log_path=log_file,
        preview_path=preview_file,
        on_cancel=cancelled.set,
        gpu_telemetry_fn=lambda: {
            "gpu_util_pct": 95.0,
            "vram_used_mb": 19000,
            "vram_total_mb": 23034,
            "gpu_temp_c": 65,
            "gpu_power_w": 69.2,
        },
        clock=clock,
    )
    agent.update_state(active_job_id="job_1", current_step=1000, fps=14.2, message="Training Stage A")
    agent.start()
    try:
        clock.advance(1800.0)  # 30 minutes -> $0.285 -> PHP 16.53
        client = TailscaleWorkerClient(peer_ip="127.0.0.1", port=agent.port)

        telem = client.get_telemetry()
        assert telem["session_id"] == "sess_smoke"
        assert telem["active_job_id"] == "job_1"
        assert telem["gpu_util_pct"] == 95.0
        assert telem["estimated_cost_php"] == pytest.approx(16.53, abs=0.1)

        logs = list(client.iter_log_lines(tail=10, once=True))
        assert logs == ["line 1: init L4", "line 2: step 1000"]

        png = client.get_latest_preview()
        assert png == b"\x89PNG\r\n\x1a\nfakepng"

        resp = client.request_cancel()
        assert resp == {"ok": True, "action": "cancel"}
        assert cancelled.wait(timeout=2.0)
    finally:
        agent.stop()


# ---------------------------------------------------------------------------
# Integration Test: POST /cancel -> SpotAndBudgetWatchdog checkpoint -> clean worker exit
# ---------------------------------------------------------------------------


def test_tailscale_cancel_triggers_watchdog_checkpoint_and_clean_exit() -> None:
    events: list[str] = []
    done = threading.Event()

    wd = SpotAndBudgetWatchdog(
        hourly_usd=0.57,
        max_budget_php=200.0,
        idle_terminate_sec=0,
        poll_interval_sec=0.05,
        imds_client=_NoSpotIMDS(),  # type: ignore[arg-type]
        instance_id="i-0tsint",
        on_checkpoint=lambda r: events.append(f"checkpoint:{r}"),
        on_job_status=lambda r, s: events.append(f"status:{s}"),
        on_terminate=lambda r, iid: (events.append(f"terminate:{iid}"), done.set()),
        enable_os_shutdown=False,
    )
    wd.mark_active()
    wd.start()

    agent = TailscaleAgent(
        bind_host="127.0.0.1",
        port=0,
        allow_loopback=True,
        session_id="sess_int",
        on_cancel=lambda: wd.trigger_shutdown("user_cancel", "Cancelled via Tailscale"),
    )
    agent.start()
    try:
        client = TailscaleWorkerClient(peer_ip="127.0.0.1", port=agent.port)
        client.request_cancel()
        assert done.wait(timeout=3.0), "Watchdog did not execute cancel shutdown in time"
        # Wait briefly for shutdown_result assignment
        deadline = time.monotonic() + 2.0
        while wd.shutdown_result is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert wd.shutdown_result is not None
        assert wd.shutdown_result.reason == "user_cancel"
        assert events == ["checkpoint:user_cancel", "status:cancelled", "terminate:i-0tsint"]
    finally:
        wd.stop()
        agent.stop()
