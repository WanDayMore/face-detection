"""V4 IMDSv2 2-Minute Spot Interruption, Idle Timeout & Hard PHP Budget Watchdog."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .aws_config import estimate_session_cost
from .ec2_manager import CLOUDWATCH_ALARM_PREFIX

logger = logging.getLogger(__name__)

DEFAULT_IMDS_BASE_URL = "http://169.254.169.254"


class IMDSv2Client:
    """Minimal zero-dependency IMDSv2 client for EC2 Spot 2-minute interruption notices & instance ID."""

    def __init__(
        self,
        base_url: str = DEFAULT_IMDS_BASE_URL,
        *,
        timeout_sec: float = 2.0,
        token_ttl_sec: int = 21600,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.token_ttl_sec = int(token_ttl_sec)
        self._token: str | None = None
        self._token_expires_at: float = 0.0

    def get_token(self, *, force_refresh: bool = False) -> str:
        now = time.monotonic()
        if not force_refresh and self._token and now < self._token_expires_at:
            return self._token

        req = urllib.request.Request(
            f"{self.base_url}/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": str(self.token_ttl_sec)},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            token = resp.read().decode("utf-8").strip()
        self._token = token
        # Refresh 60s before actual TTL expiry
        self._token_expires_at = now + max(30, self.token_ttl_sec - 60)
        return token

    def _get_metadata(self, path: str) -> tuple[int, str]:
        token = self.get_token()
        url = f"{self.base_url}/latest/meta-data/{path.lstrip('/')}"
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"X-aws-ec2-metadata-token": token},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return int(resp.status), resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                # Token expired; refresh once and retry
                token = self.get_token(force_refresh=True)
                retry_req = urllib.request.Request(
                    url,
                    method="GET",
                    headers={"X-aws-ec2-metadata-token": token},
                )
                try:
                    with urllib.request.urlopen(retry_req, timeout=self.timeout_sec) as resp:
                        return int(resp.status), resp.read().decode("utf-8")
                except urllib.error.HTTPError as retry_exc:
                    return int(retry_exc.code), ""
            return int(exc.code), ""

    def get_instance_id(self) -> str | None:
        try:
            status, body = self._get_metadata("instance-id")
            if status == 200 and body.strip():
                return body.strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("IMDSv2 instance-id lookup unavailable: %s", exc)
        return None

    def check_spot_interruption(self) -> dict[str, Any] | None:
        """Poll `/latest/meta-data/spot/instance-action`. Returns JSON dict on 200, else None."""
        try:
            status, body = self._get_metadata("spot/instance-action")
        except Exception as exc:  # noqa: BLE001
            logger.debug("IMDSv2 spot poll failed: %s", exc)
            return None
        if status != 200 or not body.strip():
            return None
        try:
            data = json.loads(body)
            return data if isinstance(data, dict) else {"action": "terminate", "raw": body}
        except json.JSONDecodeError:
            return {"action": "terminate", "raw": body}


@dataclass
class ShutdownEvent:
    """Record of an executed watchdog shutdown sequence."""

    reason: str
    detail: str
    checkpoint_ok: bool
    self_terminated: bool
    elapsed_sec: float
    estimated_cost_usd: float
    estimated_cost_php: float


def reason_to_job_status(reason: str) -> str:
    """Map a watchdog shutdown reason to a clean persisted job status."""
    if reason in {"spot_interruption", "budget_exceeded", "max_hours_exceeded"}:
        return "paused"
    if reason == "user_cancel":
        return "cancelled"
    return "completed"


class SpotAndBudgetWatchdog:
    """Monitors IMDSv2 Spot 2-min notices, idle timeout, and hard PHP budget / max hours caps.

    Guarantees strict ordering on any trigger:
      1. Flush atomic checkpoint via `on_checkpoint(reason)`
      2. Update job status via `on_job_status(reason, status)`
      3. Execute self-termination (`ec2:TerminateInstances` + alarm cleanup + `shutdown -h now`)
    """

    def __init__(
        self,
        *,
        hourly_usd: float,
        php_per_usd: float = 58.0,
        max_budget_php: float = 200.0,
        max_session_hours: float = 4.0,
        idle_terminate_sec: float = 120.0,
        poll_interval_sec: float = 5.0,
        imds_client: IMDSv2Client | None = None,
        instance_id: str | None = None,
        region: str = "ap-northeast-2",
        alarm_name: str | None = None,
        on_checkpoint: Callable[[str], None] | None = None,
        on_job_status: Callable[[str, str], None] | None = None,
        on_terminate: Callable[[str, str | None], None] | None = None,
        ec2_client: Any | None = None,
        cw_client: Any | None = None,
        enable_os_shutdown: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.hourly_usd = float(hourly_usd)
        self.php_per_usd = float(php_per_usd)
        self.max_budget_php = float(max_budget_php)
        self.max_session_hours = float(max_session_hours)
        self.idle_terminate_sec = float(idle_terminate_sec)
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))
        self.imds_client = imds_client or IMDSv2Client()
        self.instance_id = instance_id
        self.region = region
        self.alarm_name = alarm_name
        self.on_checkpoint = on_checkpoint
        self.on_job_status = on_job_status
        self.on_terminate = on_terminate
        self._ec2_client = ec2_client
        self._cw_client = cw_client
        self.enable_os_shutdown = bool(enable_os_shutdown)
        self._clock = clock

        self._started_mono = self._clock()
        self._is_busy = False
        self._idle_since_mono = self._started_mono
        self._state_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._pending_reason: str | None = None
        self._pending_detail: str = ""
        self.shutdown_result: ShutdownEvent | None = None

    @property
    def is_triggered(self) -> bool:
        return self.shutdown_result is not None or self._pending_reason is not None

    def mark_active(self) -> None:
        """Mark the worker as actively processing a job (pauses idle timer)."""
        with self._state_lock:
            self._is_busy = True

    def mark_idle(self) -> None:
        """Mark the worker as idle (starts idle countdown from now)."""
        with self._state_lock:
            if self._is_busy:
                self._is_busy = False
                self._idle_since_mono = self._clock()

    def current_cost(self) -> tuple[float, float, float]:
        """Return `(elapsed_sec, cost_usd, cost_php)` since watchdog creation."""
        elapsed = max(0.0, self._clock() - self._started_mono)
        cost_usd, cost_php = estimate_session_cost(elapsed, self.hourly_usd, self.php_per_usd)
        return elapsed, cost_usd, cost_php

    def trigger_shutdown(self, reason: str = "user_cancel", detail: str = "") -> None:
        """Request an immediate graceful checkpoint + self-termination from another thread."""
        with self._state_lock:
            if self._pending_reason is None:
                self._pending_reason = reason
                self._pending_detail = detail
        self._stop_event.set()

    def evaluate_trigger(self) -> tuple[str, str] | None:
        """Evaluate all trigger conditions once and return `(reason, detail)` if tripped, else None."""
        with self._state_lock:
            if self._pending_reason is not None:
                return self._pending_reason, self._pending_detail
            is_busy = self._is_busy
            idle_since = self._idle_since_mono

        # 1. IMDSv2 2-minute Spot interruption notice (highest cloud priority)
        notice = self.imds_client.check_spot_interruption()
        if notice is not None:
            return "spot_interruption", json.dumps(notice)

        # 2. Hard PHP budget ceiling
        elapsed_sec, _cost_usd, cost_php = self.current_cost()
        if self.max_budget_php > 0 and cost_php >= self.max_budget_php:
            return (
                "budget_exceeded",
                f"Estimated session cost PHP {cost_php:.2f} reached cap PHP {self.max_budget_php:.2f}.",
            )

        # 3. Hard max session hours ceiling
        max_sec = self.max_session_hours * 3600.0
        if max_sec > 0 and elapsed_sec >= max_sec:
            return (
                "max_hours_exceeded",
                f"Session runtime {elapsed_sec / 3600.0:.2f}h reached cap {self.max_session_hours:.2f}h.",
            )

        # 4. Idle timeout
        if not is_busy and self.idle_terminate_sec > 0:
            idle_elapsed = max(0.0, self._clock() - idle_since)
            if idle_elapsed >= self.idle_terminate_sec:
                return (
                    "idle_timeout",
                    f"Worker idle for {idle_elapsed:.1f}s (threshold {self.idle_terminate_sec:.1f}s).",
                )

        return None

    def _default_self_terminate(self, reason: str, instance_id: str | None) -> bool:
        terminated = False
        resolved_id = instance_id or self.imds_client.get_instance_id()
        if resolved_id:
            alarm = self.alarm_name or f"{CLOUDWATCH_ALARM_PREFIX}{resolved_id}"
            try:
                cw = self._cw_client
                if cw is None:
                    import boto3

                    cw = boto3.client("cloudwatch", region_name=self.region)
                cw.delete_alarms(AlarmNames=[alarm])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Watchdog alarm cleanup failed for %s: %s", alarm, exc)

            try:
                ec2 = self._ec2_client
                if ec2 is None:
                    import boto3

                    ec2 = boto3.client("ec2", region_name=self.region)
                ec2.terminate_instances(InstanceIds=[resolved_id])
                terminated = True
                logger.info(
                    "Watchdog issued ec2:TerminateInstances for %s (reason=%s)",
                    resolved_id,
                    reason,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Watchdog ec2:TerminateInstances failed for %s: %s", resolved_id, exc)

        if self.enable_os_shutdown:
            try:
                subprocess.run(["shutdown", "-h", "now"], check=False, timeout=5)
                terminated = True
            except Exception as exc:  # noqa: BLE001
                logger.debug("OS shutdown fallback skipped/failed: %s", exc)
        return terminated

    def execute_shutdown(self, reason: str, detail: str = "") -> ShutdownEvent:
        """Run idempotent checkpoint -> job-status -> self-termination sequence exactly once."""
        with self._shutdown_lock:
            if self.shutdown_result is not None:
                return self.shutdown_result

            elapsed_sec, cost_usd, cost_php = self.current_cost()
            checkpoint_ok = True

            # Step 1: Guaranteed checkpoint flush BEFORE termination
            if self.on_checkpoint is not None:
                try:
                    self.on_checkpoint(reason)
                except Exception:
                    checkpoint_ok = False
                    logger.exception("Watchdog checkpoint callback failed (%s)", reason)

            # Step 2: Update job status (paused / cancelled / completed)
            if self.on_job_status is not None:
                try:
                    self.on_job_status(reason, reason_to_job_status(reason))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Watchdog job status callback failed (%s): %s", reason, exc)

            # Step 3: Self-terminate EC2 instance
            self_terminated = False
            if self.on_terminate is not None:
                try:
                    self.on_terminate(reason, self.instance_id)
                    self_terminated = True
                except Exception as exc:  # noqa: BLE001
                    logger.error("Watchdog custom terminate callback failed: %s", exc)
            else:
                self_terminated = self._default_self_terminate(reason, self.instance_id)

            self.shutdown_result = ShutdownEvent(
                reason=reason,
                detail=detail,
                checkpoint_ok=checkpoint_ok,
                self_terminated=self_terminated,
                elapsed_sec=round(elapsed_sec, 2),
                estimated_cost_usd=cost_usd,
                estimated_cost_php=cost_php,
            )
            self._stop_event.set()
            return self.shutdown_result

    def check_once(self) -> ShutdownEvent | None:
        """Poll all triggers once; if tripped, execute graceful shutdown and return ShutdownEvent."""
        tripped = self.evaluate_trigger()
        if tripped is None:
            return None
        reason, detail = tripped
        return self.execute_shutdown(reason, detail)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.check_once() is not None:
                return
            self._stop_event.wait(self.poll_interval_sec)
        # If woken via trigger_shutdown(), execute pending shutdown immediately
        if self._pending_reason is not None and self.shutdown_result is None:
            self.execute_shutdown(self._pending_reason, self._pending_detail)

    def start(self) -> None:
        """Start the background watchdog daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="aws-spot-budget-watchdog", daemon=True
        )
        self._thread.start()

    def stop(self, timeout_sec: float = 5.0) -> None:
        """Stop the background watchdog thread cleanly without triggering shutdown."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_sec)
