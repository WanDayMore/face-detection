"""V4 Encrypted WireGuard-Bound Tailscale Control Agent & Local Discovery Client."""

from __future__ import annotations

import ipaddress
import json
import logging
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .aws_config import estimate_session_cost
from .s3_sync import S3WorkspaceSyncer

logger = logging.getLogger(__name__)

TAILSCALE_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def validate_tailscale_bind_host(host: str, *, allow_loopback: bool = False) -> str:
    """Strictly verify `host` is a Tailscale WireGuard CGNAT IP (`100.64.0.0/10`), never `0.0.0.0`."""
    cleaned = host.strip()
    if cleaned in {"", "0.0.0.0", "::", "*"}:
        raise ValueError(
            f"Refusing to bind TailscaleAgent to public/wildcard address {cleaned!r}; "
            "must bind strictly to tailscale0 (100.64.0.0/10)."
        )
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid bind IP address for TailscaleAgent: {cleaned!r}") from exc

    if isinstance(ip, ipaddress.IPv4Address) and ip in TAILSCALE_CGNAT_NET:
        return str(ip)
    if allow_loopback and ip.is_loopback:
        return str(ip)
    raise ValueError(
        f"Refusing to bind TailscaleAgent to non-Tailscale address {cleaned!r}; "
        "must be within 100.64.0.0/10 (or loopback in test mode)."
    )


def detect_tailscale_ipv4() -> str | None:
    """Return this host's `tailscale0` IPv4 address via `tailscale ip -4`, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["tailscale", "ip", "-4"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for line in out.decode("utf-8", errors="ignore").splitlines():
            cand = line.strip()
            if not cand:
                continue
            try:
                return validate_tailscale_bind_host(cand, allow_loopback=False)
            except ValueError:
                continue
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def parse_nvidia_smi_csv(output: str) -> dict[str, Any]:
    """Parse `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw`."""
    for raw_line in output.strip().splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 5:
            continue
        try:
            return {
                "gpu_util_pct": round(float(parts[0]), 1),
                "vram_used_mb": int(float(parts[1])),
                "vram_total_mb": int(float(parts[2])),
                "gpu_temp_c": int(float(parts[3])),
                "gpu_power_w": round(float(parts[4]), 1),
            }
        except ValueError:
            continue
    return {}


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live GPU utilization, VRAM, temperature, and power draw from `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return parse_nvidia_smi_csv(out.decode("utf-8", errors="ignore"))
    except (OSError, subprocess.SubprocessError):
        return {}


class TailscaleAgent:
    """WireGuard-bound HTTP control & telemetry daemon running on ephemeral AWS GPU workers."""

    def __init__(
        self,
        *,
        bind_host: str | None = None,
        port: int = 8765,
        allow_loopback: bool = False,
        session_id: str = "local",
        hourly_usd: float = 0.57,
        php_per_usd: float = 58.0,
        max_budget_php: float = 200.0,
        log_path: Path | None = None,
        preview_path: Path | None = None,
        on_cancel: Callable[[], None] | None = None,
        on_terminate: Callable[[], None] | None = None,
        gpu_telemetry_fn: Callable[[], dict[str, Any]] = query_gpu_telemetry,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        resolved_host = bind_host if bind_host is not None else (detect_tailscale_ipv4() or "")
        self.bind_host = validate_tailscale_bind_host(resolved_host, allow_loopback=allow_loopback)
        self.requested_port = int(port)
        self.session_id = session_id
        self.hourly_usd = float(hourly_usd)
        self.php_per_usd = float(php_per_usd)
        self.max_budget_php = float(max_budget_php)
        self.log_path = log_path
        self.preview_path = preview_path
        self.on_cancel = on_cancel
        self.on_terminate = on_terminate
        self._gpu_telemetry_fn = gpu_telemetry_fn
        self._clock = clock

        self._started_mono = self._clock()
        self._state_lock = threading.Lock()
        self._status: str = "running"
        self._active_job_id: str | None = None
        self._current_step: int = 0
        self._fps: float = 0.0
        self._message: str = ""

        self._stop_event = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self.requested_port

    def update_state(
        self,
        *,
        status: str | None = None,
        active_job_id: str | None = ...,  # type: ignore[assignment]
        current_step: int | None = None,
        fps: float | None = None,
        message: str | None = None,
        log_path: Path | None = None,
        preview_path: Path | None = None,
    ) -> None:
        with self._state_lock:
            if status is not None:
                self._status = status
            if active_job_id is not ...:
                self._active_job_id = active_job_id
            if current_step is not None:
                self._current_step = int(current_step)
            if fps is not None:
                self._fps = round(float(fps), 2)
            if message is not None:
                self._message = message
            if log_path is not None:
                self.log_path = log_path
            if preview_path is not None:
                self.preview_path = preview_path

    def build_telemetry_payload(self) -> dict[str, Any]:
        elapsed = max(0.0, self._clock() - self._started_mono)
        cost_usd, cost_php = estimate_session_cost(elapsed, self.hourly_usd, self.php_per_usd)
        gpu = self._gpu_telemetry_fn() or {}
        with self._state_lock:
            payload: dict[str, Any] = {
                "session_id": self.session_id,
                "status": self._status,
                "active_job_id": self._active_job_id,
                "current_step": self._current_step,
                "fps": self._fps,
                "message": self._message,
                "elapsed_sec": round(elapsed, 2),
                "hourly_usd": round(self.hourly_usd, 4),
                "estimated_cost_usd": cost_usd,
                "estimated_cost_php": cost_php,
                "max_budget_php": self.max_budget_php,
                "budget_pct": (
                    round((cost_php / self.max_budget_php) * 100.0, 1)
                    if self.max_budget_php > 0
                    else 0.0
                ),
            }
        payload.update(gpu)
        return payload

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        agent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if path == "/telemetry":
                    self._send_json(200, agent.build_telemetry_payload())
                    return

                if path == "/preview/latest":
                    p = agent.preview_path
                    if p is not None and p.is_file():
                        data = p.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    self._send_json(404, {"error": "No preview available yet."})
                    return

                if path == "/logs/stream":
                    once = qs.get("once", ["0"])[0] in {"1", "true", "yes"}
                    tail_n = int(qs.get("tail", ["50"])[0])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    lp = agent.log_path
                    offset = 0
                    if lp is not None and lp.is_file():
                        text = lp.read_text(encoding="utf-8", errors="replace")
                        lines = text.splitlines()
                        for line in lines[-max(1, tail_n) :]:
                            self.wfile.write(f"data: {line}\n\n".encode())
                        self.wfile.flush()
                        offset = len(text.encode("utf-8"))
                    if once:
                        return
                    while not agent._stop_event.is_set():
                        if lp is not None and lp.is_file():
                            raw = lp.read_bytes()
                            if len(raw) > offset:
                                chunk = raw[offset:].decode("utf-8", errors="replace")
                                offset = len(raw)
                                for line in chunk.splitlines():
                                    self.wfile.write(f"data: {line}\n\n".encode())
                                self.wfile.flush()
                        agent._stop_event.wait(0.25)
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {path}"})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path

                if path == "/cancel":
                    agent.update_state(status="flushing", message="Cancel requested over Tailscale")
                    if agent.on_cancel is not None:
                        threading.Thread(target=agent.on_cancel, daemon=True).start()
                    self._send_json(200, {"ok": True, "action": "cancel"})
                    return

                if path == "/terminate":
                    agent.update_state(status="terminating", message="Terminate requested over Tailscale")
                    if agent.on_terminate is not None:
                        threading.Thread(target=agent.on_terminate, daemon=True).start()
                    self._send_json(200, {"ok": True, "action": "terminate"})
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        return _Handler

    def start(self) -> None:
        if self._server is not None:
            return
        self._stop_event.clear()
        self._server = ThreadingHTTPServer((self.bind_host, self.requested_port), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="tailscale-control-agent",
            daemon=True,
        )
        self._thread.start()
        logger.info("TailscaleAgent listening on http://%s:%d", self.bind_host, self.port)

    def stop(self) -> None:
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
            self._thread = None


def discover_tailscale_peer_ip(
    hostname: str,
    *,
    status_json: dict[str, Any] | None = None,
    s3_syncer: S3WorkspaceSyncer | None = None,
    session_id: str | None = None,
) -> str | None:
    """Discover an ephemeral `fp-gpu-<session_id>` peer's WireGuard IPv4 via `tailscale status --json` or S3 beacon."""
    target_lower = hostname.strip().lower()
    data = status_json
    if data is None:
        try:
            out = subprocess.check_output(
                ["tailscale", "status", "--json"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            data = json.loads(out.decode("utf-8", errors="ignore"))
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            data = None

    if isinstance(data, dict):
        peers = data.get("Peer") or {}
        if isinstance(peers, dict):
            for peer in peers.values():
                if not isinstance(peer, dict):
                    continue
                p_host = str(peer.get("HostName", "")).strip().lower()
                p_dns = str(peer.get("DNSName", "")).strip().lower()
                if p_host == target_lower or p_dns.startswith(f"{target_lower}."):
                    for ip in peer.get("TailscaleIPs") or []:
                        try:
                            return validate_tailscale_bind_host(str(ip), allow_loopback=False)
                        except ValueError:
                            continue

    # Fallback: read S3 session beacon written by the worker on boot
    if s3_syncer is not None and session_id:
        with tempfile.TemporaryDirectory(prefix="fp_beacon_") as td:
            local_beacon = Path(td) / f"{session_id}.json"
            try:
                s3_syncer.download_file(f"sessions/{session_id}.json", local_beacon)
                if local_beacon.is_file():
                    beacon = json.loads(local_beacon.read_text(encoding="utf-8"))
                    ip_val = str(beacon.get("tailscale_ip", "")).strip()
                    if ip_val:
                        return ip_val
            except Exception as exc:  # noqa: BLE001
                logger.debug("S3 session beacon lookup failed for %s: %s", session_id, exc)
    return None


class TailscaleWorkerClient:
    """Local proxy client talking to an ephemeral EC2 worker's TailscaleAgent over WireGuard."""

    def __init__(
        self,
        *,
        peer_ip: str | None = None,
        hostname: str | None = None,
        port: int = 8765,
        timeout_sec: float = 5.0,
        s3_syncer: S3WorkspaceSyncer | None = None,
        session_id: str | None = None,
    ) -> None:
        self._peer_ip = peer_ip
        self.hostname = hostname or (f"fp-gpu-{session_id}" if session_id else "")
        self.port = int(port)
        self.timeout_sec = float(timeout_sec)
        self._s3_syncer = s3_syncer
        self.session_id = session_id

    def resolve_peer_ip(self) -> str:
        if self._peer_ip:
            return self._peer_ip
        ip = discover_tailscale_peer_ip(
            self.hostname,
            s3_syncer=self._s3_syncer,
            session_id=self.session_id,
        )
        if not ip:
            raise ConnectionError(f"Could not discover Tailscale peer IP for {self.hostname!r}.")
        self._peer_ip = ip
        return ip

    @property
    def base_url(self) -> str:
        return f"http://{self.resolve_peer_ip()}:{self.port}"

    def get_telemetry(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/telemetry", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_latest_preview(self) -> bytes | None:
        req = urllib.request.Request(f"{self.base_url}/preview/latest", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def iter_log_lines(self, *, tail: int = 50, once: bool = False) -> Iterator[str]:
        qs = f"tail={int(tail)}&once={'1' if once else '0'}"
        req = urllib.request.Request(f"{self.base_url}/logs/stream?{qs}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("data: "):
                    yield line[6:]

    def request_cancel(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/cancel", method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def request_terminate(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/terminate", method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
