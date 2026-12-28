"""Shared FastAPI application state holding WorkspaceManager, JobQueue, local runner, and V4 AWS controller."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import Request

from face_pipeline.cloud.ec2_manager import (
    CapacityFallbackRequiredError,
    EC2ComputeManager,
)
from face_pipeline.cloud.preflight import run_aws_preflight
from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.cloud.tailscale_agent import TailscaleWorkerClient
from face_pipeline.config import AWSConfig, resolve_default_workspace
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import InsightFaceDetector
from face_pipeline.storage import (
    AWSConfigFile,
    AWSPreflightReport,
    AWSSessionState,
    JobQueue,
    JobSpec,
    JobTarget,
    WorkspaceManager,
    atomic_write_json,
    read_json_model,
)
from face_pipeline.storage.schemas import utc_now_iso
from face_pipeline.worker import execute_pipeline_job

logger = logging.getLogger(__name__)


def _read_env_var_with_windows_user_fallback(name: str) -> str:
    """Read an env var from process env, falling back to Windows HKCU\\Environment if set after server start."""
    val = os.environ.get(name, "").strip()
    if val or sys.platform != "win32":
        return val
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            reg_val, _ = winreg.QueryValueEx(key, name)
            return str(reg_val).strip()
    except OSError:
        return ""


class AppState:
    """Mutable control-plane state supporting local workspace management & ephemeral AWS EC2 orchestration."""

    def __init__(
        self,
        workspace_root: Path | str | None = None,
        detector_factory: Callable[[ModelRegistry], Any] | None = None,
        landmarker_factory: Callable[[ModelRegistry], Any] | None = None,
        swapper_factory: Callable[[], Any] | None = None,
        dfl_trainer_factory: Callable[[WorkspaceManager], Any] | None = None,
        voice_runner_factory: Callable[[WorkspaceManager], Any] | None = None,
        ec2_manager_factory: Callable[[AWSConfig], EC2ComputeManager] | None = None,
        s3_syncer_factory: Callable[[AWSConfig], S3WorkspaceSyncer] | None = None,
        tailscale_client_factory: Callable[[AWSSessionState, AWSConfig], TailscaleWorkerClient] | None = None,
        preflight_fn: Callable[[AWSConfig], AWSPreflightReport] | None = None,
    ) -> None:
        self._detector_factory = detector_factory
        self._landmarker_factory = landmarker_factory
        self._swapper_factory = swapper_factory
        self._dfl_trainer_factory = dfl_trainer_factory
        self._voice_runner_factory = voice_runner_factory
        self._ec2_manager_factory = ec2_manager_factory
        self._s3_syncer_factory = s3_syncer_factory
        self._tailscale_client_factory = tailscale_client_factory
        self._preflight_fn = preflight_fn

        self._cached_detector: Any | None = None
        self._worker_lock = threading.Lock()
        self._aws_lock = threading.Lock()
        self._s3_sync_lock = threading.Lock()
        self._last_s3_poll_mono: float = 0.0
        self._initial_s3_sync_done: bool = False
        self._local_worker_thread: threading.Thread | None = None
        self.ws: WorkspaceManager = WorkspaceManager(workspace_root or resolve_default_workspace())
        self.queue: JobQueue = JobQueue(self.ws)
        self.registry: ModelRegistry = ModelRegistry(self.ws.models_dir)
        self.download_status: dict[str, dict[str, Any]] = {}
        self.aws_config: AWSConfig = self.load_aws_config()
        self.aws_session: AWSSessionState = AWSSessionState(
            session_id="idle",
            status="stopped",
            region=self.aws_config.region,
            max_budget_php=self.aws_config.max_session_budget_php,
        )

    @property
    def aws_config_path(self) -> Path:
        return self.ws.root / "aws_config.json"

    def load_aws_config(self) -> AWSConfig:
        if self.aws_config_path.is_file():
            try:
                wrapper = read_json_model(self.aws_config_path, AWSConfigFile)
                return wrapper.config
            except (OSError, ValueError) as exc:
                logger.warning("Failed to load aws_config.json (%s); using defaults.", exc)
        return AWSConfig()

    def save_aws_config(self, cfg: AWSConfig) -> AWSConfig:
        wrapper = AWSConfigFile(config=cfg, updated_at=utc_now_iso())
        atomic_write_json(self.aws_config_path, wrapper)
        self.aws_config = cfg
        if self.aws_session.status in {"stopped", "terminated", "error"}:
            self.aws_session = self.aws_session.model_copy(
                update={
                    "region": cfg.region,
                    "max_budget_php": cfg.max_session_budget_php,
                    "updated_at": utc_now_iso(),
                }
            )
        return cfg

    def get_ec2_manager(self) -> EC2ComputeManager:
        if self._ec2_manager_factory is not None:
            return self._ec2_manager_factory(self.aws_config)
        return EC2ComputeManager(self.aws_config)

    def get_s3_syncer(self) -> S3WorkspaceSyncer:
        if self._s3_syncer_factory is not None:
            return self._s3_syncer_factory(self.aws_config)
        return S3WorkspaceSyncer(
            bucket=self.aws_config.s3_bucket,
            prefix=self.aws_config.s3_prefix,
            region=self.aws_config.region,
        )

    def get_tailscale_client(self) -> TailscaleWorkerClient | None:
        if self.aws_session.status not in {"booting", "running", "flushing"}:
            return None
        if self._tailscale_client_factory is not None:
            return self._tailscale_client_factory(self.aws_session, self.aws_config)
        return TailscaleWorkerClient(
            peer_ip=self.aws_session.tailscale_ip,
            hostname=self.aws_session.tailscale_hostname,
            port=self.aws_config.tailscale_agent_port,
            s3_syncer=self.get_s3_syncer() if self.aws_config.s3_bucket else None,
            session_id=self.aws_session.session_id,
        )

    def run_aws_preflight(self) -> AWSPreflightReport:
        if self._preflight_fn is not None:
            return self._preflight_fn(self.aws_config)
        return run_aws_preflight(self.aws_config)

    def prestage_and_launch_aws(
        self,
        *,
        project_id: str | None = None,
        source_dataset_id: str | None = None,
        extra_workspace_rel_paths: list[str] | None = None,
        voice_ids: list[str] | None = None,
        dfl_pretrained_keys: list[str] | None = None,
        instance_type_override: str | None = None,
        market_type_override: Literal["spot", "on_demand"] | None = None,
        allow_silent_fallback: bool | None = None,
        dry_run: bool = False,
    ) -> AWSSessionState:
        """Pre-Stage-Before-Boot to S3 at ₱0, then launch an ephemeral GPU instance."""
        with self._aws_lock:
            cfg = self.aws_config
            if not cfg.s3_bucket.strip():
                raise ValueError("AWS S3 bucket must be configured before launching EC2.")
            if cfg.max_session_budget_php <= 0:
                raise ValueError("AWS max_session_budget_php must be greater than 0.")
            if self.aws_session.status in {"booting", "running"} and self.aws_session.instance_id:
                return self.aws_session

            self.aws_session = self.aws_session.model_copy(
                update={
                    "status": "prestaging",
                    "region": cfg.region,
                    "termination_reason": None,
                    "updated_at": utc_now_iso(),
                }
            )
            try:
                syncer = self.get_s3_syncer()
                eff_pt_keys = list(dfl_pretrained_keys or [])
                for k in self._collect_dfl_pretrained_keys_from_pending(project_id):
                    if k not in eff_pt_keys:
                        eff_pt_keys.append(k)
                if project_id and project_id != "__voice_library__":
                    syncer.prestage_project_for_aws(
                        self.ws,
                        project_id,
                        source_dataset_id=source_dataset_id,
                        extra_workspace_rel_paths=extra_workspace_rel_paths,
                        voice_ids=voice_ids,
                        dfl_pretrained_keys=eff_pt_keys,
                    )
                else:
                    if voice_ids:
                        for vid in voice_ids:
                            vdir = self.ws.voice_model_dir(vid)
                            if vdir.is_dir():
                                syncer.sync_dir_to_s3(vdir, f"models_cache/voice_library/{vid}")
                    for pt_key in eff_pt_keys:
                        pt_dir = self.ws.models_dir / "dfl_pretrained" / Path(pt_key).name
                        if pt_dir.is_dir():
                            syncer.sync_dir_to_s3(pt_dir, f"models_cache/dfl_pretrained/{Path(pt_key).name}")
                if self.ws.jobs_dir.is_dir():
                    syncer.sync_dir_to_s3(self.ws.jobs_dir, "jobs")

                ts_key = _read_env_var_with_windows_user_fallback(cfg.tailscale_auth_key_env)
                ec2_mgr = self.get_ec2_manager()
                launched = ec2_mgr.launch_session(
                    project_id=project_id,
                    tailscale_auth_key=ts_key,
                    instance_type_override=instance_type_override,
                    market_type_override=market_type_override,
                    allow_silent_fallback=allow_silent_fallback,
                    dry_run=dry_run,
                )
                self.aws_session = launched
                return launched
            except CapacityFallbackRequiredError:
                self.aws_session = self.aws_session.model_copy(
                    update={
                        "status": "stopped",
                        "termination_reason": None,
                        "updated_at": utc_now_iso(),
                    }
                )
                raise
            except Exception as exc:
                self.aws_session = self.aws_session.model_copy(
                    update={
                        "status": "error",
                        "termination_reason": str(exc)[:300],
                        "updated_at": utc_now_iso(),
                    }
                )
                raise

    def download_training_run_artifacts(
        self,
        project_id: str,
        run_id: str,
        *,
        include_aligned: bool = True,
        include_checkpoint: bool = True,
    ) -> dict[str, Any]:
        """On-demand pull of S3 `aligned_cache.tar` (unpacked) and/or `dfl_workspace/model/` to local workspace."""
        import tarfile

        if not self.aws_config.s3_bucket.strip():
            raise ValueError("AWS S3 bucket is not configured.")
        syncer = self.get_s3_syncer()
        run_dir = self.ws.training_run_dir(project_id, run_id)
        dfl_ws = run_dir / "dfl_workspace"
        dfl_ws.mkdir(parents=True, exist_ok=True)
        s3_run_prefix = f"projects/{project_id}/training_runs/{run_id}"

        downloaded_files = 0
        bytes_transferred = 0
        aligned_unpacked = False

        # Always pull latest lightweight metadata, metrics, and previews
        lw = syncer.pull_lightweight_results(
            self.ws, project_id, training_run_id=run_id, include_final_videos=False
        )
        downloaded_files += lw.downloaded
        bytes_transferred += lw.bytes_transferred

        if include_aligned:
            remote_ws = syncer.list_remote_objects(f"{s3_run_prefix}/dfl_workspace")
            tar_full_key = syncer.s3_key(f"{s3_run_prefix}/dfl_workspace/aligned_cache.tar")
            if tar_full_key in remote_ws:
                rsize, retag = remote_ws[tar_full_key]
                tar_local = dfl_ws / "aligned_cache.tar"
                did_dl, nb = syncer.download_file(
                    f"{s3_run_prefix}/dfl_workspace/aligned_cache.tar",
                    tar_local,
                    expected_size=rsize,
                    expected_etag=retag,
                )
                if did_dl:
                    downloaded_files += 1
                    bytes_transferred += nb
                if tar_local.is_file():
                    base_resolved = dfl_ws.resolve()
                    with tarfile.open(tar_local, "r") as tf:
                        for member in tf.getmembers():
                            dest = (dfl_ws / member.name).resolve()
                            if not str(dest).startswith(str(base_resolved)):
                                raise ValueError(f"Blocked unsafe tar member: {member.name}")
                            tf.extract(member, dfl_ws)
                    aligned_unpacked = True

        if include_checkpoint:
            ck = syncer.sync_s3_to_dir(
                f"{s3_run_prefix}/dfl_workspace/model",
                dfl_ws / "model",
            )
            downloaded_files += ck.downloaded
            bytes_transferred += ck.bytes_transferred

        src_aligned_count = (
            sum(1 for _ in (dfl_ws / "data_src" / "aligned").glob("*.jpg"))
            if (dfl_ws / "data_src" / "aligned").is_dir()
            else 0
        )
        dst_aligned_count = (
            sum(1 for _ in (dfl_ws / "data_dst" / "aligned").glob("*.jpg"))
            if (dfl_ws / "data_dst" / "aligned").is_dir()
            else 0
        )
        model_files = (
            sorted(p.name for p in (dfl_ws / "model").iterdir() if p.is_file())
            if (dfl_ws / "model").is_dir()
            else []
        )
        return {
            "ok": True,
            "run_id": run_id,
            "local_dfl_workspace": str(dfl_ws),
            "downloaded_files": downloaded_files,
            "bytes_transferred": bytes_transferred,
            "aligned_unpacked": aligned_unpacked,
            "src_aligned_count": src_aligned_count,
            "dst_aligned_count": dst_aligned_count,
            "model_file_count": len(model_files),
        }

    @staticmethod
    def _collect_extra_workspace_files_for_job(job: JobSpec) -> list[str]:
        extras: list[str] = []
        for assign in job.swap_assignments or []:
            mp = (assign.trained_model_path or "").replace("\\", "/").lstrip("/")
            if mp.startswith(("models_cache/dfm_library/", "projects/")) and mp not in extras:
                extras.append(mp)
        return extras

    @staticmethod
    def _collect_voice_ids_for_job(job: JobSpec) -> list[str]:
        vids: list[str] = []
        if job.voice_id:
            vids.append(job.voice_id)
        if job.voice_convert_config and job.voice_convert_config.voice_id not in vids:
            vids.append(job.voice_convert_config.voice_id)
        return vids

    @staticmethod
    def _collect_dfl_pretrained_keys_for_job(job: JobSpec) -> list[str]:
        keys: list[str] = []
        if job.training_config and job.training_config.pretrained_model:
            pt = job.training_config.pretrained_model.strip()
            if pt and pt != "scratch" and not pt.startswith("finetune:"):
                keys.append(pt)
        return keys

    def _collect_dfl_pretrained_keys_from_pending(self, project_id: str | None) -> list[str]:
        keys: list[str] = []
        for j in self.queue.list_jobs():
            if j.status.value != "pending" or j.target != JobTarget.AWS:
                continue
            if project_id and j.project_id != project_id:
                continue
            for k in self._collect_dfl_pretrained_keys_for_job(j):
                if k not in keys:
                    keys.append(k)
        return keys

    def dispatch_or_sync_aws_job(self, job: JobSpec) -> None:
        """Sync newly queued AWS job/inputs to S3 and auto-launch EC2 Spot if configured."""
        if (
            job.target != JobTarget.AWS
            or not self.aws_config.enabled
            or not self.aws_config.s3_bucket.strip()
        ):
            return
        extra_files = self._collect_extra_workspace_files_for_job(job)
        voice_ids = self._collect_voice_ids_for_job(job)
        dfl_pt_keys = self._collect_dfl_pretrained_keys_for_job(job)
        if self.aws_session.status in {"booting", "running"} and self.aws_session.instance_id:
            syncer = self.get_s3_syncer()
            if job.project_id and job.project_id != "__voice_library__":
                syncer.prestage_project_for_aws(
                    self.ws,
                    job.project_id,
                    source_dataset_id=job.source_dataset_id,
                    extra_workspace_rel_paths=extra_files,
                    voice_ids=voice_ids,
                    dfl_pretrained_keys=dfl_pt_keys,
                )
            elif voice_ids:
                for vid in voice_ids:
                    vdir = self.ws.voice_model_dir(vid)
                    if vdir.is_dir():
                        syncer.sync_dir_to_s3(vdir, f"models_cache/voice_library/{vid}")
            pending_f = self.ws.jobs_dir / "pending" / f"{job.job_id}.json"
            if pending_f.is_file():
                syncer.upload_file(pending_f, f"jobs/pending/{job.job_id}.json")
            return
        if self.aws_config.auto_launch_ec2:
            self.prestage_and_launch_aws(
                project_id=job.project_id,
                source_dataset_id=job.source_dataset_id,
                extra_workspace_rel_paths=extra_files,
                voice_ids=voice_ids,
                dfl_pretrained_keys=dfl_pt_keys,
            )
            return
        # Even when auto_launch_ec2 is off, sync the pending job + inputs to S3 so any active worker sees it
        syncer = self.get_s3_syncer()
        if job.project_id and job.project_id != "__voice_library__":
            syncer.prestage_project_for_aws(
                self.ws,
                job.project_id,
                source_dataset_id=job.source_dataset_id,
                extra_workspace_rel_paths=extra_files,
                voice_ids=voice_ids,
                dfl_pretrained_keys=dfl_pt_keys,
            )
        elif voice_ids:
            for vid in voice_ids:
                vdir = self.ws.voice_model_dir(vid)
                if vdir.is_dir():
                    syncer.sync_dir_to_s3(vdir, f"models_cache/voice_library/{vid}")
        pending_f = self.ws.jobs_dir / "pending" / f"{job.job_id}.json"
        if pending_f.is_file():
            syncer.upload_file(pending_f, f"jobs/pending/{job.job_id}.json")

    def sync_s3_queue_and_runs_throttled(self, min_interval_sec: float = 4.0) -> None:
        """Pull updated AWS job states & lightweight DFL run progress from S3 into local workspace."""
        if not self.aws_config.enabled or not self.aws_config.s3_bucket.strip():
            return
        now_mono = time.monotonic()
        if (now_mono - self._last_s3_poll_mono) < min_interval_sec:
            return
        has_active_session = self.aws_session.status in {"booting", "running", "flushing"}
        aws_jobs = [
            j
            for j in self.queue.list_jobs()
            if j.target == JobTarget.AWS and j.status.value in {"pending", "running"}
        ]
        is_initial_sync = not self._initial_s3_sync_done
        if not has_active_session and not aws_jobs and not is_initial_sync:
            return
        if not self._s3_sync_lock.acquire(blocking=False):
            return

        self._last_s3_poll_mono = now_mono
        self._initial_s3_sync_done = True
        try:
            syncer = self.get_s3_syncer()
            prev_done_ids = {
                p.stem
                for folder in ("completed", "failed")
                if (self.ws.jobs_dir / folder).is_dir()
                for p in (self.ws.jobs_dir / folder).glob("*.json")
            }
            for folder in ("running", "completed", "failed"):
                syncer.sync_s3_to_dir(f"jobs/{folder}", self.ws.jobs_dir / folder)

            # Prune local pending/running duplicates once a job advances in S3
            done_ids = {
                p.stem
                for folder in ("completed", "failed")
                if (self.ws.jobs_dir / folder).is_dir()
                for p in (self.ws.jobs_dir / folder).glob("*.json")
            }
            running_ids = {
                p.stem
                for p in (self.ws.jobs_dir / "running").glob("*.json")
            } if (self.ws.jobs_dir / "running").is_dir() else set()

            pending_dir = self.ws.jobs_dir / "pending"
            if pending_dir.is_dir():
                for jid in done_ids | running_ids:
                    (pending_dir / f"{jid}.json").unlink(missing_ok=True)
            running_dir = self.ws.jobs_dir / "running"
            if running_dir.is_dir():
                for jid in done_ids:
                    (running_dir / f"{jid}.json").unlink(missing_ok=True)

            # Pull lightweight run progress / Stage 1 & 2 outputs for active AND newly completed AWS jobs
            newly_done_ids = done_ids - prev_done_ids
            touched_projects: set[tuple[str, str | None]] = {
                (j.project_id, j.training_run_id)
                for j in aws_jobs
                if j.project_id and j.project_id != "__voice_library__"
            }
            touched_voices: set[str] = {j.voice_id for j in aws_jobs if j.voice_id}
            stage2_completed_projects: set[str] = set()
            if newly_done_ids:
                for j in self.queue.list_jobs():
                    if j.job_id in newly_done_ids:
                        if j.project_id and j.project_id != "__voice_library__":
                            touched_projects.add((j.project_id, j.training_run_id))
                        if j.voice_id:
                            touched_voices.add(j.voice_id)
                        if j.job_type.value == "stage2_swap":
                            stage2_completed_projects.add(j.project_id)
            for pid, rid in touched_projects:
                syncer.pull_lightweight_results(
                    self.ws,
                    pid,
                    training_run_id=rid,
                    include_final_videos=(pid in stage2_completed_projects),
                )
            for vid in touched_voices:
                syncer.sync_s3_to_dir(
                    f"models_cache/voice_library/{vid}",
                    self.ws.voice_model_dir(vid),
                    exclude_segments=frozenset({"dataset_raw", "dataset_clean"}),
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Throttled S3 queue/run sync skipped: %s", exc)
        finally:
            self._s3_sync_lock.release()

    def get_aws_status(self) -> AWSSessionState:
        """Return live EC2 session state enriched with EC2 state, S3 sync, PHP/USD cost & Tailscale GPU telemetry."""
        self.sync_s3_queue_and_runs_throttled()
        session = self.aws_session
        if session.instance_id and session.status in {"booting", "running", "flushing"}:
            ec2_mgr = self.get_ec2_manager()
            session = ec2_mgr.refresh_session_cost(session)
            ec2_state = ec2_mgr.describe_instance_state(session.instance_id)
            if ec2_state == "running" and session.status == "booting":
                session = session.model_copy(update={"status": "running"})
            elif ec2_state in {"shutting-down", "terminated", "stopped"}:
                self.sync_s3_queue_and_runs_throttled(min_interval_sec=0.0)
                session = session.model_copy(
                    update={
                        "status": "terminated",
                        "active_job_id": None,
                        "termination_reason": session.termination_reason or f"ec2_{ec2_state}",
                    }
                )
                self.aws_session = session
                return self.aws_session

            ts_client = self.get_tailscale_client()
            if ts_client is not None:
                try:
                    t0 = time.perf_counter()
                    telem = ts_client.get_telemetry()
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    session = session.model_copy(
                        update={
                            "status": telem.get("status", "running"),
                            "tailscale_ip": ts_client._peer_ip or session.tailscale_ip,
                            "tailscale_latency_ms": latency_ms,
                            "gpu_util_pct": telem.get("gpu_util_pct", session.gpu_util_pct),
                            "vram_used_mb": telem.get("vram_used_mb", session.vram_used_mb),
                            "vram_total_mb": telem.get("vram_total_mb", session.vram_total_mb),
                            "gpu_temp_c": telem.get("gpu_temp_c", session.gpu_temp_c),
                            "gpu_power_w": telem.get("gpu_power_w", session.gpu_power_w),
                            "active_job_id": telem.get("active_job_id", session.active_job_id),
                        }
                    )
                except Exception as exc:  # noqa: BLE001 — Instance may still be booting
                    logger.debug("Tailscale telemetry poll unavailable yet: %s", exc)
            self.aws_session = session
        return self.aws_session

    def cancel_and_terminate_aws(self, reason: str = "user_cancel") -> dict[str, Any]:
        """Request graceful checkpoint over Tailscale, then terminate EC2 & delete CloudWatch alarm."""
        with self._aws_lock:
            ts_client = self.get_tailscale_client()
            cancel_sent = False
            if ts_client is not None:
                try:
                    ts_client.request_cancel()
                    cancel_sent = True
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Tailscale /cancel unavailable during terminate: %s", exc)

            iid = self.aws_session.instance_id
            term_result: dict[str, Any] = {}
            if iid:
                ec2_mgr = self.get_ec2_manager()
                term_result = ec2_mgr.terminate_instance(iid, reason=reason)

            self.aws_session = self.aws_session.model_copy(
                update={
                    "status": "terminated",
                    "termination_reason": reason,
                    "active_job_id": None,
                    "updated_at": utc_now_iso(),
                }
            )
            return {
                "ok": True,
                "cancel_sent": cancel_sent,
                "instance_id": iid,
                "termination": term_result,
                "session": self.aws_session.model_dump(),
            }

    def cleanup_aws_orphans(self) -> list[str]:
        ec2_mgr = self.get_ec2_manager()
        active_set = (
            {self.aws_session.instance_id}
            if (self.aws_session.instance_id and self.aws_session.status in {"booting", "running"})
            else set()
        )
        return ec2_mgr.cleanup_orphans(exclude_instance_ids=active_set)

    def set_workspace(self, new_root: Path | str) -> WorkspaceManager:
        path = Path(new_root).expanduser().resolve()
        self.ws = WorkspaceManager(path)
        self.queue = JobQueue(self.ws)
        self.registry = ModelRegistry(self.ws.models_dir)
        self._cached_detector = None
        self.aws_config = self.load_aws_config()
        return self.ws

    def get_detector(self) -> Any:
        if self._cached_detector is not None:
            return self._cached_detector
        if self._detector_factory is not None:
            self._cached_detector = self._detector_factory(self.registry)
            return self._cached_detector
        det = InsightFaceDetector(model_registry=self.registry, device="cpu")
        det.load()
        self._cached_detector = det
        return det

    def get_custom_swapper(self) -> Any | None:
        return self._swapper_factory() if self._swapper_factory else None

    def _run_local_job(self, job: JobSpec) -> JobSpec:
        worker_id = "local-api-cpu"
        self.queue.write_heartbeat(worker_id, JobTarget.LOCAL, "cpu", status="busy", current_job_id=job.job_id)

        def on_progress(
            pct: float,
            cur_chunk: int,
            total_chunks: int,
            processed: int,
            total: int,
            fps: float,
            msg: str,
        ) -> None:
            self.queue.update_progress(
                job,
                progress=pct,
                current_chunk=cur_chunk,
                total_chunks=total_chunks,
                processed_frames=processed,
                total_frames=total,
                fps=fps,
                message=msg,
            )
            self.queue.write_heartbeat(worker_id, JobTarget.LOCAL, "cpu", status="busy", current_job_id=job.job_id)

        try:
            det = self._detector_factory(self.registry) if self._detector_factory else None
            custom_sw = self._swapper_factory() if self._swapper_factory else None
            custom_dfl = self._dfl_trainer_factory(self.ws) if self._dfl_trainer_factory else None
            custom_vr = self._voice_runner_factory(self.ws) if self._voice_runner_factory else None
            return execute_pipeline_job(
                self.ws,
                self.queue,
                job,
                device="cpu",
                on_progress=on_progress,
                custom_detector=det,
                custom_swapper=custom_sw,
                custom_dfl_trainer=custom_dfl,
                custom_voice_runner=custom_vr,
            )
        except Exception as exc:  # noqa: BLE001 — Background worker isolation
            return self.queue.fail_job(job, str(exc))
        finally:
            self.queue.write_heartbeat(worker_id, JobTarget.LOCAL, "cpu", status="idle", current_job_id=None)

    def drain_local_jobs_background(self) -> None:
        """Start a daemon thread (if not already running) to process all pending LOCAL jobs."""
        with self._worker_lock:
            if self._local_worker_thread is not None and self._local_worker_thread.is_alive():
                return

            def _loop() -> None:
                while True:
                    claimed = self.queue.claim_next("local-api-cpu", JobTarget.LOCAL, "cpu")
                    if claimed is None:
                        break
                    self._run_local_job(claimed)

            t = threading.Thread(target=_loop, name="local-cpu-job-runner", daemon=True)
            self._local_worker_thread = t
            t.start()


def get_state(request: Request) -> AppState:
    return request.app.state.pipeline
