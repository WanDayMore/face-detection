"""Drive-safe file-based job queue with worker heartbeats and stale-job recovery."""

from __future__ import annotations

import logging
import os
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .schemas import JobSpec, JobStatus, JobTarget, WorkerHeartbeat, utc_now_iso
from .workspace import WorkspaceManager, atomic_write_json, read_json_model

logger = logging.getLogger(__name__)


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class JobQueue:
    """Coordinates jobs between the Local Control Plane and Colab/Local workers."""

    def __init__(self, workspace: WorkspaceManager) -> None:
        self.ws = workspace

    def _dir_for_status(self, status: JobStatus) -> Path:
        if status == JobStatus.PENDING:
            return self.ws.jobs_dir / "pending"
        if status == JobStatus.RUNNING:
            return self.ws.jobs_dir / "running"
        if status == JobStatus.COMPLETED:
            return self.ws.jobs_dir / "completed"
        return self.ws.jobs_dir / "failed"

    def _job_path(self, job_id: str, status: JobStatus) -> Path:
        return self._dir_for_status(status) / f"{job_id}.json"

    def find_job_path(self, job_id: str) -> tuple[Path, JobStatus] | None:
        # Terminal states take precedence if a Windows/Drive unlink lags briefly
        for st in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.RUNNING, JobStatus.PENDING):
            path = self._job_path(job_id, st)
            if path.is_file():
                return path, st
        return None

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        if not path.exists():
            return
        for attempt in range(6):
            try:
                path.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                time.sleep(0.025 * (attempt + 1))
            except OSError:
                return

    def enqueue(self, job: JobSpec) -> JobSpec:
        job.status = JobStatus.PENDING
        job.updated_at = utc_now_iso()
        atomic_write_json(self._job_path(job.job_id, JobStatus.PENDING), job)
        return job

    def create_and_enqueue(self, **kwargs) -> JobSpec:
        job_id = kwargs.pop("job_id", f"job_{uuid.uuid4().hex[:10]}")
        spec = JobSpec(job_id=job_id, **kwargs)
        return self.enqueue(spec)

    def get_job(self, job_id: str) -> JobSpec | None:
        for _ in range(3):
            found = self.find_job_path(job_id)
            if not found:
                return None
            path, _ = found
            try:
                return read_json_model(path, JobSpec)
            except FileNotFoundError:
                # Job transitioned between pending/running/completed concurrently; re-lookup
                continue
        return None

    def list_jobs(self, project_id: str | None = None) -> list[JobSpec]:
        jobs: list[JobSpec] = []
        for folder in ("running", "pending", "completed", "failed"):
            d = self.ws.jobs_dir / folder
            if not d.exists():
                continue
            for fp in d.glob("*.json"):
                if fp.name.startswith("."):
                    continue
                try:
                    j = read_json_model(fp, JobSpec)
                    if project_id is None or j.project_id == project_id:
                        jobs.append(j)
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping unreadable job file %s: %s", fp, exc)
                    continue
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def claim_next(
        self,
        worker_id: str,
        worker_target: JobTarget,
        worker_device: str,
        stale_timeout_sec: int = 180,
    ) -> JobSpec | None:
        """Recover stale running jobs, then atomically claim the oldest matching pending job."""
        self.requeue_stale_jobs(stale_timeout_sec=stale_timeout_sec)

        pending_dir = self.ws.jobs_dir / "pending"
        candidates: list[tuple[str, Path, JobSpec]] = []
        for fp in pending_dir.glob("*.json"):
            if fp.name.startswith("."):
                continue
            try:
                job = read_json_model(fp, JobSpec)
            except (OSError, ValueError) as exc:
                logger.debug("Skipping unreadable pending job %s: %s", fp, exc)
                continue
            if job.target not in (JobTarget.ANY, worker_target):
                continue
            candidates.append((job.created_at, fp, job))

        candidates.sort(key=lambda item: item[0])
        for _, src_path, job in candidates:
            dst_path = self._job_path(job.job_id, JobStatus.RUNNING)
            moved = False
            for attempt in range(6):
                try:
                    os.replace(src_path, dst_path)
                    moved = True
                    break
                except PermissionError:
                    time.sleep(0.025 * (attempt + 1))
                except OSError:
                    break
            if not moved:
                continue
            job.status = JobStatus.RUNNING
            job.worker_id = worker_id
            job.worker_device = worker_device
            job.started_at = job.started_at or utc_now_iso()
            job.updated_at = utc_now_iso()
            job.message = f"Claimed by {worker_id} ({worker_device})"
            atomic_write_json(dst_path, job)
            return job
        return None

    def claim_job(
        self,
        job_id: str,
        *,
        worker_id: str,
        worker_device: str,
    ) -> JobSpec | None:
        """Atomically claim a specific pending job by ID (used for prioritized AWS batch chaining)."""
        src_path = self._job_path(job_id, JobStatus.PENDING)
        if not src_path.is_file():
            return None
        try:
            job = read_json_model(src_path, JobSpec)
        except (OSError, ValueError):
            return None
        dst_path = self._job_path(job_id, JobStatus.RUNNING)
        moved = False
        for attempt in range(6):
            try:
                os.replace(src_path, dst_path)
                moved = True
                break
            except PermissionError:
                time.sleep(0.025 * (attempt + 1))
            except OSError:
                return None
        if not moved:
            return None
        job.status = JobStatus.RUNNING
        job.worker_id = worker_id
        job.worker_device = worker_device
        job.started_at = job.started_at or utc_now_iso()
        job.updated_at = utc_now_iso()
        job.message = f"Claimed by {worker_id} ({worker_device})"
        atomic_write_json(dst_path, job)
        return job

    def update_progress(
        self,
        job: JobSpec,
        *,
        progress: float | None = None,
        current_chunk: int | None = None,
        total_chunks: int | None = None,
        processed_frames: int | None = None,
        total_frames: int | None = None,
        fps: float | None = None,
        message: str | None = None,
    ) -> JobSpec:
        if progress is not None:
            job.progress = max(0.0, min(1.0, progress))
        if current_chunk is not None:
            job.current_chunk = current_chunk
        if total_chunks is not None:
            job.total_chunks = total_chunks
        if processed_frames is not None:
            job.processed_frames = processed_frames
        if total_frames is not None:
            job.total_frames = total_frames
        if fps is not None:
            job.fps = round(fps, 2)
        if message is not None:
            job.message = message
        job.updated_at = utc_now_iso()
        atomic_write_json(self._job_path(job.job_id, JobStatus.RUNNING), job)
        return job

    def requeue_job(self, job: JobSpec, message: str = "Paused for resume from checkpoint") -> JobSpec:
        """Atomically move a running job back to `pending` so the next worker resumes from its S3 checkpoint."""
        src = self._job_path(job.job_id, JobStatus.RUNNING)
        dst = self._job_path(job.job_id, JobStatus.PENDING)
        job.status = JobStatus.PENDING
        job.worker_id = None
        job.message = message
        job.updated_at = utc_now_iso()
        atomic_write_json(dst, job)
        self._safe_unlink(src)
        return job

    def complete_job(self, job: JobSpec, message: str = "Completed") -> JobSpec:
        src = self._job_path(job.job_id, JobStatus.RUNNING)
        dst = self._job_path(job.job_id, JobStatus.COMPLETED)
        job.status = JobStatus.COMPLETED
        job.progress = 1.0
        job.message = message
        job.completed_at = utc_now_iso()
        job.updated_at = job.completed_at
        atomic_write_json(dst, job)
        self._safe_unlink(src)
        return job

    def fail_job(self, job: JobSpec, error: str) -> JobSpec:
        src = self._job_path(job.job_id, JobStatus.RUNNING)
        dst = self._job_path(job.job_id, JobStatus.FAILED)
        job.status = JobStatus.FAILED
        job.error = error
        job.message = f"Failed: {error.splitlines()[-1] if error else 'Unknown error'}"
        job.completed_at = utc_now_iso()
        job.updated_at = job.completed_at
        atomic_write_json(dst, job)
        self._safe_unlink(src)
        return job

    def cancel_job(self, job_id: str) -> JobSpec | None:
        found = self.find_job_path(job_id)
        if not found:
            return None
        path, status = found
        job = read_json_model(path, JobSpec)
        if status in (JobStatus.COMPLETED, JobStatus.FAILED):
            return job
        job.status = JobStatus.CANCELLED
        job.message = "Cancelled by user"
        job.completed_at = utc_now_iso()
        job.updated_at = job.completed_at
        dst = self._job_path(job.job_id, JobStatus.FAILED)
        atomic_write_json(dst, job)
        if path.exists() and path != dst:
            try:
                path.unlink()
            except OSError:
                pass
        return job

    def requeue_stale_jobs(self, stale_timeout_sec: int = 180) -> list[str]:
        """Requeue running jobs whose last heartbeat/update exceeded stale_timeout_sec."""
        requeued: list[str] = []
        now = datetime.now(timezone.utc)
        running_dir = self.ws.jobs_dir / "running"
        for fp in running_dir.glob("*.json"):
            if fp.name.startswith("."):
                continue
            try:
                job = read_json_model(fp, JobSpec)
                age = (now - _parse_iso(job.updated_at)).total_seconds()
            except (OSError, ValueError) as exc:
                logger.debug("Skipping unreadable running job %s: %s", fp, exc)
                continue
            if age > stale_timeout_sec:
                job.status = JobStatus.PENDING
                job.worker_id = None
                job.message = f"Requeued after stale worker timeout ({int(age)}s); will resume from checkpoint"
                job.updated_at = utc_now_iso()
                dst = self._job_path(job.job_id, JobStatus.PENDING)
                atomic_write_json(dst, job)
                try:
                    fp.unlink()
                except OSError:
                    pass
                requeued.append(job.job_id)
        return requeued

    # --- Worker Heartbeats ---

    def write_heartbeat(
        self,
        worker_id: str,
        target: JobTarget,
        device: str,
        gpu_name: str | None = None,
        status: str = "idle",
        current_job_id: str | None = None,
    ) -> WorkerHeartbeat:
        hb = WorkerHeartbeat(
            worker_id=worker_id,
            target=target,
            hostname=socket.gethostname(),
            device=device,
            gpu_name=gpu_name,
            status=status,  # type: ignore[arg-type]
            current_job_id=current_job_id,
        )
        atomic_write_json(self.ws.workers_dir / f"{worker_id}.json", hb)
        return hb

    def list_workers(self, online_threshold_sec: int = 60) -> list[dict]:
        """Return worker heartbeats enriched with an `online` boolean."""
        now = datetime.now(timezone.utc)
        workers: list[dict] = []
        if not self.ws.workers_dir.exists():
            return workers
        for fp in sorted(self.ws.workers_dir.glob("*.json")):
            if fp.name.startswith("."):
                continue
            try:
                hb = read_json_model(fp, WorkerHeartbeat)
                age = (now - _parse_iso(hb.updated_at)).total_seconds()
                item = hb.model_dump()
                item["age_sec"] = round(age, 1)
                item["online"] = age <= online_threshold_sec and hb.status != "offline"
                workers.append(item)
            except (OSError, ValueError) as exc:
                logger.debug("Skipping unreadable heartbeat %s: %s", fp, exc)
                continue
        return workers
