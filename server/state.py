"""Shared FastAPI application state holding active WorkspaceManager, JobQueue, and local background runner."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Request

from face_pipeline.config import resolve_default_workspace
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import InsightFaceDetector
from face_pipeline.storage import (
    JobQueue,
    JobSpec,
    JobTarget,
    WorkspaceManager,
)
from face_pipeline.worker import execute_pipeline_job


class AppState:
    """Mutable control-plane state supporting runtime workspace switching (Local <-> Google Drive)."""

    def __init__(
        self,
        workspace_root: Path | str | None = None,
        detector_factory: Callable[[ModelRegistry], Any] | None = None,
        swapper_factory: Callable[[], Any] | None = None,
        dfl_trainer_factory: Callable[[WorkspaceManager], Any] | None = None,
    ) -> None:
        self._detector_factory = detector_factory
        self._swapper_factory = swapper_factory
        self._dfl_trainer_factory = dfl_trainer_factory
        self._cached_detector: Any | None = None
        self._worker_lock = threading.Lock()
        self._local_worker_thread: threading.Thread | None = None
        self.ws: WorkspaceManager = WorkspaceManager(workspace_root or resolve_default_workspace())
        self.queue: JobQueue = JobQueue(self.ws)
        self.registry: ModelRegistry = ModelRegistry(self.ws.models_dir)
        self.download_status: dict[str, dict[str, Any]] = {}

    def set_workspace(self, new_root: Path | str) -> WorkspaceManager:
        path = Path(new_root).expanduser().resolve()
        self.ws = WorkspaceManager(path)
        self.queue = JobQueue(self.ws)
        self.registry = ModelRegistry(self.ws.models_dir)
        self._cached_detector = None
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
            return execute_pipeline_job(
                self.ws,
                self.queue,
                job,
                device="cpu",
                on_progress=on_progress,
                custom_detector=det,
                custom_swapper=custom_sw,
                custom_dfl_trainer=custom_dfl,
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
