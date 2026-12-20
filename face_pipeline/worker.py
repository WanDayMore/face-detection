"""Headless polling worker daemon used by Google Colab Pro GPU and Local CPU runners."""

from __future__ import annotations

import socket
import subprocess
import time
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from rich.console import Console

from face_pipeline.dense.dataset_builder import (
    extract_dense_source_faceset,
    extract_dense_target_faceset,
)
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import InsightFaceDetector
from face_pipeline.stage1.pipeline import Stage1Runner, render_annotated_qa_video
from face_pipeline.stage2.faceset_exporter import AlignedFacesetExporter
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.storage import (
    JobQueue,
    JobSpec,
    JobTarget,
    JobType,
    TrainingConfig,
    WorkspaceManager,
)
from face_pipeline.training.trainer import LIAEUDTrainer

console = Console()
ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


def detect_gpu_name() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        lines = out.decode("utf-8", errors="ignore").strip().splitlines()
        return lines[0].strip() if lines and lines[0].strip() else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def _ensure_detector(
    ws: WorkspaceManager,
    device: Literal["auto", "cpu", "cuda"],
    custom_detector: Any | None,
) -> Any:
    if custom_detector is not None:
        return custom_detector
    det = InsightFaceDetector(model_registry=ModelRegistry(ws.models_dir), device=device)
    det.load()
    return det


def execute_pipeline_job(
    ws: WorkspaceManager,
    queue: JobQueue,
    job: JobSpec,
    *,
    device: Literal["auto", "cpu", "cuda"],
    on_progress: ProgressCallback,
    custom_detector: Any | None = None,
    custom_swapper: Any | None = None,
) -> JobSpec:
    """Shared execution dispatcher for both Colab/CLI `PipelineWorker` and local FastAPI `AppState`."""
    if job.job_type == JobType.STAGE1_TRACK:
        runner = Stage1Runner(ws, device=device, detector=custom_detector)
        idx = runner.run(
            project_id=job.project_id,
            config=job.stage1_config,
            job_id=job.job_id,
            progress_cb=on_progress,
        )
        return queue.complete_job(
            job,
            message=f"Tracked {len(idx.tracks)} face(s) across {idx.total_frames} frames",
        )

    if job.job_type == JobType.RENDER_QA:
        out = render_annotated_qa_video(
            ws,
            project_id=job.project_id,
            device=device,
            progress_cb=on_progress,
        )
        return queue.complete_job(job, message=f"Rendered QA video: {out.name}")

    if job.job_type == JobType.EXPORT_FACESET:
        exporter = AlignedFacesetExporter(ws, device=device)
        summary = exporter.run(
            project_id=job.project_id,
            config=job.faceset_config,
            progress_cb=on_progress,
        )
        total_crops = sum(item["count"] for item in summary.values())
        return queue.complete_job(
            job,
            message=f"Exported {total_crops} aligned crops across {len(summary)} track(s)",
        )

    if job.job_type == JobType.EXTRACT_DENSE_FACESET:
        cfg = job.training_config or TrainingConfig()
        parts: list[str] = []
        if job.source_dataset_id:
            det = _ensure_detector(ws, device, custom_detector)
            src_dir = extract_dense_source_faceset(
                ws,
                job.project_id,
                job.source_dataset_id,
                det,
                resolution=cfg.resolution,
                eye_mouth_weight=cfg.eye_mouth_weight,
                device=device,
            )
            parts.append(f"source:{src_dir.name}")
        if job.track_id is not None:
            dst_dir = extract_dense_target_faceset(
                ws,
                job.project_id,
                job.track_id,
                trim_window=job.trim_window,
                resolution=cfg.resolution,
                eye_mouth_weight=cfg.eye_mouth_weight,
                device=device,
                progress_cb=on_progress,
            )
            parts.append(f"target:{dst_dir.name}")
        if not parts:
            raise ValueError("EXTRACT_DENSE_FACESET requires source_dataset_id and/or track_id.")
        return queue.complete_job(job, message=f"Extracted dense facesets ({', '.join(parts)})")

    if job.job_type == JobType.TRAIN_LIAE_MODEL:
        cfg = job.training_config or TrainingConfig()
        run_id = job.training_run_id or f"run_{job.job_id}"
        track_id = job.track_id if job.track_id is not None else 1
        src_ds_id = job.source_dataset_id
        if not src_ds_id:
            raise ValueError("TRAIN_LIAE_MODEL job requires source_dataset_id.")

        src_dir = ws.dense_facesets_dir(job.project_id) / f"src_{src_ds_id}_{cfg.resolution}"
        dst_dir = ws.dense_facesets_dir(job.project_id) / f"dst_track_{track_id}_{cfg.resolution}"

        if not (src_dir / "dense_meta.json").is_file():
            det = _ensure_detector(ws, device, custom_detector)
            extract_dense_source_faceset(
                ws,
                job.project_id,
                src_ds_id,
                det,
                resolution=cfg.resolution,
                eye_mouth_weight=cfg.eye_mouth_weight,
                device=device,
            )
        if not (dst_dir / "dense_meta.json").is_file():
            extract_dense_target_faceset(
                ws,
                job.project_id,
                track_id,
                trim_window=job.trim_window,
                resolution=cfg.resolution,
                eye_mouth_weight=cfg.eye_mouth_weight,
                device=device,
                progress_cb=on_progress,
            )

        trainer = LIAEUDTrainer(ws, device=device)
        meta = trainer.train(
            project_id=job.project_id,
            run_id=run_id,
            src_faceset_dir=src_dir,
            dst_faceset_dir=dst_dir,
            track_id=track_id,
            source_dataset_id=src_ds_id,
            config=cfg,
            trim_window=job.trim_window,
            progress_cb=on_progress,
        )
        return queue.complete_job(
            job,
            message=(
                f"LIAE-UD run {meta.run_id} reached step {meta.current_step}/{meta.target_steps} "
                f"(Stage {meta.current_stage})"
            ),
        )

    if job.job_type == JobType.RENDER_MERGE_PREVIEW:
        runner_prev = Stage2Runner(
            ws, device=device, custom_swapper=custom_swapper, detector=custom_detector
        )
        previews = runner_prev.render_sample_merge_previews(
            project_id=job.project_id,
            assignments=job.swap_assignments or None,
            config=job.stage2_config,
            vfx_config=job.vfx_config,
            trim_window=job.trim_window,
        )
        return queue.complete_job(
            job,
            message=f"Rendered {len(previews)} sample merge preview frame(s)",
        )

    if job.job_type == JobType.STAGE2_SWAP:
        runner2 = Stage2Runner(
            ws, device=device, custom_swapper=custom_swapper, detector=custom_detector
        )
        out_mp4 = runner2.run(
            project_id=job.project_id,
            assignments=job.swap_assignments or None,
            config=job.stage2_config,
            vfx_config=job.vfx_config,
            trim_window=job.trim_window,
            job_id=job.job_id,
            progress_cb=on_progress,
        )
        return queue.complete_job(job, message=f"Swapped video ready: {out_mp4.name}")

    raise ValueError(f"Unsupported job type: {job.job_type}")


class PipelineWorker:
    """Polls a Drive-safe workspace `jobs/` queue, emits heartbeats, and executes resumable jobs."""

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        worker_id: str | None = None,
        target: JobTarget = JobTarget.COLAB,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        poll_interval_sec: float = 5.0,
        stale_timeout_sec: int = 180,
        detector: Any | None = None,
        custom_swapper: Any | None = None,
    ) -> None:
        self.ws = WorkspaceManager(workspace_root)
        self.queue = JobQueue(self.ws)
        self.target = target
        self.device = device
        self.poll_interval_sec = poll_interval_sec
        self.stale_timeout_sec = stale_timeout_sec
        self.gpu_name = detect_gpu_name() if device != "cpu" else None
        default_prefix = "colab" if target == JobTarget.COLAB else "local"
        self.worker_id = worker_id or f"{default_prefix}-{socket.gethostname()[:12]}-{uuid.uuid4().hex[:4]}"
        self._custom_detector = detector
        self._custom_swapper = custom_swapper

    def _beat(self, status: str = "idle", current_job_id: str | None = None) -> None:
        self.queue.write_heartbeat(
            worker_id=self.worker_id,
            target=self.target,
            device=self.device,
            gpu_name=self.gpu_name,
            status=status,
            current_job_id=current_job_id,
        )

    def execute_job(self, job: JobSpec) -> JobSpec:
        self._beat(status="busy", current_job_id=job.job_id)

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
            self._beat(status="busy", current_job_id=job.job_id)

        try:
            return execute_pipeline_job(
                self.ws,
                self.queue,
                job,
                device=self.device,
                on_progress=on_progress,
                custom_detector=self._custom_detector,
                custom_swapper=self._custom_swapper,
            )
        except Exception:  # noqa: BLE001 — Top-level worker isolation boundary
            err = traceback.format_exc()
            console.print(f"[red]Job {job.job_id} failed:[/red]\n{err}")
            return self.queue.fail_job(job, err)
        finally:
            self._beat(status="idle", current_job_id=None)

    def run_once(self) -> JobSpec | None:
        """Emit heartbeat, claim at most one matching pending job, execute it, and return result."""
        self._beat(status="idle")
        job = self.queue.claim_next(
            worker_id=self.worker_id,
            worker_target=self.target,
            worker_device=self.device,
            stale_timeout_sec=self.stale_timeout_sec,
        )
        if job is None:
            return None
        console.print(f"[cyan]Claimed {job.job_type.value} job {job.job_id} for project {job.project_id}[/cyan]")
        return self.execute_job(job)

    def run_forever(self) -> None:
        console.print(
            f"[bold green]Worker {self.worker_id}[/bold green] listening on [yellow]{self.ws.root}[/yellow] "
            f"(target={self.target.value}, device={self.device}, gpu={self.gpu_name or 'CPU'})"
        )
        try:
            while True:
                ran = self.run_once()
                if ran is None:
                    time.sleep(self.poll_interval_sec)
        except KeyboardInterrupt:
            console.print("[yellow]Worker shutting down gracefully...[/yellow]")
        finally:
            self._beat(status="offline")
