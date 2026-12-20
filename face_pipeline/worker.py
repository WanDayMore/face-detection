"""Headless polling worker daemon used by Google Colab Pro GPU and Local CPU runners."""

from __future__ import annotations

import socket
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from typing import Literal

from rich.console import Console

from face_pipeline.stage1.pipeline import Stage1Runner, render_annotated_qa_video
from face_pipeline.stage2.faceset_exporter import AlignedFacesetExporter
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.storage import (
    JobQueue,
    JobSpec,
    JobTarget,
    JobType,
    WorkspaceManager,
)

console = Console()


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
            if job.job_type == JobType.STAGE1_TRACK:
                runner = Stage1Runner(self.ws, device=self.device)
                idx = runner.run(
                    project_id=job.project_id,
                    config=job.stage1_config,
                    job_id=job.job_id,
                    progress_cb=on_progress,
                )
                return self.queue.complete_job(
                    job,
                    message=f"Tracked {len(idx.tracks)} face(s) across {idx.total_frames} frames",
                )

            if job.job_type == JobType.RENDER_QA:
                out = render_annotated_qa_video(
                    self.ws,
                    project_id=job.project_id,
                    device=self.device,
                    progress_cb=on_progress,
                )
                return self.queue.complete_job(job, message=f"Rendered QA video: {out.name}")

            if job.job_type == JobType.EXPORT_FACESET:
                exporter = AlignedFacesetExporter(self.ws, device=self.device)
                summary = exporter.run(
                    project_id=job.project_id,
                    config=job.faceset_config,
                    progress_cb=on_progress,
                )
                total_crops = sum(item["count"] for item in summary.values())
                return self.queue.complete_job(
                    job,
                    message=f"Exported {total_crops} aligned crops across {len(summary)} track(s)",
                )

            if job.job_type == JobType.STAGE2_SWAP:
                runner2 = Stage2Runner(self.ws, device=self.device)
                out_mp4 = runner2.run(
                    project_id=job.project_id,
                    assignments=job.swap_assignments or None,
                    config=job.stage2_config,
                    job_id=job.job_id,
                    progress_cb=on_progress,
                )
                return self.queue.complete_job(job, message=f"Swapped video ready: {out_mp4.name}")

            raise ValueError(f"Unsupported job type: {job.job_type}")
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
