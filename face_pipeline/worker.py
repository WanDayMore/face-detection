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

from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.cloud.spot_watchdog import SpotAndBudgetWatchdog
from face_pipeline.cloud.tailscale_agent import TailscaleAgent
from face_pipeline.dense.dataset_builder import (
    extract_dense_source_faceset,
    extract_dense_target_faceset,
)
from face_pipeline.dfl.runner import DFLTrainerRunner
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
from face_pipeline.voice.pipeline import VoicePipelineRunner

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
    custom_dfl_trainer: DFLTrainerRunner | None = None,
    custom_voice_runner: VoicePipelineRunner | None = None,
    s3_syncer: S3WorkspaceSyncer | None = None,
    on_dfl_trainer_created: Callable[[DFLTrainerRunner], None] | None = None,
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
        dense_res: Literal[192, 256, 384] = (
            384 if cfg.resolution >= 320 else (192 if cfg.resolution == 192 else 256)
        )
        parts: list[str] = []
        if job.source_dataset_id:
            det = _ensure_detector(ws, device, custom_detector)
            src_dir = extract_dense_source_faceset(
                ws,
                job.project_id,
                job.source_dataset_id,
                det,
                resolution=dense_res,
                device=device,
            )
            parts.append(f"source:{src_dir.name}")
        if job.track_id is not None:
            dst_dir = extract_dense_target_faceset(
                ws,
                job.project_id,
                job.track_id,
                trim_window=job.trim_window,
                resolution=dense_res,
                device=device,
                progress_cb=on_progress,
            )
            parts.append(f"target:{dst_dir.name}")
        if not parts:
            raise ValueError("EXTRACT_DENSE_FACESET requires source_dataset_id and/or track_id.")
        return queue.complete_job(job, message=f"Extracted dense facesets ({', '.join(parts)})")

    if job.job_type == JobType.TRAIN_DFL_MODEL:
        tcfg = job.training_config
        inherits_src = bool(
            tcfg and tcfg.base_run_project_id and tcfg.base_run_id and tcfg.inherit_base_src_aligned
        )
        if not job.source_dataset_id and not inherits_src:
            raise ValueError(
                "TRAIN_DFL_MODEL requires source_dataset_id (or a fine-tune base run with inherit_base_src_aligned=True)."
            )
        run_id = job.training_run_id or f"run_{job.job_id}"
        trainer = custom_dfl_trainer or DFLTrainerRunner(ws, device=device, s3_syncer=s3_syncer)
        if on_dfl_trainer_created is not None:
            on_dfl_trainer_created(trainer)
        meta = trainer.train(
            project_id=job.project_id,
            run_id=run_id,
            source_dataset_id=job.source_dataset_id or None,
            track_id=job.track_id or 1,
            config=job.training_config,
            trim_window=job.trim_window,
            progress_cb=on_progress,
        )
        if meta.status == "paused":
            return queue.requeue_job(
                job,
                message=(
                    f"Paused at step {meta.current_step:,} (Stage {meta.current_stage}) — "
                    "SAEHD checkpoint saved to S3; ready to resume on next GPU"
                ),
            )
        return queue.complete_job(
            job,
            message=(
                f"DFL SAEHD run '{meta.run_id}' reached step {meta.current_step} "
                f"(Stage {meta.current_stage}, dfm={meta.dfm_rel_path or 'pending'})"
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

    if job.job_type == JobType.VOICE_PREPARE_STEMS:
        vrunner = custom_voice_runner or VoicePipelineRunner(ws, device=device)
        analysis = vrunner.prepare_video_stems(job.project_id, progress_cb=on_progress)
        return queue.complete_job(
            job,
            message=f"Separated vocals/BGM & detected {len(analysis.speakers)} speaker(s)",
        )

    if job.job_type == JobType.VOICE_TRAIN_MODEL:
        if not job.voice_id:
            raise ValueError("VOICE_TRAIN_MODEL requires voice_id.")
        vrunner = custom_voice_runner or VoicePipelineRunner(ws, device=device)
        vmeta = vrunner.train_voice(
            job.voice_id,
            config=job.voice_train_config,
            progress_cb=on_progress,
        )
        return queue.complete_job(
            job,
            message=f"Voice '{vmeta.name}' ({vmeta.engine}) ready ({vmeta.current_epoch} epochs)",
        )

    if job.job_type == JobType.VOICE_CONVERT_AUDIO:
        if not job.voice_take_id:
            raise ValueError("VOICE_CONVERT_AUDIO requires voice_take_id.")
        vrunner = custom_voice_runner or VoicePipelineRunner(ws, device=device)
        take = vrunner.convert_take(
            job.project_id,
            job.voice_take_id,
            config=job.voice_convert_config,
            progress_cb=on_progress,
        )
        return queue.complete_job(
            job,
            message=f"Voice take '{take.take_id}' ready for user approval ({take.duration_sec:.1f}s)",
        )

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
        custom_dfl_trainer: DFLTrainerRunner | None = None,
        custom_voice_runner: VoicePipelineRunner | None = None,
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
        self._custom_dfl_trainer = custom_dfl_trainer
        self._custom_voice_runner = custom_voice_runner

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
                custom_dfl_trainer=self._custom_dfl_trainer,
                custom_voice_runner=self._custom_voice_runner,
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


# Canonical execution order when batch-chaining multiple queued jobs in one EC2 session
_BATCH_JOB_PRIORITY: dict[JobType, int] = {
    JobType.STAGE1_TRACK: 10,
    JobType.RENDER_QA: 15,
    JobType.EXPORT_FACESET: 20,
    JobType.EXTRACT_DENSE_FACESET: 25,
    JobType.TRAIN_DFL_MODEL: 30,
    JobType.RENDER_MERGE_PREVIEW: 40,
    JobType.STAGE2_SWAP: 50,
    JobType.VOICE_PREPARE_STEMS: 55,
    JobType.VOICE_TRAIN_MODEL: 60,
    JobType.VOICE_CONVERT_AUDIO: 65,
}


class AWSBatchWorker(PipelineWorker):
    """Batch-chaining S3 + NVMe ephemeral EC2 worker that drains all queued jobs then self-terminates."""

    def __init__(
        self,
        scratch_workspace: Path | str,
        *,
        s3_syncer: S3WorkspaceSyncer,
        session_id: str = "aws-local",
        worker_id: str | None = None,
        target: JobTarget = JobTarget.COLAB,
        device: Literal["auto", "cpu", "cuda"] = "cuda",
        poll_interval_sec: float = 5.0,
        stale_timeout_sec: int = 180,
        watchdog: SpotAndBudgetWatchdog | None = None,
        tailscale_agent: TailscaleAgent | None = None,
        auto_terminate_on_drain: bool = True,
        detector: Any | None = None,
        custom_swapper: Any | None = None,
        custom_dfl_trainer: DFLTrainerRunner | None = None,
    ) -> None:
        super().__init__(
            scratch_workspace,
            worker_id=worker_id or f"fp-gpu-{session_id}",
            target=target,
            device=device,
            poll_interval_sec=poll_interval_sec,
            stale_timeout_sec=stale_timeout_sec,
            detector=detector,
            custom_swapper=custom_swapper,
            custom_dfl_trainer=custom_dfl_trainer,
        )
        self.s3_syncer = s3_syncer
        self.session_id = session_id
        self.watchdog = watchdog
        self.tailscale_agent = tailscale_agent
        self.auto_terminate_on_drain = auto_terminate_on_drain
        self._synced_projects: set[str] = set()
        self._models_synced = False
        self._active_dfl_trainer: DFLTrainerRunner | None = None
        self._active_project_id: str | None = None
        self._active_job: JobSpec | None = None

    def flush_checkpoint_for_shutdown(self, reason: str = "spot_interruption") -> None:
        """Gracefully stop active DFL driver (`model.save()`) and flush checkpoints & queue state to S3."""
        trainer = self._active_dfl_trainer
        if trainer is not None:
            console.print(
                f"[yellow][AWS {self.session_id}] Watchdog ({reason}): saving DFL SAEHD checkpoint before halt...[/yellow]"
            )
            trainer.request_graceful_stop(timeout_sec=45.0)
        job = self._active_job
        if job is not None and reason in {"spot_interruption", "budget_exceeded", "max_hours_exceeded"}:
            running_f = self.ws.jobs_dir / "running" / f"{job.job_id}.json"
            if running_f.is_file():
                self.queue.requeue_job(
                    job,
                    message=f"Paused ({reason}) — checkpoint saved to S3; ready to resume on next GPU",
                )
        self.push_state_to_s3(self._active_project_id)
        if job is not None and reason in {"spot_interruption", "budget_exceeded", "max_hours_exceeded"}:
            self.s3_syncer.delete_key(f"jobs/running/{job.job_id}.json")

    def sync_queue_from_s3(self) -> None:
        """Pull pending/running job JSONs from S3 into local NVMe scratchpad (skipping already-finished jobs)."""
        self.s3_syncer.sync_s3_to_dir("jobs", self.ws.jobs_dir)
        # Belt-and-suspenders: never resurrect a pending/running file if it is already completed/failed locally
        finished_ids = {
            p.stem
            for folder in ("completed", "failed")
            if (self.ws.jobs_dir / folder).is_dir()
            for p in (self.ws.jobs_dir / folder).glob("*.json")
        }
        for folder in ("pending", "running"):
            d = self.ws.jobs_dir / folder
            if not d.is_dir():
                continue
            for jid in finished_ids:
                stale = d / f"{jid}.json"
                if stale.exists():
                    stale.unlink(missing_ok=True)

    def sync_project_inputs_from_s3(self, project_id: str) -> None:
        """Pull shared `models_cache/` (once) and project workspace inputs from same-region S3 ($0/GB)."""
        if not self._models_synced:
            self.s3_syncer.sync_s3_to_dir("models_cache", self.ws.models_dir)
            self._models_synced = True
        if project_id not in self._synced_projects:
            self.s3_syncer.sync_s3_to_dir(
                f"projects/{project_id}", self.ws.project_dir(project_id)
            )
            self._synced_projects.add(project_id)

    def sync_job_external_models_from_s3(self, job: JobSpec) -> None:
        """Pull any cross-project `.dfm`, Shared Library `.dfm`, or Shared Voice Library model referenced by `job`."""
        for assign in job.swap_assignments or []:
            mp = (assign.trained_model_path or "").replace("\\", "/").lstrip("/")
            if not mp:
                continue
            if mp.startswith(("models_cache/dfm_library/", "projects/")):
                try:
                    local_p = self.ws.resolve_workspace_path(mp)
                except ValueError:
                    continue
                if not local_p.is_file():
                    self.s3_syncer.sync_workspace_file_from_s3(self.ws, mp)

        vid = job.voice_id or (job.voice_convert_config.voice_id if job.voice_convert_config else None)
        if vid:
            try:
                vdir = self.ws.voice_model_dir(vid)
                self.s3_syncer.sync_s3_to_dir(f"models_cache/voice_library/{vid}", vdir)
            except ValueError:
                pass

        # V5.2: Sync referenced custom/cached DFL pretrained base from S3 even if initial models_cache sync already ran
        if job.training_config and job.training_config.pretrained_model:
            pt_key = job.training_config.pretrained_model.strip()
            if pt_key and pt_key != "scratch" and not pt_key.startswith("finetune:"):
                clean_key = Path(pt_key).name
                if clean_key and clean_key not in {".", ".."}:
                    pt_dir = self.ws.models_dir / "dfl_pretrained" / clean_key
                    self.s3_syncer.sync_s3_to_dir(f"models_cache/dfl_pretrained/{clean_key}", pt_dir)

    def push_state_to_s3(
        self,
        project_id: str | None = None,
        *,
        finished_job_id: str | None = None,
    ) -> None:
        """Push updated project outputs/checkpoints and `jobs/` queue state back to S3, pruning stale S3 keys."""
        if project_id:
            proj_dir = self.ws.project_dir(project_id)
            if proj_dir.is_dir():
                self.s3_syncer.sync_dir_to_s3(proj_dir, f"projects/{project_id}")
        if self.ws.jobs_dir.is_dir():
            self.s3_syncer.sync_dir_to_s3(self.ws.jobs_dir, "jobs")
        if finished_job_id:
            self.s3_syncer.delete_key(f"jobs/pending/{finished_job_id}.json")
            self.s3_syncer.delete_key(f"jobs/running/{finished_job_id}.json")

    def _claim_next_prioritized(self) -> JobSpec | None:
        """Claim the highest-priority pending matching job (Stage 1 -> DFL Train -> Preview -> Stage 2)."""
        pending = [
            j
            for j in self.queue.list_jobs()
            if j.status.value == "pending"
            and (
                self.target == JobTarget.ANY
                or j.target == JobTarget.ANY
                or j.target == self.target
            )
        ]
        if not pending:
            return None
        pending.sort(key=lambda j: (_BATCH_JOB_PRIORITY.get(j.job_type, 99), j.created_at))
        # Claim via JobQueue.claim_next for atomic transition (or claim specific highest-priority job)
        top = pending[0]
        claimed = self.queue.claim_job(
            top.job_id,
            worker_id=self.worker_id,
            worker_device=self.device,
        )
        return claimed if claimed is not None else self.queue.claim_next(
            worker_id=self.worker_id,
            worker_target=self.target,
            worker_device=self.device,
            stale_timeout_sec=self.stale_timeout_sec,
        )

    def execute_job(self, job: JobSpec) -> JobSpec:
        self._beat(status="busy", current_job_id=job.job_id)
        if self.watchdog is not None:
            self.watchdog.mark_active()
        if self.tailscale_agent is not None:
            self.tailscale_agent.update_state(
                status="running",
                active_job_id=job.job_id,
                message=f"Starting {job.job_type.value}",
                log_path=self.ws.root / "driver.log",
            )

        last_s3_prog_ts = 0.0

        def on_progress(
            pct: float,
            cur_chunk: int,
            total_chunks: int,
            processed: int,
            total: int,
            fps: float,
            msg: str,
        ) -> None:
            nonlocal last_s3_prog_ts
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
            if self.tailscale_agent is not None:
                latest_preview: Path | None = None
                if job.training_run_id:
                    pdir = (
                        self.ws.project_dir(job.project_id)
                        / "training_runs"
                        / job.training_run_id
                        / "previews"
                    )
                    if pdir.is_dir():
                        step_pngs = sorted(pdir.glob("step_*.png"))
                        if step_pngs:
                            latest_preview = step_pngs[-1]
                self.tailscale_agent.update_state(
                    active_job_id=job.job_id,
                    current_step=processed,
                    fps=fps,
                    message=msg,
                    preview_path=latest_preview,
                )
            now_mono = time.monotonic()
            if now_mono - last_s3_prog_ts >= 8.0:
                last_s3_prog_ts = now_mono
                running_f = self.ws.jobs_dir / "running" / f"{job.job_id}.json"
                if running_f.is_file():
                    self.s3_syncer.upload_file(running_f, f"jobs/running/{job.job_id}.json")
                if job.training_run_id:
                    run_f = (
                        self.ws.project_dir(job.project_id)
                        / "training_runs"
                        / job.training_run_id
                        / "run.json"
                    )
                    if run_f.is_file():
                        self.s3_syncer.upload_file(
                            run_f,
                            f"projects/{job.project_id}/training_runs/{job.training_run_id}/run.json",
                        )

        try:
            self._active_project_id = job.project_id
            self._active_job = job
            # Push running state to S3 immediately on claim so the Studio UI flips from Queued -> Running right away
            running_f = self.ws.jobs_dir / "running" / f"{job.job_id}.json"
            if running_f.is_file():
                self.s3_syncer.upload_file(running_f, f"jobs/running/{job.job_id}.json")
                self.s3_syncer.delete_key(f"jobs/pending/{job.job_id}.json")
            if job.project_id and job.project_id != "__voice_library__":
                self.sync_project_inputs_from_s3(job.project_id)
            elif not self._models_synced:
                self.s3_syncer.sync_s3_to_dir("models_cache", self.ws.models_dir)
                self._models_synced = True
            self.sync_job_external_models_from_s3(job)

            def _bind_trainer(tr: DFLTrainerRunner) -> None:
                self._active_dfl_trainer = tr

            result = execute_pipeline_job(
                self.ws,
                self.queue,
                job,
                device=self.device,
                on_progress=on_progress,
                custom_detector=self._custom_detector,
                custom_swapper=self._custom_swapper,
                custom_dfl_trainer=self._custom_dfl_trainer,
                custom_voice_runner=self._custom_voice_runner,
                s3_syncer=self.s3_syncer,
                on_dfl_trainer_created=_bind_trainer,
            )
            if job.job_type == JobType.VOICE_TRAIN_MODEL and job.voice_id:
                vdir = self.ws.voice_model_dir(job.voice_id)
                if vdir.is_dir():
                    self.s3_syncer.sync_dir_to_s3(vdir, f"models_cache/voice_library/{job.voice_id}")
            push_pid = job.project_id if (job.project_id and job.project_id != "__voice_library__") else None
            if result.status.value == "pending":
                # Paused for Spot/budget resume: keep pending in S3 and delete stale running key
                self.push_state_to_s3(push_pid)
                self.s3_syncer.delete_key(f"jobs/running/{job.job_id}.json")
            else:
                self.push_state_to_s3(push_pid, finished_job_id=job.job_id)
            return result
        except Exception:  # noqa: BLE001 — Top-level AWS worker isolation boundary
            err = traceback.format_exc()
            console.print(f"[red]AWS Job {job.job_id} failed:[/red]\n{err}")
            failed = self.queue.fail_job(job, err)
            self.push_state_to_s3(job.project_id, finished_job_id=job.job_id)
            return failed
        finally:
            self._active_dfl_trainer = None
            self._active_project_id = None
            self._active_job = None
            self._beat(status="idle", current_job_id=None)
            if self.watchdog is not None:
                self.watchdog.mark_idle()
            if self.tailscale_agent is not None:
                self.tailscale_agent.update_state(active_job_id=None)

    def run_batch(self, *, once: bool = False) -> list[JobSpec]:
        """Drain all queued matching jobs back-to-back on NVMe, push to S3, and trigger self-termination."""
        completed: list[JobSpec] = []
        self.sync_queue_from_s3()
        try:
            while True:
                if self.watchdog is not None and self.watchdog.is_triggered:
                    break
                job = self._claim_next_prioritized()
                if job is None:
                    break
                console.print(
                    f"[cyan][AWS {self.session_id}] Chaining {job.job_type.value} job {job.job_id} "
                    f"for project {job.project_id}[/cyan]"
                )
                res = self.execute_job(job)
                completed.append(res)
                if once:
                    break
                # Refresh queue from S3 in case user enqueued another job mid-run
                self.sync_queue_from_s3()
        finally:
            self._beat(status="offline")
            self.push_state_to_s3()
            if (
                self.auto_terminate_on_drain
                and self.watchdog is not None
                and self.watchdog.shutdown_result is None
            ):
                self.watchdog.execute_shutdown(
                    "queue_drained",
                    f"Completed {len(completed)} AWS job(s); draining session.",
                )
        return completed
