"""Host-side Real DeepFaceLab SAEHD orchestrator running `dfl_headless_driver.py` inside Colab's isolated `dfl` env."""

from __future__ import annotations

import collections
import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from face_pipeline.cloud.s3_sync import AsyncS3CheckpointSyncer, S3WorkspaceSyncer
from face_pipeline.config import detect_gpu_vram_mb
from face_pipeline.models.registry import DFL_PRETRAINED_SPECS, ModelRegistry
from face_pipeline.storage.schemas import (
    TrainingConfig,
    TrainingRunMeta,
    TrimWindow,
    validate_v2_duration_or_trim,
)
from face_pipeline.storage.scratch import (
    copy_file_atomic,
    resolve_scratch_root,
    stage_file_to_scratch,
    sync_dir_atomic,
)
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_json

from .exporter import (
    CommandRunner,
    build_dfl_subprocess_env,
    discover_dfl_runtime,
    ensure_dfl_python_deps,
    prepare_dfl_workspace,
)
from .presets import (
    auto_scale_dfl_batch_size,
    build_saehd_stage_options,
    dfl_stage_for_step,
)

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


def compute_stage_segments(
    start_step: int,
    target_steps: int,
    cfg: TrainingConfig,
) -> list[dict[str, Any]]:
    """Split `[start_step, target_steps]` into ordered contiguous Stage A / B / C segments with SAEHD options."""
    if target_steps <= start_step:
        return []
    segments: list[dict[str, Any]] = []
    cur_stage = dfl_stage_for_step(start_step, target_steps, cfg)
    seg_start = start_step
    for step in range(start_step, target_steps):
        st = dfl_stage_for_step(step, target_steps, cfg)
        if st != cur_stage:
            segments.append(
                {
                    "stage": cur_stage,
                    "start_step": seg_start,
                    "end_step": step,
                    "options": build_saehd_stage_options(cfg, cur_stage),
                }
            )
            cur_stage = st
            seg_start = step
    segments.append(
        {
            "stage": cur_stage,
            "start_step": seg_start,
            "end_step": target_steps,
            "options": build_saehd_stage_options(cfg, cur_stage),
        }
    )
    return segments


def _read_latest_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    if not metrics_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


class DFLTrainerRunner:
    """Orchestrates Real DeepFaceLab Whole-Face training, live preview/loss polling, Extend/Retrain & `.dfm` export."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        *,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        dfl_python: Path | None = None,
        dfl_repo: Path | None = None,
        driver_script: Path | None = None,
        extract_command_runner: CommandRunner | None = None,
        s3_syncer: S3WorkspaceSyncer | None = None,
    ) -> None:
        self.ws = workspace
        self.device = device
        self.registry = ModelRegistry(workspace.models_dir)
        self._dfl_python = dfl_python
        self._dfl_repo = dfl_repo
        self._driver_script = driver_script or (Path(__file__).resolve().parent / "dfl_headless_driver.py")
        self._extract_command_runner = extract_command_runner
        self._s3_syncer = s3_syncer

    def _resolve_s3_mirror(self) -> AsyncS3CheckpointSyncer | None:
        syncer = self._s3_syncer
        if syncer is None:
            bucket = os.environ.get("FACE_PIPELINE_S3_BUCKET", "").strip()
            if bucket:
                prefix = os.environ.get("FACE_PIPELINE_S3_PREFIX", "face-pipeline").strip()
                region = os.environ.get("FACE_PIPELINE_AWS_REGION", "ap-northeast-2").strip()
                syncer = S3WorkspaceSyncer(bucket=bucket, prefix=prefix, region=region)
        return AsyncS3CheckpointSyncer(syncer) if syncer is not None else None

    def _resolve_runtime(self) -> tuple[Path, Path]:
        auto_py, auto_repo = discover_dfl_runtime()
        py_bin = self._dfl_python or auto_py
        repo_dir = self._dfl_repo or auto_repo
        if py_bin is None or not py_bin.is_file():
            raise RuntimeError(
                "Isolated DeepFaceLab Python runtime not found. Set FACE_PIPELINE_DFL_PYTHON or run "
                "Colab Cell 2 to provision `/content/micromamba/envs/dfl/bin/python`."
            )
        if repo_dir is None or not repo_dir.is_dir():
            raise RuntimeError(
                "DeepFaceLab repository not found. Set FACE_PIPELINE_DFL_REPO or run "
                "Colab Cell 2 to clone `iperov/DeepFaceLab` into `/content/DeepFaceLab`."
            )
        return py_bin, repo_dir

    def train(
        self,
        project_id: str,
        run_id: str,
        *,
        source_dataset_id: str,
        track_id: int = 1,
        config: TrainingConfig | None = None,
        trim_window: TrimWindow | None = None,
        run_dfl_extract: bool = True,
        auto_download_pretrained: bool = True,
        poll_interval_sec: float = 0.5,
        progress_cb: ProgressCallback | None = None,
    ) -> TrainingRunMeta:
        manifest = self.ws.load_project(project_id)
        validate_v2_duration_or_trim(manifest.video, trim_window)

        run_dir = self.ws.training_run_dir(project_id, run_id)
        drive_dfl_ws = run_dir / "dfl_workspace"
        drive_previews_dir = run_dir / "previews"
        drive_previews_dir.mkdir(parents=True, exist_ok=True)
        drive_metrics_path = run_dir / "metrics.jsonl"
        drive_dfm_path = run_dir / "model.dfm"

        scratch_root = resolve_scratch_root(self.ws.root)
        using_scratch = scratch_root is not None
        if scratch_root is not None:
            work_run_dir = scratch_root / project_id / "training_runs" / run_id
            dfl_ws = work_run_dir / "dfl_workspace"
            previews_dir = work_run_dir / "previews"
            previews_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = work_run_dir / "metrics.jsonl"
            dfm_path = work_run_dir / "model.dfm"
        else:
            dfl_ws = drive_dfl_ws
            previews_dir = drive_previews_dir
            metrics_path = drive_metrics_path
            dfm_path = drive_dfm_path

        try:
            meta = self.ws.load_training_run(project_id, run_id)
            cfg = config or meta.config
        except FileNotFoundError:
            cfg = config or TrainingConfig()
            meta = TrainingRunMeta(
                run_id=run_id,
                project_id=project_id,
                track_id=track_id,
                source_dataset_id=source_dataset_id,
                pretrained_model=cfg.pretrained_model,
                status="running",
                current_step=0,
                target_steps=cfg.total_steps,
                current_stage="A",
                config=cfg,
                trim_window=trim_window,
            )

        # Auto-scale DFL batch size to saturate detected Colab GPU VRAM when using preset default
        if self.device != "cpu":
            spec = DFL_PRETRAINED_SPECS.get(cfg.preset)
            if spec is not None and cfg.batch_size == spec.default_batch_size:
                scaled_bs = auto_scale_dfl_batch_size(cfg.resolution, cfg.batch_size, detect_gpu_vram_mb())
                if scaled_bs != cfg.batch_size:
                    logger.info(
                        "Auto-scaled DFL batch_size %d -> %d for GPU VRAM (%dpx)",
                        cfg.batch_size,
                        scaled_bs,
                        cfg.resolution,
                    )
                    cfg = cfg.model_copy(update={"batch_size": scaled_bs})

        start_step = int(meta.current_step)
        if cfg.extend_steps > 0:
            target_steps = start_step + int(cfg.extend_steps)
        else:
            target_steps = max(start_step, int(cfg.total_steps))

        meta.status = "running"
        meta.target_steps = target_steps
        meta.config = cfg
        meta.pretrained_model = cfg.pretrained_model
        if trim_window is not None:
            meta.trim_window = trim_window
        self.ws.save_training_run(meta)

        try:
            py_bin, repo_dir = self._resolve_runtime()
            ensure_dfl_python_deps(py_bin, repo_dir)
            model_dir = dfl_ws / "model"

            # 0. Re-hydrate existing Drive checkpoints/aligned facesets into NVMe scratch on Extend / reconnect
            if using_scratch:
                if (drive_dfl_ws / "model").is_dir() and not any(model_dir.glob("*_data.dat")):
                    sync_dir_atomic(drive_dfl_ws / "model", model_dir)
                for sub in ("data_src/aligned", "data_dst/aligned"):
                    if (drive_dfl_ws / sub).is_dir() and not (dfl_ws / sub).is_dir():
                        sync_dir_atomic(drive_dfl_ws / sub, dfl_ws / sub)
                if (drive_dfl_ws / "export_manifest.json").is_file() and not (dfl_ws / "export_manifest.json").is_file():
                    copy_file_atomic(drive_dfl_ws / "export_manifest.json", dfl_ws / "export_manifest.json")
                if drive_metrics_path.is_file() and not metrics_path.is_file():
                    copy_file_atomic(drive_metrics_path, metrics_path)
                if drive_previews_dir.is_dir():
                    sync_dir_atomic(drive_previews_dir, previews_dir, suffixes={".png"})

            # 1. Provision pretrained Whole-Face base model unless training from scratch or resuming existing weights
            pretrained_dir: Path | None = None
            has_existing_ckpt = model_dir.is_dir() and any(model_dir.glob("*_data.dat"))
            if not has_existing_ckpt and cfg.pretrained_model and cfg.pretrained_model != "scratch":
                if progress_cb:
                    progress_cb(
                        0.05,
                        start_step,
                        target_steps,
                        start_step,
                        target_steps,
                        0.0,
                        f"Caching pretrained DFL model '{cfg.pretrained_model}'",
                    )
                pretrained_dir = self.registry.ensure_dfl_pretrained(
                    cfg.pretrained_model,
                    auto_download=auto_download_pretrained,
                )

            # 2. Prepare DFL workspace (data_src/raw + data_dst/raw + DFL WF extract & XSeg) once per run
            if not (dfl_ws / "export_manifest.json").is_file():
                staged_video: Path | None = None
                if scratch_root is not None:
                    src_vid = self.ws.resolve_project_path(project_id, manifest.video.relative_path)
                    if src_vid.is_file():
                        staged_video = stage_file_to_scratch(src_vid, scratch_root / project_id / "source")
                prepare_dfl_workspace(
                    self.ws,
                    project_id,
                    run_id,
                    source_dataset_id,
                    track_id,
                    trim_window=meta.trim_window,
                    face_type=cfg.face_type,
                    use_xseg=cfg.use_xseg,
                    dfl_python=py_bin,
                    dfl_repo=repo_dir,
                    work_dfl_ws=dfl_ws,
                    staged_video_path=staged_video,
                    use_gpu=(self.device != "cpu"),
                    run_dfl_extract=run_dfl_extract,
                    progress_cb=progress_cb,
                    command_runner=self._extract_command_runner,
                )
                if using_scratch:
                    # Persist aligned facesets + manifest to Drive once so future Extend runs skip extraction
                    copy_file_atomic(dfl_ws / "export_manifest.json", drive_dfl_ws / "export_manifest.json")
                    sync_dir_atomic(dfl_ws / "data_src" / "aligned", drive_dfl_ws / "data_src" / "aligned")
                    sync_dir_atomic(dfl_ws / "data_dst" / "aligned", drive_dfl_ws / "data_dst" / "aligned")

            # 3. Write driver_config.json and run isolated headless DFL SAEHD training
            stage_segments = compute_stage_segments(start_step, target_steps, cfg)
            driver_cfg = {
                "project_id": project_id,
                "run_id": run_id,
                "dfl_repo": str(repo_dir),
                "model_dir": str(model_dir),
                "src_aligned_dir": str(dfl_ws / "data_src" / "aligned"),
                "dst_aligned_dir": str(dfl_ws / "data_dst" / "aligned"),
                "previews_dir": str(previews_dir),
                "metrics_path": str(metrics_path),
                "dfm_output_path": str(dfm_path),
                "pretrained_model_dir": str(pretrained_dir) if pretrained_dir else None,
                "sync_drive_run_dir": str(run_dir) if using_scratch else None,
                "use_gpu": self.device != "cpu",
                "start_step": start_step,
                "target_steps": target_steps,
                "preview_interval": cfg.preview_interval,
                "checkpoint_interval": cfg.checkpoint_interval,
                "stage_segments": stage_segments,
            }
            driver_cfg_path = dfl_ws / "driver_config.json"
            atomic_write_json(driver_cfg_path, driver_cfg)

            cmd = [str(py_bin), str(self._driver_script), "--config", str(driver_cfg_path)]
            logger.info("Launching isolated DFL headless trainer: %s", " ".join(cmd))
            t_start = time.perf_counter()
            driver_log_path = dfl_ws / "driver.log"
            tail_lines: collections.deque[str] = collections.deque(maxlen=60)
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_dir),
                env=build_dfl_subprocess_env(repo_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            def _drain_driver_stdout() -> None:
                if proc.stdout is None:
                    return
                try:
                    with open(driver_log_path, "a", encoding="utf-8", errors="replace") as log_fh:
                        for raw_line in proc.stdout:
                            tail_lines.append(raw_line.rstrip("\r\n"))
                            log_fh.write(raw_line)
                            log_fh.flush()
                except OSError:
                    for raw_line in proc.stdout:
                        tail_lines.append(raw_line.rstrip("\r\n"))

            drain_thread = threading.Thread(
                target=_drain_driver_stdout,
                name=f"dfl-stdout-{run_id}",
                daemon=True,
            )
            drain_thread.start()

            s3_mirror = self._resolve_s3_mirror()
            s3_run_prefix = f"projects/{project_id}/training_runs/{run_id}"
            last_step_seen = start_step
            last_heartbeat_ts = time.perf_counter()
            try:
                while proc.poll() is None:
                    recs = _read_latest_metrics(metrics_path)
                    if recs:
                        latest = recs[-1]
                        step_now = int(latest.get("step", last_step_seen))
                        if step_now > last_step_seen:
                            last_step_seen = step_now
                            last_heartbeat_ts = time.perf_counter()
                            stage_now = str(latest.get("stage", meta.current_stage))
                            loss_now = float(latest.get("total_loss", latest.get("loss_total", 0.0)))
                            meta.current_step = step_now
                            if stage_now in ("A", "B", "C"):
                                meta.current_stage = stage_now  # type: ignore[assignment]
                            meta.latest_loss = round(loss_now, 5)
                            if using_scratch:
                                sync_dir_atomic(previews_dir, drive_previews_dir, suffixes={".png"})
                                if metrics_path.is_file():
                                    copy_file_atomic(metrics_path, drive_metrics_path)
                            if s3_mirror is not None:
                                s3_mirror.enqueue_dir(previews_dir, f"{s3_run_prefix}/previews")
                                if metrics_path.is_file():
                                    s3_mirror.enqueue_file(
                                        metrics_path, f"{s3_run_prefix}/metrics.jsonl"
                                    )
                            self._sync_artifacts_to_meta(
                                meta, run_id, drive_previews_dir, drive_dfl_ws / "model", drive_dfm_path
                            )
                            self.ws.save_training_run(meta)
                            if progress_cb:
                                elapsed = max(1e-3, time.perf_counter() - t_start)
                                sps = (step_now - start_step) / elapsed
                                progress_cb(
                                    min(0.99, step_now / max(1, target_steps)),
                                    step_now,
                                    target_steps,
                                    step_now,
                                    target_steps,
                                    sps,
                                    f"DFL SAEHD Stage {meta.current_stage} · Step {step_now}/{target_steps} · Loss {loss_now:.4f}",
                                )
                    elif progress_cb and (time.perf_counter() - last_heartbeat_ts) >= 20.0:
                        last_heartbeat_ts = time.perf_counter()
                        progress_cb(
                            min(0.99, max(0.01, last_step_seen / max(1, target_steps))),
                            last_step_seen,
                            target_steps,
                            last_step_seen,
                            target_steps,
                            0.0,
                            f"DFL SAEHD Stage {meta.current_stage} · Initializing GPU graph & samples…",
                        )
                    time.sleep(poll_interval_sec)

                drain_thread.join(timeout=10.0)
                if using_scratch and driver_log_path.is_file():
                    copy_file_atomic(driver_log_path, drive_dfl_ws / "driver.log")
                if proc.returncode != 0:
                    tail = "\n".join(tail_lines)
                    raise RuntimeError(
                        f"DFL headless trainer exited with code {proc.returncode}:\n{tail}"
                    )

                # Final authoritative sync from local NVMe scratch back to Drive workspace
                if using_scratch:
                    sync_dir_atomic(model_dir, drive_dfl_ws / "model")
                    sync_dir_atomic(previews_dir, drive_previews_dir, suffixes={".png"})
                    if metrics_path.is_file():
                        copy_file_atomic(metrics_path, drive_metrics_path)
                    if dfm_path.is_file():
                        copy_file_atomic(dfm_path, drive_dfm_path)

                if s3_mirror is not None:
                    s3_mirror.enqueue_dir(model_dir, f"{s3_run_prefix}/dfl_workspace/model")
                    s3_mirror.enqueue_dir(previews_dir, f"{s3_run_prefix}/previews")
                    if metrics_path.is_file():
                        s3_mirror.enqueue_file(metrics_path, f"{s3_run_prefix}/metrics.jsonl")
                    if dfm_path.is_file():
                        s3_mirror.enqueue_file(dfm_path, f"{s3_run_prefix}/model.dfm")
                    s3_mirror.flush()
            finally:
                if s3_mirror is not None:
                    s3_mirror.close()

            # Final sync of metrics, previews, model dir, and exported model.dfm
            recs = _read_latest_metrics(drive_metrics_path)
            if recs:
                latest = recs[-1]
                meta.current_step = max(meta.current_step, int(latest.get("step", target_steps)))
                stage_now = str(latest.get("stage", meta.current_stage))
                if stage_now in ("A", "B", "C"):
                    meta.current_stage = stage_now  # type: ignore[assignment]
                meta.latest_loss = round(
                    float(latest.get("total_loss", latest.get("loss_total", 0.0))), 5
                )
            else:
                meta.current_step = target_steps

            self._sync_artifacts_to_meta(
                meta, run_id, drive_previews_dir, drive_dfl_ws / "model", drive_dfm_path
            )
            meta.status = "completed"
            self.ws.save_training_run(meta)
            return meta
        except Exception:
            meta.status = "failed"
            self.ws.save_training_run(meta)
            raise

    @staticmethod
    def _sync_artifacts_to_meta(
        meta: TrainingRunMeta,
        run_id: str,
        previews_dir: Path,
        model_dir: Path,
        dfm_path: Path,
    ) -> None:
        pngs = sorted(previews_dir.glob("step_*.png"))
        if pngs:
            rels = [f"training_runs/{run_id}/previews/{p.name}" for p in pngs]
            meta.preview_rel_paths = rels
            meta.latest_preview_rel_path = rels[-1]
        if model_dir.is_dir() and any(model_dir.iterdir()):
            meta.checkpoint_rel_path = f"training_runs/{run_id}/dfl_workspace/model"
        if dfm_path.is_file():
            meta.dfm_rel_path = f"training_runs/{run_id}/model.dfm"
