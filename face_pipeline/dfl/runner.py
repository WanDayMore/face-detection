"""Host-side Real DeepFaceLab SAEHD orchestrator running `dfl_headless_driver.py` inside Colab's isolated `dfl` env."""

from __future__ import annotations

import collections
import json
import logging
import os
import subprocess
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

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
    unpack_src_aligned_from_tar,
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


def _stage_window_for_step(
    step_now: int,
    target_steps: int,
    cfg: TrainingConfig,
) -> tuple[str, int, int]:
    """Return `(stage_name, stage_start_step, stage_end_step)` across the full `[0, target_steps]` schedule."""
    safe_total = max(1, int(target_steps))
    if cfg.force_stage in ("A", "B", "C"):
        return cfg.force_stage, 0, safe_total
    a_end = round(safe_total * cfg.stage_a_frac) if cfg.stage_a_frac > 0.0 else 0
    b_end = max(a_end, min(safe_total, round(safe_total * (cfg.stage_a_frac + cfg.stage_b_frac))))
    stage = dfl_stage_for_step(max(0, step_now - 1), safe_total, cfg)
    if stage == "A":
        return "A", 0, max(1, a_end)
    if stage == "B":
        return "B", a_end, max(a_end + 1, b_end)
    return "C", b_end, max(b_end + 1, safe_total)


def pack_aligned_cache_tar(dfl_ws: Path, tar_path: Path) -> Path:
    """Pack `export_manifest.json`, `data_src/aligned/`, and `data_dst/aligned/` into an uncompressed tar archive."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".tar.tmp")
    try:
        with tarfile.open(tmp, "w") as tf:
            manifest_f = dfl_ws / "export_manifest.json"
            if manifest_f.is_file():
                tf.add(manifest_f, arcname="export_manifest.json")
            for rel_sub in ("data_src/aligned", "data_dst/aligned"):
                sub_dir = dfl_ws / rel_sub
                if sub_dir.is_dir():
                    for child in sorted(sub_dir.iterdir()):
                        if child.is_file():
                            tf.add(child, arcname=f"{rel_sub}/{child.name}")
        os.replace(tmp, tar_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return tar_path


def unpack_aligned_cache_tar(tar_path: Path, dfl_ws: Path) -> bool:
    """Safely extract `aligned_cache.tar` into `dfl_ws` (zip-slip guarded)."""
    if not tar_path.is_file():
        return False
    dfl_ws.mkdir(parents=True, exist_ok=True)
    base_resolved = dfl_ws.resolve()
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            dest = (dfl_ws / member.name).resolve()
            if not str(dest).startswith(str(base_resolved)):
                raise ValueError(f"Blocked unsafe aligned_cache.tar member: {member.name}")
            tf.extract(member, dfl_ws)
    return (dfl_ws / "export_manifest.json").is_file()


def build_aligned_gallery_png(
    src_aligned_dir: Path,
    dst_aligned_dir: Path,
    dest_path: Path,
    *,
    cols: int = 8,
    tile_px: int = 128,
) -> Path | None:
    """Render a lightweight 2-row contact sheet of cropped/rotated `data_src` & `data_dst` aligned faces."""
    src_imgs = sorted(
        p for p in src_aligned_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if src_aligned_dir.is_dir() else []
    dst_imgs = sorted(
        p for p in dst_aligned_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if dst_aligned_dir.is_dir() else []
    if not src_imgs and not dst_imgs:
        return None

    def _pick(paths: list[Path]) -> list[Path]:
        if len(paths) <= cols:
            return paths
        idxs = np.linspace(0, len(paths) - 1, cols)
        return [paths[round(i)] for i in idxs]

    def _render_row(paths: list[Path], title: str) -> np.ndarray:
        row_w = cols * tile_px
        bar = np.full((24, row_w, 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(
            bar,
            title,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 236, 255),
            1,
            cv2.LINE_AA,
        )
        strip = np.full((tile_px, row_w, 3), (12, 16, 26), dtype=np.uint8)
        for i, p in enumerate(_pick(paths)):
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                continue
            thumb = cv2.resize(im, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
            strip[:, i * tile_px : (i + 1) * tile_px] = thumb
        return np.vstack([bar, strip])

    row_src = _render_row(src_imgs, f"data_src/aligned ({len(src_imgs)} faces — cropped & rotated)")
    row_dst = _render_row(dst_imgs, f"data_dst/aligned ({len(dst_imgs)} faces — cropped & rotated)")
    canvas = np.vstack([row_src, row_dst])
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        return None
    tmp = dest_path.with_suffix(".png.tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, dest_path)
    return dest_path


def _has_aligned_faces(dfl_ws: Path) -> bool:
    """Return True only when BOTH `data_src/aligned` and `data_dst/aligned` contain extracted face images."""
    src_d = dfl_ws / "data_src" / "aligned"
    dst_d = dfl_ws / "data_dst" / "aligned"
    has_src = src_d.is_dir() and (any(src_d.glob("*.jpg")) or any(src_d.glob("*.png")))
    has_dst = dst_d.is_dir() and (any(dst_d.glob("*.jpg")) or any(dst_d.glob("*.png")))
    return has_src and has_dst


def _latest_model_dat_mtime(model_dir: Path) -> float:
    if not model_dir.is_dir():
        return 0.0
    mtimes = [p.stat().st_mtime for p in model_dir.glob("*_data.dat") if p.is_file()]
    return max(mtimes) if mtimes else 0.0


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
        self._stop_requested = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._proc_lock = threading.Lock()

    def request_graceful_stop(self, timeout_sec: float = 45.0) -> bool:
        """Signal the active DFL headless driver (`SIGTERM`) to save its SAEHD checkpoint and exit cleanly."""
        self._stop_requested.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return False
        try:
            proc.terminate()
            proc.wait(timeout=max(5.0, float(timeout_sec)))
            return True
        except subprocess.TimeoutExpired:
            logger.warning("DFL driver did not exit within %.1fs after SIGTERM; forcing kill.", timeout_sec)
            try:
                proc.kill()
            except OSError:
                pass
            return False
        except OSError:
            return False

    def _resolve_s3_syncer(self) -> S3WorkspaceSyncer | None:
        if self._s3_syncer is not None:
            return self._s3_syncer
        bucket = os.environ.get("FACE_PIPELINE_S3_BUCKET", "").strip()
        if bucket:
            prefix = os.environ.get("FACE_PIPELINE_S3_PREFIX", "face-pipeline").strip()
            region = os.environ.get("FACE_PIPELINE_AWS_REGION", "ap-northeast-2").strip()
            return S3WorkspaceSyncer(bucket=bucket, prefix=prefix, region=region)
        return None

    def _resolve_s3_mirror(self) -> AsyncS3CheckpointSyncer | None:
        syncer = self._resolve_s3_syncer()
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
        source_dataset_id: str | None = None,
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
                source_dataset_id=source_dataset_id or "",
                pretrained_model=cfg.pretrained_model,
                status="running",
                current_step=0,
                target_steps=cfg.total_steps,
                current_stage=dfl_stage_for_step(0, cfg.total_steps, cfg),
                config=cfg,
                trim_window=trim_window,
                base_run_project_id=cfg.base_run_project_id,
                base_run_id=cfg.base_run_id,
            )

        # Auto-scale DFL batch size using both VRAM and vCPU count (prevents 4-vCPU g6.xlarge starvation)
        if self.device != "cpu":
            spec = DFL_PRETRAINED_SPECS.get(cfg.preset)
            if spec is not None and cfg.batch_size == spec.default_batch_size:
                scaled_bs = auto_scale_dfl_batch_size(
                    cfg.resolution,
                    cfg.batch_size,
                    detect_gpu_vram_mb(),
                    cpu_count=os.cpu_count(),
                )
                if scaled_bs != cfg.batch_size:
                    logger.info(
                        "Auto-scaled DFL batch_size %d -> %d for GPU VRAM & %s vCPUs (%dpx)",
                        cfg.batch_size,
                        scaled_bs,
                        os.cpu_count(),
                        cfg.resolution,
                    )
                    cfg = cfg.model_copy(update={"batch_size": scaled_bs})

        self._stop_requested.clear()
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

        s3_syncer = self._resolve_s3_syncer()
        s3_run_prefix = f"projects/{project_id}/training_runs/{run_id}"

        try:
            py_bin, repo_dir = self._resolve_runtime()
            ensure_dfl_python_deps(py_bin, repo_dir)
            model_dir = dfl_ws / "model"

            # 0a. Re-hydrate existing workspace checkpoints/aligned facesets into NVMe scratch on Extend / resume
            if using_scratch:
                if (drive_dfl_ws / "model").is_dir() and not any(model_dir.glob("*_data.dat")):
                    sync_dir_atomic(drive_dfl_ws / "model", model_dir)
                for sub in ("data_src/aligned", "data_dst/aligned"):
                    if (drive_dfl_ws / sub).is_dir() and not (dfl_ws / sub).is_dir():
                        sync_dir_atomic(drive_dfl_ws / sub, dfl_ws / sub)
                if (
                    not _has_aligned_faces(dfl_ws)
                    and (drive_dfl_ws / "aligned_cache.tar").is_file()
                    and unpack_aligned_cache_tar(drive_dfl_ws / "aligned_cache.tar", dfl_ws)
                ):
                    logger.info("Unpacked local workspace aligned_cache.tar into %s", dfl_ws)
                if (drive_dfl_ws / "export_manifest.json").is_file() and not (dfl_ws / "export_manifest.json").is_file():
                    copy_file_atomic(drive_dfl_ws / "export_manifest.json", dfl_ws / "export_manifest.json")
                if drive_metrics_path.is_file() and not metrics_path.is_file():
                    copy_file_atomic(drive_metrics_path, metrics_path)
                if drive_previews_dir.is_dir():
                    sync_dir_atomic(drive_previews_dir, previews_dir, suffixes={".png"})
            elif not _has_aligned_faces(dfl_ws) and (dfl_ws / "aligned_cache.tar").is_file():
                unpack_aligned_cache_tar(dfl_ws / "aligned_cache.tar", dfl_ws)

            # 0b. Re-hydrate aligned_cache.tar & SAEHD model checkpoints directly from same-region S3 ($0/GB)
            if s3_syncer is not None:
                remote_ws = s3_syncer.list_remote_objects(f"{s3_run_prefix}/dfl_workspace")
                if not _has_aligned_faces(dfl_ws):
                    tar_s3_key = s3_syncer.s3_key(f"{s3_run_prefix}/dfl_workspace/aligned_cache.tar")
                    if tar_s3_key in remote_ws:
                        rsize, retag = remote_ws[tar_s3_key]
                        tar_local = dfl_ws / "aligned_cache.tar"
                        if progress_cb:
                            progress_cb(
                                0.04,
                                start_step,
                                target_steps,
                                start_step,
                                target_steps,
                                0.0,
                                "Restoring cached DFL aligned facesets from S3 ($0/GB)...",
                            )
                        s3_syncer.download_file(
                            f"{s3_run_prefix}/dfl_workspace/aligned_cache.tar",
                            tar_local,
                            expected_size=rsize,
                            expected_etag=retag,
                        )
                        if unpack_aligned_cache_tar(tar_local, dfl_ws):
                            logger.info("Restored aligned_cache.tar from S3 into %s (skipping re-extraction)", dfl_ws)
                model_prefix_full = s3_syncer.s3_key(f"{s3_run_prefix}/dfl_workspace/model/")
                if not any(model_dir.glob("*_data.dat")) and any(
                    k.startswith(model_prefix_full) for k in remote_ws
                ):
                    if progress_cb:
                        progress_cb(
                            0.06,
                            start_step,
                            target_steps,
                            start_step,
                            target_steps,
                            0.0,
                            "Restoring SAEHD checkpoint weights from S3 ($0/GB)...",
                        )
                    s3_syncer.sync_s3_to_dir(f"{s3_run_prefix}/dfl_workspace/model", model_dir)
                # Also sync existing metrics/previews from S3 if missing locally so progress is contiguous
                if not metrics_path.is_file():
                    remote_run = s3_syncer.list_remote_objects(s3_run_prefix)
                    m_full = s3_syncer.s3_key(f"{s3_run_prefix}/metrics.jsonl")
                    if m_full in remote_run:
                        s3_syncer.download_file(f"{s3_run_prefix}/metrics.jsonl", metrics_path)
                    s3_syncer.sync_s3_to_dir(f"{s3_run_prefix}/previews", previews_dir)

                # If S3 had checkpoint weights & checkpoint_saved.json / metrics, advance start_step accurately
                ckpt_marker = model_dir / "checkpoint_saved.json"
                if ckpt_marker.is_file():
                    try:
                        ck_data = json.loads(ckpt_marker.read_text(encoding="utf-8"))
                        ck_step = int(ck_data.get("step", 0))
                        if ck_step > start_step and ck_step <= target_steps:
                            start_step = ck_step
                            meta.current_step = start_step
                    except (OSError, ValueError, json.JSONDecodeError):
                        pass

            # 0c. V4.4 Cross-Video Fast Fine-Tune Warm-Start (non-destructive copy from base run)
            if (
                cfg.base_run_project_id
                and cfg.base_run_id
                and not (model_dir.is_dir() and any(model_dir.glob("*_data.dat")))
            ):
                base_pid = cfg.base_run_project_id
                base_rid = cfg.base_run_id
                base_run_dir = self.ws.training_run_dir(base_pid, base_rid)
                base_model_dir = base_run_dir / "dfl_workspace" / "model"
                base_s3_prefix = f"projects/{base_pid}/training_runs/{base_rid}/dfl_workspace"

                if progress_cb:
                    progress_cb(
                        0.05,
                        start_step,
                        target_steps,
                        start_step,
                        target_steps,
                        0.0,
                        f"Warm-starting SAEHD weights from {base_pid}/{base_rid}...",
                    )
                if base_model_dir.is_dir() and any(base_model_dir.glob("*_data.dat")):
                    sync_dir_atomic(base_model_dir, model_dir)
                elif s3_syncer is not None:
                    s3_syncer.sync_s3_to_dir(f"{base_s3_prefix}/model", model_dir)

                # CRITICAL: Strip base run's checkpoint_saved.json so new fine-tune starts cleanly at step 0
                (model_dir / "checkpoint_saved.json").unlink(missing_ok=True)
                if not any(model_dir.glob("*_data.dat")):
                    raise RuntimeError(
                        f"Base SAEHD checkpoint weights (*_data.dat) not found locally or in S3 for "
                        f"{base_pid}/{base_rid}. External .dfm files are inference-only and cannot be fine-tuned."
                    )

                # Optionally inherit ONLY `data_src/aligned/` from base run (never copy old video's `data_dst/`)
                src_aligned_dest = dfl_ws / "data_src" / "aligned"
                has_local_src = src_aligned_dest.is_dir() and (
                    any(src_aligned_dest.glob("*.jpg")) or any(src_aligned_dest.glob("*.png"))
                )
                if cfg.inherit_base_src_aligned and not has_local_src:
                    base_src_dir = base_run_dir / "dfl_workspace" / "data_src" / "aligned"
                    base_tar_local = base_run_dir / "dfl_workspace" / "aligned_cache.tar"
                    if base_src_dir.is_dir() and (
                        any(base_src_dir.glob("*.jpg")) or any(base_src_dir.glob("*.png"))
                    ):
                        sync_dir_atomic(base_src_dir, src_aligned_dest)
                    elif base_tar_local.is_file():
                        unpack_src_aligned_from_tar(base_tar_local, dfl_ws)
                    elif s3_syncer is not None:
                        tmp_tar = dfl_ws / ".base_aligned_cache.tar"
                        try:
                            remote_base = s3_syncer.list_remote_objects(base_s3_prefix)
                            tar_k = s3_syncer.s3_key(f"{base_s3_prefix}/aligned_cache.tar")
                            if tar_k in remote_base:
                                rsize, retag = remote_base[tar_k]
                                s3_syncer.download_file(
                                    f"{base_s3_prefix}/aligned_cache.tar",
                                    tmp_tar,
                                    expected_size=rsize,
                                    expected_etag=retag,
                                )
                                unpack_src_aligned_from_tar(tmp_tar, dfl_ws)
                        finally:
                            tmp_tar.unlink(missing_ok=True)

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
            if not (dfl_ws / "export_manifest.json").is_file() or not _has_aligned_faces(dfl_ws):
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
                # Build visual contact sheet of cropped/rotated aligned faces for Studio UI inspection
                gallery_path = build_aligned_gallery_png(
                    dfl_ws / "data_src" / "aligned",
                    dfl_ws / "data_dst" / "aligned",
                    previews_dir / "aligned_gallery.png",
                )
                if using_scratch:
                    # Persist aligned facesets + manifest + gallery to workspace once so future runs skip extraction
                    copy_file_atomic(dfl_ws / "export_manifest.json", drive_dfl_ws / "export_manifest.json")
                    sync_dir_atomic(dfl_ws / "data_src" / "aligned", drive_dfl_ws / "data_src" / "aligned")
                    sync_dir_atomic(dfl_ws / "data_dst" / "aligned", drive_dfl_ws / "data_dst" / "aligned")
                    if gallery_path is not None and gallery_path.is_file():
                        copy_file_atomic(gallery_path, drive_previews_dir / "aligned_gallery.png")

                # Archive & upload aligned_cache.tar + aligned_gallery.png to S3 immediately ($0/GB same-region resume!)
                if s3_syncer is not None:
                    tar_path = pack_aligned_cache_tar(dfl_ws, dfl_ws / "aligned_cache.tar")
                    s3_syncer.upload_file(tar_path, f"{s3_run_prefix}/dfl_workspace/aligned_cache.tar")
                    s3_syncer.upload_file(
                        dfl_ws / "export_manifest.json",
                        f"{s3_run_prefix}/dfl_workspace/export_manifest.json",
                    )
                    if gallery_path is not None and gallery_path.is_file():
                        s3_syncer.upload_file(gallery_path, f"{s3_run_prefix}/previews/aligned_gallery.png")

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
            live_log_mirror = self.ws.root / "driver.log"
            try:
                live_log_mirror.write_text("", encoding="utf-8")
            except OSError:
                pass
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
            with self._proc_lock:
                self._active_proc = proc

            def _drain_driver_stdout() -> None:
                if proc.stdout is None:
                    return
                try:
                    with (
                        open(driver_log_path, "a", encoding="utf-8", errors="replace") as log_fh,
                        open(live_log_mirror, "a", encoding="utf-8", errors="replace") as live_fh,
                    ):
                        for raw_line in proc.stdout:
                            tail_lines.append(raw_line.rstrip("\r\n"))
                            log_fh.write(raw_line)
                            log_fh.flush()
                            live_fh.write(raw_line)
                            live_fh.flush()
                except OSError:
                    for raw_line in proc.stdout:
                        tail_lines.append(raw_line.rstrip("\r\n"))

            drain_thread = threading.Thread(
                target=_drain_driver_stdout,
                name=f"dfl-stdout-{run_id}",
                daemon=True,
            )
            drain_thread.start()

            s3_mirror = AsyncS3CheckpointSyncer(s3_syncer) if s3_syncer is not None else None
            last_step_seen = start_step
            last_ckpt_step_synced = start_step
            last_dat_mtime = _latest_model_dat_mtime(model_dir)
            last_marker_mtime = (
                (model_dir / "checkpoint_saved.json").stat().st_mtime
                if (model_dir / "checkpoint_saved.json").is_file()
                else 0.0
            )
            last_heartbeat_ts = time.perf_counter()
            try:
                while proc.poll() is None:
                    # Immediately mirror final checkpoint weights to S3 when a segment finishes (before export_dfm!)
                    marker_f = model_dir / "checkpoint_saved.json"
                    if marker_f.is_file():
                        m_mtime = marker_f.stat().st_mtime
                        if m_mtime > last_marker_mtime + 0.1:
                            last_marker_mtime = m_mtime
                            last_dat_mtime = _latest_model_dat_mtime(model_dir)
                            if using_scratch and model_dir.is_dir():
                                sync_dir_atomic(model_dir, drive_dfl_ws / "model")
                            if s3_mirror is not None and model_dir.is_dir():
                                s3_mirror.enqueue_dir(model_dir, f"{s3_run_prefix}/dfl_workspace/model")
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
                            cur_dat_mtime = _latest_model_dat_mtime(model_dir)
                            should_sync_ckpt = (
                                (step_now - last_ckpt_step_synced) >= max(1, cfg.checkpoint_interval)
                                or (cur_dat_mtime > last_dat_mtime + 0.1)
                            )
                            if should_sync_ckpt:
                                last_ckpt_step_synced = step_now
                                last_dat_mtime = cur_dat_mtime
                                if using_scratch and model_dir.is_dir():
                                    sync_dir_atomic(model_dir, drive_dfl_ws / "model")
                            self._sync_artifacts_to_meta(
                                meta, run_id, drive_previews_dir, drive_dfl_ws / "model", drive_dfm_path
                            )
                            self.ws.save_training_run(meta)
                            if s3_mirror is not None:
                                s3_mirror.enqueue_dir(previews_dir, f"{s3_run_prefix}/previews")
                                if metrics_path.is_file():
                                    s3_mirror.enqueue_file(
                                        metrics_path, f"{s3_run_prefix}/metrics.jsonl"
                                    )
                                s3_mirror.enqueue_file(
                                    run_dir / "run.json", f"{s3_run_prefix}/run.json"
                                )
                                if should_sync_ckpt and model_dir.is_dir():
                                    s3_mirror.enqueue_dir(model_dir, f"{s3_run_prefix}/dfl_workspace/model")
                            if progress_cb:
                                elapsed = max(1e-3, time.perf_counter() - t_start)
                                sps = float(latest.get("steps_per_sec") or ((step_now - start_step) / elapsed))
                                st_name, st_start, st_end = _stage_window_for_step(step_now, target_steps, cfg)
                                st_total = max(1, st_end - st_start)
                                st_done = max(0, min(st_total, step_now - st_start))
                                st_pct = min(0.99, st_done / st_total)
                                progress_cb(
                                    st_pct,
                                    st_done,
                                    st_total,
                                    st_done,
                                    st_total,
                                    sps,
                                    (
                                        f"DFL SAEHD Stage {st_name} · {st_done:,}/{st_total:,} "
                                        f"(Total {step_now:,}/{target_steps:,}) · Loss {loss_now:.4f}"
                                    ),
                                )
                    elif progress_cb and (time.perf_counter() - last_heartbeat_ts) >= 20.0:
                        last_heartbeat_ts = time.perf_counter()
                        st_name, st_start, st_end = _stage_window_for_step(
                            max(1, last_step_seen), target_steps, cfg
                        )
                        st_total = max(1, st_end - st_start)
                        st_done = max(0, min(st_total, last_step_seen - st_start))
                        progress_cb(
                            min(0.99, max(0.01, st_done / st_total)),
                            st_done,
                            st_total,
                            st_done,
                            st_total,
                            0.0,
                            f"DFL SAEHD Stage {st_name} · Initializing GPU graph & samples…",
                        )
                    time.sleep(poll_interval_sec)

                drain_thread.join(timeout=10.0)
                if using_scratch and driver_log_path.is_file():
                    copy_file_atomic(driver_log_path, drive_dfl_ws / "driver.log")
                if proc.returncode != 0 and not self._stop_requested.is_set():
                    tail = "\n".join(tail_lines)
                    raise RuntimeError(
                        f"DFL headless trainer exited with code {proc.returncode}:\n{tail}"
                    )

                # Final authoritative sync from local NVMe scratch back to workspace & S3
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
                    if driver_log_path.is_file():
                        s3_mirror.enqueue_file(driver_log_path, f"{s3_run_prefix}/dfl_workspace/driver.log")
                    s3_mirror.flush()
            finally:
                with self._proc_lock:
                    self._active_proc = None
                if s3_mirror is not None:
                    s3_mirror.close()

            # Final sync of metrics, previews, model dir, and exported model.dfm
            recs = _read_latest_metrics(drive_metrics_path)
            if recs:
                latest = recs[-1]
                meta.current_step = max(meta.current_step, int(latest.get("step", last_step_seen)))
                stage_now = str(latest.get("stage", meta.current_stage))
                if stage_now in ("A", "B", "C"):
                    meta.current_stage = stage_now  # type: ignore[assignment]
                meta.latest_loss = round(
                    float(latest.get("total_loss", latest.get("loss_total", 0.0))), 5
                )
            elif not self._stop_requested.is_set():
                meta.current_step = target_steps

            self._sync_artifacts_to_meta(
                meta, run_id, drive_previews_dir, drive_dfl_ws / "model", drive_dfm_path
            )
            if self._stop_requested.is_set() and meta.current_step < target_steps:
                meta.status = "paused"
            else:
                meta.status = "completed"
            self.ws.save_training_run(meta)
            if s3_syncer is not None:
                s3_syncer.upload_file(run_dir / "run.json", f"{s3_run_prefix}/run.json")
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
