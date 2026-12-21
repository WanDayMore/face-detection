"""Prepare real DeepFaceLab `data_src`/`data_dst` workspaces from multi-video source datasets & verified Stage 1 tracks."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from face_pipeline.dense.dataset_builder import ensure_source_video_frames_extracted
from face_pipeline.stage1.edits import TrackResolver, iter_chunk_records
from face_pipeline.stage2.reference_fusion import IMAGE_EXTENSIONS
from face_pipeline.storage.schemas import (
    FrameRecord,
    TrimWindow,
    validate_v2_duration_or_trim,
)
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_json
from face_pipeline.video.reader import iter_video_frames

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, int, int, int, int, float, str], None]
CommandRunner = Callable[[list[str], Path | None], None]


def discover_dfl_runtime() -> tuple[Path | None, Path | None]:
    """Locate the isolated Colab Micromamba `dfl` Python binary and cloned `DeepFaceLab` repository."""
    py_candidates: list[Path] = []
    env_py = os.environ.get("FACE_PIPELINE_DFL_PYTHON", "").strip()
    if env_py:
        py_candidates.append(Path(env_py))
    py_candidates.extend(
        [
            Path("/content/micromamba/envs/dfl/bin/python"),
            Path("/root/micromamba/envs/dfl/bin/python"),
            Path("/opt/conda/envs/dfl/bin/python"),
        ]
    )

    repo_candidates: list[Path] = []
    env_repo = os.environ.get("FACE_PIPELINE_DFL_REPO", "").strip()
    if env_repo:
        repo_candidates.append(Path(env_repo))
    repo_candidates.extend(
        [
            Path("/content/DeepFaceLab"),
            Path("/content/drive/MyDrive/DeepFaceLab"),
        ]
    )

    found_py = next((p for p in py_candidates if p.is_file()), None)
    found_repo = next((p for p in repo_candidates if (p / "main.py").is_file()), None)
    return found_py, found_repo


def _default_command_runner(cmd: list[str], cwd: Path | None = None) -> None:
    logger.info("Running DFL command: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _mask_non_target_faces(frame_bgr: np.ndarray, rec: FrameRecord, target_track_id: int) -> np.ndarray:
    """In multi-person frames, softly blur/mask non-target faces so DFL s3fd ONLY extracts the verified target Track ID."""
    others = [f for f in rec.faces if f.track_id != target_track_id]
    if not others:
        return frame_bgr
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    for face in others:
        x1, y1, x2, y2 = [round(float(v)) for v in face.bbox]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = round(bw * 0.15)
        pad_y = round(bh * 0.15)
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(fw, x2 + pad_x)
        ry2 = min(fh, y2 + pad_y)
        if rx2 > rx1 and ry2 > ry1:
            out[ry1:ry2, rx1:rx2] = np.array([112, 112, 112], dtype=np.uint8)
    return out


def prepare_dfl_workspace(
    workspace: WorkspaceManager,
    project_id: str,
    run_id: str,
    source_dataset_id: str,
    track_id: int,
    *,
    trim_window: TrimWindow | None = None,
    face_type: Literal["wf", "head"] = "wf",
    use_xseg: bool = True,
    dfl_python: Path | None = None,
    dfl_repo: Path | None = None,
    work_dfl_ws: Path | None = None,
    staged_video_path: Path | None = None,
    run_dfl_extract: bool = True,
    max_dst_frames: int = 3600,
    min_det_score: float = 0.45,
    progress_cb: ProgressCallback | None = None,
    command_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Build `dfl_workspace/` with multi-video `data_src/raw` + verified-track `data_dst/raw`, then run DFL WF extract & XSeg."""
    manifest = workspace.load_project(project_id)
    start_frame, end_frame = validate_v2_duration_or_trim(manifest.video, trim_window)

    video_path = staged_video_path or workspace.resolve_project_path(project_id, manifest.video.relative_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Source target video missing: {video_path}")

    src_ds_dir = workspace.source_dataset_dir(project_id, source_dataset_id)
    if not src_ds_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory missing: {src_ds_dir}")

    chunk_paths = sorted(workspace.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    if not chunk_paths:
        raise RuntimeError("Stage 1 tracking data not found; run Stage 1 before DFL workspace export.")

    run_dir = workspace.training_run_dir(project_id, run_id)
    dfl_ws = work_dfl_ws or (run_dir / "dfl_workspace")
    src_raw_dir = dfl_ws / "data_src" / "raw"
    src_aligned_dir = dfl_ws / "data_src" / "aligned"
    dst_raw_dir = dfl_ws / "data_dst" / "raw"
    dst_aligned_dir = dfl_ws / "data_dst" / "aligned"
    model_dir = dfl_ws / "model"
    for d in (src_raw_dir, src_aligned_dir, dst_raw_dir, dst_aligned_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Populate data_src/raw from ALL uploaded photos + ALL extracted frames from multiple reference videos
    photo_paths = sorted(
        p for p in src_ds_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    video_paths, vid_frames = ensure_source_video_frames_extracted(src_ds_dir)
    all_src_images = [*photo_paths, *vid_frames]
    if not all_src_images:
        raise ValueError(f"Source dataset '{source_dataset_id}' contains no readable photos or video frames.")

    for old in src_raw_dir.glob("*"):
        if old.is_file():
            old.unlink(missing_ok=True)
    for idx, img_path in enumerate(all_src_images):
        ext = img_path.suffix.lower() if img_path.suffix else ".jpg"
        dest = src_raw_dir / f"src_{idx:05d}{ext}"
        shutil.copy2(img_path, dest)

    # 2. Resolve verified Stage 1 tracks (applying merges/splits/ignores/reassignments) within [start_frame, end_frame)
    edits = workspace.load_edits(project_id)
    resolver = TrackResolver(edits)
    frames_for_track: dict[int, FrameRecord] = {}
    for raw_rec in iter_chunk_records(chunk_paths):
        if raw_rec.frame_idx < start_frame or raw_rec.frame_idx >= end_frame:
            continue
        rec = resolver.resolve_frame(raw_rec, drop_ignored=True)
        matched = [f for f in rec.faces if f.track_id == track_id and f.det_score >= min_det_score]
        if matched:
            frames_for_track[rec.frame_idx] = rec

    if not frames_for_track:
        raise ValueError(
            f"No verified frames found for Track #{track_id} inside [{start_frame}, {end_frame})."
        )

    available_indices = sorted(frames_for_track.keys())
    if len(available_indices) > max_dst_frames:
        picks = np.linspace(0, len(available_indices) - 1, max_dst_frames)
        selected_set = {available_indices[round(p)] for p in picks}
    else:
        selected_set = set(available_indices)

    for old in dst_raw_dir.glob("*"):
        if old.is_file():
            old.unlink(missing_ok=True)

    dst_written = 0
    total_target = len(selected_set)
    io_workers = min(8, max(2, os.cpu_count() or 4))

    def _write_dst_jpg(dest_path: Path, bgr: np.ndarray) -> None:
        cv2.imwrite(str(dest_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    with ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="dfl-dst-stage") as pool:
        pending_writes = []
        for df in iter_video_frames(
            video_path,
            start_frame=start_frame,
            end_frame=end_frame,
            fps_hint=manifest.video.fps,
        ):
            if df.frame_idx not in selected_set:
                continue
            rec = frames_for_track[df.frame_idx]
            clean_frame = _mask_non_target_faces(df.bgr, rec, target_track_id=track_id)
            dest_jpg = dst_raw_dir / f"dst_{df.frame_idx:06d}.jpg"
            pending_writes.append(pool.submit(_write_dst_jpg, dest_jpg, clean_frame))
            if len(pending_writes) >= io_workers * 3:
                pending_writes.pop(0).result()
            dst_written += 1
            if progress_cb and (dst_written % 50 == 0 or dst_written == total_target):
                progress_cb(
                    0.25 * (dst_written / max(1, total_target)),
                    1,
                    1,
                    dst_written,
                    total_target,
                    0.0,
                    f"Staging DFL target frames ({dst_written}/{total_target})",
                )
        for fut in pending_writes:
            fut.result()

    # 3. Optionally execute real DeepFaceLab `extract` (whole_face/head) + generic `xseg apply` inside isolated `dfl` env
    commands_run: list[list[str]] = []
    if run_dfl_extract:
        auto_py, auto_repo = discover_dfl_runtime()
        py_bin = dfl_python or auto_py
        repo_dir = dfl_repo or auto_repo
        runner = command_runner or _default_command_runner
        if py_bin is not None and repo_dir is not None:
            dfl_face_type = "whole_face" if face_type == "wf" else "head"
            main_py = str(repo_dir / "main.py")
            for label, raw_d, aln_d in (
                ("data_src", src_raw_dir, src_aligned_dir),
                ("data_dst", dst_raw_dir, dst_aligned_dir),
            ):
                cmd = [
                    str(py_bin),
                    main_py,
                    "extract",
                    "--input-dir",
                    str(raw_d),
                    "--output-dir",
                    str(aln_d),
                    "--detector",
                    "s3fd",
                    "--face-type",
                    dfl_face_type,
                    "--max-faces-from-image",
                    "1",
                    "--image-size",
                    "512",
                    "--jpeg-quality",
                    "95",
                    "--no-output-debug",
                ]
                runner(cmd, repo_dir)
                commands_run.append(cmd)
                if progress_cb:
                    progress_cb(0.35 if label == "data_src" else 0.45, 1, 1, dst_written, total_target, 0.0, f"DFL {dfl_face_type} extract complete for {label}")

            if use_xseg:
                # Apply DFL generic XSeg mask if generic XSeg weights exist in repo or workspace
                generic_xseg_candidates = [
                    repo_dir / "modelhub" / "XSeg",
                    workspace.models_dir / "dfl_xseg_generic",
                ]
                xseg_model_dir = next((p for p in generic_xseg_candidates if p.is_dir()), None)
                if xseg_model_dir is not None:
                    for aln_d in (src_aligned_dir, dst_aligned_dir):
                        xcmd = [
                            str(py_bin),
                            main_py,
                            "xseg",
                            "apply",
                            "--input-dir",
                            str(aln_d),
                            "--model-dir",
                            str(xseg_model_dir),
                        ]
                        runner(xcmd, repo_dir)
                        commands_run.append(xcmd)

    export_manifest: dict[str, Any] = {
        "project_id": project_id,
        "run_id": run_id,
        "source_dataset_id": source_dataset_id,
        "track_id": track_id,
        "face_type": face_type,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "src_photo_count": len(photo_paths),
        "src_video_count": len(video_paths),
        "src_raw_count": len(all_src_images),
        "dst_raw_count": dst_written,
        "dfl_workspace": str(dfl_ws),
        "commands_run": commands_run,
    }
    atomic_write_json(dfl_ws / "export_manifest.json", export_manifest)
    return export_manifest
