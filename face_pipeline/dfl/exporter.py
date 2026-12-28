"""Prepare real DeepFaceLab `data_src`/`data_dst` workspaces from multi-video source datasets & verified Stage 1 tracks."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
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


_VERIFIED_DFL_PYTHONS: set[str] = set()

_DFL_SITECUSTOMIZE_CODE = '''"""Auto-loaded Python 3.10 + NumPy 1.26 + Headless shim for iperov/DeepFaceLab parent & child processes."""
import builtins
import collections
import collections.abc
import importlib.abc
import inspect
import os
import sys

# 1. Python 3.10+ collections & inspect compatibility aliases
for _abc_name in ("Iterable", "Iterator", "Mapping", "MutableMapping", "Sequence", "MutableSequence", "Callable", "Set", "MutableSet"):
    if not hasattr(collections, _abc_name) and hasattr(collections.abc, _abc_name):
        setattr(collections, _abc_name, getattr(collections.abc, _abc_name))

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]

# 2. NumPy 1.24-1.26 removed scalar aliases used across DeepFaceLab (S3FD, FAN, imagelib, SampleProcessor)
try:
    import warnings as _warnings
    import numpy as _np

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", FutureWarning)
        for _alias, _target in (
            ("bool", bool),
            ("int", int),
            ("float", float),
            ("complex", complex),
            ("object", object),
            ("str", str),
        ):
            if _alias not in _np.__dict__:
                setattr(_np, _alias, _target)
except Exception:
    pass

# 2b. OpenCV 4.8+ strictly rejects numpy scalar types (e.g. np.int64) in `center` / `dsize` / `pt` tuples
# used throughout legacy DeepFaceLab (`core/imagelib/warp.py:146`, `SampleProcessor.py`, `LandmarksProcessor.py`).
# Also pin OpenCV to 1 thread per multiprocessing worker so SubprocessGenerator workers never oversubscribe CPU cores.
try:
    import cv2 as _cv2

    if os.environ.get("OPENCV_NUM_THREADS") == "1":
        try:
            _cv2.setNumThreads(1)
            _cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass

    if not getattr(_cv2, "_fp_opencv48_patched", False):
        _orig_get_rot = _cv2.getRotationMatrix2D

        def _compat_get_rot(center, angle, scale):
            return _orig_get_rot((float(center[0]), float(center[1])), float(angle), float(scale))

        _cv2.getRotationMatrix2D = _compat_get_rot

        _orig_resize = _cv2.resize

        def _compat_resize(src, dsize, *args, **kwargs):
            if dsize is not None:
                dsize = (int(dsize[0]), int(dsize[1]))
            return _orig_resize(src, dsize, *args, **kwargs)

        _cv2.resize = _compat_resize

        _orig_warp_affine = _cv2.warpAffine

        def _compat_warp_affine(src, M, dsize, *args, **kwargs):
            if dsize is not None:
                dsize = (int(dsize[0]), int(dsize[1]))
            return _orig_warp_affine(src, M, dsize, *args, **kwargs)

        _cv2.warpAffine = _compat_warp_affine

        _orig_circle = _cv2.circle

        def _compat_circle(img, center, radius, color, *args, **kwargs):
            return _orig_circle(img, (int(center[0]), int(center[1])), int(radius), color, *args, **kwargs)

        _cv2.circle = _compat_circle

        _orig_ellipse = _cv2.ellipse

        def _compat_ellipse(img, center, axes, *args, **kwargs):
            if (
                isinstance(center, (tuple, list))
                and len(center) == 2
                and isinstance(axes, (tuple, list))
                and len(axes) == 2
            ):
                center = (int(center[0]), int(center[1]))
                axes = (int(axes[0]), int(axes[1]))
            return _orig_ellipse(img, center, axes, *args, **kwargs)

        _cv2.ellipse = _compat_ellipse

        _orig_line = _cv2.line

        def _compat_line(img, pt1, pt2, color, *args, **kwargs):
            return _orig_line(img, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), color, *args, **kwargs)

        _cv2.line = _compat_line

        _orig_rect = _cv2.rectangle

        def _compat_rect(img, pt1, pt2, *args, **kwargs):
            if (
                isinstance(pt1, (tuple, list))
                and len(pt1) == 2
                and isinstance(pt2, (tuple, list))
                and len(pt2) == 2
            ):
                pt1 = (int(pt1[0]), int(pt1[1]))
                pt2 = (int(pt2[0]), int(pt2[1]))
            return _orig_rect(img, pt1, pt2, *args, **kwargs)

        _cv2.rectangle = _compat_rect
        _cv2._fp_opencv48_patched = True
except Exception:
    pass

# 3. Prevent EOFError on interactive prompts (e.g. `xseg apply` or `ask_choose_device_idxs`) in headless mode
if os.environ.get("FACE_PIPELINE_DFL_HEADLESS") == "1":
    builtins.input = lambda prompt="": ""

# 4. Prevent SubprocessorBase 60s watchdog from killing GPU workers during first-run TF 2.15 PTX compilation
class _DFLSubprocessorPatchFinder(importlib.abc.MetaPathFinder):
    _patched = False

    def find_spec(self, fullname, path, target=None):
        if not self._patched and fullname == "core.joblib.SubprocessorBase":
            self._patched = True
        return None


def _wrap_subprocessor_if_loaded() -> None:
    mod = sys.modules.get("core.joblib")
    sub_cls = getattr(mod, "Subprocessor", None) if mod is not None else None
    if sub_cls is not None and not getattr(sub_cls, "_fp_timeout_patched", False):
        orig_run = sub_cls.run

        def _patched_run(self):
            if getattr(self, "no_response_time_sec", 0) and 0 < self.no_response_time_sec < 600:
                self.no_response_time_sec = 600
            return orig_run(self)

        sub_cls.run = _patched_run
        sub_cls._fp_timeout_patched = True
'''


def ensure_dfl_shim_dir() -> Path:
    """Write `sitecustomize.py` & `usercustomize.py` into a temp dir so every DFL parent & child loads shims."""
    shim_dir = Path(tempfile.gettempdir()) / "face_pipeline_dfl_shims"
    shim_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("sitecustomize.py", "usercustomize.py", "dfl_compat_shims.py"):
        fpath = shim_dir / fname
        if not fpath.is_file() or fpath.read_text(encoding="utf-8") != _DFL_SITECUSTOMIZE_CODE:
            fpath.write_text(_DFL_SITECUSTOMIZE_CODE, encoding="utf-8")
    return shim_dir


def build_dfl_subprocess_env(dfl_repo: Path | None = None) -> dict[str, str]:
    """Construct environment variables with Python 3.10/NumPy 1.26 `sitecustomize.py` & TF 2.15 GPU settings."""
    env = os.environ.copy()
    shim_dir = ensure_dfl_shim_dir()
    py_paths: list[str] = [str(shim_dir)]
    if dfl_repo is not None:
        py_paths.append(str(dfl_repo.resolve()))
    existing_pp = env.get("PYTHONPATH", "").strip()
    if existing_pp:
        py_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    env.setdefault("TF_GPU_THREAD_MODE", "gpu_private")
    # Prevent OpenCV / BLAS / OpenMP nested thread oversubscription inside DFL's SubprocessGenerator workers
    env["OPENCV_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["FACE_PIPELINE_DFL_HEADLESS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def ensure_dfl_python_deps(py_bin: Path, dfl_repo: Path | None = None) -> None:
    """Auto-heal missing lightweight packages (e.g. `numexpr`) in an existing isolated `dfl` Micromamba env."""
    key = str(py_bin.resolve())
    if key in _VERIFIED_DFL_PYTHONS:
        return
    # Only auto-install inside dedicated `dfl` environments (never mutate local system/test Python)
    is_dedicated_dfl_env = "dfl" in py_bin.parts or os.environ.get("FACE_PIPELINE_DFL_PYTHON", "").strip() == str(py_bin)
    if is_dedicated_dfl_env and (dfl_repo is not None and (dfl_repo / "core" / "leras").is_dir()):
        chk = subprocess.run(
            [str(py_bin), "-c", "import numexpr, onnx, tf2onnx"],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if chk.returncode != 0:
            logger.info("Auto-healing missing/incompatible DFL deps (numexpr, onnx==1.16.2) in %s...", py_bin)
            subprocess.run(
                [str(py_bin), "-m", "pip", "install", "--quiet", "--prefer-binary", "numexpr>=2.8", "onnx==1.16.2"],
                check=False,
                timeout=120,
            )
        # Also install a `.pth` startup hook in the isolated `dfl` site-packages so shims run even if stdlib has sitecustomize.py
        sp_probe = subprocess.run(
            [str(py_bin), "-c", "import site; print(site.getsitepackages()[0])"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if sp_probe.returncode == 0 and sp_probe.stdout.strip():
            sp_dir = Path(sp_probe.stdout.strip())
            if sp_dir.is_dir():
                (sp_dir / "dfl_compat_shims.py").write_text(_DFL_SITECUSTOMIZE_CODE, encoding="utf-8")
                (sp_dir / "dfl_compat_shims.pth").write_text("import dfl_compat_shims\n", encoding="utf-8")
    _VERIFIED_DFL_PYTHONS.add(key)


def _default_command_runner(cmd: list[str], cwd: Path | None = None) -> None:
    logger.info("Running DFL command: %s", " ".join(cmd))
    env = build_dfl_subprocess_env(cwd)
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        lines = [ln for ln in (res.stdout or "").splitlines() if ln.strip()]
        tail = "\n".join(lines[-45:]) if lines else "(no stdout/stderr output captured)"
        raise RuntimeError(
            f"DeepFaceLab command failed (exit {res.returncode}): {' '.join(cmd)}\n"
            f"--- DeepFaceLab Output ---\n{tail}"
        )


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


def unpack_src_aligned_from_tar(tar_path: Path, dfl_ws: Path) -> int:
    """Safely extract ONLY `data_src/aligned/*` from a base run's `aligned_cache.tar` (ignoring `data_dst/`)."""
    if not tar_path.is_file():
        return 0
    src_aligned_dir = dfl_ws / "data_src" / "aligned"
    src_aligned_dir.mkdir(parents=True, exist_ok=True)
    base_resolved = dfl_ws.resolve()
    extracted = 0
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            norm = member.name.replace("\\", "/").lstrip("./")
            if not norm.startswith("data_src/aligned/") or not member.isfile():
                continue
            dest = (dfl_ws / norm).resolve()
            try:
                dest.relative_to(base_resolved)
            except ValueError as exc:
                raise ValueError(f"Blocked unsafe aligned_cache.tar member: {member.name}") from exc
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh:
                dest.write_bytes(src_fh.read())
            extracted += 1
    return extracted


def prepare_dfl_workspace(
    workspace: WorkspaceManager,
    project_id: str,
    run_id: str,
    source_dataset_id: str | None,
    track_id: int,
    *,
    trim_window: TrimWindow | None = None,
    face_type: Literal["wf", "f", "head"] = "wf",
    use_xseg: bool = True,
    dfl_python: Path | None = None,
    dfl_repo: Path | None = None,
    work_dfl_ws: Path | None = None,
    staged_video_path: Path | None = None,
    use_gpu: bool = True,
    run_dfl_extract: bool = True,
    max_dst_frames: int = 3600,
    min_det_score: float = 0.45,
    progress_cb: ProgressCallback | None = None,
    command_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Build `dfl_workspace/` with multi-video `data_src/raw` (or inherited `data_src/aligned`) + verified-track `data_dst/raw`."""
    manifest = workspace.load_project(project_id)
    start_frame, end_frame = validate_v2_duration_or_trim(manifest.video, trim_window)

    video_path = staged_video_path or workspace.resolve_project_path(project_id, manifest.video.relative_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Source target video missing: {video_path}")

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

    # 1. Populate data_src/raw (or reuse already-inherited data_src/aligned from a V4.4 Fine-Tune base run)
    inherited_src_count = sum(
        1 for p in src_aligned_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    photo_paths: list[Path] = []
    video_paths: list[Path] = []
    all_src_images: list[Path] = []

    if source_dataset_id:
        src_ds_dir = workspace.source_dataset_dir(project_id, source_dataset_id)
        if not src_ds_dir.is_dir():
            raise FileNotFoundError(f"Source dataset directory missing: {src_ds_dir}")
        photo_paths = sorted(
            p for p in src_ds_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        video_paths, vid_frames = ensure_source_video_frames_extracted(src_ds_dir)
        all_src_images = [*photo_paths, *vid_frames]
        if not all_src_images and inherited_src_count == 0:
            raise ValueError(f"Source dataset '{source_dataset_id}' contains no readable photos or video frames.")

        for old in src_raw_dir.glob("*"):
            if old.is_file():
                old.unlink(missing_ok=True)
        for idx, img_path in enumerate(all_src_images):
            ext = img_path.suffix.lower() if img_path.suffix else ".jpg"
            dest = src_raw_dir / f"src_{idx:05d}{ext}"
            shutil.copy2(img_path, dest)
    elif inherited_src_count == 0:
        raise ValueError(
            "No source_dataset_id provided and no inherited data_src/aligned faces exist in workspace."
        )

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
            ensure_dfl_python_deps(py_bin, repo_dir)
            dfl_face_type_map = {"wf": "whole_face", "f": "full_face", "head": "head"}
            if face_type not in dfl_face_type_map:
                raise ValueError(f"Unsupported DFL face_type '{face_type}'. Expected one of: wf, f, head.")
            dfl_face_type = dfl_face_type_map[face_type]
            main_py = str(repo_dir / "main.py")
            device_flags = ["--force-gpu-idxs", "0"] if use_gpu else ["--cpu-only"]
            extract_targets: list[tuple[str, Path, Path, bool]] = []
            if all_src_images:
                if inherited_src_count > 0:
                    extra_aln_dir = dfl_ws / "data_src" / "_extra_aligned"
                    extra_aln_dir.mkdir(parents=True, exist_ok=True)
                    extract_targets.append(("data_src", src_raw_dir, extra_aln_dir, True))
                else:
                    extract_targets.append(("data_src", src_raw_dir, src_aligned_dir, False))
            extract_targets.append(("data_dst", dst_raw_dir, dst_aligned_dir, False))

            for label, raw_d, aln_d, merge_into_src in extract_targets:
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
                    *device_flags,
                ]
                runner(cmd, repo_dir)
                commands_run.append(cmd)
                if not any(aln_d.glob("*.jpg")) and not any(aln_d.glob("*.png")):
                    raise RuntimeError(
                        f"DeepFaceLab `extract` finished for {label} ({raw_d}) but produced 0 aligned faces in {aln_d}."
                    )
                if merge_into_src:
                    for extra_f in sorted(aln_d.iterdir()):
                        if extra_f.is_file() and extra_f.suffix.lower() in IMAGE_EXTENSIONS:
                            shutil.copy2(extra_f, src_aligned_dir / f"extra_{extra_f.name}")
                    shutil.rmtree(aln_d, ignore_errors=True)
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
                    xseg_dirs = (
                        [dst_aligned_dir]
                        if (inherited_src_count > 0 and not all_src_images)
                        else [src_aligned_dir, dst_aligned_dir]
                    )
                    for aln_d in xseg_dirs:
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
        "source_dataset_id": source_dataset_id or "",
        "inherited_src_aligned_count": inherited_src_count,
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
