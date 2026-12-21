"""Standalone headless DeepFaceLab SAEHD driver executed inside Colab's isolated `dfl` Micromamba env.

This script intentionally imports ZERO modules from `face_pipeline` so it runs cleanly inside a pinned
Python 3.10 + TensorFlow 2.15 + NumPy 1.26 environment dedicated exclusively to `iperov/DeepFaceLab`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pickle
import queue
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _apply_numpy_compat_shims() -> None:
    """Restore NumPy 1.20–1.23 deprecated aliases used by legacy upstream DeepFaceLab code."""
    for alias, builtin in (
        ("bool", bool),
        ("int", int),
        ("float", float),
        ("complex", complex),
        ("object", object),
        ("str", str),
    ):
        if not hasattr(np, alias):
            setattr(np, alias, builtin)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _seed_pretrained_weights(pretrained_dir: Path | None, model_dir: Path) -> bool:
    """Copy pretrained WF SAEHD weights into `model_dir` only on fresh runs (never overwrites existing checkpoints)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if any(model_dir.glob("*_data.dat")):
        return False
    if pretrained_dir is None or not pretrained_dir.is_dir():
        return False
    copied = 0
    for src_file in pretrained_dir.rglob("*"):
        if src_file.is_file() and src_file.suffix.lower() in {".dat", ".npy", ".h5"}:
            shutil.copy2(src_file, model_dir / src_file.name)
            copied += 1
    return copied > 0


def _patch_saehd_options_dat(model_dir: Path, stage_options: dict[str, Any]) -> None:
    """Inject stage-specific SAEHD hyperparameters directly into `*_SAEHD_data.dat` if present."""
    dat_files = sorted(model_dir.glob("*SAEHD_data.dat"))
    for dat_path in dat_files:
        try:
            with open(dat_path, "rb") as fh:
                data = pickle.load(fh)
            if isinstance(data, dict):
                opts = data.get("options")
                if isinstance(opts, dict):
                    opts.update(stage_options)
                    data["options"] = opts
                    tmp = dat_path.with_suffix(".dat.tmp")
                    with open(tmp, "wb") as out_fh:
                        pickle.dump(data, out_fh)
                    os.replace(tmp, dat_path)
        except (OSError, pickle.UnpicklingError, ValueError) as exc:
            print(f"[dfl_headless_driver] Warning: could not patch {dat_path.name}: {exc}", flush=True)


def _install_non_interactive_io(stage_options: dict[str, Any]) -> None:
    """Patch DeepFaceLab's interactive console prompts so training never blocks on stdin."""
    from core.interact import interact as io_mod  # type: ignore[import-not-found]

    io_mod.input_bool = lambda _s, default_value, help_message=None: bool(default_value)
    io_mod.input_int = lambda _s, default_value, valid_list=None, valid_range=None, add_info=None, help_message=None: int(default_value)
    io_mod.input_number = lambda _s, default_value, valid_list=None, valid_range=None, add_info=None, help_message=None: float(default_value)
    io_mod.input_str = lambda _s, default_value=None, valid_list=None, allow_empty=True, help_message=None: str(
        default_value if default_value is not None else ""
    )
    io_mod.input_process_key = lambda *args, **kwargs: None
    # Expose stage_options for any custom DFL fork reading default options
    io_mod.headless_stage_options = dict(stage_options)


def _save_preview_png(model: Any, dest_path: Path, step: int, target_steps: int, stage: str, loss_val: float) -> bool:
    """Extract DFL's live preview grid and write a titled PNG atomically."""
    try:
        previews = model.get_preview_images()
        if not previews:
            return False
        first = previews[0]
        img = first[0] if isinstance(first, tuple) else first
        if img is None:
            return False
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        header = np.full((28, arr.shape[1], 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(
            header,
            f"DFL SAEHD | Step {step}/{target_steps} | Stage {stage} | Loss {loss_val:.4f}",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 242, 255),
            1,
            cv2.LINE_AA,
        )
        grid = np.vstack([header, arr])
        ok, buf = cv2.imencode(".png", grid)
        if ok:
            _atomic_write_bytes(dest_path, buf.tobytes())
            return True
    except (RuntimeError, ValueError, OSError, AttributeError) as exc:
        print(f"[dfl_headless_driver] Preview capture skipped at step {step}: {exc}", flush=True)
    return False


def _export_dfm_atomic(model: Any, model_dir: Path, dfm_output_path: Path) -> bool:
    """Invoke DFL's `export_dfm()` and atomically copy the newest `.dfm` file to `dfm_output_path`."""
    try:
        if hasattr(model, "export_dfm"):
            model.export_dfm()
        dfm_candidates = sorted(model_dir.glob("*.dfm"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not dfm_candidates:
            return False
        raw = dfm_candidates[0].read_bytes()
        _atomic_write_bytes(dfm_output_path, raw)
        return True
    except (RuntimeError, OSError, AttributeError) as exc:
        print(f"[dfl_headless_driver] Warning: export_dfm failed: {exc}", flush=True)
        return False


class _BackgroundDriveSync:
    """Zero-dependency background syncer mirroring NVMe checkpoints/previews/.dfm to Google Drive without stalling GPU."""

    def __init__(self, drive_run_dir: Path | None) -> None:
        self._drive_run_dir = drive_run_dir
        self._queue: queue.Queue[tuple[Path, Path] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        if self._drive_run_dir is not None:
            self._thread = threading.Thread(target=self._run, name="dfl-drive-sync", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                src, dst = item
                if src.is_file():
                    _atomic_write_bytes(dst, src.read_bytes())
                elif src.is_dir():
                    for child in src.rglob("*"):
                        if child.is_file() and not (child.name.startswith(".") and ".tmp." in child.name):
                            rel = child.relative_to(src)
                            target = dst / rel
                            if target.is_file():
                                s_st = child.stat()
                                t_st = target.stat()
                                if s_st.st_size == t_st.st_size and t_st.st_mtime >= s_st.st_mtime - 0.5:
                                    continue
                            _atomic_write_bytes(target, child.read_bytes())
            except OSError as exc:
                print(f"[dfl_headless_driver] Warning: background Drive sync skipped: {exc}", flush=True)
            finally:
                self._queue.task_done()

    def sync_file(self, src: Path, rel_dst: str) -> None:
        if self._drive_run_dir is not None and src.is_file():
            self._queue.put((src, self._drive_run_dir / rel_dst))

    def sync_dir(self, src_dir: Path, rel_dst: str) -> None:
        if self._drive_run_dir is not None and src_dir.is_dir():
            self._queue.put((src_dir, self._drive_run_dir / rel_dst))

    def close(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=300.0)
            self._thread = None


def run_driver(cfg: dict[str, Any]) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_GPU_THREAD_MODE", "gpu_private")
    _apply_numpy_compat_shims()

    dfl_repo = Path(cfg["dfl_repo"]).resolve()
    if str(dfl_repo) not in sys.path:
        sys.path.insert(0, str(dfl_repo))

    model_dir = Path(cfg["model_dir"])
    src_aligned = Path(cfg["src_aligned_dir"])
    dst_aligned = Path(cfg["dst_aligned_dir"])
    previews_dir = Path(cfg["previews_dir"])
    metrics_path = Path(cfg["metrics_path"])
    dfm_output_path = Path(cfg["dfm_output_path"])
    pretrained_dir = Path(cfg["pretrained_model_dir"]) if cfg.get("pretrained_model_dir") else None
    sync_drive_dir = Path(cfg["sync_drive_run_dir"]) if cfg.get("sync_drive_run_dir") else None
    drive_sync = _BackgroundDriveSync(sync_drive_dir)

    previews_dir.mkdir(parents=True, exist_ok=True)
    _seed_pretrained_weights(pretrained_dir, model_dir)

    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    import models as dfl_models  # type: ignore[import-not-found]
    from core.leras import nn as dfl_nn  # type: ignore[import-not-found]

    if hasattr(dfl_nn, "initialize_main_env"):
        dfl_nn.initialize_main_env()

    device_config = (
        dfl_nn.DeviceConfig.GPUIndexes([0])
        if cfg.get("use_gpu", True)
        else dfl_nn.DeviceConfig.CPU()
    )
    dfl_nn.initialize(device_config)

    target_steps = int(cfg["target_steps"])
    preview_interval = max(1, int(cfg.get("preview_interval", 1000)))
    checkpoint_interval = max(1, int(cfg.get("checkpoint_interval", 1000)))
    metric_interval = max(1, min(50, preview_interval))
    stage_segments: list[dict[str, Any]] = cfg["stage_segments"]

    try:
        for seg in stage_segments:
            stage_name = str(seg["stage"])
            seg_end_step = int(seg["end_step"])
            stage_options = dict(seg["options"])

            _patch_saehd_options_dat(model_dir, stage_options)
            _install_non_interactive_io(stage_options)

            saehd_cls = dfl_models.import_model("SAEHD")
            model = saehd_cls(
                is_training=True,
                saved_models_path=model_dir,
                training_data_src_path=src_aligned,
                training_data_dst_path=dst_aligned,
                no_preview=True,
                force_model_name="SAEHD",
                force_gpu_idxs=[0] if cfg.get("use_gpu", True) else [],
                cpu_only=not cfg.get("use_gpu", True),
                silent_start=True,
                debug=False,
            )
            # Ensure active stage options override loaded options cleanly
            if hasattr(model, "options") and isinstance(model.options, dict):
                model.options.update(stage_options)

            steps_in_seg = max(0, seg_end_step - int(seg.get("start_step", 0)))
            done_in_seg = 0
            t0 = time.perf_counter()

            try:
                while done_in_seg < steps_in_seg:
                    step_num = int(seg["start_step"]) + done_in_seg + 1
                    res = model.train_one_iter()
                    done_in_seg += 1

                    # Parse DFL loss tuple (iter, time, src_loss, dst_loss)
                    src_loss = 0.0
                    dst_loss = 0.0
                    if isinstance(res, tuple) and len(res) >= 2:
                        losses = res[1] if isinstance(res[1], (list, tuple)) else res
                        if len(losses) >= 2:
                            src_loss = float(losses[0])
                            dst_loss = float(losses[1])
                    total_loss = src_loss + dst_loss

                    is_final = step_num == target_steps
                    if step_num % metric_interval == 0 or step_num % preview_interval == 0 or is_final:
                        rec = {
                            "step": step_num,
                            "stage": stage_name,
                            "total_loss": round(total_loss, 5),
                            "src_loss": round(src_loss, 5),
                            "dst_loss": round(dst_loss, 5),
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        }
                        with open(metrics_path, "a", encoding="utf-8") as mfh:
                            mfh.write(json.dumps(rec) + "\n")
                            mfh.flush()
                        drive_sync.sync_file(metrics_path, "metrics.jsonl")

                    if step_num % preview_interval == 0 or is_final:
                        prev_name = f"step_{step_num:06d}.png"
                        if _save_preview_png(
                            model,
                            previews_dir / prev_name,
                            step=step_num,
                            target_steps=target_steps,
                            stage=stage_name,
                            loss_val=total_loss,
                        ):
                            drive_sync.sync_file(previews_dir / prev_name, f"previews/{prev_name}")

                    if step_num % checkpoint_interval == 0 or is_final:
                        model.save()
                        _export_dfm_atomic(model, model_dir, dfm_output_path)
                        drive_sync.sync_dir(model_dir, "dfl_workspace/model")
                        drive_sync.sync_file(dfm_output_path, "model.dfm")
            finally:
                model.save()
                _export_dfm_atomic(model, model_dir, dfm_output_path)
                drive_sync.sync_dir(model_dir, "dfl_workspace/model")
                drive_sync.sync_file(dfm_output_path, "model.dfm")
                if hasattr(model, "finalize"):
                    model.finalize()
    finally:
        drive_sync.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless DeepFaceLab SAEHD Training Driver")
    parser.add_argument("--config", required=True, help="Path to driver_config.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_driver(cfg)


if __name__ == "__main__":
    main()
