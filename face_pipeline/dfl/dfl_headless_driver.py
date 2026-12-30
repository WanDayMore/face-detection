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
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Module-level stage options read by top-level picklable `InteractBase` method overrides
_ACTIVE_STAGE_OPTIONS: dict[str, Any] = {}
_ORIG_SUBPROC_GEN_NEXT: Any = None
_STOP_REQUESTED = threading.Event()
_ACTIVE_CHILD_PROC: subprocess.Popen[Any] | None = None


def _handle_graceful_stop_signal(signum: int, _frame: Any) -> None:
    """Handle SIGTERM/SIGINT cleanly so Spot 2-min notices flush `model.save()` + `.dfm` before exit."""
    _STOP_REQUESTED.set()
    child = _ACTIVE_CHILD_PROC
    if child is not None and child.poll() is None:
        try:
            child.terminate()
        except OSError:
            pass
    print(f"[dfl_headless_driver] Received signal {signum}; flushing checkpoint & exiting cleanly...", flush=True)


def _enable_tf32_tensor_cores() -> bool:
    """Enable NVIDIA Ampere/Ada TF32 Tensor Cores (L4 / A10G / A100) for ~1.6-2x faster Conv2D/MatMul."""
    try:
        import tensorflow as tf  # type: ignore[import-not-found]

        enable_fn = getattr(tf.config.experimental, "enable_tensor_float_32_execution", None)
        if callable(enable_fn):
            enable_fn(True)
            return True
    except Exception as exc:  # noqa: BLE001
        print(f"[dfl_headless_driver] TF32 enable skipped: {exc}", flush=True)
    return False

# Structural keys whose values define `.npy` weight tensor shapes in an already-saved `*_SAEHD_data.dat`
_STRUCTURAL_SAEHD_KEYS: frozenset[str] = frozenset(
    {"resolution", "face_type", "archi", "ae_dims", "e_dims", "d_dims", "d_mask_dims"}
)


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


def _resolve_or_normalize_model_name(model_dir: Path) -> str:
    """Resolve `force_model_name` matching `<prefix>_SAEHD_data.dat` so DFL loads pretrained weights instead of first-run.

    In DeepFaceLab `ModelBase`, `get_model_name()` returns `f"{model_name}_SAEHD"` and looks for
    `f"{model_name}_SAEHD_data.dat"`. Community pretrained archives use prefixes like `new_SAEHD_data.dat`
    or `RTM_WF_256_SAEHD_data.dat` (or unprefixed `SAEHD_data.dat`).
    """
    prefixed = sorted(model_dir.glob("*_SAEHD_data.dat"))
    if prefixed:
        name = prefixed[0].name
        prefix = name[: -len("_SAEHD_data.dat")]
        if prefix:
            return prefix

    bare_dat = model_dir / "SAEHD_data.dat"
    if bare_dat.is_file():
        for p in list(model_dir.glob("SAEHD_*")):
            target = model_dir / f"new_{p.name}"
            if not target.exists():
                os.replace(p, target)
        return "new"

    return "new"


def _patch_saehd_options_dat(model_dir: Path, stage_options: dict[str, Any]) -> None:
    """Inject stage-specific runtime/curriculum options into `*_SAEHD_data.dat` while preserving weight-shape keys."""
    dat_files = sorted(model_dir.glob("*SAEHD_data.dat"))
    for dat_path in dat_files:
        try:
            with open(dat_path, "rb") as fh:
                data = pickle.load(fh)
            if isinstance(data, dict):
                opts = data.get("options")
                if isinstance(opts, dict):
                    for k, v in stage_options.items():
                        # Never overwrite structural tensor-shape keys that already exist in saved weights
                        if k in _STRUCTURAL_SAEHD_KEYS and k in opts and opts[k] is not None:
                            continue
                        opts[k] = v
                    # DeepFaceLab only initializes `D_train` (true_face_power) for `df*` architectures, never `liae*`
                    if "liae" in str(opts.get("archi", "")).lower():
                        opts["true_face_power"] = 0.0
                    opts["pretrain"] = False
                    data["options"] = opts
                    if int(data.get("iter", 0) or 0) <= 0 and any(model_dir.glob("*.npy")):
                        data["iter"] = 1
                    tmp = dat_path.with_suffix(".dat.tmp")
                    with open(tmp, "wb") as out_fh:
                        pickle.dump(data, out_fh)
                    os.replace(tmp, dat_path)
        except (OSError, pickle.UnpicklingError, ValueError) as exc:
            print(f"[dfl_headless_driver] Warning: could not patch {dat_path.name}: {exc}", flush=True)


# --- Top-level picklable `InteractBase` overrides (zero local lambdas/closures!) ---


def _lookup_prompt_override(prompt: str, default_value: Any) -> Any:
    p = (prompt or "").strip().lower()
    opts = _ACTIVE_STAGE_OPTIONS
    if not opts:
        return default_value
    mapping: tuple[tuple[str, str], ...] = (
        ("resolution", "resolution"),
        ("face type", "face_type"),
        ("ae architecture", "archi"),
        ("batch_size", "batch_size"),
        ("batch size", "batch_size"),
        ("models and optimizers on gpu", "models_opt_on_gpu"),
        ("eyes and mouth priority", "eyes_mouth_prio"),
        ("uniform yaw", "uniform_yaw"),
        ("blur out mask", "blur_out_mask"),
        ("adabelief", "adabelief"),
        ("use learning rate dropout", "lr_dropout"),
        ("enable random warp", "random_warp"),
        ("random hue/saturation/light", "random_hsv_power"),
        ("true face power", "true_face_power"),
        ("gan power", "gan_power"),
        ("gan patch size", "gan_patch_size"),
        ("gan dimensions", "gan_dims"),
        ("color transfer for src", "ct_mode"),
        ("clip grad", "clipgrad"),
        ("enable pretraining", "pretrain"),
    )
    for needle, key in mapping:
        if needle in p and key in opts:
            return opts[key]
    if "autobackup" in p or "write preview history" in p or "target iteration" in p:
        return default_value
    return default_value


def _io_input_skip_pending(self: Any) -> None:
    _ = self


def _io_input_bool(self: Any, s: str, default_value: bool, help_message: str | None = None) -> bool:
    _ = help_message
    val = _lookup_prompt_override(s, default_value)
    if isinstance(val, str):
        return val.lower() in {"y", "yes", "true", "1"}
    return bool(val)


def _io_input_int(
    self: Any,
    s: str,
    default_value: int,
    valid_list: Any = None,
    valid_range: Any = None,
    add_info: str | None = None,
    help_message: str | None = None,
) -> int:
    _ = (valid_list, valid_range, add_info, help_message)
    return int(_lookup_prompt_override(s, default_value))


def _io_input_number(
    self: Any,
    s: str,
    default_value: float,
    valid_list: Any = None,
    valid_range: Any = None,
    add_info: str | None = None,
    help_message: str | None = None,
) -> float:
    _ = (valid_list, valid_range, add_info, help_message)
    return float(_lookup_prompt_override(s, default_value))


def _io_input_str(
    self: Any,
    s: str,
    default_value: str | None = None,
    valid_list: Any = None,
    allow_empty: bool = True,
    help_message: str | None = None,
) -> str:
    _ = (allow_empty, help_message)
    val = str(_lookup_prompt_override(s, default_value if default_value is not None else ""))
    if valid_list and val not in valid_list and default_value in valid_list:
        return str(default_value)
    return val


def _io_input_process_key(self: Any, *args: Any, **kwargs: Any) -> None:
    _ = (self, args, kwargs)


def _patch_interact_object(io_mod: Any, stage_options: dict[str, Any]) -> None:
    """Patch `InteractBase` methods at the class level using top-level functions so `io_mod` remains 100% picklable."""
    _ACTIVE_STAGE_OPTIONS.clear()
    _ACTIVE_STAGE_OPTIONS.update(stage_options)
    cls = type(io_mod)
    cls.input_skip_pending = _io_input_skip_pending
    cls.input_bool = _io_input_bool
    cls.input_int = _io_input_int
    cls.input_number = _io_input_number
    cls.input_str = _io_input_str
    cls.input_process_key = _io_input_process_key


def _install_non_interactive_io(stage_options: dict[str, Any]) -> None:
    """Patch DeepFaceLab's `core.interact.interact` singleton safely for Linux `spawn` multiprocessing."""
    from core.interact import interact as io_mod  # type: ignore[import-not-found]

    _patch_interact_object(io_mod, stage_options)


def _guarded_generate_next(self: Any) -> Any:
    """Fail fast instead of busy-waiting forever if `SubprocessGenerator` worker process(es) died."""
    proc = getattr(self, "p", None)
    procs = getattr(self, "processes", None)
    tracked: list[Any] = []
    if proc is not None:
        tracked.append(proc)
    if isinstance(procs, (list, tuple)):
        tracked.extend(procs)
    started = [p for p in tracked if getattr(p, "pid", 1) is not None]
    cs_q = getattr(self, "cs_queue", None)
    if started:
        if cs_q is not None:
            while cs_q.empty():
                if not any(p.is_alive() for p in started):
                    raise RuntimeError(
                        "DFL SubprocessGenerator worker process exited unexpectedly. "
                        "Inspect driver.log for the child worker traceback."
                    )
                time.sleep(0.05)
        elif not any(p.is_alive() for p in started):
            raise RuntimeError(
                "DFL SubprocessGenerator worker process exited unexpectedly. "
                "Inspect driver.log for the child worker traceback."
            )
    if _ORIG_SUBPROC_GEN_NEXT is None:
        raise RuntimeError("SubprocessGenerator original next method not initialized.")
    return _ORIG_SUBPROC_GEN_NEXT(self)


def _install_generator_liveness_guard() -> None:
    """Guard `SubprocessGenerator.__next__` (or `generate_next`) against infinite hang when child workers crash."""
    global _ORIG_SUBPROC_GEN_NEXT
    try:
        from core.joblib.SubprocessGenerator import SubprocessGenerator  # type: ignore[import-not-found]
    except ImportError:
        return
    if getattr(SubprocessGenerator, "_fp_liveness_guarded", False):
        return
    for method_name in ("__next__", "generate_next"):
        orig = getattr(SubprocessGenerator, method_name, None)
        if callable(orig):
            _ORIG_SUBPROC_GEN_NEXT = orig
            setattr(SubprocessGenerator, method_name, _guarded_generate_next)
            SubprocessGenerator._fp_liveness_guarded = True
            return


def _extract_preview_ndarray(previews: Any) -> np.ndarray | None:
    """Extract a composite HxWxC preview array from DFL `get_previews()` tuples.

    Upstream DFL `SAEHD.get_previews()` returns:
      - For `resolution <= 256`: `[('SAEHD', S|SS|D|DD|SD), ('SAEHD masked', ...)]`
      - For `resolution > 256` (e.g. 320px DF-UDT): `[('SAEHD src-src', S|SS),
        ('SAEHD dst-dst', D|DD), ('SAEHD pred', D|SD), ('SAEHD masked ...', ...)]`
    For >256px models we stitch `SAEHD src-src` + `SAEHD pred` side-by-side (so the
    actual `dst -> swapped` prediction is always prominently visible alongside source
    reconstruction). Also accepts mock/wrapper shapes like `[(img, name)]` or `[img]`.
    """
    if not previews:
        return None
    named: dict[str, np.ndarray] = {}
    first_arr: np.ndarray | None = None
    for item in previews:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = item[0], item[1]
            if isinstance(a, str) and isinstance(b, np.ndarray) and b.ndim >= 2 and b.size > 0:
                named[a.strip().lower()] = b
                if first_arr is None:
                    first_arr = b
                continue
            if isinstance(b, str) and isinstance(a, np.ndarray) and a.ndim >= 2 and a.size > 0:
                named[b.strip().lower()] = a
                if first_arr is None:
                    first_arr = a
                continue
        candidates = item if isinstance(item, (tuple, list)) else (item,)
        for el in candidates:
            if isinstance(el, np.ndarray) and el.ndim >= 2 and el.size > 0:
                if first_arr is None:
                    first_arr = el
                break

    pred = named.get("saehd pred")
    if pred is not None:
        src_src = named.get("saehd src-src")
        if src_src is not None and src_src.shape[0] == pred.shape[0] and src_src.ndim == pred.ndim:
            divider_shape = (pred.shape[0], 4, pred.shape[2]) if pred.ndim == 3 else (pred.shape[0], 4)
            divider = np.zeros(divider_shape, dtype=pred.dtype)
            return np.concatenate([src_src, divider, pred], axis=1)
        return pred
    return first_arr


def _find_history_preview_fallback(model_dir: Path | None) -> np.ndarray | None:
    """Fallback to DFL's built-in `*_history/SAEHD/_last.jpg` preview image if `get_previews()` is empty."""
    if model_dir is None or not model_dir.is_dir():
        return None
    candidates = sorted(
        model_dir.glob("*_history/SAEHD/_last.jpg"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            model_dir.glob("*_history/*/_last.jpg"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    for cand in candidates:
        img = cv2.imread(str(cand), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
    return None


def _save_preview_png(
    model: Any,
    dest_path: Path,
    step: int,
    target_steps: int,
    stage: str,
    loss_val: float,
    model_dir: Path | None = None,
) -> bool:
    """Extract DFL's live preview grid (or `*_history/SAEHD/_last.jpg` fallback) and write a titled PNG atomically."""
    try:
        img: np.ndarray | None = None
        try:
            has_last = getattr(model, "last_sample", None) is not None
            has_hist = getattr(model, "sample_for_preview", None) is not None
            if (not has_last or not has_hist) and hasattr(model, "update_sample_for_preview"):
                try:
                    model.update_sample_for_preview(choose_preview_history=False, force_new=not has_hist)
                except TypeError:
                    model.update_sample_for_preview(force_new=not has_hist)
            if hasattr(model, "get_previews"):
                previews = model.get_previews()
            elif hasattr(model, "get_preview_images"):
                previews = model.get_preview_images()
            else:
                previews = None
            img = _extract_preview_ndarray(previews)
        except Exception as exc:  # noqa: BLE001
            print(f"[dfl_headless_driver] preview capture failed at step {step}: {exc}", flush=True)
            img = None
        if img is None:
            img = _find_history_preview_fallback(model_dir)
        if img is None:
            return False
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            max_val = float(np.nanmax(arr)) if arr.size else 1.0
            scale = 255.0 if max_val <= 1.5 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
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
    except (RuntimeError, ValueError, TypeError, OSError, AttributeError) as exc:
        print(f"[dfl_headless_driver] Preview capture skipped at step {step}: {exc}", flush=True)
    return False


def _export_dfm_atomic(model: Any, model_dir: Path, dfm_output_path: Path) -> bool:
    """Invoke DFL's `export_dfm()` at end-of-segment and atomically copy the newest `.dfm` to `dfm_output_path`."""
    try:
        t0 = time.perf_counter()
        if hasattr(model, "export_dfm"):
            model.export_dfm()
        dfm_candidates = sorted(model_dir.glob("*.dfm"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not dfm_candidates:
            print("[dfl_headless_driver] Warning: export_dfm produced no .dfm artifact.", flush=True)
            return False
        src = dfm_candidates[0]
        dfm_output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dfm_output_path.parent / f".{dfm_output_path.name}.tmp.{os.getpid()}"
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dfm_output_path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        mb = dfm_output_path.stat().st_size / (1024 * 1024)
        print(
            f"[dfl_headless_driver] Exported {dfm_output_path.name} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s.",
            flush=True,
        )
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


def _export_dfm_in_clean_subprocess(cfg: dict[str, Any], *, timeout_sec: int = 900) -> bool:
    """Run `export_dfm()` in a fresh `is_training=False` subprocess with GPU + multi-core CPU & hard timeout."""
    model_dir = Path(cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    export_cfg_path = model_dir.parent / "driver_export_dfm.json"
    _atomic_write_bytes(export_cfg_path, json.dumps(cfg, indent=2).encode("utf-8"))
    # Restore multi-core BLAS/OpenMP threads for fast tf2onnx graph optimization (single-thread is only for training workers)
    export_env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        export_env.pop(var, None)
    try:
        res = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--config",
                str(export_cfg_path),
                "--export-dfm-only",
            ],
            env=export_env,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print(
            f"[dfl_headless_driver] Warning: isolated export_dfm subprocess timed out after {timeout_sec}s; "
            "SAEHD checkpoint weights remain safely saved.",
            flush=True,
        )
        return False
    if res.returncode != 0:
        print(
            f"[dfl_headless_driver] Warning: isolated export_dfm subprocess exited with code {res.returncode}; "
            "SAEHD checkpoint weights remain safely saved.",
            flush=True,
        )
        return False
    return Path(cfg["dfm_output_path"]).is_file()


def _run_export_dfm_only(cfg: dict[str, Any]) -> None:
    """Load saved SAEHD weights with `is_training=False` (no optimizer/sample workers) and export `.dfm` atomically."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    _apply_numpy_compat_shims()

    dfl_repo = Path(cfg["dfl_repo"]).resolve()
    if str(dfl_repo) not in sys.path:
        sys.path.insert(0, str(dfl_repo))

    model_dir = Path(cfg["model_dir"])
    dfm_output_path = Path(cfg["dfm_output_path"])
    sync_drive_dir = Path(cfg["sync_drive_run_dir"]) if cfg.get("sync_drive_run_dir") else None
    drive_sync = _BackgroundDriveSync(sync_drive_dir)

    resolved_model_name = _resolve_or_normalize_model_name(model_dir)
    import models as dfl_models  # type: ignore[import-not-found]
    from core.leras import nn as dfl_nn  # type: ignore[import-not-found]

    if hasattr(dfl_nn, "initialize_main_env"):
        dfl_nn.initialize_main_env()

    use_gpu = bool(cfg.get("use_gpu", True))
    device_config = dfl_nn.DeviceConfig.GPUIndexes([0]) if use_gpu else dfl_nn.DeviceConfig.CPU()
    dfl_nn.initialize(device_config)
    _install_non_interactive_io({})

    try:
        saehd_cls = dfl_models.import_model("SAEHD")
        model = saehd_cls(
            is_training=False,
            is_exporting=True,
            saved_models_path=model_dir,
            force_model_name=resolved_model_name,
            force_gpu_idxs=[0] if use_gpu else [],
            cpu_only=not use_gpu,
            silent_start=True,
            debug=False,
        )
        try:
            ok = _export_dfm_atomic(model, model_dir, dfm_output_path)
            if ok:
                drive_sync.sync_file(dfm_output_path, "model.dfm")
        finally:
            if hasattr(model, "finalize"):
                model.finalize()
    finally:
        drive_sync.close()


def _run_single_segment(cfg: dict[str, Any], seg: dict[str, Any]) -> None:
    """Execute a single Stage A / B / C segment in a clean TensorFlow graph and export `.dfm` on completion."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_GPU_THREAD_MODE", "gpu_private")
    os.environ["OPENCV_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
    except Exception as exc:  # noqa: BLE001
        print(f"[dfl_headless_driver] OpenCV thread pin skipped: {exc}", flush=True)
    _apply_numpy_compat_shims()
    _STOP_REQUESTED.clear()
    signal.signal(signal.SIGTERM, _handle_graceful_stop_signal)
    signal.signal(signal.SIGINT, _handle_graceful_stop_signal)

    dfl_repo = Path(cfg["dfl_repo"]).resolve()
    if str(dfl_repo) not in sys.path:
        sys.path.insert(0, str(dfl_repo))

    model_dir = Path(cfg["model_dir"])
    src_aligned = Path(cfg["src_aligned_dir"])
    dst_aligned = Path(cfg["dst_aligned_dir"])
    previews_dir = Path(cfg["previews_dir"])
    metrics_path = Path(cfg["metrics_path"])
    pretrained_dir = Path(cfg["pretrained_model_dir"]) if cfg.get("pretrained_model_dir") else None
    sync_drive_dir = Path(cfg["sync_drive_run_dir"]) if cfg.get("sync_drive_run_dir") else None
    drive_sync = _BackgroundDriveSync(sync_drive_dir)

    previews_dir.mkdir(parents=True, exist_ok=True)
    _seed_pretrained_weights(pretrained_dir, model_dir)
    resolved_model_name = _resolve_or_normalize_model_name(model_dir)

    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    if cfg.get("use_gpu", True) and _enable_tf32_tensor_cores():
        print("[dfl_headless_driver] Enabled NVIDIA TF32 Tensor Cores for Conv2D/MatMul.", flush=True)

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

    stage_name = str(seg["stage"])
    seg_end_step = int(seg["end_step"])
    stage_options = dict(seg["options"])

    try:
        _patch_saehd_options_dat(model_dir, stage_options)
        _install_non_interactive_io(stage_options)
        _install_generator_liveness_guard()

        saehd_cls = dfl_models.import_model("SAEHD")
        model = saehd_cls(
            is_training=True,
            saved_models_path=model_dir,
            training_data_src_path=src_aligned,
            training_data_dst_path=dst_aligned,
            no_preview=False,
            force_model_name=resolved_model_name,
            force_gpu_idxs=[0] if cfg.get("use_gpu", True) else [],
            cpu_only=not cfg.get("use_gpu", True),
            silent_start=True,
            debug=False,
        )
        # Always sample fresh src/dst faces from the active dataset so live previews reflect this run
        if hasattr(model, "update_sample_for_preview"):
            try:
                model.update_sample_for_preview(choose_preview_history=False, force_new=True)
            except TypeError:
                model.update_sample_for_preview(force_new=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[dfl_headless_driver] update_sample_for_preview skipped: {exc}", flush=True)

        steps_in_seg = max(0, seg_end_step - int(seg.get("start_step", 0)))
        done_in_seg = 0
        last_step_num = int(seg.get("start_step", 0))
        last_loss_val = 0.0
        t0 = time.perf_counter()

        try:
            while done_in_seg < steps_in_seg and not _STOP_REQUESTED.is_set():
                step_num = int(seg["start_step"]) + done_in_seg + 1
                res = model.train_one_iter()
                done_in_seg += 1
                last_step_num = step_num

                src_loss = 0.0
                dst_loss = 0.0
                loss_hist = getattr(model, "loss_history", None)
                if isinstance(loss_hist, list) and loss_hist and isinstance(loss_hist[-1], (list, tuple)) and len(loss_hist[-1]) >= 2:
                    src_loss = float(loss_hist[-1][0])
                    dst_loss = float(loss_hist[-1][1])
                elif isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], (list, tuple)) and len(res[1]) >= 2:
                    src_loss = float(res[1][0])
                    dst_loss = float(res[1][1])
                total_loss = src_loss + dst_loss
                last_loss_val = total_loss

                is_final = step_num == target_steps
                if (
                    step_num == 1
                    or done_in_seg == 1
                    or step_num % metric_interval == 0
                    or step_num % preview_interval == 0
                    or is_final
                    or _STOP_REQUESTED.is_set()
                ):
                    elapsed = max(1e-3, time.perf_counter() - t0)
                    sps = done_in_seg / elapsed
                    rec = {
                        "step": step_num,
                        "stage": stage_name,
                        "total_loss": round(total_loss, 5),
                        "src_loss": round(src_loss, 5),
                        "dst_loss": round(dst_loss, 5),
                        "steps_per_sec": round(sps, 3),
                        "elapsed_sec": round(elapsed, 2),
                    }
                    with open(metrics_path, "a", encoding="utf-8") as mfh:
                        mfh.write(json.dumps(rec) + "\n")
                        mfh.flush()
                    drive_sync.sync_file(metrics_path, "metrics.jsonl")
                    print(
                        f"[dfl_headless_driver] Stage {stage_name} | Step {step_num}/{target_steps} | "
                        f"Loss {total_loss:.4f} (src={src_loss:.4f}, dst={dst_loss:.4f}) | {sps:.2f} it/s",
                        flush=True,
                    )

                if step_num % preview_interval == 0 or is_final or done_in_seg == 1:
                    prev_name = f"step_{step_num:06d}.png"
                    if _save_preview_png(
                        model,
                        previews_dir / prev_name,
                        step=step_num,
                        target_steps=target_steps,
                        stage=stage_name,
                        loss_val=total_loss,
                        model_dir=model_dir,
                    ):
                        drive_sync.sync_file(previews_dir / prev_name, f"previews/{prev_name}")

                if step_num % checkpoint_interval == 0 and not is_final:
                    model.save()
                    drive_sync.sync_dir(model_dir, "dfl_workspace/model")
        finally:
            model.save()
            if done_in_seg > 0:
                final_prev_name = f"step_{last_step_num:06d}.png"
                if _save_preview_png(
                    model,
                    previews_dir / final_prev_name,
                    step=last_step_num,
                    target_steps=target_steps,
                    stage=stage_name,
                    loss_val=last_loss_val,
                    model_dir=model_dir,
                ):
                    drive_sync.sync_file(previews_dir / final_prev_name, f"previews/{final_prev_name}")
            marker_payload = {
                "step": last_step_num,
                "stage": stage_name,
                "stopped_gracefully": _STOP_REQUESTED.is_set(),
                "saved_at": time.time(),
            }
            _atomic_write_bytes(
                model_dir / "checkpoint_saved.json",
                json.dumps(marker_payload, indent=2).encode("utf-8"),
            )
            drive_sync.sync_dir(model_dir, "dfl_workspace/model")
            if hasattr(model, "finalize"):
                model.finalize()
    finally:
        drive_sync.close()


def run_driver(cfg: dict[str, Any]) -> None:
    global _ACTIVE_CHILD_PROC
    _STOP_REQUESTED.clear()
    signal.signal(signal.SIGTERM, _handle_graceful_stop_signal)
    signal.signal(signal.SIGINT, _handle_graceful_stop_signal)

    stage_segments: list[dict[str, Any]] = cfg["stage_segments"]
    if cfg.get("_is_segment_child", False):
        if stage_segments:
            _run_single_segment(cfg, stage_segments[0])
        return

    # Run each stage segment in its own fresh subprocess so TensorFlow 1 graph variable scopes,
    # SubprocessGenerator RAM, and CUDA VRAM release 100% cleanly before the next stage or `.dfm` export.
    model_dir = Path(cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    if not stage_segments:
        dfm_output_path = Path(cfg["dfm_output_path"])
        if not dfm_output_path.is_file() and any(model_dir.glob("*_data.dat")):
            print(
                "[dfl_headless_driver] All target steps already completed; running isolated .dfm export only...",
                flush=True,
            )
            ok = _export_dfm_in_clean_subprocess(cfg)
            if not ok:
                raise RuntimeError("Isolated .dfm export failed or timed out for completed SAEHD checkpoint.")
        return
    for idx, seg in enumerate(stage_segments):
        if _STOP_REQUESTED.is_set():
            break
        seg_cfg = dict(cfg)
        seg_cfg["stage_segments"] = [seg]
        seg_cfg["_is_segment_child"] = True
        seg_cfg_path = model_dir.parent / f"driver_segment_{idx}_{seg['stage']}.json"
        _atomic_write_bytes(seg_cfg_path, json.dumps(seg_cfg, indent=2).encode("utf-8"))
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--config", str(seg_cfg_path)]
        )
        _ACTIVE_CHILD_PROC = child
        try:
            rc = child.wait()
        finally:
            _ACTIVE_CHILD_PROC = None
        if rc != 0:
            raise subprocess.CalledProcessError(rc, child.args)
        if _STOP_REQUESTED.is_set():
            break

    # Export `.dfm` in a clean `is_training=False` subprocess AFTER all training workers/optimizers have exited
    # so `tf2onnx` never collides with training RAM (prevents Linux OOM killer exit -9 on 32 GB instances).
    _export_dfm_in_clean_subprocess(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless DeepFaceLab SAEHD Training Driver")
    parser.add_argument("--config", required=True, help="Path to driver_config.json")
    parser.add_argument(
        "--export-dfm-only",
        action="store_true",
        help="Load saved SAEHD checkpoint in lean `is_training=False` mode and export `.dfm` only.",
    )
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.export_dfm_only:
        _run_export_dfm_only(cfg)
    else:
        run_driver(cfg)


if __name__ == "__main__":
    main()
