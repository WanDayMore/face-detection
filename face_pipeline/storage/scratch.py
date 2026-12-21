"""Local NVMe SSD scratchpad and non-blocking atomic Google Drive syncer for Colab Pro workloads."""

from __future__ import annotations

import logging
import os
import queue
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from typing_extensions import Self

logger = logging.getLogger(__name__)

SCRATCH_DIR_ENV = "FACE_PIPELINE_SCRATCH_DIR"
DEFAULT_COLAB_SCRATCH_DIR = Path("/content/face_pipeline_scratch")


def resolve_scratch_root(workspace_root: Path | str) -> Path | None:
    """Return a local NVMe scratch directory when the workspace lives on a slow network/Drive FUSE mount.

    - Honors `FACE_PIPELINE_SCRATCH_DIR` explicitly (set to `"off"` / `"none"` to disable).
    - Auto-activates `/content/face_pipeline_scratch` when `workspace_root` is under `/content/drive`.
    - Returns `None` on local SSD workspaces (zero redundant copying on local Windows/Linux PCs).
    """
    env_val = os.environ.get(SCRATCH_DIR_ENV, "").strip()
    if env_val.lower() in {"off", "none", "0", "false"}:
        return None
    if env_val:
        p = Path(env_val).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    norm = str(Path(workspace_root)).replace("\\", "/")
    if norm.startswith("/content/drive/") or norm == "/content/drive":
        content_root = Path("/content")
        if content_root.is_dir() and os.access(content_root, os.W_OK):
            DEFAULT_COLAB_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
            return DEFAULT_COLAB_SCRATCH_DIR
    return None


def copy_file_atomic(src: Path, dst: Path) -> Path:
    """Copy `src` to `dst` via a sibling temp file + `os.replace()` so Drive never sees partial files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def stage_file_to_scratch(src: Path, scratch_dir: Path, *, rel_name: str | None = None) -> Path:
    """Idempotently copy a Drive file onto local NVMe scratchpad, skipping if size & mtime already match."""
    dest = scratch_dir / (rel_name or src.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        s_stat = src.stat()
        d_stat = dest.stat()
        if s_stat.st_size == d_stat.st_size and abs(s_stat.st_mtime - d_stat.st_mtime) < 2.0:
            return dest
    return copy_file_atomic(src, dest)


def sync_dir_atomic(
    src_dir: Path,
    dst_dir: Path,
    *,
    suffixes: set[str] | None = None,
) -> int:
    """Copy new or modified files from `src_dir` to `dst_dir` atomically, returning count copied."""
    if not src_dir.is_dir():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in src_dir.rglob("*"):
        if not item.is_file():
            continue
        if item.name.startswith(".") and ".tmp." in item.name:
            continue
        if suffixes is not None and item.suffix.lower() not in suffixes:
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if target.is_file():
            s_stat = item.stat()
            t_stat = target.stat()
            if s_stat.st_size == t_stat.st_size and t_stat.st_mtime >= s_stat.st_mtime - 0.5:
                continue
        copy_file_atomic(item, target)
        copied += 1
    return copied


class AsyncDriveSyncer:
    """Single-worker background daemon thread that syncs local NVMe outputs atomically to Drive.

    Guarantees GPU training and video encoding never pause waiting on Google Drive FUSE writes.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="async-drive-syncer", daemon=True)
        self._thread.start()

    def _record_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def _raise_if_failed(self) -> None:
        with self._error_lock:
            err = self._error
        if err is not None:
            raise RuntimeError(f"Background Drive sync failed: {err}") from err

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                kind, payload = item
                if kind == "file":
                    src, dst, delete_src = payload
                    if Path(src).is_file():
                        copy_file_atomic(Path(src), Path(dst))
                        if delete_src:
                            Path(src).unlink(missing_ok=True)
                elif kind == "dir":
                    src_dir, dst_dir, suffixes = payload
                    sync_dir_atomic(Path(src_dir), Path(dst_dir), suffixes=suffixes)
            except BaseException as exc:  # noqa: BLE001 — Propagate background sync error cleanly on flush/close
                logger.warning("AsyncDriveSyncer task failed: %s", exc)
                self._record_error(exc)
            finally:
                self._queue.task_done()

    def enqueue_file(self, src: Path, dst: Path, *, delete_src: bool = False) -> None:
        """Schedule an atomic file copy from local NVMe `src` to Drive `dst`."""
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("Cannot enqueue into a closed AsyncDriveSyncer.")
        self._queue.put(("file", (Path(src), Path(dst), delete_src)))

    def enqueue_dir(
        self,
        src_dir: Path,
        dst_dir: Path,
        *,
        suffixes: set[str] | None = None,
    ) -> None:
        """Schedule an atomic incremental directory sync from local NVMe `src_dir` to Drive `dst_dir`."""
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("Cannot enqueue into a closed AsyncDriveSyncer.")
        self._queue.put(("dir", (Path(src_dir), Path(dst_dir), suffixes)))

    def flush(self) -> None:
        """Block until all currently queued sync operations finish and raise any background error."""
        self._queue.join()
        self._raise_if_failed()

    def close(self) -> None:
        """Flush all pending syncs, stop the background worker, and raise any captured error."""
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join(timeout=300.0)
        self._raise_if_failed()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
