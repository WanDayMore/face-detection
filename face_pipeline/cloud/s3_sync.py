"""High-throughput Amazon S3 workspace syncer with ETag/size skipping, Pre-Stage-Before-Boot, and async checkpoints."""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from face_pipeline.storage.workspace import WorkspaceManager

logger = logging.getLogger(__name__)

# Heavy raw DFL checkpoint weights that MUST stay inside same-region S3 ($0/GB to EC2)
# and NEVER be pulled over $0.126/GB AWS internet egress to the local Philippines PC.
HEAVY_CLOUD_ONLY_SUFFIXES: frozenset[str] = frozenset({".npy", ".dat", ".h5"})
HEAVY_CLOUD_ONLY_SEGMENTS: frozenset[str] = frozenset({"dfl_workspace"})
# Fixed-size mutable weight/checkpoint files whose byte length stays constant across training steps
# (so multipart S3 ETags containing '-' MUST NOT be skipped by size equality alone).
MUTABLE_FIXED_SIZE_SUFFIXES: frozenset[str] = frozenset({".npy", ".dat", ".h5", ".dfm"})


def _md5_file(path: Path) -> str:
    # S3 ETag comparison only (non-cryptographic)
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class S3SyncStats:
    uploaded: int = 0
    downloaded: int = 0
    skipped: int = 0
    bytes_transferred: int = 0


class S3WorkspaceSyncer:
    """Manages idempotent multipart transfers between local/NVMe directories and `s3://<bucket>/<prefix>/`."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "face-pipeline",
        region: str = "ap-northeast-2",
        s3_client: Any | None = None,
    ) -> None:
        self.bucket = bucket.strip()
        self.prefix = prefix.strip("/")
        self.region = region
        self._s3_client = s3_client

    @property
    def client(self) -> Any:
        if self._s3_client is None:
            import boto3
            from botocore.config import Config

            self._s3_client = boto3.client(
                "s3",
                region_name=self.region,
                config=Config(max_pool_connections=32, retries={"max_attempts": 3, "mode": "standard"}),
            )
        return self._s3_client

    def s3_key(self, rel_path: str) -> str:
        clean = rel_path.replace("\\", "/").lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def list_remote_objects(self, rel_prefix: str) -> dict[str, tuple[int, str]]:
        """Return `{s3_key: (size_bytes, clean_etag)}` under `rel_prefix`."""
        full_prefix = self.s3_key(rel_prefix)
        out: dict[str, tuple[int, str]] = {}
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": full_prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self.client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []):
                key = str(item["Key"])
                size = int(item.get("Size", 0))
                etag = str(item.get("ETag", "")).strip('"')
                out[key] = (size, etag)
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return out

    def upload_file(
        self,
        local_path: Path,
        rel_key: str,
        *,
        remote_index: dict[str, tuple[int, str]] | None = None,
    ) -> tuple[bool, int]:
        """Upload `local_path` to `rel_key` if missing or changed (size/MD5 ETag check)."""
        if not local_path.is_file():
            return False, 0
        key = self.s3_key(rel_key)
        fsize = local_path.stat().st_size

        if remote_index is not None and key in remote_index:
            rsize, retag = remote_index[key]
            # Single-part S3 ETags equal hex MD5; multipart ETags contain '-'.
            # Never skip fixed-size mutable training checkpoints (.npy/.dat/.h5/.dfm) on multipart size match alone,
            # EXCEPT immutable pretrained base weights under `models_cache/dfl_pretrained/`.
            is_multipart = "-" in retag
            norm_rel = rel_key.replace("\\", "/").lstrip("/")
            is_immutable_pretrained = norm_rel.startswith("models_cache/dfl_pretrained/")
            is_mutable_ckpt = (
                local_path.suffix.lower() in MUTABLE_FIXED_SIZE_SUFFIXES and not is_immutable_pretrained
            )
            if rsize == fsize and (
                (is_multipart and not is_mutable_ckpt)
                or (not is_multipart and _md5_file(local_path) == retag)
            ):
                return False, 0

        self.client.upload_file(str(local_path), self.bucket, key)
        return True, fsize

    def delete_key(self, rel_key: str) -> None:
        """Best-effort delete a single S3 object key (e.g. removing claimed/completed `jobs/pending/<id>.json`)."""
        key = self.s3_key(rel_key)
        try:
            self.client.delete_object(Bucket=self.bucket, Key=key)
        except Exception as exc:  # noqa: BLE001
            logger.debug("S3 delete_object skipped for %s: %s", key, exc)

    def download_file(
        self,
        rel_key: str,
        local_path: Path,
        *,
        expected_size: int | None = None,
        expected_etag: str | None = None,
    ) -> tuple[bool, int]:
        """Atomically download `rel_key` to `local_path` if missing or changed."""
        key = self.s3_key(rel_key)
        if (
            local_path.is_file()
            and expected_size is not None
            and local_path.stat().st_size == expected_size
            and (not expected_etag or "-" in expected_etag or _md5_file(local_path) == expected_etag)
        ):
            return False, 0

        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.parent / f".{local_path.name}.s3tmp.{uuid.uuid4().hex[:8]}"
        try:
            # Fast single-RTT path for small files (<4MB) avoids s3transfer per-file thread-pool overhead
            use_fast_get = (
                expected_size is not None
                and expected_size < 4 * 1024 * 1024
                and hasattr(self.client, "get_object")
            )
            if use_fast_get:
                resp = self.client.get_object(Bucket=self.bucket, Key=key)
                data = resp["Body"].read()
                tmp.write_bytes(data)
                size = len(data)
            else:
                self.client.download_file(self.bucket, key, str(tmp))
                size = tmp.stat().st_size
            for attempt in range(6):
                try:
                    os.replace(tmp, local_path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.04 * (attempt + 1))
            return True, size
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def sync_dir_to_s3(
        self,
        local_dir: Path,
        rel_prefix: str,
        *,
        skip_suffixes: frozenset[str] = frozenset(),
        max_workers: int | None = None,
    ) -> S3SyncStats:
        stats = S3SyncStats()
        if not local_dir.is_dir():
            return stats
        remote_idx = self.list_remote_objects(rel_prefix)
        base_prefix = rel_prefix.strip("/")
        tasks: list[tuple[Path, str]] = []
        for child in sorted(local_dir.rglob("*")):
            if not child.is_file():
                continue
            if child.name.startswith(".") and ".tmp." in child.name:
                continue
            if skip_suffixes and child.suffix.lower() in skip_suffixes:
                continue
            rel_child = child.relative_to(local_dir).as_posix()
            rel_key = f"{base_prefix}/{rel_child}" if base_prefix else rel_child
            tasks.append((child, rel_key))

        if not tasks:
            return stats

        workers = max_workers if max_workers is not None else (16 if self._s3_client is None else 1)
        if workers <= 1 or len(tasks) <= 2:
            for child, rel_key in tasks:
                did_up, nbytes = self.upload_file(child, rel_key, remote_index=remote_idx)
                if did_up:
                    stats.uploaded += 1
                    stats.bytes_transferred += nbytes
                else:
                    stats.skipped += 1
        else:
            # Ensure boto3 client is initialized on main thread before parallel worker calls
            _ = self.client
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks)), thread_name_prefix="s3-up") as pool:
                for did_up, nbytes in pool.map(
                    lambda item: self.upload_file(item[0], item[1], remote_index=remote_idx), tasks
                ):
                    if did_up:
                        stats.uploaded += 1
                        stats.bytes_transferred += nbytes
                    else:
                        stats.skipped += 1
        return stats

    def sync_s3_to_dir(
        self,
        rel_prefix: str,
        local_dir: Path,
        *,
        exclude_segments: frozenset[str] = frozenset(),
        exclude_suffixes: frozenset[str] = frozenset(),
        max_workers: int | None = None,
    ) -> S3SyncStats:
        stats = S3SyncStats()
        local_dir.mkdir(parents=True, exist_ok=True)
        full_prefix = self.s3_key(rel_prefix).rstrip("/") + "/"
        remote_idx = self.list_remote_objects(rel_prefix)
        tasks: list[tuple[str, Path, int, str]] = []
        for full_key, (rsize, retag) in sorted(remote_idx.items()):
            if not full_key.startswith(full_prefix):
                continue
            rel_sub = full_key[len(full_prefix) :]
            if not rel_sub or rel_sub.endswith("/"):
                continue
            parts = rel_sub.split("/")
            if exclude_segments and any(seg in exclude_segments for seg in parts):
                stats.skipped += 1
                continue
            dest = local_dir / Path(*parts)
            if exclude_suffixes and dest.suffix.lower() in exclude_suffixes:
                stats.skipped += 1
                continue
            rel_key_for_dl = f"{rel_prefix.strip('/')}/{rel_sub}"
            tasks.append((rel_key_for_dl, dest, rsize, retag))

        if not tasks:
            return stats

        workers = max_workers if max_workers is not None else (16 if self._s3_client is None else 1)
        if workers <= 1 or len(tasks) <= 2:
            for rel_key_for_dl, dest, rsize, retag in tasks:
                did_dl, nbytes = self.download_file(
                    rel_key_for_dl,
                    dest,
                    expected_size=rsize,
                    expected_etag=retag,
                )
                if did_dl:
                    stats.downloaded += 1
                    stats.bytes_transferred += nbytes
                else:
                    stats.skipped += 1
        else:
            _ = self.client
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks)), thread_name_prefix="s3-dl") as pool:
                for did_dl, nbytes in pool.map(
                    lambda t: self.download_file(t[0], t[1], expected_size=t[2], expected_etag=t[3]),
                    tasks,
                ):
                    if did_dl:
                        stats.downloaded += 1
                        stats.bytes_transferred += nbytes
                    else:
                        stats.skipped += 1
        return stats

    def prestage_project_for_aws(
        self,
        ws: WorkspaceManager,
        project_id: str,
        *,
        source_dataset_id: str | None = None,
        include_stage1_chunks: bool = True,
        extra_workspace_rel_paths: list[str] | None = None,
        voice_ids: list[str] | None = None,
        dfl_pretrained_keys: list[str] | None = None,
    ) -> S3SyncStats:
        """Pre-Stage-Before-Boot: Upload source media, edits, and datasets to S3 at ₱0 before EC2 boots."""
        total = S3SyncStats()
        proj_prefix = f"projects/{project_id}"

        def _merge(sub: S3SyncStats) -> None:
            total.uploaded += sub.uploaded
            total.downloaded += sub.downloaded
            total.skipped += sub.skipped
            total.bytes_transferred += sub.bytes_transferred

        # 1. Manifest + edits
        remote_proj = self.list_remote_objects(proj_prefix)
        for local_f, rel_sub in (
            (ws.project_manifest_path(project_id), f"{proj_prefix}/project.json"),
            (ws.edits_path(project_id), f"{proj_prefix}/edits/track_edits.json"),
        ):
            if local_f.is_file():
                did_up, nb = self.upload_file(local_f, rel_sub, remote_index=remote_proj)
                if did_up:
                    total.uploaded += 1
                    total.bytes_transferred += nb
                else:
                    total.skipped += 1

        # 2. Source video (excluding source_datasets handled explicitly below so we don't upload unused datasets)
        src_dir = ws.source_dir(project_id)
        if src_dir.is_dir():
            for child in sorted(src_dir.iterdir()):
                if child.is_file():
                    did_up, nb = self.upload_file(
                        child,
                        f"{proj_prefix}/source/{child.name}",
                        remote_index=remote_proj,
                    )
                    if did_up:
                        total.uploaded += 1
                        total.bytes_transferred += nb
                    else:
                        total.skipped += 1

        # 3. Source datasets (multi-video + photos) & reference sets for DFL training / Stage 2
        if source_dataset_id:
            ds_dir = ws.source_dataset_dir(project_id, source_dataset_id)
            _merge(self.sync_dir_to_s3(ds_dir, f"{proj_prefix}/source/source_datasets/{source_dataset_id}"))
        else:
            all_ds_root = ws.source_dir(project_id) / "source_datasets"
            if all_ds_root.is_dir():
                _merge(self.sync_dir_to_s3(all_ds_root, f"{proj_prefix}/source/source_datasets"))
        refs_root = ws.project_dir(project_id) / "references"
        if refs_root.is_dir():
            _merge(self.sync_dir_to_s3(refs_root, f"{proj_prefix}/references"))

        # 3b. Lightweight training run metadata (`run.json`) so queued/resumed DFL runs exist on S3
        runs_root = ws.project_dir(project_id) / "training_runs"
        if runs_root.is_dir():
            for run_json in sorted(runs_root.glob("*/run.json")):
                rel_run = run_json.relative_to(ws.project_dir(project_id)).as_posix()
                did_up, nb = self.upload_file(run_json, f"{proj_prefix}/{rel_run}", remote_index=remote_proj)
                if did_up:
                    total.uploaded += 1
                    total.bytes_transferred += nb
                else:
                    total.skipped += 1

        # 4. Stage 1 chunks & tracks index (if already computed locally or in prior run)
        if include_stage1_chunks:
            _merge(self.sync_dir_to_s3(ws.stage1_chunks_dir(project_id), f"{proj_prefix}/stage1/chunks"))
            tidx = ws.tracks_index_path(project_id)
            if tidx.is_file():
                did_up, nb = self.upload_file(tidx, f"{proj_prefix}/stage1/tracks_index.json", remote_index=remote_proj)
                if did_up:
                    total.uploaded += 1
                    total.bytes_transferred += nb
                else:
                    total.skipped += 1

        # 5. V4.4 Cross-project or Shared Library `.dfm` files referenced by Stage 2 assignments
        if extra_workspace_rel_paths:
            for raw_rel in extra_workspace_rel_paths:
                norm_rel = str(raw_rel).replace("\\", "/").lstrip("/")
                if not norm_rel:
                    continue
                try:
                    local_extra = ws.resolve_workspace_path(norm_rel)
                except ValueError:
                    continue
                if local_extra.is_file():
                    did_up, nb = self.upload_file(local_extra, norm_rel)
                    if did_up:
                        total.uploaded += 1
                        total.bytes_transferred += nb
                    else:
                        total.skipped += 1

        # 6. V5 Voice Studio stems/recordings/takes & referenced Shared Voice Library profiles
        voice_proj_dir = ws.project_voice_dir(project_id)
        if voice_proj_dir.is_dir():
            _merge(self.sync_dir_to_s3(voice_proj_dir, f"{proj_prefix}/voice"))
        if voice_ids:
            for vid in voice_ids:
                if not vid:
                    continue
                try:
                    vdir = ws.voice_model_dir(vid)
                except ValueError:
                    continue
                if vdir.is_dir():
                    _merge(self.sync_dir_to_s3(vdir, f"models_cache/voice_library/{vid}"))

        # 7. V5.2 Custom / locally cached DFL pretrained bases referenced by AWS training jobs
        if dfl_pretrained_keys:
            for raw_key in dfl_pretrained_keys:
                clean_key = Path(str(raw_key or "")).name.strip()
                if not clean_key or clean_key in {".", "..", "scratch"} or clean_key.startswith("finetune:"):
                    continue
                local_pt_dir = ws.models_dir / "dfl_pretrained" / clean_key
                if local_pt_dir.is_dir():
                    _merge(self.sync_dir_to_s3(local_pt_dir, f"models_cache/dfl_pretrained/{clean_key}"))

        return total

    def sync_workspace_file_from_s3(
        self,
        ws: WorkspaceManager,
        workspace_rel_path: str,
    ) -> bool:
        """Pull a single workspace-relative file (e.g., cross-project or library `.dfm`) from S3."""
        norm_rel = str(workspace_rel_path).replace("\\", "/").lstrip("/")
        if not norm_rel:
            return False
        local_dest = ws.resolve_workspace_path(norm_rel)
        remote = self.list_remote_objects(norm_rel)
        full_key = self.s3_key(norm_rel)
        if full_key not in remote:
            return local_dest.is_file()
        rsize, retag = remote[full_key]
        self.download_file(norm_rel, local_dest, expected_size=rsize, expected_etag=retag)
        return local_dest.is_file()

    def pull_lightweight_results(
        self,
        ws: WorkspaceManager,
        project_id: str,
        *,
        training_run_id: str | None = None,
        include_final_videos: bool = True,
        voice_ids: list[str] | None = None,
    ) -> S3SyncStats:
        """Pull lightweight manifests, tracks, observations, previews & final `.dfm`/MP4 (skips multi-GB DFL ckpts)."""
        total = S3SyncStats()
        proj_prefix = f"projects/{project_id}"

        def _merge(sub: S3SyncStats) -> None:
            total.uploaded += sub.uploaded
            total.downloaded += sub.downloaded
            total.skipped += sub.skipped
            total.bytes_transferred += sub.bytes_transferred

        # Project manifest (`project.json`): merge cloud-updated stage status & output rel paths
        remote_manifest = self.list_remote_objects(f"{proj_prefix}/project.json")
        manifest_key = self.s3_key(f"{proj_prefix}/project.json")
        if manifest_key in remote_manifest:
            rsize, retag = remote_manifest[manifest_key]
            local_manifest = ws.project_manifest_path(project_id)
            if not local_manifest.is_file():
                did_dl, nb = self.download_file(
                    f"{proj_prefix}/project.json",
                    local_manifest,
                    expected_size=rsize,
                    expected_etag=retag,
                )
                if did_dl:
                    total.downloaded += 1
                    total.bytes_transferred += nb
            else:
                tmp_manifest = local_manifest.parent / f".project.s3pull.{uuid.uuid4().hex[:8]}.json"
                try:
                    did_dl, nb = self.download_file(
                        f"{proj_prefix}/project.json",
                        tmp_manifest,
                        expected_size=rsize,
                        expected_etag=retag,
                    )
                    if did_dl and tmp_manifest.is_file():
                        from face_pipeline.storage.schemas import ProjectManifest
                        from face_pipeline.storage.workspace import read_json_model

                        cloud_m = read_json_model(tmp_manifest, ProjectManifest)
                        local_m = read_json_model(local_manifest, ProjectManifest)
                        if cloud_m.updated_at >= local_m.updated_at:
                            ws.save_project(cloud_m)
                        else:
                            changed = False
                            if not local_m.annotated_qa_rel_path and cloud_m.annotated_qa_rel_path:
                                local_m.annotated_qa_rel_path = cloud_m.annotated_qa_rel_path
                                changed = True
                            if not local_m.swapped_output_rel_path and cloud_m.swapped_output_rel_path:
                                local_m.swapped_output_rel_path = cloud_m.swapped_output_rel_path
                                changed = True
                            if changed:
                                ws.save_project(local_m)
                        total.downloaded += 1
                        total.bytes_transferred += nb
                except Exception as exc:  # noqa: BLE001
                    logger.debug("S3 project.json merge skipped for %s: %s", project_id, exc)
                finally:
                    tmp_manifest.unlink(missing_ok=True)

        # Stage 1 metadata, chunks, observations, thumbnails & annotated_qa.mp4 (skip qa_chunks & legacy occluders)
        _merge(
            self.sync_s3_to_dir(
                f"{proj_prefix}/stage1",
                ws.stage1_dir(project_id),
                exclude_segments=frozenset({"qa_chunks", "occluders"}),
            )
        )

        # Training run: pull run.json, metrics.jsonl, previews/*.png, and model.dfm — NEVER dfl_workspace/*.npy
        if training_run_id:
            _merge(
                self.sync_s3_to_dir(
                    f"{proj_prefix}/training_runs/{training_run_id}",
                    ws.training_run_dir(project_id, training_run_id),
                    exclude_segments=HEAVY_CLOUD_ONLY_SEGMENTS,
                    exclude_suffixes=HEAVY_CLOUD_ONLY_SUFFIXES,
                )
            )

        # Stage 2 merge previews (always lightweight PNGs) & final swapped MP4 (skip intermediate swap chunks)
        if include_final_videos:
            _merge(
                self.sync_s3_to_dir(
                    f"{proj_prefix}/stage2",
                    ws.stage2_dir(project_id),
                    exclude_segments=frozenset({"chunks"}),
                )
            )
        else:
            _merge(
                self.sync_s3_to_dir(
                    f"{proj_prefix}/stage2/merge_previews",
                    ws.merge_previews_dir(project_id),
                )
            )

        # V5 Voice Studio stems, speaker samples & converted audio takes (for local approval & muxing)
        _merge(
            self.sync_s3_to_dir(
                f"{proj_prefix}/voice",
                ws.project_voice_dir(project_id),
            )
        )
        if voice_ids:
            for vid in voice_ids:
                if not vid:
                    continue
                try:
                    vdir = ws.voice_model_dir(vid)
                except ValueError:
                    continue
                _merge(
                    self.sync_s3_to_dir(
                        f"models_cache/voice_library/{vid}",
                        vdir,
                        exclude_segments=frozenset({"dataset_raw", "dataset_clean"}),
                    )
                )

        return total


class AsyncS3CheckpointSyncer:
    """Non-blocking background daemon thread mirroring NVMe checkpoints/previews/`.dfm` to same-region S3 ($0/GB)."""

    def __init__(self, syncer: S3WorkspaceSyncer) -> None:
        self._syncer = syncer
        self._queue: queue.Queue[tuple[str, Path, str] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="aws-s3-sync", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                kind, src_path, rel_target = item
                if kind == "file" and src_path.is_file():
                    self._syncer.upload_file(src_path, rel_target)
                elif kind == "dir" and src_path.is_dir():
                    self._syncer.sync_dir_to_s3(src_path, rel_target)
            except Exception as exc:  # noqa: BLE001 — never crash GPU training loop on transient S3 blip
                logger.warning("Background S3 checkpoint sync skipped: %s", exc)
            finally:
                self._queue.task_done()

    def enqueue_file(self, src_path: Path, rel_key: str) -> None:
        self._queue.put(("file", src_path, rel_key))

    def enqueue_dir(self, src_dir: Path, rel_prefix: str) -> None:
        self._queue.put(("dir", src_dir, rel_prefix))

    def flush(self) -> None:
        self._queue.join()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=180.0)
