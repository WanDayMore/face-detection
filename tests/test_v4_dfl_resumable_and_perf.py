"""V4.1 Unit & Integration Tests: DFL Preview Fix, S3 Resumable Cache/Checkpoints, Stage Bar & Perf."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.dfl.dfl_headless_driver import (
    _extract_preview_ndarray,
    _save_preview_png,
)
from face_pipeline.dfl.exporter import build_dfl_subprocess_env
from face_pipeline.dfl.presets import auto_scale_dfl_batch_size
from face_pipeline.dfl.runner import (
    _has_aligned_faces,
    _stage_window_for_step,
    build_aligned_gallery_png,
    pack_aligned_cache_tar,
    unpack_aligned_cache_tar,
)
from face_pipeline.storage.job_queue import JobQueue
from face_pipeline.storage.schemas import JobStatus, JobTarget, JobType, TrainingConfig
from face_pipeline.storage.workspace import WorkspaceManager


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        contents = []
        for (b, k), data in sorted(self.objects.items()):
            if b == Bucket and k.startswith(Prefix):
                etag = hashlib.md5(data).hexdigest()
                contents.append({"Key": k, "Size": len(data), "ETag": f'"{etag}"'})
        return {"Contents": contents, "IsTruncated": False}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


def test_save_preview_png_handles_dfl_name_first_tuple_and_float_arrays(tmp_path: Path) -> None:
    """Upstream DFL SAEHD.get_preview_images() returns [('SAEHD', float32_img)] — name first!"""
    float_img = np.full((64, 128, 3), 0.5, dtype=np.float32)

    class _UpstreamDFLModel:
        def get_preview_images(self) -> list[tuple[str, np.ndarray]]:
            return [("SAEHD", float_img)]

    class _ReversedTupleModel:
        def get_preview_images(self) -> list[tuple[np.ndarray, str]]:
            return [(np.full((64, 128, 3), 200, dtype=np.uint8), "SAEHD")]

    assert _extract_preview_ndarray(_UpstreamDFLModel().get_preview_images()) is float_img

    out1 = tmp_path / "step_001000.png"
    assert _save_preview_png(_UpstreamDFLModel(), out1, step=1000, target_steps=50_000, stage="A", loss_val=1.23)
    img1 = cv2.imread(str(out1))
    assert img1 is not None and img1.shape == (64 + 28, 128, 3)

    out2 = tmp_path / "step_002000.png"
    assert _save_preview_png(_ReversedTupleModel(), out2, step=2000, target_steps=50_000, stage="A", loss_val=0.98)
    img2 = cv2.imread(str(out2))
    assert img2 is not None and img2.shape == (64 + 28, 128, 3)


def test_vcpu_aware_batch_scaling_and_single_thread_opencv_env(tmp_path: Path) -> None:
    # 4-vCPU g6.xlarge (24GB L4) caps at 8 to prevent CPU warp starvation
    assert auto_scale_dfl_batch_size(256, base_batch_size=8, vram_mb=23034, cpu_count=4) == 8
    # 8-vCPU g6.2xlarge / g5.2xlarge (24GB L4/A10G) scales to 12 for 90-95%+ GPU utilization
    assert auto_scale_dfl_batch_size(256, base_batch_size=8, vram_mb=23034, cpu_count=8) == 12
    assert auto_scale_dfl_batch_size(224, base_batch_size=12, vram_mb=23034, cpu_count=8) == 16

    env = build_dfl_subprocess_env(tmp_path)
    assert env["OPENCV_NUM_THREADS"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"


def test_stage_window_for_step_mid_50k_matches_17500_22500_10000() -> None:
    cfg = TrainingConfig(total_steps=50_000, stage_a_frac=0.35, stage_b_frac=0.45, stage_c_frac=0.20)
    assert _stage_window_for_step(1, 50_000, cfg) == ("A", 0, 17_500)
    assert _stage_window_for_step(3_650, 50_000, cfg) == ("A", 0, 17_500)
    assert _stage_window_for_step(17_500, 50_000, cfg) == ("A", 0, 17_500)
    assert _stage_window_for_step(17_501, 50_000, cfg) == ("B", 17_500, 40_000)
    assert _stage_window_for_step(40_001, 50_000, cfg) == ("C", 40_000, 50_000)


def test_aligned_cache_tar_gallery_and_s3_roundtrip(tmp_path: Path) -> None:
    src_ws = tmp_path / "ws_src"
    src_aln = src_ws / "data_src" / "aligned"
    dst_aln = src_ws / "data_dst" / "aligned"
    src_aln.mkdir(parents=True)
    dst_aln.mkdir(parents=True)
    (src_ws / "export_manifest.json").write_text('{"run_id": "run_test"}', encoding="utf-8")

    for i in range(4):
        cv2.imwrite(str(src_aln / f"src_{i:04d}.jpg"), np.full((64, 64, 3), 60 + i * 20, dtype=np.uint8))
        cv2.imwrite(str(dst_aln / f"dst_{i:04d}.jpg"), np.full((64, 64, 3), 120 + i * 15, dtype=np.uint8))

    gallery = build_aligned_gallery_png(src_aln, dst_aln, tmp_path / "aligned_gallery.png", cols=4, tile_px=64)
    assert gallery is not None and gallery.is_file()
    gal_img = cv2.imread(str(gallery))
    assert gal_img is not None and gal_img.shape == ((24 + 64) * 2, 64 * 4, 3)

    tar_path = pack_aligned_cache_tar(src_ws, tmp_path / "aligned_cache.tar")
    fake_s3 = _FakeS3()
    syncer = S3WorkspaceSyncer(bucket="test-bucket", prefix="fp", s3_client=fake_s3)
    syncer.upload_file(tar_path, "projects/p1/training_runs/r1/dfl_workspace/aligned_cache.tar")

    restored_ws = tmp_path / "ws_restored"
    dl_tar = restored_ws / "aligned_cache.tar"
    syncer.download_file("projects/p1/training_runs/r1/dfl_workspace/aligned_cache.tar", dl_tar)
    assert unpack_aligned_cache_tar(dl_tar, restored_ws) is True
    assert (restored_ws / "export_manifest.json").is_file()
    assert len(list((restored_ws / "data_src" / "aligned").glob("*.jpg"))) == 4
    assert len(list((restored_ws / "data_dst" / "aligned").glob("*.jpg"))) == 4


def test_job_queue_requeue_for_spot_resume(tmp_path: Path) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    q = JobQueue(ws)
    job = q.create_and_enqueue(
        project_id="proj_1",
        job_type=JobType.TRAIN_DFL_MODEL,
        target=JobTarget.AWS,
        training_run_id="run_resume",
    )
    claimed = q.claim_job(job.job_id, worker_id="fp-gpu-1", worker_device="cuda")
    assert claimed is not None and claimed.status == JobStatus.RUNNING

    requeued = q.requeue_job(claimed, message="Paused at step 3,000 for Spot resume")
    assert requeued.status == JobStatus.PENDING
    assert requeued.worker_id is None
    assert (ws.jobs_dir / "pending" / f"{job.job_id}.json").is_file()
    assert not (ws.jobs_dir / "running" / f"{job.job_id}.json").exists()


def test_s3_sync_always_reuploads_multipart_mutable_npy_weights_but_skips_static_tar(tmp_path: Path) -> None:
    """Fixed-size `.npy` weights with multipart S3 ETags MUST re-upload; immutable `.tar` still skips."""
    fake_s3 = _FakeS3()
    syncer = S3WorkspaceSyncer(bucket="bkt", prefix="fp", s3_client=fake_s3)

    npy_file = tmp_path / "256RTMLiaeUDT_SAEHD_decoder.npy"
    tar_file = tmp_path / "aligned_cache.tar"
    npy_file.write_bytes(b"A" * 1024)
    tar_file.write_bytes(b"T" * 1024)

    remote_idx = {
        syncer.s3_key("run/dfl_workspace/model/256RTMLiaeUDT_SAEHD_decoder.npy"): (1024, "deadbeef-4"),
        syncer.s3_key("run/dfl_workspace/aligned_cache.tar"): (1024, "cafebabe-2"),
    }

    # Fixed-size mutable .npy with multipart ETag MUST re-upload
    did_up_npy, nb_npy = syncer.upload_file(
        npy_file, "run/dfl_workspace/model/256RTMLiaeUDT_SAEHD_decoder.npy", remote_index=remote_idx
    )
    assert did_up_npy is True
    assert nb_npy == 1024

    # Static .tar with same size + multipart ETag still skips cleanly
    did_up_tar, _ = syncer.upload_file(
        tar_file, "run/dfl_workspace/aligned_cache.tar", remote_index=remote_idx
    )
    assert did_up_tar is False


def test_save_preview_png_falls_back_to_dfl_history_last_jpg(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    hist_dir = model_dir / "256RTMLiaeUDT_SAEHD_history" / "SAEHD"
    hist_dir.mkdir(parents=True)
    cv2.imwrite(str(hist_dir / "_last.jpg"), np.full((64, 128, 3), 140, dtype=np.uint8))

    class _EmptyPreviewModel:
        def get_preview_images(self) -> list[Any]:
            return []

    out = tmp_path / "step_001000.png"
    ok = _save_preview_png(
        _EmptyPreviewModel(),
        out,
        step=1000,
        target_steps=50_000,
        stage="A",
        loss_val=2.16,
        model_dir=model_dir,
    )
    assert ok is True
    im = cv2.imread(str(out))
    assert im is not None and im.shape == (64 + 28, 128, 3)


def test_has_aligned_faces_detects_manifest_only_unpacked_gap(tmp_path: Path) -> None:
    """Having export_manifest.json + aligned_cache.tar without unpacked JPEGs must report False until unpacked."""
    ws = tmp_path / "dfl_ws"
    ws.mkdir(parents=True)
    (ws / "export_manifest.json").write_text("{}", encoding="utf-8")
    assert _has_aligned_faces(ws) is False

    (ws / "data_src" / "aligned").mkdir(parents=True)
    (ws / "data_dst" / "aligned").mkdir(parents=True)
    assert _has_aligned_faces(ws) is False

    (ws / "data_src" / "aligned" / "s0.jpg").write_bytes(b"jpg")
    assert _has_aligned_faces(ws) is False

    (ws / "data_dst" / "aligned" / "d0.jpg").write_bytes(b"jpg")
    assert _has_aligned_faces(ws) is True
