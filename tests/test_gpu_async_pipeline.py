"""Phase 17 tests: Local NVMe Scratchpad, AsyncDriveSyncer, Smart Auto-Encoder, Async Stage 1/2 & DFL NVMe Sync."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from face_pipeline.config import Stage1Config, Stage2Config, create_onnx_session
from face_pipeline.dfl.presets import auto_scale_dfl_batch_size
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.stage2 import Stage2Runner
from face_pipeline.storage import (
    SCRATCH_DIR_ENV,
    AsyncDriveSyncer,
    TrackSwapAssignment,
    TrainingConfig,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
    resolve_scratch_root,
    stage_file_to_scratch,
)
from face_pipeline.video import (
    AsyncVideoWriter,
    ChunkedVideoWriter,
    iter_video_frames,
    iter_video_frames_prefetched,
    probe_video,
)
from tests.test_dfm_inpaint_temporal import (
    _write_synthetic_dfm_onnx,
    _write_synthetic_lama_onnx,
)
from tests.test_stage1_pipeline import _StubDetector
from tests.test_v2_worker_cli import (
    _write_synthetic_source_photos,
    make_mock_dfl_trainer,
)


def test_scratch_resolution_staging_and_async_drive_syncer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(SCRATCH_DIR_ENV, raising=False)
    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    assert resolve_scratch_root(local_ws) is None

    scratch_dir = tmp_path / "nvme_scratch"
    monkeypatch.setenv(SCRATCH_DIR_ENV, str(scratch_dir))
    assert resolve_scratch_root(local_ws) == scratch_dir.resolve()

    monkeypatch.setenv(SCRATCH_DIR_ENV, "off")
    assert resolve_scratch_root(local_ws) is None

    # Idempotent file staging
    src_file = local_ws / "clip.mp4"
    src_file.write_bytes(b"video-bytes-12345")
    staged1 = stage_file_to_scratch(src_file, scratch_dir)
    assert staged1.is_file() and staged1.read_bytes() == b"video-bytes-12345"
    mtime1 = staged1.stat().st_mtime_ns
    staged2 = stage_file_to_scratch(src_file, scratch_dir)
    assert staged2 == staged1 and staged2.stat().st_mtime_ns == mtime1

    # AsyncDriveSyncer atomic file + directory sync
    nvme_out = scratch_dir / "chunk_0000.mp4"
    nvme_out.write_bytes(b"encoded-chunk-payload")
    drive_dst = local_ws / "stage2" / "chunks" / "chunk_0000.mp4"

    nvme_model_dir = scratch_dir / "model"
    nvme_model_dir.mkdir(parents=True)
    (nvme_model_dir / "SAEHD_data.dat").write_bytes(b"ckpt-data")
    drive_model_dir = local_ws / "training_runs" / "r1" / "dfl_workspace" / "model"

    with AsyncDriveSyncer() as syncer:
        syncer.enqueue_file(nvme_out, drive_dst, delete_src=True)
        syncer.enqueue_dir(nvme_model_dir, drive_model_dir)
        syncer.flush()

    assert drive_dst.read_bytes() == b"encoded-chunk-payload"
    assert not nvme_out.exists()
    assert (drive_model_dir / "SAEHD_data.dat").read_bytes() == b"ckpt-data"


def test_create_onnx_session_tuned_options_and_vram_scaling(tmp_path: Path):
    dfm_path = _write_synthetic_dfm_onnx(tmp_path / "tuned.dfm", resolution=128)
    sess = create_onnx_session(dfm_path, providers=["CPUExecutionProvider"])
    assert len(sess.get_inputs()) >= 1

    # VRAM-aware DFL batch scaling
    assert auto_scale_dfl_batch_size(256, 8, None) == 8
    assert auto_scale_dfl_batch_size(224, 8, 15_360) == 12   # T4 16GB
    assert auto_scale_dfl_batch_size(256, 8, 23_034) == 12   # L4 24GB (Stage B GAN headroom)
    assert auto_scale_dfl_batch_size(320, 4, 23_034) == 8    # L4 24GB (Stage B GAN headroom)
    assert auto_scale_dfl_batch_size(256, 8, 40_960) == 24   # A100 40GB
    assert auto_scale_dfl_batch_size(224, 8, 81_920) == 32   # A100 80GB


def test_smart_encoder_async_writer_error_propagation_and_prefetched_reader(
    synthetic_video: Path,
    tmp_path: Path,
):
    # 1. Prefetched reader yields bit-identical frame sequence as synchronous reader
    sync_frames = list(iter_video_frames(synthetic_video, start_frame=5, end_frame=20))
    async_frames = list(
        iter_video_frames_prefetched(synthetic_video, start_frame=5, end_frame=20, prefetch_size=4)
    )
    assert len(async_frames) == len(sync_frames) == 15
    for sf, af in zip(sync_frames, async_frames):
        assert af.frame_idx == sf.frame_idx
        assert np.array_equal(af.bgr, sf.bgr)

    # Early break cleanly terminates background decode thread
    early = []
    for df in iter_video_frames_prefetched(synthetic_video, start_frame=0, end_frame=50, prefetch_size=4):
        early.append(df.frame_idx)
        if len(early) == 4:
            break
    assert early == [0, 1, 2, 3]

    # 2. AsyncVideoWriter writes frames on background thread & syncs atomically via AsyncDriveSyncer
    nvme_mp4 = tmp_path / "nvme_chunk.mp4"
    drive_mp4 = tmp_path / "drive" / "chunk.mp4"
    with AsyncDriveSyncer() as syncer:
        with AsyncVideoWriter(
            nvme_mp4,
            width=160,
            height=120,
            fps=20.0,
            crf=20,
            prefer_nvenc=False,
            preset="fast",
            final_sync_path=drive_mp4,
            drive_syncer=syncer,
        ) as aw:
            assert aw.codec_name == "libx264"
            for i in range(25):
                aw.write_frame(np.full((120, 160, 3), (i * 8, 90, 140), dtype=np.uint8))
        syncer.flush()

    assert drive_mp4.is_file()
    assert not nvme_mp4.exists()
    assert probe_video(drive_mp4).frame_count == 25

    # 3. AsyncVideoWriter propagates background encoder errors cleanly on close()
    class _FailingWriter:
        codec_name = "mock"

        def write_frame(self, bgr: np.ndarray) -> None:
            _ = bgr
            raise RuntimeError("Simulated encoder crash")

        def close(self) -> None:
            return None

    bad_writer = AsyncVideoWriter(
        tmp_path / "bad.mp4",
        width=64,
        height=64,
        fps=20.0,
        writer_instance=_FailingWriter(),  # type: ignore[arg-type]
    )
    bad_writer.write_frame(np.zeros((64, 64, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="Simulated encoder crash"):
        bad_writer.close()

    # 4. Tier 2 system FFmpeg NVENC pipe invocation contract (using a stubbed command wrapper)
    stub_ffmpeg = tmp_path / ("fake_ffmpeg.bat" if sys.platform == "win32" else "fake_ffmpeg.sh")
    capture_file = tmp_path / "pipe_bytes.bin"
    py_sink = tmp_path / "pipe_sink.py"
    py_sink.write_text(
        f"import sys; from pathlib import Path\n"
        f"data = sys.stdin.buffer.read()\n"
        f"Path({str(capture_file)!r}).write_bytes(data)\n",
        encoding="utf-8",
    )
    if sys.platform == "win32":
        stub_ffmpeg.write_text(f'@echo off\n"{sys.executable}" "{py_sink}"\n', encoding="utf-8")
    else:
        stub_ffmpeg.write_text(f'#!/bin/sh\n"{sys.executable}" "{py_sink}"\n', encoding="utf-8")
        stub_ffmpeg.chmod(0o755)

    # Monkeypatch Tier 1 PyAV h264_nvenc init to fail so Tier 2 system FFmpeg NVENC pipe activates
    orig_choose = ChunkedVideoWriter._init_with_codec

    def _fail_nvenc(self: ChunkedVideoWriter, name: str) -> None:
        if name == "h264_nvenc":
            raise RuntimeError("PyAV wheel lacks NVENC")
        orig_choose(self, name)

    mp = pytest.MonkeyPatch()
    mp.setattr(ChunkedVideoWriter, "_init_with_codec", _fail_nvenc)
    try:
        with ChunkedVideoWriter(
            tmp_path / "nvenc_pipe_out.mp4",
            width=64,
            height=48,
            fps=20.0,
            prefer_nvenc=True,
            ffmpeg_nvenc_bin=str(stub_ffmpeg),
        ) as w2:
            assert w2.codec_name == "ffmpeg_h264_nvenc"
            for _ in range(3):
                w2.write_frame(np.zeros((48, 64, 3), dtype=np.uint8))
    finally:
        mp.undo()
    assert capture_file.is_file() and capture_file.stat().st_size == 3 * 48 * 64 * 3


def test_async_stage1_and_stage2_pipelines_with_nvme_scratchpad(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    drive_ws_dir = tmp_path / "drive_ws"
    nvme_dir = tmp_path / "nvme_scratch"
    monkeypatch.setenv(SCRATCH_DIR_ENV, str(nvme_dir))

    ws = WorkspaceManager(drive_ws_dir)
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("AsyncPipelineTest", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    # 1. Stage 1 with prefetched decode + AsyncVideoWriter QA rendering + NVMe scratchpad
    s1 = Stage1Runner(ws, device="cpu", detector=_StubDetector())
    idx = s1.run(proj.project_id, config=Stage1Config(chunk_frames=30, render_annotated_qa=True))
    assert len(idx.tracks) >= 1
    qa_mp4 = ws.stage1_dir(proj.project_id) / "annotated_qa.mp4"
    assert qa_mp4.is_file()
    assert probe_video(qa_mp4).frame_count == meta.frame_count

    # 2. Stage 2 4-stage async pipeline with synthetic .dfm + LaMa + Temporal Stabilizer + NVMe scratchpad
    _write_synthetic_dfm_onnx(
        ws.project_dir(proj.project_id) / "training_runs" / "r_async" / "model.dfm",
        resolution=128,
    )
    _write_synthetic_lama_onnx(ws.models_dir / "lama_fp32.onnx", size=128)

    s2 = Stage2Runner(ws, device="cpu")
    out_mp4 = s2.run(
        proj.project_id,
        assignments=[
            TrackSwapAssignment(
                track_id=1,
                enabled=True,
                mode="trained_model",
                trained_backend="dfm",
                trained_model_path="training_runs/r_async/model.dfm",
            )
        ],
        config=Stage2Config(chunk_frames=30, prefer_nvenc=False, enable_async_pipeline=True, encoder_preset="fast"),
        vfx_config=VFXBlendConfig(
            blend_mode="laplacian",
            color_transfer_mode="lct",
            use_bisenet_parsing=False,
            use_xseg_occluder=False,
            jaw_inpaint_enabled=True,
            temporal_deflicker_strength=0.4,
            temporal_color_stabilize=0.45,
        ),
        trim_window=TrimWindow(start_sec=0.5, end_sec=2.0),
    )

    assert out_mp4.is_file()
    out_meta = probe_video(out_mp4)
    assert out_meta.frame_count == 30
    assert out_meta.has_audio is True
    # Source video was staged onto NVMe scratchpad
    assert (nvme_dir / proj.project_id / "source" / "sample.mp4").is_file()


def test_dfl_runner_nvme_scratchpad_and_extend_after_colab_reconnect(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    drive_ws_dir = tmp_path / "drive_ws_dfl"
    ws = WorkspaceManager(drive_ws_dir)
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("DFLScratchResume", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    Stage1Runner(ws, device="cpu", detector=_StubDetector()).run(
        proj.project_id,
        config=Stage1Config(chunk_frames=30, render_annotated_qa=False),
    )
    src_ds_id = "src_nvme"
    _write_synthetic_source_photos(ws.source_dataset_dir(proj.project_id, src_ds_id), count=3)

    # Session 1: Train on NVMe scratch #1 -> verify all durable artifacts synced to Drive
    nvme_1 = tmp_path / "nvme_session_1"
    monkeypatch.setenv(SCRATCH_DIR_ENV, str(nvme_1))
    trainer1 = make_mock_dfl_trainer(ws, tmp_path / "t1")
    cfg1 = TrainingConfig(
        preset="dfl_wf_224_fast",
        pretrained_model="dfl_wf_224_fast",
        resolution=224,
        total_steps=400,
        batch_size=4,
    )
    run1 = trainer1.train(
        proj.project_id,
        "run_nvme_01",
        source_dataset_id=src_ds_id,
        track_id=1,
        config=cfg1,
        trim_window=TrimWindow(start_sec=0.0, end_sec=2.0),
    )
    assert run1.current_step == 400
    drive_run_dir = ws.training_run_dir(proj.project_id, "run_nvme_01")
    assert (drive_run_dir / "model.dfm").is_file()
    assert (drive_run_dir / "dfl_workspace" / "model" / "SAEHD_data.dat").is_file()
    assert (drive_run_dir / "dfl_workspace" / "export_manifest.json").is_file()

    # Session 2: Simulate Colab disconnect with brand-new empty NVMe scratch #2 -> Extend/Retrain re-hydrates from Drive
    nvme_2 = tmp_path / "nvme_session_2"
    monkeypatch.setenv(SCRATCH_DIR_ENV, str(nvme_2))
    trainer2 = make_mock_dfl_trainer(ws, tmp_path / "t2")
    cfg2 = cfg1.model_copy(update={"extend_steps": 400, "force_stage": "C"})
    run2 = trainer2.train(
        proj.project_id,
        "run_nvme_01",
        source_dataset_id=src_ds_id,
        track_id=1,
        config=cfg2,
        trim_window=TrimWindow(start_sec=0.0, end_sec=2.0),
    )
    assert run2.current_step == 800
    assert run2.current_stage == "C"
    assert (drive_run_dir / "model.dfm").is_file()
    assert (nvme_2 / proj.project_id / "training_runs" / "run_nvme_01" / "dfl_workspace" / "model" / "SAEHD_data.dat").is_file()
