"""Phase 10.1 tests: V2 CLI commands (extract-dense, train, merge-preview) & PipelineWorker V2 job dispatch."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from face_pipeline.cli import app as cli_app
from face_pipeline.config import Stage1Config
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.storage import (
    JobQueue,
    JobStatus,
    JobTarget,
    JobType,
    TrackSwapAssignment,
    TrainingConfig,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from face_pipeline.worker import PipelineWorker
from tests.test_stage1_pipeline import _StubDetector


def _write_synthetic_source_photos(ds_dir: Path, count: int = 4) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img = np.full((240, 240, 3), (120 + i * 10, 145, 175), dtype=np.uint8)
        cv2.circle(img, (120, 120), 60, (190, 170, 155), -1)
        cv2.imwrite(str(ds_dir / f"src_{i:02d}.jpg"), img)


def test_v2_cli_help_and_flag_smoke():
    runner = CliRunner()

    res_dense = runner.invoke(cli_app, ["extract-dense", "--help"])
    assert res_dense.exit_code == 0
    for flag in ("--source-dataset-id", "--track-id", "--resolution", "--start-sec", "--end-sec"):
        assert flag in res_dense.stdout

    res_train = runner.invoke(cli_app, ["train", "--help"])
    assert res_train.exit_code == 0
    for flag in ("--source-dataset-id", "--track-id", "--preset", "--steps", "--extend-steps", "--force-stage"):
        assert flag in res_train.stdout

    res_prev = runner.invoke(cli_app, ["merge-preview", "--help"])
    assert res_prev.exit_code == 0
    for flag in ("--model-path", "--blend-mode", "--color-mode", "--relight", "--grain", "--samples"):
        assert flag in res_prev.stdout


def test_pipeline_worker_dispatches_extract_dense_train_and_merge_preview(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws_dir = tmp_path / "ws"
    ws = WorkspaceManager(ws_dir)
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("V2WorkerTest", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    det = _StubDetector()
    Stage1Runner(ws, device="cpu", detector=det).run(
        proj.project_id,
        config=Stage1Config(chunk_frames=30, render_annotated_qa=False),
    )

    src_ds_id = "src_worker_a"
    _write_synthetic_source_photos(ws.source_dataset_dir(proj.project_id, src_ds_id), count=4)

    queue = JobQueue(ws)
    worker = PipelineWorker(
        ws_dir,
        worker_id="colab-v2-test",
        target=JobTarget.COLAB,
        device="cpu",
        detector=det,
    )

    cfg = TrainingConfig(
        preset="quick_192",
        resolution=192,
        ae_dims=128,
        e_dims=32,
        d_dims=32,
        total_steps=2,
        batch_size=2,
        preview_interval=2,
        checkpoint_interval=2,
        use_vgg_loss=False,
        use_gan_loss=False,
    )
    trim = TrimWindow(start_sec=0.0, end_sec=2.0)

    # 1. Enqueue & execute EXTRACT_DENSE_FACESET
    queue.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.EXTRACT_DENSE_FACESET,
        target=JobTarget.COLAB,
        source_dataset_id=src_ds_id,
        track_id=1,
        training_config=cfg,
        trim_window=trim,
    )
    res1 = worker.run_once()
    assert res1 is not None and res1.status == JobStatus.COMPLETED
    assert (ws.dense_facesets_dir(proj.project_id) / f"src_{src_ds_id}_192" / "dense_meta.json").is_file()
    assert (ws.dense_facesets_dir(proj.project_id) / "dst_track_1_192" / "dense_meta.json").is_file()

    # 2. Enqueue & execute TRAIN_LIAE_MODEL
    queue.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.TRAIN_LIAE_MODEL,
        target=JobTarget.COLAB,
        training_run_id="run_w01",
        source_dataset_id=src_ds_id,
        track_id=1,
        training_config=cfg,
        trim_window=trim,
    )
    res2 = worker.run_once()
    assert res2 is not None and res2.status == JobStatus.COMPLETED
    run_meta = ws.load_training_run(proj.project_id, "run_w01")
    assert run_meta.status == "completed"
    assert run_meta.current_step == 2
    assert run_meta.inference_rel_path is not None
    assert ws.resolve_project_path(proj.project_id, run_meta.inference_rel_path).is_file()

    # 3. Enqueue & execute RENDER_MERGE_PREVIEW using the trained inference.pt
    queue.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.RENDER_MERGE_PREVIEW,
        target=JobTarget.COLAB,
        swap_assignments=[
            TrackSwapAssignment(
                track_id=1,
                enabled=True,
                mode="trained_model",
                trained_backend="liae_ud",
                trained_model_path=run_meta.inference_rel_path,
            )
        ],
        vfx_config=VFXBlendConfig(
            blend_mode="laplacian",
            color_transfer_mode="lct",
            use_bisenet_parsing=False,
            use_xseg_occluder=False,
        ),
        trim_window=trim,
    )
    res3 = worker.run_once()
    assert res3 is not None and res3.status == JobStatus.COMPLETED
    preview_pngs = list(ws.merge_previews_dir(proj.project_id).glob("compare_f*.png"))
    assert len(preview_pngs) >= 1
