"""Phase 10.1 & 15.1 tests: V3 CLI commands (train, merge-preview, swap, models) & PipelineWorker DFL dispatch."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from face_pipeline.cli import app as cli_app
from face_pipeline.config import Stage1Config
from face_pipeline.dfl.runner import DFLTrainerRunner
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
from tests.test_dfm_inpaint_temporal import _write_synthetic_dfm_onnx
from tests.test_stage1_pipeline import _StubDetector


def _write_synthetic_source_photos(ds_dir: Path, count: int = 4) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img = np.full((240, 240, 3), (120 + i * 10, 145, 175), dtype=np.uint8)
        cv2.circle(img, (120, 120), 60, (190, 170, 155), -1)
        cv2.imwrite(str(ds_dir / f"src_{i:02d}.jpg"), img)


def _write_mock_dfl_driver_script(script_path: Path, synthetic_dfm_template: Path) -> Path:
    """Write a fast standalone driver script that simulates `dfl_headless_driver.py` and emits a real `.dfm`."""
    code = f"""
import argparse, json, shutil
from pathlib import Path
import cv2, numpy as np

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
cfg = json.loads(Path(p.parse_args().config).read_text(encoding="utf-8"))

model_dir = Path(cfg["model_dir"])
model_dir.mkdir(parents=True, exist_ok=True)
(model_dir / "SAEHD_data.dat").write_bytes(b"dfl-ckpt-v3")

metrics_path = Path(cfg["metrics_path"])
previews_dir = Path(cfg["previews_dir"])
previews_dir.mkdir(parents=True, exist_ok=True)

start = int(cfg["start_step"])
target = int(cfg["target_steps"])
stage = cfg["stage_segments"][-1]["stage"] if cfg.get("stage_segments") else "A"

for step in (max(start + 1, target // 2), target):
    with open(metrics_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{
            "step": step, "stage": stage, "loss_src": 0.14, "loss_dst": 0.16,
            "loss_total": 0.30, "lr": 5e-5, "steps_per_sec": 8.0
        }}) + "\\n")

prev = np.full((128, 512, 3), (85, 115, 145), dtype=np.uint8)
cv2.imwrite(str(previews_dir / f"step_{{target:07d}}.png"), prev)
shutil.copy2({str(synthetic_dfm_template)!r}, cfg["dfm_output_path"])
"""
    script_path.write_text(code.strip() + "\n", encoding="utf-8")
    return script_path


def make_mock_dfl_trainer(ws: WorkspaceManager, tmp_path: Path) -> DFLTrainerRunner:
    """Create a `DFLTrainerRunner` wired to the current Python, stub repo, and mock driver emitting real `.dfm`."""
    fake_repo = tmp_path / "fake_dfl_repo"
    fake_repo.mkdir(parents=True, exist_ok=True)
    dfm_tpl = _write_synthetic_dfm_onnx(tmp_path / "template_model.dfm", resolution=128)
    driver_script = _write_mock_dfl_driver_script(tmp_path / "mock_dfl_driver.py", dfm_tpl)

    # Pre-seed pretrained folder so tests stay 100% offline
    pre_dir = ws.models_dir / "dfl_pretrained" / "dfl_wf_224_fast"
    pre_dir.mkdir(parents=True, exist_ok=True)
    (pre_dir / "pretrain_SAEHD_data.dat").write_bytes(b"pretrained-wf-seed")

    def _stub_extract(cmd: list[str], cwd: Path | None = None) -> None:
        _ = cwd
        if "--output-dir" in cmd:
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            img = np.full((128, 128, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(out_dir / "00000_0.jpg"), img)

    return DFLTrainerRunner(
        ws,
        device="cpu",
        dfl_python=Path(sys.executable),
        dfl_repo=fake_repo,
        driver_script=driver_script,
        extract_command_runner=_stub_extract,
    )


def test_v3_cli_help_and_models_status_smoke(tmp_path: Path):
    runner = CliRunner()

    res_dense = runner.invoke(cli_app, ["extract-dense", "--help"])
    assert res_dense.exit_code == 0
    for flag in ("--source-dataset-id", "--track-id", "--resolution", "--start-sec", "--end-sec"):
        assert flag in res_dense.stdout

    res_train = runner.invoke(cli_app, ["train", "--help"])
    assert res_train.exit_code == 0
    for flag in (
        "--source-dataset-id",
        "--track-id",
        "--preset",
        "--pretrained-model",
        "--steps",
        "--extend-steps",
        "--force-stage",
    ):
        assert flag in res_train.stdout

    res_prev = runner.invoke(cli_app, ["merge-preview", "--help"])
    assert res_prev.exit_code == 0
    for flag in ("--model-path", "--blend-mode", "--color-mode", "--relight", "--grain", "--jaw-inpaint", "--samples"):
        assert flag in res_prev.stdout

    res_swap = runner.invoke(cli_app, ["swap", "--help"])
    assert res_swap.exit_code == 0
    for flag in ("--model-path", "--jaw-inpaint", "--deflicker"):
        assert flag in res_swap.stdout

    res_status = runner.invoke(cli_app, ["models", "status", "--workspace", str(tmp_path / "ws_cli")])
    assert res_status.exit_code == 0
    assert "lama_inpaint" in res_status.stdout
    assert "dfl_wf_256_rtm" in res_status.stdout

    res_dfl_dl = runner.invoke(cli_app, ["models", "download-dfl", "--help"])
    assert res_dfl_dl.exit_code == 0
    assert "dfl_wf_256_rtm" in res_dfl_dl.stdout


def test_pipeline_worker_dispatches_extract_dense_dfl_train_and_merge_preview(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws_dir = tmp_path / "ws"
    ws = WorkspaceManager(ws_dir)
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("V3WorkerTest", meta)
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
        worker_id="colab-v3-test",
        target=JobTarget.COLAB,
        device="cpu",
        detector=det,
        custom_dfl_trainer=make_mock_dfl_trainer(ws, tmp_path),
    )

    cfg = TrainingConfig(
        preset="dfl_wf_224_fast",
        pretrained_model="dfl_wf_224_fast",
        resolution=224,
        total_steps=400,
        batch_size=4,
        preview_interval=200,
        checkpoint_interval=200,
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
    assert (ws.dense_facesets_dir(proj.project_id) / f"src_{src_ds_id}_256" / "dense_meta.json").is_file()

    # 2. Enqueue & execute TRAIN_DFL_MODEL
    queue.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.TRAIN_DFL_MODEL,
        target=JobTarget.COLAB,
        training_run_id="run_w01",
        source_dataset_id=src_ds_id,
        track_id=1,
        training_config=cfg,
        trim_window=trim,
    )
    res2 = worker.run_once()
    assert res2 is not None and res2.status == JobStatus.COMPLETED, res2.error if res2 else None
    run_meta = ws.load_training_run(proj.project_id, "run_w01")
    assert run_meta.status == "completed"
    assert run_meta.current_step == 400
    assert run_meta.dfm_rel_path is not None
    assert ws.resolve_project_path(proj.project_id, run_meta.dfm_rel_path).is_file()

    # 3. Enqueue & execute RENDER_MERGE_PREVIEW using the exported .dfm ONNX model + LaMa jaw inpainting
    queue.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.RENDER_MERGE_PREVIEW,
        target=JobTarget.COLAB,
        swap_assignments=[
            TrackSwapAssignment(
                track_id=1,
                enabled=True,
                mode="trained_model",
                trained_backend="dfm",
                trained_model_path=run_meta.dfm_rel_path,
            )
        ],
        vfx_config=VFXBlendConfig(
            blend_mode="laplacian",
            color_transfer_mode="lct",
            use_bisenet_parsing=False,
            use_xseg_occluder=False,
            jaw_inpaint_enabled=True,
        ),
        trim_window=trim,
    )
    res3 = worker.run_once()
    assert res3 is not None and res3.status == JobStatus.COMPLETED, res3.error if res3 else None
    preview_pngs = list(ws.merge_previews_dir(proj.project_id).glob("compare_f*.png"))
    assert len(preview_pngs) >= 1
