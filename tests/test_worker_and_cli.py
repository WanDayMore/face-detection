"""Phase 3.4 tests: Typer CLI commands and PipelineWorker run_once job dispatch, heartbeats & failure recovery."""

from __future__ import annotations

import shutil
from pathlib import Path

from typer.testing import CliRunner

from face_pipeline.cli import app as cli_app
from face_pipeline.config import FacesetExportConfig, Stage1Config
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.storage import (
    JobQueue,
    JobStatus,
    JobTarget,
    JobType,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from face_pipeline.worker import PipelineWorker
from tests.test_stage1_pipeline import _StubDetector


def test_cli_help_subcommands_and_models_status(tmp_path: Path):
    runner = CliRunner()
    res_help = runner.invoke(cli_app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in ("serve", "worker", "track", "render-qa", "export-faceset", "swap", "models"):
        assert cmd in res_help.stdout

    # Verify subcommand --help parsing
    for sub in (["worker", "--help"], ["swap", "--help"], ["models", "--help"]):
        res = runner.invoke(cli_app, sub)
        assert res.exit_code == 0

    ws_dir = tmp_path / "ws"
    res_models = runner.invoke(cli_app, ["models", "status", "--workspace", str(ws_dir)])
    assert res_models.exit_code == 0
    assert "buffalo_l" in res_models.stdout
    assert "inswapper_128" in res_models.stdout

    # Worker --once on empty queue exits cleanly
    res_worker = runner.invoke(
        cli_app,
        ["worker", "--workspace", str(ws_dir), "--target", "local", "--device", "cpu", "--once"],
    )
    assert res_worker.exit_code == 0
    assert "No matching pending jobs" in res_worker.stdout


def test_worker_run_once_executes_jobs_updates_project_and_handles_failure(
    synthetic_video: Path, tmp_path: Path
):
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("WorkerTest", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    # Seed Stage 1 data
    Stage1Runner(ws, device="cpu", detector=_StubDetector()).run(
        proj.project_id, config=Stage1Config(chunk_frames=60, render_annotated_qa=False)
    )

    jq = JobQueue(ws)
    worker = PipelineWorker(ws.root, worker_id="local-test-01", target=JobTarget.LOCAL, device="cpu")

    # Empty queue writes idle heartbeat and returns None
    assert worker.run_once() is None
    workers = jq.list_workers(online_threshold_sec=60)
    assert any(w["worker_id"] == "local-test-01" and w["online"] is True and w["status"] == "idle" for w in workers)

    # 1. Dispatch EXPORT_FACESET job
    job_fs = jq.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.EXPORT_FACESET,
        target=JobTarget.LOCAL,
        faceset_config=FacesetExportConfig(image_size=256, sample_every_n=10, export_masks=False),
    )
    res_fs = worker.run_once()
    assert res_fs is not None
    assert res_fs.job_id == job_fs.job_id
    assert res_fs.status == JobStatus.COMPLETED

    # 2. Dispatch RENDER_QA job -> verifies project manifest updated with annotated_qa_rel_path
    job_qa = jq.create_and_enqueue(
        project_id=proj.project_id,
        job_type=JobType.RENDER_QA,
        target=JobTarget.LOCAL,
    )
    res_qa = worker.run_once()
    assert res_qa is not None
    assert res_qa.job_id == job_qa.job_id
    assert res_qa.status == JobStatus.COMPLETED
    updated_manifest = ws.load_project(proj.project_id)
    assert updated_manifest.annotated_qa_rel_path == "stage1/annotated_qa.mp4"
    assert (ws.project_dir(proj.project_id) / "stage1" / "annotated_qa.mp4").is_file()

    # 3. Dispatch failing job -> verifies FAILED state + traceback + worker returns to idle
    bad_job = jq.create_and_enqueue(
        project_id="nonexistent_proj",
        job_type=JobType.RENDER_QA,
        target=JobTarget.LOCAL,
    )
    bad_res = worker.run_once()
    assert bad_res is not None
    assert bad_res.job_id == bad_job.job_id
    assert bad_res.status == JobStatus.FAILED
    assert bad_res.error is not None
    workers_after = jq.list_workers(online_threshold_sec=60)
    assert any(w["worker_id"] == "local-test-01" and w["status"] == "idle" for w in workers_after)
