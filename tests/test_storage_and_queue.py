"""Phase 1.1 tests: Config, Drive-safe WorkspaceManager, Atomic JSON, and JobQueue."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from face_pipeline.config import Stage1Config, resolve_onnx_providers
from face_pipeline.storage import (
    JobQueue,
    JobStatus,
    JobTarget,
    JobType,
    ProjectManifest,
    VideoMetadata,
    WorkspaceManager,
    atomic_write_json,
    read_json_model,
)


def _dummy_video_meta() -> VideoMetadata:
    return VideoMetadata(
        filename="clip.mp4",
        relative_path="source/clip.mp4",
        width=640,
        height=360,
        fps=30.0,
        frame_count=300,
        duration_sec=10.0,
        has_audio=True,
        video_codec="h264",
        audio_codec="aac",
    )


def test_config_and_provider_resolution():
    cfg = Stage1Config()
    assert cfg.expected_primary_faces == 2
    providers_cpu = resolve_onnx_providers("cpu")
    assert providers_cpu == ["CPUExecutionProvider"]
    providers_auto = resolve_onnx_providers("auto")
    assert "CPUExecutionProvider" in providers_auto


def test_atomic_write_and_workspace_crud(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    assert (ws.root / "models_cache").is_dir()
    assert (ws.jobs_dir / "pending").is_dir()

    proj = ws.create_project("Interview 01", _dummy_video_meta())
    loaded = ws.load_project(proj.project_id)
    assert loaded.name == "Interview 01"
    assert len(ws.list_projects()) == 1

    # Path traversal guard
    with pytest.raises(ValueError):
        ws.resolve_project_path(proj.project_id, "../../escape.txt")

    # Atomic overwrite leaves no leftover .tmp files
    loaded.notes = "Verified atomic update"
    atomic_write_json(ws.project_manifest_path(proj.project_id), loaded)
    reloaded = read_json_model(ws.project_manifest_path(proj.project_id), ProjectManifest)
    assert reloaded.notes == "Verified atomic update"
    leftovers = [p for p in ws.project_dir(proj.project_id).iterdir() if ".tmp." in p.name]
    assert leftovers == []

    ws.delete_project(proj.project_id)
    assert ws.list_projects() == []


def test_job_queue_lifecycle_target_filtering_and_stale_recovery(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    jq = JobQueue(ws)

    # Enqueue a colab job and a local job
    j_colab = jq.create_and_enqueue(
        project_id="proj_a",
        job_type=JobType.STAGE1_TRACK,
        target=JobTarget.COLAB,
    )
    j_local = jq.create_and_enqueue(
        project_id="proj_b",
        job_type=JobType.STAGE1_TRACK,
        target=JobTarget.LOCAL,
    )

    # Local worker should only claim local job
    claimed_local = jq.claim_next("local-1", JobTarget.LOCAL, "cpu")
    assert claimed_local is not None
    assert claimed_local.job_id == j_local.job_id
    assert claimed_local.status == JobStatus.RUNNING

    # Second local claim returns None (colab job untouched)
    assert jq.claim_next("local-1", JobTarget.LOCAL, "cpu") is None

    # Update progress & complete local job
    jq.update_progress(claimed_local, progress=0.5, current_chunk=1, total_chunks=2, fps=12.34)
    fetched = jq.get_job(j_local.job_id)
    assert fetched is not None and fetched.progress == 0.5 and fetched.fps == 12.34
    jq.complete_job(claimed_local, "Done")
    assert jq.get_job(j_local.job_id).status == JobStatus.COMPLETED

    # Colab worker claims colab job, then simulate Colab crash (stale updated_at)
    claimed_colab = jq.claim_next("colab-1", JobTarget.COLAB, "cuda")
    assert claimed_colab is not None and claimed_colab.job_id == j_colab.job_id

    stale_time = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
    claimed_colab.updated_at = stale_time
    atomic_write_json(ws.jobs_dir / "running" / f"{j_colab.job_id}.json", claimed_colab)

    # New colab worker recovers stale job and claims it cleanly
    recovered = jq.claim_next("colab-2", JobTarget.COLAB, "cuda", stale_timeout_sec=120)
    assert recovered is not None
    assert recovered.job_id == j_colab.job_id
    assert recovered.worker_id == "colab-2"

    # Worker heartbeat visibility
    jq.write_heartbeat("colab-2", JobTarget.COLAB, "cuda", gpu_name="NVIDIA L4", status="busy", current_job_id=j_colab.job_id)
    workers = jq.list_workers(online_threshold_sec=60)
    assert len(workers) == 1
    assert workers[0]["online"] is True
    assert workers[0]["gpu_name"] == "NVIDIA L4"
