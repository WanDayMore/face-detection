"""Phase 21.2 Unit, Smoke & Integration Tests: Batch-Chaining S3 + NVMe AWS Headless Worker."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.cloud.spot_watchdog import SpotAndBudgetWatchdog
from face_pipeline.storage import (
    JobQueue,
    JobSpec,
    JobStatus,
    JobTarget,
    JobType,
    WorkspaceManager,
)
from face_pipeline.worker import AWSBatchWorker


class _MockS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[str] = []
        self.downloads: list[str] = []

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        contents = []
        for (b, k), data in sorted(self.objects.items()):
            if b == Bucket and k.startswith(Prefix):
                etag = hashlib.md5(data).hexdigest()
                contents.append({"Key": k, "Size": len(data), "ETag": f'"{etag}"'})
        return {"Contents": contents, "IsTruncated": False}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()
        self.uploads.append(key)

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(self.objects[(bucket, key)])
        self.downloads.append(key)

    def delete_object(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}


class _NoSpotIMDS:
    def check_spot_interruption(self) -> None:
        return None

    def get_instance_id(self) -> str:
        return "i-0awsworker"


# ---------------------------------------------------------------------------
# Unit + Integration Test: Multi-job batch chaining priority order & post-batch self-termination
# ---------------------------------------------------------------------------


def test_aws_batch_worker_chains_stage1_then_stage2_and_self_terminates(
    tmp_path: Path, monkeypatch: Any
) -> None:
    s3_mock = _MockS3()
    syncer = S3WorkspaceSyncer(bucket="fp-seoul-batch", s3_client=s3_mock)

    # Seed S3 with a staged project & TWO queued jobs (intentionally enqueued out of order: Stage 2 first, Stage 1 second)
    local_seed = WorkspaceManager(tmp_path / "local_pc")
    seed_queue = JobQueue(local_seed)
    (local_seed.project_dir("proj_batch") / "source").mkdir(parents=True, exist_ok=True)
    (local_seed.project_dir("proj_batch") / "source" / "clip.mp4").write_bytes(b"video")

    j_swap = seed_queue.create_and_enqueue(
        project_id="proj_batch",
        job_type=JobType.STAGE2_SWAP,
        target=JobTarget.COLAB,
    )
    j_track = seed_queue.create_and_enqueue(
        project_id="proj_batch",
        job_type=JobType.STAGE1_TRACK,
        target=JobTarget.COLAB,
    )
    syncer.sync_dir_to_s3(local_seed.jobs_dir, "jobs")
    syncer.sync_dir_to_s3(local_seed.project_dir("proj_batch"), "projects/proj_batch")

    # Monkeypatch execute_pipeline_job to record execution order & write a synthetic output per stage
    executed_order: list[tuple[str, str]] = []

    def _fake_exec(
        ws: WorkspaceManager,
        queue: JobQueue,
        job: JobSpec,
        **kwargs: Any,
    ) -> JobSpec:
        executed_order.append((job.job_id, job.job_type.value))
        out_dir = ws.project_dir(job.project_id) / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{job.job_type.value}.done").write_text("ok", encoding="utf-8")
        return queue.complete_job(job, message=f"Finished {job.job_type.value}")

    monkeypatch.setattr("face_pipeline.worker.execute_pipeline_job", _fake_exec)

    term_reasons: list[str] = []
    wd = SpotAndBudgetWatchdog(
        hourly_usd=0.57,
        max_budget_php=200.0,
        idle_terminate_sec=120.0,
        imds_client=_NoSpotIMDS(),  # type: ignore[arg-type]
        instance_id="i-0awsworker",
        on_terminate=lambda r, _iid: term_reasons.append(r),
        enable_os_shutdown=False,
    )

    nvme_ws = tmp_path / "nvme_scratch"
    worker = AWSBatchWorker(
        nvme_ws,
        s3_syncer=syncer,
        session_id="sess_batch",
        target=JobTarget.COLAB,
        device="cpu",
        watchdog=wd,
        auto_terminate_on_drain=True,
    )

    results = worker.run_batch(once=False)
    assert len(results) == 2
    assert all(r.status == JobStatus.COMPLETED for r in results)

    # Prioritized batch-chaining ran STAGE1_TRACK BEFORE STAGE2_SWAP even though STAGE2_SWAP was enqueued first
    assert executed_order == [
        (j_track.job_id, "stage1_track"),
        (j_swap.job_id, "stage2_swap"),
    ]

    # Outputs pushed back to S3
    assert ("fp-seoul-batch", "face-pipeline/projects/proj_batch/outputs/stage1_track.done") in s3_mock.objects
    assert ("fp-seoul-batch", "face-pipeline/projects/proj_batch/outputs/stage2_swap.done") in s3_mock.objects

    # Self-termination hook fired immediately on queue drain
    assert term_reasons == ["queue_drained"]
    assert wd.shutdown_result is not None
    assert wd.shutdown_result.reason == "queue_drained"


# ---------------------------------------------------------------------------
# Smoke Test: AWSBatchWorker --once mode processes exactly 1 job and stops
# ---------------------------------------------------------------------------


def test_aws_batch_worker_once_mode_smoke(tmp_path: Path, monkeypatch: Any) -> None:
    s3_mock = _MockS3()
    syncer = S3WorkspaceSyncer(bucket="fp-seoul-once", s3_client=s3_mock)

    local_seed = WorkspaceManager(tmp_path / "seed")
    q = JobQueue(local_seed)
    q.create_and_enqueue(project_id="proj_once", job_type=JobType.STAGE1_TRACK, target=JobTarget.ANY)
    q.create_and_enqueue(project_id="proj_once", job_type=JobType.RENDER_QA, target=JobTarget.ANY)
    syncer.sync_dir_to_s3(local_seed.jobs_dir, "jobs")

    monkeypatch.setattr(
        "face_pipeline.worker.execute_pipeline_job",
        lambda ws, queue, job, **kw: queue.complete_job(job, message="ok"),
    )

    worker = AWSBatchWorker(
        tmp_path / "nvme_once",
        s3_syncer=syncer,
        session_id="sess_once",
        target=JobTarget.ANY,
        device="cpu",
        auto_terminate_on_drain=False,
    )
    ran = worker.run_batch(once=True)
    assert len(ran) == 1
    assert ran[0].job_type == JobType.STAGE1_TRACK
