"""Job queue publishing (Local CPU or Colab Pro GPU), cancellation, and live SSE progress streaming."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from face_pipeline.config import FacesetExportConfig, Stage1Config, Stage2Config
from face_pipeline.storage.schemas import JobTarget, JobType, TrackSwapAssignment
from server.state import AppState, get_state

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


class EnqueueJobRequest(BaseModel):
    project_id: str
    job_type: JobType
    target: JobTarget = JobTarget.COLAB
    stage1_config: Stage1Config | None = None
    stage2_config: Stage2Config | None = None
    faceset_config: FacesetExportConfig | None = None
    swap_assignments: list[TrackSwapAssignment] = Field(default_factory=list)
    auto_run_local: bool = Field(
        default=True,
        description="When target='local', automatically drain pending local jobs in a background thread.",
    )


@router.get("")
def list_jobs(
    state: Annotated[AppState, Depends(get_state)],
    project_id: Annotated[str | None, Query()] = None,
) -> dict:
    jobs = state.queue.list_jobs(project_id=project_id)
    return {"jobs": [j.model_dump() for j in jobs]}


@router.get("/events/stream")
async def stream_job_events(
    state: Annotated[AppState, Depends(get_state)],
    project_id: Annotated[str | None, Query()] = None,
    interval_sec: Annotated[float, Query(ge=0.2, le=10.0)] = 1.0,
    max_events: Annotated[int | None, Query(ge=1, le=500)] = None,
) -> StreamingResponse:
    """Server-Sent Events stream pushing live job progress and worker online statuses."""

    async def event_generator() -> AsyncIterator[str]:
        sent = 0
        while True:
            jobs = state.queue.list_jobs(project_id=project_id)
            workers = state.queue.list_workers(online_threshold_sec=60)
            payload = {
                "jobs": [j.model_dump() for j in jobs],
                "workers": workers,
                "colab_online": any(w["online"] and w["target"] == "colab" for w in workers),
                "local_online": any(w["online"] and w["target"] == "local" for w in workers),
            }
            yield f"data: {json.dumps(payload)}\n\n"
            sent += 1
            if max_events is not None and sent >= max_events:
                break
            await asyncio.sleep(interval_sec)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{job_id}")
def get_job(
    job_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    job = state.queue.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.model_dump()


@router.post("", status_code=201)
def enqueue_job(
    body: EnqueueJobRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        proj = state.ws.load_project(body.project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {body.project_id}") from exc

    if body.job_type == JobType.STAGE1_TRACK:
        proj.stage1_status = "queued"
        if body.stage1_config is not None:
            proj.stage1_config = body.stage1_config
        state.ws.save_project(proj)
    elif body.job_type == JobType.STAGE2_SWAP:
        proj.stage2_status = "queued"
        if body.stage2_config is not None:
            proj.stage2_config = body.stage2_config
        if body.swap_assignments:
            proj.swap_assignments = body.swap_assignments
        state.ws.save_project(proj)

    job = state.queue.create_and_enqueue(
        project_id=body.project_id,
        job_type=body.job_type,
        target=body.target,
        stage1_config=body.stage1_config or proj.stage1_config,
        stage2_config=body.stage2_config or proj.stage2_config,
        faceset_config=body.faceset_config,
        swap_assignments=body.swap_assignments or proj.swap_assignments,
    )

    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()

    return job.model_dump()


@router.post("/{job_id}/cancel")
def cancel_job(
    job_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    cancelled = state.queue.cancel_job(job_id)
    if cancelled is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return cancelled.model_dump()
