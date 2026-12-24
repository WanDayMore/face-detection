"""V4 AWS EC2 Control Plane routes: config, pre-flight quotes, Spot launch, telemetry, logs & kill switch."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from face_pipeline.cloud.aws_config import APAC_REGIONS, GPU_INSTANCE_SPECS
from face_pipeline.config import AWSConfig
from server.state import AppState, get_state

router = APIRouter(prefix="/api/aws", tags=["aws"])


class AWSLaunchRequest(BaseModel):
    project_id: str | None = None
    source_dataset_id: str | None = None
    dry_run: bool = False


@router.get("/config")
def get_aws_config(state: Annotated[AppState, Depends(get_state)]) -> dict:
    return {
        "config": state.aws_config.model_dump(),
        "regions": {k: vars(v) for k, v in APAC_REGIONS.items()},
        "instance_specs": {k: vars(v) for k, v in GPU_INSTANCE_SPECS.items()},
    }


@router.put("/config")
def update_aws_config(
    body: AWSConfig,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    if body.max_session_budget_php <= 0:
        raise HTTPException(status_code=400, detail="max_session_budget_php must be positive.")
    saved = state.save_aws_config(body)
    return {"config": saved.model_dump()}


@router.get("/preflight")
def aws_preflight(state: Annotated[AppState, Depends(get_state)]) -> dict:
    try:
        report = state.run_aws_preflight()
        return report.model_dump()
    except (ClientError, BotoCoreError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=f"AWS pre-flight failed: {exc}") from exc


@router.post("/launch")
def launch_aws_session(
    body: AWSLaunchRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        session = state.prestage_and_launch_aws(
            project_id=body.project_id,
            source_dataset_id=body.source_dataset_id,
            dry_run=body.dry_run,
        )
        return session.model_dump()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ClientError, BotoCoreError) as exc:
        raise HTTPException(status_code=502, detail=f"AWS API error: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Pre-stage / EC2 launch failed: {exc}") from exc


@router.get("/status")
def get_aws_status(state: Annotated[AppState, Depends(get_state)]) -> dict:
    try:
        session = state.get_aws_status()
        return session.model_dump()
    except (ClientError, BotoCoreError) as exc:
        raise HTTPException(status_code=502, detail=f"AWS status query failed: {exc}") from exc


@router.get("/logs/stream")
def stream_aws_logs(
    state: Annotated[AppState, Depends(get_state)],
    tail: Annotated[int, Query(ge=1, le=500)] = 50,
    once: Annotated[bool, Query()] = False,
) -> StreamingResponse:
    """Proxy live SSE `driver.log` lines from the ephemeral EC2 worker over WireGuard Tailscale."""
    ts_client = state.get_tailscale_client()
    if ts_client is None:
        raise HTTPException(status_code=409, detail="No active AWS EC2 session is running.")

    def _gen() -> Iterator[str]:
        try:
            for line in ts_client.iter_log_lines(tail=tail, once=once):
                yield f"data: {json.dumps({'line': line})}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/cancel-and-terminate")
def cancel_and_terminate_aws(state: Annotated[AppState, Depends(get_state)]) -> dict:
    try:
        return state.cancel_and_terminate_aws(reason="user_cancel")
    except (ClientError, BotoCoreError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=f"AWS terminate failed: {exc}") from exc


@router.post("/cleanup-orphans")
def cleanup_aws_orphans(state: Annotated[AppState, Depends(get_state)]) -> dict:
    try:
        terminated = state.cleanup_aws_orphans()
        return {"terminated_instance_ids": terminated, "count": len(terminated)}
    except (ClientError, BotoCoreError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=f"AWS orphan cleanup failed: {exc}") from exc
