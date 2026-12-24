"""Workspace management, model cache inspection/downloads, and worker heartbeat status endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field

from face_pipeline.models.registry import DFL_PRETRAINED_SPECS, MODEL_SPECS
from face_pipeline.stage2 import swapper_registry
from server.state import AppState, get_state

router = APIRouter(prefix="/api/workspace", tags=["workspace"])


class SwitchWorkspaceRequest(BaseModel):
    root: str = Field(min_length=1, description="Local folder or Google Drive for Desktop path.")


def _workspace_payload(state: AppState) -> dict:
    workers = state.queue.list_workers(online_threshold_sec=60)
    aws_online = any(w["online"] and w["target"] in {"aws", "colab"} for w in workers) or (
        state.aws_session.status in {"booting", "running"}
    )
    local_online = any(w["online"] and w["target"] == "local" for w in workers)
    return {
        "root": str(state.ws.root),
        "models_dir": str(state.ws.models_dir),
        "aws_online": aws_online,
        "colab_online": aws_online,
        "local_online": local_online,
        "aws_session": state.aws_session.model_dump(),
        "workers": workers,
        "models": state.registry.status(),
        "dfl_pretrained": state.registry.list_dfl_pretrained(),
        "downloads": state.download_status,
        "swapper_backends": swapper_registry.list_backends(),
    }


@router.get("")
def get_workspace(state: Annotated[AppState, Depends(get_state)]) -> dict:
    return _workspace_payload(state)


@router.put("")
def switch_workspace(
    body: SwitchWorkspaceRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    raw = body.root.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Workspace path cannot be empty.")
    try:
        candidate = Path(raw).expanduser()
        if candidate.exists() and not candidate.is_dir():
            raise HTTPException(status_code=400, detail=f"Path is not a directory: {candidate}")
        state.set_workspace(candidate)
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Cannot initialize workspace at '{raw}': {exc}") from exc
    return _workspace_payload(state)


@router.get("/workers")
def list_workers(state: Annotated[AppState, Depends(get_state)]) -> dict:
    workers = state.queue.list_workers(online_threshold_sec=60)
    aws_online = any(w["online"] and w["target"] in {"aws", "colab"} for w in workers) or (
        state.aws_session.status in {"booting", "running"}
    )
    return {
        "workers": workers,
        "aws_online": aws_online,
        "colab_online": aws_online,
        "local_online": any(w["online"] and w["target"] == "local" for w in workers),
    }


@router.get("/models")
def list_models(state: Annotated[AppState, Depends(get_state)]) -> dict:
    return {
        "models_dir": str(state.ws.models_dir),
        "models": state.registry.status(),
        "downloads": state.download_status,
    }


def _run_model_download(state: AppState, key: str) -> None:
    state.download_status[key] = {"status": "downloading", "downloaded": 0, "total": 0, "error": None}

    def on_progress(downloaded: int, total: int) -> None:
        state.download_status[key] = {
            "status": "downloading",
            "downloaded": downloaded,
            "total": total,
            "error": None,
        }

    try:
        path = state.registry.ensure_model(key, auto_download=True, progress_cb=on_progress)
        state.download_status[key] = {
            "status": "completed",
            "path": str(path),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — Background task error reporting
        state.download_status[key] = {
            "status": "failed",
            "error": str(exc),
        }


@router.post("/models/{key}/download")
def trigger_model_download(
    key: str,
    background_tasks: BackgroundTasks,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    if key not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown downloadable model key: {key}")
    existing = state.download_status.get(key)
    if existing and existing.get("status") == "downloading":
        return {"key": key, "status": "downloading"}
    background_tasks.add_task(_run_model_download, state, key)
    return {"key": key, "status": "queued"}


@router.get("/dfl-pretrained")
def list_dfl_pretrained(state: Annotated[AppState, Depends(get_state)]) -> dict:
    return {
        "dfl_pretrained_dir": str(state.registry.dfl_pretrained_dir),
        "models": state.registry.list_dfl_pretrained(),
        "downloads": state.download_status,
    }


def _run_dfl_pretrained_download(state: AppState, key: str) -> None:
    status_key = f"dfl:{key}"
    state.download_status[status_key] = {"status": "downloading", "downloaded": 0, "total": 0, "error": None}

    def on_progress(downloaded: int, total: int) -> None:
        state.download_status[status_key] = {
            "status": "downloading",
            "downloaded": downloaded,
            "total": total,
            "error": None,
        }

    try:
        path = state.registry.ensure_dfl_pretrained(key, auto_download=True, progress_cb=on_progress)
        state.download_status[status_key] = {
            "status": "completed",
            "path": str(path),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — Background task error reporting
        state.download_status[status_key] = {
            "status": "failed",
            "error": str(exc),
        }


@router.post("/dfl-pretrained/{key}/download")
def trigger_dfl_pretrained_download(
    key: str,
    background_tasks: BackgroundTasks,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    if key not in DFL_PRETRAINED_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown pretrained DFL model key: {key}")
    status_key = f"dfl:{key}"
    existing = state.download_status.get(status_key)
    if existing and existing.get("status") == "downloading":
        return {"key": key, "status": "downloading"}
    background_tasks.add_task(_run_dfl_pretrained_download, state, key)
    return {"key": key, "status": "queued"}
