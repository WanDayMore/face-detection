"""FastAPI routes for the V4.4 Shared Model Library & cross-project `.dfm` / SAEHD discovery."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from face_pipeline.storage.schemas import LibraryModelEntry
from server.state import AppState, get_state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/model-library", tags=["model-library"])


class SaveFromRunRequest(BaseModel):
    project_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=120)
    notes: str = ""


def _list_s3_rel_keys_safe(state: AppState) -> set[str]:
    """Return workspace-relative S3 keys for `projects/` and `models_cache/dfm_library/` without failing offline."""
    if not state.aws_config.enabled or not state.aws_config.s3_bucket.strip():
        return set()
    try:
        syncer = state.get_s3_syncer()
        prefix = syncer.prefix.strip("/")
        strip_len = len(prefix) + 1 if prefix else 0
        out: set[str] = set()
        for sub in ("projects", "models_cache/dfm_library"):
            for full_key in syncer.list_remote_objects(sub):
                rel = full_key[strip_len:] if strip_len and full_key.startswith(f"{prefix}/") else full_key
                out.add(rel.lstrip("/"))
        return out
    except Exception as exc:  # noqa: BLE001 — Offline / unauthenticated local mode must stay responsive
        logger.debug("S3 model library discovery skipped: %s", exc)
        return set()


def _probe_dfm_resolution(dfm_path: Path) -> int | None:
    """Best-effort inspection of `.dfm` ONNX input resolution (`192`/`224`/`256`/`320`/`384`)."""
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]

        sess = ort.InferenceSession(str(dfm_path), providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        if not inputs:
            return None
        shape = list(inputs[0].shape)
        if len(shape) == 4:
            # Support both NHWC [B, H, W, 3] and NCHW [B, 3, H, W]
            dims = [d for d in shape[1:] if isinstance(d, int) and d >= 64]
            if dims:
                return int(dims[0])
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not probe resolution from %s: %s", dfm_path, exc)
    return None


@router.get("")
def list_model_library(
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """List Shared Model Library entries and auto-discovered trained runs across all projects."""
    s3_keys = _list_s3_rel_keys_safe(state)
    entries = state.ws.discover_reusable_models(s3_rel_keys=s3_keys)
    return {"models": [e.model_dump() for e in entries]}


@router.post("/upload-dfm", status_code=201)
def upload_dfm_to_library(
    state: Annotated[AppState, Depends(get_state)],
    file: Annotated[UploadFile, File(...)],
    name: Annotated[str, Form(...)],
    notes: Annotated[str, Form()] = "",
) -> dict:
    """Upload an external `.dfm` ONNX file into the Shared Model Library (inference-only for Step 3 Merge)."""
    raw_name = (file.filename or "model.dfm").strip()
    if not raw_name.lower().endswith(".dfm"):
        raise HTTPException(status_code=400, detail="Only DeepFaceLive `.dfm` model files are supported.")
    clean_name = name.strip() or Path(raw_name).stem
    model_id = f"lib_{uuid.uuid4().hex[:10]}"
    mdir = state.ws.library_model_dir(model_id)
    mdir.mkdir(parents=True, exist_ok=True)
    dfm_dest = mdir / "model.dfm"
    try:
        with open(dfm_dest, "wb") as out_fh:
            shutil.copyfileobj(file.file, out_fh)
        if dfm_dest.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded `.dfm` file is empty.")
    except HTTPException:
        shutil.rmtree(mdir, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(mdir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded `.dfm`: {exc}") from exc

    resolution = _probe_dfm_resolution(dfm_dest)
    entry = LibraryModelEntry(
        model_id=model_id,
        name=clean_name,
        notes=notes.strip() or f"Uploaded external .dfm ({raw_name})",
        source_kind="library_uploaded",
        dfm_workspace_rel_path=f"models_cache/dfm_library/{model_id}/model.dfm",
        has_dfm=True,
        can_finetune=False,
        has_inherited_src_aligned=False,
        resolution=resolution,
        archi="dfm",
        face_type="wf",
        steps_trained=0,
    )
    state.ws.save_library_model(entry)
    return entry.model_dump()


@router.post("/save-from-run", status_code=201)
def save_run_to_library(
    body: SaveFromRunRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Promote a project's training run into the Shared Model Library (copies lightweight `.dfm` + preview only)."""
    try:
        proj = state.ws.load_project(body.project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {body.project_id}") from exc
    try:
        run = state.ws.load_training_run(body.project_id, body.run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Training run not found: {body.run_id}") from exc

    s3_keys = _list_s3_rel_keys_safe(state)
    has_dfm, can_ft, has_src = state.ws.inspect_run_transfer_assets(
        body.project_id,
        body.run_id,
        s3_rel_keys=s3_keys,
    )
    if not has_dfm and not can_ft:
        raise HTTPException(
            status_code=400,
            detail="Training run has neither an exported `model.dfm` nor a saved SAEHD checkpoint yet.",
        )

    model_id = f"lib_{uuid.uuid4().hex[:10]}"
    mdir = state.ws.library_model_dir(model_id)
    mdir.mkdir(parents=True, exist_ok=True)

    run_dir = state.ws.training_run_dir(body.project_id, body.run_id)
    dfm_ws_rel: str | None = None
    src_dfm = run_dir / "model.dfm"
    if not src_dfm.is_file() and has_dfm and state.aws_config.enabled and state.aws_config.s3_bucket.strip():
        try:
            syncer = state.get_s3_syncer()
            syncer.sync_workspace_file_from_s3(
                state.ws,
                f"projects/{body.project_id}/training_runs/{body.run_id}/model.dfm",
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not fetch model.dfm from S3 during library save: %s", exc)

    if src_dfm.is_file():
        shutil.copy2(src_dfm, mdir / "model.dfm")
        dfm_ws_rel = f"models_cache/dfm_library/{model_id}/model.dfm"
    elif has_dfm:
        dfm_ws_rel = f"projects/{body.project_id}/training_runs/{body.run_id}/model.dfm"

    preview_ws_rel: str | None = None
    if run.latest_preview_rel_path:
        src_prev = state.ws.project_dir(body.project_id) / run.latest_preview_rel_path
        if src_prev.is_file():
            shutil.copy2(src_prev, mdir / "preview.png")
            preview_ws_rel = f"models_cache/dfm_library/{model_id}/preview.png"

    entry = LibraryModelEntry(
        model_id=model_id,
        name=body.name.strip(),
        notes=body.notes.strip() or f"Saved from {proj.name} ({run.run_id}, {run.current_step:,} steps)",
        source_kind="library_saved",
        dfm_workspace_rel_path=dfm_ws_rel,
        has_dfm=has_dfm,
        can_finetune=can_ft,
        has_inherited_src_aligned=has_src,
        base_project_id=proj.project_id,
        base_project_name=proj.name,
        base_run_id=run.run_id,
        resolution=run.config.resolution,
        archi=run.config.archi,
        face_type=run.config.face_type,
        steps_trained=run.current_step,
        preview_workspace_rel_path=preview_ws_rel,
    )
    state.ws.save_library_model(entry)
    return entry.model_dump()


@router.delete("/{model_id}")
def delete_library_model(
    model_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Delete a saved or uploaded Shared Model Library entry (never deletes source project runs)."""
    if model_id.startswith("run:"):
        raise HTTPException(
            status_code=400,
            detail="Auto-discovered project runs cannot be deleted from the library endpoint.",
        )
    try:
        deleted = state.ws.delete_library_model(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Library model not found: {model_id}")
    return {"deleted": True, "model_id": model_id}


@router.get("/{model_id}/preview")
def get_library_model_preview(
    model_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> FileResponse:
    """Serve preview PNG for a Shared Model Library entry."""
    try:
        entry = state.ws.load_library_model(model_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=f"Library model not found: {model_id}") from exc
    if not entry.preview_workspace_rel_path:
        raise HTTPException(status_code=404, detail="No preview image available for this model.")
    try:
        prev_path = state.ws.resolve_workspace_path(entry.preview_workspace_rel_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not prev_path.is_file():
        raise HTTPException(status_code=404, detail="Preview image file missing on disk.")
    return FileResponse(prev_path, media_type="image/png")
