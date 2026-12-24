"""Project CRUD, video ingestion (path or upload), and multi-reference photo set endpoints."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from face_pipeline.config import Stage1Config, Stage2Config
from face_pipeline.stage2.reference_fusion import (
    IMAGE_EXTENSIONS,
    analyze_reference_set,
)
from face_pipeline.storage.schemas import (
    ProjectManifest,
    ReferencePhotoReport,
    ReferenceSetMeta,
    TrackSwapAssignment,
)
from face_pipeline.video import probe_video
from server.state import AppState, get_state

router = APIRouter(prefix="/api/projects", tags=["projects"])


class CreateProjectFromPathRequest(BaseModel):
    video_path: str = Field(min_length=1, description="Absolute path to local or Google Drive video file.")
    name: str | None = None
    copy_into_workspace: bool = Field(
        default=True,
        description="Copy source video into `<workspace>/projects/<id>/source/` so Colab Pro can access it.",
    )


class UpdateProjectRequest(BaseModel):
    name: str | None = None
    notes: str | None = None
    stage1_config: Stage1Config | None = None
    stage2_config: Stage2Config | None = None
    swap_assignments: list[TrackSwapAssignment] | None = None


def _sanitize_filename(name: str, fallback: str) -> str:
    clean = Path(name).name.strip()
    if not clean or clean in {".", ".."}:
        return fallback
    return clean.replace(" ", "_")


def _load_project_or_404(state: AppState, project_id: str) -> ProjectManifest:
    try:
        return state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc


def _active_job_types_by_project(state: AppState) -> dict[str, set[str]]:
    by_proj: dict[str, set[str]] = {}
    for j in state.queue.list_jobs():
        if j.status.value in {"pending", "running"}:
            by_proj.setdefault(j.project_id, set()).add(j.job_type.value)
    return by_proj


@router.get("")
def list_projects(state: Annotated[AppState, Depends(get_state)]) -> dict:
    state.sync_s3_queue_and_runs_throttled()
    active_by_proj = _active_job_types_by_project(state)
    projects = [
        state.ws.reconcile_project_manifest(
            p, active_job_types=active_by_proj.get(p.project_id, set())
        )
        for p in state.ws.list_projects()
    ]
    return {"projects": [p.model_dump() for p in projects]}


@router.post("/from-path", status_code=201)
def create_project_from_path(
    body: CreateProjectFromPathRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    src = Path(body.video_path).expanduser().resolve()
    if not src.is_file():
        raise HTTPException(status_code=404, detail=f"Video file not found: {src}")

    safe_name = _sanitize_filename(src.name, "input.mp4")
    try:
        meta = probe_video(src, relative_path=f"source/{safe_name}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not probe video '{src.name}': {exc}") from exc

    proj = state.ws.create_project(name=(body.name or src.stem).strip() or src.stem, video_meta=meta)
    dest = state.ws.source_dir(proj.project_id) / safe_name
    if body.copy_into_workspace:
        shutil.copy2(src, dest)
    else:
        # Store relative or direct copy if outside project dir (symlink fallback to copy on Windows)
        try:
            dest.symlink_to(src)
        except OSError:
            shutil.copy2(src, dest)

    return proj.model_dump()


@router.post("/upload", status_code=201)
def create_project_upload(
    file: Annotated[UploadFile, File(...)],
    state: Annotated[AppState, Depends(get_state)],
    name: Annotated[str | None, Form()] = None,
) -> dict:
    safe_name = _sanitize_filename(file.filename or "upload.mp4", "upload.mp4")
    pid = f"proj_{uuid.uuid4().hex[:10]}"
    src_dir = state.ws.source_dir(pid)
    src_dir.mkdir(parents=True, exist_ok=True)
    dest = src_dir / safe_name

    try:
        with open(dest, "wb") as out_fh:
            shutil.copyfileobj(file.file, out_fh)
        meta = probe_video(dest, relative_path=f"source/{safe_name}")
    except Exception as exc:
        shutil.rmtree(state.ws.project_dir(pid), ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Invalid video upload '{safe_name}': {exc}") from exc

    proj_name = (name or Path(safe_name).stem).strip() or Path(safe_name).stem
    proj = state.ws.create_project(name=proj_name, video_meta=meta, project_id=pid)
    return proj.model_dump()


@router.get("/{project_id}")
def get_project(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    state.sync_s3_queue_and_runs_throttled()
    proj = _load_project_or_404(state, project_id)
    active_types = _active_job_types_by_project(state).get(project_id, set())
    proj = state.ws.reconcile_project_manifest(proj, active_job_types=active_types)
    idx = state.ws.load_tracks_index(project_id)
    refs = state.ws.list_reference_sets(project_id)
    edits = state.ws.load_edits(project_id)
    return {
        "project": proj.model_dump(),
        "has_tracks": idx is not None,
        "track_count": len(idx.tracks) if idx else 0,
        "edit_count": len(edits.operations),
        "reference_sets": [r.model_dump() for r in refs],
    }


@router.patch("/{project_id}")
def update_project(
    project_id: str,
    body: UpdateProjectRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    proj = _load_project_or_404(state, project_id)
    if body.name is not None:
        proj.name = body.name.strip() or proj.name
    if body.notes is not None:
        proj.notes = body.notes
    if body.stage1_config is not None:
        proj.stage1_config = body.stage1_config
    if body.stage2_config is not None:
        proj.stage2_config = body.stage2_config
    if body.swap_assignments is not None:
        proj.swap_assignments = body.swap_assignments
    state.ws.save_project(proj)
    return proj.model_dump()


@router.delete("/{project_id}")
def delete_project(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    state.ws.delete_project(project_id)
    return {"deleted": True, "project_id": project_id}


# --- Multi-Reference Photo Sets ---


@router.get("/{project_id}/references")
def list_reference_sets(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    refs = state.ws.list_reference_sets(project_id)
    return {"reference_sets": [r.model_dump() for r in refs]}


@router.post("/{project_id}/references", status_code=201)
def create_reference_set(
    project_id: str,
    name: Annotated[str, Form(...)],
    files: Annotated[list[UploadFile], File(...)],
    state: Annotated[AppState, Depends(get_state)],
    analyze: Annotated[bool, Form()] = True,
) -> dict:
    _load_project_or_404(state, project_id)
    if not files:
        raise HTTPException(status_code=400, detail="At least one reference photo is required.")

    ref_set_id = f"ref_{uuid.uuid4().hex[:8]}"
    rdir = state.ws.ref_set_dir(project_id, ref_set_id)
    rdir.mkdir(parents=True, exist_ok=True)

    saved_files: list[Path] = []
    for idx, up in enumerate(files):
        raw_name = _sanitize_filename(up.filename or f"photo_{idx}.jpg", f"photo_{idx}.jpg")
        ext = Path(raw_name).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        dest = rdir / f"{idx:02d}_{raw_name}"
        with open(dest, "wb") as out_fh:
            shutil.copyfileobj(up.file, out_fh)
        saved_files.append(dest)

    if not saved_files:
        shutil.rmtree(rdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="No valid image files uploaded (.jpg, .png, .webp, .bmp).")

    proj_root = state.ws.project_dir(project_id)
    if analyze:
        try:
            detector = state.get_detector()
            meta = analyze_reference_set(
                ref_set_dir=rdir,
                ref_set_id=ref_set_id,
                name=name.strip() or ref_set_id,
                detector=detector,
                project_root=proj_root,
            )
            state.ws.save_reference_set(project_id, meta)
            return meta.model_dump()
        except Exception as exc:  # noqa: BLE001 — Save unanalyzed metadata gracefully if detector unavailable
            fallback_reason = f"Pending analysis ({exc})"
    else:
        fallback_reason = "Pending analysis"

    photos = [
        ReferencePhotoReport(
            filename=p.name,
            relative_path=p.relative_to(proj_root).as_posix(),
            detected=False,
            accepted=False,
            reason=fallback_reason,
        )
        for p in saved_files
    ]
    meta = ReferenceSetMeta(
        ref_set_id=ref_set_id,
        name=name.strip() or ref_set_id,
        photo_count=len(photos),
        accepted_count=0,
        photos=photos,
        centroid_embedding=None,
    )
    state.ws.save_reference_set(project_id, meta)
    return meta.model_dump()


@router.post("/{project_id}/references/{ref_set_id}/analyze")
def reanalyze_reference_set(
    project_id: str,
    ref_set_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    try:
        existing = state.ws.load_reference_set(project_id, ref_set_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Reference set not found: {ref_set_id}") from exc

    rdir = state.ws.ref_set_dir(project_id, ref_set_id)
    detector = state.get_detector()
    meta = analyze_reference_set(
        ref_set_dir=rdir,
        ref_set_id=ref_set_id,
        name=existing.name,
        detector=detector,
        project_root=state.ws.project_dir(project_id),
    )
    state.ws.save_reference_set(project_id, meta)
    return meta.model_dump()


@router.delete("/{project_id}/references/{ref_set_id}")
def delete_reference_set(
    project_id: str,
    ref_set_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    rdir = state.ws.ref_set_dir(project_id, ref_set_id)
    if not rdir.is_dir():
        raise HTTPException(status_code=404, detail=f"Reference set not found: {ref_set_id}")
    shutil.rmtree(rdir)
    return {"deleted": True, "ref_set_id": ref_set_id}
