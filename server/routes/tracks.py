"""Track summary, windowed live-canvas detections, and non-destructive TrackEditOp endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from face_pipeline.stage1.edits import (
    TrackResolver,
    build_tracks_index_from_chunks,
    load_resolved_frame_range,
)
from face_pipeline.stage1.observations import build_observations_report_from_chunks
from face_pipeline.storage.schemas import (
    ProjectObservationsReport,
    TrackEditFile,
    TrackEditOp,
    TracksIndex,
)
from server.state import AppState, get_state

router = APIRouter(prefix="/api/projects/{project_id}/tracks", tags=["tracks"])


class AppendEditRequest(BaseModel):
    op: Literal["merge", "ignore", "rename", "split", "reassign_range"]
    source_track_ids: list[int] | None = None
    target_track_id: int | None = None
    track_id: int | None = None
    ignored: bool | None = None
    label: str | None = None
    at_frame: int | None = None
    new_track_id: int | None = None
    source_track_id: int | None = None
    start_frame: int | None = None
    end_frame: int | None = None


class ReplaceEditsRequest(BaseModel):
    operations: list[TrackEditOp]


def _rebuild_resolved_index(state: AppState, project_id: str, edits: TrackEditFile) -> TracksIndex:
    proj = state.ws.load_project(project_id)
    chunk_paths = sorted(state.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    if not chunk_paths:
        raise HTTPException(status_code=404, detail="Stage 1 tracking data not found for this project.")

    thumbs_dir = state.ws.stage1_thumbnails_dir(project_id)
    existing_thumbs: dict[int, str] = {}
    if thumbs_dir.is_dir():
        for tf in thumbs_dir.glob("track_*_best.jpg"):
            try:
                tid = int(tf.stem.split("_")[1])
                existing_thumbs[tid] = f"stage1/thumbnails/{tf.name}"
            except (IndexError, ValueError):
                continue

    occ_edits = state.ws.load_occluder_edits(project_id)
    idx = build_tracks_index_from_chunks(
        project_id=project_id,
        chunk_paths=chunk_paths,
        total_frames=proj.video.frame_count,
        fps=proj.video.fps,
        chunk_frames=proj.stage1_config.chunk_frames,
        expected_primary_faces=proj.stage1_config.expected_primary_faces,
        low_confidence_thresh=proj.stage1_config.low_confidence_thresh,
        edits=edits,
        existing_thumbnails=existing_thumbs,
        occluder_edits=occ_edits,
    )
    state.ws.save_tracks_index(idx)
    obs = build_observations_report_from_chunks(
        project_id=project_id,
        chunk_paths=chunk_paths,
        tracks_index=idx,
        edits=edits,
    )
    state.ws.save_observations_report(obs)
    return idx


def _load_or_build_observations(state: AppState, project_id: str) -> ProjectObservationsReport | None:
    chunk_paths = sorted(state.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    if not chunk_paths:
        return None
    edits = state.ws.load_edits(project_id)
    idx = state.ws.load_tracks_index(project_id)
    if idx is None:
        idx = _rebuild_resolved_index(state, project_id, edits)
        return state.ws.load_observations_report(project_id)
    obs = build_observations_report_from_chunks(
        project_id=project_id,
        chunk_paths=chunk_paths,
        tracks_index=idx,
        edits=edits,
    )
    state.ws.save_observations_report(obs)
    return obs


@router.get("")
def get_tracks_index(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    edits = state.ws.load_edits(project_id)
    chunk_paths = sorted(state.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    if not chunk_paths:
        return {"index": None, "edits": edits.model_dump()}

    idx = _rebuild_resolved_index(state, project_id, edits)
    return {"index": idx.model_dump(), "edits": edits.model_dump()}


@router.get("/observations")
def get_project_observations(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    obs = _load_or_build_observations(state, project_id)
    return {"observations": obs.model_dump() if obs is not None else None}


@router.get("/frames")
def get_frame_detections_window(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
    start_frame: Annotated[int, Query(ge=0)] = 0,
    end_frame: Annotated[int, Query(ge=0)] = 300,
    drop_ignored: Annotated[bool, Query()] = False,
) -> dict:
    try:
        proj = state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    # Cap single request span to 3000 frames to keep browser overlay fetches crisp
    clamped_end = min(end_frame, start_frame + 3000)
    edits = state.ws.load_edits(project_id)
    occ_edits = state.ws.load_occluder_edits(project_id)
    resolver = TrackResolver(edits)
    records = load_resolved_frame_range(
        chunks_dir=state.ws.stage1_chunks_dir(project_id),
        chunk_frames=proj.stage1_config.chunk_frames,
        start_frame=start_frame,
        end_frame=clamped_end,
        resolver=resolver,
        drop_ignored=drop_ignored,
        occluder_edits=occ_edits,
    )
    return {
        "start_frame": start_frame,
        "end_frame": clamped_end,
        "labels": resolver.labels,
        "ignored_tracks": sorted(resolver.ignored_tracks),
        "frames": [r.model_dump() for r in records],
    }


@router.post("/edits")
def append_track_edit(
    project_id: str,
    body: AppendEditRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    edits = state.ws.load_edits(project_id)
    op = TrackEditOp(id=f"op_{uuid.uuid4().hex[:8]}", **body.model_dump())
    edits.operations.append(op)
    state.ws.save_edits(project_id, edits)
    idx = _rebuild_resolved_index(state, project_id, edits)
    return {"operation": op.model_dump(), "edits": edits.model_dump(), "index": idx.model_dump()}


@router.put("/edits")
def replace_track_edits(
    project_id: str,
    body: ReplaceEditsRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    edits = TrackEditFile(operations=body.operations)
    state.ws.save_edits(project_id, edits)
    idx = _rebuild_resolved_index(state, project_id, edits)
    return {"edits": edits.model_dump(), "index": idx.model_dump()}


@router.post("/edits/undo")
def undo_last_track_edit(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    edits = state.ws.load_edits(project_id)
    removed = edits.operations.pop() if edits.operations else None
    state.ws.save_edits(project_id, edits)
    idx = _rebuild_resolved_index(state, project_id, edits)
    return {
        "removed": removed.model_dump() if removed else None,
        "edits": edits.model_dump(),
        "index": idx.model_dump(),
    }
