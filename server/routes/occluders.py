"""Stage 1 Foreground Occluder management, SAM 2.1 interactive click-to-add & cutout verification endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from face_pipeline.stage1.edits import TrackResolver, load_resolved_frame_range
from face_pipeline.stage1.occluder_tracker import build_occluder_summaries
from face_pipeline.stage1.sam2_matting import SAM2MatteSegmenter
from face_pipeline.stage2.holdout_loader import (
    OccluderHoldoutResolver,
    render_greenscreen_test_frame,
)
from face_pipeline.storage.schemas import OccluderEditEntry, OccluderManualFrame
from face_pipeline.storage.workspace import atomic_write_bytes
from face_pipeline.video.reader import iter_video_frames
from server.routes.tracks import _rebuild_resolved_index
from server.state import AppState, get_state

router = APIRouter(prefix="/api/projects/{project_id}/occluders", tags=["occluders"])

_SEGMENTER_CACHE: dict[str, SAM2MatteSegmenter] = {}


def _get_segmenter(state: AppState) -> SAM2MatteSegmenter:
    key = str(state.ws.models_dir)
    seg = _SEGMENTER_CACHE.get(key)
    if seg is None:
        seg = SAM2MatteSegmenter(
            model_registry=state.registry,
            device="auto",
            auto_download=False,
            enable_sam2=True,
            max_cache_frames=8,
        )
        _SEGMENTER_CACHE[key] = seg
    return seg


class UpdateOccluderRequest(BaseModel):
    holdout_enabled: bool | None = None
    label: str | None = None
    deleted: bool | None = None


class SegmentOccluderRequest(BaseModel):
    frame_idx: int = Field(ge=0)
    occluder_id: str | None = None
    label: str = "Manual Object"
    kind: str = "object"
    positive_points: list[list[float]] = Field(default_factory=list)
    negative_points: list[list[float]] = Field(default_factory=list)
    bbox: list[float] | None = None
    propagate_backward: int = Field(default=0, ge=0, le=60)
    propagate_forward: int = Field(default=0, ge=0, le=60)
    save: bool = True


def _read_video_window(
    video_path,
    start_frame: int,
    end_frame_inclusive: int,
    fps_hint: float,
) -> dict[int, np.ndarray]:
    frames: dict[int, np.ndarray] = {}
    for df in iter_video_frames(
        video_path,
        start_frame=max(0, start_frame),
        end_frame=end_frame_inclusive + 1,
        fps_hint=fps_hint,
    ):
        frames[df.frame_idx] = df.bgr
    return frames


@router.get("")
def list_project_occluders(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        proj = state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    chunk_paths = sorted(state.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    edits = state.ws.load_edits(project_id)
    occ_edits = state.ws.load_occluder_edits(project_id)
    summaries = build_occluder_summaries(
        chunk_paths,
        proj.video.fps,
        edits=edits,
        occluder_edits=occ_edits,
    )
    occluded_frames = sum(s.frame_count for s in summaries if s.holdout_enabled)
    return {
        "occluders": [s.model_dump() for s in summaries],
        "occluded_frame_count": occluded_frames,
        "edits": occ_edits.model_dump(),
    }


@router.patch("/{occluder_id}")
def update_occluder(
    project_id: str,
    occluder_id: str,
    body: UpdateOccluderRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        proj = state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    occ_edits = state.ws.load_occluder_edits(project_id)
    entry = occ_edits.overrides.get(occluder_id) or OccluderEditEntry(occluder_id=occluder_id)
    if body.holdout_enabled is not None:
        entry.holdout_enabled = body.holdout_enabled
    if body.label is not None and body.label.strip():
        entry.label = body.label.strip()
    if body.deleted is not None:
        entry.deleted = body.deleted
    occ_edits.overrides[occluder_id] = entry
    state.ws.save_occluder_edits(project_id, occ_edits)

    chunk_paths = sorted(state.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    edits = state.ws.load_edits(project_id)
    idx_dump = None
    if chunk_paths:
        idx = _rebuild_resolved_index(state, project_id, edits)
        idx_dump = idx.model_dump()
    summaries = build_occluder_summaries(chunk_paths, proj.video.fps, edits=edits, occluder_edits=occ_edits)
    return {
        "occluders": [s.model_dump() for s in summaries],
        "index": idx_dump,
        "edits": occ_edits.model_dump(),
    }


@router.post("/segment")
def segment_manual_occluder(
    project_id: str,
    body: SegmentOccluderRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        proj = state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    if not body.positive_points and not body.bbox:
        raise HTTPException(status_code=400, detail="Provide at least one positive click point or bbox.")

    video_path = state.ws.resolve_project_path(project_id, proj.video.relative_path)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Source video not found.")

    total_f = max(1, proj.video.frame_count)
    anchor_f = max(0, min(total_f - 1, body.frame_idx))
    win_start = max(0, anchor_f - body.propagate_backward)
    win_end = min(total_f - 1, anchor_f + body.propagate_forward)

    frames = _read_video_window(video_path, win_start, win_end, proj.video.fps)
    if anchor_f not in frames:
        raise HTTPException(status_code=404, detail=f"Could not decode frame {anchor_f}.")

    seg = _get_segmenter(state)
    if len(frames) > 1 and (body.propagate_backward > 0 or body.propagate_forward > 0):
        seg_map = seg.propagate_prompts(
            frames,
            anchor_f,
            body.positive_points,
            body.negative_points,
            bbox=body.bbox,
        )
    else:
        seg_map = {
            anchor_f: seg.segment_frame(
                frames[anchor_f],
                body.positive_points,
                body.negative_points,
                bbox=body.bbox,
                cache_key=f"{project_id}_f{anchor_f}",
            )
        }

    occ_id = body.occluder_id or f"occ_manual_{uuid.uuid4().hex[:6]}"
    occ_dir = state.ws.stage1_occluders_dir(project_id) / occ_id
    occ_dir.mkdir(parents=True, exist_ok=True)

    # Resolve any face track IDs overlapping the anchor window
    chunk_paths = sorted(state.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    edits = state.ws.load_edits(project_id)
    resolver = TrackResolver(edits)
    recs_by_f: dict[int, list[int]] = {}
    if chunk_paths:
        for r in load_resolved_frame_range(
            state.ws.stage1_chunks_dir(project_id),
            proj.stage1_config.chunk_frames,
            win_start,
            win_end,
            resolver=resolver,
            drop_ignored=True,
        ):
            recs_by_f[r.frame_idx] = [f.track_id for f in r.faces]

    saved_frames: list[OccluderManualFrame] = []
    anchor_rel = ""
    anchor_mbox: list[int] = [0, 0, 2, 2]
    anchor_score = 0.0

    for fidx, (matte_u8, mbox, sc) in sorted(seg_map.items()):
        if matte_u8.size == 0 or int(np.count_nonzero(matte_u8 > 20)) < 8:
            continue
        rel = f"stage1/occluders/{occ_id}/f{fidx:06d}.png"
        ok, buf = cv2.imencode(".png", matte_u8)
        if not ok:
            continue
        atomic_write_bytes(state.ws.project_dir(project_id) / rel, buf.tobytes())
        saved_frames.append(
            OccluderManualFrame(
                frame_idx=fidx,
                bbox=[float(v) for v in mbox],
                matte_bbox=[int(v) for v in mbox],
                matte_rel_path=rel,
                target_track_ids=recs_by_f.get(fidx, []),
                overlap_ratio=1.0,
                score=round(float(sc), 4),
            )
        )
        if fidx == anchor_f:
            anchor_rel = rel
            anchor_mbox = [int(v) for v in mbox]
            anchor_score = round(float(sc), 4)

    if not saved_frames:
        raise HTTPException(status_code=422, detail="Could not extract a foreground mask from those prompt points.")

    occ_edits = state.ws.load_occluder_edits(project_id)
    if body.save:
        existing = occ_edits.overrides.get(occ_id)
        if existing is None:
            existing = OccluderEditEntry(
                occluder_id=occ_id,
                kind=body.kind or "object",
                label=body.label.strip() or "Manual Object",
                holdout_enabled=True,
                source="manual",
                manual_frames=saved_frames,
            )
        else:
            by_f = {mf.frame_idx: mf for mf in existing.manual_frames}
            for mf in saved_frames:
                by_f[mf.frame_idx] = mf
            existing.manual_frames = [by_f[k] for k in sorted(by_f.keys())]
            existing.deleted = False
            if body.label.strip():
                existing.label = body.label.strip()
            if body.kind:
                existing.kind = body.kind
        occ_edits.overrides[occ_id] = existing
        state.ws.save_occluder_edits(project_id, occ_edits)
        if chunk_paths:
            _rebuild_resolved_index(state, project_id, edits)

    summaries = build_occluder_summaries(chunk_paths, proj.video.fps, edits=edits, occluder_edits=occ_edits)
    return {
        "occluder_id": occ_id,
        "frame_idx": anchor_f,
        "matte_rel_path": anchor_rel or saved_frames[0].matte_rel_path,
        "matte_bbox": anchor_mbox,
        "score": anchor_score,
        "frames_segmented": len(saved_frames),
        "saved": body.save,
        "occluders": [s.model_dump() for s in summaries],
    }


@router.get("/cutout-test")
def get_occluder_cutout_test(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
    frame_idx: Annotated[int, Query(ge=0)] = 0,
) -> Response:
    """Return a side-by-side PNG verifying foreground cutout isolation & greenscreen clean-plate zone."""
    try:
        proj = state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    video_path = state.ws.resolve_project_path(project_id, proj.video.relative_path)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Source video not found.")

    clamped_f = max(0, min(max(0, proj.video.frame_count - 1), frame_idx))
    frames = _read_video_window(video_path, clamped_f, clamped_f, proj.video.fps)
    if clamped_f not in frames:
        raise HTTPException(status_code=404, detail=f"Could not decode frame {clamped_f}.")
    frame_bgr = frames[clamped_f]

    edits = state.ws.load_edits(project_id)
    occ_edits = state.ws.load_occluder_edits(project_id)
    recs = load_resolved_frame_range(
        state.ws.stage1_chunks_dir(project_id),
        proj.stage1_config.chunk_frames,
        clamped_f,
        clamped_f,
        resolver=TrackResolver(edits),
        drop_ignored=False,
        occluder_edits=occ_edits,
    )
    recs_map = {r.frame_idx: r for r in recs}
    holdout = OccluderHoldoutResolver(state.ws.project_dir(project_id), recs_map, occ_edits)
    occ_alpha = holdout.load_frame_alpha(clamped_f, frame_bgr.shape[:2])

    preview_bgr = render_greenscreen_test_frame(frame_bgr, occ_alpha)
    ok, buf = cv2.imencode(".png", preview_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode cutout preview PNG.")
    return Response(
        content=buf.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )
