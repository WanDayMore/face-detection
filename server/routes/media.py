"""HTTP 206 Byte-Range video streaming and project asset serving (thumbnails, reference photos)."""

from __future__ import annotations

import mimetypes
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from server.state import AppState, get_state

router = APIRouter(prefix="/api/projects/{project_id}/media", tags=["media"])

STREAM_CHUNK_BYTES = 256 * 1024


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse an HTTP `Range: bytes=...` header into inclusive `(start, end)` byte offsets."""
    if file_size <= 0:
        raise HTTPException(status_code=416, detail="Empty file cannot satisfy byte range.")
    header = range_header.strip()
    if not header.startswith("bytes="):
        raise HTTPException(status_code=416, detail="Only byte ranges are supported.")

    spec = header[len("bytes=") :].split(",")[0].strip()
    if "-" not in spec:
        raise HTTPException(status_code=416, detail=f"Invalid range format: {range_header}")

    start_str, end_str = spec.split("-", 1)
    try:
        if start_str == "":
            # Suffix byte range: bytes=-500
            suffix = int(end_str)
            if suffix <= 0:
                raise ValueError("Non-positive suffix")
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str != "" else file_size - 1
    except ValueError as exc:
        raise HTTPException(status_code=416, detail=f"Invalid range bounds: {range_header}") from exc

    if start < 0 or start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )
    end = min(end, file_size - 1)
    return start, end


def _iter_file_slice(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = (end - start) + 1
    with open(path, "rb") as fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get("/video/{kind}")
def stream_project_video(
    project_id: str,
    kind: Literal["source", "qa", "swapped", "dubbed"],
    state: Annotated[AppState, Depends(get_state)],
    range_header: Annotated[str | None, Header(alias="range")] = None,
) -> StreamingResponse:
    try:
        proj = state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    if kind == "source":
        rel_path = proj.video.relative_path
    elif kind == "qa":
        rel_path = proj.annotated_qa_rel_path
    elif kind == "dubbed":
        rel_path = proj.dubbed_output_rel_path
    else:
        rel_path = proj.swapped_output_rel_path

    if not rel_path:
        raise HTTPException(status_code=404, detail=f"Video '{kind}' has not been generated yet.")

    video_path = state.ws.resolve_project_path(project_id, rel_path)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video file missing on disk: {rel_path}")

    file_size = video_path.stat().st_size
    media_type = mimetypes.guess_type(video_path.name)[0] or "video/mp4"

    if range_header:
        start, end = parse_byte_range(range_header, file_size)
        content_len = (end - start) + 1
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_len),
            "Cache-Control": "no-cache",
        }
        return StreamingResponse(
            _iter_file_slice(video_path, start, end),
            status_code=206,
            media_type=media_type,
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(
        _iter_file_slice(video_path, 0, file_size - 1),
        status_code=200,
        media_type=media_type,
        headers=headers,
    )


@router.get("/file/{rel_path:path}")
def serve_project_file(
    project_id: str,
    rel_path: str,
    state: Annotated[AppState, Depends(get_state)],
) -> FileResponse:
    try:
        state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc

    try:
        target = state.ws.resolve_project_path(project_id, rel_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Asset not found: {rel_path}")
    return FileResponse(target)
