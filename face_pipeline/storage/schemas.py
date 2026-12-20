"""Pydantic data schemas for Drive-safe workspace state, detections, edits, and jobs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from face_pipeline.config import FacesetExportConfig, Stage1Config, Stage2Config


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VideoMetadata(BaseModel):
    filename: str
    relative_path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool = False
    video_codec: str = ""
    audio_codec: str = ""


class FrameDetection(BaseModel):
    track_id: int
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in pixel coordinates")
    det_score: float
    kps: list[list[float]] = Field(description="5x2 facial keypoints [[x, y], ...]")
    reid_sim: float | None = None
    has_embedding: bool = False


class FrameRecord(BaseModel):
    frame_idx: int
    pts_sec: float
    is_scene_cut: bool = False
    faces: list[FrameDetection] = Field(default_factory=list)


class TrackSpan(BaseModel):
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    frame_count: int


class TrackSummary(BaseModel):
    track_id: int
    label: str
    role: Literal["primary", "minor"] = "primary"
    ignored: bool = False
    frame_count: int
    first_frame: int
    last_frame: int
    first_sec: float
    last_sec: float
    mean_det_score: float
    min_det_score: float
    median_box_area: float
    best_frame: int
    thumbnail_rel_path: str | None = None
    spans: list[TrackSpan] = Field(default_factory=list)


class WarningMarker(BaseModel):
    frame_idx: int
    pts_sec: float
    kind: Literal["low_confidence", "scene_cut_handoff", "overlap", "track_birth"]
    track_ids: list[int] = Field(default_factory=list)
    score: float | None = None
    message: str


class TracksIndex(BaseModel):
    version: int = 1
    project_id: str
    total_frames: int
    fps: float
    chunk_frames: int
    chunk_files: list[str] = Field(default_factory=list)
    tracks: list[TrackSummary] = Field(default_factory=list)
    warnings: list[WarningMarker] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class TrackEditOp(BaseModel):
    id: str
    op: Literal["merge", "ignore", "rename", "split", "reassign_range"]
    # merge
    source_track_ids: list[int] | None = None
    target_track_id: int | None = None
    # ignore / rename / split / reassign
    track_id: int | None = None
    ignored: bool | None = None
    label: str | None = None
    at_frame: int | None = None
    new_track_id: int | None = None
    # reassign_range
    source_track_id: int | None = None
    start_frame: int | None = None
    end_frame: int | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class TrackEditFile(BaseModel):
    version: int = 1
    operations: list[TrackEditOp] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class ReferencePhotoReport(BaseModel):
    filename: str
    relative_path: str
    detected: bool
    det_score: float = 0.0
    face_size: float = 0.0
    sharpness: float = 0.0
    similarity_to_centroid: float | None = None
    accepted: bool = False
    reason: str = ""


class ReferenceSetMeta(BaseModel):
    ref_set_id: str
    name: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    photo_count: int = 0
    accepted_count: int = 0
    photos: list[ReferencePhotoReport] = Field(default_factory=list)
    centroid_embedding: list[float] | None = None


class TrackSwapAssignment(BaseModel):
    track_id: int
    enabled: bool = True
    mode: Literal["reference_set", "trained_model"] = "reference_set"
    ref_set_id: str | None = None
    trained_backend: str | None = None
    trained_model_path: str | None = None


class ProjectManifest(BaseModel):
    project_id: str
    name: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    video: VideoMetadata
    stage1_config: Stage1Config = Field(default_factory=Stage1Config)
    stage2_config: Stage2Config = Field(default_factory=Stage2Config)
    stage1_status: Literal["not_started", "queued", "running", "completed", "failed"] = "not_started"
    stage2_status: Literal["not_started", "queued", "running", "completed", "failed"] = "not_started"
    annotated_qa_rel_path: str | None = None
    swapped_output_rel_path: str | None = None
    swap_assignments: list[TrackSwapAssignment] = Field(default_factory=list)
    notes: str = ""


class ChunkCheckpoint(BaseModel):
    job_id: str
    project_id: str
    stage: Literal["stage1", "stage2", "qa_render", "faceset"]
    chunk_frames: int
    completed_chunks: list[int] = Field(default_factory=list)
    last_frame_idx: int = -1
    tracker_state: dict[str, Any] | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class JobType(str, Enum):
    STAGE1_TRACK = "stage1_track"
    RENDER_QA = "render_qa"
    STAGE2_SWAP = "stage2_swap"
    EXPORT_FACESET = "export_faceset"


class JobTarget(str, Enum):
    ANY = "any"
    LOCAL = "local"
    COLAB = "colab"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobSpec(BaseModel):
    job_id: str
    project_id: str
    job_type: JobType
    target: JobTarget = JobTarget.COLAB
    status: JobStatus = JobStatus.PENDING
    created_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)
    worker_id: str | None = None
    worker_device: str | None = None
    progress: float = 0.0
    current_chunk: int = 0
    total_chunks: int = 0
    processed_frames: int = 0
    total_frames: int = 0
    fps: float = 0.0
    message: str = "Queued"
    error: str | None = None
    stage1_config: Stage1Config | None = None
    stage2_config: Stage2Config | None = None
    faceset_config: FacesetExportConfig | None = None
    swap_assignments: list[TrackSwapAssignment] = Field(default_factory=list)


class WorkerHeartbeat(BaseModel):
    worker_id: str
    target: JobTarget
    hostname: str
    device: str
    gpu_name: str | None = None
    status: Literal["idle", "busy", "offline"] = "idle"
    current_job_id: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)
