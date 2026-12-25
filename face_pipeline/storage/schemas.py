"""Pydantic data schemas for Drive-safe workspace state, detections, edits, and jobs."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from face_pipeline.config import (
    AWSConfig,
    FacesetExportConfig,
    Stage1Config,
    Stage2Config,
)

MAX_V2_DURATION_SEC = 300.0  # Hard 5-minute ceiling for V2 neural training & swapping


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


AttireState = Literal["clothed", "partially_clothed", "naked", "unknown"]


class FaceDemographics(BaseModel):
    """Smoothed read-only facial demographic observation for a tracked subject."""

    gender: Literal["female", "male", "unknown"] = "unknown"
    gender_score: float = 0.0
    gender_probs: dict[str, float] = Field(default_factory=dict)
    age: int | None = None
    age_bracket: str | None = None
    age_bracket_probs: dict[str, float] = Field(default_factory=dict)
    apparent_race: str | None = None
    race_score: float | None = None
    race_probs: dict[str, float] = Field(default_factory=dict)
    sample_count: int = 0


class BodyPartAnnotation(BaseModel):
    """Spatial detection for hands, stomach, torso, feet, arms, or legs."""

    kind: Literal[
        "hand_left",
        "hand_right",
        "hand",
        "stomach",
        "torso",
        "foot_left",
        "foot_right",
        "feet",
        "arm",
        "leg",
    ]
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in pixel coordinates")
    score: float
    track_id: int | None = None
    exposure: Literal["covered", "exposed", "unknown"] = "unknown"
    keypoints: list[list[float]] = Field(default_factory=list)


class ClothingAnnotation(BaseModel):
    """Detected garment / wardrobe region on a frame."""

    category: str
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in pixel coordinates")
    score: float
    area_ratio: float = 0.0
    track_id: int | None = None


class AttireObservation(BaseModel):
    """Strictly read-only observational classification of attire / nudity state (zero pipeline effect)."""

    state: AttireState = "unknown"
    score: float = 0.0
    track_id: int | None = None
    tags: list[str] = Field(default_factory=list)
    exposed_regions: list[str] = Field(default_factory=list)
    covered_regions: list[str] = Field(default_factory=list)


class FaceOcclusionAnnotation(BaseModel):
    """Per-frame foreground object overlapping a tracked face, backed by a crisp alpha matte."""

    occluder_id: str
    kind: str = "object"
    label: str = "Foreground Object"
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in full-frame pixel coordinates")
    matte_bbox: list[int] = Field(
        default_factory=list,
        description="[x1, y1, x2, y2] integer crop bounds of the stored alpha matte PNG",
    )
    matte_rel_path: str = ""
    target_track_ids: list[int] = Field(default_factory=list)
    overlap_ratio: float = 0.0
    score: float = 1.0
    holdout_enabled: bool = True
    source: Literal["auto", "manual"] = "auto"


class OccluderTrackSummary(BaseModel):
    """Aggregated foreground occluder spanning one or more frames across tracked faces."""

    occluder_id: str
    kind: str = "object"
    label: str = "Foreground Object"
    source: Literal["auto", "manual"] = "auto"
    holdout_enabled: bool = True
    target_track_ids: list[int] = Field(default_factory=list)
    frame_count: int = 0
    best_frame: int = 0
    max_overlap_ratio: float = 0.0
    sample_matte_rel_path: str | None = None
    spans: list[TrackSpan] = Field(default_factory=list)


class OccluderManualFrame(BaseModel):
    """Single frame matte entry for a user-created or refined manual SAM 2 occluder."""

    frame_idx: int
    bbox: list[float]
    matte_bbox: list[int]
    matte_rel_path: str
    target_track_ids: list[int] = Field(default_factory=list)
    overlap_ratio: float = 1.0
    score: float = 1.0


class OccluderEditEntry(BaseModel):
    """Non-destructive user override or manual SAM 2 foreground occluder definition."""

    occluder_id: str
    kind: str = "object"
    label: str | None = None
    holdout_enabled: bool | None = None
    deleted: bool = False
    source: Literal["auto", "manual"] = "auto"
    manual_frames: list[OccluderManualFrame] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class OccluderEditFile(BaseModel):
    version: int = 1
    overrides: dict[str, OccluderEditEntry] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now_iso)


class FrameDetection(BaseModel):
    track_id: int
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in pixel coordinates")
    det_score: float
    kps: list[list[float]] = Field(description="5x2 facial keypoints [[x, y], ...]")
    kps_106: list[list[float]] | None = Field(
        default=None,
        description="Optional 106x2 dense 2D facial contour landmarks [[x, y], ...]",
    )
    demographics: FaceDemographics | None = None
    reid_sim: float | None = None
    has_embedding: bool = False
    interpolated: bool = False
    rescue_angle_deg: float | None = None


class FrameRecord(BaseModel):
    frame_idx: int
    pts_sec: float
    is_scene_cut: bool = False
    faces: list[FrameDetection] = Field(default_factory=list)
    body_parts: list[BodyPartAnnotation] = Field(default_factory=list)
    clothes: list[ClothingAnnotation] = Field(default_factory=list)
    attire: list[AttireObservation] = Field(default_factory=list)
    scene_tags: list[str] = Field(default_factory=list)
    face_occlusions: list[FaceOcclusionAnnotation] = Field(default_factory=list)


class TrackSpan(BaseModel):
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    frame_count: int


class AttireSpan(BaseModel):
    """Contiguous timeline segment of a specific attire/nudity observation state."""

    state: AttireState
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    frame_count: int
    tags: list[str] = Field(default_factory=list)


class BodyPartSummaryStat(BaseModel):
    kind: str
    frame_count: int
    presence_ratio: float
    covered_frames: int = 0
    exposed_frames: int = 0
    best_frame: int = 0
    best_score: float = 0.0


class ClothingSummaryStat(BaseModel):
    category: str
    frame_count: int
    presence_ratio: float
    mean_area_ratio: float = 0.0
    first_frame: int = 0
    best_frame: int = 0


class TrackObservationProfile(BaseModel):
    """Per-subject read-only classification & observational dossier."""

    track_id: int
    label: str
    role: Literal["primary", "minor"] = "primary"
    ignored: bool = False
    frame_count: int
    thumbnail_rel_path: str | None = None
    demographics: FaceDemographics | None = None
    dominant_attire: AttireState = "unknown"
    attire_frame_counts: dict[str, int] = Field(default_factory=dict)
    attire_ratios: dict[str, float] = Field(default_factory=dict)
    attire_spans: list[AttireSpan] = Field(default_factory=list)
    body_parts: list[BodyPartSummaryStat] = Field(default_factory=list)
    wardrobe: list[ClothingSummaryStat] = Field(default_factory=list)
    observed_tags: list[str] = Field(default_factory=list)


class TagOccurrenceSpan(BaseModel):
    """Searchable tag timeline index entry (e.g. 'stomach:exposed', 'naked', 'dress')."""

    tag: str
    total_frames: int
    spans: list[TrackSpan] = Field(default_factory=list)


class ProjectObservationsReport(BaseModel):
    """Project-wide & per-track observational classification report (100% read-only analytics)."""

    version: int = 1
    project_id: str
    total_frames: int
    fps: float
    dominant_scene_attire: AttireState = "unknown"
    scene_attire_ratios: dict[str, float] = Field(default_factory=dict)
    scene_attire_spans: list[AttireSpan] = Field(default_factory=list)
    tracks: list[TrackObservationProfile] = Field(default_factory=list)
    scene_wardrobe: list[ClothingSummaryStat] = Field(default_factory=list)
    scene_body_parts: list[BodyPartSummaryStat] = Field(default_factory=list)
    tag_index: list[TagOccurrenceSpan] = Field(default_factory=list)
    occluders: list[OccluderTrackSummary] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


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
    demographics: FaceDemographics | None = None
    dominant_attire: AttireState | None = None
    attire_tags: list[str] = Field(default_factory=list)
    clothing_tags: list[str] = Field(default_factory=list)


class WarningMarker(BaseModel):
    frame_idx: int
    pts_sec: float
    kind: Literal[
        "low_confidence",
        "scene_cut_handoff",
        "overlap",
        "track_birth",
        "steep_angle_bridge",
        "occluder_overlap",
    ]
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
    occluders: list[OccluderTrackSummary] = Field(default_factory=list)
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
    demographics_state: dict[str, Any] | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class JobType(str, Enum):
    STAGE1_TRACK = "stage1_track"
    RENDER_QA = "render_qa"
    STAGE2_SWAP = "stage2_swap"
    EXPORT_FACESET = "export_faceset"
    EXTRACT_DENSE_FACESET = "extract_dense_faceset"
    TRAIN_DFL_MODEL = "train_dfl_model"
    RENDER_MERGE_PREVIEW = "render_merge_preview"


class TrimWindow(BaseModel):
    """Hard-capped <= 5-minute trim window for V2 dense extraction, training, and rendering."""

    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_five_min_cap(self) -> TrimWindow:
        if self.end_sec <= self.start_sec:
            raise ValueError("Trim window end_sec must be strictly greater than start_sec.")
        span = self.end_sec - self.start_sec
        if span > MAX_V2_DURATION_SEC + 1e-3:
            raise ValueError(
                f"V2 video window ({span:.1f}s) exceeds hard maximum of {int(MAX_V2_DURATION_SEC)}s (5 minutes)."
            )
        return self


def validate_v2_duration_or_trim(
    video: VideoMetadata,
    trim_window: TrimWindow | None = None,
) -> tuple[int, int]:
    """Enforce the hard 5-minute (300s) V2 duration cap and return `(start_frame, end_frame_exclusive)`."""
    fps = video.fps if video.fps > 0 else 30.0
    total_frames = max(1, video.frame_count)

    if trim_window is None:
        if video.duration_sec > MAX_V2_DURATION_SEC + 1e-3:
            raise ValueError(
                f"Video duration ({video.duration_sec:.1f}s) exceeds the V2 hard maximum of "
                f"{int(MAX_V2_DURATION_SEC)}s (5 minutes). Specify a TrimWindow <= 300s."
            )
        return 0, total_frames

    clamped_start = max(0.0, min(trim_window.start_sec, max(0.0, video.duration_sec - 0.1)))
    clamped_end = min(trim_window.end_sec, video.duration_sec) if video.duration_sec > 0 else trim_window.end_sec
    if clamped_end <= clamped_start:
        raise ValueError(
            f"TrimWindow [{trim_window.start_sec:.1f}s, {trim_window.end_sec:.1f}s] is outside video duration ({video.duration_sec:.1f}s)."
        )
    if (clamped_end - clamped_start) > MAX_V2_DURATION_SEC + 1e-3:
        raise ValueError(
            f"TrimWindow span ({clamped_end - clamped_start:.1f}s) exceeds {int(MAX_V2_DURATION_SEC)}s (5 minutes)."
        )

    start_f = max(0, min(total_frames - 1, round(clamped_start * fps)))
    end_f = max(start_f + 1, min(total_frames, math.ceil(clamped_end * fps)))
    return start_f, end_f


class VFXBlendConfig(BaseModel):
    """Cinema VFX compositing parameters for Relighting, Color Transfer, LaMa Jaw Inpainting & Temporal Deflicker."""

    blend_mode: Literal["laplacian", "poisson", "feathered"] = Field(default="laplacian")
    color_transfer_mode: Literal["lct", "sot", "lab", "none"] = Field(default="lct")
    directional_relight_strength: float = Field(default=0.65, ge=0.0, le=1.0)
    mask_erode_px: int = Field(default=0, ge=-24, le=24)
    mask_blur_px: int = Field(default=11, ge=1, le=51)
    use_bisenet_parsing: bool = Field(default=True)
    use_xseg_occluder: bool = Field(default=True)
    grain_match_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    temporal_mask_smoothing: float = Field(default=0.35, ge=0.0, le=0.9)
    codeformer_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    jaw_inpaint_enabled: bool = Field(default=True)
    jaw_inpaint_dilate_px: int = Field(default=10, ge=0, le=32)
    temporal_deflicker_strength: float = Field(default=0.35, ge=0.0, le=0.85)
    temporal_color_stabilize: float = Field(default=0.45, ge=0.0, le=0.90)
    # V4.2 3-Layer Foreground Holdout Compositing
    foreground_holdout_enabled: bool = Field(default=True)
    pre_swap_occluder_inpaint: bool = Field(default=True)
    pre_swap_inpaint_dilate_px: int = Field(default=4, ge=0, le=16)
    foreground_edge_feather_px: int = Field(default=1, ge=0, le=5)


TrainingPresetName = Literal["dfl_wf_224_fast", "dfl_wf_256_rtm", "dfl_wf_320_cinema"]


class TrainingConfig(BaseModel):
    """Real DeepFaceLab (DFL) SAEHD Whole-Face 3-stage training & retraining configuration."""

    preset: TrainingPresetName = Field(default="dfl_wf_256_rtm")
    pretrained_model: str = Field(default="dfl_wf_256_rtm")
    face_type: Literal["wf", "head"] = Field(default="wf")
    archi: Literal["liae-ud", "liae-udt", "df-ud", "df-udt"] = Field(default="liae-udt")
    resolution: Literal[192, 224, 256, 320, 384] = Field(default=256)
    total_steps: int = Field(default=50_000, ge=1, le=500_000)
    batch_size: int = Field(default=8, ge=2, le=64)
    eyes_mouth_prio: bool = Field(default=True)
    uniform_yaw: bool = Field(default=True)
    true_face_power: float = Field(default=0.01, ge=0.0, le=0.5)
    gan_power: float = Field(default=0.01, ge=0.0, le=1.0)
    ct_mode: Literal["lct", "rct", "sot", "mkl", "none"] = Field(default="lct")
    use_xseg: bool = Field(default=True)
    stage_a_frac: float = Field(default=0.35, ge=0.0, le=1.0)
    stage_b_frac: float = Field(default=0.45, ge=0.0, le=1.0)
    stage_c_frac: float = Field(default=0.20, ge=0.0, le=1.0)
    preview_interval: int = Field(default=1000, ge=1)
    checkpoint_interval: int = Field(default=1000, ge=1)
    extend_steps: int = Field(default=0, ge=0, le=200_000)
    force_stage: Literal["auto", "A", "B", "C"] = Field(default="auto")


class SourceSampleReport(BaseModel):
    filename: str
    relative_path: str
    source_kind: Literal["photo", "video_frame"] = "photo"
    detected: bool = False
    accepted: bool = False
    det_score: float = 0.0
    sharpness: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    mean_luma: float = 0.0
    mouth_open: float = 0.0
    smile_score: float = 0.0
    eye_blink: float = 0.0
    cluster_id: int = 0
    reason: str = ""


class SourceDiversityReport(BaseModel):
    dataset_id: str
    name: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    photo_count: int = 0
    video_count: int = 0
    video_filenames: list[str] = Field(default_factory=list)
    video_frames_extracted: int = 0
    accepted_count: int = 0
    yaw_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    pitch_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    expression_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    lighting_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    overall_score: float = Field(default=0.0, ge=0.0, le=1.0)
    readiness: Literal["ready", "fair", "insufficient"] = "insufficient"
    missing_tips: list[str] = Field(default_factory=list)
    samples: list[SourceSampleReport] = Field(default_factory=list)


class TrainingRunMeta(BaseModel):
    run_id: str
    project_id: str
    track_id: int
    source_dataset_id: str
    pretrained_model: str = "dfl_wf_256_rtm"
    status: Literal["queued", "running", "completed", "failed", "paused"] = "queued"
    current_step: int = 0
    target_steps: int = 50_000
    current_stage: Literal["A", "B", "C"] = "A"
    config: TrainingConfig = Field(default_factory=TrainingConfig)
    trim_window: TrimWindow | None = None
    latest_loss: float | None = None
    latest_preview_rel_path: str | None = None
    preview_rel_paths: list[str] = Field(default_factory=list)
    checkpoint_rel_path: str | None = None
    dfm_rel_path: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class JobTarget(str, Enum):
    ANY = "any"
    LOCAL = "local"
    AWS = "aws"
    # Transparent legacy alias so old Colab job JSONs & callers map cleanly to AWS
    COLAB = "aws"  # noqa: PIE796 — intentional legacy alias for old Colab job JSONs

    @classmethod
    def _missing_(cls, value: object) -> JobTarget | None:
        if isinstance(value, str) and value.strip().lower() == "colab":
            return cls.AWS
        return None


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
    target: JobTarget = JobTarget.AWS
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
    training_config: TrainingConfig | None = None
    training_run_id: str | None = None
    source_dataset_id: str | None = None
    track_id: int | None = None
    trim_window: TrimWindow | None = None
    vfx_config: VFXBlendConfig | None = None


class WorkerHeartbeat(BaseModel):
    worker_id: str
    target: JobTarget
    hostname: str
    device: str
    gpu_name: str | None = None
    status: Literal["idle", "busy", "offline"] = "idle"
    current_job_id: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class SpotTierQuote(BaseModel):
    """Live AZ-aware Spot & On-Demand pricing quote for one GPU instance tier."""

    instance_type: str
    gpu_name: str
    vcpus: int
    ram_gb: int
    vram_gb: int
    nvme_gb: int
    available_azs: list[str] = Field(default_factory=list)
    cheapest_az: str | None = None
    spot_usd_hr: float | None = None
    spot_php_hr: float | None = None
    ondemand_usd_hr: float
    ondemand_php_hr: float
    eligible_for_quota: bool = True
    notes: str = ""


class AWSPreflightReport(BaseModel):
    """Pre-flight verification of AWS credentials, G/VT vCPU quotas, active SSM DLAMI, AZ Spot quotes & S3."""

    ok: bool = False
    region: str
    account_id: str | None = None
    caller_arn: str | None = None
    spot_g_vcpu_quota: int = 0
    ondemand_g_vcpu_quota: int = 0
    quota_ok: bool = False
    quota_help_cmd: str = ""
    resolved_base_ami_id: str | None = None
    resolved_base_ami_ssm_path: str | None = None
    golden_ami_ready: bool = False
    s3_bucket_ready: bool = False
    tailscale_key_configured: bool = False
    recommended_tier: str | None = None
    recommended_az: str | None = None
    tier_quotes: list[SpotTierQuote] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=utc_now_iso)


class AWSSessionState(BaseModel):
    """Live ephemeral AWS EC2 compute session telemetry & PHP/USD cost state."""

    session_id: str
    status: Literal[
        "stopped",
        "prestaging",
        "booting",
        "running",
        "flushing",
        "terminating",
        "terminated",
        "error",
    ] = "stopped"
    region: str = "ap-northeast-2"
    availability_zone: str | None = None
    instance_id: str | None = None
    instance_type: str | None = None
    market_type: Literal["spot", "on_demand"] = "spot"
    hourly_usd: float = 0.0
    hourly_php: float = 0.0
    elapsed_sec: float = 0.0
    estimated_cost_usd: float = 0.0
    estimated_cost_php: float = 0.0
    max_budget_php: float = 200.0
    tailscale_hostname: str | None = None
    tailscale_ip: str | None = None
    tailscale_latency_ms: float | None = None
    gpu_util_pct: float | None = None
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    gpu_temp_c: int | None = None
    gpu_power_w: float | None = None
    active_job_id: str | None = None
    termination_reason: str | None = None
    started_at: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class AWSConfigFile(BaseModel):
    """Persisted workspace AWS configuration wrapper."""

    version: int = 1
    config: AWSConfig = Field(default_factory=AWSConfig)
    updated_at: str = Field(default_factory=utc_now_iso)
