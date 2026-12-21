"""Configuration and execution provider resolution for face_pipeline."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
DEFAULT_WORKSPACE_ENV = "FACE_PIPELINE_WORKSPACE"


class Stage1Config(BaseModel):
    """Configuration for Stage 1 detection, Re-ID tracking, and QA rendering."""

    det_model_pack: str = Field(default="buffalo_l", description="InsightFace model pack name.")
    det_size: tuple[int, int] = Field(default=(640, 640), description="Detector input size.")
    det_thresh: float = Field(default=0.45, ge=0.1, le=0.99)
    min_face_size: int = Field(default=32, ge=8)
    expected_primary_faces: int = Field(default=2, ge=1, le=20)
    reid_interval: int = Field(default=15, ge=1, description="Extract ArcFace every N frames per track.")
    reid_similarity_thresh: float = Field(default=0.42, ge=0.1, le=0.95)
    iou_match_thresh: float = Field(default=0.25, ge=0.05, le=0.95)
    max_lost_frames: int = Field(default=45, ge=1)
    max_gallery_size: int = Field(default=20, ge=3, le=100)
    scene_cut_threshold: float = Field(default=0.42, ge=0.1, le=0.95)
    low_confidence_thresh: float = Field(default=0.60, ge=0.1, le=0.99)
    chunk_frames: int = Field(default=4500, ge=30, description="Frames per checkpointed chunk.")
    render_annotated_qa: bool = Field(
        default=True,
        description="Render burned-in annotated QA MP4 with bboxes, confidence, and labels.",
    )
    qa_video_crf: int = Field(default=21, ge=12, le=32)
    # Phase 18: Rich Multi-Modal Annotations & Read-Only Observational Analytics
    enable_landmarks_106: bool = Field(
        default=True,
        description="Extract 106-pt dense 2D facial landmarks per detected face.",
    )
    enable_demographics: bool = Field(
        default=True,
        description="Classify gender, age, and apparent race per tracked subject (read-only observation).",
    )
    demographics_interval: int = Field(
        default=15,
        ge=1,
        description="Frames between demographic samples per track.",
    )
    enable_body_annotations: bool = Field(
        default=True,
        description="Detect hands, stomach/torso, and feet via MediaPipe Pose & Hands.",
    )
    enable_clothes_annotations: bool = Field(
        default=True,
        description="Detect clothing & wardrobe items via SegFormer-B2 Clothes ONNX.",
    )
    enable_attire_tags: bool = Field(
        default=True,
        description="Classify read-only clothed / partially_clothed / naked observational tags.",
    )
    scene_analysis_interval: int = Field(
        default=3,
        ge=1,
        le=60,
        description="Keyframe stride for body, clothing, and attire analysis (1 = every frame).",
    )
    qa_draw_landmarks_106: bool = True
    qa_draw_demographics: bool = True
    qa_draw_body_parts: bool = True
    qa_draw_clothes: bool = True
    qa_draw_attire_hud: bool = True


class Stage2Config(BaseModel):
    """Configuration for Stage 2A reference-image swapping and Stage 2B plugins."""

    swapper_backend: str = Field(default="inswapper_128")
    swapper_model_path: str | None = Field(default=None)
    enhancer_backend: Literal["none", "gfpgan", "codeformer"] = Field(default="none")
    enhancer_blend: float = Field(default=0.75, ge=0.0, le=1.0)
    use_occlusion_mask: bool = Field(default=True)
    color_transfer: bool = Field(default=True)
    landmark_smoothing: float = Field(
        default=0.35,
        ge=0.0,
        le=0.95,
        description="Exponential smoothing factor (0 = off, higher = smoother).",
    )
    mask_feather_ratio: float = Field(default=0.12, ge=0.02, le=0.4)
    chunk_frames: int = Field(default=1800, ge=30)
    output_crf: int = Field(default=18, ge=10, le=30)
    prefer_nvenc: bool = Field(default=True)
    encoder_preset: Literal["fast", "medium"] = Field(default="fast")
    enable_async_pipeline: bool = Field(default=True)


class FacesetExportConfig(BaseModel):
    """Configuration for Stage 2B aligned faceset export."""

    track_ids: list[int] = Field(default_factory=list, description="Empty means all non-ignored tracks.")
    image_size: Literal[256, 512] = Field(default=256)
    sample_every_n: int = Field(default=3, ge=1)
    min_det_score: float = Field(default=0.60, ge=0.1, le=0.99)
    max_images_per_track: int = Field(default=1500, ge=10)
    export_masks: bool = Field(default=True)


def resolve_default_workspace() -> Path:
    """Resolve the default workspace directory from env var or local fallback."""
    env_val = os.environ.get(DEFAULT_WORKSPACE_ENV)
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path.cwd() / "workspace_data").resolve()


def resolve_onnx_providers(device: Literal["auto", "cpu", "cuda"] = "auto") -> list[str]:
    """Return available ONNX Runtime execution providers for the requested device."""
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
    except (ImportError, RuntimeError, OSError):
        return ["CPUExecutionProvider"]

    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    # auto
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def detect_gpu_vram_mb() -> int | None:
    """Return total VRAM (in MiB) of GPU 0 via `nvidia-smi`, or `None` if no NVIDIA GPU is available."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        first = out.decode("utf-8", errors="ignore").strip().splitlines()
        if first and first[0].strip():
            return int(float(first[0].strip()))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return None


def create_onnx_session(
    model_path: Path | str,
    providers: list[str],
    *,
    intra_op_threads: int | None = None,
) -> Any:
    """Create a performance-tuned `onnxruntime.InferenceSession` with CUDA arena & cuDNN heuristics."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.enable_mem_pattern = True
    sess_opts.enable_cpu_mem_arena = True
    if intra_op_threads is not None and intra_op_threads > 0:
        sess_opts.intra_op_num_threads = int(intra_op_threads)
    elif "CUDAExecutionProvider" not in providers:
        # On CPU-only inference, cap threads reasonably to leave headroom for decode/encode threads
        sess_opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))

    tuned_providers: list[Any] = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            tuned_providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": "1",
                    },
                )
            )
        else:
            tuned_providers.append(p)

    try:
        return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=tuned_providers)
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Tuned ORT provider options rejected (%s); retrying with bare providers.", exc)
        return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
