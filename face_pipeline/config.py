"""Configuration and execution provider resolution for face_pipeline."""

from __future__ import annotations

import ctypes
import glob
import logging
import os
import subprocess
import sys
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
    # Phase 25: Steep-Angle & Top-View Face Tracking Hardening
    enable_steep_angle_rescue: bool = Field(
        default=True,
        description="Trigger ROI-cropped multi-angle rotated SCRFD rescue when an active track drops.",
    )
    steep_angle_rescue_angles: list[int] = Field(
        default_factory=lambda: [-35, 35, -20, 20],
        description="Rotation angles (degrees) tried on predicted ROI crops during steep-angle rescue.",
    )
    steep_angle_rescue_thresh: float = Field(
        default=0.28,
        ge=0.1,
        le=0.95,
        description="Relaxed SCRFD threshold strictly inside predicted ROI during track rescue.",
    )
    max_gap_bridge_frames: int = Field(
        default=12,
        ge=0,
        le=45,
        description="Max consecutive missing frames bridged via optical flow within a continuous shot.",
    )
    # Phase 26: Foreground Occluder Detection, Tracking & SAM 2.1 ONNX Matting
    enable_occluder_tracking: bool = Field(
        default=True,
        description="Detect and track foreground objects overlapping tracked faces for Stage 2 holdout compositing.",
    )
    occluder_use_sam2: bool = Field(
        default=True,
        description="Use SAM 2.1 ONNX (hiera_small) to generate crisp per-frame foreground alpha mattes.",
    )
    occluder_xseg_prop_trigger: bool = Field(
        default=True,
        description="Use dfl_xseg.onnx hole discrepancy to discover unknown foreground props (phones, cups, etc.).",
    )
    qa_draw_occluders: bool = Field(
        default=True,
        description="Overlay detected foreground occluder contours and [HOLDOUT] badges in annotated QA video.",
    )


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


class AWSConfig(BaseModel):
    """V4 Ephemeral AWS EC2 + S3 + Tailscale compute configuration (defaults tuned for Philippines -> Seoul)."""

    enabled: bool = Field(default=False, description="Enable AWS EC2 ephemeral GPU compute orchestration.")
    region: str = Field(default="ap-northeast-2", description="Primary AWS region (default: Seoul).")
    fallback_regions: list[str] = Field(
        default_factory=lambda: ["ap-northeast-1", "ap-southeast-1"],
        description="Ordered APAC fallback regions (Tokyo, Singapore).",
    )
    s3_bucket: str = Field(default="", description="Authoritative same-region S3 bucket for models & checkpoints.")
    s3_prefix: str = Field(default="face-pipeline", description="Top-level S3 key prefix inside the bucket.")
    golden_ami_id: str = Field(
        default="",
        description="Pre-baked Golden AMI ID (leave blank to resolve latest active OSS Nvidia Driver DLAMI via SSM).",
    )
    ami_os_preference: Literal["al2023", "ubuntu22", "al2023_proprietary"] = Field(default="al2023")
    preferred_instance_type: str = Field(
        default="g6.2xlarge",
        description="Primary GPU instance tier requested first (default: g6.2xlarge L4 24GB 8-vCPU).",
    )
    instance_cascade: list[str] = Field(
        default_factory=lambda: ["g6.2xlarge", "g5.2xlarge", "g6.xlarge", "g4dn.2xlarge"],
        description="Ordered GPU fallback cascade (8-vCPU tiers prioritized ahead of 4-vCPU g6.xlarge).",
    )
    use_spot: bool = Field(default=True, description="Prefer EC2 Spot (~52% savings vs On-Demand).")
    require_fallback_confirmation: bool = Field(
        default=True,
        description="Prompt user confirmation (HTTP 409) before falling back to another GPU tier or On-Demand.",
    )
    allow_ondemand_fallback: bool = Field(
        default=False,
        description="Opt-in silent On-Demand fallback when require_fallback_confirmation is False.",
    )
    max_session_budget_php: float = Field(
        default=200.0,
        ge=10.0,
        le=50_000.0,
        description="Hard per-session budget cap in Philippine Pesos (triggers checkpoint flush + terminate).",
    )
    max_session_hours: float = Field(default=6.0, ge=0.25, le=24.0)
    php_per_usd: float = Field(default=58.0, ge=30.0, le=100.0, description="USD -> PHP display & budget conversion rate.")
    idle_terminate_sec: int = Field(
        default=120,
        ge=30,
        le=1800,
        description="Self-terminate EC2 after this many seconds with an empty AWS job queue.",
    )
    s3_scratch_lifecycle_days: int = Field(default=14, ge=1, le=90)
    iam_instance_profile: str = Field(default="face-pipeline-gpu-worker-profile")
    security_group_name: str = Field(default="face-pipeline-tailscale-only-sg")
    security_group_id: str = Field(default="")
    subnet_id: str = Field(default="")
    tailscale_auth_key_env: str = Field(
        default="TAILSCALE_AUTH_KEY",
        description="Environment variable holding a reusable ephemeral Tailscale auth key.",
    )
    tailscale_agent_port: int = Field(default=8765, ge=1024, le=65535)
    auto_launch_ec2: bool = Field(
        default=True,
        description="Automatically pre-stage to S3 and launch EC2 when an AWS job is queued.",
    )


def resolve_default_workspace() -> Path:
    """Resolve the default workspace directory from env var or local fallback."""
    env_val = os.environ.get(DEFAULT_WORKSPACE_ENV)
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path.cwd() / "workspace_data").resolve()


_NVIDIA_LIBS_PRELOADED = False


def preload_nvidia_cuda_wheels() -> None:
    """Preload pip-installed `nvidia-*-cu12` shared libraries (`libcudnn`, `libcublas`, etc.) for `onnxruntime-gpu`."""
    global _NVIDIA_LIBS_PRELOADED
    if _NVIDIA_LIBS_PRELOADED or sys.platform == "win32":
        return
    _NVIDIA_LIBS_PRELOADED = True

    try:
        import onnxruntime as ort

        preload_fn = getattr(ort, "preload_dlls", None)
        if callable(preload_fn):
            preload_fn()
    except Exception as exc:  # noqa: BLE001
        logger.debug("onnxruntime.preload_dlls skipped: %s", exc)

    # Also preload any site-packages/nvidia/*/lib/*.so* with RTLD_GLOBAL so dlopen('libcudnn.so') succeeds
    for site_dir in sys.path:
        if not site_dir or not os.path.isdir(site_dir):
            continue
        nv_root = os.path.join(site_dir, "nvidia")
        if not os.path.isdir(nv_root):
            continue
        for so_path in sorted(glob.glob(os.path.join(nv_root, "*", "lib", "lib*.so*"))):
            try:
                ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


def resolve_onnx_providers(device: Literal["auto", "cpu", "cuda"] = "auto") -> list[str]:
    """Return available ONNX Runtime execution providers for the requested device."""
    if device != "cpu":
        preload_nvidia_cuda_wheels()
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
