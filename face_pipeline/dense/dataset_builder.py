"""Source diversity audit (photos + optional short video clip), 5-min cap enforcement & dense faceset extraction."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np

from face_pipeline.config import resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import (
    DetectedFace,
    align_face_5pt,
    compute_frontality_score,
)
from face_pipeline.stage1.edits import TrackResolver, iter_chunk_records
from face_pipeline.stage2.blending import FaceCompositor
from face_pipeline.stage2.reference_fusion import (
    IMAGE_EXTENSIONS,
    compute_laplacian_sharpness,
)
from face_pipeline.storage.schemas import (
    FrameRecord,
    SourceDiversityReport,
    SourceSampleReport,
    TrimWindow,
    validate_v2_duration_or_trim,
)
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_json
from face_pipeline.video.reader import iter_video_frames, probe_video

from .landmarker import (
    DenseFaceLandmarker,
    DenseLandmarksResult,
    align_face_rigid_skull,
    build_eye_mouth_priority_mask,
    build_oval_face_mask_from_478,
)
from .parser import BiSeNetFaceParser

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


class _DetectorLike(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]: ...


class _LandmarkerLike(Protocol):
    def detect_in_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray | list[float] | None = None,
    ) -> DenseLandmarksResult | None: ...


def assign_pose_expression_cluster(
    yaw_deg: float,
    pitch_deg: float,
    mouth_open: float,
    smile_score: float,
) -> int:
    """Map continuous pose + expression metrics into a discrete balanced-sampling cluster ID (0..29)."""
    if yaw_deg < -22.0:
        yaw_bin = 0
    elif yaw_deg < -8.0:
        yaw_bin = 1
    elif yaw_deg <= 8.0:
        yaw_bin = 2
    elif yaw_deg <= 22.0:
        yaw_bin = 3
    else:
        yaw_bin = 4

    pitch_bin = 0 if pitch_deg < -10.0 else (2 if pitch_deg > 10.0 else 1)
    expr_bin = 1 if (mouth_open >= 0.25 or smile_score >= 0.35) else 0
    return (yaw_bin * 6) + (pitch_bin * 2) + expr_bin


def compute_diversity_metrics(
    samples: list[SourceSampleReport],
) -> tuple[float, float, float, float, float, Literal["ready", "fair", "insufficient"], list[str]]:
    """Compute yaw/pitch/expression/lighting coverage scores, readiness status, and actionable tips."""
    accepted = [s for s in samples if s.accepted]
    if not accepted:
        return (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "insufficient",
            ["Upload at least 20 clear, diverse photos of the source person (recommended: 30–50)."],
        )

    tips: list[str] = []
    # Yaw buckets: left profile (<-20), left 3/4 (-20..-8), frontal (-8..8), right 3/4 (8..20), right profile (>20)
    yaw_hits = [
        any(s.yaw_deg < -20.0 for s in accepted),
        any(-20.0 <= s.yaw_deg < -8.0 for s in accepted),
        any(-8.0 <= s.yaw_deg <= 8.0 for s in accepted),
        any(8.0 < s.yaw_deg <= 20.0 for s in accepted),
        any(s.yaw_deg > 20.0 for s in accepted),
    ]
    yaw_cov = sum(yaw_hits) / 5.0
    if not yaw_hits[0] and not yaw_hits[1]:
        tips.append("Add left-facing 3/4 and profile angles (yaw < -12°).")
    if not yaw_hits[3] and not yaw_hits[4]:
        tips.append("Add right-facing 3/4 and profile angles (yaw > +12°).")

    # Pitch buckets: looking down (<-8), level (-8..8), looking up (>8)
    pitch_hits = [
        any(s.pitch_deg < -8.0 for s in accepted),
        any(-8.0 <= s.pitch_deg <= 8.0 for s in accepted),
        any(s.pitch_deg > 8.0 for s in accepted),
    ]
    pitch_cov = sum(pitch_hits) / 3.0
    if not pitch_hits[0]:
        tips.append("Add a few slightly looking-down head poses.")
    if not pitch_hits[2]:
        tips.append("Add a few slightly looking-up head poses.")

    # Expression buckets: neutral, smiling, open-mouth/speaking, eyes squinted/closed
    expr_hits = [
        any(s.mouth_open < 0.15 and s.smile_score < 0.25 for s in accepted),
        any(s.smile_score >= 0.30 for s in accepted),
        any(s.mouth_open >= 0.22 for s in accepted),
        any(s.eye_blink >= 0.35 for s in accepted),
    ]
    expr_cov = sum(expr_hits) / 4.0
    if not expr_hits[2]:
        tips.append("Add open-mouth / speaking photos so lip sync & teeth reconstruct cleanly.")
    if not expr_hits[1]:
        tips.append("Add smiling photos to capture cheek & eye-crinkle expressions.")

    # Lighting spread across luminance range
    lumas = [s.mean_luma for s in accepted]
    luma_std = float(np.std(lumas)) if len(lumas) > 1 else 0.0
    luma_range = (max(lumas) - min(lumas)) if len(lumas) > 1 else 0.0
    light_cov = float(np.clip(0.5 * (luma_std / 30.0) + 0.5 * (luma_range / 95.0), 0.0, 1.0))
    if light_cov < 0.45:
        tips.append("Include both brightly lit and dimmer/side-lit photos for stronger lighting transfer.")

    count_factor = min(1.0, len(accepted) / 30.0)
    overall = float(np.clip(0.30 * count_factor + 0.25 * yaw_cov + 0.15 * pitch_cov + 0.20 * expr_cov + 0.10 * light_cov, 0.0, 1.0))

    if len(accepted) < 20:
        tips.insert(0, f"Only {len(accepted)} usable faces found; add at least {20 - len(accepted)} more (30–50 ideal).")

    if len(accepted) >= 20 and overall >= 0.65:
        readiness: Literal["ready", "fair", "insufficient"] = "ready"
    elif len(accepted) >= 10 and overall >= 0.40:
        readiness = "fair"
    else:
        readiness = "insufficient"

    return (
        round(yaw_cov, 3),
        round(pitch_cov, 3),
        round(expr_cov, 3),
        round(light_cov, 3),
        round(overall, 3),
        readiness,
        tips,
    )


def _fallback_pose_from_5pt(kps: np.ndarray) -> tuple[float, float, float]:
    """Approximate (yaw, pitch, roll) when dense 478-pt landmarker is unavailable."""
    pts = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    le, re, nose = pts[0], pts[1], pts[2]
    eye_vec = re - le
    eye_dist = max(1e-3, float(np.linalg.norm(eye_vec)))
    roll = math.degrees(math.atan2(float(eye_vec[1]), float(eye_vec[0])))
    mid_x = 0.5 * (float(le[0]) + float(re[0]))
    yaw = float(np.clip(((float(nose[0]) - mid_x) / (0.5 * eye_dist)) * 40.0, -70.0, 70.0))
    mouth_mid_y = 0.5 * (float(pts[3, 1]) + float(pts[4, 1]))
    eye_mid_y = 0.5 * (float(le[1]) + float(re[1]))
    face_h = max(1e-3, mouth_mid_y - eye_mid_y)
    nose_frac = (float(nose[1]) - eye_mid_y) / face_h
    pitch = float(np.clip((0.52 - nose_frac) * 90.0, -45.0, 45.0))
    return round(yaw, 2), round(pitch, 2), round(roll, 2)


def _safe_video_stem(video_path: Path) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in video_path.stem)
    return (cleaned.strip("_") or "clip")[:40]


def _extract_source_video_frames(
    dataset_dir: Path,
    video_path: Path,
    *,
    video_idx: int = 0,
    max_frames: int = 120,
) -> list[Path]:
    """Sample evenly spaced frames from a source reference video with collision-free naming."""
    meta = probe_video(video_path)
    step = max(1, meta.frame_count // max(1, max_frames))
    out_dir = dataset_dir / "extracted_video_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"vid_{video_idx:02d}_{_safe_video_stem(video_path)}"
    saved: list[Path] = []
    for df in iter_video_frames(video_path, fps_hint=meta.fps):
        if df.frame_idx % step != 0:
            continue
        if len(saved) >= max_frames:
            break
        fp = out_dir / f"{prefix}_f{df.frame_idx:06d}.jpg"
        cv2.imwrite(str(fp), df.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved.append(fp)
    return saved


def ensure_source_video_frames_extracted(
    dataset_dir: Path,
    *,
    max_frames_per_video: int = 120,
    max_total_video_frames: int = 600,
    force_reextract: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Extract evenly spaced frames from ALL source reference videos in `dataset_dir`.

    Returns `(video_paths, extracted_frame_paths)` with collision-free filenames across multiple videos.
    """
    video_paths = sorted(
        p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    out_dir = dataset_dir / "extracted_video_frames"
    if not video_paths:
        existing = (
            sorted(p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if out_dir.is_dir()
            else []
        )
        return [], existing

    per_video_cap = max(
        10,
        min(max_frames_per_video, max_total_video_frames // max(1, len(video_paths))),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if force_reextract:
        for old_jpg in out_dir.glob("*.jpg"):
            old_jpg.unlink(missing_ok=True)

    all_frames: list[Path] = []
    for vidx, vp in enumerate(video_paths):
        prefix = f"vid_{vidx:02d}_{_safe_video_stem(vp)}_f"
        existing_for_vid = sorted(out_dir.glob(f"{prefix}*.jpg"))
        if existing_for_vid and not force_reextract:
            all_frames.extend(existing_for_vid)
        else:
            all_frames.extend(
                _extract_source_video_frames(
                    dataset_dir, vp, video_idx=vidx, max_frames=per_video_cap
                )
            )
    return video_paths, all_frames


def analyze_source_dataset(
    dataset_dir: Path,
    dataset_id: str,
    name: str,
    detector: _DetectorLike,
    *,
    landmarker: _LandmarkerLike | None = None,
    project_root: Path | None = None,
    min_det_score: float = 0.50,
    min_sharpness: float = 15.0,
    max_video_frames: int = 120,
    max_total_video_frames: int = 600,
) -> SourceDiversityReport:
    """Analyze source photos and one or more source reference videos into a SourceDiversityReport."""
    photo_paths = sorted(
        p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    video_paths, extracted_frames = ensure_source_video_frames_extracted(
        dataset_dir,
        max_frames_per_video=max_video_frames,
        max_total_video_frames=max_total_video_frames,
        force_reextract=True,
    )

    all_inputs: list[tuple[Path, Literal["photo", "video_frame"]]] = [
        *((p, "photo") for p in photo_paths),
        *((p, "video_frame") for p in extracted_frames),
    ]

    reports: list[SourceSampleReport] = []
    for img_path, kind in all_inputs:
        rel = (
            img_path.relative_to(project_root).as_posix()
            if project_root is not None
            else img_path.name
        )
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            reports.append(
                SourceSampleReport(
                    filename=img_path.name,
                    relative_path=rel,
                    source_kind=kind,
                    detected=False,
                    accepted=False,
                    reason="Unreadable image",
                )
            )
            continue

        faces = detector.detect(bgr)
        if not faces:
            reports.append(
                SourceSampleReport(
                    filename=img_path.name,
                    relative_path=rel,
                    source_kind=kind,
                    detected=False,
                    accepted=False,
                    reason="No face detected",
                )
            )
            continue

        best = max(
            faces,
            key=lambda f: f.det_score * float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
        )
        x1, y1, x2, y2 = [round(float(v)) for v in best.bbox]
        crop = bgr[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
        sharpness = compute_laplacian_sharpness(crop) if crop.size > 0 else 0.0
        mean_luma = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean()) if crop.size > 0 else 0.0

        dense = landmarker.detect_in_bbox(bgr, best.bbox) if landmarker is not None else None
        if dense is not None:
            yaw, pitch, roll = dense.yaw_deg, dense.pitch_deg, dense.roll_deg
            mouth_open, smile, blink = dense.mouth_open, dense.smile_score, dense.eye_blink
        else:
            yaw, pitch, roll = _fallback_pose_from_5pt(best.kps)
            mouth_open, smile, blink = 0.0, 0.0, 0.0

        accepted = True
        reason = "Accepted"
        if best.det_score < min_det_score:
            accepted = False
            reason = f"Low confidence ({best.det_score:.2f} < {min_det_score:.2f})"
        elif sharpness < min_sharpness:
            accepted = False
            reason = f"Blurry face (sharpness {sharpness:.1f} < {min_sharpness:.1f})"

        cluster_id = assign_pose_expression_cluster(yaw, pitch, mouth_open, smile)
        reports.append(
            SourceSampleReport(
                filename=img_path.name,
                relative_path=rel,
                source_kind=kind,
                detected=True,
                accepted=accepted,
                det_score=round(best.det_score, 4),
                sharpness=round(sharpness, 1),
                yaw_deg=yaw,
                pitch_deg=pitch,
                roll_deg=roll,
                mean_luma=round(mean_luma, 1),
                mouth_open=round(mouth_open, 4),
                smile_score=round(smile, 4),
                eye_blink=round(blink, 4),
                cluster_id=cluster_id,
                reason=reason,
            )
        )

    yaw_c, pitch_c, expr_c, light_c, overall, readiness, tips = compute_diversity_metrics(reports)
    return SourceDiversityReport(
        dataset_id=dataset_id,
        name=name,
        photo_count=len(photo_paths),
        video_count=len(video_paths),
        video_filenames=[vp.name for vp in video_paths],
        video_frames_extracted=len(extracted_frames),
        accepted_count=sum(1 for r in reports if r.accepted),
        yaw_coverage=yaw_c,
        pitch_coverage=pitch_c,
        expression_coverage=expr_c,
        lighting_coverage=light_c,
        overall_score=overall,
        readiness=readiness,
        missing_tips=tips,
        samples=reports,
    )


def _save_dense_sample(
    out_dir: Path,
    sample_stem: str,
    frame_bgr: np.ndarray,
    bbox: np.ndarray | list[float],
    kps_5pt: np.ndarray,
    *,
    resolution: int,
    eye_mouth_weight: float,
    landmarker: _LandmarkerLike | None,
    parser: BiSeNetFaceParser,
    xseg_compositor: FaceCompositor,
) -> dict:
    """Align a single face sample and write RGB image, BiSeNet*XSeg mask, and 3x eye/mouth priority map."""
    dense = landmarker.detect_in_bbox(frame_bgr, bbox) if landmarker is not None else None
    if dense is not None:
        aligned_bgr, M, aligned_478 = align_face_rigid_skull(frame_bgr, dense.landmarks_px, image_size=resolution)
        priority_map = build_eye_mouth_priority_mask(
            aligned_478, image_size=resolution, eye_mouth_weight=eye_mouth_weight
        )
        oval_fallback = build_oval_face_mask_from_478(aligned_478, image_size=resolution)
        yaw, pitch, roll = dense.yaw_deg, dense.pitch_deg, dense.roll_deg
        mouth_open, smile, blink = dense.mouth_open, dense.smile_score, dense.eye_blink
        used_dense = True
    else:
        aligned_bgr, M = align_face_5pt(frame_bgr, kps_5pt, image_size=resolution)
        priority_map = np.ones((resolution, resolution), dtype=np.float32)
        oval_fallback = None
        yaw, pitch, roll = _fallback_pose_from_5pt(kps_5pt)
        mouth_open, smile, blink = 0.0, 0.0, 0.0
        used_dense = False

    xseg_mask = xseg_compositor.build_soft_mask(aligned_bgr)
    if parser.is_loaded:
        final_mask = parser.build_semantic_face_mask(aligned_bgr, xseg_mask=xseg_mask)
    elif oval_fallback is not None:
        final_mask = np.clip(oval_fallback * xseg_mask, 0.0, 1.0)
    else:
        final_mask = xseg_mask

    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    prio_dir = out_dir / "priority_masks"
    for d in (img_dir, mask_dir, prio_dir):
        d.mkdir(parents=True, exist_ok=True)

    fname = f"{sample_stem}.png"
    cv2.imwrite(str(img_dir / fname), aligned_bgr)
    cv2.imwrite(str(mask_dir / fname), np.clip(final_mask * 255.0, 0, 255).astype(np.uint8))
    # Store priority weight linearly encoded in uint8: weight = 1.0 + (val / 255.0) * (max_weight - 1.0)
    max_w = max(2.0, float(eye_mouth_weight))
    prio_norm = np.clip((priority_map - 1.0) / (max_w - 1.0), 0.0, 1.0)
    cv2.imwrite(str(prio_dir / fname), np.clip(prio_norm * 255.0, 0, 255).astype(np.uint8))

    mean_luma = float(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY).mean())
    sharpness = compute_laplacian_sharpness(aligned_bgr)
    cluster_id = assign_pose_expression_cluster(yaw, pitch, mouth_open, smile)
    return {
        "stem": sample_stem,
        "image": f"images/{fname}",
        "mask": f"masks/{fname}",
        "priority_mask": f"priority_masks/{fname}",
        "used_478_dense": used_dense,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "mouth_open": round(mouth_open, 4),
        "smile_score": round(smile, 4),
        "eye_blink": round(blink, 4),
        "frontality": round(compute_frontality_score(kps_5pt), 4),
        "mean_luma": round(mean_luma, 1),
        "sharpness": round(sharpness, 2),
        "cluster_id": cluster_id,
        "affine_matrix": [[round(float(x), 6) for x in row] for row in M.tolist()],
    }


def extract_dense_source_faceset(
    workspace: WorkspaceManager,
    project_id: str,
    source_dataset_id: str,
    detector: _DetectorLike,
    *,
    resolution: Literal[192, 256, 384] = 256,
    eye_mouth_weight: float = 3.0,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    landmarker: _LandmarkerLike | None = None,
    parser: BiSeNetFaceParser | None = None,
) -> Path:
    """Build dense aligned source training faceset (`dense_facesets/src_<dataset_id>/`)."""
    sdir = workspace.source_dataset_dir(project_id, source_dataset_id)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {sdir}")

    reg = ModelRegistry(workspace.models_dir)
    providers = resolve_onnx_providers(device)
    active_parser = parser or BiSeNetFaceParser()
    if not active_parser.is_loaded:
        bp = reg.model_path("bisenet_resnet_34")
        if bp.is_file():
            active_parser.load(providers, bp)

    xseg = FaceCompositor(use_occlusion_mask=True, color_transfer=False)
    xp = reg.model_path("face_occluder")
    if xp.is_file():
        xseg.load_occluder(providers, xp)

    active_lm = landmarker
    if active_lm is None and reg.model_path("face_landmarker").is_file():
        active_lm = DenseFaceLandmarker(reg, auto_download=False)

    out_dir = workspace.dense_facesets_dir(project_id) / f"src_{source_dataset_id}_{resolution}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect photos + extract frames from ALL source reference videos (even if local audit was skipped)
    candidate_imgs = sorted(
        p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    video_paths, vid_frames = ensure_source_video_frames_extracted(sdir)
    candidate_imgs.extend(vid_frames)

    samples: list[dict] = []
    cluster_counts: dict[int, int] = defaultdict(int)
    for idx, img_path in enumerate(candidate_imgs):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        faces = detector.detect(bgr)
        if not faces:
            continue
        best = max(faces, key=lambda f: f.det_score * float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
        entry = _save_dense_sample(
            out_dir,
            f"src_{idx:05d}",
            bgr,
            best.bbox,
            best.kps,
            resolution=resolution,
            eye_mouth_weight=eye_mouth_weight,
            landmarker=active_lm,
            parser=active_parser,
            xseg_compositor=xseg,
        )
        entry["source_file"] = img_path.name
        cluster_counts[int(entry["cluster_id"])] += 1
        samples.append(entry)

    meta_path = out_dir / "dense_meta.json"
    atomic_write_json(
        meta_path,
        {
            "project_id": project_id,
            "kind": "source",
            "source_dataset_id": source_dataset_id,
            "resolution": resolution,
            "eye_mouth_weight": eye_mouth_weight,
            "video_count": len(video_paths),
            "video_filenames": [vp.name for vp in video_paths],
            "count": len(samples),
            "cluster_counts": {str(k): v for k, v in sorted(cluster_counts.items())},
            "samples": samples,
        },
    )
    return out_dir


ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


def extract_dense_target_faceset(
    workspace: WorkspaceManager,
    project_id: str,
    track_id: int,
    *,
    trim_window: TrimWindow | None = None,
    resolution: Literal[192, 256, 384] = 256,
    eye_mouth_weight: float = 3.0,
    sample_every_n: int = 1,
    max_samples: int = 3600,
    min_det_score: float = 0.50,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    landmarker: _LandmarkerLike | None = None,
    parser: BiSeNetFaceParser | None = None,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Extract dense aligned target faceset for a Track ID, enforcing the <= 5-minute V2 cap."""
    manifest = workspace.load_project(project_id)
    start_frame, end_frame = validate_v2_duration_or_trim(manifest.video, trim_window)
    video_path = workspace.resolve_project_path(project_id, manifest.video.relative_path)
    chunk_paths = sorted(workspace.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    if not chunk_paths:
        raise RuntimeError("Stage 1 tracking data not found; run Stage 1 first.")

    edits = workspace.load_edits(project_id)
    resolver = TrackResolver(edits)

    frames_for_track: dict[int, FrameRecord] = {}
    for raw_rec in iter_chunk_records(chunk_paths):
        if raw_rec.frame_idx < start_frame or raw_rec.frame_idx >= end_frame:
            continue
        rec = resolver.resolve_frame(raw_rec, drop_ignored=True)
        matched = [f for f in rec.faces if f.track_id == track_id and f.det_score >= min_det_score]
        if matched:
            frames_for_track[rec.frame_idx] = rec.model_copy(update={"faces": matched[:1]})

    reg = ModelRegistry(workspace.models_dir)
    providers = resolve_onnx_providers(device)
    active_parser = parser or BiSeNetFaceParser()
    if not active_parser.is_loaded:
        bp = reg.model_path("bisenet_resnet_34")
        if bp.is_file():
            active_parser.load(providers, bp)

    xseg = FaceCompositor(use_occlusion_mask=True, color_transfer=False)
    xp = reg.model_path("face_occluder")
    if xp.is_file():
        xseg.load_occluder(providers, xp)

    active_lm = landmarker
    if active_lm is None and reg.model_path("face_landmarker").is_file():
        active_lm = DenseFaceLandmarker(reg, auto_download=False)

    out_dir = workspace.dense_facesets_dir(project_id) / f"dst_track_{track_id}_{resolution}"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict] = []
    cluster_counts: dict[int, int] = defaultdict(int)
    seen = 0
    span_frames = max(1, end_frame - start_frame)

    for df in iter_video_frames(
        video_path, start_frame=start_frame, end_frame=end_frame, fps_hint=manifest.video.fps
    ):
        rec = frames_for_track.get(df.frame_idx)
        if rec is None:
            continue
        if seen % max(1, sample_every_n) != 0:
            seen += 1
            continue
        seen += 1
        if len(samples) >= max_samples:
            break

        face = rec.faces[0]
        kps_5pt = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
        entry = _save_dense_sample(
            out_dir,
            f"frame_{df.frame_idx:06d}",
            df.bgr,
            face.bbox,
            kps_5pt,
            resolution=resolution,
            eye_mouth_weight=eye_mouth_weight,
            landmarker=active_lm,
            parser=active_parser,
            xseg_compositor=xseg,
        )
        entry["frame_idx"] = df.frame_idx
        entry["pts_sec"] = rec.pts_sec
        entry["det_score"] = face.det_score
        cluster_counts[int(entry["cluster_id"])] += 1
        samples.append(entry)

        if progress_cb and len(samples) % 25 == 0:
            pct = min(0.95, (df.frame_idx - start_frame + 1) / span_frames)
            progress_cb(
                pct,
                1,
                1,
                df.frame_idx - start_frame + 1,
                span_frames,
                0.0,
                f"Extracting dense target faceset ({len(samples)} frames)",
            )

    meta_path = out_dir / "dense_meta.json"
    atomic_write_json(
        meta_path,
        {
            "project_id": project_id,
            "kind": "target",
            "track_id": track_id,
            "label": resolver.label_for(track_id),
            "resolution": resolution,
            "eye_mouth_weight": eye_mouth_weight,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "count": len(samples),
            "cluster_counts": {str(k): v for k, v in sorted(cluster_counts.items())},
            "samples": samples,
        },
    )
    return out_dir
