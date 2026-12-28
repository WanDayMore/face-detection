"""V5.1 ₱0 Local CPU Face Compatibility Analyzer, 8-Criterion Anthropometric Scorer & Wireframe Renderer."""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np

from face_pipeline.stage1.detector import DetectedFace, compute_frontality_score
from face_pipeline.stage1.edits import TrackResolver, iter_chunk_records
from face_pipeline.stage2.reference_fusion import IMAGE_EXTENSIONS
from face_pipeline.storage.schemas import (
    CompatibilityCriterionScore,
    CompatibilityDirection,
    CompatibilityGrade,
    CompatibilityMitigation,
    FaceCompatibilityReport,
)
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_bytes
from face_pipeline.video.reader import iter_video_frames

from .dataset_builder import VIDEO_EXTENSIONS
from .landmarker import (
    FACE_OVAL_POLY,
    LEFT_BROW_POLY,
    LEFT_EYE_POLY,
    OUTER_LIPS_POLY,
    RIGHT_BROW_POLY,
    RIGHT_EYE_POLY,
    DenseLandmarksResult,
)

logger = logging.getLogger(__name__)

# Nose & inner-lip contours for canonical 512x512 wireframe rendering
NOSE_BRIDGE_POLY = (168, 6, 197, 195, 5, 4, 1)
NOSE_BASE_POLY = (129, 98, 97, 2, 326, 327, 358)
INNER_LIPS_POLY = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)

# Similarity-transform anchor indices (left temple, right temple, nasal bridge) for skull-normalized wireframe.
# Anchoring strictly on outer skull width + nasal bridge preserves true relative eye/nose/mouth/jaw ratios.
CANONICAL_ANCHOR_INDICES: tuple[int, ...] = (234, 454, 168)
CANONICAL_ANCHOR_TEMPLATE_512 = np.array(
    [
        [126.0, 240.0],  # 234: left bizygomatic temple
        [386.0, 240.0],  # 454: right bizygomatic temple
        [256.0, 204.0],  # 168: nasal bridge midline
    ],
    dtype=np.float32,
)

# Cheek & forehead skin patch landmarks for CIELAB skin-tone / lighting analysis
SKIN_PATCH_INDICES: tuple[int, ...] = (50, 101, 118, 280, 330, 347, 10, 151)


class _DetectorLike(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]: ...


class _LandmarkerLike(Protocol):
    def detect_in_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray | list[float] | None = None,
    ) -> DenseLandmarksResult | None: ...


@dataclass
class FacialSampleProfile:
    """Scale-invariant 478-pt anthropometric ratios, CIELAB skin stats, pose & canonical shape for one sample."""

    # Criterion 1: Eye-to-face & palpebral aperture
    eye_aspect_ratio: float
    eye_height_to_face_height: float
    eye_width_to_face_width: float
    intercanthal_ratio: float
    # Criterion 2: Face aspect ratio & skull taper
    face_height_to_width: float
    upper_to_lower_width: float
    # Criterion 3: Vertical facial thirds
    mid_face_ratio: float
    lower_face_ratio: float
    philtrum_ratio: float
    # Criterion 4: Jaw & chin silhouette
    jaw_to_cheek_ratio: float
    chin_angle_deg: float
    # Criterion 5: Nose proportions
    nose_width_to_intercanthal: float
    nose_length_to_face_height: float
    # Criterion 6: Mouth & lip proportions
    mouth_width_to_face_width: float
    lip_fullness_ratio: float
    # Criterion 7: Eyebrow-to-eye geometry
    brow_eye_gap_ratio: float
    # Criterion 8: Skin CIELAB (L* in 0..100, a* & b* centered at 0) + pose
    skin_lab: tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    mouth_open: float
    smile_score: float
    eye_blink: float
    is_strict_neutral: bool
    quality_score: float
    canonical_pts_512: np.ndarray  # shape (478, 2) float32
    thumb_bgr: np.ndarray | None = field(default=None, repr=False)


def _dist2d(pts: np.ndarray, idx_a: int, idx_b: int) -> float:
    return float(np.linalg.norm(pts[idx_a, :2] - pts[idx_b, :2]))


def _angle_deg(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    v1 = (a - vertex).astype(np.float64)
    v2 = (b - vertex).astype(np.float64)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 120.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def _normalize_to_canonical_512(landmarks_px: np.ndarray) -> np.ndarray:
    """Map `(478, 2+)` face landmarks onto a skull-width-normalized 512x512 similarity space."""
    pts = np.asarray(landmarks_px[:, :2], dtype=np.float32)
    src = pts[list(CANONICAL_ANCHOR_INDICES), :2].astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, CANONICAL_ANCHOR_TEMPLATE_512, method=cv2.LMEDS)
    if M is None:
        # Analytic similarity fallback from left/right temples
        p_l, p_r = pts[234], pts[454]
        vec = p_r - p_l
        span = max(1e-3, float(np.linalg.norm(vec)))
        scale = 260.0 / span
        angle = -math.atan2(float(vec[1]), float(vec[0]))
        c, s = math.cos(angle) * scale, math.sin(angle) * scale
        mid = 0.5 * (p_l + p_r)
        M = np.array(
            [
                [c, -s, 256.0 - (c * mid[0] - s * mid[1])],
                [s, c, 240.0 - (s * mid[0] + c * mid[1])],
            ],
            dtype=np.float32,
        )
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    hom = np.concatenate([pts, ones], axis=1)
    return (hom @ M.T).astype(np.float32)


def _sample_skin_lab(frame_bgr: np.ndarray | None, landmarks_px: np.ndarray) -> tuple[float, float, float]:
    """Sample median CIELAB `(L* 0..100, a* -128..127, b* -128..127)` across cheek & forehead patches."""
    if frame_bgr is None or frame_bgr.size == 0:
        return (65.0, 12.0, 16.0)
    h, w = frame_bgr.shape[:2]
    patches: list[np.ndarray] = []
    face_w = max(8.0, _dist2d(landmarks_px, 234, 454))
    radius = max(2, min(12, round(face_w * 0.04)))
    for idx in SKIN_PATCH_INDICES:
        cx = round(float(landmarks_px[idx, 0]))
        cy = round(float(landmarks_px[idx, 1]))
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(w, cx + radius + 1)
        y2 = min(h, cy + radius + 1)
        if x2 > x1 and y2 > y1:
            patches.append(frame_bgr[y1:y2, x1:x2].reshape(-1, 3))
    if not patches:
        return (65.0, 12.0, 16.0)
    bgr_pixels = np.concatenate(patches, axis=0)
    lab_u8 = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    l_star = float(np.median(lab_u8[:, 0])) * (100.0 / 255.0)
    a_star = float(np.median(lab_u8[:, 1])) - 128.0
    b_star = float(np.median(lab_u8[:, 2])) - 128.0
    return (round(l_star, 2), round(a_star, 2), round(b_star, 2))


def _crop_face_thumb(frame_bgr: np.ndarray | None, landmarks_px: np.ndarray, size: int = 120) -> np.ndarray | None:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    xs = landmarks_px[:, 0]
    ys = landmarks_px[:, 1]
    x1, x2 = float(np.min(xs)), float(np.max(xs))
    y1, y2 = float(np.min(ys)), float(np.max(ys))
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * 1.45
    half = 0.5 * side
    ix1 = max(0, round(cx - half))
    iy1 = max(0, round(cy - half))
    ix2 = min(w, round(cx + half))
    iy2 = min(h, round(cy + half))
    if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
        return None
    crop = frame_bgr[iy1:iy2, ix1:ix2]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def extract_facial_profile(
    dense: DenseLandmarksResult,
    frame_bgr: np.ndarray | None = None,
    *,
    det_score: float = 1.0,
) -> FacialSampleProfile:
    """Compute scale-invariant 478-pt anthropometric ratios, LAB skin tone, and canonical shape."""
    pts = np.asarray(dense.landmarks_px, dtype=np.float32)
    if pts.shape[0] < 468:
        raise ValueError(f"Expected >= 468 dense landmarks, got shape {pts.shape}")

    w_face = max(1e-3, _dist2d(pts, 234, 454))
    h_face = max(1e-3, _dist2d(pts, 10, 152))

    l_eye_w = _dist2d(pts, 33, 133)
    r_eye_w = _dist2d(pts, 362, 263)
    avg_eye_w = max(1e-3, 0.5 * (l_eye_w + r_eye_w))

    l_eye_h = _dist2d(pts, 159, 145)
    r_eye_h = _dist2d(pts, 386, 374)
    avg_eye_h = max(1e-3, 0.5 * (l_eye_h + r_eye_h))

    intercanthal = max(1e-3, _dist2d(pts, 133, 362))
    eye_aspect_ratio = avg_eye_h / avg_eye_w
    eye_height_to_face_height = avg_eye_h / h_face
    eye_width_to_face_width = avg_eye_w / w_face
    intercanthal_ratio = intercanthal / avg_eye_w

    upper_cheek_w = _dist2d(pts, 127, 356)
    jaw_w = max(1e-3, _dist2d(pts, 172, 397))
    face_height_to_width = h_face / w_face
    upper_to_lower_width = upper_cheek_w / jaw_w

    brow_mid = 0.5 * (pts[105, :2] + pts[334, :2])
    nose_tip = pts[1, :2]
    chin = pts[152, :2]
    upper_lip = pts[0, :2]
    brow_to_chin = max(1e-3, float(np.linalg.norm(chin - brow_mid)))
    mid_face_ratio = float(np.linalg.norm(nose_tip - brow_mid)) / brow_to_chin
    lower_face_dist = max(1e-3, float(np.linalg.norm(chin - nose_tip)))
    lower_face_ratio = lower_face_dist / brow_to_chin
    philtrum_ratio = float(np.linalg.norm(upper_lip - nose_tip)) / lower_face_dist

    jaw_to_cheek_ratio = jaw_w / w_face
    chin_angle_deg = _angle_deg(pts[172, :2], pts[152, :2], pts[397, :2])

    nose_w = _dist2d(pts, 129, 358)
    nose_len = _dist2d(pts, 168, 1)
    nose_width_to_intercanthal = nose_w / intercanthal
    nose_length_to_face_height = nose_len / h_face

    mouth_w = max(1e-3, _dist2d(pts, 61, 291))
    lip_h = _dist2d(pts, 0, 17)
    mouth_width_to_face_width = mouth_w / w_face
    lip_fullness_ratio = lip_h / mouth_w

    brow_eye_gap = 0.5 * (_dist2d(pts, 105, 159) + _dist2d(pts, 334, 386))
    brow_eye_gap_ratio = brow_eye_gap / avg_eye_h

    is_strict_neutral = (
        abs(dense.yaw_deg) <= 15.0
        and abs(dense.pitch_deg) <= 12.0
        and dense.eye_blink < 0.22
        and dense.mouth_open < 0.14
        and dense.smile_score < 0.30
    )

    frontality = max(0.0, 1.0 - (abs(dense.yaw_deg) / 45.0) - (abs(dense.pitch_deg) / 35.0))
    neutrality = max(0.0, 1.0 - dense.eye_blink - dense.mouth_open - 0.5 * dense.smile_score)
    quality_score = float(det_score) * (0.55 * frontality + 0.45 * neutrality)

    canonical_512 = _normalize_to_canonical_512(pts)
    skin_lab = _sample_skin_lab(frame_bgr, pts)
    thumb = _crop_face_thumb(frame_bgr, pts) if frame_bgr is not None else None

    return FacialSampleProfile(
        eye_aspect_ratio=eye_aspect_ratio,
        eye_height_to_face_height=eye_height_to_face_height,
        eye_width_to_face_width=eye_width_to_face_width,
        intercanthal_ratio=intercanthal_ratio,
        face_height_to_width=face_height_to_width,
        upper_to_lower_width=upper_to_lower_width,
        mid_face_ratio=mid_face_ratio,
        lower_face_ratio=lower_face_ratio,
        philtrum_ratio=philtrum_ratio,
        jaw_to_cheek_ratio=jaw_to_cheek_ratio,
        chin_angle_deg=chin_angle_deg,
        nose_width_to_intercanthal=nose_width_to_intercanthal,
        nose_length_to_face_height=nose_length_to_face_height,
        mouth_width_to_face_width=mouth_width_to_face_width,
        lip_fullness_ratio=lip_fullness_ratio,
        brow_eye_gap_ratio=brow_eye_gap_ratio,
        skin_lab=skin_lab,
        yaw_deg=float(dense.yaw_deg),
        pitch_deg=float(dense.pitch_deg),
        roll_deg=float(dense.roll_deg),
        mouth_open=float(dense.mouth_open),
        smile_score=float(dense.smile_score),
        eye_blink=float(dense.eye_blink),
        is_strict_neutral=is_strict_neutral,
        quality_score=quality_score,
        canonical_pts_512=canonical_512,
        thumb_bgr=thumb,
    )


def _select_neutral_subset(profiles: list[FacialSampleProfile]) -> tuple[list[FacialSampleProfile], bool]:
    """Return `(selected_profiles, used_relaxed_fallback)` prioritizing strict neutral frontal frames."""
    strict = [p for p in profiles if p.is_strict_neutral]
    if len(strict) >= 3:
        return strict, False
    if strict and len(profiles) <= 5:
        # In quick 1-5 photo screening, 1-2 strict neutral photos are already reliable
        return strict, False
    relaxed = [
        p
        for p in profiles
        if abs(p.yaw_deg) <= 25.0 and abs(p.pitch_deg) <= 18.0 and p.eye_blink < 0.38
    ]
    if relaxed:
        return relaxed, True
    return profiles, True


def _relative_delta(ref_val: float, tgt_val: float) -> float:
    denom = max(1e-6, 0.5 * (abs(ref_val) + abs(tgt_val)))
    return abs(ref_val - tgt_val) / denom


def _signed_pct(ref_val: float, tgt_val: float) -> float:
    if abs(tgt_val) < 1e-6:
        return 0.0
    return ((ref_val - tgt_val) / abs(tgt_val)) * 100.0


def _exp_score(rel_delta: float, tolerance: float) -> float:
    val = 100.0 * math.exp(-((max(0.0, rel_delta) / max(1e-6, tolerance)) ** 1.35))
    return float(np.clip(val, 0.0, 100.0))


def _status_for_score(score: float) -> Literal["good", "warn", "risk"]:
    if score >= 75.0:
        return "good"
    if score >= 58.0:
        return "warn"
    return "risk"


def _median_attr(profiles: list[FacialSampleProfile], attr: str) -> float:
    return float(np.median([getattr(p, attr) for p in profiles]))


def _pose_overlap_score(
    ref_all: list[FacialSampleProfile],
    tgt_all: list[FacialSampleProfile],
) -> float:
    """Measure what fraction of target yaw/pitch range is covered by the source dataset."""
    if len(ref_all) < 4 or len(tgt_all) < 4:
        return 80.0
    ref_yaws = [p.yaw_deg for p in ref_all]
    tgt_yaws = [p.yaw_deg for p in tgt_all]
    r_min, r_max = min(ref_yaws) - 5.0, max(ref_yaws) + 5.0
    covered = sum(1 for y in tgt_yaws if r_min <= y <= r_max) / float(len(tgt_yaws))
    return float(np.clip(covered * 100.0, 20.0, 100.0))


def _pick_df_pretrained_key(available_pretrained: list[dict[str, object]] | None) -> tuple[str | None, bool, str]:
    """Select the best DF-UD / DF-UDT pretrained model key.

    Priority order:
    1. Installed Whole-Face (`wf`) DF-* pretrained base (prefer 320px > 256px > 224px > 384px).
    2. Installed Full-Face (`f`) DF-* pretrained base (e.g., `dfl_df_256_f`).
    3. Any other installed DF-* pretrained base.
    4. Downloadable built-in catalog DF-* base (e.g., `dfl_df_256_f`, zero-login HF download).

    Returns `(key_or_none, is_installed, face_type)`.
    """
    if not available_pretrained:
        return None, False, "wf"

    res_rank = {320: 0, 256: 1, 224: 2, 192: 3, 384: 4}
    candidates: list[tuple[tuple[int, int, int], str, bool, str]] = []
    for item in available_pretrained:
        archi = str(item.get("archi") or "").lower()
        key = str(item.get("key") or "").strip()
        if not key or not archi.startswith("df"):
            continue
        if "installed" in item:
            installed = bool(item.get("installed"))
        elif "present" in item:
            installed = bool(item.get("present"))
        else:
            installed = False
        source = str(item.get("source") or "").lower()
        face_type = str(item.get("face_type") or "wf").lower()
        try:
            res_val = int(item.get("resolution") or 256)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            res_val = 256

        if installed:
            tier = 0 if face_type == "wf" else (1 if face_type == "f" else 2)
        elif source == "catalog":
            tier = 3 if face_type == "wf" else 4
        else:
            continue

        candidates.append(((tier, res_rank.get(res_val, 5), 0 if source == "custom" else 1), key, installed, face_type))

    if not candidates:
        return None, False, "wf"
    candidates.sort(key=lambda x: x[0])
    _, best_key, best_installed, best_ft = candidates[0]
    return best_key, best_installed, best_ft


def score_compatibility_profiles(
    ref_profiles: list[FacialSampleProfile],
    tgt_profiles: list[FacialSampleProfile],
    *,
    mode: Literal["source_dataset", "quick_candidate"] = "source_dataset",
    available_pretrained: list[dict[str, object]] | None = None,
) -> tuple[
    float,
    CompatibilityGrade,
    str,
    list[CompatibilityCriterionScore],
    list[str],
    CompatibilityMitigation,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    int,
    int,
]:
    """Score 8 anthropometric & visual compatibility criteria from extracted Reference & Target profiles."""
    if not ref_profiles:
        raise ValueError("No usable faces with 478-point landmarks were detected in the Reference photos/dataset.")
    if not tgt_profiles:
        raise ValueError("No usable faces with 478-point landmarks were detected in the Target track/photos.")

    ref_sel, ref_relaxed = _select_neutral_subset(ref_profiles)
    tgt_sel, tgt_relaxed = _select_neutral_subset(tgt_profiles)

    warnings: list[str] = []
    if ref_relaxed:
        warnings.append(
            "Reference had fewer than 3 strictly neutral frontal faces (non-blinking, closed mouth, |yaw| <= 15°); "
            "relaxed pose/expression samples were used, which may slightly widen ratio uncertainty."
        )
    if tgt_relaxed:
        warnings.append(
            "Target had fewer than 3 strictly neutral frontal frames; relaxed samples were used for ratio estimation."
        )
    if mode == "quick_candidate" and len(ref_profiles) < 2:
        warnings.append(
            "Only 1 reference photo was analyzed. Uploading 2–5 neutral frontal photos gives a more stable anatomical median."
        )

    # --- Criterion 1: Eye-to-Face Ratio & Palpebral Aperture (22%) ---
    r_ear, t_ear = _median_attr(ref_sel, "eye_aspect_ratio"), _median_attr(tgt_sel, "eye_aspect_ratio")
    r_eh, t_eh = _median_attr(ref_sel, "eye_height_to_face_height"), _median_attr(tgt_sel, "eye_height_to_face_height")
    r_ew, t_ew = _median_attr(ref_sel, "eye_width_to_face_width"), _median_attr(tgt_sel, "eye_width_to_face_width")
    r_ic, t_ic = _median_attr(ref_sel, "intercanthal_ratio"), _median_attr(tgt_sel, "intercanthal_ratio")

    eye_score = (
        0.45 * _exp_score(_relative_delta(r_ear, t_ear), 0.28)
        + 0.25 * _exp_score(_relative_delta(r_eh, t_eh), 0.26)
        + 0.15 * _exp_score(_relative_delta(r_ew, t_ew), 0.20)
        + 0.15 * _exp_score(_relative_delta(r_ic, t_ic), 0.25)
    )
    eye_pct = _signed_pct(r_ear, t_ear)
    eye_dir: CompatibilityDirection = (
        "match" if abs(eye_pct) < 8.0 else ("ref_smaller" if eye_pct < 0 else "ref_larger")
    )
    if eye_dir == "ref_smaller":
        eye_expl = (
            f"Reference eyes are {abs(eye_pct):.0f}% narrower vertically (H/W {r_ear:.2f} vs Target {t_ear:.2f}). "
            + (
                "LIAE-UDT will noticeably enlarge the reference's eyes toward the target's sockets (high third-person risk)."
                if eye_score < 65
                else "Slight eye-aperture difference; LIAE-UDT will adapt mildly."
            )
        )
    elif eye_dir == "ref_larger":
        eye_expl = (
            f"Reference eyes are {abs(eye_pct):.0f}% taller vertically (H/W {r_ear:.2f} vs Target {t_ear:.2f}). "
            + (
                "LIAE-UDT will compress the reference's eyes into the target's smaller sockets, altering likeness."
                if eye_score < 65
                else "Minor eye-aperture difference; blends cleanly."
            )
        )
    else:
        eye_expl = f"Eye shape and spacing align closely (H/W {r_ear:.2f} vs {t_ear:.2f}; gap {r_ic:.2f}× vs {t_ic:.2f}×)."

    # --- Criterion 2: Face Aspect Ratio & Skull Width/Height (18%) ---
    r_fhw, t_fhw = _median_attr(ref_sel, "face_height_to_width"), _median_attr(tgt_sel, "face_height_to_width")
    r_ulw, t_ulw = _median_attr(ref_sel, "upper_to_lower_width"), _median_attr(tgt_sel, "upper_to_lower_width")
    face_aspect_score = 0.70 * _exp_score(_relative_delta(r_fhw, t_fhw), 0.18) + 0.30 * _exp_score(
        _relative_delta(r_ulw, t_ulw), 0.22
    )
    fhw_pct = _signed_pct(r_fhw, t_fhw)
    face_dir: CompatibilityDirection = (
        "match" if abs(fhw_pct) < 6.0 else ("ref_longer" if fhw_pct > 0 else "ref_shorter")
    )
    if face_dir == "ref_longer":
        face_expl = f"Reference face is {abs(fhw_pct):.0f}% longer/narrower (H/W {r_fhw:.2f} vs {t_fhw:.2f}); LIAE may widen/shorten the reference skull."
    elif face_dir == "ref_shorter":
        face_expl = f"Reference face is {abs(fhw_pct):.0f}% shorter/wider (H/W {r_fhw:.2f} vs {t_fhw:.2f}); LIAE may elongate the reference face."
    else:
        face_expl = f"Overall facial height-to-width ratio matches well ({r_fhw:.2f} vs {t_fhw:.2f})."

    # --- Criterion 3: Vertical Facial Thirds (15%) ---
    r_mid, t_mid = _median_attr(ref_sel, "mid_face_ratio"), _median_attr(tgt_sel, "mid_face_ratio")
    r_low, t_low = _median_attr(ref_sel, "lower_face_ratio"), _median_attr(tgt_sel, "lower_face_ratio")
    r_phi, t_phi = _median_attr(ref_sel, "philtrum_ratio"), _median_attr(tgt_sel, "philtrum_ratio")
    thirds_score = (
        0.45 * _exp_score(_relative_delta(r_mid, t_mid), 0.15)
        + 0.35 * _exp_score(_relative_delta(r_low, t_low), 0.15)
        + 0.20 * _exp_score(_relative_delta(r_phi, t_phi), 0.25)
    )
    mid_pct = _signed_pct(r_mid, t_mid)
    thirds_dir: CompatibilityDirection = (
        "match" if abs(mid_pct) < 6.0 else ("ref_longer" if mid_pct > 0 else "ref_shorter")
    )
    thirds_expl = (
        f"Vertical eye-nose-chin balance matches closely (mid-face {r_mid * 100:.0f}% vs {t_mid * 100:.0f}%)."
        if thirds_dir == "match"
        else f"Mid-face proportion differs by {abs(mid_pct):.0f}% ({r_mid * 100:.0f}% vs {t_mid * 100:.0f}%), shifting nose/mouth height."
    )

    # --- Criterion 4: Jaw & Chin Silhouette — Asymmetric Directional Penalty (12%) ---
    r_jaw, t_jaw = _median_attr(ref_sel, "jaw_to_cheek_ratio"), _median_attr(tgt_sel, "jaw_to_cheek_ratio")
    r_chin, t_chin = _median_attr(ref_sel, "chin_angle_deg"), _median_attr(tgt_sel, "chin_angle_deg")
    jaw_signed_delta = r_jaw - t_jaw
    jaw_rel = _relative_delta(r_jaw, t_jaw)
    # Asymmetric risk: narrower ref jaw can be cleanly recovered via V3 LaMa jaw inpainting; wider ref jaw clips against hair/neck
    jaw_eff_rel = jaw_rel * (0.75 if jaw_signed_delta < 0 else 1.25)
    jaw_score = 0.70 * _exp_score(jaw_eff_rel, 0.16) + 0.30 * _exp_score(_relative_delta(r_chin, t_chin), 0.18)
    jaw_pct = _signed_pct(r_jaw, t_jaw)
    jaw_dir: CompatibilityDirection = (
        "match" if abs(jaw_pct) < 5.0 else ("ref_narrower" if jaw_pct < 0 else "ref_wider")
    )
    if jaw_dir == "ref_narrower":
        jaw_expl = (
            f"Reference jaw is {abs(jaw_pct):.0f}% narrower than Target ({r_jaw:.2f} vs {t_jaw:.2f}) — "
            "fixable cleanly with Stage 2 LaMa jaw inpainting (increase dilate margin to 12–16px)."
        )
    elif jaw_dir == "ref_wider":
        jaw_expl = (
            f"Reference jaw is {abs(jaw_pct):.0f}% wider than Target ({r_jaw:.2f} vs {t_jaw:.2f}) — "
            "higher risk because target neck/hair cannot be expanded outward without visible mask clipping."
        )
    else:
        jaw_expl = f"Jaw taper and chin angle align cleanly ({r_jaw:.2f} vs {t_jaw:.2f}, chin {r_chin:.0f}° vs {t_chin:.0f}°)."

    # --- Criterion 5: Nose Proportions (10%) ---
    r_nw, t_nw = _median_attr(ref_sel, "nose_width_to_intercanthal"), _median_attr(tgt_sel, "nose_width_to_intercanthal")
    r_nl, t_nl = _median_attr(ref_sel, "nose_length_to_face_height"), _median_attr(tgt_sel, "nose_length_to_face_height")
    nose_score = 0.55 * _exp_score(_relative_delta(r_nw, t_nw), 0.28) + 0.45 * _exp_score(
        _relative_delta(r_nl, t_nl), 0.22
    )
    nw_pct = _signed_pct(r_nw, t_nw)
    nose_dir: CompatibilityDirection = (
        "match" if abs(nw_pct) < 10.0 else ("ref_narrower" if nw_pct < 0 else "ref_wider")
    )
    nose_expl = (
        f"Nose width and bridge length match closely (width {r_nw:.2f}× vs {t_nw:.2f}× eye gap)."
        if nose_dir == "match"
        else f"Reference nose width is {abs(nw_pct):.0f}% {'narrower' if nw_pct < 0 else 'wider'} relative to eye gap ({r_nw:.2f}× vs {t_nw:.2f}×)."
    )

    # --- Criterion 6: Mouth & Lip Proportions (8%) ---
    r_mw, t_mw = _median_attr(ref_sel, "mouth_width_to_face_width"), _median_attr(tgt_sel, "mouth_width_to_face_width")
    r_lip, t_lip = _median_attr(ref_sel, "lip_fullness_ratio"), _median_attr(tgt_sel, "lip_fullness_ratio")
    mouth_score = 0.55 * _exp_score(_relative_delta(r_mw, t_mw), 0.22) + 0.45 * _exp_score(
        _relative_delta(r_lip, t_lip), 0.35
    )
    mw_pct = _signed_pct(r_mw, t_mw)
    mouth_dir: CompatibilityDirection = (
        "match" if abs(mw_pct) < 8.0 else ("ref_smaller" if mw_pct < 0 else "ref_larger")
    )
    mouth_expl = (
        f"Resting mouth width and lip fullness align well ({r_mw:.2f} vs {t_mw:.2f} of face width)."
        if mouth_dir == "match"
        else f"Reference mouth width differs by {abs(mw_pct):.0f}% ({r_mw:.2f} vs {t_mw:.2f} of face width)."
    )

    # --- Criterion 7: Eyebrow-to-Eye Geometry (5%) ---
    r_br, t_br = _median_attr(ref_sel, "brow_eye_gap_ratio"), _median_attr(tgt_sel, "brow_eye_gap_ratio")
    brow_score = _exp_score(_relative_delta(r_br, t_br), 0.40)
    br_pct = _signed_pct(r_br, t_br)
    brow_dir: CompatibilityDirection = (
        "match" if abs(br_pct) < 12.0 else ("ref_larger" if br_pct > 0 else "ref_smaller")
    )
    brow_expl = (
        f"Brow-to-eye clearance matches well ({r_br:.2f}× vs {t_br:.2f}× eye height)."
        if brow_dir == "match"
        else f"Brow height gap differs by {abs(br_pct):.0f}% ({r_br:.2f}× vs {t_br:.2f}×); watch forehead mask edge."
    )

    # --- Criterion 8: Skin Tone & Pose Overlap (10%) ---
    r_lab = np.median(np.array([p.skin_lab for p in ref_sel], dtype=np.float32), axis=0)
    t_lab = np.median(np.array([p.skin_lab for p in tgt_sel], dtype=np.float32), axis=0)
    delta_l = abs(float(r_lab[0] - t_lab[0]))
    delta_chroma = math.hypot(float(r_lab[1] - t_lab[1]), float(r_lab[2] - t_lab[2]))
    skin_score = 0.65 * _exp_score(delta_chroma, 22.0) + 0.35 * _exp_score(delta_l, 32.0)
    if mode == "source_dataset" and len(ref_profiles) >= 4 and len(tgt_profiles) >= 4:
        pose_ov = _pose_overlap_score(ref_profiles, tgt_profiles)
        skin_pose_score = 0.65 * skin_score + 0.35 * pose_ov
        skin_expl = (
            f"Skin undertone ΔE={delta_chroma:.1f}, exposure ΔL={delta_l:.1f}; "
            f"pose yaw overlap={pose_ov:.0f}%."
        )
    else:
        skin_pose_score = skin_score
        skin_expl = (
            f"Skin undertone ΔE={delta_chroma:.1f}, exposure ΔL={delta_l:.1f} "
            "(pose range checked once full Source Dataset is uploaded)."
        )
    skin_dir: CompatibilityDirection = "match" if (delta_chroma < 10.0 and delta_l < 15.0) else "tone_shift"

    criteria = [
        CompatibilityCriterionScore(
            key="eye_ratio",
            label="Eye-to-Face Ratio & Shape",
            weight=0.22,
            score=round(eye_score, 1),
            status=_status_for_score(eye_score),
            ref_value_summary=f"H/W {r_ear:.2f} · W {r_ew * 100:.1f}%",
            target_value_summary=f"H/W {t_ear:.2f} · W {t_ew * 100:.1f}%",
            delta_pct=round(eye_pct, 1),
            direction=eye_dir,
            explanation=eye_expl,
        ),
        CompatibilityCriterionScore(
            key="face_aspect",
            label="Face Aspect Ratio (H/W)",
            weight=0.18,
            score=round(face_aspect_score, 1),
            status=_status_for_score(face_aspect_score),
            ref_value_summary=f"H/W {r_fhw:.2f}",
            target_value_summary=f"H/W {t_fhw:.2f}",
            delta_pct=round(fhw_pct, 1),
            direction=face_dir,
            explanation=face_expl,
        ),
        CompatibilityCriterionScore(
            key="facial_thirds",
            label="Vertical Facial Thirds",
            weight=0.15,
            score=round(thirds_score, 1),
            status=_status_for_score(thirds_score),
            ref_value_summary=f"Mid {r_mid * 100:.0f}% / Low {r_low * 100:.0f}%",
            target_value_summary=f"Mid {t_mid * 100:.0f}% / Low {t_low * 100:.0f}%",
            delta_pct=round(mid_pct, 1),
            direction=thirds_dir,
            explanation=thirds_expl,
        ),
        CompatibilityCriterionScore(
            key="jaw_silhouette",
            label="Jaw & Chin Silhouette",
            weight=0.12,
            score=round(jaw_score, 1),
            status=_status_for_score(jaw_score),
            ref_value_summary=f"Taper {r_jaw:.2f} · {r_chin:.0f}°",
            target_value_summary=f"Taper {t_jaw:.2f} · {t_chin:.0f}°",
            delta_pct=round(jaw_pct, 1),
            direction=jaw_dir,
            explanation=jaw_expl,
        ),
        CompatibilityCriterionScore(
            key="nose_ratio",
            label="Nose Proportions",
            weight=0.10,
            score=round(nose_score, 1),
            status=_status_for_score(nose_score),
            ref_value_summary=f"W {r_nw:.2f}× · L {r_nl * 100:.0f}%",
            target_value_summary=f"W {t_nw:.2f}× · L {t_nl * 100:.0f}%",
            delta_pct=round(nw_pct, 1),
            direction=nose_dir,
            explanation=nose_expl,
        ),
        CompatibilityCriterionScore(
            key="mouth_ratio",
            label="Mouth & Lip Proportions",
            weight=0.08,
            score=round(mouth_score, 1),
            status=_status_for_score(mouth_score),
            ref_value_summary=f"W {r_mw * 100:.0f}% · H/W {r_lip:.2f}",
            target_value_summary=f"W {t_mw * 100:.0f}% · H/W {t_lip:.2f}",
            delta_pct=round(mw_pct, 1),
            direction=mouth_dir,
            explanation=mouth_expl,
        ),
        CompatibilityCriterionScore(
            key="brow_geometry",
            label="Brow-to-Eye Geometry",
            weight=0.05,
            score=round(brow_score, 1),
            status=_status_for_score(brow_score),
            ref_value_summary=f"{r_br:.2f}× eye H",
            target_value_summary=f"{t_br:.2f}× eye H",
            delta_pct=round(br_pct, 1),
            direction=brow_dir,
            explanation=brow_expl,
        ),
        CompatibilityCriterionScore(
            key="skin_and_pose",
            label="Skin Tone & Pose Overlap",
            weight=0.10,
            score=round(skin_pose_score, 1),
            status=_status_for_score(skin_pose_score),
            ref_value_summary=f"L{r_lab[0]:.0f} a{r_lab[1]:+.0f} b{r_lab[2]:+.0f}",
            target_value_summary=f"L{t_lab[0]:.0f} a{t_lab[1]:+.0f} b{t_lab[2]:+.0f}",
            delta_pct=round(delta_chroma, 1),
            direction=skin_dir,
            explanation=skin_expl,
        ),
    ]

    raw_overall = sum(c.weight * c.score for c in criteria)
    # Critical-bottleneck damping: severe eye or skull mismatch cannot be hidden by high brow/skin scores
    min_critical = min(eye_score, face_aspect_score)
    if min_critical < 55.0:
        overall = min(raw_overall, 0.55 * raw_overall + 0.45 * min_critical)
    else:
        overall = raw_overall
    overall = round(float(np.clip(overall, 0.0, 100.0)), 1)

    if overall >= 85.0:
        grade: CompatibilityGrade = "excellent"
        risk_summary = (
            "Excellent structural match — LIAE-UDT will preserve the reference's likeness cleanly with minimal distortion."
        )
    elif overall >= 70.0:
        grade = "good"
        risk_summary = (
            "Good anatomical fit — LIAE-UDT will hold strong reference likeness with only subtle proportion adaptation."
        )
    elif overall >= 55.0:
        grade = "moderate"
        risk_summary = (
            "Moderate 'third-person' morph risk — LIAE-UDT will bend key ratios (e.g., eyes or skull) toward the target. "
            "Consider DF-UDT + true_face_power or screening a closer-proportioned reference."
        )
    else:
        grade = "high_risk"
        risk_summary = (
            "High 'third-person' hybrid risk — strong eye/skull ratio clash. LIAE-UDT is likely to produce a hybrid face "
            "that resembles neither person closely; switch to DF-UDT + true_face_power or cast a closer match."
        )

    # --- Actionable Mitigation Engine ---
    recommend_df = overall < 70.0 or eye_score < 60.0 or face_aspect_score < 60.0
    rationale: list[str] = []
    if recommend_df:
        df_dropin, df_installed, df_face_type = _pick_df_pretrained_key(available_pretrained)
        rec_archi: Literal["liae-udt", "df-udt"] = "df-udt"
        rec_pretrained = df_dropin or "scratch"
        uses_scratch = df_dropin is None
        rec_tfp = 0.01
        rec_steps = 80_000 if uses_scratch else 50_000
        if eye_score < 60.0:
            rationale.append(
                f"Eye ratio score is {eye_score:.0f}/100 ({eye_pct:+.0f}% H/W delta) — DF-UDT with true_face_power=0.01 "
                "preserves the reference's real eye size instead of stretching into the target's sockets."
            )
        if face_aspect_score < 60.0:
            rationale.append(
                f"Face aspect ratio score is {face_aspect_score:.0f}/100 ({fhw_pct:+.0f}% H/W delta) — "
                "DF-UDT separate decoders prevent skull squashing."
            )
        if not rationale:
            rationale.append(
                f"Overall fit is {overall:.0f}/100 — DF-UDT + true_face_power preserves reference identity more faithfully than LIAE-UDT."
            )
        if uses_scratch:
            rationale.append(
                "No DF-UDT pretrained base was found — 1-click mitigation switches to 'scratch' (~80k steps), "
                "or import a DeepfakeVFX DF-UDT WF 320 / WF 224 base (or download Direct HF DF-UDT 256 F) to cut training time."
            )
        elif not df_installed:
            rationale.append(
                f"Selected zero-login HF catalog DF-UDT base '{rec_pretrained}' ({df_face_type.upper()}) — "
                "auto-downloads before training (or import a Whole-Face DF-UDT WF 320/224 .zip in 2. Train for full forehead framing)."
            )
        elif df_face_type == "f":
            rationale.append(
                f"Using installed Full-Face DF-UDT base '{rec_pretrained}' (brows-to-chin framing); "
                "import a Whole-Face DF-UDT WF 320/224 .zip if you also want full forehead coverage."
            )
    else:
        rec_archi = "liae-udt"
        rec_pretrained = "dfl_wf_256_rtm"
        uses_scratch = False
        rec_tfp = 0.0
        rec_steps = 50_000
        rationale.append(
            f"Facial proportions align cleanly ({overall:.0f}/100) — keep LIAE-UDT (dfl_wf_256_rtm) for fastest convergence and seamless expressions."
        )

    rec_jaw_dilate = 10
    if jaw_signed_delta <= -0.08:
        rec_jaw_dilate = 16
        rationale.append(
            "Reference jaw is significantly narrower than Target — raise Stage 2 LaMa jaw inpaint dilation to 16px to erase protruding target chin."
        )
    elif jaw_signed_delta <= -0.04:
        rec_jaw_dilate = 13
        rationale.append(
            "Reference jaw is slightly narrower than Target — raise Stage 2 LaMa jaw inpaint dilation to 13px."
        )
    elif jaw_signed_delta >= 0.06:
        warnings.append(
            "Reference jaw is noticeably wider than Target; watch cheek/neck edges in 3. Merge and consider slight mask feathering."
        )

    rec_ct: Literal["lct", "rct", "sot", "mkl", "none"] = "lct"
    rec_relight = 0.65
    if delta_chroma >= 14.0 or delta_l >= 20.0:
        rec_ct = "sot"
        rec_relight = 0.75
        rationale.append(
            f"Notable skin tone/lighting gap (ΔE={delta_chroma:.1f}, ΔL={delta_l:.1f}) — use SOT color transfer and 75% directional relighting."
        )

    mitigation = CompatibilityMitigation(
        recommended_archi=rec_archi,
        recommended_pretrained_model=rec_pretrained,
        recommended_true_face_power=rec_tfp,
        recommended_total_steps=rec_steps,
        recommended_ct_mode=rec_ct,
        recommended_jaw_inpaint_dilate_px=rec_jaw_dilate,
        recommended_relight_strength=rec_relight,
        uses_scratch_df=uses_scratch,
        summary=(
            f"Recommended: {rec_archi.upper()} ({rec_pretrained}, {rec_steps // 1000}k steps) · "
            f"CT={rec_ct.upper()} · LaMa Jaw={rec_jaw_dilate}px"
        ),
        rationale=rationale,
    )

    ref_mean_pts = np.median(np.stack([p.canonical_pts_512 for p in ref_sel], axis=0), axis=0).astype(np.float32)
    tgt_mean_pts = np.median(np.stack([p.canonical_pts_512 for p in tgt_sel], axis=0), axis=0).astype(np.float32)

    best_ref = max(ref_sel, key=lambda p: p.quality_score)
    best_tgt = max(tgt_sel, key=lambda p: p.quality_score)

    return (
        overall,
        grade,
        risk_summary,
        criteria,
        warnings,
        mitigation,
        ref_mean_pts,
        tgt_mean_pts,
        best_ref.thumb_bgr,
        best_tgt.thumb_bgr,
        len(ref_sel),
        len(tgt_sel),
    )


def render_compatibility_wireframe_png(
    ref_canonical_pts: np.ndarray,
    tgt_canonical_pts: np.ndarray,
    criteria: list[CompatibilityCriterionScore],
    overall_score: float,
    grade: CompatibilityGrade,
    dest_path: Path,
    *,
    ref_thumb: np.ndarray | None = None,
    tgt_thumb: np.ndarray | None = None,
) -> Path:
    """Render a 512x512 dark-theme canonical 478-pt wireframe overlay (Target Cyan vs Reference Emerald)."""
    canvas = np.full((512, 512, 3), (24, 18, 15), dtype=np.uint8)  # Deep slate BGR (#0f1218)

    # Subtle alignment grid
    for g in range(64, 512, 64):
        cv2.line(canvas, (g, 48), (g, 464), (36, 30, 26), 1, cv2.LINE_AA)
        cv2.line(canvas, (16, g), (496, g), (36, 30, 26), 1, cv2.LINE_AA)
    # Crosshair at nasal bridge anchor
    cv2.line(canvas, (256, 56), (256, 456), (52, 42, 36), 1, cv2.LINE_AA)

    def _draw_contours(pts: np.ndarray, color_bgr: tuple[int, int, int], thickness: int) -> None:
        closed_polys = (FACE_OVAL_POLY, LEFT_EYE_POLY, RIGHT_EYE_POLY, OUTER_LIPS_POLY, INNER_LIPS_POLY)
        open_polys = (LEFT_BROW_POLY, RIGHT_BROW_POLY, NOSE_BRIDGE_POLY, NOSE_BASE_POLY)
        for poly in closed_polys:
            arr = np.round(pts[list(poly), :2]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [arr], isClosed=True, color=color_bgr, thickness=thickness, lineType=cv2.LINE_AA)
        for poly in open_polys:
            arr = np.round(pts[list(poly), :2]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [arr], isClosed=False, color=color_bgr, thickness=thickness, lineType=cv2.LINE_AA)

    # Draw Target first in Cyan (#38bdf8 -> BGR 248, 189, 56), then Reference in Emerald (#34d399 -> BGR 153, 211, 52)
    _draw_contours(tgt_canonical_pts, (248, 189, 56), 2)
    _draw_contours(ref_canonical_pts, (153, 211, 52), 2)

    # Top header strip
    cv2.rectangle(canvas, (0, 0), (512, 46), (34, 25, 20), -1)
    grade_colors = {
        "excellent": (153, 211, 52),
        "good": (248, 189, 56),
        "moderate": (56, 191, 251),
        "high_risk": (113, 113, 248),
    }
    g_col = grade_colors.get(grade, (220, 220, 220))
    cv2.putText(
        canvas,
        f"COMPATIBILITY {overall_score:.0f}/100 ({grade.replace('_', ' ').upper()})",
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        g_col,
        2,
        cv2.LINE_AA,
    )

    # Legend in top-right
    cv2.circle(canvas, (358, 16), 5, (248, 189, 56), -1, cv2.LINE_AA)
    cv2.putText(canvas, "Target", (368, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (248, 189, 56), 1, cv2.LINE_AA)
    cv2.circle(canvas, (434, 16), 5, (153, 211, 52), -1, cv2.LINE_AA)
    cv2.putText(canvas, "Ref", (444, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (153, 211, 52), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Skull-width normalized",
        (352, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (160, 150, 145),
        1,
        cv2.LINE_AA,
    )

    # Optional mini thumbnails in lower corners
    def _paste_thumb(thumb: np.ndarray | None, x: int, y: int, border_bgr: tuple[int, int, int], label: str) -> None:
        if thumb is None or thumb.size == 0:
            return
        t = cv2.resize(thumb, (76, 76), interpolation=cv2.INTER_AREA)
        canvas[y : y + 76, x : x + 76] = t
        cv2.rectangle(canvas, (x, y), (x + 76, y + 76), border_bgr, 2)
        cv2.putText(canvas, label, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, border_bgr, 1, cv2.LINE_AA)

    _paste_thumb(tgt_thumb, 14, 382, (248, 189, 56), "TARGET")
    _paste_thumb(ref_thumb, 422, 382, (153, 211, 52), "REFERENCE")

    # Bottom footer strip with top 2 key deltas
    cv2.rectangle(canvas, (0, 468), (512, 512), (34, 25, 20), -1)
    by_lowest = sorted(criteria, key=lambda c: c.score)[:2]
    summary_parts = [f"{c.label.split(' ')[0]}: {c.score:.0f}/100 ({c.delta_pct:+.0f}%)" for c in by_lowest]
    cv2.putText(
        canvas,
        "Key deltas: " + "  |  ".join(summary_parts),
        (14, 495),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )

    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Failed to encode compatibility wireframe PNG.")
    atomic_write_bytes(dest_path, encoded.tobytes())
    return dest_path


def sample_target_track_profiles(
    ws: WorkspaceManager,
    project_id: str,
    track_id: int,
    landmarker: _LandmarkerLike,
    *,
    max_frames: int = 36,
) -> list[FacialSampleProfile]:
    """Sample high-frontality frames for `track_id` from Stage 1 chunks + source video on local CPU."""
    manifest = ws.load_project(project_id)
    edits = ws.load_edits(project_id)
    resolver = TrackResolver(edits)

    chunk_paths = sorted(ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
    candidates: list[tuple[float, int, list[float], float]] = []
    for rec in iter_chunk_records(chunk_paths):
        resolved = resolver.resolve_frame(rec, drop_ignored=True)
        for det in resolved.faces:
            if det.track_id == track_id:
                frontality = (
                    float(compute_frontality_score(np.asarray(det.kps, dtype=np.float32)))
                    if det.kps and len(det.kps) >= 5
                    else 0.5
                )
                rank = frontality * 0.7 + float(det.det_score) * 0.3
                candidates.append((rank, rec.frame_idx, list(det.bbox), float(det.det_score)))

    if not candidates:
        raise ValueError(
            f"No Stage 1 detections found for Track #{track_id} in project '{project_id}'. "
            "Run Stage 1 tracking first or upload 1–3 Target override photos."
        )

    # Keep top 50% by frontality, then evenly stride across the timeline so lighting/angles are representative
    candidates.sort(key=lambda x: x[0], reverse=True)
    top_pool = candidates[: max(max_frames * 2, min(len(candidates), 90))]
    top_pool.sort(key=lambda x: x[1])
    if len(top_pool) > max_frames:
        idxs = np.linspace(0, len(top_pool) - 1, num=max_frames, dtype=int)
        chosen = [top_pool[int(i)] for i in idxs]
    else:
        chosen = top_pool

    wanted = {fidx: (bbox, score) for _r, fidx, bbox, score in chosen}
    max_needed_frame = max(wanted.keys()) + 1
    video_path = ws.resolve_project_path(project_id, manifest.video.relative_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video missing: {video_path}")

    profiles: list[FacialSampleProfile] = []
    for dec in iter_video_frames(video_path, start_frame=0, end_frame=max_needed_frame):
        entry = wanted.get(dec.frame_idx)
        if entry is None:
            continue
        bbox, det_score = entry
        dense = landmarker.detect_in_bbox(dec.bgr, bbox)
        if dense is None:
            continue
        profiles.append(extract_facial_profile(dense, dec.bgr, det_score=det_score))
        if len(profiles) >= max_frames:
            break
    return profiles


def sample_media_profiles(
    media_paths: list[Path],
    detector: _DetectorLike,
    landmarker: _LandmarkerLike,
    *,
    max_samples: int = 40,
) -> list[FacialSampleProfile]:
    """Extract 478-pt facial profiles from a list of photos and/or reference video clips on local CPU."""
    image_paths = [p for p in media_paths if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    video_paths = [p for p in media_paths if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]

    profiles: list[FacialSampleProfile] = []

    def _process_frame(frame_bgr: np.ndarray) -> None:
        faces = detector.detect(frame_bgr)
        if faces:
            best = max(faces, key=lambda f: float(f.det_score) * max(1.0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
            dense = landmarker.detect_in_bbox(frame_bgr, best.bbox)
            if dense is not None:
                profiles.append(extract_facial_profile(dense, frame_bgr, det_score=float(best.det_score)))
                return
        # Fallback: direct full-image MediaPipe detect for tight portrait crops
        dense = landmarker.detect_in_bbox(frame_bgr, None)
        if dense is not None:
            profiles.append(extract_facial_profile(dense, frame_bgr, det_score=0.9))

    # Evenly subsample photo list if very large so local check stays within ~2–5 seconds
    if len(image_paths) > max_samples:
        idxs = np.linspace(0, len(image_paths) - 1, num=max_samples, dtype=int)
        chosen_imgs = [image_paths[int(i)] for i in idxs]
    else:
        chosen_imgs = image_paths

    for img_path in chosen_imgs:
        if len(profiles) >= max_samples:
            break
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            _process_frame(img)

    # Sample reference video clips if budget remains
    remaining = max(0, max_samples - len(profiles))
    if remaining > 0 and video_paths:
        per_vid = max(4, remaining // len(video_paths))
        for vid_path in video_paths:
            if len(profiles) >= max_samples:
                break
            taken = 0
            for dec in iter_video_frames(vid_path):
                if dec.frame_idx % 15 != 0:
                    continue
                before = len(profiles)
                _process_frame(dec.bgr)
                if len(profiles) > before:
                    taken += 1
                if taken >= per_vid or len(profiles) >= max_samples:
                    break

    return profiles


def evaluate_face_compatibility(
    ws: WorkspaceManager,
    project_id: str,
    *,
    mode: Literal["source_dataset", "quick_candidate"],
    candidate_name: str,
    detector: _DetectorLike,
    landmarker: _LandmarkerLike,
    source_dataset_id: str | None = None,
    candidate_photo_paths: list[Path] | None = None,
    track_id: int | None = None,
    target_photo_paths: list[Path] | None = None,
    available_pretrained: list[dict[str, object]] | None = None,
) -> FaceCompatibilityReport:
    """Run full ₱0 local CPU face compatibility analysis, render wireframe overlay, and persist report."""
    # 1. Gather Reference profiles
    if mode == "source_dataset":
        if not source_dataset_id:
            raise ValueError("source_dataset_id is required when mode='source_dataset'.")
        ds_dir = ws.source_dataset_dir(project_id, source_dataset_id)
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Source dataset directory not found: {source_dataset_id}")
        media_files = sorted(
            p
            for p in ds_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)
        )
        ref_profiles = sample_media_profiles(media_files, detector, landmarker, max_samples=40)
    else:
        if not candidate_photo_paths:
            raise ValueError("Upload 1–5 candidate photos to run Quick Candidate Screening.")
        ref_profiles = sample_media_profiles(candidate_photo_paths, detector, landmarker, max_samples=10)

    # 2. Gather Target profiles (either Target Photo Override or Stage 1 Track)
    if target_photo_paths:
        target_source: Literal["track", "target_photos"] = "target_photos"
        tgt_profiles = sample_media_profiles(target_photo_paths, detector, landmarker, max_samples=10)
    elif track_id is not None:
        target_source = "track"
        tgt_profiles = sample_target_track_profiles(ws, project_id, track_id, landmarker, max_frames=36)
    else:
        raise ValueError("Specify a Stage 1 track_id or upload 1–3 Target override photos.")

    # 3. Compute 8-criterion scores + mitigation
    (
        overall_score,
        grade,
        risk_summary,
        criteria,
        warnings,
        mitigation,
        ref_mean_pts,
        tgt_mean_pts,
        ref_thumb,
        tgt_thumb,
        ref_neutral_used,
        tgt_neutral_used,
    ) = score_compatibility_profiles(
        ref_profiles,
        tgt_profiles,
        mode=mode,
        available_pretrained=available_pretrained,
    )

    # 4. Persist overlay PNG, thumbnails, and report.json atomically
    report_id = f"compat_{uuid.uuid4().hex[:8]}"
    rdir = ws.compatibility_report_dir(project_id, report_id)
    rdir.mkdir(parents=True, exist_ok=True)

    overlay_path = rdir / "overlay.png"
    render_compatibility_wireframe_png(
        ref_mean_pts,
        tgt_mean_pts,
        criteria,
        overall_score,
        grade,
        overlay_path,
        ref_thumb=ref_thumb,
        tgt_thumb=tgt_thumb,
    )

    ref_thumb_rel: str | None = None
    if ref_thumb is not None:
        ok, enc = cv2.imencode(".jpg", ref_thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            atomic_write_bytes(rdir / "ref_thumb.jpg", enc.tobytes())
            ref_thumb_rel = f"compatibility/{report_id}/ref_thumb.jpg"

    tgt_thumb_rel: str | None = None
    if tgt_thumb is not None:
        ok, enc = cv2.imencode(".jpg", tgt_thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            atomic_write_bytes(rdir / "target_thumb.jpg", enc.tobytes())
            tgt_thumb_rel = f"compatibility/{report_id}/target_thumb.jpg"

    report = FaceCompatibilityReport(
        report_id=report_id,
        project_id=project_id,
        mode=mode,
        candidate_name=candidate_name.strip() or "Reference Candidate",
        source_dataset_id=source_dataset_id,
        target_source=target_source,
        track_id=track_id if target_source == "track" else None,
        ref_samples_used=len(ref_profiles),
        ref_neutral_used=ref_neutral_used,
        target_samples_used=len(tgt_profiles),
        target_neutral_used=tgt_neutral_used,
        overall_score=overall_score,
        grade=grade,
        third_person_risk_summary=risk_summary,
        criteria=criteria,
        warnings=warnings,
        mitigation=mitigation,
        overlay_rel_path=f"compatibility/{report_id}/overlay.png",
        ref_thumb_rel_path=ref_thumb_rel,
        target_thumb_rel_path=tgt_thumb_rel,
    )
    ws.save_compatibility_report(report)
    return report
