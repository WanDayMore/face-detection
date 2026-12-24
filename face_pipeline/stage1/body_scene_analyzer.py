"""Body-part (`hands`, `stomach`, `torso`, `feet`), apparel (`clothes`), and attire (`clothed`/`naked`) analyzers.

All classifications and detections produced by this module are strictly read-only observational telemetry
with zero censorship, zero filtering, and zero downstream effect on Re-ID tracking, DFL training, or swapping.
"""

from __future__ import annotations

import ast
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session, resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.storage.schemas import (
    AttireObservation,
    AttireState,
    BodyPartAnnotation,
    ClothingAnnotation,
    FrameDetection,
)

logger = logging.getLogger(__name__)

# SegFormer-B2 Clothes 18-class ATR human parsing labels (`mattmdjaga/segformer_b2_clothes`)
SEGFORMER_CLOTHES_ID2LABEL: dict[int, str] = {
    0: "background",
    1: "hat",
    2: "hair",
    3: "sunglasses",
    4: "upper_clothes",
    5: "skirt",
    6: "pants",
    7: "dress",
    8: "belt",
    9: "shoes",
    10: "shoes",
    11: "face",
    12: "legs",
    13: "legs",
    14: "arms",
    15: "arms",
    16: "bag",
    17: "scarf",
}

GARMENT_CATEGORIES: frozenset[str] = frozenset(
    {
        "upper_clothes",
        "skirt",
        "pants",
        "dress",
        "belt",
        "shoes",
        "hat",
        "sunglasses",
        "bag",
        "scarf",
    }
)
MAJOR_UPPER_GARMENTS: frozenset[str] = frozenset({"upper_clothes", "dress"})
MAJOR_LOWER_GARMENTS: frozenset[str] = frozenset({"pants", "skirt", "dress"})

# Canonical NudeNet v3 18-class YOLOv8 label ordering (`notAI-tech/NudeNet`)
NUDENET_V3_LABELS: tuple[str, ...] = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)

PRIMARY_UPPER_EXPOSED: frozenset[str] = frozenset(
    {"FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED"}
)
PRIMARY_LOWER_EXPOSED: frozenset[str] = frozenset(
    {"FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"}
)
PARTIAL_EXPOSED_REGIONS: frozenset[str] = frozenset(
    {
        "BELLY_EXPOSED",
        "FEMALE_BREAST_EXPOSED",
        "MALE_BREAST_EXPOSED",
        "BUTTOCKS_EXPOSED",
    }
)
COVERED_BODY_REGIONS: frozenset[str] = frozenset(
    {
        "BELLY_COVERED",
        "FEMALE_BREAST_COVERED",
        "FEMALE_GENITALIA_COVERED",
        "BUTTOCKS_COVERED",
        "ANUS_COVERED",
        "FEET_COVERED",
        "ARMPITS_COVERED",
    }
)

_SEGFORMER_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_SEGFORMER_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _box_iou(a: list[float], b: list[float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    iw = max(0.0, xx2 - xx1)
    ih = max(0.0, yy2 - yy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _box_intersection_over_small(small: list[float], large: list[float]) -> float:
    xx1 = max(small[0], large[0])
    yy1 = max(small[1], large[1])
    xx2 = min(small[2], large[2])
    yy2 = min(small[3], large[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_s = max(1e-6, (small[2] - small[0]) * (small[3] - small[1]))
    return inter / area_s


def _clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int, pad_px: float = 0.0) -> list[float] | None:
    bx1 = max(0.0, min(float(w), x1 - pad_px))
    by1 = max(0.0, min(float(h), y1 - pad_px))
    bx2 = max(0.0, min(float(w), x2 + pad_px))
    by2 = max(0.0, min(float(h), y2 + pad_px))
    if (bx2 - bx1) < 6.0 or (by2 - by1) < 6.0:
        return None
    return [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)]


@dataclass
class PersonEnvelope:
    """Associates a full-body pose envelope with an optional Stage 1 face `track_id`."""

    track_id: int | None
    full_bbox: list[float]
    head_bbox: list[float] | None = None


@dataclass
class NudeNetDetection:
    label: str
    bbox: list[float]
    score: float


@dataclass
class SceneAnalysisResult:
    body_parts: list[BodyPartAnnotation] = field(default_factory=list)
    clothes: list[ClothingAnnotation] = field(default_factory=list)
    attire: list[AttireObservation] = field(default_factory=list)
    scene_tags: list[str] = field(default_factory=list)
    envelopes: list[PersonEnvelope] = field(default_factory=list)


def associate_head_to_face_track(
    head_pts: np.ndarray,
    faces: list[FrameDetection],
    frame_w: int,
    frame_h: int,
) -> int | None:
    """Match MediaPipe pose head landmarks `[0..10]` to the best active face `Track ID`."""
    if not faces or head_pts.size == 0:
        return None
    hx1, hy1 = float(np.min(head_pts[:, 0])), float(np.min(head_pts[:, 1]))
    hx2, hy2 = float(np.max(head_pts[:, 0])), float(np.max(head_pts[:, 1]))
    pad = max(12.0, 0.35 * max(hx2 - hx1, hy2 - hy1))
    hbox = _clamp_box(hx1, hy1, hx2, hy2, frame_w, frame_h, pad_px=pad)
    cx = float(np.mean(head_pts[:, 0]))
    cy = float(np.mean(head_pts[:, 1]))

    best_tid: int | None = None
    best_score = 0.0
    for face in faces:
        fx1, fy1, fx2, fy2 = face.bbox
        contains = (fx1 <= cx <= fx2) and (fy1 <= cy <= fy2)
        iou = _box_iou(hbox, face.bbox) if hbox is not None else 0.0
        overlap = _box_intersection_over_small(hbox, face.bbox) if hbox is not None else 0.0
        score = max(iou, 0.8 * overlap) + (0.5 if contains else 0.0)
        if score > best_score and score >= 0.15:
            best_score = score
            best_tid = face.track_id
    return best_tid


def build_pose_body_parts(
    pose_pts_px: np.ndarray,
    pose_vis: np.ndarray,
    frame_w: int,
    frame_h: int,
    track_id: int | None,
    min_vis: float = 0.35,
) -> tuple[list[BodyPartAnnotation], PersonEnvelope | None]:
    """Derive `torso`, `stomach`, `hand_left`/`hand_right` (fallback), and `foot_left`/`foot_right` boxes from 33-pt pose."""
    if pose_pts_px.shape[0] < 33:
        return [], None

    parts: list[BodyPartAnnotation] = []
    valid_mask = pose_vis >= min_vis
    if not np.any(valid_mask):
        return [], None

    valid_pts = pose_pts_px[valid_mask]
    person_pad = max(16.0, 0.06 * max(frame_w, frame_h))
    full_box = _clamp_box(
        float(np.min(valid_pts[:, 0])),
        float(np.min(valid_pts[:, 1])),
        float(np.max(valid_pts[:, 0])),
        float(np.max(valid_pts[:, 1])),
        frame_w,
        frame_h,
        pad_px=person_pad,
    )
    head_valid = pose_vis[:11] >= min_vis
    head_box = None
    if np.any(head_valid):
        hpts = pose_pts_px[:11][head_valid]
        head_box = _clamp_box(
            float(np.min(hpts[:, 0])),
            float(np.min(hpts[:, 1])),
            float(np.max(hpts[:, 0])),
            float(np.max(hpts[:, 1])),
            frame_w,
            frame_h,
            pad_px=12.0,
        )

    # 1. Torso & Stomach (`11, 12` shoulders -> `23, 24` hips)
    torso_idxs = [11, 12, 23, 24]
    if all(pose_vis[i] >= min_vis for i in torso_idxs):
        sh_pts = pose_pts_px[[11, 12]]
        hip_pts = pose_pts_px[[23, 24]]
        t_pts = pose_pts_px[torso_idxs]
        t_score = round(float(np.mean(pose_vis[torso_idxs])), 3)
        shoulder_w = max(18.0, float(np.linalg.norm(sh_pts[0] - sh_pts[1])))
        t_box = _clamp_box(
            float(np.min(t_pts[:, 0])),
            float(np.min(t_pts[:, 1])),
            float(np.max(t_pts[:, 0])),
            float(np.max(t_pts[:, 1])),
            frame_w,
            frame_h,
            pad_px=0.12 * shoulder_w,
        )
        if t_box is not None:
            parts.append(
                BodyPartAnnotation(kind="torso", bbox=t_box, score=t_score, track_id=track_id)
            )

        # Stomach / belly sits across the lower 58% of the shoulder-to-hip span
        mid_top = 0.42 * sh_pts + 0.58 * hip_pts
        stomach_pts = np.vstack([0.55 * sh_pts + 0.45 * hip_pts, hip_pts, mid_top])
        s_box = _clamp_box(
            float(np.min(stomach_pts[:, 0])),
            float(np.min(stomach_pts[:, 1])),
            float(np.max(stomach_pts[:, 0])),
            float(np.max(stomach_pts[:, 1])),
            frame_w,
            frame_h,
            pad_px=0.10 * shoulder_w,
        )
        if s_box is not None:
            parts.append(
                BodyPartAnnotation(kind="stomach", bbox=s_box, score=t_score, track_id=track_id)
            )

    # 2. Pose wrist/hand fallback boxes (`[15, 17, 19, 21]` left, `[16, 18, 20, 22]` right)
    for hand_kind, idxs in (("hand_left", [15, 17, 19, 21]), ("hand_right", [16, 18, 20, 22])):
        vis_here = [i for i in idxs if pose_vis[i] >= min_vis]
        if len(vis_here) >= 2:
            hpts = pose_pts_px[vis_here]
            span = max(14.0, float(np.max(np.ptp(hpts, axis=0))))
            hbox = _clamp_box(
                float(np.min(hpts[:, 0])),
                float(np.min(hpts[:, 1])),
                float(np.max(hpts[:, 0])),
                float(np.max(hpts[:, 1])),
                frame_w,
                frame_h,
                pad_px=0.45 * span,
            )
            if hbox is not None:
                parts.append(
                    BodyPartAnnotation(
                        kind=hand_kind,  # type: ignore[arg-type]
                        bbox=hbox,
                        score=round(float(np.mean(pose_vis[vis_here])), 3),
                        track_id=track_id,
                        keypoints=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in hpts],
                    )
                )

    # 3. Feet (`[27, 29, 31]` left ankle/heel/toe, `[28, 30, 32]` right ankle/heel/toe)
    for foot_kind, idxs in (("foot_left", [27, 29, 31]), ("foot_right", [28, 30, 32])):
        vis_here = [i for i in idxs if pose_vis[i] >= min_vis]
        if len(vis_here) >= 2:
            fpts = pose_pts_px[vis_here]
            span = max(14.0, float(np.max(np.ptp(fpts, axis=0))))
            fbox = _clamp_box(
                float(np.min(fpts[:, 0])),
                float(np.min(fpts[:, 1])),
                float(np.max(fpts[:, 0])),
                float(np.max(fpts[:, 1])),
                frame_w,
                frame_h,
                pad_px=0.35 * span,
            )
            if fbox is not None:
                parts.append(
                    BodyPartAnnotation(
                        kind=foot_kind,  # type: ignore[arg-type]
                        bbox=fbox,
                        score=round(float(np.mean(pose_vis[vis_here])), 3),
                        track_id=track_id,
                    )
                )

    env = PersonEnvelope(track_id=track_id, full_bbox=full_box, head_bbox=head_box) if full_box else None
    return parts, env


class PoseAndHandsAnalyzer:
    """MediaPipe Tasks `PoseLandmarker` (33-pt) + `HandLandmarker` (21-pt) spatial body-part detector."""

    def __init__(self, model_registry: ModelRegistry, auto_download: bool = True) -> None:
        self.registry = model_registry
        self.auto_download = auto_download
        self._pose = None
        self._hands = None
        self._mp: Any = None
        self._pose_unavailable = False
        self._hands_unavailable = False

    def load(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        if self._pose is None and not self._pose_unavailable:
            try:
                p_path = self.registry.ensure_model("pose_landmarker", auto_download=self.auto_download)
                p_opts = vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(p_path)),
                    num_poses=4,
                    min_pose_detection_confidence=0.40,
                    min_pose_presence_confidence=0.40,
                )
                self._pose = vision.PoseLandmarker.create_from_options(p_opts)
            except Exception as exc:  # noqa: BLE001
                logger.info("PoseLandmarker unavailable (%s); skipping pose skeleton extraction.", exc)
                self._pose_unavailable = True

        if self._hands is None and not self._hands_unavailable:
            try:
                h_path = self.registry.ensure_model("hand_landmarker", auto_download=self.auto_download)
                h_opts = vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(h_path)),
                    num_hands=6,
                    min_hand_detection_confidence=0.40,
                    min_hand_presence_confidence=0.40,
                )
                self._hands = vision.HandLandmarker.create_from_options(h_opts)
            except Exception as exc:  # noqa: BLE001
                logger.info("HandLandmarker unavailable (%s); relying on pose wrist anchors.", exc)
                self._hands_unavailable = True

    def detect(
        self,
        frame_bgr: np.ndarray,
        faces: list[FrameDetection],
    ) -> tuple[list[BodyPartAnnotation], list[PersonEnvelope]]:
        self.load()
        if self._mp is None or (self._pose is None and self._hands is None):
            return [], []

        fh, fw = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        parts: list[BodyPartAnnotation] = []
        envelopes: list[PersonEnvelope] = []

        if self._pose is not None:
            p_res = self._pose.detect(mp_img)
            for lm_list in p_res.pose_landmarks or []:
                pts = np.zeros((len(lm_list), 2), dtype=np.float32)
                vis = np.zeros((len(lm_list),), dtype=np.float32)
                for idx, lm in enumerate(lm_list):
                    pts[idx, 0] = lm.x * fw
                    pts[idx, 1] = lm.y * fh
                    vis[idx] = float(getattr(lm, "visibility", 1.0) or 0.0)
                head_mask = vis[:11] >= 0.30
                tid = (
                    associate_head_to_face_track(pts[:11][head_mask], faces, fw, fh)
                    if np.any(head_mask)
                    else None
                )
                pose_parts, env = build_pose_body_parts(pts, vis, fw, fh, tid)
                parts.extend(pose_parts)
                if env is not None:
                    envelopes.append(env)

        # Upgrade/add high-precision 21-pt finger skeletons from HandLandmarker
        if self._hands is not None:
            h_res = self._hands.detect(mp_img)
            detailed_hands: list[BodyPartAnnotation] = []
            for h_idx, h_lms in enumerate(h_res.hand_landmarks or []):
                hpts = np.array([[lm.x * fw, lm.y * fh] for lm in h_lms], dtype=np.float32)
                pad = max(10.0, 0.15 * float(np.max(np.ptp(hpts, axis=0))))
                hbox = _clamp_box(
                    float(np.min(hpts[:, 0])),
                    float(np.min(hpts[:, 1])),
                    float(np.max(hpts[:, 0])),
                    float(np.max(hpts[:, 1])),
                    fw,
                    fh,
                    pad_px=pad,
                )
                if hbox is None:
                    continue
                side: Literal["hand_left", "hand_right", "hand"] = "hand"
                score = 0.85
                if h_res.handedness and h_idx < len(h_res.handedness) and h_res.handedness[h_idx]:
                    cat = h_res.handedness[h_idx][0]
                    cname = (cat.category_name or "").strip().lower()
                    score = round(float(cat.score), 3)
                    if cname == "left":
                        side = "hand_left"
                    elif cname == "right":
                        side = "hand_right"

                matched_tid = _match_box_to_envelope(hbox, envelopes, faces)
                detailed_hands.append(
                    BodyPartAnnotation(
                        kind=side,
                        bbox=hbox,
                        score=score,
                        track_id=matched_tid,
                        keypoints=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in hpts],
                    )
                )

            if detailed_hands:
                # Drop overlapping low-detail 4-pt pose hand boxes where 21-pt HandLandmarker succeeded
                filtered_parts: list[BodyPartAnnotation] = []
                for bp in parts:
                    if bp.kind in ("hand_left", "hand_right", "hand") and any(
                        _box_iou(bp.bbox, dh.bbox) >= 0.25 for dh in detailed_hands
                    ):
                        continue
                    filtered_parts.append(bp)
                parts = filtered_parts + detailed_hands

        return parts, envelopes


def _match_box_to_envelope(
    bbox: list[float],
    envelopes: list[PersonEnvelope],
    faces: list[FrameDetection],
) -> int | None:
    best_tid: int | None = None
    best_overlap = 0.0
    for env in envelopes:
        if env.track_id is None:
            continue
        ov = _box_intersection_over_small(bbox, env.full_bbox)
        if ov > best_overlap and ov >= 0.25:
            best_overlap = ov
            best_tid = env.track_id
    if best_tid is not None:
        return best_tid
    # Single-subject fallback when exactly one face is tracked on screen
    if len(faces) == 1:
        return faces[0].track_id
    return None


def extract_clothes_from_class_map(
    class_map: np.ndarray,
    conf_map: np.ndarray | None,
    frame_w: int,
    frame_h: int,
    envelopes: list[PersonEnvelope],
    faces: list[FrameDetection],
    min_area_ratio: float = 0.0025,
) -> list[ClothingAnnotation]:
    """Convert an 18-class SegFormer segmentation map into per-garment `ClothingAnnotation` boxes."""
    mh, mw = class_map.shape[:2]
    total_px = float(max(1, mh * mw))
    scale_x = float(frame_w) / float(mw)
    scale_y = float(frame_h) / float(mh)

    # Merge left/right shoe labels (`9, 10`) into unified garment categories
    cat_masks: dict[str, np.ndarray] = {}
    for cid, cname in SEGFORMER_CLOTHES_ID2LABEL.items():
        if cname not in GARMENT_CATEGORIES:
            continue
        m = class_map == cid
        if not np.any(m):
            continue
        if cname in cat_masks:
            cat_masks[cname] = cat_masks[cname] | m
        else:
            cat_masks[cname] = m.copy()

    annotations: list[ClothingAnnotation] = []
    for cname, mask_bool in sorted(cat_masks.items()):
        mask_u8 = mask_bool.astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        for comp_id in range(1, num_labels):
            area_px = int(stats[comp_id, cv2.CC_STAT_AREA])
            area_ratio = float(area_px) / total_px
            if area_ratio < min_area_ratio:
                continue
            x = float(stats[comp_id, cv2.CC_STAT_LEFT]) * scale_x
            y = float(stats[comp_id, cv2.CC_STAT_TOP]) * scale_y
            w = float(stats[comp_id, cv2.CC_STAT_WIDTH]) * scale_x
            h = float(stats[comp_id, cv2.CC_STAT_HEIGHT]) * scale_y
            cbox = _clamp_box(x, y, x + w, y + h, frame_w, frame_h)
            if cbox is None:
                continue
            if conf_map is not None:
                comp_mask = labels == comp_id
                score = round(float(np.mean(conf_map[comp_mask])), 3)
            else:
                score = 0.85
            tid = _match_box_to_envelope(cbox, envelopes, faces)
            annotations.append(
                ClothingAnnotation(
                    category=cname,
                    bbox=cbox,
                    score=score,
                    area_ratio=round(area_ratio, 4),
                    track_id=tid,
                )
            )
    return annotations


class ClothesSegmenter:
    """SegFormer-B2 18-class ATR human & clothing parser ONNX wrapper."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        auto_download: bool = True,
        model_path: Path | None = None,
    ) -> None:
        self.registry = model_registry
        self.device = device
        self.auto_download = auto_download
        self._explicit_path = model_path
        self._session: Any = None
        self._unavailable = False
        self._input_name = ""

    def load(self) -> bool:
        if self._session is not None:
            return True
        if self._unavailable:
            return False
        try:
            path = self._explicit_path or self.registry.ensure_model(
                "clothes_segmenter",
                auto_download=self.auto_download,
            )
            providers = resolve_onnx_providers(self.device)
            self._session = create_onnx_session(path, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            return True
        except Exception as exc:  # noqa: BLE001
            logger.info("SegFormer Clothes ONNX unavailable (%s); skipping wardrobe segmentation.", exc)
            self._unavailable = True
            return False

    def detect(
        self,
        frame_bgr: np.ndarray,
        envelopes: list[PersonEnvelope],
        faces: list[FrameDetection],
    ) -> list[ClothingAnnotation]:
        if not self.load() or self._session is None:
            return []
        fh, fw = frame_bgr.shape[:2]
        resized = cv2.resize(frame_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _SEGFORMER_MEAN) / _SEGFORMER_STD
        inp = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

        logits = np.asarray(self._session.run(None, {self._input_name: inp})[0])
        if logits.ndim != 4 or logits.shape[1] < 18:
            return []
        arr = logits[0]  # (18, H, W)
        shifted = arr - np.max(arr, axis=0, keepdims=True)
        exps = np.exp(np.clip(shifted, -40.0, 40.0))
        probs = exps / np.maximum(1e-9, np.sum(exps, axis=0, keepdims=True))
        class_map = np.argmax(probs, axis=0).astype(np.int32)
        conf_map = np.max(probs, axis=0).astype(np.float32)
        return extract_clothes_from_class_map(class_map, conf_map, fw, fh, envelopes, faces)


def classify_attire_observation(
    nudenet_dets: list[NudeNetDetection],
    clothes: list[ClothingAnnotation],
    track_id: int | None = None,
) -> AttireObservation:
    """Derive deterministic read-only `clothed` / `partially_clothed` / `naked` observational classification."""
    exposed_set = sorted({d.label.lower() for d in nudenet_dets if d.label.endswith("_EXPOSED")})
    covered_set = sorted({d.label.lower() for d in nudenet_dets if d.label.endswith("_COVERED")})
    raw_labels = {d.label for d in nudenet_dets}
    garment_cats = {c.category for c in clothes if c.area_ratio >= 0.005}

    has_upper_garment = bool(garment_cats & MAJOR_UPPER_GARMENTS)
    has_lower_garment = bool(garment_cats & MAJOR_LOWER_GARMENTS)
    has_dress = "dress" in garment_cats

    upper_exposed = bool(raw_labels & PRIMARY_UPPER_EXPOSED)
    lower_exposed = bool(raw_labels & PRIMARY_LOWER_EXPOSED)
    partial_exposed = bool(raw_labels & PARTIAL_EXPOSED_REGIONS)
    any_covered_body = bool(raw_labels & COVERED_BODY_REGIONS)

    scores = [d.score for d in nudenet_dets if not d.label.startswith("FACE_")] + [
        c.score for c in clothes if c.category in (MAJOR_UPPER_GARMENTS | MAJOR_LOWER_GARMENTS)
    ]
    conf = round(float(np.mean(scores)) if scores else 0.0, 3)

    state: AttireState = "unknown"
    if (lower_exposed and (upper_exposed or not has_upper_garment) and not has_lower_garment) or (
        upper_exposed and lower_exposed
    ):
        state = "naked"
    elif lower_exposed or upper_exposed or (
        partial_exposed and not (has_dress or (has_upper_garment and has_lower_garment))
    ):
        state = "partially_clothed"
    elif has_dress or (has_upper_garment and has_lower_garment):
        state = "partially_clothed" if ("BELLY_EXPOSED" in raw_labels) else "clothed"
    elif has_upper_garment or has_lower_garment or any_covered_body:
        state = "partially_clothed" if partial_exposed else "clothed"

    tags: list[str] = []
    if state != "unknown":
        tags.append(state)
    for g in sorted(garment_cats):
        tags.append(f"clothes:{g}")
    for exp in exposed_set:
        tags.append(f"region:{exp}")
    for cov in covered_set:
        tags.append(f"region:{cov}")

    return AttireObservation(
        state=state,
        score=conf if state != "unknown" else 0.0,
        track_id=track_id,
        tags=tags,
        exposed_regions=exposed_set,
        covered_regions=covered_set,
    )


class NudeNetObservationalAnalyzer:
    """YOLOv8 ONNX NudeNet v3 wrapper used strictly for read-only body/attire observational tags."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        auto_download: bool = True,
        conf_thresh: float = 0.30,
        nms_thresh: float = 0.45,
        model_path: Path | None = None,
    ) -> None:
        self.registry = model_registry
        self.device = device
        self.auto_download = auto_download
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self._explicit_path = model_path
        self._session: Any = None
        self._unavailable = False
        self._input_name = ""
        self._input_size = 640
        self._labels: tuple[str, ...] = NUDENET_V3_LABELS

    def load(self) -> bool:
        if self._session is not None:
            return True
        if self._unavailable:
            return False
        try:
            path = self._explicit_path or self.registry.ensure_model(
                "nudenet_detector",
                auto_download=self.auto_download,
            )
            providers = resolve_onnx_providers(self.device)
            self._session = create_onnx_session(path, providers=providers)
            inp_meta = self._session.get_inputs()[0]
            self._input_name = inp_meta.name
            if len(inp_meta.shape) >= 4 and isinstance(inp_meta.shape[2], int) and inp_meta.shape[2] > 0:
                self._input_size = int(inp_meta.shape[2])
            meta_map = getattr(self._session.get_modelmeta(), "custom_metadata_map", {}) or {}
            raw_names = meta_map.get("names")
            if raw_names:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict) and parsed:
                    self._labels = tuple(str(parsed[k]) for k in sorted(parsed))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.info("NudeNet ONNX unavailable (%s); using apparel-only attire heuristics.", exc)
            self._unavailable = True
            return False

    def detect(self, frame_bgr: np.ndarray) -> list[NudeNetDetection]:
        if not self.load() or self._session is None:
            return []

        fh, fw = frame_bgr.shape[:2]
        size = self._input_size
        scale = min(float(size) / float(fw), float(size) / float(fh))
        nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        pad_x = (size - nw) // 2
        pad_y = (size - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        raw_out = np.asarray(self._session.run(None, {self._input_name: inp})[0])
        return self.decode_yolo_output(raw_out, fw, fh, scale, pad_x, pad_y)

    def decode_yolo_output(
        self,
        raw_out: np.ndarray,
        frame_w: int,
        frame_h: int,
        scale: float,
        pad_x: int,
        pad_y: int,
    ) -> list[NudeNetDetection]:
        arr = raw_out[0] if raw_out.ndim == 3 else raw_out
        num_classes = len(self._labels)
        # Standard YOLOv8 ONNX is (4 + num_classes, N); transpose to (N, 4 + num_classes)
        if arr.ndim == 2 and arr.shape[0] == 4 + num_classes and arr.shape[1] != 4 + num_classes:
            arr = arr.T
        if arr.ndim != 2 or arr.shape[1] < 4 + num_classes:
            return []

        cls_scores = arr[:, 4 : 4 + num_classes]
        class_ids = np.argmax(cls_scores, axis=1)
        max_scores = cls_scores[np.arange(arr.shape[0]), class_ids]
        keep = max_scores >= self.conf_thresh
        if not np.any(keep):
            return []

        boxes_cxcywh = arr[keep, :4]
        scores_kept = max_scores[keep]
        cids_kept = class_ids[keep]

        xywh_list: list[list[float]] = []
        xyxy_list: list[list[float]] = []
        for idx in range(boxes_cxcywh.shape[0]):
            cx, cy, bw, bh = boxes_cxcywh[idx].tolist()
            x1 = (cx - 0.5 * bw - pad_x) / max(1e-6, scale)
            y1 = (cy - 0.5 * bh - pad_y) / max(1e-6, scale)
            x2 = (cx + 0.5 * bw - pad_x) / max(1e-6, scale)
            y2 = (cy + 0.5 * bh - pad_y) / max(1e-6, scale)
            clamped = _clamp_box(x1, y1, x2, y2, frame_w, frame_h)
            if clamped is None:
                xywh_list.append([0.0, 0.0, 1.0, 1.0])
                xyxy_list.append([0.0, 0.0, 0.0, 0.0])
            else:
                xyxy_list.append(clamped)
                xywh_list.append([clamped[0], clamped[1], clamped[2] - clamped[0], clamped[3] - clamped[1]])

        indices = cv2.dnn.NMSBoxes(
            xywh_list,
            [float(s) for s in scores_kept.tolist()],
            self.conf_thresh,
            self.nms_thresh,
        )
        dets: list[NudeNetDetection] = []
        if indices is not None and len(indices) > 0:
            for raw_i in np.asarray(indices).reshape(-1).tolist():
                box = xyxy_list[int(raw_i)]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                cid = int(cids_kept[int(raw_i)])
                if 0 <= cid < num_classes:
                    dets.append(
                        NudeNetDetection(
                            label=self._labels[cid],
                            bbox=box,
                            score=round(float(scores_kept[int(raw_i)]), 3),
                        )
                    )
        return dets


class BodySceneAnalyzer:
    """Keyframe-cached orchestrator combining Pose/Hands, Clothes Parsing, and Read-Only Attire Observations."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        enable_body: bool = True,
        enable_clothes: bool = True,
        enable_attire: bool = True,
        interval: int = 3,
        auto_download: bool = True,
        pose_analyzer: PoseAndHandsAnalyzer | None = None,
        clothes_segmenter: ClothesSegmenter | None = None,
        nudenet_analyzer: NudeNetObservationalAnalyzer | None = None,
        parallel: bool = True,
    ) -> None:
        self.enable_body = enable_body
        self.enable_clothes = enable_clothes
        self.enable_attire = enable_attire
        self.interval = max(1, int(interval))
        self.parallel = bool(parallel)
        self.pose_analyzer = pose_analyzer or (
            PoseAndHandsAnalyzer(model_registry, auto_download=auto_download) if enable_body else None
        )
        self.clothes_segmenter = clothes_segmenter or (
            ClothesSegmenter(model_registry, device=device, auto_download=auto_download)
            if (enable_clothes or enable_attire)
            else None
        )
        self.nudenet_analyzer = nudenet_analyzer or (
            NudeNetObservationalAnalyzer(model_registry, device=device, auto_download=auto_download)
            if (enable_attire or enable_body)
            else None
        )
        self._last_keyframe: int = -999999
        self._cached: SceneAnalysisResult | None = None
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=3, thread_name_prefix="stage1-scene")
            if self.parallel
            else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def analyze_frame(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        faces: list[FrameDetection],
        is_scene_cut: bool = False,
    ) -> SceneAnalysisResult:
        if not (self.enable_body or self.enable_clothes or self.enable_attire):
            return SceneAnalysisResult()

        need_refresh = (
            self._cached is None
            or is_scene_cut
            or (frame_idx - self._last_keyframe) >= self.interval
            or frame_idx < self._last_keyframe
        )
        if not need_refresh and self._cached is not None:
            return self._reassociate_cached(self._cached, faces, frame_bgr.shape[1], frame_bgr.shape[0])

        res = self._compute_keyframe(frame_bgr, faces)
        self._cached = res
        self._last_keyframe = frame_idx
        return res

    def _compute_keyframe(
        self,
        frame_bgr: np.ndarray,
        faces: list[FrameDetection],
    ) -> SceneAnalysisResult:
        body_parts: list[BodyPartAnnotation] = []
        envelopes: list[PersonEnvelope] = []
        clothes: list[ClothingAnnotation] = []
        nudenet_dets: list[NudeNetDetection] = []

        if self._pool is not None:
            # Run CPU MediaPipe Pose/Hands concurrently with GPU SegFormer Clothes & NudeNet ONNX
            f_pose: Future[tuple[list[BodyPartAnnotation], list[PersonEnvelope]]] | None = (
                self._pool.submit(self.pose_analyzer.detect, frame_bgr, faces)
                if self.pose_analyzer is not None
                else None
            )
            f_clothes: Future[list[ClothingAnnotation]] | None = (
                self._pool.submit(self.clothes_segmenter.detect, frame_bgr, [], faces)
                if self.clothes_segmenter is not None
                else None
            )
            f_nude: Future[list[NudeNetDetection]] | None = (
                self._pool.submit(self.nudenet_analyzer.detect, frame_bgr)
                if self.nudenet_analyzer is not None
                else None
            )

            if f_pose is not None:
                body_parts, envelopes = f_pose.result()
            if f_clothes is not None:
                clothes = f_clothes.result()
                # Re-associate clothing boxes using freshly computed pose envelopes (bit-identical to serial)
                if envelopes and clothes:
                    clothes = [
                        cl.model_copy(
                            update={"track_id": _match_box_to_envelope(cl.bbox, envelopes, faces)}
                        )
                        for cl in clothes
                    ]
            if f_nude is not None:
                nudenet_dets = f_nude.result()
        else:
            if self.pose_analyzer is not None:
                body_parts, envelopes = self.pose_analyzer.detect(frame_bgr, faces)
            if self.clothes_segmenter is not None:
                clothes = self.clothes_segmenter.detect(frame_bgr, envelopes, faces)
            if self.nudenet_analyzer is not None:
                nudenet_dets = self.nudenet_analyzer.detect(frame_bgr)

        # Enrich stomach & feet exposure (`covered` vs `exposed`) from NudeNet boxes, and add fallback boxes if pose missed
        body_parts = self._enrich_body_parts_with_exposure(body_parts, nudenet_dets, envelopes, faces)

        attire_list: list[AttireObservation] = []
        if self.enable_attire:
            attire_list = self._build_attire_observations(nudenet_dets, clothes, envelopes, faces)

        if not self.enable_body:
            body_parts = []
        if not self.enable_clothes:
            clothes = []

        scene_tags = self._collect_scene_tags(body_parts, clothes, attire_list)
        return SceneAnalysisResult(
            body_parts=body_parts,
            clothes=clothes,
            attire=attire_list,
            scene_tags=scene_tags,
            envelopes=envelopes,
        )

    @staticmethod
    def _enrich_body_parts_with_exposure(
        parts: list[BodyPartAnnotation],
        nudenet_dets: list[NudeNetDetection],
        envelopes: list[PersonEnvelope],
        faces: list[FrameDetection],
    ) -> list[BodyPartAnnotation]:
        enriched = [p.model_copy() for p in parts]
        for det in nudenet_dets:
            if det.label in ("BELLY_EXPOSED", "BELLY_COVERED"):
                exp: Literal["covered", "exposed"] = (
                    "exposed" if det.label == "BELLY_EXPOSED" else "covered"
                )
                matched = False
                for bp in enriched:
                    if bp.kind == "stomach" and (
                        _box_iou(bp.bbox, det.bbox) >= 0.15
                        or _box_intersection_over_small(det.bbox, bp.bbox) >= 0.30
                    ):
                        bp.exposure = exp
                        matched = True
                if not matched:
                    enriched.append(
                        BodyPartAnnotation(
                            kind="stomach",
                            bbox=det.bbox,
                            score=det.score,
                            track_id=_match_box_to_envelope(det.bbox, envelopes, faces),
                            exposure=exp,
                        )
                    )
            elif det.label in ("FEET_EXPOSED", "FEET_COVERED"):
                exp = "exposed" if det.label == "FEET_EXPOSED" else "covered"
                matched = False
                for bp in enriched:
                    if bp.kind in ("foot_left", "foot_right", "feet") and (
                        _box_iou(bp.bbox, det.bbox) >= 0.15
                        or _box_intersection_over_small(det.bbox, bp.bbox) >= 0.30
                    ):
                        bp.exposure = exp
                        matched = True
                if not matched:
                    enriched.append(
                        BodyPartAnnotation(
                            kind="feet",
                            bbox=det.bbox,
                            score=det.score,
                            track_id=_match_box_to_envelope(det.bbox, envelopes, faces),
                            exposure=exp,
                        )
                    )
        return enriched

    @staticmethod
    def _build_attire_observations(
        nudenet_dets: list[NudeNetDetection],
        clothes: list[ClothingAnnotation],
        envelopes: list[PersonEnvelope],
        faces: list[FrameDetection],
    ) -> list[AttireObservation]:
        tracked_tids = sorted({e.track_id for e in envelopes if e.track_id is not None})
        if not tracked_tids and len(faces) == 1:
            tracked_tids = [faces[0].track_id]

        observations: list[AttireObservation] = []
        if tracked_tids:
            used_dets: set[int] = set()
            for tid in tracked_tids:
                t_dets: list[NudeNetDetection] = []
                for idx, d in enumerate(nudenet_dets):
                    matched_tid = _match_box_to_envelope(d.bbox, envelopes, faces)
                    if matched_tid == tid:
                        t_dets.append(d)
                        used_dets.add(idx)
                t_clothes = [c for c in clothes if c.track_id == tid]
                obs = classify_attire_observation(t_dets, t_clothes, track_id=tid)
                if obs.state != "unknown" or obs.exposed_regions or obs.covered_regions:
                    observations.append(obs)

            # Capture any unassigned bodies in the scene whose faces are turned away
            unassigned_dets = [d for idx, d in enumerate(nudenet_dets) if idx not in used_dets]
            unassigned_clothes = [c for c in clothes if c.track_id is None]
            if unassigned_dets or unassigned_clothes:
                scene_obs = classify_attire_observation(unassigned_dets, unassigned_clothes, track_id=None)
                if scene_obs.state != "unknown":
                    observations.append(scene_obs)
        else:
            scene_obs = classify_attire_observation(nudenet_dets, clothes, track_id=None)
            if scene_obs.state != "unknown" or scene_obs.exposed_regions or scene_obs.covered_regions:
                observations.append(scene_obs)

        return observations

    @staticmethod
    def _collect_scene_tags(
        body_parts: list[BodyPartAnnotation],
        clothes: list[ClothingAnnotation],
        attire_list: list[AttireObservation],
    ) -> list[str]:
        tags: set[str] = set()
        for a in attire_list:
            if a.state != "unknown":
                tags.add(a.state)
            tags.update(a.tags)
        for bp in body_parts:
            canon = (
                "hands"
                if bp.kind in ("hand_left", "hand_right", "hand")
                else ("feet" if bp.kind in ("foot_left", "foot_right", "feet") else bp.kind)
            )
            tags.add(f"body:{canon}")
            if bp.exposure != "unknown":
                tags.add(f"{canon}:{bp.exposure}")
        for cl in clothes:
            tags.add(f"clothes:{cl.category}")
        return sorted(tags)

    @staticmethod
    def _reassociate_cached(
        cached: SceneAnalysisResult,
        faces: list[FrameDetection],
        frame_w: int,
        frame_h: int,
    ) -> SceneAnalysisResult:
        if not cached.envelopes or not faces:
            return cached
        # Remap envelope Track IDs when a track enters or updates slightly between keyframes
        remapped_envs: list[PersonEnvelope] = []
        tid_remap: dict[int | None, int | None] = {}
        for env in cached.envelopes:
            new_tid = env.track_id
            if env.head_bbox is not None:
                hx1, hy1, hx2, hy2 = env.head_bbox
                hpts = np.array([[hx1, hy1], [hx2, hy2], [0.5 * (hx1 + hx2), 0.5 * (hy1 + hy2)]], dtype=np.float32)
                cand = associate_head_to_face_track(hpts, faces, frame_w, frame_h)
                if cand is not None:
                    new_tid = cand
            tid_remap[env.track_id] = new_tid
            remapped_envs.append(PersonEnvelope(track_id=new_tid, full_bbox=env.full_bbox, head_bbox=env.head_bbox))

        return SceneAnalysisResult(
            body_parts=[
                bp.model_copy(update={"track_id": tid_remap.get(bp.track_id, bp.track_id)})
                for bp in cached.body_parts
            ],
            clothes=[
                cl.model_copy(update={"track_id": tid_remap.get(cl.track_id, cl.track_id)})
                for cl in cached.clothes
            ],
            attire=[
                at.model_copy(update={"track_id": tid_remap.get(at.track_id, at.track_id)})
                for at in cached.attire
            ],
            scene_tags=list(cached.scene_tags),
            envelopes=remapped_envs,
        )
