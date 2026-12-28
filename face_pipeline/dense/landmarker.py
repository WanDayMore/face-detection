"""478-point 3D MediaPipe FaceLandmarker, 52 ARKit blendshapes, rigid-skull alignment & 3x eye/mouth priority masks."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from face_pipeline.models.registry import ModelRegistry

logger = logging.getLogger(__name__)

# Rigid upper-skull / eye-socket / nasal-bridge indices in MediaPipe 478-point FaceMesh.
# Deliberately excludes jaw, chin, cheeks, and lips so talking/smiling causes zero alignment wobble.
RIGID_SKULL_INDICES: tuple[int, ...] = (
    33,   # Left eye outer corner
    133,  # Left eye inner corner
    362,  # Right eye inner corner
    263,  # Right eye outer corner
    168,  # Nasal bridge between eyes
    6,    # Upper nose bridge
    1,    # Nose tip
    10,   # Upper forehead midline
    234,  # Left temple / cheekbone arch
    454,  # Right temple / cheekbone arch
)

# Canonical 256x256 normalized template matching RIGID_SKULL_INDICES (aligned with standard Whole-Face `wf` framing)
RIGID_TEMPLATE_256 = np.array(
    [
        [78.0, 108.0],   # 33:  left eye outer
        [108.0, 109.0],  # 133: left eye inner
        [148.0, 109.0],  # 362: right eye inner
        [178.0, 108.0],  # 263: right eye outer
        [128.0, 105.0],  # 168: nasal bridge
        [128.0, 118.0],  # 6:   mid nose bridge
        [128.0, 146.0],  # 1:   nose tip
        [128.0, 56.0],   # 10:  forehead center
        [52.0, 126.0],   # 234: left temple
        [204.0, 126.0],  # 454: right temple
    ],
    dtype=np.float32,
)

# Tighter ~1.22x brows-to-chin template matching DeepFaceLab `full_face` (`f`) framing (e.g., DF-UDT 256 F)
FULL_FACE_TEMPLATE_256 = np.array(
    [
        [67.0, 91.6],    # 33:  left eye outer
        [103.6, 92.8],   # 133: left eye inner
        [152.4, 92.8],   # 362: right eye inner
        [189.0, 91.6],   # 263: right eye outer
        [128.0, 87.9],   # 168: nasal bridge
        [128.0, 103.8],  # 6:   mid nose bridge
        [128.0, 138.0],  # 1:   nose tip
        [128.0, 28.2],   # 10:  upper forehead (near top edge of full_face crop)
        [35.3, 113.6],   # 234: left temple
        [220.7, 113.6],  # 454: right temple
    ],
    dtype=np.float32,
)

# Looser ~0.80x full-head template matching DeepFaceLab `head` framing
HEAD_TEMPLATE_256 = (
    np.array([128.0, 128.0], dtype=np.float32)
    + (RIGID_TEMPLATE_256 - np.array([128.0, 128.0], dtype=np.float32)) * 0.80
).astype(np.float32)

# Canonical MediaPipe FaceMesh polygon contours for eye/mouth priority loss & fallback face masks
LEFT_EYE_POLY = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE_POLY = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
LEFT_BROW_POLY = (46, 53, 52, 65, 55, 107, 66, 105, 63, 70)
RIGHT_BROW_POLY = (276, 283, 282, 295, 285, 336, 296, 334, 293, 300)
OUTER_LIPS_POLY = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
FACE_OVAL_POLY = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


@dataclass
class DenseLandmarksResult:
    """478-point 3D facial geometry + 52 ARKit expression blendshapes + 3D head pose."""

    landmarks_px: np.ndarray  # shape (478, 3) float32 in full-frame pixel coords (x, y, z_rel)
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    mouth_open: float
    smile_score: float
    eye_blink: float
    blendshapes: dict[str, float] = field(default_factory=dict)


def estimate_euler_from_478(
    landmarks_px: np.ndarray,
    transform_matrix: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return `(yaw_deg, pitch_deg, roll_deg)` from 4x4 MediaPipe matrix or 3D mesh geometry."""
    if transform_matrix is not None and transform_matrix.shape == (4, 4):
        R = transform_matrix[:3, :3].astype(np.float64)
        sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        if sy > 1e-6:
            pitch = math.degrees(math.atan2(-R[2, 0], sy))
            yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        else:
            pitch = math.degrees(math.atan2(-R[2, 0], sy))
            yaw = 0.0
            roll = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        return float(np.clip(yaw, -90.0, 90.0)), float(np.clip(pitch, -90.0, 90.0)), float(np.clip(roll, -90.0, 90.0))

    pts = np.asarray(landmarks_px, dtype=np.float32)
    left_eye = pts[33, :2]
    right_eye = pts[263, :2]
    nose = pts[1, :2]
    forehead = pts[10, :2]
    chin = pts[152, :2]

    eye_vec = right_eye - left_eye
    eye_dist = max(1e-3, float(np.linalg.norm(eye_vec)))
    roll_deg = math.degrees(math.atan2(float(eye_vec[1]), float(eye_vec[0])))

    eye_mid = 0.5 * (left_eye + right_eye)
    yaw_ratio = (float(nose[0]) - float(eye_mid[0])) / (0.5 * eye_dist)
    yaw_deg = float(np.clip(yaw_ratio * 45.0, -75.0, 75.0))

    face_h = max(1e-3, float(np.linalg.norm(chin - forehead)))
    # Neutral nose sits ~55% down from forehead to chin
    nose_frac = (float(nose[1]) - float(forehead[1])) / face_h
    pitch_deg = float(np.clip((0.55 - nose_frac) * 110.0, -60.0, 60.0))
    return yaw_deg, pitch_deg, float(np.clip(roll_deg, -90.0, 90.0))


def extract_expression_metrics(
    landmarks_px: np.ndarray,
    blendshapes: dict[str, float] | None = None,
) -> tuple[float, float, float]:
    """Return `(mouth_open, smile_score, eye_blink)` in `[0.0, 1.0]`."""
    if blendshapes:
        mouth_open = float(blendshapes.get("jawOpen", 0.0))
        smile = 0.5 * (
            float(blendshapes.get("mouthSmileLeft", 0.0))
            + float(blendshapes.get("mouthSmileRight", 0.0))
        )
        blink = 0.5 * (
            float(blendshapes.get("eyeBlinkLeft", 0.0))
            + float(blendshapes.get("eyeBlinkRight", 0.0))
        )
        return (
            float(np.clip(mouth_open, 0.0, 1.0)),
            float(np.clip(smile, 0.0, 1.0)),
            float(np.clip(blink, 0.0, 1.0)),
        )

    pts = np.asarray(landmarks_px, dtype=np.float32)
    eye_dist = max(1e-3, float(np.linalg.norm(pts[263, :2] - pts[33, :2])))
    # Inner lip gap (13 upper inner lip, 14 lower inner lip)
    lip_gap = float(np.linalg.norm(pts[14, :2] - pts[13, :2])) / eye_dist
    mouth_open = float(np.clip(lip_gap * 2.4, 0.0, 1.0))

    # Mouth width relative to eye distance as geometric smile proxy
    mouth_w = float(np.linalg.norm(pts[291, :2] - pts[61, :2])) / eye_dist
    smile_score = float(np.clip((mouth_w - 0.50) * 2.5, 0.0, 1.0))

    # Eye vertical aperture (159-145 left, 386-374 right)
    l_open = float(np.linalg.norm(pts[159, :2] - pts[145, :2])) / eye_dist
    r_open = float(np.linalg.norm(pts[386, :2] - pts[374, :2])) / eye_dist
    avg_eye = 0.5 * (l_open + r_open)
    eye_blink = float(np.clip(1.0 - (avg_eye / 0.14), 0.0, 1.0))
    return mouth_open, smile_score, eye_blink


def estimate_rigid_skull_affine(
    landmarks_px: np.ndarray,
    image_size: int = 256,
    face_type: Literal["wf", "f", "head"] = "wf",
) -> np.ndarray:
    """Compute 2x3 similarity transform from 478-pt rigid skull anchors (invariant to jaw/mouth motion)."""
    pts = np.asarray(landmarks_px, dtype=np.float32)
    if pts.shape[0] < 468:
        raise ValueError(f"Expected >= 468 dense landmarks, got shape {pts.shape}")

    src = pts[list(RIGID_SKULL_INDICES), :2].astype(np.float32)
    scale = float(image_size) / 256.0
    if face_type == "f":
        base_tpl = FULL_FACE_TEMPLATE_256
    elif face_type == "head":
        base_tpl = HEAD_TEMPLATE_256
    else:
        base_tpl = RIGID_TEMPLATE_256
    dst = (base_tpl * scale).astype(np.float32)

    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(src, dst)
    if M is None:
        M = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0]], dtype=np.float32)
    return M.astype(np.float32)


def align_face_rigid_skull(
    frame_bgr: np.ndarray,
    landmarks_px: np.ndarray,
    image_size: int = 256,
    face_type: Literal["wf", "f", "head"] = "wf",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp face via rigid-skull anchors; returns `(aligned_bgr, affine_M, aligned_landmarks_2d)`."""
    M = estimate_rigid_skull_affine(landmarks_px, image_size=image_size, face_type=face_type)
    aligned = cv2.warpAffine(
        frame_bgr,
        M,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    pts2d = np.asarray(landmarks_px[:, :2], dtype=np.float32)
    ones = np.ones((pts2d.shape[0], 1), dtype=np.float32)
    aligned_pts = (np.hstack([pts2d, ones]) @ M.T).astype(np.float32)
    return aligned, M, aligned_pts


def build_eye_mouth_priority_mask(
    aligned_landmarks_2d: np.ndarray,
    image_size: int = 256,
    eye_mouth_weight: float = 3.0,
) -> np.ndarray:
    """Build float32 loss weight map: `eye_mouth_weight` on eyes/brows/lips/mouth, `1.0` elsewhere."""
    pts = np.asarray(aligned_landmarks_2d, dtype=np.float32)
    region = np.zeros((image_size, image_size), dtype=np.float32)

    for poly_idxs in (LEFT_EYE_POLY, RIGHT_EYE_POLY, LEFT_BROW_POLY, RIGHT_BROW_POLY, OUTER_LIPS_POLY):
        valid_idxs = [i for i in poly_idxs if i < pts.shape[0]]
        if len(valid_idxs) >= 3:
            poly = np.round(pts[valid_idxs]).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(region, [poly], 1.0)

    # Dilate slightly so eyelids, lashes, and lip borders get full priority weight
    dil_k = max(3, round(image_size * 0.03) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    region = cv2.dilate(region, kernel, iterations=1)
    blur_k = max(3, round(image_size * 0.04) | 1)
    region = cv2.GaussianBlur(region, (blur_k, blur_k), 0)
    region = np.clip(region, 0.0, 1.0)

    weight_map = 1.0 + region * max(0.0, float(eye_mouth_weight) - 1.0)
    return weight_map.astype(np.float32)


def build_oval_face_mask_from_478(aligned_landmarks_2d: np.ndarray, image_size: int = 256) -> np.ndarray:
    """Build a soft face-oval mask from the 478-pt jawline & forehead contour (fallback if BiSeNet absent)."""
    pts = np.asarray(aligned_landmarks_2d, dtype=np.float32)
    mask = np.zeros((image_size, image_size), dtype=np.float32)
    valid = [i for i in FACE_OVAL_POLY if i < pts.shape[0]]
    if len(valid) >= 3:
        poly = np.round(pts[valid]).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], 1.0)
    k = max(3, round(image_size * 0.06) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


class DenseFaceLandmarker:
    """MediaPipe Tasks FaceLandmarker returning 478 3D landmarks + 52 ARKit expression blendshapes."""

    def __init__(self, model_registry: ModelRegistry, auto_download: bool = True) -> None:
        self.registry = model_registry
        self.auto_download = auto_download
        self._landmarker = None

    def load(self) -> None:
        if self._landmarker is not None:
            return
        model_path: Path = self.registry.ensure_model("face_landmarker", auto_download=self.auto_download)
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp

    def detect_in_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray | list[float] | None = None,
        pad_ratio: float = 0.45,
    ) -> DenseLandmarksResult | None:
        """Detect 478 3D landmarks + 52 blendshapes inside a padded face bbox (or full image)."""
        self.load()
        assert self._landmarker is not None

        fh, fw = frame_bgr.shape[:2]
        if bbox is not None:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            cx1 = max(0, round(x1 - bw * pad_ratio))
            cy1 = max(0, round(y1 - bh * pad_ratio))
            cx2 = min(fw, round(x2 + bw * pad_ratio))
            cy2 = min(fh, round(y2 + bh * pad_ratio))
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                return None
            crop = frame_bgr[cy1:cy2, cx1:cx2]
        else:
            cx1, cy1 = 0, 0
            crop = frame_bgr

        ch, cw = crop.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        lm_list = result.face_landmarks[0]
        pts = np.zeros((len(lm_list), 3), dtype=np.float32)
        for i, lm in enumerate(lm_list):
            pts[i, 0] = cx1 + lm.x * cw
            pts[i, 1] = cy1 + lm.y * ch
            pts[i, 2] = lm.z * cw

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                blendshapes[cat.category_name] = round(float(cat.score), 4)

        tmat: np.ndarray | None = None
        if result.facial_transformation_matrixes:
            tmat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)

        yaw, pitch, roll = estimate_euler_from_478(pts, transform_matrix=tmat)
        mouth_open, smile, blink = extract_expression_metrics(pts, blendshapes=blendshapes)
        return DenseLandmarksResult(
            landmarks_px=pts,
            yaw_deg=round(yaw, 2),
            pitch_deg=round(pitch, 2),
            roll_deg=round(roll, 2),
            mouth_open=round(mouth_open, 4),
            smile_score=round(smile, 4),
            eye_blink=round(blink, 4),
            blendshapes=blendshapes,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring FaceLandmarker close error: %s", exc)
            self._landmarker = None
