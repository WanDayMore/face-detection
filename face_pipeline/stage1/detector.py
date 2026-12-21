"""InsightFace SCRFD-10G detector + on-demand ArcFace w600k_r50 embedding extractor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from face_pipeline.config import resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry

# Standard ArcFace 112x112 5-point reference landmarks
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: np.ndarray  # shape (4,) float32 [x1, y1, x2, y2]
    det_score: float
    kps: np.ndarray  # shape (5, 2) float32
    embedding: np.ndarray | None = None  # L2-normalized shape (512,) float32
    kps_106: np.ndarray | None = None  # optional shape (106, 2) float32 dense contours


def estimate_affine_5pt(kps: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Compute similarity transform matrix mapping 5-point landmarks to standard ArcFace template."""
    dst = ARCFACE_DST_112.copy()
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    dst[:, 0] = dst[:, 0] * ratio + diff_x
    dst[:, 1] = dst[:, 1] * ratio

    src = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(src, dst)
    if M is None:
        # Degenerate fallback: center crop scaling
        M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return M.astype(np.float32)


def align_face_5pt(frame_bgr: np.ndarray, kps: np.ndarray, image_size: int = 112) -> tuple[np.ndarray, np.ndarray]:
    """Warp face from frame using 5-point similarity alignment; returns (aligned_bgr, affine_M)."""
    M = estimate_affine_5pt(kps, image_size=image_size)
    aligned = cv2.warpAffine(
        frame_bgr,
        M,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return aligned, M


def compute_frontality_score(kps: np.ndarray) -> float:
    """Estimate how frontal a face is in [0.1, 1.0] based on 5-point landmark symmetry."""
    pts = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    left_eye, right_eye, nose = pts[0], pts[1], pts[2]
    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    if eye_dist < 1e-3:
        return 0.1
    mid_x = 0.5 * (left_eye[0] + right_eye[0])
    yaw_asym = abs(nose[0] - mid_x) / eye_dist
    score = max(0.1, 1.0 - min(0.9, yaw_asym * 1.4))
    return float(score)


class InsightFaceDetector:
    """Wraps InsightFace SCRFD detector + on-demand ArcFace recognition model.

    Separates `detect()` (fast, run every frame) from `extract_embedding()` (selective Re-ID)
    to achieve ~4-5x Stage 1 speedup on long videos without sacrificing landmark accuracy.
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        pack_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.45,
        min_face_size: int = 32,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        enable_landmarks_106: bool = True,
        enable_genderage: bool = True,
    ) -> None:
        self.model_registry = model_registry
        self.pack_name = pack_name
        self.det_size = det_size
        self.det_thresh = det_thresh
        self.min_face_size = min_face_size
        self.device = device
        self.enable_landmarks_106 = enable_landmarks_106
        self.enable_genderage = enable_genderage
        self.providers = resolve_onnx_providers(device)

        self._app = None
        self._det_model = None
        self._rec_model = None
        self._lm106_model = None
        self._ga_model = None

    def load(self) -> None:
        if self._det_model is not None:
            return
        from insightface.app import FaceAnalysis

        modules = ["detection", "recognition"]
        if self.enable_landmarks_106:
            modules.append("landmark_2d_106")
        if self.enable_genderage:
            modules.append("genderage")

        app = FaceAnalysis(
            name=self.pack_name,
            root=str(self.model_registry.insightface_root),
            allowed_modules=modules,
            providers=self.providers,
        )
        ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
        app.prepare(ctx_id=ctx_id, det_size=self.det_size, det_thresh=self.det_thresh)
        self._app = app
        self._det_model = app.det_model
        self._rec_model = app.models.get("recognition")
        self._lm106_model = app.models.get("landmark_2d_106")
        self._ga_model = app.models.get("genderage")
        if self._det_model is None:
            raise RuntimeError(f"InsightFace detection model failed to load for pack '{self.pack_name}'")

    def extract_landmarks_106(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        """Extract 106-point 2D facial contour landmarks (`2d106det.onnx`) inside `bbox`."""
        self.load()
        if self._lm106_model is None:
            return None
        from insightface.app.common import Face

        face_obj = Face(bbox=np.asarray(bbox[:4], dtype=np.float32))
        pts = self._lm106_model.get(frame_bgr, face_obj)
        if pts is None:
            pts = getattr(face_obj, "landmark_2d_106", None)
        if pts is None:
            return None
        arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if arr.shape[0] != 106:
            return None
        return arr

    def extract_genderage(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray,
    ) -> tuple[Literal["female", "male"], int] | None:
        """Predict `(gender, numeric_age)` via `buffalo_l/genderage.onnx` (read-only demographic observation)."""
        self.load()
        if self._ga_model is None:
            return None
        from insightface.app.common import Face

        face_obj = Face(bbox=np.asarray(bbox[:4], dtype=np.float32))
        res = self._ga_model.get(frame_bgr, face_obj)
        g_raw = getattr(face_obj, "gender", None)
        a_raw = getattr(face_obj, "age", None)
        if (g_raw is None or a_raw is None) and isinstance(res, (tuple, list)) and len(res) >= 2:
            g_raw, a_raw = res[0], res[1]
        if g_raw is None or a_raw is None:
            return None
        gender: Literal["female", "male"] = "male" if int(g_raw) == 1 else "female"
        age = max(0, min(110, round(float(a_raw))))
        return gender, age

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Run SCRFD detection + 5-point landmarks (+ optional 106-pt contours) on a single BGR frame."""
        self.load()
        assert self._det_model is not None

        bboxes, kpss = self._det_model.detect(frame_bgr, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            return []

        faces: list[DetectedFace] = []
        h, w = frame_bgr.shape[:2]
        for i in range(bboxes.shape[0]):
            x1, y1, x2, y2, score = bboxes[i].tolist()
            if score < self.det_thresh:
                continue
            bw = x2 - x1
            bh = y2 - y1
            if min(bw, bh) < self.min_face_size:
                continue
            bbox = np.array(
                [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)],
                dtype=np.float32,
            )
            if kpss is not None:
                kps = np.asarray(kpss[i], dtype=np.float32).reshape(5, 2)
            else:
                # Fallback synthetic 5-pt landmarks inside bbox
                kps = np.array(
                    [
                        [x1 + 0.3 * bw, y1 + 0.35 * bh],
                        [x1 + 0.7 * bw, y1 + 0.35 * bh],
                        [x1 + 0.5 * bw, y1 + 0.55 * bh],
                        [x1 + 0.35 * bw, y1 + 0.75 * bh],
                        [x1 + 0.65 * bw, y1 + 0.75 * bh],
                    ],
                    dtype=np.float32,
                )
            kps_106 = (
                self.extract_landmarks_106(frame_bgr, bbox)
                if self.enable_landmarks_106 and self._lm106_model is not None
                else None
            )
            faces.append(DetectedFace(bbox=bbox, det_score=float(score), kps=kps, kps_106=kps_106))
        return faces

    def extract_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 512-D ArcFace embedding for a single detected face."""
        self.load()
        if self._rec_model is None:
            raise RuntimeError("ArcFace recognition model is not loaded.")
        aligned, _ = align_face_5pt(frame_bgr, kps, image_size=112)
        feat = self._rec_model.get_feat(aligned)
        emb = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm
        return emb
