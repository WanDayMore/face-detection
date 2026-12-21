"""BiSeNet 19-class semantic face parser separating skin, eyes, brows, lips, hair, glasses, and clothing."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session

logger = logging.getLogger(__name__)

BISENET_CLASSES: dict[int, str] = {
    0: "background",
    1: "skin",
    2: "l_brow",
    3: "r_brow",
    4: "l_eye",
    5: "r_eye",
    6: "eye_g",      # Eyeglasses
    7: "l_ear",
    8: "r_ear",
    9: "ear_r",      # Earrings
    10: "nose",
    11: "mouth",     # Inner mouth
    12: "u_lip",
    13: "l_lip",
    14: "neck",
    15: "neck_l",
    16: "cloth",
    17: "hair",
    18: "hat",
}

# Swappable facial skin + features
FACE_CORE_CLASSES: frozenset[int] = frozenset({1, 2, 3, 4, 5, 10, 11, 12, 13})
# Foreground occluders that must stay in front of the swapped face
OCCLUDER_CLASSES: frozenset[int] = frozenset({6, 16, 17, 18})

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def mask_from_parsing_map(
    parsing_map: np.ndarray,
    *,
    exclude_hair: bool = True,
    exclude_glasses: bool = True,
    include_neck: bool = False,
    xseg_mask: np.ndarray | None = None,
    blur_px: int = 9,
) -> np.ndarray:
    """Convert a 19-class integer label map `(H, W)` into a smooth float32 `[0, 1]` face mask."""
    h, w = parsing_map.shape[:2]
    allowed = set(FACE_CORE_CLASSES)
    if include_neck:
        allowed.add(14)

    mask = np.isin(parsing_map, list(allowed)).astype(np.float32)

    # Explicitly zero out hair, glasses, hat, and clothing occluders
    excluded: list[int] = [16, 18]
    if exclude_hair:
        excluded.append(17)
    if exclude_glasses:
        excluded.append(6)
    occ = np.isin(parsing_map, excluded)
    mask[occ] = 0.0

    # Combine with XSeg occlusion mask (protects hands, microphones, foreground objects)
    if xseg_mask is not None:
        xm = xseg_mask.astype(np.float32)
        if xm.shape[:2] != (h, w):
            xm = cv2.resize(xm, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = mask * np.clip(xm, 0.0, 1.0)

    if blur_px > 1:
        k = blur_px | 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


class BiSeNetFaceParser:
    """ONNX BiSeNet ResNet-34 19-class semantic face parser with graceful fallback."""

    def __init__(self) -> None:
        self._session = None
        self._input_name: str = ""
        self._input_size: int = 512

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self, providers: list[str], model_path: Path | None) -> bool:
        if self._session is not None:
            return True
        if model_path is None or not Path(model_path).is_file():
            return False

        self._session = create_onnx_session(model_path, providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
            self._input_size = int(inp.shape[2])
        return True

    def parse(self, face_bgr: np.ndarray) -> np.ndarray | None:
        """Predict 19-class integer label map `(H, W)` for an aligned BGR face crop."""
        if self._session is None:
            return None
        orig_h, orig_w = face_bgr.shape[:2]
        resized = cv2.resize(face_bgr, (self._input_size, self._input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

        try:
            logits = self._session.run(None, {self._input_name: tensor})[0]
        except (RuntimeError, ValueError) as exc:
            logger.warning("BiSeNet inference failed: %s", exc)
            return None

        # logits shape: (1, 19, H, W)
        class_map = np.argmax(logits[0], axis=0).astype(np.uint8)
        if class_map.shape != (orig_h, orig_w):
            class_map = cv2.resize(class_map, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return class_map

    def build_semantic_face_mask(
        self,
        face_bgr: np.ndarray,
        *,
        xseg_mask: np.ndarray | None = None,
        exclude_hair: bool = True,
        exclude_glasses: bool = True,
        blur_px: int = 9,
    ) -> np.ndarray:
        """Return smooth `[0, 1]` face mask using BiSeNet x XSeg (or feathered ellipse fallback)."""
        h, w = face_bgr.shape[:2]
        parsing = self.parse(face_bgr)
        if parsing is not None:
            return mask_from_parsing_map(
                parsing,
                exclude_hair=exclude_hair,
                exclude_glasses=exclude_glasses,
                xseg_mask=xseg_mask,
                blur_px=blur_px,
            )

        # Graceful fallback when BiSeNet weights are not yet cached
        fallback = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(
            fallback,
            center=(w // 2, int(h * 0.51)),
            axes=(int(w * 0.40), int(h * 0.44)),
            angle=0.0,
            startAngle=0.0,
            endAngle=360.0,
            color=1.0,
            thickness=-1,
        )
        if xseg_mask is not None:
            xm = xseg_mask.astype(np.float32)
            if xm.shape[:2] != (h, w):
                xm = cv2.resize(xm, (w, h), interpolation=cv2.INTER_LINEAR)
            fallback = fallback * np.clip(xm, 0.0, 1.0)
        k = max(3, blur_px | 1)
        return np.clip(cv2.GaussianBlur(fallback, (k, k), 0), 0.0, 1.0).astype(np.float32)
