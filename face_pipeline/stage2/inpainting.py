"""LaMa ONNX neural jaw/neck silhouette inpainting for narrower/more-pointed source face shapes."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session

logger = logging.getLogger(__name__)


def compute_exposed_jaw_mask(
    target_mask: np.ndarray,
    celeb_mask: np.ndarray,
    *,
    dilate_px: int = 10,
    lower_face_start: float = 0.42,
) -> np.ndarray:
    """Identify protruding target jaw/chin pixels left exposed when the source face is narrower or more pointed.

    Returns a float32 mask in `[0, 1]` restricted to the lower face/jawline/cheeks so eyes and hair stay untouched.
    """
    h, w = target_mask.shape[:2]
    tgt = np.clip(target_mask.astype(np.float32), 0.0, 1.0)
    src = np.clip(celeb_mask.astype(np.float32), 0.0, 1.0)
    if src.shape[:2] != (h, w):
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)

    # Exposed target jaw silhouette: pixels inside target face but outside narrower source face
    delta = np.clip(tgt - src, 0.0, 1.0)
    binary = (delta > 0.25).astype(np.float32)

    # Protect upper face (forehead, eyebrows, eyes) via smooth vertical ramp starting at `lower_face_start`
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    ramp = np.clip((ys - lower_face_start) / 0.14, 0.0, 1.0)[:, None]
    masked = binary * ramp

    if dilate_px > 0 and float(masked.max()) > 0.1:
        k = max(3, int(dilate_px) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        masked = cv2.dilate(masked, kernel, iterations=1)
        # Re-apply upper-face protection after dilation so eyes/forehead never leak into inpaint mask
        masked = masked * ramp
        # Keep inpaint strictly outside the core swapped source face interior
        erode_k = max(3, min(9, int(dilate_px) | 1))
        src_core = cv2.erode((src > 0.5).astype(np.float32), np.ones((erode_k, erode_k), np.uint8), iterations=1)
        masked = np.clip(masked * (1.0 - src_core), 0.0, 1.0)

    return masked.astype(np.float32)


class LaMaInpainter:
    """ONNX Runtime Big-LaMa inpainter (`lama_fp32.onnx`) with graceful OpenCV Telea offline fallback."""

    def __init__(self, input_size: int = 512) -> None:
        self._session = None
        self._img_name: str = "image"
        self._mask_name: str = "mask"
        self._input_size: int = input_size

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self, providers: list[str], model_path: Path | None) -> bool:
        if model_path is None or not Path(model_path).is_file():
            return False

        session = create_onnx_session(model_path, providers=providers)
        inputs = session.get_inputs()
        if len(inputs) < 2:
            logger.warning("Unexpected LaMa ONNX input count (%d); skipping.", len(inputs))
            return False
        img_in = next((i for i in inputs if "mask" not in i.name.lower()), inputs[0])
        mask_in = next((i for i in inputs if "mask" in i.name.lower()), inputs[1])
        self._img_name = img_in.name
        self._mask_name = mask_in.name
        if len(img_in.shape) == 4 and isinstance(img_in.shape[2], int) and img_in.shape[2] >= 128:
            self._input_size = int(img_in.shape[2])
        self._session = session
        return True

    def inpaint(self, bgr: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
        """Inpaint pixels where `mask_f32 > 0.25`, leaving unmasked background pixels 100% original."""
        h, w = bgr.shape[:2]
        m = np.clip(mask_f32.astype(np.float32), 0.0, 1.0)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        if float((m > 0.25).sum()) < 16.0:
            return bgr

        if self._session is not None:
            inpainted = self._run_lama_onnx(bgr, m)
        else:
            mask_u8 = (m > 0.25).astype(np.uint8) * 255
            inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

        # Smooth feather along the inpaint boundary so original neck/background stays crisp
        soft = cv2.GaussianBlur(m, (7, 7), 0)[..., None]
        blended = soft * inpainted.astype(np.float32) + (1.0 - soft) * bgr.astype(np.float32)
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    def _run_lama_onnx(self, bgr: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
        assert self._session is not None
        h, w = bgr.shape[:2]
        sz = self._input_size
        rgb_res = cv2.cvtColor(cv2.resize(bgr, (sz, sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        img_t = np.transpose(rgb_res.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
        mask_res = cv2.resize(mask_f32, (sz, sz), interpolation=cv2.INTER_NEAREST)
        mask_t = (mask_res > 0.25).astype(np.float32)[None, None, ...]

        out = self._session.run(
            None,
            {
                self._img_name: np.ascontiguousarray(img_t, dtype=np.float32),
                self._mask_name: np.ascontiguousarray(mask_t, dtype=np.float32),
            },
        )[0]
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.max() <= 1.5:
            arr = arr * 255.0
        rgb_u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr_u8, (w, h), interpolation=cv2.INTER_LINEAR)
