"""Occlusion masking, LAB color transfer, landmark smoothing, and seamless inverse-affine compositing."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session

logger = logging.getLogger(__name__)


def lab_color_transfer(source_bgr: np.ndarray, target_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Match the LAB color distribution of `source_bgr` (swapped face) to `target_bgr` (scene lighting)."""
    src_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if mask is not None and np.any(mask > 0.2):
        valid = mask > 0.2
        src_pixels = src_lab[valid]
        tgt_pixels = tgt_lab[valid]
    else:
        src_pixels = src_lab.reshape(-1, 3)
        tgt_pixels = tgt_lab.reshape(-1, 3)

    src_mean = src_pixels.mean(axis=0)
    src_std = np.clip(src_pixels.std(axis=0), 1.0, None)
    tgt_mean = tgt_pixels.mean(axis=0)
    tgt_std = np.clip(tgt_pixels.std(axis=0), 1.0, None)

    # Dampen standard deviation ratio to avoid blowing out highlights
    std_ratio = np.clip(tgt_std / src_std, 0.5, 1.8)
    transferred = (src_lab - src_mean) * std_ratio + tgt_mean
    transferred = np.clip(transferred, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(transferred, cv2.COLOR_LAB2BGR)


class LandmarkSmoother:
    """Per-track exponential landmark smoother to eliminate frame-to-frame swap jitter."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 0.95))
        self._state: dict[int, tuple[int, np.ndarray]] = {}

    def smooth(self, track_id: int, frame_idx: int, kps: np.ndarray) -> np.ndarray:
        pts = np.asarray(kps, dtype=np.float32).reshape(5, 2)
        if self.alpha <= 1e-4:
            return pts
        prev = self._state.get(track_id)
        if prev is None or (frame_idx - prev[0]) > 3:
            self._state[track_id] = (frame_idx, pts.copy())
            return pts
        prev_pts = prev[1]
        # Reset on sudden large jump (scene cut / rapid pan)
        eye_dist = max(8.0, float(np.linalg.norm(pts[1] - pts[0])))
        if float(np.mean(np.linalg.norm(pts - prev_pts, axis=1))) > eye_dist * 0.65:
            self._state[track_id] = (frame_idx, pts.copy())
            return pts
        smoothed = self.alpha * prev_pts + (1.0 - self.alpha) * pts
        self._state[track_id] = (frame_idx, smoothed.copy())
        return smoothed


class FaceCompositor:
    """Blends an aligned swapped face back onto a full-resolution frame with occlusion & color matching."""

    def __init__(
        self,
        use_occlusion_mask: bool = True,
        color_transfer: bool = True,
        mask_feather_ratio: float = 0.12,
    ) -> None:
        self.use_occlusion_mask = use_occlusion_mask
        self.color_transfer = color_transfer
        self.mask_feather_ratio = float(np.clip(mask_feather_ratio, 0.02, 0.4))
        self._occluder_session = None
        self._occ_input_name: str = ""
        self._occ_size: int = 256

    def load_occluder(self, providers: list[str], model_path: Path | None) -> bool:
        """Load optional ONNX face occluder (e.g., XSeg). Falls back gracefully to soft elliptical mask."""
        if not self.use_occlusion_mask or model_path is None or not Path(model_path).is_file():
            return False

        self._occluder_session = create_onnx_session(model_path, providers=providers)
        inp = self._occluder_session.get_inputs()[0]
        self._occ_input_name = inp.name
        if len(inp.shape) == 4:
            # Handle NCHW or NHWC
            dims = [d for d in inp.shape[1:] if isinstance(d, int) and d > 3]
            if dims:
                self._occ_size = int(dims[0])
        return True

    def predict_raw_occluder(self, target_crop_bgr: np.ndarray) -> np.ndarray | None:
        """Predict raw unblurred `[0, 1]` XSeg occlusion probability map (`1.0` = visible face, `0.0` = occluder).

        Uses native OpenCV BGR float32 `[0, 1]` matching FaceFusion/DeepFaceLab XSeg training convention
        and deliberately skips elliptical cropping and Gaussian blurring so callers can enforce crisp edges.
        """
        if self._occluder_session is None:
            return None
        h, w = target_crop_bgr.shape[:2]
        try:
            inp = cv2.resize(target_crop_bgr, (self._occ_size, self._occ_size), interpolation=cv2.INTER_AREA)
            bgr_f = inp.astype(np.float32) * (1.0 / 255.0)
            expected_shape = self._occluder_session.get_inputs()[0].shape
            if len(expected_shape) == 4 and expected_shape[1] == 3 and expected_shape[3] != 3:
                tensor = np.transpose(bgr_f, (2, 0, 1))[None, ...]
            else:
                tensor = bgr_f[None, ...]
            pred = self._occluder_session.run(None, {self._occ_input_name: np.ascontiguousarray(tensor)})[0]
            occ = np.squeeze(pred).astype(np.float32)
            if occ.ndim == 3:
                occ = occ[0] if occ.shape[0] <= 3 else occ[:, :, 0]
            occ = np.clip(occ, 0.0, 1.0)
            if occ.shape != (h, w):
                occ = cv2.resize(occ, (w, h), interpolation=cv2.INTER_LINEAR)
            return occ.astype(np.float32)
        except (RuntimeError, ValueError, cv2.error) as exc:
            logger.warning("Occlusion model inference failed; skipping XSeg mask: %s", exc)
            return None

    def build_soft_mask(self, target_crop_bgr: np.ndarray) -> np.ndarray:
        """Compute float32 mask in [0, 1] of shape (H, W) for V1 single-stage feathered compositing."""
        h, w = target_crop_bgr.shape[:2]

        # Base feathered inner-face ellipse avoids hard rectangular borders
        base_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(
            base_mask,
            center=(w // 2, int(h * 0.51)),
            axes=(int(w * 0.40), int(h * 0.44)),
            angle=0.0,
            startAngle=0.0,
            endAngle=360.0,
            color=1.0,
            thickness=-1,
        )

        occ = self.predict_raw_occluder(target_crop_bgr)
        if occ is not None:
            base_mask = base_mask * occ

        k = max(3, round(min(h, w) * self.mask_feather_ratio) | 1)
        soft = cv2.GaussianBlur(base_mask, (k, k), 0)
        return np.clip(soft, 0.0, 1.0)

    def composite(
        self,
        frame_bgr: np.ndarray,
        swapped_crop_bgr: np.ndarray,
        target_crop_bgr: np.ndarray,
        affine_matrix: np.ndarray,
    ) -> np.ndarray:
        """Blend swapped crop back onto full-resolution `frame_bgr` using inverse affine warp."""
        h_crop, w_crop = target_crop_bgr.shape[:2]
        if swapped_crop_bgr.shape[:2] != (h_crop, w_crop):
            swapped_crop_bgr = cv2.resize(swapped_crop_bgr, (w_crop, h_crop), interpolation=cv2.INTER_CUBIC)

        mask_crop = self.build_soft_mask(target_crop_bgr)

        if self.color_transfer:
            swapped_matched = lab_color_transfer(swapped_crop_bgr, target_crop_bgr, mask=mask_crop)
        else:
            swapped_matched = swapped_crop_bgr

        fh, fw = frame_bgr.shape[:2]
        inv_M = cv2.invertAffineTransform(np.asarray(affine_matrix, dtype=np.float32))

        warped_face = cv2.warpAffine(
            swapped_matched,
            inv_M,
            (fw, fh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_mask = cv2.warpAffine(
            mask_crop,
            inv_M,
            (fw, fh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

        alpha = np.clip(warped_mask, 0.0, 1.0)[..., None]
        blended = (
            alpha * warped_face.astype(np.float32)
            + (1.0 - alpha) * frame_bgr.astype(np.float32)
        )
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)
