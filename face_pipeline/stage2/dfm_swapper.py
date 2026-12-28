"""Stage 2B DeepFaceLive `.dfm` ONNX Swapper Plugin (`BaseFaceSwapper`) returning swapped face + dual masks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session
from face_pipeline.dense.landmarker import DenseFaceLandmarker, align_face_rigid_skull
from face_pipeline.stage1.detector import align_face_5pt

from .base import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperResult,
    swapper_registry,
)


def _tensor_to_hwc_bgr(arr: np.ndarray, expected_size: int) -> np.ndarray:
    """Convert an ONNX float output `(1, H, W, 3)` or `(1, 3, H, W)` in `[0, 1]` to uint8 BGR `(H, W, 3)`."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 4:
        x = x[0]
    if x.ndim == 3 and x.shape[0] == 3 and x.shape[2] != 3:
        x = np.transpose(x, (1, 2, 0))
    if x.max() <= 1.5:
        x = x * 255.0
    bgr = np.clip(x, 0.0, 255.0).astype(np.uint8)
    if bgr.shape[0] != expected_size or bgr.shape[1] != expected_size:
        bgr = cv2.resize(bgr, (expected_size, expected_size), interpolation=cv2.INTER_LINEAR)
    return bgr


def _tensor_to_hw_mask(arr: np.ndarray | None, expected_size: int) -> np.ndarray | None:
    """Convert an ONNX mask output `(1, H, W, 1)` / `(1, 1, H, W)` / `(H, W)` to float32 `[0, 1]`."""
    if arr is None:
        return None
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 4:
        x = x[0]
    if x.ndim == 3:
        x = x[0] if x.shape[0] == 1 else x[:, :, 0]
    if x.max() > 1.5:
        x = x / 255.0
    m = np.clip(x, 0.0, 1.0).astype(np.float32)
    if m.shape[0] != expected_size or m.shape[1] != expected_size:
        m = cv2.resize(m, (expected_size, expected_size), interpolation=cv2.INTER_LINEAR)
    return m


@swapper_registry.register
class DFMSwapperPlugin(BaseFaceSwapper):
    """DeepFaceLive `.dfm` (ONNX) swapper exported from Real DeepFaceLab Whole-Face SAEHD training.

    Auto-detects NHWC vs. NCHW input layout, resolution, optional AMP `morph_value` input, and returns
    both `pred_mask` (`out_celeb_face_mask`) and `target_mask` (`out_face_mask`) for LaMa jaw inpainting.
    """

    name = "dfm"
    input_size = 256
    supports_multi_reference = False
    requires_trained_checkpoint = True

    def __init__(
        self,
        landmarker: DenseFaceLandmarker | None = None,
        *,
        morph_factor: float = 0.75,
    ) -> None:
        self._session = None
        self._in_name: str = "in_face:0"
        self._morph_name: str | None = None
        self._is_nchw: bool = False
        self._out_names: list[str] = []
        self._landmarker = landmarker
        self._morph_factor = float(np.clip(morph_factor, 0.0, 1.0))
        self._last_affine_by_track: dict[int, np.ndarray] = {}

    def load(
        self,
        providers: list[str],
        model_path: Path | None = None,
    ) -> None:
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(f"DeepFaceLive .dfm ONNX model not found: {model_path}")

        session = create_onnx_session(model_path, providers=providers)
        inputs = session.get_inputs()
        if not inputs:
            raise ValueError(f"DFM model has no inputs: {model_path}")

        face_in = next((i for i in inputs if "face" in i.name.lower()), inputs[0])
        self._in_name = face_in.name
        shape = face_in.shape
        if len(shape) == 4:
            # Detect NCHW `[1, 3, H, W]` vs NHWC `[1, H, W, 3]`
            if shape[1] == 3 and shape[3] != 3:
                self._is_nchw = True
                h_dim = shape[2]
            else:
                self._is_nchw = False
                h_dim = shape[1]
            if isinstance(h_dim, int) and h_dim >= 64:
                self.input_size = int(h_dim)

        morph_in = next((i for i in inputs if "morph" in i.name.lower()), None)
        self._morph_name = morph_in.name if morph_in is not None else None
        self._out_names = [o.name for o in session.get_outputs()]
        self._session = session

    def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
        raw_ft = str(identity_spec.extra.get("face_type") or "wf").strip().lower()
        face_type: Literal["wf", "f", "head"] = (
            raw_ft if raw_ft in {"wf", "f", "head"} else "wf"  # type: ignore[assignment]
        )
        return PreparedIdentity(
            backend_name=self.name,
            latent=None,
            metadata={
                "model_path": str(identity_spec.model_path) if identity_spec.model_path else "",
                "resolution": self.input_size,
                "face_type": face_type,
            },
        )

    def swap_face(
        self,
        frame_bgr: np.ndarray,
        target_bbox: np.ndarray,
        target_kps: np.ndarray,
        identity: PreparedIdentity,
        *,
        track_id: int | None = None,
    ) -> SwapperResult:
        if self._session is None:
            raise RuntimeError("DFMSwapperPlugin.load() must be called before swap_face().")

        dense = (
            self._landmarker.detect_in_bbox(frame_bgr, target_bbox)
            if self._landmarker is not None
            else None
        )
        raw_ft = str(identity.metadata.get("face_type") or "wf").strip().lower()
        face_type: Literal["wf", "f", "head"] = (
            raw_ft if raw_ft in {"wf", "f", "head"} else "wf"  # type: ignore[assignment]
        )
        if dense is not None:
            target_crop, M, _ = align_face_rigid_skull(
                frame_bgr, dense.landmarks_px, image_size=self.input_size, face_type=face_type
            )
            if track_id is not None:
                self._last_affine_by_track[track_id] = M.copy()
        else:
            target_crop, M = align_face_5pt(frame_bgr, target_kps, image_size=self.input_size)
            # Steep-angle stabilization: if MediaPipe dropped on a top-down frame, gently damp
            # sudden 1-frame affine rotation/scale jumps against the prior rigid-skull matrix.
            if track_id is not None and track_id in self._last_affine_by_track:
                prev_m = self._last_affine_by_track[track_id]
                # Only blend if translation stayed near the same face (no scene cut)
                t_delta = float(np.linalg.norm(M[:, 2] - prev_m[:, 2]))
                if t_delta < float(self.input_size) * 0.35:
                    M = (0.70 * M + 0.30 * prev_m).astype(np.float32)
                    target_crop = cv2.warpAffine(
                        frame_bgr,
                        M,
                        (self.input_size, self.input_size),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0, 0, 0),
                    )
                self._last_affine_by_track[track_id] = M.copy()

        # DeepFaceLab / DeepFaceLive .dfm models operate on BGR float32 [0, 1]
        inp = target_crop.astype(np.float32) * (1.0 / 255.0)
        if self._is_nchw:
            inp_tensor = np.transpose(inp, (2, 0, 1))[None, ...]
        else:
            inp_tensor = inp[None, ...]

        feed: dict[str, np.ndarray] = {self._in_name: np.ascontiguousarray(inp_tensor, dtype=np.float32)}
        if self._morph_name is not None:
            feed[self._morph_name] = np.array([self._morph_factor], dtype=np.float32)

        raw_outs = self._session.run(self._out_names, feed)
        by_name = {name.lower(): val for name, val in zip(self._out_names, raw_outs)}

        # Map standard DFL / DeepFaceLive output tensor names with positional fallback
        celeb_face = None
        celeb_mask = None
        target_mask = None
        for k, v in by_name.items():
            if "celeb" in k and "mask" in k:
                celeb_mask = v
            elif "celeb" in k and ("face" in k or celeb_face is None):
                celeb_face = v
            elif "face_mask" in k or ("mask" in k and "celeb" not in k):
                target_mask = v

        if celeb_face is None and len(raw_outs) >= 1:
            celeb_face = raw_outs[0]
        if celeb_mask is None and len(raw_outs) >= 2:
            # Standard DFL export order: (out_face_mask, out_celeb_face, out_celeb_face_mask) or (face, celeb_mask, face_mask)
            for v in raw_outs:
                if v is not celeb_face and v is not target_mask:
                    celeb_mask = v
                    break

        assert celeb_face is not None
        out_bgr = _tensor_to_hwc_bgr(celeb_face, self.input_size)
        pred_mask_hw = _tensor_to_hw_mask(celeb_mask, self.input_size)
        tgt_mask_hw = _tensor_to_hw_mask(target_mask, self.input_size)

        return SwapperResult(
            swapped_crop_bgr=out_bgr,
            affine_matrix=M,
            target_crop_bgr=target_crop,
            pred_mask=pred_mask_hw,
            target_mask=tgt_mask_hw,
        )
