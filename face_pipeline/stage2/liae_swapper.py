"""Stage 2B LIAE-UD Swapper Plugin implementing `BaseFaceSwapper` using trained PyTorch `inference.pt`."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from face_pipeline.dense.landmarker import DenseFaceLandmarker, align_face_rigid_skull
from face_pipeline.stage1.detector import align_face_5pt
from face_pipeline.training.model import LIAEUDModel

from .base import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperResult,
    swapper_registry,
)


@swapper_registry.register
class LIAEUDSwapperPlugin(BaseFaceSwapper):
    """Per-subject trained PyTorch LIAE-UD swapper returning high-res RGB face + learned soft mask."""

    name = "liae_ud"
    input_size = 256
    supports_multi_reference = False
    requires_trained_checkpoint = True

    def __init__(self, landmarker: DenseFaceLandmarker | None = None) -> None:
        self._model: LIAEUDModel | None = None
        self._device: torch.device = torch.device("cpu")
        self._landmarker = landmarker
        self._hparams: dict = {}

    def load(
        self,
        providers: list[str],
        model_path: Path | None = None,
    ) -> None:
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(f"Trained LIAE-UD inference bundle not found: {model_path}")

        use_cuda = "CUDAExecutionProvider" in providers and torch.cuda.is_available()
        self._device = torch.device("cuda" if use_cuda else "cpu")

        bundle = torch.load(str(model_path), map_location=self._device, weights_only=False)
        hparams = bundle.get("hparams")
        if not hparams:
            raise ValueError(f"Invalid LIAE-UD bundle (missing hparams): {model_path}")

        self._hparams = dict(hparams)
        self.input_size = int(hparams["resolution"])
        model = LIAEUDModel(
            resolution=hparams["resolution"],
            ae_dims=hparams["ae_dims"],
            e_dims=hparams["e_dims"],
            d_dims=hparams["d_dims"],
        ).to(self._device)
        state_key = "ema_state_dict" if "ema_state_dict" in bundle else "ema"
        model.load_state_dict(bundle[state_key])
        model.eval()
        self._model = model

    def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
        return PreparedIdentity(
            backend_name=self.name,
            latent=None,
            metadata={
                "model_path": str(identity_spec.model_path) if identity_spec.model_path else "",
                "resolution": self.input_size,
            },
        )

    def swap_face(
        self,
        frame_bgr: np.ndarray,
        target_bbox: np.ndarray,
        target_kps: np.ndarray,
        identity: PreparedIdentity,
    ) -> SwapperResult:
        if self._model is None:
            raise RuntimeError("LIAEUDSwapperPlugin.load() must be called before swap_face().")

        # Prefer rigid 478-pt skull alignment when DenseFaceLandmarker is available (zero jaw wobble)
        dense = (
            self._landmarker.detect_in_bbox(frame_bgr, target_bbox)
            if self._landmarker is not None
            else None
        )
        if dense is not None:
            target_crop, M, _ = align_face_rigid_skull(
                frame_bgr, dense.landmarks_px, image_size=self.input_size
            )
        else:
            target_crop, M = align_face_5pt(frame_bgr, target_kps, image_size=self.input_size)

        rgb = cv2.cvtColor(target_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1)))[None, ...].to(self._device)

        with torch.no_grad():
            swap_rgb, swap_mask = self._model.swap(tensor)

        out_rgb = swap_rgb[0].detach().float().clamp(0.0, 1.0).cpu().numpy()
        out_bgr = cv2.cvtColor((np.transpose(out_rgb, (1, 2, 0)) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        pred_mask = swap_mask[0, 0].detach().float().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

        return SwapperResult(
            swapped_crop_bgr=out_bgr,
            affine_matrix=M,
            target_crop_bgr=target_crop,
            pred_mask=pred_mask,
        )
