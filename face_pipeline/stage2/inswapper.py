"""InsightFace InSwapper-128 ONNX backend implementing `BaseFaceSwapper`."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import numpy_helper

from face_pipeline.config import create_onnx_session
from face_pipeline.stage1.detector import align_face_5pt

from .base import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperResult,
    swapper_registry,
)


@swapper_registry.register
class InSwapper128Swapper(BaseFaceSwapper):
    """Stage 2A reference-image swapper using `inswapper_128.onnx` with EMAP latent projection."""

    name = "inswapper_128"
    input_size = 128
    supports_multi_reference = True
    requires_trained_checkpoint = False

    def __init__(self) -> None:
        self._session = None
        self._emap: np.ndarray | None = None
        self._input_names: list[str] = []
        self._output_names: list[str] = []

    def load(
        self,
        providers: list[str],
        model_path: Path | None = None,
    ) -> None:
        if self._session is not None:
            return
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(
                f"InSwapper weights not found at {model_path}. Run `face-pipeline models download inswapper_128`."
            )
        model_proto = onnx.load(str(model_path))
        if not model_proto.graph.initializer:
            raise RuntimeError(f"Invalid ONNX model (missing EMAP initializer): {model_path}")
        self._emap = numpy_helper.to_array(model_proto.graph.initializer[-1]).astype(np.float32)

        self._session = create_onnx_session(model_path, providers=providers)
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_names = [out.name for out in self._session.get_outputs()]

    def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
        if self._emap is None:
            raise RuntimeError("InSwapper128Swapper.load() must be called before prepare_identity().")
        if identity_spec.centroid_embedding is None:
            raise ValueError("InSwapper128Swapper requires a non-empty `centroid_embedding`.")

        emb = np.asarray(identity_spec.centroid_embedding, dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm
        latent = np.dot(emb, self._emap)
        latent_norm = float(np.linalg.norm(latent))
        if latent_norm > 1e-6:
            latent = latent / latent_norm

        return PreparedIdentity(
            backend_name=self.name,
            latent=latent.astype(np.float32),
            metadata={"ref_set_id": identity_spec.ref_set_id},
        )

    def swap_face(
        self,
        frame_bgr: np.ndarray,
        target_bbox: np.ndarray,
        target_kps: np.ndarray,
        identity: PreparedIdentity,
    ) -> SwapperResult:
        if self._session is None:
            raise RuntimeError("InSwapper128Swapper is not loaded.")

        target_crop, M = align_face_5pt(frame_bgr, target_kps, image_size=self.input_size)
        blob = cv2.dnn.blobFromImage(
            target_crop,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
        )

        pred = self._session.run(
            self._output_names,
            {self._input_names[0]: blob, self._input_names[1]: identity.latent},
        )[0]
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        bgr_fake = np.clip(255.0 * img_fake, 0.0, 255.0).astype(np.uint8)[:, :, ::-1]
        return SwapperResult(
            swapped_crop_bgr=bgr_fake,
            affine_matrix=M,
            target_crop_bgr=target_crop,
        )
