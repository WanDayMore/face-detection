"""Optional ONNX Face Enhancer (GFPGAN v1.4 / CodeFormer) with blend weight control."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session


class FaceEnhancer:
    """Restores crisp facial details on swapped crops using GFPGAN or CodeFormer ONNX."""

    def __init__(
        self,
        backend: Literal["none", "gfpgan", "codeformer"] = "none",
        blend: float = 0.75,
    ) -> None:
        self.backend = backend
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self._session = None
        self._input_names: list[str] = []
        self._output_names: list[str] = []
        self._size = 512

    def load(self, providers: list[str], model_path: Path | None) -> None:
        if self.backend == "none" or self._session is not None:
            return
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(f"Enhancer model '{self.backend}' not found at {model_path}")

        self._session = create_onnx_session(model_path, providers=providers)
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_names = [out.name for out in self._session.get_outputs()]
        shape = self._session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self._size = int(shape[2])

    def enhance(self, face_bgr: np.ndarray) -> np.ndarray:
        """Enhance an aligned BGR face crop and blend back with original crop."""
        if self.backend == "none" or self._session is None or self.blend <= 1e-4:
            return face_bgr

        orig_h, orig_w = face_bgr.shape[:2]
        resized = cv2.resize(face_bgr, (self._size, self._size), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        inp = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)

        feed: dict[str, np.ndarray] = {self._input_names[0]: inp}
        if len(self._input_names) > 1:
            # CodeFormer expects a fidelity weight scalar `w`
            feed[self._input_names[1]] = np.array([0.5], dtype=np.float64)

        out = self._session.run(self._output_names, feed)[0][0]
        out = np.clip(out, -1.0, 1.0)
        out = (out + 1.0) * 0.5
        out = np.transpose(out, (1, 2, 0))
        out_bgr = cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        if (orig_w, orig_h) != (self._size, self._size):
            # Upsample base crop to enhanced resolution for cleaner warp-back when possible
            base_up = cv2.resize(face_bgr, (self._size, self._size), interpolation=cv2.INTER_CUBIC)
            blended = cv2.addWeighted(out_bgr, self.blend, base_up, 1.0 - self.blend, 0.0)
            return cv2.resize(blended, (orig_w, orig_h), interpolation=cv2.INTER_AREA)

        return cv2.addWeighted(out_bgr, self.blend, face_bgr, 1.0 - self.blend, 0.0)
