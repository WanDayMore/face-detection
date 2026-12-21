"""Stage 2B pluggable swapper contract (`BaseFaceSwapper`) and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np


@dataclass
class IdentitySpec:
    """Target identity input for Stage 2A (reference embeddings) or Stage 2B (trained checkpoint)."""

    mode: Literal["reference_set", "trained_model"]
    ref_set_id: str | None = None
    centroid_embedding: np.ndarray | None = None
    model_path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedIdentity:
    """Backend-specific precomputed identity payload ready for per-frame swapping."""

    backend_name: str
    latent: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SwapperResult:
    """Output of a single face swap call."""

    swapped_crop_bgr: np.ndarray  # Aligned swapped face crop (e.g. 128/224/256/320/384)
    affine_matrix: np.ndarray     # 2x3 affine matrix mapping original frame -> aligned crop
    target_crop_bgr: np.ndarray   # Original aligned target face crop (for occlusion & color matching)
    pred_mask: np.ndarray | None = None    # Optional float32 [0, 1] source/celeb face mask (`out_celeb_face_mask`)
    target_mask: np.ndarray | None = None  # Optional float32 [0, 1] target face mask (`out_face_mask` for jaw inpaint)


class BaseFaceSwapper(ABC):
    """Abstract interface implemented by Stage 2A (`inswapper_128`) and Stage 2B custom trained models."""

    name: str = "base"
    input_size: int = 128
    supports_multi_reference: bool = True
    requires_trained_checkpoint: bool = False

    @abstractmethod
    def load(
        self,
        providers: list[str],
        model_path: Path | None = None,
    ) -> None:
        """Load underlying ONNX / DFM / PyTorch weights."""

    @abstractmethod
    def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
        """Convert reference embeddings or checkpoint config into a fast per-frame latent."""

    @abstractmethod
    def swap_face(
        self,
        frame_bgr: np.ndarray,
        target_bbox: np.ndarray,
        target_kps: np.ndarray,
        identity: PreparedIdentity,
    ) -> SwapperResult:
        """Swap the face at `(target_bbox, target_kps)` returning aligned crop + transform."""


class SwapperRegistry:
    """Dynamic plugin registry for Stage 2A and Stage 2B custom face swapper backends."""

    def __init__(self) -> None:
        self._backends: dict[str, type[BaseFaceSwapper]] = {}

    def register(self, cls: type[BaseFaceSwapper]) -> type[BaseFaceSwapper]:
        self._backends[cls.name] = cls
        return cls

    def get(self, name: str) -> type[BaseFaceSwapper]:
        if name not in self._backends:
            available = ", ".join(sorted(self._backends.keys()))
            raise KeyError(f"Unknown swapper backend '{name}'. Available: [{available}]")
        return self._backends[name]

    def list_backends(self) -> list[dict[str, Any]]:
        return [
            {
                "name": cls.name,
                "input_size": cls.input_size,
                "supports_multi_reference": cls.supports_multi_reference,
                "requires_trained_checkpoint": cls.requires_trained_checkpoint,
            }
            for cls in self._backends.values()
        ]


swapper_registry = SwapperRegistry()
