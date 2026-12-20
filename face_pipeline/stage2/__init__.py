"""Stage 2: Pluggable face swapping (Stage 2A reference-image & Stage 2B custom models) and faceset export."""

from .base import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperRegistry,
    swapper_registry,
)
from .blending import FaceCompositor, LandmarkSmoother, lab_color_transfer
from .enhancer import FaceEnhancer
from .faceset_exporter import AlignedFacesetExporter
from .inswapper import InSwapper128Swapper
from .pipeline import Stage2Runner
from .reference_fusion import analyze_reference_set, fuse_embeddings

__all__ = [
    "AlignedFacesetExporter",
    "BaseFaceSwapper",
    "FaceCompositor",
    "FaceEnhancer",
    "IdentitySpec",
    "InSwapper128Swapper",
    "LandmarkSmoother",
    "PreparedIdentity",
    "Stage2Runner",
    "SwapperRegistry",
    "analyze_reference_set",
    "fuse_embeddings",
    "lab_color_transfer",
    "swapper_registry",
]
