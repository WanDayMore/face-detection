"""Stage 2: Pluggable face swapping (Stage 2A reference-image & Stage 2B custom models) and faceset export."""

from .base import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperRegistry,
    SwapperResult,
    swapper_registry,
)
from .blending import FaceCompositor, LandmarkSmoother, lab_color_transfer
from .enhancer import FaceEnhancer
from .faceset_exporter import AlignedFacesetExporter
from .inswapper import InSwapper128Swapper
from .liae_swapper import LIAEUDSwapperPlugin
from .pipeline import Stage2Runner
from .reference_fusion import analyze_reference_set, fuse_embeddings
from .vfx_compositor import (
    TemporalMaskSmoother,
    VFXCompositor,
    apply_directional_relighting,
    laplacian_pyramid_blend,
    lct_color_transfer,
    match_sensor_grain,
    poisson_seamless_blend,
    sot_color_transfer,
)

__all__ = [
    "AlignedFacesetExporter",
    "BaseFaceSwapper",
    "FaceCompositor",
    "FaceEnhancer",
    "IdentitySpec",
    "InSwapper128Swapper",
    "LIAEUDSwapperPlugin",
    "LandmarkSmoother",
    "PreparedIdentity",
    "Stage2Runner",
    "SwapperRegistry",
    "SwapperResult",
    "TemporalMaskSmoother",
    "VFXCompositor",
    "analyze_reference_set",
    "apply_directional_relighting",
    "fuse_embeddings",
    "lab_color_transfer",
    "laplacian_pyramid_blend",
    "lct_color_transfer",
    "match_sensor_grain",
    "poisson_seamless_blend",
    "sot_color_transfer",
    "swapper_registry",
]
