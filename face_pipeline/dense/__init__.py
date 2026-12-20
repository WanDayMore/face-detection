"""V2 Dense 478-point 3D facial geometry, BiSeNet 19-class semantic parsing, and diversity-audited datasets."""

from .dataset_builder import (
    analyze_source_dataset,
    compute_diversity_metrics,
    ensure_source_video_frames_extracted,
    extract_dense_source_faceset,
    extract_dense_target_faceset,
    validate_v2_duration_or_trim,
)
from .landmarker import (
    DenseFaceLandmarker,
    DenseLandmarksResult,
    align_face_rigid_skull,
    build_eye_mouth_priority_mask,
    estimate_euler_from_478,
    extract_expression_metrics,
)
from .parser import (
    BISENET_CLASSES,
    FACE_CORE_CLASSES,
    OCCLUDER_CLASSES,
    BiSeNetFaceParser,
    mask_from_parsing_map,
)

__all__ = [
    "BISENET_CLASSES",
    "FACE_CORE_CLASSES",
    "OCCLUDER_CLASSES",
    "BiSeNetFaceParser",
    "DenseFaceLandmarker",
    "DenseLandmarksResult",
    "align_face_rigid_skull",
    "analyze_source_dataset",
    "build_eye_mouth_priority_mask",
    "compute_diversity_metrics",
    "ensure_source_video_frames_extracted",
    "estimate_euler_from_478",
    "extract_dense_source_faceset",
    "extract_dense_target_faceset",
    "extract_expression_metrics",
    "mask_from_parsing_map",
    "validate_v2_duration_or_trim",
]
