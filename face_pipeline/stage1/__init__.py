"""Stage 1: Face detection, scene-cut detection, Re-ID tracking, edits, and QA rendering."""

from .detector import (
    DetectedFace,
    InsightFaceDetector,
    align_face_5pt,
    compute_frontality_score,
)
from .edits import (
    TrackResolver,
    build_tracks_index_from_chunks,
    load_resolved_frame_range,
)
from .pipeline import Stage1Runner, render_annotated_qa_video
from .scene_cut import SceneCutDetector
from .tracker import ReIDFaceTracker

__all__ = [
    "DetectedFace",
    "InsightFaceDetector",
    "ReIDFaceTracker",
    "SceneCutDetector",
    "Stage1Runner",
    "TrackResolver",
    "align_face_5pt",
    "build_tracks_index_from_chunks",
    "compute_frontality_score",
    "load_resolved_frame_range",
    "render_annotated_qa_video",
]
