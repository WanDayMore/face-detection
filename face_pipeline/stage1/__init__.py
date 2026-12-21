"""Stage 1: Face detection, scene-cut detection, Re-ID tracking, multi-modal observations, and QA rendering."""

from .body_scene_analyzer import (
    BodySceneAnalyzer,
    ClothesSegmenter,
    NudeNetObservationalAnalyzer,
    PoseAndHandsAnalyzer,
    classify_attire_observation,
)
from .demographics import (
    FAIRFACE_AGE_BRACKETS,
    FAIRFACE_GENDER_LABELS,
    FAIRFACE_RACE_LABELS,
    FairFaceClassifier,
    FairFacePrediction,
    TrackDemographicsAggregator,
)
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
from .observations import build_observations_report_from_chunks, merge_face_demographics
from .pipeline import Stage1Runner, draw_frame_annotations, render_annotated_qa_video
from .scene_cut import SceneCutDetector
from .tracker import ReIDFaceTracker

__all__ = [
    "FAIRFACE_AGE_BRACKETS",
    "FAIRFACE_GENDER_LABELS",
    "FAIRFACE_RACE_LABELS",
    "BodySceneAnalyzer",
    "ClothesSegmenter",
    "DetectedFace",
    "FairFaceClassifier",
    "FairFacePrediction",
    "InsightFaceDetector",
    "NudeNetObservationalAnalyzer",
    "PoseAndHandsAnalyzer",
    "ReIDFaceTracker",
    "SceneCutDetector",
    "Stage1Runner",
    "TrackDemographicsAggregator",
    "TrackResolver",
    "align_face_5pt",
    "build_observations_report_from_chunks",
    "build_tracks_index_from_chunks",
    "classify_attire_observation",
    "compute_frontality_score",
    "draw_frame_annotations",
    "load_resolved_frame_range",
    "merge_face_demographics",
    "render_annotated_qa_video",
]
