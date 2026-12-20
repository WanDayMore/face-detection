"""Phase 2.1 tests: 5-pt alignment, frontality score, and SceneCutDetector."""

from __future__ import annotations

import numpy as np

from face_pipeline.stage1.detector import align_face_5pt, compute_frontality_score
from face_pipeline.stage1.scene_cut import SceneCutDetector


def test_align_face_5pt_and_frontality():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    # Frontal symmetric 5-pt landmarks
    frontal_kps = np.array(
        [
            [120.0, 100.0],
            [200.0, 100.0],
            [160.0, 130.0],
            [130.0, 165.0],
            [190.0, 165.0],
        ],
        dtype=np.float32,
    )
    # Strongly turned profile landmarks (nose far past right eye)
    profile_kps = np.array(
        [
            [120.0, 100.0],
            [160.0, 100.0],
            [185.0, 130.0],
            [130.0, 165.0],
            [165.0, 165.0],
        ],
        dtype=np.float32,
    )

    aligned_112, M112 = align_face_5pt(img, frontal_kps, image_size=112)
    assert aligned_112.shape == (112, 112, 3)
    assert M112.shape == (2, 3)

    aligned_256, _ = align_face_5pt(img, frontal_kps, image_size=256)
    assert aligned_256.shape == (256, 256, 3)

    f_score = compute_frontality_score(frontal_kps)
    p_score = compute_frontality_score(profile_kps)
    assert f_score > 0.9
    assert p_score < f_score


def test_scene_cut_detector_on_steady_and_cut_frames():
    det = SceneCutDetector(threshold=0.40)
    dark_scene = np.full((180, 320, 3), (20, 25, 45), dtype=np.uint8)
    bright_scene = np.full((180, 320, 3), (210, 180, 30), dtype=np.uint8)

    assert det.update(dark_scene) is False  # First frame
    assert det.update(dark_scene) is False  # Steady frame
    assert det.update(bright_scene) is True  # Hard scene cut
    assert det.update(bright_scene) is False  # Settled into new scene
