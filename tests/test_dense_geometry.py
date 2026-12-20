"""Phase 7.2 tests: 478-pt rigid skull alignment invariance, 3x eye/mouth priority masks & Euler pose."""

from __future__ import annotations

import numpy as np

from face_pipeline.dense.landmarker import (
    LEFT_EYE_POLY,
    OUTER_LIPS_POLY,
    RIGHT_EYE_POLY,
    RIGID_SKULL_INDICES,
    RIGID_TEMPLATE_256,
    align_face_rigid_skull,
    build_eye_mouth_priority_mask,
    estimate_euler_from_478,
    estimate_rigid_skull_affine,
    extract_expression_metrics,
)


def _synthetic_478_landmarks(mouth_drop_px: float = 0.0, yaw_shift_px: float = 0.0) -> np.ndarray:
    """Create deterministic 478x3 face landmarks centered in a 320x320 frame."""
    pts = np.full((478, 3), [160.0, 160.0, 0.0], dtype=np.float32)

    # Populate eye polygons centered on the symmetric rigid eye positions (left ~125, right ~195)
    for i, idx in enumerate(LEFT_EYE_POLY):
        ang = 2.0 * np.pi * i / len(LEFT_EYE_POLY)
        pts[idx, :2] = [125.0 + 14.0 * np.cos(ang), 140.0 + 6.0 * np.sin(ang)]
    for i, idx in enumerate(RIGHT_EYE_POLY):
        ang = 2.0 * np.pi * i / len(RIGHT_EYE_POLY)
        pts[idx, :2] = [195.0 + 14.0 * np.cos(ang), 140.0 + 6.0 * np.sin(ang)]

    # Place exact rigid skull anchors shifted into frame center (symmetric around x=160)
    for idx, tmpl in zip(RIGID_SKULL_INDICES, RIGID_TEMPLATE_256):
        pts[idx, 0] = tmpl[0] + 32.0
        pts[idx, 1] = tmpl[1] + 32.0

    # Apply nose yaw shift if requested (leaving eye corners fixed)
    pts[1, 0] += yaw_shift_px
    # Forehead & chin for pitch calculation
    pts[10, :2] = [160.0, 88.0]
    pts[152, :2] = [160.0, 260.0 + mouth_drop_px]

    # Populate lips polygon (drops lower lip downward when mouth_drop_px > 0)
    for i, idx in enumerate(OUTER_LIPS_POLY):
        ang = 2.0 * np.pi * i / len(OUTER_LIPS_POLY)
        y_off = (12.0 + mouth_drop_px) * np.sin(ang) if np.sin(ang) > 0 else 8.0 * np.sin(ang)
        pts[idx, :2] = [160.0 + 24.0 * np.cos(ang), 215.0 + y_off]

    pts[13, :2] = [160.0, 212.0]
    pts[14, :2] = [160.0, 214.0 + mouth_drop_px]
    pts[61, :2] = [134.0, 215.0]
    pts[291, :2] = [186.0, 215.0]
    pts[159, :2] = [125.0, 134.0]
    pts[145, :2] = [125.0, 146.0]
    pts[386, :2] = [195.0, 134.0]
    pts[374, :2] = [195.0, 146.0]
    return pts


def test_rigid_skull_alignment_is_invariant_to_mouth_opening():
    closed_pts = _synthetic_478_landmarks(mouth_drop_px=0.0)
    wide_open_pts = _synthetic_478_landmarks(mouth_drop_px=35.0)

    M_closed = estimate_rigid_skull_affine(closed_pts, image_size=256)
    M_open = estimate_rigid_skull_affine(wide_open_pts, image_size=256)
    # Rigid skull anchors exclude jaw/chin/lips -> transform must be bit-for-bit identical!
    np.testing.assert_allclose(M_closed, M_open, atol=1e-5)

    frame = np.full((320, 320, 3), 120, dtype=np.uint8)
    for res in (192, 256, 384):
        aligned, M, aligned_pts = align_face_rigid_skull(frame, closed_pts, image_size=res)
        assert aligned.shape == (res, res, 3)
        assert M.shape == (2, 3)
        assert aligned_pts.shape == (478, 2)


def test_eye_mouth_priority_mask_and_euler_expressions():
    pts = _synthetic_478_landmarks(mouth_drop_px=18.0, yaw_shift_px=15.0)
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    _, _, aligned_pts = align_face_rigid_skull(frame, pts, image_size=256)

    prio = build_eye_mouth_priority_mask(aligned_pts, image_size=256, eye_mouth_weight=3.0)
    assert prio.shape == (256, 256)
    assert float(prio.min()) >= 0.99
    assert float(prio.max()) >= 2.7  # Eyes & lips weighted ~3.0x
    # Corner background / outer cheek stays near 1.0
    assert float(prio[5, 5]) <= 1.05

    yaw, pitch, roll = estimate_euler_from_478(pts)
    assert yaw > 5.0  # Nose shifted right -> positive yaw
    assert abs(roll) < 5.0
    assert -60.0 <= pitch <= 60.0

    # Geometric expression extraction detects open mouth cleanly
    mouth_open, smile, blink = extract_expression_metrics(pts)
    assert mouth_open > 0.35
    assert 0.0 <= smile <= 1.0
    assert 0.0 <= blink <= 1.0

    # Blendshape dict override takes precedence when provided
    mo_bs, sm_bs, bl_bs = extract_expression_metrics(
        pts,
        blendshapes={
            "jawOpen": 0.72,
            "mouthSmileLeft": 0.60,
            "mouthSmileRight": 0.80,
            "eyeBlinkLeft": 0.10,
            "eyeBlinkRight": 0.20,
        },
    )
    assert abs(mo_bs - 0.72) < 1e-4
    assert abs(sm_bs - 0.70) < 1e-4
    assert abs(bl_bs - 0.15) < 1e-4
