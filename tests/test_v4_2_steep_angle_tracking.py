"""V4.2 Phase 25 tests: Steep-angle ROI rescue, pitch-aware frontality, and optical-flow gap bridging."""

from __future__ import annotations

import numpy as np

from face_pipeline.config import Stage1Config
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import (
    DetectedFace,
    InsightFaceDetector,
    compute_frontality_score,
)
from face_pipeline.stage1.steep_angle_bridge import (
    bridge_steep_angle_gaps,
    make_flow_gray,
)
from face_pipeline.stage1.tracker import ReIDFaceTracker
from face_pipeline.storage.schemas import FrameDetection, FrameRecord


def _frontal_kps(cx: float = 200.0, cy: float = 200.0, scale: float = 1.0) -> np.ndarray:
    return np.array(
        [
            [cx - 20 * scale, cy - 18 * scale],
            [cx + 20 * scale, cy - 18 * scale],
            [cx, cy + 4 * scale],
            [cx - 15 * scale, cy + 24 * scale],
            [cx + 15 * scale, cy + 24 * scale],
        ],
        dtype=np.float32,
    )


def test_compute_frontality_penalizes_steep_vertical_pitch():
    frontal = _frontal_kps(200.0, 200.0, scale=1.0)
    # Steep top-down foreshortening: nose pushed almost down to mouth line & vertical span compressed
    top_down = np.array(
        [
            [180.0, 195.0],
            [220.0, 195.0],
            [200.0, 211.0],
            [188.0, 214.0],
            [212.0, 214.0],
        ],
        dtype=np.float32,
    )
    score_front = compute_frontality_score(frontal)
    score_top = compute_frontality_score(top_down)
    assert score_front > 0.85
    assert score_top < score_front * 0.70


def test_detect_in_roi_with_rotations_recovers_tilted_face(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    det = InsightFaceDetector(model_registry=reg, device="cpu", enable_landmarks_106=False, enable_genderage=False)

    # Stub _det_model that only detects a face when the ROI has been rotated (call #2 -> angle -35)
    calls = {"n": 0}

    class _StubDetModel:
        det_thresh = 0.45

        def detect(self, img, max_num=0, metric="default"):
            calls["n"] += 1
            h, w = img.shape[:2]
            if calls["n"] == 1:
                # Upright zoomed ROI fails to detect tilted face
                return np.empty((0, 5), dtype=np.float32), None
            cx, cy = w * 0.5, h * 0.5
            bbox = np.array([[cx - 45, cy - 50, cx + 45, cy + 50, 0.55]], dtype=np.float32)
            kps = _frontal_kps(cx, cy, scale=1.0)[None, ...]
            return bbox, kps

    det._det_model = _StubDetModel()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pred_bbox = np.array([260.0, 180.0, 360.0, 280.0], dtype=np.float32)

    rescued = det.detect_in_roi_with_rotations(frame, pred_bbox, angles=[-35, 35], rescue_thresh=0.28)
    assert rescued is not None
    assert rescued.rescue_angle_deg == -35.0
    assert rescued.det_score >= 0.50
    # Center of inverse-projected bbox must stay close to predicted center (310, 230)
    rcx = 0.5 * (rescued.bbox[0] + rescued.bbox[2])
    rcy = 0.5 * (rescued.bbox[1] + rescued.bbox[3])
    assert abs(rcx - 310.0) < 15.0
    assert abs(rcy - 230.0) < 15.0


def test_tracker_triggers_rescue_for_missing_active_track():
    cfg = Stage1Config(enable_steep_angle_rescue=True)
    tracker = ReIDFaceTracker(cfg)
    emb = np.ones(512, dtype=np.float32)
    emb /= np.linalg.norm(emb)

    base_bbox = np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32)
    base_kps = _frontal_kps(150.0, 150.0)

    # Establish track #1 over 2 frames
    for fidx in (0, 1):
        res = tracker.update(
            fidx,
            [DetectedFace(bbox=base_bbox, det_score=0.92, kps=base_kps, embedding=emb)],
            is_scene_cut=False,
        )
        assert len(res) == 1 and res[0].track_id == 1

    # Frame 2: upright detector drops the face, rescue_fn recovers it at +35 deg
    rescue_called = {"count": 0}

    def _rescue(pred_box: np.ndarray) -> DetectedFace | None:
        rescue_called["count"] += 1
        return DetectedFace(
            bbox=pred_box.copy(),
            det_score=0.39,
            kps=base_kps,
            rescue_angle_deg=35.0,
        )

    res2 = tracker.update(2, [], is_scene_cut=False, rescue_fn=_rescue)
    assert rescue_called["count"] == 1
    assert len(res2) == 1
    assert res2[0].track_id == 1
    assert res2[0].rescue_angle_deg == 35.0


def test_bridge_steep_angle_gaps_bridges_shot_and_blocks_scene_cut():
    def _mk_face(cx: float) -> FrameDetection:
        return FrameDetection(
            track_id=1,
            bbox=[cx - 40, 100.0, cx + 40, 180.0],
            det_score=0.90,
            kps=_frontal_kps(cx, 140.0).tolist(),
        )

    # Create 10 frames: track present at 0, 1, missing 2..4 (continuous), present 5,
    # scene cut at 7, missing 6..8, present 9
    records: list[FrameRecord] = []
    grays: dict[int, tuple[np.ndarray, float, float]] = {}
    for f in range(10):
        img = np.full((240, 320, 3), 40 + f * 5, dtype=np.uint8)
        grays[f] = make_flow_gray(img, max_width=320)
        faces = []
        if f in (0, 1, 5, 9):
            faces = [_mk_face(100.0 + f * 10.0)]
        records.append(FrameRecord(frame_idx=f, pts_sec=f / 30.0, is_scene_cut=(f == 7), faces=faces))

    inserted = bridge_steep_angle_gaps(records, gray_frames=grays, max_gap_frames=8)
    # Only frames 2, 3, 4 should be bridged (gap 6..8 crosses scene_cut at frame 7!)
    assert inserted == 3
    for f in (2, 3, 4):
        assert len(records[f].faces) == 1
        assert records[f].faces[0].track_id == 1
        assert records[f].faces[0].interpolated is True
    for f in (6, 7, 8):
        assert len(records[f].faces) == 0
