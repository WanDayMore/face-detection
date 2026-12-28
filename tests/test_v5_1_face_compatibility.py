"""V5.1 Tests: ₱0 Local CPU Face Compatibility Analyzer, 8-Criterion Scorer, Wireframe Overlay & FastAPI Routes."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.dense.compatibility import (
    extract_facial_profile,
    render_compatibility_wireframe_png,
    score_compatibility_profiles,
)
from face_pipeline.dense.landmarker import (
    FACE_OVAL_POLY,
    LEFT_BROW_POLY,
    LEFT_EYE_POLY,
    OUTER_LIPS_POLY,
    RIGHT_BROW_POLY,
    RIGHT_EYE_POLY,
    DenseLandmarksResult,
)
from face_pipeline.stage1.detector import DetectedFace
from face_pipeline.storage.schemas import FrameDetection, FrameRecord, VideoMetadata
from face_pipeline.video.writer import ChunkedVideoWriter
from server.app import create_app


def _make_synthetic_478(
    *,
    eye_height_scale: float = 1.0,
    eye_width_scale: float = 1.0,
    face_height_scale: float = 1.0,
    jaw_width_scale: float = 1.0,
    nose_width_scale: float = 1.0,
    mouth_width_scale: float = 1.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    eye_blink: float = 0.05,
    mouth_open: float = 0.04,
    smile_score: float = 0.10,
) -> DenseLandmarksResult:
    """Build deterministic synthetic 478-pt 3D landmarks in a 512x512 frame with tunable anatomical ratios."""
    pts = np.zeros((478, 3), dtype=np.float32)
    cx, cy = 256.0, 256.0
    # Default neutral coordinates
    pts[:, 0] = cx
    pts[:, 1] = cy

    # Outer skull / face oval (bizygomatic width = 220, height = 270 * face_height_scale)
    w_half = 110.0
    h_half = 135.0 * face_height_scale
    pts[234, :2] = [cx - w_half, cy - 8.0]
    pts[454, :2] = [cx + w_half, cy - 8.0]
    pts[127, :2] = [cx - w_half * 0.96, cy - 28.0]
    pts[356, :2] = [cx + w_half * 0.96, cy - 28.0]
    pts[10, :2] = [cx, cy - h_half]
    pts[151, :2] = [cx, cy - h_half * 0.72]
    pts[152, :2] = [cx, cy + h_half]

    # Bigonial jaw corners (172 left, 397 right)
    jaw_half = w_half * 0.76 * jaw_width_scale
    pts[172, :2] = [cx - jaw_half, cy + h_half * 0.56]
    pts[397, :2] = [cx + jaw_half, cy + h_half * 0.56]

    # Populate face oval ring smoothly around the perimeter
    for k, idx in enumerate(FACE_OVAL_POLY):
        if idx in (10, 152, 234, 454, 127, 356, 172, 397):
            continue
        ang = (2.0 * np.pi * k / len(FACE_OVAL_POLY)) - 0.5 * np.pi
        pts[idx, 0] = cx + np.cos(ang) * w_half * (jaw_width_scale if np.sin(ang) > 0.35 else 1.0)
        pts[idx, 1] = cy + np.sin(ang) * h_half

    # Eyes (canonical neutral eye width = 46, height = 16)
    eye_w = 46.0 * eye_width_scale
    eye_h = 16.0 * eye_height_scale * (1.0 - 0.85 * eye_blink)
    l_cx, r_cx, eye_y = cx - 48.0, cx + 48.0, cy - 26.0

    pts[33, :2] = [l_cx - 0.5 * eye_w, eye_y]
    pts[133, :2] = [l_cx + 0.5 * eye_w, eye_y]
    pts[159, :2] = [l_cx, eye_y - 0.5 * eye_h]
    pts[145, :2] = [l_cx, eye_y + 0.5 * eye_h]
    for k, idx in enumerate(LEFT_EYE_POLY):
        if idx in (33, 133, 159, 145):
            continue
        ang = 2.0 * np.pi * k / len(LEFT_EYE_POLY)
        pts[idx, :2] = [l_cx + 0.5 * eye_w * np.cos(ang), eye_y + 0.5 * eye_h * np.sin(ang)]

    pts[362, :2] = [r_cx - 0.5 * eye_w, eye_y]
    pts[263, :2] = [r_cx + 0.5 * eye_w, eye_y]
    pts[386, :2] = [r_cx, eye_y - 0.5 * eye_h]
    pts[374, :2] = [r_cx, eye_y + 0.5 * eye_h]
    for k, idx in enumerate(RIGHT_EYE_POLY):
        if idx in (362, 263, 386, 374):
            continue
        ang = 2.0 * np.pi * k / len(RIGHT_EYE_POLY)
        pts[idx, :2] = [r_cx + 0.5 * eye_w * np.cos(ang), eye_y + 0.5 * eye_h * np.sin(ang)]

    # Eyebrows
    pts[105, :2] = [l_cx, eye_y - 24.0]
    pts[334, :2] = [r_cx, eye_y - 24.0]
    for k, idx in enumerate(LEFT_BROW_POLY):
        if idx != 105:
            t = (k / max(1, len(LEFT_BROW_POLY) - 1)) - 0.5
            pts[idx, :2] = [l_cx + t * eye_w * 1.15, eye_y - 24.0 + abs(t) * 6.0]
    for k, idx in enumerate(RIGHT_BROW_POLY):
        if idx != 334:
            t = (k / max(1, len(RIGHT_BROW_POLY) - 1)) - 0.5
            pts[idx, :2] = [r_cx + t * eye_w * 1.15, eye_y - 24.0 + abs(t) * 6.0]

    # Nose
    pts[168, :2] = [cx, eye_y - 4.0]
    pts[6, :2] = [cx, eye_y + 12.0]
    pts[1, :2] = [cx, cy + 28.0 * face_height_scale]
    nose_half = 22.0 * nose_width_scale
    pts[129, :2] = [cx - nose_half, cy + 32.0 * face_height_scale]
    pts[358, :2] = [cx + nose_half, cy + 32.0 * face_height_scale]

    # Mouth & lips
    mouth_y = cy + 68.0 * face_height_scale
    mouth_half = 44.0 * mouth_width_scale * (1.0 + 0.15 * smile_score)
    lip_half_h = 11.0 + 18.0 * mouth_open
    pts[61, :2] = [cx - mouth_half, mouth_y]
    pts[291, :2] = [cx + mouth_half, mouth_y]
    pts[0, :2] = [cx, mouth_y - lip_half_h]
    pts[17, :2] = [cx, mouth_y + lip_half_h]
    pts[13, :2] = [cx, mouth_y - 2.0 - 8.0 * mouth_open]
    pts[14, :2] = [cx, mouth_y + 2.0 + 8.0 * mouth_open]
    for k, idx in enumerate(OUTER_LIPS_POLY):
        if idx in (61, 291, 0, 17):
            continue
        ang = 2.0 * np.pi * k / len(OUTER_LIPS_POLY)
        pts[idx, :2] = [cx + mouth_half * np.cos(ang), mouth_y + lip_half_h * np.sin(ang)]

    # Cheek skin sample points
    for idx, (dx, dy) in [
        (50, (-62, 18)),
        (101, (-48, 12)),
        (118, (-54, 4)),
        (280, (62, 18)),
        (330, (48, 12)),
        (347, (54, 4)),
    ]:
        pts[idx, :2] = [cx + dx, cy + dy]

    return DenseLandmarksResult(
        landmarks_px=pts,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=0.0,
        mouth_open=mouth_open,
        smile_score=smile_score,
        eye_blink=eye_blink,
    )


def _make_skin_frame(bgr_color: tuple[int, int, int] = (155, 185, 225)) -> np.ndarray:
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    frame[:, :] = bgr_color
    return frame


def test_identical_geometry_scores_excellent_and_recommends_liae(tmp_path: Path) -> None:
    frame = _make_skin_frame((150, 182, 224))
    ref_profiles = [extract_facial_profile(_make_synthetic_478(), frame) for _ in range(4)]
    tgt_profiles = [extract_facial_profile(_make_synthetic_478(), frame) for _ in range(4)]

    (
        overall,
        grade,
        _summary,
        criteria,
        warnings,
        mitigation,
        ref_pts,
        tgt_pts,
        ref_thumb,
        tgt_thumb,
        ref_n,
        tgt_n,
    ) = score_compatibility_profiles(ref_profiles, tgt_profiles, mode="source_dataset")

    assert overall >= 95.0
    assert grade == "excellent"
    assert len(criteria) == 8
    assert mitigation.recommended_archi == "liae-udt"
    assert mitigation.recommended_pretrained_model == "dfl_wf_256_rtm"
    assert not warnings
    assert ref_n == 4 and tgt_n == 4

    out_png = render_compatibility_wireframe_png(
        ref_pts,
        tgt_pts,
        criteria,
        overall,
        grade,
        tmp_path / "overlay.png",
        ref_thumb=ref_thumb,
        tgt_thumb=tgt_thumb,
    )
    assert out_png.is_file()
    rendered = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
    assert rendered is not None and rendered.shape == (512, 512, 3)
    assert float(rendered.std()) > 10.0


def test_big_eye_target_vs_small_eye_ref_triggers_df_udt_mitigation() -> None:
    """User's exact scenario: large-eyed target vs smaller almond-eyed reference should warn & recommend DF-UDT."""
    frame = _make_skin_frame((150, 182, 224))
    ref_profiles = [
        extract_facial_profile(_make_synthetic_478(eye_height_scale=0.72, eye_width_scale=0.88), frame)
        for _ in range(4)
    ]
    tgt_profiles = [
        extract_facial_profile(_make_synthetic_478(eye_height_scale=1.35, eye_width_scale=1.10), frame)
        for _ in range(4)
    ]

    overall, grade, summary, criteria, _warnings, mitigation, *_ = score_compatibility_profiles(
        ref_profiles,
        tgt_profiles,
        mode="quick_candidate",
    )
    eye_crit = next(c for c in criteria if c.key == "eye_ratio")
    assert eye_crit.score < 45.0
    assert eye_crit.direction == "ref_smaller"
    assert "enlarge" in eye_crit.explanation.lower() or "third-person" in eye_crit.explanation.lower()
    assert grade in ("moderate", "high_risk")
    assert overall < 70.0
    assert "third-person" in summary.lower()
    assert mitigation.recommended_archi == "df-udt"
    assert mitigation.recommended_true_face_power == 0.01
    assert mitigation.recommended_pretrained_model == "scratch"
    assert mitigation.uses_scratch_df is True
    assert mitigation.recommended_total_steps == 80_000

    # Verify custom cached DF-UDT drop-in is auto-picked instead of scratch when available
    *_rest, mit_cached = score_compatibility_profiles(
        ref_profiles,
        tgt_profiles,
        mode="quick_candidate",
        available_pretrained=[
            {"key": "dfl_wf_256_rtm", "archi": "liae-udt", "present": True},
            {"key": "my_custom_df_udt_256", "archi": "df-udt", "present": True},
        ],
    )[:6]
    assert mit_cached.recommended_archi == "df-udt"
    assert mit_cached.recommended_pretrained_model == "my_custom_df_udt_256"
    assert mit_cached.uses_scratch_df is False


def test_asymmetric_jaw_penalty_and_neutral_filtering() -> None:
    frame = _make_skin_frame((150, 182, 224))
    tgt = [extract_facial_profile(_make_synthetic_478(jaw_width_scale=1.0), frame) for _ in range(4)]
    ref_narrower = [extract_facial_profile(_make_synthetic_478(jaw_width_scale=0.84), frame) for _ in range(4)]
    ref_wider = [extract_facial_profile(_make_synthetic_478(jaw_width_scale=1.18), frame) for _ in range(4)]

    _, _, _, crit_narrow, _, mit_narrow, *_ = score_compatibility_profiles(ref_narrower, tgt)
    _, _, _, crit_wide, warnings_wide, _mit_wide, *_ = score_compatibility_profiles(ref_wider, tgt)

    jaw_narrow = next(c for c in crit_narrow if c.key == "jaw_silhouette")
    jaw_wide = next(c for c in crit_wide if c.key == "jaw_silhouette")
    assert jaw_narrow.direction == "ref_narrower"
    assert jaw_wide.direction == "ref_wider"
    # Narrower ref jaw is penalized less harshly than wider ref jaw and increases LaMa jaw dilate
    assert jaw_narrow.score > jaw_wide.score
    assert mit_narrow.recommended_jaw_inpaint_dilate_px >= 13
    assert any("wider" in w.lower() for w in warnings_wide)

    # Neutral filtering: blinking/yawning outliers should be ignored when >= 3 neutral frames exist
    mixed_ref = [extract_facial_profile(_make_synthetic_478(), frame) for _ in range(3)] + [
        extract_facial_profile(_make_synthetic_478(eye_blink=0.90, mouth_open=0.75), frame) for _ in range(2)
    ]
    overall_mixed, _g, _s, _c, warn_mixed, _m, _rp, _tp, _rt, _tt, ref_neutral_used, _tn = (
        score_compatibility_profiles(mixed_ref, tgt)
    )
    assert ref_neutral_used == 3
    assert overall_mixed >= 95.0
    assert not warn_mixed

    # All non-neutral samples -> relaxed fallback warning emitted
    all_blinking = [
        extract_facial_profile(_make_synthetic_478(eye_blink=0.55, yaw_deg=20.0), frame) for _ in range(3)
    ]
    _, _, _, _, warn_relaxed, *_ = score_compatibility_profiles(all_blinking, tgt)
    assert any("neutral" in w.lower() for w in warn_relaxed)


class _StubDetector:
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        h, w = frame_bgr.shape[:2]
        return [
            DetectedFace(
                bbox=np.array([w * 0.2, h * 0.15, w * 0.8, h * 0.85], dtype=np.float32),
                det_score=0.98,
                kps=np.array(
                    [[w * 0.4, h * 0.4], [w * 0.6, h * 0.4], [w * 0.5, h * 0.55], [w * 0.42, h * 0.68], [w * 0.58, h * 0.68]],
                    dtype=np.float32,
                ),
            )
        ]


class _ColorCodedLandmarker:
    """Stub landmarker returning distinct eye proportions based on mean blue channel so API tests are deterministic."""

    def detect_in_bbox(self, frame_bgr: np.ndarray, bbox=None) -> DenseLandmarksResult:
        mean_b = float(frame_bgr[:, :, 0].mean())
        if mean_b > 180.0:
            # Target / matching large-eyed face
            return _make_synthetic_478(eye_height_scale=1.30, eye_width_scale=1.08)
        if mean_b < 80.0:
            # Mismatched smaller almond-eyed candidate
            return _make_synthetic_478(eye_height_scale=0.72, eye_width_scale=0.88)
        # Close match candidate
        return _make_synthetic_478(eye_height_scale=1.24, eye_width_scale=1.04)


def test_v5_1_compatibility_api_e2e_and_df_udt_pretrained_guard(tmp_path: Path) -> None:
    app = create_app(
        workspace_root=tmp_path / "ws",
        detector_factory=lambda _reg: _StubDetector(),
        landmarker_factory=lambda _reg: _ColorCodedLandmarker(),
    )
    client = TestClient(app)
    ws = app.state.pipeline.ws

    # 1. Create synthetic project with a short video & Stage 1 chunk for Track #1
    vid_path = tmp_path / "target.mp4"
    with ChunkedVideoWriter(vid_path, width=512, height=512, fps=25.0, prefer_nvenc=False) as w:
        tgt_frame = _make_skin_frame((210, 185, 220))  # mean_b=210 -> large-eyed target
        for _ in range(12):
            w.write_frame(tgt_frame)

    proj = ws.create_project(
        name="Compat Test",
        video_meta=VideoMetadata(
            filename="target.mp4",
            relative_path="source/target.mp4",
            width=512,
            height=512,
            fps=25.0,
            frame_count=12,
            duration_sec=0.48,
            has_audio=False,
        ),
    )
    shutil.copy2(vid_path, ws.source_dir(proj.project_id) / "target.mp4")
    chunk_dir = ws.stage1_chunks_dir(proj.project_id)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    with open(chunk_dir / "chunk_0000.jsonl", "w", encoding="utf-8") as fh:
        for idx in range(12):
            rec = FrameRecord(
                frame_idx=idx,
                pts_sec=idx / 25.0,
                faces=[
                    FrameDetection(
                        track_id=1,
                        bbox=[100.0, 80.0, 412.0, 430.0],
                        det_score=0.98,
                        kps=[[200, 210], [312, 210], [256, 280], [210, 340], [302, 340]],
                    )
                ],
            )
            fh.write(rec.model_dump_json() + "\n")

    # Helper to encode synthetic JPEG bytes
    def _jpg_bytes(bgr: tuple[int, int, int]) -> bytes:
        ok, buf = cv2.imencode(".jpg", _make_skin_frame(bgr))
        assert ok
        return buf.tobytes()

    # 2. Screen two candidates via Quick Candidate Screener (1-5 photos)
    r_bad = client.post(
        f"/api/projects/{proj.project_id}/compatibility/screen-candidate",
        data={"candidate_name": "Small-Eye Ref", "track_id": "1"},
        files=[
            ("candidate_photos", ("c1.jpg", _jpg_bytes((50, 185, 220)), "image/jpeg")),
            ("candidate_photos", ("c2.jpg", _jpg_bytes((55, 185, 220)), "image/jpeg")),
        ],
    )
    assert r_bad.status_code == 201, r_bad.text
    bad_rep = r_bad.json()
    assert bad_rep["mitigation"]["recommended_archi"] == "df-udt"
    assert bad_rep["grade"] in ("moderate", "high_risk")

    r_good = client.post(
        f"/api/projects/{proj.project_id}/compatibility/screen-candidate",
        data={"candidate_name": "Close-Match Ref", "track_id": "1"},
        files=[
            ("candidate_photos", ("g1.jpg", _jpg_bytes((130, 185, 220)), "image/jpeg")),
            ("candidate_photos", ("g2.jpg", _jpg_bytes((135, 185, 220)), "image/jpeg")),
        ],
    )
    assert r_good.status_code == 201, r_good.text
    good_rep = r_good.json()
    assert good_rep["overall_score"] > bad_rep["overall_score"]

    # 3. Screen with Target Photo Override (no track_id needed!)
    r_override = client.post(
        f"/api/projects/{proj.project_id}/compatibility/screen-candidate",
        data={"candidate_name": "Pre-Stage1 Candidate"},
        files=[
            ("candidate_photos", ("p1.jpg", _jpg_bytes((130, 185, 220)), "image/jpeg")),
            ("target_photos", ("t1.jpg", _jpg_bytes((210, 185, 220)), "image/jpeg")),
        ],
    )
    assert r_override.status_code == 201, r_override.text
    assert r_override.json()["target_source"] == "target_photos"

    # 4. Leaderboard is ranked descending by overall_score & overlay PNG streams cleanly
    r_list = client.get(f"/api/projects/{proj.project_id}/compatibility")
    assert r_list.status_code == 200
    reports = r_list.json()["reports"]
    assert len(reports) == 3
    scores = [r["overall_score"] for r in reports]
    assert scores == sorted(scores, reverse=True)

    r_ov = client.get(f"/api/projects/{proj.project_id}/compatibility/{bad_rep['report_id']}/overlay")
    assert r_ov.status_code == 200
    assert r_ov.headers["content-type"] == "image/png"
    assert len(r_ov.content) > 1000

    # 5. Apply VFX mitigation persists recommended_vfx_config onto ProjectManifest
    r_vfx = client.post(
        f"/api/projects/{proj.project_id}/compatibility/{bad_rep['report_id']}/apply-vfx-mitigation"
    )
    assert r_vfx.status_code == 200
    reloaded = ws.load_project(proj.project_id)
    assert reloaded.recommended_vfx_config is not None

    # 6. Upload a Source Dataset & run /evaluate-dataset
    r_ds = client.post(
        f"/api/projects/{proj.project_id}/source-datasets",
        data={"name": "Main Dataset", "analyze": "false"},
        files=[("files", ("s1.jpg", _jpg_bytes((130, 185, 220)), "image/jpeg"))],
    )
    assert r_ds.status_code == 201
    ds_id = r_ds.json()["dataset_id"]

    r_eval = client.post(
        f"/api/projects/{proj.project_id}/compatibility/evaluate-dataset",
        json={"source_dataset_id": ds_id, "track_id": 1},
    )
    assert r_eval.status_code == 201, r_eval.text
    assert r_eval.json()["mode"] == "source_dataset"
    assert r_eval.json()["source_dataset_id"] == ds_id

    # 7. DF-UDT safety guard: pairing df-udt with LIAE pretrained base returns HTTP 400
    r_guard = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_256_rtm",
            "pretrained_model": "dfl_wf_256_rtm",
            "archi": "df-udt",
            "target": "aws",
            "auto_run_local": False,
        },
    )
    assert r_guard.status_code == 400
    assert "cannot load liae pretrained" in r_guard.json()["detail"].lower()

    # Pairing df-udt with 'scratch' succeeds (HTTP 201)
    r_ok_df = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_256_rtm",
            "pretrained_model": "scratch",
            "archi": "df-udt",
            "true_face_power": 0.01,
            "total_steps": 80000,
            "target": "aws",
            "auto_run_local": False,
        },
    )
    assert r_ok_df.status_code == 201, r_ok_df.text
    assert r_ok_df.json()["run"]["config"]["archi"] == "df-udt"
    assert r_ok_df.json()["run"]["config"]["pretrained_model"] == "scratch"

    # 8. Delete report from leaderboard
    r_del = client.delete(f"/api/projects/{proj.project_id}/compatibility/{bad_rep['report_id']}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
