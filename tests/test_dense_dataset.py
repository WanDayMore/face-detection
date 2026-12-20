"""Phase 7.4 tests: 5-min cap enforcement, Source Diversity Audit (photos + clip), and Dense Faceset extraction."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_pipeline.config import Stage1Config
from face_pipeline.dense.dataset_builder import (
    analyze_source_dataset,
    compute_diversity_metrics,
    extract_dense_source_faceset,
    extract_dense_target_faceset,
    validate_v2_duration_or_trim,
)
from face_pipeline.dense.landmarker import DenseLandmarksResult
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.storage import (
    SourceSampleReport,
    TrimWindow,
    VideoMetadata,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from tests.test_dense_geometry import _synthetic_478_landmarks
from tests.test_stage1_pipeline import _StubDetector


class _StubDenseLandmarker:
    def __init__(self) -> None:
        self._i = 0

    def detect_in_bbox(self, frame_bgr: np.ndarray, bbox=None) -> DenseLandmarksResult:
        self._i += 1
        # Cycle through diverse poses & expressions across calls
        yaws = [-26.0, -14.0, 0.0, 14.0, 26.0]
        pitches = [-12.0, 0.0, 12.0]
        yaw = yaws[self._i % len(yaws)]
        pitch = pitches[self._i % len(pitches)]
        mouth_open = 0.45 if (self._i % 3 == 0) else 0.05
        smile = 0.65 if (self._i % 4 == 0) else 0.10
        blink = 0.50 if (self._i % 5 == 0) else 0.02
        return DenseLandmarksResult(
            landmarks_px=_synthetic_478_landmarks(mouth_drop_px=mouth_open * 30.0, yaw_shift_px=yaw * 0.5),
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=0.0,
            mouth_open=mouth_open,
            smile_score=smile,
            eye_blink=blink,
        )


def test_five_minute_cap_and_trim_window_enforcement():
    long_video = VideoMetadata(
        filename="hour_podcast.mp4",
        relative_path="source/hour_podcast.mp4",
        width=1920,
        height=1080,
        fps=30.0,
        frame_count=108_000,
        duration_sec=3600.0,
    )
    # Without trim window, > 5-minute video is rejected
    with pytest.raises(ValueError, match="5 minutes"):
        validate_v2_duration_or_trim(long_video, trim_window=None)

    # With valid <= 5-minute trim window, accepted cleanly
    sf, ef = validate_v2_duration_or_trim(long_video, trim_window=TrimWindow(start_sec=60.0, end_sec=300.0))
    assert sf == 1800
    assert ef == 9000

    # Short video (<= 5 min) accepted without trim window
    short_video = long_video.model_copy(update={"frame_count": 3000, "duration_sec": 100.0})
    assert validate_v2_duration_or_trim(short_video, trim_window=None) == (0, 3000)


def test_diversity_metrics_ready_vs_insufficient():
    # Insufficient: only 5 frontal neutral photos in identical lighting
    poor = [
        SourceSampleReport(
            filename=f"p{i}.jpg",
            relative_path=f"p{i}.jpg",
            detected=True,
            accepted=True,
            yaw_deg=0.0,
            pitch_deg=0.0,
            mean_luma=120.0,
            mouth_open=0.02,
            smile_score=0.05,
        )
        for i in range(5)
    ]
    yaw_c, _, expr_c, _, _, readiness, tips = compute_diversity_metrics(poor)
    assert readiness == "insufficient"
    assert yaw_c <= 0.25
    assert expr_c <= 0.30
    assert any("open-mouth" in t for t in tips)


def test_source_diversity_audit_and_dense_faceset_extraction(synthetic_video: Path, tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("V2DenseTest", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    # 1. Stage 1 tracking
    Stage1Runner(ws, device="cpu", detector=_StubDetector()).run(
        proj.project_id, config=Stage1Config(chunk_frames=30, render_annotated_qa=False)
    )

    # 2. Create source dataset with 22 textured photos (varied brightness) + optional short source clip
    src_dir = ws.source_dataset_dir(proj.project_id, "src_actor")
    src_dir.mkdir(parents=True, exist_ok=True)
    for i in range(22):
        # High-contrast textured pattern so Laplacian sharpness passes easily
        img = np.full((240, 240, 3), 50 + (i * 8) % 160, dtype=np.uint8)
        cv2.rectangle(img, (60, 60), (180, 180), (240, 220, 200), 2)
        cv2.line(img, (60, 60), (180, 180), (10, 10, 10), 2)
        cv2.imwrite(str(src_dir / f"photo_{i:02d}.png"), img)
    shutil.copy2(synthetic_video, src_dir / "ref_clip.mp4")

    stub_det = _StubDetector()
    stub_lm = _StubDenseLandmarker()
    report = analyze_source_dataset(
        src_dir,
        dataset_id="src_actor",
        name="Actor A",
        detector=stub_det,
        landmarker=stub_lm,
        project_root=ws.project_dir(proj.project_id),
        max_video_frames=10,
    )
    assert report.photo_count == 22
    assert report.video_frames_extracted == 10
    assert report.accepted_count >= 25
    assert report.readiness == "ready"
    assert report.yaw_coverage >= 0.8
    assert report.expression_coverage >= 0.75

    # 3. Extract dense aligned source faceset (images + masks + priority_masks + dense_meta.json)
    src_out = extract_dense_source_faceset(
        ws,
        proj.project_id,
        "src_actor",
        detector=stub_det,
        resolution=192,
        landmarker=stub_lm,
    )
    src_meta = json.loads((src_out / "dense_meta.json").read_text(encoding="utf-8"))
    assert src_meta["resolution"] == 192
    assert src_meta["count"] >= 22
    first_src = src_meta["samples"][0]
    assert cv2.imread(str(src_out / first_src["image"])).shape == (192, 192, 3)
    assert cv2.imread(str(src_out / first_src["mask"]), cv2.IMREAD_GRAYSCALE).shape == (192, 192)
    assert cv2.imread(str(src_out / first_src["priority_mask"]), cv2.IMREAD_GRAYSCALE).shape == (192, 192)

    # 4. Extract dense aligned target faceset for Track 1 with a TrimWindow [0.5s, 2.5s]
    dst_out = extract_dense_target_faceset(
        ws,
        proj.project_id,
        track_id=1,
        trim_window=TrimWindow(start_sec=0.5, end_sec=2.5),
        resolution=192,
        sample_every_n=2,
        landmarker=stub_lm,
    )
    dst_meta = json.loads((dst_out / "dense_meta.json").read_text(encoding="utf-8"))
    assert dst_meta["kind"] == "target"
    assert dst_meta["track_id"] == 1
    assert dst_meta["start_frame"] == 10
    assert dst_meta["end_frame"] == 50
    assert dst_meta["count"] == 20
    assert dst_meta["samples"][0]["used_478_dense"] is True


def test_multiple_source_reference_videos_do_not_overwrite_and_auto_extract_on_worker(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws = WorkspaceManager(tmp_path / "ws_multi_vid")
    meta = probe_video(synthetic_video, relative_path="source/target.mp4")
    proj = ws.create_project("MultiRefVid", meta)

    src_dir = ws.source_dataset_dir(proj.project_id, "src_multi")
    src_dir.mkdir(parents=True, exist_ok=True)
    # 2 photos + 3 separate reference training videos
    for i in range(2):
        img = np.full((240, 240, 3), 120 + i * 20, dtype=np.uint8)
        cv2.rectangle(img, (60, 60), (180, 180), (240, 220, 200), 2)
        cv2.imwrite(str(src_dir / f"portrait_{i}.png"), img)
    shutil.copy2(synthetic_video, src_dir / "ref_interview.mp4")
    shutil.copy2(synthetic_video, src_dir / "ref_outdoor.mp4")
    shutil.copy2(synthetic_video, src_dir / "ref_studio.mp4")

    stub_det = _StubDetector()
    stub_lm = _StubDenseLandmarker()

    # 1. Worker-side extract_dense_source_faceset WITHOUT prior local analyze_source_dataset
    #    must automatically extract frames from ALL 3 videos without filename collisions!
    src_out = extract_dense_source_faceset(
        ws,
        proj.project_id,
        "src_multi",
        detector=stub_det,
        resolution=192,
        landmarker=stub_lm,
    )
    src_meta = json.loads((src_out / "dense_meta.json").read_text(encoding="utf-8"))
    assert src_meta["video_count"] == 3
    assert len(src_meta["video_filenames"]) == 3
    extracted_files = sorted((src_dir / "extracted_video_frames").glob("*.jpg"))
    assert any(f.name.startswith("vid_00_ref_interview_f") for f in extracted_files)
    assert any(f.name.startswith("vid_01_ref_outdoor_f") for f in extracted_files)
    assert any(f.name.startswith("vid_02_ref_studio_f") for f in extracted_files)
    assert src_meta["count"] == 2 + len(extracted_files)

    # 2. Diversity audit with max_video_frames=10 extracts 10 frames per video = 30 total (no overwrites)
    report = analyze_source_dataset(
        src_dir,
        dataset_id="src_multi",
        name="Multi-Video Lead",
        detector=stub_det,
        landmarker=stub_lm,
        project_root=ws.project_dir(proj.project_id),
        max_video_frames=10,
    )
    assert report.photo_count == 2
    assert report.video_count == 3
    assert len(report.video_filenames) == 3
    assert report.video_frames_extracted == 30
