"""Phase 22.1 Unit, Smoke & Integration Tests: Parallelized Stage 1 Keyframe Pool & Async QA Annotation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_pipeline.config import Stage1Config
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.body_scene_analyzer import (
    BodySceneAnalyzer,
    NudeNetDetection,
    PersonEnvelope,
)
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.storage import (
    BodyPartAnnotation,
    ClothingAnnotation,
    FrameDetection,
    WorkspaceManager,
)
from face_pipeline.video import AsyncVideoWriter, probe_video


class _StubPose:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.delay_sec = delay_sec

    def detect(
        self, frame_bgr: np.ndarray, faces: list[FrameDetection]
    ) -> tuple[list[BodyPartAnnotation], list[PersonEnvelope]]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        tid = faces[0].track_id if faces else None
        parts = [
            BodyPartAnnotation(kind="stomach", bbox=[80.0, 120.0, 160.0, 200.0], score=0.91, track_id=tid),
            BodyPartAnnotation(kind="hand_left", bbox=[40.0, 140.0, 75.0, 180.0], score=0.88, track_id=tid),
        ]
        envs = [PersonEnvelope(track_id=tid, full_bbox=[30.0, 20.0, 210.0, 230.0], head_bbox=[80.0, 20.0, 160.0, 100.0])]
        return parts, envs


class _StubClothes:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.delay_sec = delay_sec

    def detect(
        self,
        frame_bgr: np.ndarray,
        envelopes: list[PersonEnvelope],
        faces: list[FrameDetection],
    ) -> list[ClothingAnnotation]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        # In serial mode envelopes is populated; in parallel mode BodySceneAnalyzer re-associates track_id after join
        tid = envelopes[0].track_id if envelopes else None
        return [
            ClothingAnnotation(
                category="upper_clothes",
                bbox=[70.0, 95.0, 170.0, 195.0],
                score=0.93,
                area_ratio=0.18,
                track_id=tid,
            )
        ]


class _StubNudeNet:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.delay_sec = delay_sec

    def detect(self, frame_bgr: np.ndarray) -> list[NudeNetDetection]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        return [
            NudeNetDetection(
                label="BELLY_COVERED",
                bbox=[85.0, 125.0, 155.0, 195.0],
                score=0.89,
            )
        ]


class _DummyFaceDet:
    def __init__(self) -> None:
        self.bbox = np.array([85.0, 30.0, 155.0, 100.0], dtype=np.float32)
        self.kps = np.array(
            [[105.0, 55.0], [135.0, 55.0], [120.0, 70.0], [108.0, 86.0], [132.0, 86.0]],
            dtype=np.float32,
        )
        self.det_score = 0.96
        self.kps_106 = None
        self.embedding = None


class _StubDetector:
    def load(self) -> None:
        return

    def detect(self, frame_bgr: np.ndarray) -> list[Any]:
        return [_DummyFaceDet()]

    def extract_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        vec = np.ones((512,), dtype=np.float32)
        return vec / np.linalg.norm(vec)


# ---------------------------------------------------------------------------
# Unit + Integration Test: Bit-identical serial vs parallel output & measurable speedup
# ---------------------------------------------------------------------------


def test_parallel_body_scene_analyzer_bit_identical_and_faster_than_serial(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models")
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    faces = [
        FrameDetection(
            track_id=1,
            bbox=[85.0, 30.0, 155.0, 100.0],
            kps=[[105.0, 55.0], [135.0, 55.0], [120.0, 70.0], [108.0, 86.0], [132.0, 86.0]],
            det_score=0.96,
        )
    ]

    serial = BodySceneAnalyzer(
        reg,
        pose_analyzer=_StubPose(delay_sec=0.06),  # type: ignore[arg-type]
        clothes_segmenter=_StubClothes(delay_sec=0.06),  # type: ignore[arg-type]
        nudenet_analyzer=_StubNudeNet(delay_sec=0.06),  # type: ignore[arg-type]
        parallel=False,
    )
    parallel = BodySceneAnalyzer(
        reg,
        pose_analyzer=_StubPose(delay_sec=0.06),  # type: ignore[arg-type]
        clothes_segmenter=_StubClothes(delay_sec=0.06),  # type: ignore[arg-type]
        nudenet_analyzer=_StubNudeNet(delay_sec=0.06),  # type: ignore[arg-type]
        parallel=True,
    )
    try:
        t0 = time.perf_counter()
        res_serial = serial.analyze_frame(0, frame, faces)
        dt_serial = time.perf_counter() - t0

        t1 = time.perf_counter()
        res_parallel = parallel.analyze_frame(0, frame, faces)
        dt_parallel = time.perf_counter() - t1

        # Exact bit-identical observational output
        assert [p.model_dump() for p in res_parallel.body_parts] == [
            p.model_dump() for p in res_serial.body_parts
        ]
        assert [c.model_dump() for c in res_parallel.clothes] == [
            c.model_dump() for c in res_serial.clothes
        ]
        assert [a.model_dump() for a in res_parallel.attire] == [
            a.model_dump() for a in res_serial.attire
        ]
        assert res_parallel.scene_tags == res_serial.scene_tags
        # Clothing track_id was properly re-associated from pose envelope
        assert res_parallel.clothes[0].track_id == 1

        # Concurrent execution must be measurably faster than 3x serial 60ms (~180ms vs ~65ms)
        assert dt_parallel < dt_serial * 0.75
    finally:
        parallel.close()


# ---------------------------------------------------------------------------
# Smoke + Exception Propagation Test: Parallel Stage1Runner + Async QA Annotation
# ---------------------------------------------------------------------------


def test_stage1_runner_async_qa_fifo_and_exception_propagation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    src_video = tmp_path / "synthetic.mp4"
    with AsyncVideoWriter(src_video, width=256, height=256, fps=15.0, prefer_nvenc=False) as w:
        for i in range(6):
            frame = np.full((256, 256, 3), i * 30, dtype=np.uint8)
            w.write_frame(frame)

    meta = probe_video(src_video, relative_path="source/synthetic.mp4")
    proj = ws.create_project("parallel_smoke", meta)
    dest = ws.source_dir(proj.project_id) / "synthetic.mp4"
    dest.write_bytes(src_video.read_bytes())

    reg = ModelRegistry(ws.models_dir)
    analyzer = BodySceneAnalyzer(
        reg,
        interval=3,
        pose_analyzer=_StubPose(),  # type: ignore[arg-type]
        clothes_segmenter=_StubClothes(),  # type: ignore[arg-type]
        nudenet_analyzer=_StubNudeNet(),  # type: ignore[arg-type]
        parallel=True,
    )
    try:
        runner = Stage1Runner(
            ws,
            device="cpu",
            detector=_StubDetector(),  # type: ignore[arg-type]
            body_scene_analyzer=analyzer,
            auto_download_optional_models=False,
        )
        cfg = Stage1Config(
            chunk_frames=30,
            render_annotated_qa=True,
            enable_demographics=False,
            scene_analysis_interval=3,
        )
        idx = runner.run(proj.project_id, config=cfg)
        assert idx.total_frames == 6
        assert len(idx.tracks) == 1
        qa_mp4 = ws.stage1_dir(proj.project_id) / "annotated_qa.mp4"
        assert qa_mp4.is_file() and qa_mp4.stat().st_size > 0
        obs = ws.load_observations_report(proj.project_id)
        assert obs is not None and obs.total_frames == 6
    finally:
        analyzer.close()

    # Verify exception propagation from background QA annotation thread
    proj2 = ws.create_project("parallel_err", meta)
    (ws.source_dir(proj2.project_id) / "synthetic.mp4").write_bytes(src_video.read_bytes())

    def _boom(*args: Any, **kwargs: Any) -> np.ndarray:
        raise RuntimeError("simulated draw_frame_annotations crash")

    monkeypatch.setattr("face_pipeline.stage1.pipeline.draw_frame_annotations", _boom)
    runner2 = Stage1Runner(
        ws,
        device="cpu",
        detector=_StubDetector(),  # type: ignore[arg-type]
        auto_download_optional_models=False,
    )
    with pytest.raises(RuntimeError, match="simulated draw_frame_annotations crash"):
        runner2.run(
            proj2.project_id,
            config=Stage1Config(
                render_annotated_qa=True,
                enable_demographics=False,
                enable_body_part_detection=False,
                enable_clothes_detection=False,
                enable_attire_classification=False,
            ),
        )
