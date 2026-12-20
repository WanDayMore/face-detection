"""Phase 2.4 tests: Stage1Runner chunked execution, resume from checkpoint, and QA re-rendering."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from face_pipeline.config import Stage1Config
from face_pipeline.stage1.detector import DetectedFace
from face_pipeline.stage1.pipeline import Stage1Runner, render_annotated_qa_video
from face_pipeline.storage import TrackEditFile, TrackEditOp, WorkspaceManager
from face_pipeline.video import probe_video


class _StubDetector:
    """Deterministic detector returning 2 tracked faces on our synthetic video without ONNX weights."""

    def __init__(self, fail_on_frame: int | None = None) -> None:
        self.fail_on_frame = fail_on_frame
        self._calls = 0
        rng1 = np.random.default_rng(11)
        rng2 = np.random.default_rng(22)
        v1 = rng1.standard_normal(512).astype(np.float32)
        v2 = rng2.standard_normal(512).astype(np.float32)
        self.e1 = v1 / float(np.linalg.norm(v1))
        self.e2 = v2 / float(np.linalg.norm(v2))

    def load(self) -> None:
        return None

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        if self.fail_on_frame is not None and self._calls == self.fail_on_frame:
            raise RuntimeError("Simulated Colab disconnect")
        self._calls += 1
        # Two deterministic boxes matching the ovals drawn in conftest.py
        f1 = DetectedFace(
            bbox=np.array([60.0, 70.0, 125.0, 150.0], dtype=np.float32),
            det_score=0.95,
            kps=np.array(
                [[78.0, 100.0], [106.0, 100.0], [92.0, 115.0], [82.0, 132.0], [102.0, 132.0]],
                dtype=np.float32,
            ),
        )
        f2 = DetectedFace(
            bbox=np.array([200.0, 85.0, 260.0, 160.0], dtype=np.float32),
            det_score=0.91,
            kps=np.array(
                [[215.0, 112.0], [245.0, 112.0], [230.0, 126.0], [218.0, 142.0], [242.0, 142.0]],
                dtype=np.float32,
            ),
        )
        return [f1, f2]

    def extract_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        return self.e1.copy() if float(kps[0, 0]) < 150.0 else self.e2.copy()


def test_stage1_chunked_interrupt_resume_and_qa_rerender(synthetic_video: Path, tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("ResumeTest", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    cfg = Stage1Config(chunk_frames=30, render_annotated_qa=True, expected_primary_faces=2)

    # First run fails on frame 40 (chunk 0 [0..29] is already committed to checkpoint!)
    runner_fail = Stage1Runner(ws, device="cpu", detector=_StubDetector(fail_on_frame=40))
    try:
        runner_fail.run(proj.project_id, config=cfg)
        assert False, "Expected simulated crash"
    except RuntimeError as exc:
        assert "Simulated Colab disconnect" in str(exc)

    ckpt = ws.load_checkpoint(ws.stage1_checkpoint_path(proj.project_id))
    assert ckpt is not None
    assert ckpt.completed_chunks == [0]
    assert ckpt.last_frame_idx == 29

    # Resume run completes chunk 1 [30..59] with persistent Track IDs!
    runner_ok = Stage1Runner(ws, device="cpu", detector=_StubDetector())
    index = runner_ok.run(proj.project_id, config=cfg)

    assert len(index.chunk_files) == 2
    assert len(index.tracks) == 2
    assert all(t.role == "primary" for t in index.tracks)
    assert all(t.frame_count == 60 for t in index.tracks)

    # Annotated QA MP4 exists and preserves original audio
    qa_path = ws.stage1_dir(proj.project_id) / "annotated_qa.mp4"
    assert qa_path.is_file()
    qa_meta = probe_video(qa_path)
    assert qa_meta.frame_count == 60
    assert qa_meta.has_audio is True

    # Apply non-destructive edit and re-render QA video
    ws.save_edits(
        proj.project_id,
        TrackEditFile(
            operations=[
                TrackEditOp(id="r1", op="rename", track_id=1, label="Alice"),
                TrackEditOp(id="i2", op="ignore", track_id=2, ignored=True),
            ]
        ),
    )
    rebuilt = render_annotated_qa_video(ws, proj.project_id, device="cpu")
    assert rebuilt.is_file()
    rebuilt_meta = probe_video(rebuilt)
    assert rebuilt_meta.frame_count == 60
    assert rebuilt_meta.has_audio is True
