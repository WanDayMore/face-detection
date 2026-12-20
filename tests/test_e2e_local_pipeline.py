"""Phase 6.2 End-to-End Local CPU Verification: Ingest -> Stage 1 + QA -> Edits -> Faceset -> Stage 2 Swap."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.config import FacesetExportConfig, Stage1Config, Stage2Config
from face_pipeline.stage1.detector import DetectedFace
from face_pipeline.stage1.edits import TrackResolver, build_tracks_index_from_chunks
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.stage2 import AlignedFacesetExporter, Stage2Runner
from face_pipeline.storage import (
    ReferenceSetMeta,
    TrackEditFile,
    TrackEditOp,
    TrackSwapAssignment,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from tests.conftest import create_synthetic_video
from tests.test_stage2_pipeline import _MockSwapper


class _ThreeFaceMultiShotDetector:
    """Simulates 2 primary subjects across a scene cut + 1 brief spurious track (Track 3) & 1 background face (Track 4)."""

    def __init__(self) -> None:
        self._frame = 0
        self.e1 = self._u(10)
        self.e2 = self._u(20)
        self.e3 = self._u(30)
        self.e4 = self._u(40)

    @staticmethod
    def _u(seed: int) -> np.ndarray:
        v = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
        return v / float(np.linalg.norm(v))

    def load(self) -> None:
        return None

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        f = self._frame
        self._frame += 1
        # Shift Guest's framing after the frame-30 camera cut (realistic angle switch)
        rx1, ry1, rx2, ry2 = (225.0, 55.0, 285.0, 130.0) if f >= 30 else (195.0, 80.0, 255.0, 155.0)
        faces = [
            DetectedFace(
                bbox=np.array([50.0, 65.0, 120.0, 145.0], dtype=np.float32),
                det_score=0.96,
                kps=np.array(
                    [[70.0, 95.0], [100.0, 95.0], [85.0, 112.0], [74.0, 130.0], [96.0, 130.0]],
                    dtype=np.float32,
                ),
            ),
            DetectedFace(
                bbox=np.array([rx1, ry1, rx2, ry2], dtype=np.float32),
                det_score=0.92,
                kps=np.array(
                    [
                        [rx1 + 15.0, ry1 + 28.0],
                        [rx1 + 45.0, ry1 + 28.0],
                        [rx1 + 30.0, ry1 + 42.0],
                        [rx1 + 19.0, ry1 + 58.0],
                        [rx1 + 41.0, ry1 + 58.0],
                    ],
                    dtype=np.float32,
                ),
            ),
        ]
        # Brief background passerby on frames 10..15
        if 10 <= f <= 15:
            faces.append(
                DetectedFace(
                    bbox=np.array([130.0, 15.0, 168.0, 58.0], dtype=np.float32),
                    det_score=0.53,
                    kps=np.array(
                        [[140.0, 28.0], [158.0, 28.0], [149.0, 38.0], [142.0, 48.0], [156.0, 48.0]],
                        dtype=np.float32,
                    ),
                )
            )
        return faces

    def extract_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        x0 = float(kps[0, 0])
        if x0 < 110.0:
            return self.e1.copy()
        if x0 > 180.0:
            # Simulate Track 2 briefly getting split after frame 30 (new embedding) so user merges 3 -> 2
            return self.e3.copy() if self._frame > 30 else self.e2.copy()
        return self.e4.copy()


def test_full_e2e_local_cpu_pipeline(tmp_path: Path):
    # 1. Generate multi-shot video with AAC audio and ingest into workspace
    src_video = create_synthetic_video(
        tmp_path / "multishot_interview.mp4",
        width=320,
        height=240,
        fps=20,
        num_frames=60,
        with_audio=True,
        scene_cut_frame=30,
    )
    ws = WorkspaceManager(tmp_path / "e2e_workspace")
    meta = probe_video(src_video, relative_path=f"source/{src_video.name}")
    assert meta.frame_count == 60
    assert meta.has_audio is True

    proj = ws.create_project("E2E Interview", meta)
    shutil.copy2(src_video, ws.source_dir(proj.project_id) / src_video.name)

    # 2. Run Stage 1 tracking (2 chunks) + rendered Annotated QA MP4 (verify audio preserved)
    s1 = Stage1Runner(ws, device="cpu", detector=_ThreeFaceMultiShotDetector())
    raw_idx = s1.run(
        proj.project_id,
        config=Stage1Config(chunk_frames=30, render_annotated_qa=True, expected_primary_faces=2),
    )
    assert len(raw_idx.chunk_files) == 2
    assert len(raw_idx.tracks) >= 3
    qa_mp4 = ws.stage1_dir(proj.project_id) / "annotated_qa.mp4"
    assert qa_mp4.is_file()
    qa_meta = probe_video(qa_mp4)
    assert qa_meta.frame_count == 60
    assert qa_meta.has_audio is True

    # Snapshot raw chunk contents to prove edits are strictly non-destructive
    c0_raw_before = (ws.stage1_chunks_dir(proj.project_id) / "chunk_0000.jsonl").read_text(encoding="utf-8")

    # Identify the brief background track & split second-half track
    sorted_by_frames = sorted(raw_idx.tracks, key=lambda t: t.frame_count)
    bg_tid = sorted_by_frames[0].track_id
    other_tids = [t.track_id for t in raw_idx.tracks if t.track_id not in (1, bg_tid)]
    split_target = other_tids[0]
    split_sources = other_tids[1:]

    # 3. Apply non-destructive track edits: merge + rename + ignore
    ops = [
        TrackEditOp(id="e_ren1", op="rename", track_id=1, label="Host"),
        TrackEditOp(id="e_ren2", op="rename", track_id=split_target, label="Guest"),
        TrackEditOp(id="e_ign", op="ignore", track_id=bg_tid, ignored=True),
    ]
    if split_sources:
        ops.insert(0, TrackEditOp(id="e_merge", op="merge", source_track_ids=split_sources, target_track_id=split_target))

    edits = TrackEditFile(operations=ops)
    ws.save_edits(proj.project_id, edits)

    chunk_paths = sorted(ws.stage1_chunks_dir(proj.project_id).glob("chunk_*.jsonl"))
    resolved_idx = build_tracks_index_from_chunks(
        project_id=proj.project_id,
        chunk_paths=chunk_paths,
        total_frames=60,
        fps=meta.fps,
        chunk_frames=30,
        edits=edits,
    )
    active_tracks = [t for t in resolved_idx.tracks if not t.ignored]
    assert len(active_tracks) == 2
    assert {t.label for t in active_tracks} == {"Host", "Guest"}
    assert all(t.frame_count == 60 for t in active_tracks)
    assert (ws.stage1_chunks_dir(proj.project_id) / "chunk_0000.jsonl").read_text(encoding="utf-8") == c0_raw_before
    assert TrackResolver(edits).is_ignored(bg_tid) is True

    # 4. Export Stage 2B aligned faceset (256x256 crops + landmarks.json + masks)
    exporter = AlignedFacesetExporter(ws, device="cpu")
    fs_summary = exporter.run(
        proj.project_id,
        config=FacesetExportConfig(image_size=256, sample_every_n=5, export_masks=True),
    )
    assert set(fs_summary.keys()) == {1, split_target}
    host_dir = ws.facesets_dir(proj.project_id) / "track_1"
    lm = json.loads((host_dir / "landmarks.json").read_text(encoding="utf-8"))
    assert lm["label"] == "Host"
    assert lm["image_size"] == 256
    crop_img = cv2.imread(str(host_dir / lm["samples"][0]["image"]))
    assert crop_img is not None and crop_img.shape == (256, 256, 3)

    # 5. Run Stage 2 chunked swap pipeline and verify audio preserved
    ws.ref_set_dir(proj.project_id, "ref_host").mkdir(parents=True, exist_ok=True)
    ws.save_reference_set(
        proj.project_id,
        ReferenceSetMeta(
            ref_set_id="ref_host",
            name="HostTarget",
            photo_count=3,
            accepted_count=3,
            centroid_embedding=[0.044] * 512,
        ),
    )
    mock_swapper = _MockSwapper()
    s2 = Stage2Runner(ws, device="cpu", custom_swapper=mock_swapper)
    swapped_mp4 = s2.run(
        proj.project_id,
        assignments=[
            TrackSwapAssignment(track_id=1, enabled=True, mode="reference_set", ref_set_id="ref_host")
        ],
        config=Stage2Config(chunk_frames=30, enhancer_backend="none", use_occlusion_mask=True, color_transfer=True),
    )
    assert swapped_mp4.is_file()
    assert mock_swapper.swap_calls == 60
    swapped_meta = probe_video(swapped_mp4)
    assert swapped_meta.frame_count == 60
    assert swapped_meta.has_audio is True
