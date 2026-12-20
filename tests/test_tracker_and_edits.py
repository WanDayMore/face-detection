"""Phase 2.2 & 2.3 tests: ReIDFaceTracker (crossing, cuts, re-entry, checkpoint) & TrackResolver edits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from face_pipeline.config import Stage1Config
from face_pipeline.stage1.detector import DetectedFace
from face_pipeline.stage1.edits import (
    TrackResolver,
    build_tracks_index_from_chunks,
    load_resolved_frame_range,
)
from face_pipeline.stage1.tracker import ReIDFaceTracker
from face_pipeline.storage.schemas import FrameRecord, TrackEditFile, TrackEditOp


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _make_face(x: float, y: float, w: float = 80.0, h: float = 100.0, score: float = 0.95) -> DetectedFace:
    bbox = np.array([x, y, x + w, y + h], dtype=np.float32)
    kps = np.array(
        [
            [x + 0.3 * w, y + 0.35 * h],
            [x + 0.7 * w, y + 0.35 * h],
            [x + 0.5 * w, y + 0.55 * h],
            [x + 0.35 * w, y + 0.75 * h],
            [x + 0.65 * w, y + 0.75 * h],
        ],
        dtype=np.float32,
    )
    return DetectedFace(bbox=bbox, det_score=score, kps=kps)


def test_tracker_crossing_scene_cut_reentry_and_checkpoint():
    cfg = Stage1Config(reid_interval=10, reid_similarity_thresh=0.45, max_lost_frames=20)
    tracker = ReIDFaceTracker(cfg)

    emb_a = _unit_vec(101)
    emb_b = _unit_vec(202)
    emb_bg = _unit_vec(303)

    def noisy(base: np.ndarray, seed: int) -> np.ndarray:
        v = base + 0.05 * _unit_vec(seed)
        return v / float(np.linalg.norm(v))

    # Frames 0..19: Person A moves left->right, Person B moves right->left (crossing around frame 10)
    id_a = None
    id_b = None
    for f in range(20):
        fa = _make_face(50 + f * 12, 80)
        fb = _make_face(280 - f * 12, 85)
        embs = {id(fa): noisy(emb_a, f), id(fb): noisy(emb_b, 1000 + f)}
        out = tracker.update(f, [fa, fb], is_scene_cut=False, embed_fn=lambda d, e=embs: e[id(d)])
        assert len(out) == 2
        if f == 0:
            # Determine initial IDs by x position
            by_x = sorted(out, key=lambda d: d.bbox[0])
            id_a, id_b = by_x[0].track_id, by_x[1].track_id
            assert id_a != id_b

    # Verify after crossing (frame 19): A is now on right (~278), B is on left (~52)
    last_by_x = sorted(out, key=lambda d: d.bbox[0])
    assert last_by_x[0].track_id == id_b
    assert last_by_x[1].track_id == id_a

    # Simulate checkpoint save/restore across Colab disconnect
    saved_state = tracker.export_state()
    resumed = ReIDFaceTracker(cfg)
    resumed.load_state(saved_state)

    # Frame 20: Hard scene cut! Positions completely teleport & Person B leaves frame for 80 frames
    fa_cut = _make_face(400, 120)
    fbg = _make_face(15, 20, w=40, h=45, score=0.52)  # Brief background face
    embs_cut = {id(fa_cut): noisy(emb_a, 20), id(fbg): noisy(emb_bg, 20)}
    out_cut = resumed.update(20, [fa_cut, fbg], is_scene_cut=True, embed_fn=lambda d, e=embs_cut: e[id(d)])
    tids_cut = {d.track_id for d in out_cut}
    assert id_a in tids_cut  # Person A survived scene cut + teleport via Re-ID!
    bg_tid = next(d.track_id for d in out_cut if d.track_id != id_a)
    assert bg_tid not in (id_a, id_b)

    # Frame 120 (100 frames later!): Person B re-enters at a new location -> recovers id_b!
    fb_reenter = _make_face(150, 90)
    out_re = resumed.update(
        120,
        [fb_reenter],
        is_scene_cut=False,
        embed_fn=lambda d: noisy(emb_b, 120),
    )
    assert len(out_re) == 1
    assert out_re[0].track_id == id_b


def test_track_resolver_edits_and_index_builder(tmp_path: Path):
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()

    # Create 2 chunks (chunk_frames=10): frames 0..19
    # Track 1 appears frames 0..19, Track 2 frames 0..9, Track 3 frames 10..19 (actually split of Track 2),
    # Track 4 brief background frames 5..6 with low score.
    lines_c0 = []
    lines_c1 = []
    for f in range(20):
        faces = [
            {
                "track_id": 1,
                "bbox": [50.0, 50.0, 150.0, 170.0],
                "det_score": 0.95,
                "kps": [[80.0, 90.0], [120.0, 90.0], [100.0, 110.0], [85.0, 140.0], [115.0, 140.0]],
            }
        ]
        if f < 10:
            faces.append(
                {
                    "track_id": 2,
                    "bbox": [200.0, 50.0, 290.0, 160.0],
                    "det_score": 0.92,
                    "kps": [[220.0, 90.0], [260.0, 90.0], [240.0, 110.0], [225.0, 140.0], [255.0, 140.0]],
                }
            )
        else:
            faces.append(
                {
                    "track_id": 3,
                    "bbox": [200.0, 50.0, 290.0, 160.0],
                    "det_score": 0.90,
                    "kps": [[220.0, 90.0], [260.0, 90.0], [240.0, 110.0], [225.0, 140.0], [255.0, 140.0]],
                }
            )
        if f in (5, 6):
            faces.append(
                {
                    "track_id": 4,
                    "bbox": [10.0, 10.0, 45.0, 50.0],
                    "det_score": 0.50,
                    "kps": [[20.0, 20.0], [35.0, 20.0], [27.0, 28.0], [22.0, 38.0], [33.0, 38.0]],
                }
            )
        rec = FrameRecord(frame_idx=f, pts_sec=f / 20.0, is_scene_cut=(f == 10), faces=faces)
        if f < 10:
            lines_c0.append(rec.model_dump_json())
        else:
            lines_c1.append(rec.model_dump_json())

    c0 = chunks_dir / "chunk_0000.jsonl"
    c1 = chunks_dir / "chunk_0001.jsonl"
    c0.write_text("\n".join(lines_c0) + "\n", encoding="utf-8")
    c1.write_text("\n".join(lines_c1) + "\n", encoding="utf-8")

    # Apply non-destructive edits: merge 3->2, ignore 4, rename 1->"Host", split 1 at frame 15 -> 5,
    # reassign frames 18..19 of 5 -> 2
    edits = TrackEditFile(
        operations=[
            TrackEditOp(id="op1", op="merge", source_track_ids=[3], target_track_id=2),
            TrackEditOp(id="op2", op="ignore", track_id=4, ignored=True),
            TrackEditOp(id="op3", op="rename", track_id=1, label="Host"),
            TrackEditOp(id="op4", op="split", track_id=1, at_frame=15, new_track_id=5),
            TrackEditOp(id="op5", op="reassign_range", source_track_id=5, start_frame=18, end_frame=19, target_track_id=2),
        ]
    )

    resolver = TrackResolver(edits)
    window = load_resolved_frame_range(chunks_dir, chunk_frames=10, start_frame=8, end_frame=19, resolver=resolver, drop_ignored=True)
    assert len(window) == 12
    # At frame 10, raw track 3 became track 2
    f10 = next(r for r in window if r.frame_idx == 10)
    assert {f.track_id for f in f10.faces} == {1, 2}
    # At frame 15, raw track 1 split into track 5
    f15 = next(r for r in window if r.frame_idx == 15)
    assert {f.track_id for f in f15.faces} == {5, 2}
    # At frame 18, track 5 was reassigned to 2
    f18 = next(r for r in window if r.frame_idx == 18)
    assert all(f.track_id == 2 for f in f18.faces)

    # Build full index
    idx = build_tracks_index_from_chunks(
        project_id="p1",
        chunk_paths=[c0, c1],
        total_frames=20,
        fps=20.0,
        chunk_frames=10,
        expected_primary_faces=2,
        low_confidence_thresh=0.60,
        edits=edits,
    )
    by_id = {t.track_id: t for t in idx.tracks}
    assert by_id[1].label == "Host"
    assert by_id[1].role == "primary"
    assert by_id[2].role == "primary"
    assert by_id[4].ignored is True
    assert by_id[4].role == "minor"
    assert any(w.kind == "low_confidence" for w in idx.warnings)
    assert any(w.kind == "scene_cut_handoff" for w in idx.warnings)
