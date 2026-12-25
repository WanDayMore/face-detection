"""V4.2 Phases 26-28 tests: Occluder tracking, 3-layer VFX holdout compositing & FastAPI occluder routes."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.stage1.occluder_tracker import (
    ForegroundOccluderTracker,
    apply_occluder_edits_to_frame,
)
from face_pipeline.stage2.holdout_loader import (
    OccluderHoldoutResolver,
    apply_foreground_holdout,
    render_greenscreen_test_frame,
)
from face_pipeline.stage2.vfx_compositor import VFXCompositor
from face_pipeline.storage.schemas import (
    BodyPartAnnotation,
    FrameDetection,
    FrameRecord,
    OccluderEditEntry,
    OccluderEditFile,
    VFXBlendConfig,
    VideoMetadata,
)
from face_pipeline.storage.workspace import WorkspaceManager
from server.app import create_app


def _write_test_mp4(path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for fr in frames:
        writer.write(fr)
    writer.release()


def test_occluder_tracker_detects_hand_and_persists_id_and_edits(tmp_path):
    occ_dir = tmp_path / "occluders"
    tracker = ForegroundOccluderTracker(
        occluders_dir=occ_dir,
        use_sam2=False,
        enable_xseg_prop_trigger=False,
    )

    frame = np.full((240, 320, 3), (90, 120, 160), dtype=np.uint8)
    # Draw distinct foreground hand blob overlapping right half of face
    cv2.rectangle(frame, (150, 95), (215, 165), (220, 40, 200), -1)

    face = FrameDetection(
        track_id=1,
        bbox=[100.0, 70.0, 200.0, 170.0],
        det_score=0.95,
        kps=[[130.0, 100.0], [170.0, 100.0], [150.0, 125.0], [135.0, 145.0], [165.0, 145.0]],
    )
    hand = BodyPartAnnotation(
        kind="hand_right",
        bbox=[150.0, 95.0, 215.0, 165.0],
        score=0.92,
        track_id=1,
        keypoints=[[160.0, 110.0], [180.0, 125.0], [195.0, 140.0], [170.0, 150.0]],
    )

    occs0 = tracker.detect_frame_occluders(0, frame, [face], [hand], [])
    assert len(occs0) == 1
    assert occs0[0].kind == "hand"
    assert occs0[0].holdout_enabled is True
    assert occs0[0].target_track_ids == [1]
    assert (occ_dir / occs0[0].occluder_id / "f000000.png").is_file()

    # Frame 1 with slightly shifted hand -> must keep same persistent occluder_id
    hand1 = hand.model_copy(update={"bbox": [154.0, 96.0, 219.0, 166.0]})
    occs1 = tracker.detect_frame_occluders(1, frame, [face], [hand1], [])
    assert len(occs1) == 1
    assert occs1[0].occluder_id == occs0[0].occluder_id

    # Non-destructive edit disables holdout
    rec = FrameRecord(frame_idx=0, pts_sec=0.0, faces=[face], face_occlusions=occs0)
    edits = OccluderEditFile(
        overrides={
            occs0[0].occluder_id: OccluderEditEntry(
                occluder_id=occs0[0].occluder_id,
                holdout_enabled=False,
                label="Hand Over Chin",
            )
        }
    )
    resolved = apply_occluder_edits_to_frame(rec, edits)
    assert len(resolved) == 1
    assert resolved[0].holdout_enabled is False
    assert resolved[0].label == "Hand Over Chin"


def test_vfx_compositor_three_layer_holdout_preserves_crisp_foreground_exact_pixels():
    # Original frame: neutral skin-like face region (BGR 120,140,180) + bright cyan foreground prop (240,220,20)
    orig = np.full((256, 256, 3), (120, 140, 180), dtype=np.uint8)
    orig[100:160, 120:175] = (240, 220, 20)

    # Swapped crop: warm distinct tone (60, 90, 210)
    swapped_crop = np.full((128, 128, 3), (60, 90, 210), dtype=np.uint8)
    target_crop = orig[64:192, 64:192].copy()
    # Identity shift mapping full frame (64..192, 64..192) -> crop (0..128, 0..128)
    M = np.array([[1.0, 0.0, -64.0], [0.0, 1.0, -64.0]], dtype=np.float32)

    occ_alpha = np.zeros((256, 256), dtype=np.float32)
    occ_alpha[100:160, 120:175] = 1.0

    cfg = VFXBlendConfig(
        blend_mode="laplacian",
        color_transfer_mode="lct",
        directional_relight_strength=0.0,
        grain_match_strength=0.0,
        use_bisenet_parsing=False,
        use_xseg_occluder=False,
        jaw_inpaint_enabled=False,
        foreground_holdout_enabled=True,
        pre_swap_occluder_inpaint=True,
        foreground_edge_feather_px=1,
    )
    comp = VFXCompositor(config=cfg)

    # Verify Layer 1 crop inpaint cleans occluded region
    occ_crop = np.zeros((128, 128), dtype=np.float32)
    occ_crop[36:96, 56:111] = 1.0
    inpainted = comp.inpaint_occluded_crop(target_crop, occ_crop)
    # Inpainted pixels inside the cyan prop box should move substantially toward surrounding skin tone
    mean_b_orig = float(target_crop[45:85, 65:100, 0].mean())
    mean_b_clean = float(inpainted[45:85, 65:100, 0].mean())
    assert mean_b_clean < mean_b_orig - 30.0

    # Verify Layer 2 + Layer 3 composite keeps foreground core BIT-EXACT with original frame (zero blurry halo!)
    out = comp.composite(
        orig,
        swapped_crop,
        target_crop,
        M,
        occ_full_alpha=occ_alpha,
        track_id=1,
        frame_idx=0,
    )
    core_diff = np.abs(out[105:155, 125:170].astype(np.int16) - orig[105:155, 125:170].astype(np.int16))
    assert int(core_diff.max()) == 0

    # Verify greenscreen cutout test preview renders cleanly
    preview = render_greenscreen_test_frame(orig, occ_alpha)
    assert preview.ndim == 3 and preview.shape[1] > orig.shape[1]

    # Verify apply_foreground_holdout directly with 0px feather
    direct = apply_foreground_holdout(np.zeros_like(orig), orig, occ_alpha, edge_feather_px=0)
    assert np.array_equal(direct[100:160, 120:175], orig[100:160, 120:175])
    assert int(direct[10:30, 10:30].max()) == 0


def test_occluder_api_routes_segment_patch_and_cutout(tmp_path):
    ws = WorkspaceManager(tmp_path / "ws")
    vid_rel = "source/clip.mp4"
    proj = ws.create_project(
        name="Occluder Test",
        video_meta=VideoMetadata(
            filename="clip.mp4",
            relative_path=vid_rel,
            width=160,
            height=120,
            fps=30.0,
            frame_count=6,
            duration_sec=0.2,
        ),
        project_id="proj_occ_test",
    )
    frames = []
    for i in range(6):
        fr = np.full((120, 160, 3), (70, 90, 110), dtype=np.uint8)
        cv2.circle(fr, (80 + i * 2, 60), 22, (230, 60, 210), -1)
        frames.append(fr)
    _write_test_mp4(ws.resolve_project_path(proj.project_id, vid_rel), frames)

    # Write minimal Stage 1 chunk
    chunk_path = ws.stage1_chunks_dir(proj.project_id) / "chunk_0000.jsonl"
    lines = [
        FrameRecord(
            frame_idx=i,
            pts_sec=i / 30.0,
            faces=[
                FrameDetection(
                    track_id=1,
                    bbox=[40.0, 20.0, 120.0, 100.0],
                    det_score=0.95,
                    kps=[[65.0, 45.0], [95.0, 45.0], [80.0, 60.0], [68.0, 78.0], [92.0, 78.0]],
                )
            ],
        ).model_dump_json()
        for i in range(6)
    ]
    chunk_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    app = create_app(workspace_root=ws.root)
    client = TestClient(app)

    # 1. Interactive click-to-add segment + propagate +/- 2 frames
    seg_resp = client.post(
        f"/api/projects/{proj.project_id}/occluders/segment",
        json={
            "frame_idx": 2,
            "label": "Purple Prop",
            "kind": "object",
            "positive_points": [[84.0, 60.0]],
            "negative_points": [[15.0, 15.0]],
            "propagate_backward": 2,
            "propagate_forward": 2,
            "save": True,
        },
    )
    assert seg_resp.status_code == 200, seg_resp.text
    seg_data = seg_resp.json()
    assert seg_data["frames_segmented"] >= 3
    occ_id = seg_data["occluder_id"]

    # 2. List occluders & verify tracks/frames reflects manual occluder
    list_resp = client.get(f"/api/projects/{proj.project_id}/occluders")
    assert list_resp.status_code == 200
    assert any(o["occluder_id"] == occ_id and o["holdout_enabled"] for o in list_resp.json()["occluders"])

    frames_resp = client.get(f"/api/projects/{proj.project_id}/tracks/frames?start_frame=0&end_frame=5")
    assert frames_resp.status_code == 200
    f2 = next(f for f in frames_resp.json()["frames"] if f["frame_idx"] == 2)
    assert any(o["occluder_id"] == occ_id for o in f2["face_occlusions"])

    # 3. Cutout test PNG endpoint
    cut_resp = client.get(f"/api/projects/{proj.project_id}/occluders/cutout-test?frame_idx=2")
    assert cut_resp.status_code == 200
    assert cut_resp.headers["content-type"] == "image/png"
    assert len(cut_resp.content) > 200

    # 4. Toggle holdout OFF via PATCH & confirm HoldoutResolver respects it
    patch_resp = client.patch(
        f"/api/projects/{proj.project_id}/occluders/{occ_id}",
        json={"holdout_enabled": False, "label": "Renamed Prop"},
    )
    assert patch_resp.status_code == 200
    updated = next(o for o in patch_resp.json()["occluders"] if o["occluder_id"] == occ_id)
    assert updated["holdout_enabled"] is False
    assert updated["label"] == "Renamed Prop"

    resolver = OccluderHoldoutResolver(
        ws.project_dir(proj.project_id),
        {},
        ws.load_occluder_edits(proj.project_id),
    )
    assert resolver.has_holdout(2) is False
