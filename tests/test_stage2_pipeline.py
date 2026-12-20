"""Phase 3.3 tests: Stage 2B AlignedFacesetExporter (256 & 512) & Stage2Runner chunked swap/resume/edits."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_pipeline.config import FacesetExportConfig, Stage1Config, Stage2Config
from face_pipeline.stage1.detector import align_face_5pt
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.stage2 import (
    AlignedFacesetExporter,
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    Stage2Runner,
)
from face_pipeline.stage2.base import SwapperResult
from face_pipeline.storage import (
    ReferenceSetMeta,
    TrackEditFile,
    TrackEditOp,
    TrackSwapAssignment,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from tests.test_stage1_pipeline import _StubDetector


class _MockSwapper(BaseFaceSwapper):
    name = "mock_swapper"
    input_size = 128

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.swap_calls = 0
        self.identities_seen: list[str] = []

    def load(self, providers, model_path=None) -> None:
        return None

    def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
        return PreparedIdentity(
            backend_name=self.name,
            latent=identity_spec.centroid_embedding,
            metadata={"ref_set_id": identity_spec.ref_set_id or "trained"},
        )

    def swap_face(self, frame_bgr, target_bbox, target_kps, identity) -> SwapperResult:
        if self.fail_on_call is not None and self.swap_calls == self.fail_on_call:
            raise RuntimeError("Simulated Colab Stage 2 disconnect")
        self.swap_calls += 1
        self.identities_seen.append(str(identity.metadata.get("ref_set_id", "")))
        target_crop, M = align_face_5pt(frame_bgr, target_kps, image_size=self.input_size)
        swapped = np.clip(target_crop.astype(np.int32) + np.array([10, 30, 50]), 0, 255).astype(np.uint8)
        return SwapperResult(swapped_crop_bgr=swapped, affine_matrix=M, target_crop_bgr=target_crop)


def _seed_stage1_project(synthetic_video: Path, tmp_path: Path, name: str) -> tuple[WorkspaceManager, str]:
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project(name, meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    s1 = Stage1Runner(ws, device="cpu", detector=_StubDetector())
    s1.run(proj.project_id, config=Stage1Config(chunk_frames=30, render_annotated_qa=False))
    return ws, proj.project_id


def _seed_ref_set(ws: WorkspaceManager, project_id: str, ref_set_id: str, name: str, val: float) -> None:
    ws.ref_set_dir(project_id, ref_set_id).mkdir(parents=True, exist_ok=True)
    ws.save_reference_set(
        project_id,
        ReferenceSetMeta(
            ref_set_id=ref_set_id,
            name=name,
            photo_count=2,
            accepted_count=2,
            centroid_embedding=[val] * 512,
        ),
    )


def test_faceset_export_256_and_512_respecting_edits(synthetic_video: Path, tmp_path: Path):
    ws, pid = _seed_stage1_project(synthetic_video, tmp_path, "FacesetTest")

    # Rename Track 1 -> "Lead", ignore Track 2
    ws.save_edits(
        pid,
        TrackEditFile(
            operations=[
                TrackEditOp(id="e1", op="rename", track_id=1, label="Lead"),
                TrackEditOp(id="e2", op="ignore", track_id=2, ignored=True),
            ]
        ),
    )

    exporter = AlignedFacesetExporter(ws, device="cpu")

    # Export 256x256 with masks
    summary_256 = exporter.run(
        pid,
        config=FacesetExportConfig(image_size=256, sample_every_n=5, export_masks=True),
    )
    assert list(summary_256.keys()) == [1]
    assert summary_256[1]["label"] == "Lead"
    assert summary_256[1]["count"] == 12

    t1_dir = ws.facesets_dir(pid) / "track_1"
    lm_256 = json.loads((t1_dir / "landmarks.json").read_text(encoding="utf-8"))
    assert lm_256["image_size"] == 256
    img_256 = cv2.imread(str(t1_dir / lm_256["samples"][0]["image"]))
    mask_256 = cv2.imread(str(t1_dir / lm_256["samples"][0]["mask"]), cv2.IMREAD_GRAYSCALE)
    assert img_256 is not None and img_256.shape == (256, 256, 3)
    assert mask_256 is not None and mask_256.shape == (256, 256)

    # Export 512x512 without masks
    summary_512 = exporter.run(
        pid,
        config=FacesetExportConfig(track_ids=[1], image_size=512, sample_every_n=10, export_masks=False),
    )
    assert summary_512[1]["count"] == 6
    lm_512 = json.loads((t1_dir / "landmarks.json").read_text(encoding="utf-8"))
    assert lm_512["image_size"] == 512
    img_512 = cv2.imread(str(t1_dir / lm_512["samples"][0]["image"]))
    assert img_512 is not None and img_512.shape == (512, 512, 3)
    assert lm_512["samples"][0]["mask"] is None


def test_stage2_multi_track_assignments_and_merge_edit(synthetic_video: Path, tmp_path: Path):
    ws, pid = _seed_stage1_project(synthetic_video, tmp_path, "MultiTrackSwap")
    _seed_ref_set(ws, pid, "ref_a", "Alice", 0.04)
    _seed_ref_set(ws, pid, "ref_b", "Bob", 0.08)

    # 2 distinct tracks mapped to 2 distinct reference sets simultaneously
    swapper_both = _MockSwapper()
    s2 = Stage2Runner(ws, device="cpu", custom_swapper=swapper_both)
    out_mp4 = s2.run(
        pid,
        assignments=[
            TrackSwapAssignment(track_id=1, enabled=True, mode="reference_set", ref_set_id="ref_a"),
            TrackSwapAssignment(track_id=2, enabled=True, mode="reference_set", ref_set_id="ref_b"),
        ],
        config=Stage2Config(chunk_frames=60, enhancer_backend="none", use_occlusion_mask=True),
    )
    assert out_mp4.is_file()
    assert swapper_both.swap_calls == 120  # 60 frames x 2 faces
    assert swapper_both.identities_seen.count("ref_a") == 60
    assert swapper_both.identities_seen.count("ref_b") == 60

    # Now merge Track 2 -> Track 1, reset checkpoint, and only enable Track 1 -> ref_a
    ws.stage2_checkpoint_path(pid).unlink(missing_ok=True)
    ws.save_edits(
        pid,
        TrackEditFile(
            operations=[TrackEditOp(id="m1", op="merge", source_track_ids=[2], target_track_id=1)]
        ),
    )
    swapper_merged = _MockSwapper()
    s2_merged = Stage2Runner(ws, device="cpu", custom_swapper=swapper_merged)
    s2_merged.run(
        pid,
        assignments=[
            TrackSwapAssignment(track_id=1, enabled=True, mode="reference_set", ref_set_id="ref_a"),
            TrackSwapAssignment(track_id=2, enabled=False, mode="reference_set", ref_set_id="ref_b"),
        ],
        config=Stage2Config(chunk_frames=60, enhancer_backend="none"),
    )
    # Both faces now resolve to Track 1 -> all 120 detections receive ref_a!
    assert swapper_merged.swap_calls == 120
    assert set(swapper_merged.identities_seen) == {"ref_a"}


def test_stage2_chunked_interrupt_resume_and_audio_preservation(synthetic_video: Path, tmp_path: Path):
    ws, pid = _seed_stage1_project(synthetic_video, tmp_path, "Stage2ResumeTest")
    _seed_ref_set(ws, pid, "ref_lead", "LeadRef", 0.05)

    # Ignore Track 2 so only Track 1 is swapped (1 swap call per frame)
    ws.save_edits(
        pid,
        TrackEditFile(
            operations=[TrackEditOp(id="i2", op="ignore", track_id=2, ignored=True)]
        ),
    )

    assigns = [
        TrackSwapAssignment(track_id=1, enabled=True, mode="reference_set", ref_set_id="ref_lead"),
        TrackSwapAssignment(track_id=2, enabled=True, mode="reference_set", ref_set_id="ref_lead"),
    ]
    cfg = Stage2Config(chunk_frames=30, enhancer_backend="none", use_occlusion_mask=True)

    # First run fails on frame 35 (chunk 0 [0..29] is already committed!)
    failing_swapper = _MockSwapper(fail_on_call=35)
    s2_fail = Stage2Runner(ws, device="cpu", custom_swapper=failing_swapper)
    with pytest.raises(RuntimeError, match="Simulated Colab Stage 2 disconnect"):
        s2_fail.run(pid, assignments=assigns, config=cfg)

    ckpt = ws.load_checkpoint(ws.stage2_checkpoint_path(pid))
    assert ckpt is not None
    assert ckpt.completed_chunks == [0]
    assert ckpt.last_frame_idx == 29
    assert ws.load_project(pid).stage2_status == "failed"

    # Resume run completes ONLY chunk 1 [30..59] (30 swap calls!) and muxes both chunks + original audio
    resume_swapper = _MockSwapper()
    s2_resume = Stage2Runner(ws, device="cpu", custom_swapper=resume_swapper)
    out_mp4 = s2_resume.run(pid, assignments=assigns, config=cfg)

    assert out_mp4.is_file()
    assert resume_swapper.swap_calls == 30  # Resumed directly at frame 30!
    out_meta = probe_video(out_mp4)
    assert out_meta.frame_count == 60
    assert out_meta.has_audio is True
    assert ws.load_project(pid).stage2_status == "completed"
    # Completed run clears checkpoint so a subsequent Stage 2 job runs fresh from frame 0
    assert not ws.stage2_checkpoint_path(pid).exists()

    fresh_swapper = _MockSwapper()
    s2_fresh = Stage2Runner(ws, device="cpu", custom_swapper=fresh_swapper)
    s2_fresh.run(pid, assignments=assigns, config=cfg)
    assert fresh_swapper.swap_calls == 60


def test_stage2_auto_fuses_pending_reference_set_on_worker(synthetic_video: Path, tmp_path: Path):
    ws, pid = _seed_stage1_project(synthetic_video, tmp_path, "AutoFuseOnWorker")

    # Simulate a reference set uploaded locally without buffalo_l cached (centroid_embedding=None)
    rdir = ws.ref_set_dir(pid, "ref_pending")
    rdir.mkdir(parents=True, exist_ok=True)
    img = np.full((180, 180, 3), 130, dtype=np.uint8)
    cv2.imwrite(str(rdir / "00_ref.png"), img)
    ws.save_reference_set(
        pid,
        ReferenceSetMeta(
            ref_set_id="ref_pending",
            name="PendingLocalUpload",
            photo_count=1,
            accepted_count=0,
            centroid_embedding=None,
        ),
    )

    swapper = _MockSwapper()
    runner = Stage2Runner(ws, device="cpu", custom_swapper=swapper, detector=_StubDetector())
    out_mp4 = runner.run(
        pid,
        assignments=[
            TrackSwapAssignment(track_id=1, enabled=True, mode="reference_set", ref_set_id="ref_pending")
        ],
        config=Stage2Config(chunk_frames=60, enhancer_backend="none"),
    )
    assert out_mp4.is_file()
    assert swapper.swap_calls == 60
    # Verify reference set metadata was updated & persisted with fused centroid
    reloaded = ws.load_reference_set(pid, "ref_pending")
    assert reloaded.accepted_count == 1
    assert reloaded.centroid_embedding is not None and len(reloaded.centroid_embedding) == 512

