"""Phase 3.1 tests: SwapperRegistry plugin contract & Multi-Reference Identity Fusion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from face_pipeline.stage1.detector import DetectedFace
from face_pipeline.stage2 import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperRegistry,
    analyze_reference_set,
    fuse_embeddings,
    swapper_registry,
)
from face_pipeline.stage2.base import SwapperResult
from face_pipeline.storage import WorkspaceManager


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def test_swapper_plugin_registry():
    # Built-in Stage 2A inswapper_128 is auto-registered
    assert swapper_registry.get("inswapper_128").name == "inswapper_128"
    reg = SwapperRegistry()

    @reg.register
    class CustomDFMSwapper(BaseFaceSwapper):
        name = "custom_dfm_v1"
        input_size = 256
        supports_multi_reference = False
        requires_trained_checkpoint = True

        def load(self, providers, model_path=None):
            pass

        def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
            return PreparedIdentity(backend_name=self.name, latent=identity_spec.model_path)

        def swap_face(self, frame_bgr, target_bbox, target_kps, identity) -> SwapperResult:
            return SwapperResult(frame_bgr[:256, :256], np.eye(2, 3, dtype=np.float32), frame_bgr[:256, :256])

    backends = reg.list_backends()
    assert len(backends) == 1
    assert backends[0]["name"] == "custom_dfm_v1"
    assert backends[0]["requires_trained_checkpoint"] is True
    with pytest.raises(KeyError):
        reg.get("missing_backend")


def test_fuse_embeddings_outlier_rejection_and_normalization():
    base = _unit_vec(42)
    e1 = base + 0.04 * _unit_vec(1)
    e2 = base + 0.04 * _unit_vec(2)
    e3 = base + 0.04 * _unit_vec(3)
    outlier = _unit_vec(999)  # Unrelated orthogonal identity

    centroid, accepted, sims = fuse_embeddings([e1, e2, e3, outlier], outlier_sim_thresh=0.45)
    assert centroid is not None
    assert abs(float(np.linalg.norm(centroid)) - 1.0) < 1e-4
    assert accepted == [True, True, True, False]
    assert sims[0] > 0.95 and sims[3] < 0.30


def test_analyze_reference_set_and_workspace_persistence(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()

    # Create 4 reference images (3 good, 1 outlier, plus 1 blank/no-face image)
    for idx in range(5):
        img = np.full((200, 200, 3), 40 * (idx + 1), dtype=np.uint8)
        cv2.circle(img, (100, 100), 40, (255, 255, 255), 2)
        cv2.imwrite(str(ref_dir / f"photo_{idx}.png"), img)

    base = _unit_vec(77)
    outlier = _unit_vec(888)

    class _FakeDet:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, bgr: np.ndarray) -> list[DetectedFace]:
            idx = self.calls
            self.calls += 1
            if idx == 4:
                return []  # Simulate no face detected
            kps = np.array(
                [[75, 85], [125, 85], [100, 105], [80, 130], [120, 130]],
                dtype=np.float32,
            )
            return [DetectedFace(bbox=np.array([40, 40, 160, 160], dtype=np.float32), det_score=0.95, kps=kps)]

        def extract_embedding(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            # Determine image intensity to return outlier on photo_3
            mean_val = float(bgr.mean())
            if abs(mean_val - 160.0) < 15.0:
                return outlier
            return base + 0.02 * _unit_vec(int(mean_val))

    meta = analyze_reference_set(ref_dir, ref_set_id="ref_alice", name="Alice", detector=_FakeDet())
    assert meta.photo_count == 5
    assert meta.accepted_count == 3
    assert meta.centroid_embedding is not None and len(meta.centroid_embedding) == 512

    # Save & reload via WorkspaceManager, then prepare Stage 2 IdentitySpec
    proj_id = "proj_ref"
    ws.ref_set_dir(proj_id, "ref_alice").mkdir(parents=True, exist_ok=True)
    ws.save_reference_set(proj_id, meta)
    reloaded = ws.load_reference_set(proj_id, "ref_alice")
    assert reloaded.accepted_count == 3
    assert reloaded.centroid_embedding is not None

    spec = IdentitySpec(
        mode="reference_set",
        ref_set_id=reloaded.ref_set_id,
        centroid_embedding=np.asarray(reloaded.centroid_embedding, dtype=np.float32),
    )
    assert spec.centroid_embedding is not None
    assert abs(float(np.linalg.norm(spec.centroid_embedding)) - 1.0) < 1e-4


def test_reference_fusion_empty_and_no_face_graceful_handling(tmp_path: Path):
    # Empty embeddings list
    centroid, accepted, sims = fuse_embeddings([])
    assert centroid is None
    assert accepted == []
    assert sims == []

    # Empty folder + unreadable file + no-face image
    ref_dir = tmp_path / "empty_refs"
    ref_dir.mkdir()
    (ref_dir / "corrupt.jpg").write_bytes(b"not-a-valid-jpeg")
    cv2.imwrite(str(ref_dir / "blank.png"), np.zeros((100, 100, 3), dtype=np.uint8))

    class _NoFaceDet:
        def detect(self, bgr: np.ndarray) -> list[DetectedFace]:
            return []

        def extract_embedding(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            raise AssertionError("Should not extract embedding when no face detected")

    meta = analyze_reference_set(ref_dir, ref_set_id="ref_none", name="Empty", detector=_NoFaceDet())
    assert meta.photo_count == 2
    assert meta.accepted_count == 0
    assert meta.centroid_embedding is None
    reasons = {p.filename: p.reason for p in meta.photos}
    assert "Unreadable" in reasons["corrupt.jpg"]
    assert "No face" in reasons["blank.png"]

