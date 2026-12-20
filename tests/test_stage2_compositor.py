"""Phase 3.2 tests: InSwapper128, FaceEnhancer, Occlusion Masking, LAB Color Transfer & Single-Frame Integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from face_pipeline.stage1.detector import align_face_5pt
from face_pipeline.stage2.base import (
    BaseFaceSwapper,
    IdentitySpec,
    PreparedIdentity,
    SwapperRegistry,
    SwapperResult,
)
from face_pipeline.stage2.blending import (
    FaceCompositor,
    LandmarkSmoother,
    lab_color_transfer,
)
from face_pipeline.stage2.enhancer import FaceEnhancer
from face_pipeline.stage2.inswapper import InSwapper128Swapper


def _sample_kps() -> np.ndarray:
    return np.array(
        [[130, 100], [190, 100], [160, 125], [140, 155], [180, 155]],
        dtype=np.float32,
    )


def test_lab_color_transfer_shifts_mean_toward_target():
    src = np.full((128, 128, 3), (60, 70, 80), dtype=np.uint8)
    tgt = np.full((128, 128, 3), (150, 165, 190), dtype=np.uint8)
    out = lab_color_transfer(src, tgt)
    assert out.shape == src.shape
    assert out.dtype == np.uint8
    assert float(out.mean()) > float(src.mean()) + 50.0

    # Masked color transfer should also stay valid and bounded
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[32:96, 32:96] = 1.0
    out_masked = lab_color_transfer(src, tgt, mask=mask)
    assert out_masked.shape == src.shape
    assert float(out_masked.mean()) > float(src.mean()) + 50.0


def test_landmark_smoother_reduces_jitter_and_resets_on_cut():
    smoother = LandmarkSmoother(alpha=0.5)
    base_kps = np.array(
        [[100, 100], [160, 100], [130, 125], [110, 155], [150, 155]],
        dtype=np.float32,
    )
    k0 = smoother.smooth(1, 0, base_kps)
    np.testing.assert_allclose(k0, base_kps)

    jittered = base_kps + 4.0
    k1 = smoother.smooth(1, 1, jittered)
    np.testing.assert_allclose(k1, base_kps + 2.0, atol=1e-3)

    # Large jump (scene cut) resets immediately without lagging behind
    jumped = base_kps + 200.0
    k2 = smoother.smooth(1, 2, jumped)
    np.testing.assert_allclose(k2, jumped)


def test_face_compositor_blends_inside_face_and_preserves_background():
    frame = np.full((240, 320, 3), (30, 30, 30), dtype=np.uint8)
    kps = _sample_kps()
    target_crop, M = align_face_5pt(frame, kps, image_size=128)
    swapped_crop = np.full((128, 128, 3), (220, 180, 140), dtype=np.uint8)

    comp = FaceCompositor(use_occlusion_mask=True, color_transfer=False, mask_feather_ratio=0.12)
    mask = comp.build_soft_mask(target_crop)
    assert mask.shape == (128, 128)
    assert float(mask[64, 64]) > 0.9
    assert float(mask[0, 0]) < 0.05

    blended = comp.composite(frame, swapped_crop, target_crop, M)
    assert blended.shape == frame.shape
    np.testing.assert_array_equal(blended[5, 5], frame[5, 5])
    assert float(blended[120, 160].mean()) > float(frame[120, 160].mean()) + 80.0

    # Smoke check with color_transfer=True as well
    comp_ct = FaceCompositor(use_occlusion_mask=True, color_transfer=True, mask_feather_ratio=0.12)
    blended_ct = comp_ct.composite(frame, swapped_crop, target_crop, M)
    assert blended_ct.shape == frame.shape
    np.testing.assert_array_equal(blended_ct[5, 5], frame[5, 5])


def test_face_compositor_with_mocked_occluder_preserves_occluded_region():
    comp = FaceCompositor(use_occlusion_mask=True, color_transfer=False, mask_feather_ratio=0.06)
    mock_sess = MagicMock()
    mock_inp = MagicMock()
    mock_inp.name = "in_face"
    mock_inp.shape = [1, 3, 64, 64]
    mock_sess.get_inputs.return_value = [mock_inp]

    # Simulate an occluder (e.g. hand/mic) covering the entire bottom half of the face (mask=0)
    occ_pred = np.ones((1, 1, 64, 64), dtype=np.float32)
    occ_pred[:, :, 32:, :] = 0.0
    mock_sess.run.return_value = [occ_pred]

    comp._occluder_session = mock_sess
    comp._occ_input_name = "in_face"
    comp._occ_size = 64

    crop = np.full((128, 128, 3), 120, dtype=np.uint8)
    mask = comp.build_soft_mask(crop)
    assert float(mask[36, 64]) > 0.85  # Upper face visible & swapped
    assert float(mask[96, 64]) < 0.05  # Occluded lower face kept original


def test_inswapper_emap_projection_and_swap_tensor_flow(tmp_path: Path):
    swapper = InSwapper128Swapper()
    with pytest.raises(FileNotFoundError):
        swapper.load(["CPUExecutionProvider"], model_path=tmp_path / "missing.onnx")

    # Inject synthetic EMAP + mocked ONNX session to test math & RGB/BGR pipeline
    swapper._emap = np.eye(512, dtype=np.float32)
    mock_sess = MagicMock()
    # Return solid red in RGB (R=1.0, G=0.0, B=0.0) -> should become BGR (0, 0, 255)
    fake_out = np.zeros((1, 3, 128, 128), dtype=np.float32)
    fake_out[0, 0, :, :] = 1.0
    mock_sess.run.return_value = [fake_out]
    swapper._session = mock_sess
    swapper._input_names = ["target", "source"]
    swapper._output_names = ["output"]

    emb = np.ones(512, dtype=np.float32) * 3.0
    prepared = swapper.prepare_identity(
        IdentitySpec(mode="reference_set", ref_set_id="ref1", centroid_embedding=emb)
    )
    assert prepared.latent.shape == (1, 512)
    assert abs(float(np.linalg.norm(prepared.latent)) - 1.0) < 1e-4

    frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    res = swapper.swap_face(
        frame,
        target_bbox=np.array([100, 70, 220, 190], dtype=np.float32),
        target_kps=_sample_kps(),
        identity=prepared,
    )
    assert res.swapped_crop_bgr.shape == (128, 128, 3)
    assert res.target_crop_bgr.shape == (128, 128, 3)
    # RGB red -> BGR (0, 0, 255)
    np.testing.assert_array_equal(res.swapped_crop_bgr[64, 64], np.array([0, 0, 255], dtype=np.uint8))


def test_face_enhancer_passthrough_and_blended_enhancement(tmp_path: Path):
    crop = np.full((128, 128, 3), 100, dtype=np.uint8)

    # Backend "none" returns crop untouched
    enh_none = FaceEnhancer(backend="none", blend=0.75)
    np.testing.assert_array_equal(enh_none.enhance(crop), crop)

    # Missing ONNX weight raises FileNotFoundError
    enh_cf = FaceEnhancer(backend="codeformer", blend=0.5)
    with pytest.raises(FileNotFoundError):
        enh_cf.load(["CPUExecutionProvider"], model_path=tmp_path / "missing_cf.onnx")

    # Mocked CodeFormer session returning bright white (1.0 in [-1, 1] -> 255)
    mock_sess = MagicMock()
    mock_sess.run.return_value = [np.ones((1, 3, 128, 128), dtype=np.float32)]
    enh_cf._session = mock_sess
    enh_cf._input_names = ["x", "w"]
    enh_cf._output_names = ["y"]
    enh_cf._size = 128

    enhanced = enh_cf.enhance(crop)
    assert enhanced.shape == (128, 128, 3)
    # 50% blend between 100 and 255 -> ~178
    assert 170 <= int(enhanced[64, 64, 0]) <= 185
    # Verify fidelity scalar `w` was passed to CodeFormer
    call_feed = mock_sess.run.call_args[0][1]
    assert "w" in call_feed


def test_end_to_end_single_frame_plugin_swap_enhance_composite():
    reg = SwapperRegistry()

    @reg.register
    class _SingleFramePlugin(BaseFaceSwapper):
        name = "test_plugin_128"
        input_size = 128

        def load(self, providers, model_path=None) -> None:
            return None

        def prepare_identity(self, identity_spec: IdentitySpec) -> PreparedIdentity:
            return PreparedIdentity(backend_name=self.name, latent=identity_spec.centroid_embedding)

        def swap_face(self, frame_bgr, target_bbox, target_kps, identity) -> SwapperResult:
            target_crop, M = align_face_5pt(frame_bgr, target_kps, image_size=self.input_size)
            swapped = np.full_like(target_crop, (190, 210, 230))
            return SwapperResult(swapped_crop_bgr=swapped, affine_matrix=M, target_crop_bgr=target_crop)

    swapper = reg.get("test_plugin_128")()
    swapper.load(["CPUExecutionProvider"])
    prepared = swapper.prepare_identity(
        IdentitySpec(mode="reference_set", centroid_embedding=np.ones(512, dtype=np.float32))
    )
    enhancer = FaceEnhancer(backend="none")
    compositor = FaceCompositor(use_occlusion_mask=True, color_transfer=False)

    frame = np.full((240, 320, 3), (35, 45, 55), dtype=np.uint8)
    kps = _sample_kps()
    bbox = np.array([100, 70, 220, 190], dtype=np.float32)

    res = swapper.swap_face(frame, bbox, kps, prepared)
    enhanced_crop = enhancer.enhance(res.swapped_crop_bgr)
    final_frame = compositor.composite(frame, enhanced_crop, res.target_crop_bgr, res.affine_matrix)

    assert final_frame.shape == frame.shape
    np.testing.assert_array_equal(final_frame[0, 0], frame[0, 0])
    assert float(final_frame[120, 160].mean()) > float(frame[120, 160].mean()) + 100.0
