"""V4.3 Sharp Traditional Dual-Edge Masking, Hard Occlusion Clamp & Mask Debug tests."""

from __future__ import annotations

import numpy as np

from face_pipeline.stage2.blending import FaceCompositor
from face_pipeline.stage2.vfx_compositor import (
    VFXCompositor,
    _sharpen_occluder_gate,
    clamp_frame_with_occ_keep,
    render_mask_debug_overlay,
)
from face_pipeline.storage.schemas import VFXBlendConfig


class _DummyInputSpec:
    def __init__(self, name: str = "in_face:0", shape: list | None = None) -> None:
        self.name = name
        self.shape = shape or [None, 256, 256, 3]


class _MockXSegSession:
    """Mock ONNX XSeg session returning a caller-controlled sharp `[0, 1]` probability mask."""

    def __init__(self, mask_fn) -> None:
        self._mask_fn = mask_fn
        self.last_input: np.ndarray | None = None

    def get_inputs(self):
        return [_DummyInputSpec()]

    def run(self, _outputs, feed_dict):
        tensor = next(iter(feed_dict.values()))
        self.last_input = tensor.copy()
        m = self._mask_fn(tensor)
        return [m.astype(np.float32)[None, ..., None]]


class _MockBiSeNetParser:
    is_loaded = True

    def __init__(self, parsing_map: np.ndarray) -> None:
        self._map = parsing_map

    def parse(self, _crop_bgr: np.ndarray) -> np.ndarray:
        return self._map.copy()


def _make_xseg_compositor(mask_fn) -> tuple[FaceCompositor, _MockXSegSession]:
    comp = FaceCompositor(use_occlusion_mask=True, color_transfer=False)
    sess = _MockXSegSession(mask_fn)
    comp._occluder_session = sess
    comp._occ_input_name = "in_face:0"
    comp._occ_size = 256
    return comp, sess


def test_predict_raw_occluder_uses_bgr_and_preserves_sharp_edge():
    # Create crop with distinct B=20, G=120, R=240 values to verify native BGR channel order
    crop = np.zeros((256, 256, 3), dtype=np.uint8)
    crop[..., 0] = 20
    crop[..., 1] = 120
    crop[..., 2] = 240

    def _step_mask(_t):
        m = np.ones((256, 256), dtype=np.float32)
        m[100:160, 100:160] = 0.0
        return m

    comp, sess = _make_xseg_compositor(_step_mask)
    raw = comp.predict_raw_occluder(crop)
    assert raw is not None
    assert raw.shape == (256, 256)

    # Verify BGR channel order (not swapped to RGB!)
    assert sess.last_input is not None
    assert np.isclose(float(sess.last_input[0, 10, 10, 0]), 20.0 / 255.0, atol=1e-3)
    assert np.isclose(float(sess.last_input[0, 10, 10, 2]), 240.0 / 255.0, atol=1e-3)

    # Verify NO 31px blur was applied: step boundary stays crisp
    assert float(raw[130, 130]) == 0.0
    assert float(raw[100, 100]) == 0.0
    assert float(raw[99, 100]) == 1.0


def test_dual_edge_masking_hard_occlusion_clamp_bit_exact():
    # High-contrast scene: original frame is bright cyan (hand color), swapped crop is vivid red
    orig_frame = np.full((320, 320, 3), (240, 210, 40), dtype=np.uint8)
    target_crop = orig_frame[32:288, 32:288].copy()
    swapped_crop = np.full((256, 256, 3), (20, 30, 235), dtype=np.uint8)

    # Affine maps frame [32..288) -> crop [0..256) via simple translation
    M = np.array([[1.0, 0.0, -32.0], [0.0, 1.0, -32.0]], dtype=np.float32)

    # Hand covers central vertical strip [110..150] across rows [90..220] in crop coordinates
    def _hand_mask(_t):
        m = np.ones((256, 256), dtype=np.float32)
        m[90:220, 110:150] = 0.0
        return m

    xseg_comp, _ = _make_xseg_compositor(_hand_mask)
    cfg = VFXBlendConfig(
        blend_mode="laplacian",
        color_transfer_mode="none",
        directional_relight_strength=0.0,
        grain_match_strength=0.0,
        mask_blur_px=21,
        use_bisenet_parsing=False,
        use_xseg_occluder=True,
        occluder_threshold=0.50,
        occluder_erode_px=0,
        occluder_edge_blur_px=2,
        jaw_inpaint_enabled=False,
    )
    vfx = VFXCompositor(config=cfg, xseg_compositor=xseg_comp)
    prep = vfx.prepare_gpu_stage(
        orig_frame,
        swapped_crop,
        target_crop,
        M,
        track_id=1,
        frame_idx=0,
    )
    assert prep is not None

    rx1, ry1, rx2, ry2, blended_roi = vfx.composite_cpu_stage(prep)
    out = orig_frame.copy()
    out[ry1:ry2, rx1:rx2] = blended_roi

    # 1. Deep inside the protected hand core (frame coords y=130..240, x=146..178) MUST be bit-exact original!
    hand_core_out = out[130:240, 146:178]
    hand_core_orig = orig_frame[130:240, 146:178]
    assert int(np.max(np.abs(hand_core_out.astype(np.int32) - hand_core_orig.astype(np.int32)))) == 0

    # 2. Unoccluded left cheek inside face ellipse (frame coords y=140..170, x=100..125) MUST receive swapped face
    cheek_out = out[140:170, 100:125]
    assert float(cheek_out[..., 2].mean()) > 170.0  # red channel dominant from swapped face

    # 3. Verify stats_mask excluded the hand core
    assert float(prep.stats_mask[140:180, 120:140].max()) == 0.0


def test_dual_edge_masking_zero_temporal_smear_on_moving_hand():
    # Move hand right by 40px each frame with heavy temporal_mask_smoothing=0.6
    hand_x = {"x0": 60}

    def _moving_hand(_t):
        m = np.ones((256, 256), dtype=np.float32)
        x0 = hand_x["x0"]
        m[80:200, x0 : x0 + 30] = 0.0
        return m

    xseg_comp, _ = _make_xseg_compositor(_moving_hand)
    cfg = VFXBlendConfig(
        use_bisenet_parsing=False,
        use_xseg_occluder=True,
        temporal_mask_smoothing=0.6,
        occluder_edge_blur_px=1,
        jaw_inpaint_enabled=False,
    )
    vfx = VFXCompositor(config=cfg, xseg_compositor=xseg_comp)
    crop = np.full((256, 256, 3), 128, dtype=np.uint8)

    # Frame 0: hand at x=[60..90]
    hand_x["x0"] = 60
    _, occ0 = vfx.build_dual_masks(crop, track_id=1, frame_idx=0)
    assert float(occ0[140, 75]) == 0.0
    assert float(occ0[140, 155]) == 1.0

    # Frame 1: hand jumps to x=[140..170]
    hand_x["x0"] = 140
    _, occ1 = vfx.build_dual_masks(crop, track_id=1, frame_idx=1)
    # Previous hand location [75] MUST recover immediately to 1.0 (zero temporal ghost/smear!)
    assert float(occ1[140, 75]) == 1.0
    # New hand location [155] MUST drop immediately to 0.0 (zero lag!)
    assert float(occ1[140, 155]) == 0.0


def test_occluder_margin_and_bisenet_hair_exclusion():
    raw = np.ones((128, 128), dtype=np.float32)
    raw[40:80, 40:80] = 0.0

    base_gate = _sharpen_occluder_gate(raw, threshold=0.5, erode_px=0, edge_blur_px=0)
    wider_gate = _sharpen_occluder_gate(raw, threshold=0.5, erode_px=4, edge_blur_px=0)
    # Positive erode_px expands the protected hand cutout (fewer 1-pixels in keep mask)
    assert float(wider_gate.sum()) < float(base_gate.sum())

    # BiSeNet hair (17) & glasses (6) punch sharp cutouts into occ_keep_mask
    parsing = np.full((256, 256), 1, dtype=np.uint8)  # skin
    parsing[60:90, 90:160] = 6  # eyeglasses
    parsing[0:50, :] = 17  # hair
    vfx = VFXCompositor(
        config=VFXBlendConfig(
            use_bisenet_parsing=True,
            use_xseg_occluder=False,
            occluder_edge_blur_px=1,
        ),
        bisenet_parser=_MockBiSeNetParser(parsing),
    )
    _, occ = vfx.build_dual_masks(np.zeros((256, 256, 3), dtype=np.uint8), track_id=1, frame_idx=0)
    assert float(occ[75, 125]) == 0.0  # eyeglasses protected
    assert float(occ[20, 125]) == 0.0  # hair protected
    assert float(occ[150, 125]) == 1.0  # skin swappable


def test_post_deflicker_hard_clamp_and_mask_debug_overlay():
    orig_frame = np.full((320, 320, 3), (180, 150, 90), dtype=np.uint8)
    target_crop = orig_frame[32:288, 32:288].copy()
    swapped_crop = np.full((256, 256, 3), (30, 40, 220), dtype=np.uint8)
    M = np.array([[1.0, 0.0, -32.0], [0.0, 1.0, -32.0]], dtype=np.float32)

    def _hand_mask(_t):
        m = np.ones((256, 256), dtype=np.float32)
        m[100:180, 100:160] = 0.0
        return m

    xseg_comp, _ = _make_xseg_compositor(_hand_mask)
    vfx = VFXCompositor(
        config=VFXBlendConfig(
            use_bisenet_parsing=False,
            use_xseg_occluder=True,
            jaw_inpaint_enabled=False,
            occluder_edge_blur_px=1,
        ),
        xseg_compositor=xseg_comp,
    )
    prep = vfx.prepare_gpu_stage(orig_frame, swapped_crop, target_crop, M, track_id=1, frame_idx=0)
    assert prep is not None
    assert prep.warped_outer_roi is not None
    assert prep.warped_occ_keep_roi is not None

    # Simulate deflicker smearing pixels across the entire frame
    drifted = np.full_like(orig_frame, 10)
    clamped = clamp_frame_with_occ_keep(drifted, orig_frame, prep)
    # Occluded core (frame y=140..200, x=140..180) must snap back bit-exact to orig_frame
    assert np.array_equal(clamped[140:200, 140:180], orig_frame[140:200, 140:180])

    # Render Mask Debug visual overlay
    dbg = render_mask_debug_overlay(
        orig_frame,
        prep.warped_outer_roi,
        prep.warped_occ_keep_roi,
        prep.rx1,
        prep.ry1,
        prep.rx2,
        prep.ry2,
    )
    assert dbg.shape == orig_frame.shape
    # Protected hand center must be visibly tinted red (R channel increased over original R=90)
    assert float(dbg[160, 160, 2]) > float(orig_frame[160, 160, 2]) + 40.0


def test_vfx_blend_config_v4_3_defaults_and_retired_fields():
    cfg = VFXBlendConfig()
    assert cfg.xseg_model == "xseg_3"
    assert cfg.occluder_threshold == 0.50
    assert cfg.occluder_erode_px == 0
    assert cfg.occluder_edge_blur_px == 2
    assert not hasattr(cfg, "foreground_holdout_enabled")
    assert not hasattr(cfg, "pre_swap_occluder_inpaint")
