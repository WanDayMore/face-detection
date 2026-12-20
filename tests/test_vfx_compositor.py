"""Phase 9.1 & 9.2 tests: Directional Relighting, 3D LCT/SOT, Grain Match, Laplacian/Poisson & VFXCompositor."""

from __future__ import annotations

import cv2
import numpy as np

from face_pipeline.stage2 import (
    TemporalMaskSmoother,
    VFXCompositor,
    apply_directional_relighting,
    laplacian_pyramid_blend,
    lct_color_transfer,
    match_sensor_grain,
    poisson_seamless_blend,
    sot_color_transfer,
)
from face_pipeline.storage import VFXBlendConfig


def _make_oval_mask(size: int = 192) -> np.ndarray:
    m = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(m, (size // 2, size // 2), (int(size * 0.38), int(size * 0.42)), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (9, 9), 0)


def test_directional_relighting_transfers_left_bright_right_dark_shadow():
    size = 192
    # Evenly-lit swapped crop with high-frequency pore/texture pattern
    rng = np.random.default_rng(7)
    swapped = np.full((size, size, 3), (125, 140, 155), dtype=np.float32)
    swapped += rng.normal(0.0, 4.0, size=(size, size, 3)).astype(np.float32)
    swapped_u8 = np.clip(swapped, 0, 255).astype(np.uint8)

    # Target with strong directional lighting: bright left cheek (L~200), dark right shadow (L~65)
    grad = np.linspace(210.0, 60.0, size, dtype=np.float32)[None, :, None]
    target_u8 = np.clip(np.broadcast_to(grad, (size, size, 3)), 0, 255).astype(np.uint8)
    mask = _make_oval_mask(size)

    relit = apply_directional_relighting(swapped_u8, target_u8, mask=mask, strength=0.85)
    assert relit.shape == swapped_u8.shape and relit.dtype == np.uint8

    left_luma = float(cv2.cvtColor(relit[64:128, 35:85], cv2.COLOR_BGR2GRAY).mean())
    right_luma = float(cv2.cvtColor(relit[64:128, 107:157], cv2.COLOR_BGR2GRAY).mean())
    assert left_luma > right_luma + 35.0


def test_lct_and_sot_color_transfer_align_mean_covariance_and_distribution():
    size = 128
    rng = np.random.default_rng(42)
    mask = _make_oval_mask(size)
    valid = mask > 0.25

    # Cool blue-tinted source crop vs warm orange-lit target crop
    src = np.clip(
        rng.normal(loc=[165, 130, 110], scale=[18, 14, 12], size=(size, size, 3)), 0, 255
    ).astype(np.uint8)
    tgt = np.clip(
        rng.normal(loc=[90, 135, 195], scale=[10, 22, 26], size=(size, size, 3)), 0, 255
    ).astype(np.uint8)

    lct = lct_color_transfer(src, tgt, mask=mask)
    sot = sot_color_transfer(src, tgt, mask=mask, iterations=12, seed=99)

    tgt_mean = tgt[valid].mean(axis=0)
    src_dist = float(np.linalg.norm(src[valid].mean(axis=0) - tgt_mean))
    lct_dist = float(np.linalg.norm(lct[valid].mean(axis=0) - tgt_mean))
    sot_dist = float(np.linalg.norm(sot[valid].mean(axis=0) - tgt_mean))

    assert lct_dist < src_dist * 0.20
    assert sot_dist < src_dist * 0.25

    # Verify LCT also matches per-channel standard deviation (covariance diagonal)
    tgt_std = tgt[valid].std(axis=0)
    lct_std = lct[valid].std(axis=0)
    assert float(np.abs(lct_std - tgt_std).mean()) < 4.5


def test_match_sensor_grain_adds_matching_variance_to_smooth_swap():
    size = 128
    mask = _make_oval_mask(size)
    valid = mask > 0.4

    smooth_swap = np.full((size, size, 3), 130, dtype=np.uint8)
    rng = np.random.default_rng(11)
    noisy_tgt = np.clip(130.0 + rng.normal(0.0, 9.0, size=(size, size, 1)), 0, 255).astype(np.uint8)
    noisy_tgt = np.repeat(noisy_tgt, 3, axis=2)

    grained = match_sensor_grain(smooth_swap, noisy_tgt, mask=mask, strength=0.8, seed=5)
    assert grained.shape == smooth_swap.shape and grained.dtype == np.uint8

    sw_std = float(cv2.cvtColor(smooth_swap, cv2.COLOR_BGR2GRAY)[valid].std())
    gr_std = float(cv2.cvtColor(grained, cv2.COLOR_BGR2GRAY)[valid].std())
    assert gr_std > sw_std + 2.5


def test_extreme_lighting_pairs_have_zero_nan_or_overflow():
    mask = _make_oval_mask(128)
    extreme_pairs = [
        (np.zeros((128, 128, 3), dtype=np.uint8), np.full((128, 128, 3), 255, dtype=np.uint8)),
        (np.full((128, 128, 3), 255, dtype=np.uint8), np.full((128, 128, 3), 10, dtype=np.uint8)),
        (
            np.full((128, 128, 3), (240, 20, 20), dtype=np.uint8),
            np.full((128, 128, 3), (15, 230, 40), dtype=np.uint8),
        ),
    ]
    for src, tgt in extreme_pairs:
        c1 = lct_color_transfer(src, tgt, mask=mask)
        c2 = sot_color_transfer(src, tgt, mask=mask)
        r1 = apply_directional_relighting(c1, tgt, mask=mask, strength=0.8)
        g1 = match_sensor_grain(r1, tgt, mask=mask, strength=0.5)
        for img in (c1, c2, r1, g1):
            assert img.dtype == np.uint8 and img.shape == (128, 128, 3)
            assert np.isfinite(img).all()


def test_laplacian_pyramid_poisson_and_temporal_mask_smoother():
    h, w = 160, 160
    bg = np.full((h, w, 3), (80, 95, 110), dtype=np.uint8)
    fg = np.full((h, w, 3), (170, 185, 200), dtype=np.uint8)
    # Add sharp checkerboard pore detail at center of fg
    fg[64:96:2, 64:96:2] = (230, 235, 240)
    mask = _make_oval_mask(160)

    lap = laplacian_pyramid_blend(fg, bg, mask, levels=5)
    assert lap.shape == bg.shape and lap.dtype == np.uint8
    # Center retains crisp foreground contrast while outer corner equals pure background
    assert float(lap[64:96, 64:96].std()) > 10.0
    assert np.allclose(lap[:8, :8], bg[:8, :8], atol=2)

    # Poisson safe border test: mask touching frame border must not crash
    border_mask = np.ones((h, w), dtype=np.float32)
    pois = poisson_seamless_blend(fg, bg, border_mask)
    assert pois.shape == bg.shape and pois.dtype == np.uint8

    # TemporalMaskSmoother damps frame-to-frame jitter & resets across cuts (>3 frame gap)
    smoother = TemporalMaskSmoother(alpha=0.5)
    m0 = np.full((32, 32), 0.2, dtype=np.float32)
    m1 = np.full((32, 32), 0.8, dtype=np.float32)
    out0 = smoother.smooth(1, 0, m0)
    out1 = smoother.smooth(1, 1, m1)
    assert np.allclose(out0, 0.2)
    assert np.allclose(out1, 0.5, atol=1e-4)
    # Cut jump (frame 1 -> frame 10) resets EMA cleanly
    out_cut = smoother.smooth(1, 10, m1)
    assert np.allclose(out_cut, 0.8, atol=1e-4)


def test_vfx_compositor_all_blend_modes_and_10_frame_sequence():
    fh, fw = 360, 480
    ch, cw = 192, 192

    # Smoke test all 3 blend modes on a single frame
    base_frame = np.full((fh, fw, 3), (45, 55, 65), dtype=np.uint8)
    target_crop = np.full((ch, cw, 3), (110, 125, 140), dtype=np.uint8)
    swapped_crop = np.full((ch, cw, 3), (140, 165, 195), dtype=np.uint8)
    pred_mask = _make_oval_mask(ch)
    affine_M = np.array([[1.0, 0.0, -144.0], [0.0, 1.0, -84.0]], dtype=np.float32)

    for mode in ("laplacian", "poisson", "feathered"):
        cfg = VFXBlendConfig(
            blend_mode=mode,
            color_transfer_mode="lct",
            directional_relight_strength=0.6,
            grain_match_strength=0.3,
            use_bisenet_parsing=False,
            use_xseg_occluder=False,
        )
        comp = VFXCompositor(config=cfg)
        out = comp.composite(
            base_frame,
            swapped_crop,
            target_crop,
            affine_M,
            pred_mask=pred_mask,
            track_id=1,
            frame_idx=0,
        )
        assert out.shape == base_frame.shape and out.dtype == np.uint8
        # Far background pixels outside ROI remain 100% untouched
        assert np.array_equal(out[:30, :30], base_frame[:30, :30])

    # Integration test: 10-frame moving sequence with temporal mask stability & untouched corners
    comp_seq = VFXCompositor(
        config=VFXBlendConfig(
            blend_mode="laplacian",
            color_transfer_mode="sot",
            directional_relight_strength=0.7,
            temporal_mask_smoothing=0.45,
            use_bisenet_parsing=False,
            use_xseg_occluder=False,
        )
    )
    masks_seen: list[np.ndarray] = []
    for fidx in range(10):
        dx = 120 + fidx * 4
        dy = 75 + fidx * 2
        m_mat = np.array([[1.0, 0.0, -float(dx)], [0.0, 1.0, -float(dy)]], dtype=np.float32)
        noisy_pred = np.clip(pred_mask + (0.08 if fidx % 2 == 0 else -0.08), 0.0, 1.0)
        cm = comp_seq.build_crop_mask(target_crop, pred_mask=noisy_pred, track_id=1, frame_idx=fidx)
        masks_seen.append(cm)
        out_f = comp_seq.composite(
            base_frame,
            swapped_crop,
            target_crop,
            m_mat,
            pred_mask=noisy_pred,
            track_id=1,
            frame_idx=fidx,
        )
        assert np.array_equal(out_f[:20, :20], base_frame[:20, :20])
        assert np.array_equal(out_f[-20:, -20:], base_frame[-20:, -20:])

    # Consecutive smoothed masks vary less than raw alternating +/-0.08 jitter (0.16 delta)
    avg_step_delta = float(
        np.mean([np.abs(masks_seen[i] - masks_seen[i - 1]).mean() for i in range(1, len(masks_seen))])
    )
    assert avg_step_delta < 0.08
