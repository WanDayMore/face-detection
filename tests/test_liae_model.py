"""Phase 8.2 tests: LIAEUDModel shapes across 192/256/384, PatchGAN, EMA convergence, and multi-loss engine."""

from __future__ import annotations

import pytest
import torch

from face_pipeline.training.losses import (
    hinge_discriminator_loss,
    hinge_generator_loss,
    mask_bce_dice_loss,
    priority_weighted_recon_loss,
)
from face_pipeline.training.model import LIAEUDModel, ModelEMA, PatchGANDiscriminator


@pytest.mark.parametrize("res", [192, 256, 384])
def test_liae_model_forward_shapes_all_resolutions(res: int):
    # Use compact dims for rapid CPU shape verification across all 3 presets
    model = LIAEUDModel(resolution=res, ae_dims=128, e_dims=16, d_dims=16)  # type: ignore[arg-type]
    x = torch.rand(2, 3, res, res)

    s_rgb, s_mask = model.forward_source(x)
    assert s_rgb.shape == (2, 3, res, res)
    assert s_mask.shape == (2, 1, res, res)
    assert 0.0 <= float(s_rgb.detach().min()) and float(s_rgb.detach().max()) <= 1.0
    assert 0.0 <= float(s_mask.detach().min()) and float(s_mask.detach().max()) <= 1.0

    d_rgb, _d_mask, sw_rgb, sw_mask = model.forward_target(x)
    assert d_rgb.shape == (2, 3, res, res)
    assert sw_rgb.shape == (2, 3, res, res)
    assert sw_mask.shape == (2, 1, res, res)

    # EMA swap inference
    ema = ModelEMA(model, decay=0.9)
    swap_out, mask_out = ema.shadow.swap(x)  # type: ignore[attr-defined]
    assert swap_out.shape == (2, 3, res, res)
    assert mask_out.shape == (2, 1, res, res)


def test_liae_backward_patchgan_and_priority_losses():
    model = LIAEUDModel(resolution=192, ae_dims=128, e_dims=16, d_dims=16)
    disc = PatchGANDiscriminator(base_ch=16)
    ema = ModelEMA(model, decay=0.5)

    x = torch.rand(2, 3, 192, 192)
    mask = torch.ones(2, 1, 192, 192)
    prio = torch.ones(2, 1, 192, 192)
    prio[:, :, 60:120, 60:120] = 3.0

    s_rgb, s_mask = model.forward_source(x)
    recon = priority_weighted_recon_loss(s_rgb, x, mask, prio)
    m_loss = mask_bce_dice_loss(s_mask, mask)
    d_loss = hinge_discriminator_loss(disc(x), disc(s_rgb.detach()))
    g_adv = hinge_generator_loss(disc(s_rgb))

    total = recon + 0.35 * m_loss + 0.01 * g_adv
    assert torch.isfinite(total)
    assert torch.isfinite(d_loss)

    w_before = next(model.parameters()).detach().clone()
    total.backward()
    for p in model.parameters():
        if p.grad is not None:
            p.data.sub_(1e-2 * p.grad)
    ema.update(model)

    # Verify EMA moved smoothly toward updated model weights
    s_param = next(ema.shadow.parameters())
    assert not torch.allclose(s_param, w_before)


def test_losses_are_amp_autocast_safe():
    """Verify MS-SSIM/L1 and Mask BCE+Dice run cleanly inside torch.amp.autocast without RuntimeError."""
    model = LIAEUDModel(resolution=192, ae_dims=128, e_dims=16, d_dims=16)
    x = torch.rand(2, 3, 192, 192)
    mask = torch.rand(2, 1, 192, 192)
    prio = torch.ones(2, 1, 192, 192)

    with torch.amp.autocast("cpu", enabled=True, dtype=torch.bfloat16):
        s_rgb, s_mask = model.forward_source(x)
        loss_recon = priority_weighted_recon_loss(s_rgb, x, mask, prio)
        loss_mask = mask_bce_dice_loss(s_mask, mask)
        total = loss_recon + 0.35 * loss_mask

    assert torch.isfinite(total)
    total.backward()


def test_forward_target_compute_swap_false_and_foreach_ema_exact():
    model = LIAEUDModel(resolution=192, ae_dims=128, e_dims=16, d_dims=16).eval()
    x = torch.rand(2, 3, 192, 192)
    with torch.no_grad():
        d_rgb_full, d_mask_full, sw_rgb, sw_mask = model.forward_target(x, compute_swap=True)
        d_rgb_fast, d_mask_fast, sw_none1, sw_none2 = model.forward_target(x, compute_swap=False)

    assert sw_rgb is not None and sw_mask is not None
    assert sw_none1 is None and sw_none2 is None
    assert torch.allclose(d_rgb_full, d_rgb_fast, atol=1e-6)
    assert torch.allclose(d_mask_full, d_mask_fast, atol=1e-6)

    # Verify vectorized _foreach EMA update matches exact decay formula
    ema = ModelEMA(model, decay=0.9)
    before = [p.detach().clone() for p in ema.shadow.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    for b, s_p, m_p in zip(before, ema.shadow.parameters(), model.parameters()):
        expected = 0.9 * b + 0.1 * m_p
        assert torch.allclose(s_p, expected, atol=1e-5)
