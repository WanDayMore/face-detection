"""Multi-loss engine: 3x Eye/Mouth priority MS-SSIM + L1, Mask BCE+Dice, VGG19 perceptual, and Hinge PatchGAN."""

from __future__ import annotations

import logging

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_map(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute per-pixel SSIM similarity map in `[0, 1]` of shape `(B, 1, H, W)`."""
    c = x.shape[1]
    win = _gaussian_window(window_size, 1.5, c, x.device, x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy

    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim = num / (den + 1e-6)
    return ssim.mean(dim=1, keepdim=True).clamp(0.0, 1.0)


def priority_weighted_recon_loss(
    pred_rgb: torch.Tensor,
    tgt_rgb: torch.Tensor,
    mask: torch.Tensor,
    priority_map: torch.Tensor,
) -> torch.Tensor:
    """Priority-weighted Multi-Scale SSIM + L1 reconstruction loss focusing 3x on eyes/lips/mouth."""
    # Run SSIM/L1 in float32 outside autocast to avoid fp16 variance underflow/NaN
    with torch.amp.autocast(pred_rgb.device.type, enabled=False):
        px = pred_rgb.float()
        py = tgt_rgb.float()
        weight = (mask.float() * priority_map.float()) + 0.15
        norm = weight.mean().clamp(min=1e-4)

        l1 = (torch.abs(px - py).mean(dim=1, keepdim=True) * weight).mean() / norm

        # 3-scale MS-SSIM weighted by priority mask
        dssim_total = torch.tensor(0.0, device=px.device, dtype=torch.float32)
        pw = weight
        for scale_w in (0.5, 0.3, 0.2):
            if px.shape[-1] < 16 or px.shape[-2] < 16:
                break
            s_map = 1.0 - ssim_map(px, py, window_size=7)
            dssim_total = dssim_total + scale_w * ((s_map * pw).mean() / pw.mean().clamp(min=1e-4))
            px = F.avg_pool2d(px, 2)
            py = F.avg_pool2d(py, 2)
            pw = F.avg_pool2d(pw, 2)

        return 0.65 * dssim_total + 0.35 * l1


def mask_bce_dice_loss(pred_mask: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
    """Combined BCE + soft Dice loss for crisp segmentation mask head (AMP autocast-safe)."""
    # Disable AMP autocast explicitly because PyTorch forbids F.binary_cross_entropy while autocast is active
    with torch.amp.autocast(pred_mask.device.type, enabled=False):
        p = pred_mask.float().clamp(1e-5, 1.0 - 1e-5)
        t = tgt_mask.float().clamp(0.0, 1.0)
        bce = F.binary_cross_entropy(p, t)
        inter = (p * t).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1e-5
        dice = 1.0 - ((2.0 * inter + 1e-5) / denom).mean()
        return 0.5 * bce + 0.5 * dice


def hinge_discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def hinge_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


class VGGPerceptualLoss(nn.Module):
    """Multi-layer VGG19 perceptual feature loss (Stages B & C) with lazy weight loading."""

    def __init__(self, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        self._layers: nn.ModuleList | None = None
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _ensure_loaded(self, device: torch.device) -> bool:
        if not self.enabled:
            return False
        if self._layers is not None:
            return True
        try:
            from torchvision.models import VGG19_Weights, vgg19

            feats = vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
            for p in feats.parameters():
                p.requires_grad_(False)
            # Extract relu1_2, relu2_2, relu3_4, relu4_4
            self._layers = nn.ModuleList([feats[:4], feats[4:9], feats[9:18], feats[18:27]]).to(device)
            return True
        except Exception as exc:  # noqa: BLE001 — Graceful fallback if offline
            logger.warning("VGG19 perceptual weights unavailable (%s); continuing without VGG loss.", exc)
            self.enabled = False
            return False

    def forward(self, pred_rgb: torch.Tensor, tgt_rgb: torch.Tensor) -> torch.Tensor:
        if not self._ensure_loaded(pred_rgb.device):
            return torch.tensor(0.0, device=pred_rgb.device, dtype=pred_rgb.dtype)
        assert self._layers is not None
        mean = self.mean.to(pred_rgb.device, pred_rgb.dtype)
        std = self.std.to(pred_rgb.device, pred_rgb.dtype)
        x = (pred_rgb - mean) / std
        y = (tgt_rgb - mean) / std
        loss = torch.tensor(0.0, device=pred_rgb.device, dtype=pred_rgb.dtype)
        for layer, w in zip(self._layers, (0.15, 0.25, 0.35, 0.25)):
            x = layer(x)
            y = layer(y)
            loss = loss + w * F.l1_loss(x, y)
        return loss
