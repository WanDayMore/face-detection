"""Native PyTorch LIAE-UD Asymmetric Autoencoder, PatchGAN Discriminator, and Exponential Moving Average."""

from __future__ import annotations

import copy
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    """GroupNorm + LeakyReLU residual conv block (stable at small batch sizes on Colab GPUs)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class DownscaleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=5, stride=2, padding=2)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class UpscaleBlock(nn.Module):
    """Sub-pixel PixelShuffle 2x upscaler + residual refinement (avoids checkerboard artifacts)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.PixelShuffle(2),
            ResidualBlock(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class LIAEInter(nn.Module):
    """Spatial bottleneck mapper projecting encoder features to compact disentangled latent grid."""

    def __init__(self, in_ch: int, lowest_res: int, ae_dims: int, out_ch: int) -> None:
        super().__init__()
        self.lowest_res = lowest_res
        self.out_ch = out_ch
        flat_dim = in_ch * lowest_res * lowest_res
        self.fc1 = nn.Linear(flat_dim, ae_dims)
        self.fc2 = nn.Linear(ae_dims, out_ch * lowest_res * lowest_res)
        self.up = UpscaleBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = x.reshape(b, -1)
        h = self.fc1(h)
        h = F.leaky_relu(self.fc2(h), 0.1)
        h = h.reshape(b, self.out_ch, self.lowest_res, self.lowest_res)
        return self.up(h)  # spatial size: (2 * lowest_res, 2 * lowest_res) = R / 16


class LIAEUDModel(nn.Module):
    """Native PyTorch LIAE-UD Autoencoder supporting 192, 256, and 384 px seamlessly.

    - Shared `encoder` maps RGB `(B, 3, R, R)` -> `(B, e_dims*8, R/32, R/32)` (exact for 192/256/384).
    - `inter_ab` extracts shared expression/gaze/pose/lighting code `(B, ae_dims//2, R/16, R/16)`.
    - `inter_b` extracts target-specific structural residual `(B, ae_dims//2, R/16, R/16)`.
    - `decoder` upscales `cat(ab, ab)` (source identity / swap) or `cat(ab, b)` (target recon)
      back to `(B, 3, R, R)` RGB + `(B, 1, R, R)` soft segmentation mask.
    """

    def __init__(
        self,
        resolution: Literal[192, 256, 384] = 256,
        ae_dims: int = 384,
        e_dims: int = 80,
        d_dims: int = 80,
    ) -> None:
        super().__init__()
        if resolution % 32 != 0:
            raise ValueError(f"Resolution must be divisible by 32 (got {resolution}).")

        self.resolution = int(resolution)
        self.ae_dims = int(ae_dims)
        self.e_dims = int(e_dims)
        self.d_dims = int(d_dims)
        self.lowest_res = self.resolution // 32  # 6 (192), 8 (256), 12 (384)
        inter_ch = max(64, ae_dims // 2)

        # 5 stride-2 downscales: R -> R/2 -> R/4 -> R/8 -> R/16 -> R/32
        self.encoder = nn.Sequential(
            DownscaleBlock(3, e_dims),
            DownscaleBlock(e_dims, e_dims * 2),
            DownscaleBlock(e_dims * 2, e_dims * 4),
            DownscaleBlock(e_dims * 4, e_dims * 8),
            DownscaleBlock(e_dims * 8, e_dims * 8),
        )

        self.inter_ab = LIAEInter(e_dims * 8, self.lowest_res, ae_dims, inter_ch)
        self.inter_b = LIAEInter(e_dims * 8, self.lowest_res, ae_dims, inter_ch)

        # Shared decoder: R/16 -> R/8 -> R/4 -> R/2 -> R (4 PixelShuffle 2x stages)
        dec_in = inter_ch * 2
        self.dec_up1 = UpscaleBlock(dec_in, d_dims * 8)
        self.dec_up2 = UpscaleBlock(d_dims * 8, d_dims * 4)
        self.dec_up3 = UpscaleBlock(d_dims * 4, d_dims * 2)
        self.dec_up4 = UpscaleBlock(d_dims * 2, d_dims)
        self.rgb_head = nn.Conv2d(d_dims, 3, kernel_size=3, padding=1)

        # Dedicated lightweight mask decoder branch
        self.mask_up1 = UpscaleBlock(dec_in, d_dims * 2)
        self.mask_up2 = UpscaleBlock(d_dims * 2, d_dims)
        self.mask_up3 = UpscaleBlock(d_dims, d_dims // 2)
        self.mask_up4 = UpscaleBlock(d_dims // 2, max(16, d_dims // 4))
        self.mask_head = nn.Conv2d(max(16, d_dims // 4), 1, kernel_size=3, padding=1)

    def _decode(self, code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.dec_up1(code)
        x = self.dec_up2(x)
        x = self.dec_up3(x)
        x = self.dec_up4(x)
        rgb = torch.sigmoid(self.rgb_head(x))

        m = self.mask_up1(code)
        m = self.mask_up2(m)
        m = self.mask_up3(m)
        m = self.mask_up4(m)
        mask = torch.sigmoid(self.mask_head(m))
        return rgb, mask

    def forward_source(self, src_inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct source identity: `decoder(cat(InterAB, InterAB))`."""
        feat = self.encoder(src_inp)
        ab = self.inter_ab(feat)
        return self._decode(torch.cat([ab, ab], dim=1))

    def forward_target(
        self,
        dst_inp: torch.Tensor,
        *,
        compute_swap: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return `(dst_recon_rgb, dst_recon_mask, swap_rgb, swap_mask)` from target input.

        Pass `compute_swap=False` during training to skip the unused `cat(ab, ab)` decode (~33% less decoder work).
        """
        feat = self.encoder(dst_inp)
        ab = self.inter_ab(feat)
        b = self.inter_b(feat)
        dst_rgb, dst_mask = self._decode(torch.cat([ab, b], dim=1))
        if not compute_swap:
            return dst_rgb, dst_mask, None, None
        swap_rgb, swap_mask = self._decode(torch.cat([ab, ab], dim=1))
        return dst_rgb, dst_mask, swap_rgb, swap_mask

    @torch.no_grad()
    def swap(self, dst_rgb_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference swap: target expression/lighting via `InterAB` -> source face via `cat(ab, ab)`."""
        feat = self.encoder(dst_rgb_tensor)
        ab = self.inter_ab(feat)
        return self._decode(torch.cat([ab, ab], dim=1))

    def model_hparams(self) -> dict:
        return {
            "resolution": self.resolution,
            "ae_dims": self.ae_dims,
            "e_dims": self.e_dims,
            "d_dims": self.d_dims,
        }


class PatchGANDiscriminator(nn.Module):
    """Lightweight 70x70 spectral-normalized PatchGAN discriminator for Stage B/C pore & eye sharpness."""

    def __init__(self, in_ch: int = 3, base_ch: int = 48) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, base_ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModelEMA:
    """Exponential Moving Average shadow weights for flicker-free video inference."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        shadow_params = [p.data for p in self.shadow.parameters()]
        model_params = [p.data for p in model.parameters()]
        if shadow_params:
            try:
                torch._foreach_mul_(shadow_params, d)
                torch._foreach_add_(shadow_params, model_params, alpha=1.0 - d)
            except (RuntimeError, AttributeError):
                for s_p, m_p in zip(shadow_params, model_params):
                    s_p.mul_(d).add_(m_p, alpha=1.0 - d)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.copy_(m_buf)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.shadow.load_state_dict(state)
