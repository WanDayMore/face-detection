"""Elastic warp, synthetic directional shadow/highlight relighting, and pose/expression-balanced dataset loader."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


@lru_cache(maxsize=16)
def _pixel_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


@lru_cache(maxsize=16)
def _unit_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    return np.meshgrid(xs, ys)


def apply_elastic_warp(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    prio: np.ndarray,
    rng: np.random.Generator,
    strength: float = 0.045,
    *,
    warp_image_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply smooth low-frequency elastic grid warp (Stage A) synchronously to image, mask & priority map."""
    h, w = img_bgr.shape[:2]
    grid_n = 5
    dx_small = rng.normal(0.0, strength * w, size=(grid_n, grid_n)).astype(np.float32)
    dy_small = rng.normal(0.0, strength * h, size=(grid_n, grid_n)).astype(np.float32)
    # Pin outer border displacements to zero to prevent black edge pull-in
    dx_small[0, :] = dx_small[-1, :] = dx_small[:, 0] = dx_small[:, -1] = 0.0
    dy_small[0, :] = dy_small[-1, :] = dy_small[:, 0] = dy_small[:, -1] = 0.0

    dx = cv2.resize(dx_small, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(dy_small, (w, h), interpolation=cv2.INTER_CUBIC)
    grid_x, grid_y = _pixel_grid(h, w)
    map_x = grid_x + dx
    map_y = grid_y + dy

    w_img = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if warp_image_only:
        return w_img, mask, prio
    w_mask = cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    w_prio = cv2.remap(prio, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return w_img, w_mask, w_prio


def apply_directional_relighting_aug(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    max_gradient: float = 0.40,
    max_temp_shift: float = 0.12,
) -> np.ndarray:
    """Apply synthetic directional 2D shadow/highlight gradients + warm/cool color temperature shifts.

    Teaches the LIAE-UD decoder how the source subject's skin responds to directional key lights,
    side shadows, and warm/cool ambient lighting even from 30-50 still photos.
    """
    h, w = img_bgr.shape[:2]

    # Random directional lighting plane along angle theta
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    strength = float(rng.uniform(0.10, max_gradient))
    xx, yy = _unit_grid(h, w)
    grad = xx * np.cos(theta) + yy * np.sin(theta)  # in [-1.41, 1.41]
    shade = np.clip(1.0 + strength * grad, 0.45, 1.55)

    # Warm/cool directional color temperature tint (BGR channels)
    temp = float(rng.uniform(-max_temp_shift, max_temp_shift))
    channel_gain = np.array([1.0 - temp, 1.0, 1.0 + temp], dtype=np.float32).reshape(1, 1, 3)

    # Global exposure & gamma jitter via 256-entry uint8 LUT (~750x faster than per-pixel np.power)
    gamma = float(rng.uniform(0.82, 1.22))
    lut = np.power(np.clip(np.linspace(0.0, 1.0, 256, dtype=np.float32), 1e-4, 1.0), gamma)
    out = lut[img_bgr] * shade[..., None] * channel_gain
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_affine_and_flip(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    prio: np.ndarray,
    rng: np.random.Generator,
    *,
    allow_flip: bool = True,
    max_rot_deg: float = 10.0,
    max_scale_delta: float = 0.06,
    max_shift_frac: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random similarity jitter + optional horizontal flip applied identically to RGB, mask & priority."""
    h, w = img_bgr.shape[:2]
    if allow_flip and rng.random() < 0.5:
        img_bgr = cv2.flip(img_bgr, 1)
        mask = cv2.flip(mask, 1)
        prio = cv2.flip(prio, 1)

    angle = float(rng.uniform(-max_rot_deg, max_rot_deg))
    scale = float(rng.uniform(1.0 - max_scale_delta, 1.0 + max_scale_delta))
    tx = float(rng.uniform(-max_shift_frac * w, max_shift_frac * w))
    ty = float(rng.uniform(-max_shift_frac * h, max_shift_frac * h))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    a_img = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    a_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a_prio = cv2.warpAffine(prio, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return a_img, a_mask, a_prio


def compute_balanced_cluster_weights(cluster_ids: list[int]) -> list[float]:
    """Return inverse-frequency sample weights so rare poses/expressions sample equally."""
    if not cluster_ids:
        return []
    counts = Counter(cluster_ids)
    # Softened inverse frequency (sqrt-damped) avoids extreme overfitting on 1-frame outliers
    return [1.0 / float(np.sqrt(max(1, counts[c]))) for c in cluster_ids]


class DenseFacesetDataset(Dataset):
    """PyTorch Dataset reading a dense faceset directory (`images/`, `masks/`, `priority_masks/`, `dense_meta.json`)."""

    def __init__(
        self,
        faceset_dir: Path | str,
        *,
        resolution: int = 256,
        eye_mouth_weight: float = 3.0,
        enable_warp: bool = True,
        enable_relight: bool = True,
        allow_flip: bool = True,
        seed: int = 42,
        cache_in_ram: bool = True,
        max_cache_samples: int = 4000,
        max_cache_mb: int = 2048,
    ) -> None:
        self.dir = Path(faceset_dir)
        meta_path = self.dir / "dense_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Dense faceset metadata missing: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.samples: list[dict] = meta.get("samples", [])
        if not self.samples:
            raise ValueError(f"Dense faceset at {self.dir} contains zero samples.")

        self.resolution = resolution
        self.eye_mouth_weight = float(max(1.0, eye_mouth_weight))
        self.enable_warp = enable_warp
        self.enable_relight = enable_relight
        self.allow_flip = allow_flip
        self._rng = np.random.default_rng(seed)
        self._cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        est_bytes = len(self.samples) * resolution * resolution * 5
        if cache_in_ram and len(self.samples) <= max_cache_samples and est_bytes <= max_cache_mb * 1024 * 1024:
            self._preload_ram_cache()

    def _preload_ram_cache(self) -> None:
        """Load all raw uint8 crops/masks/priority maps into RAM once to eliminate Drive FUSE I/O."""
        n = len(self.samples)
        workers = min(8, max(1, n))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            self._cache = list(pool.map(self._read_disk_sample, range(n)))

    def reseed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def set_stage_flags(self, stage: str) -> None:
        """Toggle Stage A warp ON vs. Stage B/C warp OFF dynamically during curriculum."""
        self.enable_warp = stage == "A"
        self.enable_relight = stage in ("A", "B", "C")

    def build_balanced_sampler(self, num_samples: int | None = None) -> WeightedRandomSampler:
        cluster_ids = [int(s.get("cluster_id", 0)) for s in self.samples]
        weights = compute_balanced_cluster_weights(cluster_ids)
        return WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=num_samples or max(len(self.samples), 64),
            replacement=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _read_disk_sample(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        item = self.samples[idx]
        img = cv2.imread(str(self.dir / item["image"]))
        if img is None:
            raise RuntimeError(f"Missing faceset image: {self.dir / item['image']}")
        mask = cv2.imread(str(self.dir / item["mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.full(img.shape[:2], 255, dtype=np.uint8)
        prio = cv2.imread(str(self.dir / item["priority_mask"]), cv2.IMREAD_GRAYSCALE)
        if prio is None:
            prio = np.zeros(img.shape[:2], dtype=np.uint8)

        if img.shape[0] != self.resolution or img.shape[1] != self.resolution:
            img = cv2.resize(img, (self.resolution, self.resolution), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
            prio = cv2.resize(prio, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
        return img, mask, prio

    def _load_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._cache is not None:
            return self._cache[idx]
        return self._read_disk_sample(idx)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img_raw, mask_u8, prio_u8 = self._load_raw(idx)
        mask_f = mask_u8.astype(np.float32) * (1.0 / 255.0)
        prio_f = 1.0 + (prio_u8.astype(np.float32) * (1.0 / 255.0)) * (self.eye_mouth_weight - 1.0)

        # Geometric affine + flip (applied to both target and warped input)
        img_tgt, mask_tgt, prio_tgt = apply_affine_and_flip(
            img_raw, mask_f, prio_f, self._rng, allow_flip=self.allow_flip
        )

        # Synthetic directional relighting applied identically to input & target so decoder learns true relighting
        if self.enable_relight and self._rng.random() < 0.75:
            img_tgt = apply_directional_relighting_aug(img_tgt, self._rng)

        tgt_rgb = cv2.cvtColor(img_tgt, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        tgt_t = torch.from_numpy(np.transpose(tgt_rgb, (2, 0, 1)))

        # Stage A elastic warp is applied ONLY to encoder input so the autoencoder learns to un-warp expressions!
        if self.enable_warp:
            img_inp, _, _ = apply_elastic_warp(
                img_tgt, mask_tgt, prio_tgt, self._rng, warp_image_only=True
            )
            inp_rgb = cv2.cvtColor(img_inp, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            inp_t = torch.from_numpy(np.transpose(inp_rgb, (2, 0, 1)))
        else:
            inp_t = tgt_t

        return {
            "inp": inp_t,
            "tgt": tgt_t,
            "mask": torch.from_numpy(mask_tgt[None, ...].astype(np.float32)),
            "prio": torch.from_numpy(prio_tgt[None, ...].astype(np.float32)),
        }
