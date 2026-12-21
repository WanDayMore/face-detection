"""Phase 8.1 tests: Training presets, curriculum stage scheduler, elastic warp, directional relighting & balanced loader."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from torch.utils.data import DataLoader

from face_pipeline.training.augmentations import (
    DenseFacesetDataset,
    apply_directional_relighting_aug,
    apply_elastic_warp,
    compute_balanced_cluster_weights,
)
from face_pipeline.training.presets import (
    TRAINING_PRESETS,
    build_training_config,
    stage_for_step,
)


def test_presets_and_curriculum_stage_scheduler():
    assert set(TRAINING_PRESETS.keys()) == {"quick_192", "standard_256", "cinema_384"}
    cfg = build_training_config("standard_256")
    assert cfg.resolution == 256
    assert cfg.total_steps == 50_000

    assert stage_for_step(0, 100, cfg) == "A"
    assert stage_for_step(39, 100, cfg) == "A"
    assert stage_for_step(40, 100, cfg) == "B"
    assert stage_for_step(79, 100, cfg) == "B"
    assert stage_for_step(85, 100, cfg) == "C"

    # Retraining force_stage override
    forced = build_training_config("quick_192", force_stage="C")
    assert stage_for_step(5, 100, forced) == "C"

    with pytest.raises(KeyError):
        build_training_config("invalid_preset")  # type: ignore[arg-type]


def test_elastic_warp_directional_relighting_and_balanced_weights():
    rng = np.random.default_rng(7)
    img = np.full((192, 192, 3), 140, dtype=np.uint8)
    cv2.circle(img, (96, 96), 45, (200, 180, 160), -1)
    mask = np.full((192, 192), 1.0, dtype=np.float32)
    prio = np.full((192, 192), 1.0, dtype=np.float32)

    w_img, w_mask, w_prio = apply_elastic_warp(img, mask, prio, rng)
    assert w_img.shape == (192, 192, 3)
    assert w_mask.shape == (192, 192)
    assert w_prio.shape == (192, 192)

    relit = apply_directional_relighting_aug(np.full((192, 192, 3), 130, dtype=np.uint8), rng)
    assert relit.shape == (192, 192, 3)
    # Directional shading creates real spatial illumination variance across a uniform face
    assert float(relit.std()) > 5.0

    # Rare cluster (id=9) gets strictly higher weight than dominant cluster (id=0)
    weights = compute_balanced_cluster_weights([0, 0, 0, 0, 0, 0, 0, 0, 0, 9])
    assert weights[-1] > weights[0] * 2.5


def test_dense_faceset_dataset_and_dataloader(tmp_path: Path):
    fs_dir = tmp_path / "dense_src"
    for sub in ("images", "masks", "priority_masks"):
        (fs_dir / sub).mkdir(parents=True)

    samples = []
    for i in range(6):
        img = np.full((192, 192, 3), 80 + i * 20, dtype=np.uint8)
        mask = np.full((192, 192), 255, dtype=np.uint8)
        prio = np.full((192, 192), 128, dtype=np.uint8)
        cv2.imwrite(str(fs_dir / "images" / f"s_{i}.png"), img)
        cv2.imwrite(str(fs_dir / "masks" / f"s_{i}.png"), mask)
        cv2.imwrite(str(fs_dir / "priority_masks" / f"s_{i}.png"), prio)
        samples.append(
            {
                "image": f"images/s_{i}.png",
                "mask": f"masks/s_{i}.png",
                "priority_mask": f"priority_masks/s_{i}.png",
                "cluster_id": 0 if i < 5 else 1,
            }
        )
    (fs_dir / "dense_meta.json").write_text(json.dumps({"samples": samples}), encoding="utf-8")

    ds = DenseFacesetDataset(fs_dir, resolution=192, eye_mouth_weight=3.0)
    loader = DataLoader(ds, batch_size=4, sampler=ds.build_balanced_sampler(num_samples=8))
    batch = next(iter(loader))
    assert batch["inp"].shape == (4, 3, 192, 192)
    assert batch["tgt"].shape == (4, 3, 192, 192)
    assert batch["mask"].shape == (4, 1, 192, 192)
    assert batch["prio"].shape == (4, 1, 192, 192)
    assert float(batch["prio"].min()) >= 1.0
    assert float(batch["prio"].max()) <= 3.01

    # Stage B/C (enable_warp=False) skips redundant RGB conversion and returns identical inp/tgt tensors
    ds.set_stage_flags("B")
    sample_b = ds[0]
    assert sample_b["inp"].data_ptr() == sample_b["tgt"].data_ptr()

    # Byte-capped RAM cache skips preloading when max_cache_mb=0
    ds_no_ram = DenseFacesetDataset(fs_dir, resolution=192, cache_in_ram=True, max_cache_mb=0)
    assert ds_no_ram._cache is None
