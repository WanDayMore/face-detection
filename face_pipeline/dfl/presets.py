"""DeepFaceLab Whole-Face (WF) SAEHD presets and 3-stage progressive curriculum option builder."""

from __future__ import annotations

import os
from typing import Any, Literal

from face_pipeline.models.registry import DFL_PRETRAINED_SPECS
from face_pipeline.storage.schemas import (
    FinetuneMode,
    TrainingConfig,
    TrainingPresetName,
)

DFL_PRESETS: dict[TrainingPresetName, dict[str, Any]] = {
    key: {
        "preset": key,
        "pretrained_model": key,
        "resolution": spec.resolution,
        "archi": spec.archi,
        "face_type": spec.face_type,
        "batch_size": spec.default_batch_size,
        "total_steps": spec.default_steps,
        "eyes_mouth_prio": True,
        "uniform_yaw": True,
        "true_face_power": 0.01,
        "gan_power": 0.01,
        "ct_mode": "lct",
        "use_xseg": True,
        "preview_interval": 1000,
        "checkpoint_interval": 1000,
    }
    for key, spec in DFL_PRETRAINED_SPECS.items()
}  # type: ignore[misc]

FINETUNE_PRESETS: dict[str, dict[str, Any]] = {
    "same_target_new_scene": {
        "total_steps": 8_000,
        "stage_a_frac": 0.0,
        "stage_b_frac": 0.625,  # 5,000 steps Stage B (random_warp=False)
        "stage_c_frac": 0.375,  # 3,000 steps Stage C (GAN polish)
        "gan_power": 0.1,
    },
    "new_target_person": {
        "total_steps": 15_000,
        "stage_a_frac": 0.27,  # ~4,050 steps short Stage A (random_warp=True geometry alignment)
        "stage_b_frac": 0.46,  # ~6,900 steps Stage B
        "stage_c_frac": 0.27,  # ~4,050 steps Stage C
        "gan_power": 0.1,
    },
}


def apply_finetune_preset(cfg: TrainingConfig, mode: FinetuneMode) -> TrainingConfig:
    """Apply a V4.4 Fast Cross-Video SAEHD Fine-Tune schedule preset onto `cfg`."""
    if mode == "none" or mode not in FINETUNE_PRESETS:
        return cfg
    return cfg.model_copy(update={"finetune_mode": mode, **FINETUNE_PRESETS[mode]})


def auto_scale_dfl_batch_size(
    resolution: int,
    base_batch_size: int,
    vram_mb: int | None,
    cpu_count: int | None = None,
) -> int:
    """Scale DFL SAEHD batch size to saturate GPU VRAM without starving low-vCPU hosts (e.g. 4-vCPU g6.xlarge)."""
    if vram_mb is None or vram_mb <= 0:
        return base_batch_size
    if vram_mb >= 36_000:  # A100 40GB / 80GB
        target = 32 if resolution <= 224 else (24 if resolution <= 256 else (16 if resolution <= 320 else 8))
    elif vram_mb >= 20_000:  # L4 24GB / A10G 24GB / RTX 3090 / 4090 (leave headroom for Stage B GAN discriminator)
        target = 16 if resolution <= 224 else (12 if resolution <= 256 else (8 if resolution <= 320 else 4))
    elif vram_mb >= 14_000:  # T4 16GB / V100 16GB
        target = 12 if resolution <= 224 else (8 if resolution <= 256 else (6 if resolution <= 320 else 4))
    else:
        return base_batch_size

    # On <= 4 vCPU instances (e.g. g6.xlarge = 2 physical cores), large batch sizes stall the GPU
    # waiting on CPU random-warp augmentation. Cap at 8 so GPU utilization stays high.
    eff_cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 8)
    if eff_cpus <= 4:
        cpu_cap = 10 if resolution <= 224 else (8 if resolution <= 256 else 6)
        return max(2, min(cpu_cap, max(base_batch_size, target)))

    return max(2, min(64, max(base_batch_size, target)))


def build_dfl_training_config(
    preset: TrainingPresetName = "dfl_wf_256_rtm",
    **overrides: Any,
) -> TrainingConfig:
    """Create a validated V3 DFL SAEHD `TrainingConfig` from a Whole-Face preset."""
    if preset not in DFL_PRESETS:
        raise KeyError(f"Unknown DFL preset '{preset}'. Choose from {list(DFL_PRESETS.keys())}")
    params = dict(DFL_PRESETS[preset])
    params.update({k: v for k, v in overrides.items() if v is not None})
    return TrainingConfig(**params)


def dfl_stage_for_step(
    step: int,
    target_steps: int,
    cfg: TrainingConfig,
) -> Literal["A", "B", "C"]:
    """Determine active DFL SAEHD curriculum stage:
    - Stage A: Random warp ON + eyes/mouth priority + uniform yaw (expression & angle generalization)
    - Stage B: Random warp OFF + true face shape + GAN detail + color transfer (sharp identity & chin shape)
    - Stage C: Fine-tuning polish with LR dropout + low-noise color & GAN refinement
    """
    if cfg.force_stage in ("A", "B", "C"):
        return cfg.force_stage
    safe_total = max(1, target_steps)
    frac = min(1.0, max(0.0, float(step) / float(safe_total)))
    a_end = cfg.stage_a_frac
    b_end = min(1.0, cfg.stage_a_frac + cfg.stage_b_frac)
    if frac < a_end:
        return "A"
    if frac < b_end:
        return "B"
    return "C"


def build_saehd_stage_options(
    cfg: TrainingConfig,
    stage: Literal["A", "B", "C"],
) -> dict[str, Any]:
    """Translate V3 `TrainingConfig` + curriculum stage into official DeepFaceLab `Model_SAEHD` options."""
    base: dict[str, Any] = {
        "resolution": int(cfg.resolution),
        "face_type": cfg.face_type,
        "archi": cfg.archi,
        "models_opt_on_gpu": True,
        "batch_size": int(cfg.batch_size),
        "masked_training": True,
        "eyes_mouth_prio": bool(cfg.eyes_mouth_prio),
        "uniform_yaw": bool(cfg.uniform_yaw),
        "blur_out_mask": False,
        "adabelief": True,
        "clipgrad": True,
        "pretrain": False,
        "random_src_flip": True,
        "random_dst_flip": True,
    }
    # DeepFaceLab only builds `D_train` (`true_face_power`) for `df*` architectures, never `liae*`
    effective_true_face = 0.0 if "liae" in cfg.archi.lower() else float(cfg.true_face_power)

    if stage == "A":
        base.update(
            {
                "random_warp": True,
                "random_hsv_power": 0.05,
                "lr_dropout": "n",
                "true_face_power": 0.0,
                "gan_power": 0.0,
                "gan_patch_size": max(16, int(cfg.resolution) // 8),
                "gan_dims": 16,
                "ct_mode": "none",
            }
        )
    elif stage == "B":
        base.update(
            {
                "random_warp": False,
                "random_hsv_power": 0.02,
                "lr_dropout": "y",
                "true_face_power": effective_true_face,
                "gan_power": float(cfg.gan_power),
                "gan_patch_size": max(16, int(cfg.resolution) // 8),
                "gan_dims": 16,
                "ct_mode": cfg.ct_mode,
            }
        )
    else:  # Stage C — fine lighting & detail polish
        base.update(
            {
                "random_warp": False,
                "random_hsv_power": 0.0,
                "lr_dropout": "y",
                "true_face_power": effective_true_face,
                "gan_power": float(min(0.05, max(cfg.gan_power, 0.015))) if cfg.gan_power > 0 else 0.0,
                "gan_patch_size": max(16, int(cfg.resolution) // 8),
                "gan_dims": 16,
                "ct_mode": cfg.ct_mode,
            }
        )
    return base
