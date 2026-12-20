"""Selectable LIAE-UD quality presets (Quick 192, Standard 256, Cinema 384) and 3-stage curriculum scheduler."""

from __future__ import annotations

from typing import Literal

from face_pipeline.storage.schemas import TrainingConfig, TrainingPresetName

TRAINING_PRESETS: dict[TrainingPresetName, dict] = {
    "quick_192": {
        "preset": "quick_192",
        "resolution": 192,
        "ae_dims": 256,
        "e_dims": 64,
        "d_dims": 64,
        "total_steps": 10_000,
        "batch_size": 16,
        "lr": 6e-5,
        "preview_interval": 500,
        "checkpoint_interval": 1000,
    },
    "standard_256": {
        "preset": "standard_256",
        "resolution": 256,
        "ae_dims": 384,
        "e_dims": 80,
        "d_dims": 80,
        "total_steps": 50_000,
        "batch_size": 12,
        "lr": 5e-5,
        "preview_interval": 1000,
        "checkpoint_interval": 1000,
    },
    "cinema_384": {
        "preset": "cinema_384",
        "resolution": 384,
        "ae_dims": 512,
        "e_dims": 96,
        "d_dims": 96,
        "total_steps": 100_000,
        "batch_size": 8,
        "lr": 4e-5,
        "preview_interval": 1000,
        "checkpoint_interval": 1000,
    },
}


def build_training_config(preset: TrainingPresetName = "standard_256", **overrides) -> TrainingConfig:
    """Create a validated TrainingConfig initialized from a named quality preset."""
    if preset not in TRAINING_PRESETS:
        raise KeyError(f"Unknown training preset '{preset}'. Choose from {list(TRAINING_PRESETS.keys())}")
    params = dict(TRAINING_PRESETS[preset])
    params.update({k: v for k, v in overrides.items() if v is not None})
    return TrainingConfig(**params)


def stage_for_step(
    step: int,
    target_steps: int,
    cfg: TrainingConfig,
) -> Literal["A", "B", "C"]:
    """Determine active curriculum stage (`A`: structure+warp, `B`: detail+GAN, `C`: lighting fine-tune)."""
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
