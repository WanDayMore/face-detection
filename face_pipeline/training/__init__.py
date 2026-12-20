"""V2 Native PyTorch LIAE-UD Neural Autoencoder, Synthetic Relighting Augmentations & 3-Stage Trainer."""

from .presets import TRAINING_PRESETS, build_training_config, stage_for_step

__all__ = [
    "TRAINING_PRESETS",
    "build_training_config",
    "stage_for_step",
]
