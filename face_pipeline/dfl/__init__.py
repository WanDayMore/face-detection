"""Real DeepFaceLab (DFL) Whole-Face SAEHD integration: presets, workspace exporter, headless driver & runner."""

from .exporter import discover_dfl_runtime, prepare_dfl_workspace
from .presets import (
    DFL_PRESETS,
    auto_scale_dfl_batch_size,
    build_dfl_training_config,
    build_saehd_stage_options,
    dfl_stage_for_step,
)
from .runner import DFLTrainerRunner

__all__ = [
    "DFL_PRESETS",
    "DFLTrainerRunner",
    "auto_scale_dfl_batch_size",
    "build_dfl_training_config",
    "build_saehd_stage_options",
    "dfl_stage_for_step",
    "discover_dfl_runtime",
    "prepare_dfl_workspace",
]
