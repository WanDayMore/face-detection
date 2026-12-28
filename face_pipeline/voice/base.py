"""Pluggable voice engine contract (V5 RVC v2 + Seed-VC v2; extensible for V5.1 Expressive TTS)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from face_pipeline.storage.schemas import (
    VoiceConvertConfig,
    VoiceEngineName,
    VoiceModelMeta,
    VoiceTrainConfig,
)

VoiceProgressCallback = Callable[[float, int, int, int, int, float, str], None]


@dataclass(frozen=True)
class VoiceTrainResult:
    pth_path: Path | None
    index_path: Path | None
    reference_clip_path: Path | None
    epochs_completed: int


class BaseVoiceEngine(ABC):
    """Unified interface implemented by Applio RVC v2, Seed-VC v2, and future V5.1 TTS engines."""

    engine_name: VoiceEngineName

    @abstractmethod
    def train(
        self,
        voice_id: str,
        dataset_clean_dir: Path,
        output_dir: Path,
        config: VoiceTrainConfig,
        *,
        device: str = "cuda",
        progress_cb: VoiceProgressCallback | None = None,
    ) -> VoiceTrainResult:
        """Train or prepare a reusable voice model in `output_dir`."""

    @abstractmethod
    def convert(
        self,
        source_wav: Path,
        output_wav: Path,
        voice_meta: VoiceModelMeta,
        voice_dir: Path,
        config: VoiceConvertConfig,
        *,
        device: str = "cuda",
        progress_cb: VoiceProgressCallback | None = None,
    ) -> Path:
        """Convert `source_wav` vocals into the target speaker identity and write `output_wav`."""


class VoiceEngineRegistry:
    """Registry mapping engine keys (`rvc_v2`, `seed_vc_v2`) to concrete `BaseVoiceEngine` classes."""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseVoiceEngine]] = {}

    def register(self, cls: type[BaseVoiceEngine]) -> type[BaseVoiceEngine]:
        self._registry[cls.engine_name] = cls
        return cls

    def get(self, name: str) -> type[BaseVoiceEngine]:
        if name not in self._registry:
            raise KeyError(f"Unknown voice engine '{name}'. Available: {sorted(self._registry)}")
        return self._registry[name]

    def list_engines(self) -> list[str]:
        return sorted(self._registry.keys())


voice_engine_registry = VoiceEngineRegistry()
