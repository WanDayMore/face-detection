"""Seed-VC v2 (Plachtaa/seed-vc) zero-shot & short-clip (5-30s) voice conversion companion engine."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

from face_pipeline.storage.schemas import (
    VoiceConvertConfig,
    VoiceModelMeta,
    VoiceTrainConfig,
)

from .audio_io import probe_audio_duration_sec
from .base import (
    BaseVoiceEngine,
    VoiceProgressCallback,
    VoiceTrainResult,
    voice_engine_registry,
)
from .runtime import CommandRunner, default_voice_command_runner, ensure_voice_runtime

logger = logging.getLogger(__name__)


@voice_engine_registry.register
class SeedVCv2Engine(BaseVoiceEngine):
    """Zero-shot / rapid DiT Flow-Matching companion for 5-30s reference clips (`Plachtaa/seed-vc`)."""

    engine_name = "seed_vc_v2"

    def __init__(
        self,
        *,
        voice_python: Path | None = None,
        seed_vc_repo: Path | None = None,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self._voice_python = voice_python
        self._seed_vc_repo = seed_vc_repo
        self._runner = command_runner or default_voice_command_runner

    def _resolve_runtime(self) -> tuple[Path, Path]:
        if self._voice_python and self._seed_vc_repo:
            return self._voice_python, self._seed_vc_repo
        rt = ensure_voice_runtime(need_applio=False, need_seed_vc=True)
        py_bin = self._voice_python or rt.python_bin
        repo = self._seed_vc_repo or rt.seed_vc_repo
        if py_bin is None or not py_bin.is_file():
            raise RuntimeError(
                "Isolated `voice` Python runtime not found. Set FACE_PIPELINE_VOICE_PYTHON or run on AWS EC2 GPU."
            )
        if repo is None or not repo.is_dir():
            raise RuntimeError(
                "Seed-VC repository not found. Set FACE_PIPELINE_SEED_VC_REPO or run `build_golden_ami.sh`."
            )
        return py_bin, repo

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
        """Prepare & validate a clean 5-30s reference vocal profile for instant Seed-VC v2 conversion (0 epochs needed)."""
        wavs = sorted(dataset_clean_dir.glob("*.wav"), key=lambda p: p.stat().st_size, reverse=True)
        if not wavs:
            raise ValueError(f"No clean vocal WAV clips found for Seed-VC v2 voice '{voice_id}'.")

        # Prefer a clean clip between 5s and 30s; otherwise pick the longest available clean clip
        chosen = wavs[0]
        for cand in wavs:
            dur = probe_audio_duration_sec(cand)
            if 5.0 <= dur <= 30.0:
                chosen = cand
                break

        ref_dest = output_dir / "reference_clip.wav"
        ref_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chosen, ref_dest)

        if progress_cb:
            progress_cb(0.95, 1, 1, 1, 1, 0.0, "Seed-VC v2 reference clip prepared (ready for zero-shot conversion)")

        return VoiceTrainResult(
            pth_path=None,
            index_path=None,
            reference_clip_path=ref_dest,
            epochs_completed=0,
        )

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
        py_bin, repo = self._resolve_runtime()
        ref_wav = voice_dir / "reference_clip.wav"
        if not ref_wav.is_file():
            raise FileNotFoundError(
                f"Seed-VC v2 reference clip missing for voice '{voice_meta.name}': {ref_wav}"
            )

        infer_v2 = repo / "inference_v2.py"
        infer_script = infer_v2 if infer_v2.is_file() else (repo / "inference.py")
        if not infer_script.is_file():
            raise FileNotFoundError(f"Seed-VC inference script not found inside {repo}")

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(
                0.55,
                1,
                1,
                0,
                1,
                0.0,
                f"Seed-VC v2: Zero-shot conversion ({config.seed_vc_diffusion_steps} diffusion steps, pitch {config.f0_up_key:+d} st)...",
            )

        with tempfile.TemporaryDirectory(prefix="fp_seedvc_") as tmpdir:
            tmp_out = Path(tmpdir)
            cmd = [
                str(py_bin),
                str(infer_script),
                "--source",
                str(source_wav),
                "--target",
                str(ref_wav),
                "--output",
                str(tmp_out),
                "--diffusion-steps",
                str(int(config.seed_vc_diffusion_steps)),
                "--semi-tone-shift",
                str(int(config.f0_up_key)),
                "--fp16",
                "True" if device != "cpu" else "False",
            ]
            logger.info("Seed-VC v2 convert: %s", " ".join(cmd))
            res = self._runner(cmd, repo)
            if res.returncode != 0:
                tail = "\n".join((res.stdout or "").splitlines()[-40:])
                raise RuntimeError(f"Seed-VC v2 conversion failed (exit {res.returncode}):\n{tail}")

            out_wavs = sorted(tmp_out.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not out_wavs:
                raise RuntimeError(f"Seed-VC v2 completed without writing any WAV file in {tmp_out}")
            shutil.copy2(out_wavs[0], output_wav)
        return output_wav
