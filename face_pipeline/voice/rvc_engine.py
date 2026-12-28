"""Applio RVC v2 (48kHz + RMVPE + ContentVec + FAISS) headless voice training & conversion engine."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

from face_pipeline.storage.schemas import (
    VoiceConvertConfig,
    VoiceModelMeta,
    VoiceTrainConfig,
)

from .base import (
    BaseVoiceEngine,
    VoiceProgressCallback,
    VoiceTrainResult,
    voice_engine_registry,
)
from .runtime import CommandRunner, default_voice_command_runner, ensure_voice_runtime

logger = logging.getLogger(__name__)

_EPOCH_RE = re.compile(r"epoch\s*[:=]?\s*(\d+)", re.IGNORECASE)


def _select_best_reference_clip(dataset_dir: Path, dest_wav: Path) -> Path | None:
    """Copy the longest clean vocal clip (for Seed-VC v2 fallback & Studio auditioning)."""
    wavs = sorted(dataset_dir.glob("*.wav"), key=lambda p: p.stat().st_size, reverse=True)
    if not wavs:
        return None
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wavs[0], dest_wav)
    return dest_wav


@voice_engine_registry.register
class ApplioRVCEngine(BaseVoiceEngine):
    """Headless Applio (`IAHispano/Applio`) RVC v2 driver executing inside isolated Micromamba `voice` env."""

    engine_name = "rvc_v2"

    def __init__(
        self,
        *,
        voice_python: Path | None = None,
        applio_repo: Path | None = None,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self._voice_python = voice_python
        self._applio_repo = applio_repo
        self._runner = command_runner or default_voice_command_runner

    def _resolve_runtime(self) -> tuple[Path, Path]:
        if self._voice_python and self._applio_repo:
            return self._voice_python, self._applio_repo
        rt = ensure_voice_runtime(need_applio=True, need_seed_vc=False)
        py_bin = self._voice_python or rt.python_bin
        repo = self._applio_repo or rt.applio_repo
        if py_bin is None or not py_bin.is_file():
            raise RuntimeError(
                "Isolated `voice` Python runtime not found. Set FACE_PIPELINE_VOICE_PYTHON or run on AWS EC2 GPU."
            )
        if repo is None or not repo.is_dir():
            raise RuntimeError(
                "Applio repository not found. Set FACE_PIPELINE_APPLIO_REPO or run `build_golden_ami.sh`."
            )
        return py_bin, repo

    def _run_checked(self, cmd: list[str], cwd: Path, step_label: str) -> str:
        logger.info("Applio RVC v2 [%s]: %s", step_label, " ".join(cmd))
        res = self._runner(cmd, cwd)
        if res.returncode != 0:
            tail = "\n".join((res.stdout or "").splitlines()[-40:])
            raise RuntimeError(
                f"Applio RVC v2 '{step_label}' failed (exit {res.returncode}):\n{tail}"
            )
        return res.stdout or ""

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
        py_bin, repo = self._resolve_runtime()
        core_py = str(repo / "core.py")
        model_name = f"fp_{voice_id}"
        sr = int(config.sample_rate)
        gpu_arg = "0" if device != "cpu" else "-"

        ref_clip = _select_best_reference_clip(dataset_clean_dir, output_dir / "reference_clip.wav")

        if progress_cb:
            progress_cb(0.15, 1, 4, 0, config.total_epochs, 0.0, "Applio RVC v2: Preprocessing 48kHz vocal dataset...")
        self._run_checked(
            [
                str(py_bin),
                core_py,
                "preprocess",
                "--dataset_path",
                str(dataset_clean_dir),
                "--model_name",
                model_name,
                "--sample_rate",
                str(sr),
            ],
            repo,
            "preprocess",
        )

        if progress_cb:
            progress_cb(0.30, 2, 4, 0, config.total_epochs, 0.0, f"Applio RVC v2: Extracting {config.f0_method.upper()} pitch & ContentVec...")
        self._run_checked(
            [
                str(py_bin),
                core_py,
                "extract",
                "--model_name",
                model_name,
                "--f0_method",
                config.f0_method,
                "--sample_rate",
                str(sr),
            ],
            repo,
            "extract",
        )

        if progress_cb:
            progress_cb(0.45, 3, 4, 0, config.total_epochs, 0.0, f"Applio RVC v2: Training {config.total_epochs} epochs...")
        train_out = self._run_checked(
            [
                str(py_bin),
                core_py,
                "train",
                "--model_name",
                model_name,
                "--sample_rate",
                str(sr),
                "--save_every_epoch",
                str(config.save_every_epoch),
                "--total_epoch",
                str(config.total_epochs),
                "--batch_size",
                str(config.batch_size),
                "--gpu",
                gpu_arg,
            ],
            repo,
            "train",
        )

        if progress_cb:
            progress_cb(0.88, 4, 4, config.total_epochs, config.total_epochs, 0.0, "Applio RVC v2: Building FAISS timbre index...")
        self._run_checked(
            [str(py_bin), core_py, "index", "--model_name", model_name],
            repo,
            "index",
        )

        # Collect generated `.pth` and `.index` artifacts into Shared Voice Library folder
        logs_dir = repo / "logs" / model_name
        pth_cands = sorted(
            [*logs_dir.glob("*.pth"), *(repo / "weights").glob(f"{model_name}*.pth")]
            if logs_dir.is_dir()
            else [],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        # Filter out discriminator D_*.pth / generator G_*.pth intermediate checkpoints when final weight exists
        final_pths = [p for p in pth_cands if not p.name.startswith(("D_", "G_"))]
        chosen_pth = final_pths[0] if final_pths else (pth_cands[0] if pth_cands else None)
        if chosen_pth is None:
            raise RuntimeError(f"Applio RVC v2 training completed but no .pth model was found in {logs_dir}")

        out_pth = output_dir / "model.pth"
        shutil.copy2(chosen_pth, out_pth)

        idx_cands = sorted(logs_dir.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True) if logs_dir.is_dir() else []
        out_index: Path | None = None
        if idx_cands:
            out_index = output_dir / "model.index"
            shutil.copy2(idx_cands[0], out_index)

        parsed_epochs = [int(m.group(1)) for m in _EPOCH_RE.finditer(train_out)]
        epochs_done = max(parsed_epochs) if parsed_epochs else int(config.total_epochs)

        return VoiceTrainResult(
            pth_path=out_pth,
            index_path=out_index,
            reference_clip_path=ref_clip,
            epochs_completed=epochs_done,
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
        core_py = str(repo / "core.py")

        pth_path = voice_dir / "model.pth"
        if not pth_path.is_file():
            raise FileNotFoundError(
                f"Trained RVC v2 weight `model.pth` missing for voice '{voice_meta.name}'. "
                "Train the voice with RVC v2 first or switch conversion engine to `seed_vc_v2`."
            )
        index_path = voice_dir / "model.index"
        output_wav.parent.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0.55, 1, 1, 0, 1, 0.0, f"Applio RVC v2: Converting vocals ({config.f0_method.upper()}, pitch {config.f0_up_key:+d} st)...")

        cmd = [
            str(py_bin),
            core_py,
            "infer",
            "--input_path",
            str(source_wav),
            "--output_path",
            str(output_wav),
            "--pth_path",
            str(pth_path),
            "--f0_method",
            config.f0_method,
            "--pitch",
            str(int(config.f0_up_key)),
            "--index_rate",
            f"{float(config.index_rate):.3f}",
            "--protect",
            f"{float(config.protect):.3f}",
            "--volume_envelope",
            f"{float(config.rms_mix_rate):.3f}",
            "--export_format",
            "WAV",
        ]
        if index_path.is_file():
            cmd.extend(["--index_path", str(index_path)])
        self._run_checked(cmd, repo, "infer")

        if not output_wav.is_file():
            raise RuntimeError(f"Applio RVC v2 inference finished without producing {output_wav}")
        return output_wav
