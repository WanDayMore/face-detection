"""Isolated Micromamba `voice` runtime discovery & lazy EC2 GPU bootstrapper (PyTorch CUDA 12.1 + Applio + Seed-VC)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CommandRunner = Callable[[list[str], Path | None], subprocess.CompletedProcess[str]]

APPLIO_GIT_URL = "https://github.com/IAHispano/Applio.git"
SEED_VC_GIT_URL = "https://github.com/Plachtaa/seed-vc.git"


@dataclass(frozen=True)
class VoiceRuntimePaths:
    python_bin: Path | None
    applio_repo: Path | None
    seed_vc_repo: Path | None


def discover_voice_runtime() -> VoiceRuntimePaths:
    """Locate the isolated `voice` Micromamba Python binary, Applio repo, and Seed-VC repo."""
    py_candidates = [
        os.environ.get("FACE_PIPELINE_VOICE_PYTHON", "").strip(),
        "/opt/face-pipeline/micromamba/envs/voice/bin/python",
        "/content/micromamba/envs/voice/bin/python",
    ]
    applio_candidates = [
        os.environ.get("FACE_PIPELINE_APPLIO_REPO", "").strip(),
        "/opt/face-pipeline/Applio",
        "/content/Applio",
    ]
    seed_candidates = [
        os.environ.get("FACE_PIPELINE_SEED_VC_REPO", "").strip(),
        "/opt/face-pipeline/seed-vc",
        "/content/seed-vc",
    ]

    py_bin = next((Path(p) for p in py_candidates if p and Path(p).is_file()), None)
    applio_repo = next((Path(p) for p in applio_candidates if p and Path(p).is_dir()), None)
    seed_repo = next((Path(p) for p in seed_candidates if p and Path(p).is_dir()), None)
    return VoiceRuntimePaths(python_bin=py_bin, applio_repo=applio_repo, seed_vc_repo=seed_repo)


def default_voice_command_runner(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Execute a voice-runtime subprocess with clean stdout/stderr capture."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def ensure_voice_runtime(
    *,
    need_applio: bool = True,
    need_seed_vc: bool = False,
    auto_bootstrap_linux: bool = True,
) -> VoiceRuntimePaths:
    """Return ready `VoiceRuntimePaths`; on Linux EC2 instances with Micromamba, lazily provisions if missing."""
    paths = discover_voice_runtime()
    if paths.python_bin and (not need_applio or paths.applio_repo) and (not need_seed_vc or paths.seed_vc_repo):
        return paths

    if not auto_bootstrap_linux or os.name != "posix":
        return paths

    opt_dir = Path("/opt/face-pipeline")
    mamba_bin = opt_dir / "micromamba" / "bin" / "micromamba"
    if not mamba_bin.is_file():
        return paths

    voice_py = opt_dir / "micromamba" / "envs" / "voice" / "bin" / "python"
    if not voice_py.is_file():
        logger.info("Bootstrapping isolated Micromamba `voice` env (PyTorch CUDA + BS-RoFormer + SpeechBrain)...")
        subprocess.run(
            [
                str(mamba_bin),
                "create",
                "-y",
                "-r",
                str(opt_dir / "micromamba"),
                "-n",
                "voice",
                "python=3.10",
                "pip",
                "-c",
                "conda-forge",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(voice_py),
                "-m",
                "pip",
                "install",
                "--prefer-binary",
                "--index-url",
                "https://download.pytorch.org/whl/cu121",
                "torch==2.3.1",
                "torchaudio==2.3.1",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(voice_py),
                "-m",
                "pip",
                "install",
                "--prefer-binary",
                "numpy>=1.24,<2.0",
                "scipy>=1.11,<1.14",
                "soundfile",
                "librosa",
                "faiss-cpu",
                "audio-separator[gpu]",
                "speechbrain>=1.0",
                "scikit-learn",
                "huggingface_hub",
                "einops",
                "pyyaml",
                "tqdm",
            ],
            check=True,
        )

    git_bin = shutil.which("git")
    if need_applio and not (opt_dir / "Applio").is_dir() and git_bin:
        logger.info("Cloning IAHispano/Applio into %s...", opt_dir / "Applio")
        subprocess.run([git_bin, "clone", "--depth", "1", APPLIO_GIT_URL, str(opt_dir / "Applio")], check=True)
        req = opt_dir / "Applio" / "requirements.txt"
        if req.is_file():
            subprocess.run(
                [str(voice_py), "-m", "pip", "install", "--prefer-binary", "-r", str(req)],
                check=False,
            )

    if need_seed_vc and not (opt_dir / "seed-vc").is_dir() and git_bin:
        logger.info("Cloning Plachtaa/seed-vc into %s...", opt_dir / "seed-vc")
        subprocess.run([git_bin, "clone", "--depth", "1", SEED_VC_GIT_URL, str(opt_dir / "seed-vc")], check=True)
        req = opt_dir / "seed-vc" / "requirements.txt"
        if req.is_file():
            subprocess.run(
                [str(voice_py), "-m", "pip", "install", "--prefer-binary", "-r", str(req)],
                check=False,
            )

    return discover_voice_runtime()
