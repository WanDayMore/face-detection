"""BS-RoFormer vocal/BGM separation & optional de-reverb driver (`python-audio-separator` inside isolated `voice` env)."""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio_io import read_wav_float, write_wav_float
from .runtime import CommandRunner, default_voice_command_runner, discover_voice_runtime

logger = logging.getLogger(__name__)

BS_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEREVERB_MODEL = "UVR-DeEcho-DeReverb.pth"


@dataclass(frozen=True)
class SeparatedStems:
    vocals_wav: Path
    instrumental_wav: Path
    used_neural_separator: bool


def _build_separator_script() -> str:
    return (
        "import sys, pathlib\n"
        "from audio_separator.separator import Separator\n"
        "in_wav, out_dir, model_dir, model_name = sys.argv[1:5]\n"
        "sep = Separator(output_dir=out_dir, model_file_dir=model_dir, output_format='WAV')\n"
        "sep.load_model(model_filename=model_name)\n"
        "outs = sep.separate(in_wav)\n"
        "for o in outs:\n"
        "    print('STEM_OUT:' + str(pathlib.Path(out_dir) / o), flush=True)\n"
    )


def separate_vocals_and_bgm(
    input_wav: Path | str,
    vocals_out_wav: Path | str,
    instrumental_out_wav: Path | str,
    *,
    models_cache_dir: Path | None = None,
    dereverb: bool = False,
    voice_python: Path | None = None,
    command_runner: CommandRunner | None = None,
    allow_fallback_copy: bool = True,
) -> SeparatedStems:
    """Split `input_wav` into clean dry `vocals.wav` + preserved `instrumental_bg.wav` using BS-RoFormer."""
    in_p = Path(input_wav)
    voc_out = Path(vocals_out_wav)
    inst_out = Path(instrumental_out_wav)
    voc_out.parent.mkdir(parents=True, exist_ok=True)
    inst_out.parent.mkdir(parents=True, exist_ok=True)

    py_bin = voice_python or discover_voice_runtime().python_bin
    runner = command_runner or default_voice_command_runner
    sep_models_dir = (models_cache_dir / "voice" / "separator") if models_cache_dir else (voc_out.parent / "_sep_models")
    sep_models_dir.mkdir(parents=True, exist_ok=True)

    if py_bin is not None and py_bin.is_file():
        with tempfile.TemporaryDirectory(prefix="fp_bs_roformer_") as tmpdir:
            tmp_p = Path(tmpdir)
            res = runner(
                [
                    str(py_bin),
                    "-c",
                    _build_separator_script(),
                    str(in_p),
                    str(tmp_p),
                    str(sep_models_dir),
                    BS_ROFORMER_MODEL,
                ],
                None,
            )
            if res.returncode == 0:
                found_voc: Path | None = None
                found_inst: Path | None = None
                for wav_f in sorted(tmp_p.glob("*.wav")):
                    low = wav_f.name.lower()
                    if "vocal" in low:
                        found_voc = wav_f
                    elif "instrumental" in low or "no_vocal" in low or "other" in low:
                        found_inst = wav_f
                if found_voc and found_inst:
                    if dereverb:
                        with tempfile.TemporaryDirectory(prefix="fp_dereverb_") as drv_tmp:
                            drv_res = runner(
                                [
                                    str(py_bin),
                                    "-c",
                                    _build_separator_script(),
                                    str(found_voc),
                                    drv_tmp,
                                    str(sep_models_dir),
                                    DEREVERB_MODEL,
                                ],
                                None,
                            )
                            if drv_res.returncode == 0:
                                dry_cands = [
                                    p for p in Path(drv_tmp).glob("*.wav") if "no_reverb" in p.name.lower() or "dry" in p.name.lower()
                                ]
                                if dry_cands:
                                    found_voc = dry_cands[0]
                    shutil.copy2(found_voc, voc_out)
                    shutil.copy2(found_inst, inst_out)
                    return SeparatedStems(vocals_wav=voc_out, instrumental_wav=inst_out, used_neural_separator=True)
            logger.warning(
                "BS-RoFormer separation returned exit %s; falling back cleanly: %s",
                res.returncode,
                (res.stdout or "")[-300:],
            )

    if not allow_fallback_copy:
        raise RuntimeError(
            "BS-RoFormer vocal separator requires the isolated GPU `voice` runtime (`FACE_PIPELINE_VOICE_PYTHON`)."
        )

    # Graceful offline/CPU fallback: preserve full audio as vocals and write silent instrumental track
    samples, sr = read_wav_float(in_p)
    write_wav_float(voc_out, samples, sample_rate=sr)
    write_wav_float(inst_out, np.zeros_like(samples), sample_rate=sr)
    return SeparatedStems(vocals_wav=voc_out, instrumental_wav=inst_out, used_neural_separator=False)
