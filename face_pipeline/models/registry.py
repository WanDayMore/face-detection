"""Centralized Drive-shared model cache, ONNX downloader/registry, and Pretrained DFL Whole-Face catalog."""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import re
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import requests

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    stage: str
    description: str
    urls: tuple[str, ...]
    size_mb_approx: int
    license_note: str
    sha256: str | None = None
    optional: bool = False
    companion_filename: str | None = None
    companion_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class DFLPretrainedSpec:
    key: str
    label: str
    resolution: Literal[192, 224, 256, 320, 384]
    archi: Literal["liae-ud", "liae-udt", "df-ud", "df-udt"]
    face_type: Literal["wf", "f", "head"]
    description: str
    urls: tuple[str, ...]
    size_mb_approx: int
    recommended_vram_gb: int
    default_batch_size: int
    default_steps: int
    ae_dims: int | None = None
    e_dims: int | None = None
    d_dims: int | None = None
    d_mask_dims: int | None = None
    iterations: int | None = None
    adabelief: bool | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "inswapper_128": ModelSpec(
        key="inswapper_128",
        filename="inswapper_128.onnx",
        stage="stage2a",
        description="InsightFace InSwapper 128x128 reference-image face swapper (Fast Draft)",
        urls=(
            "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx",
        ),
        size_mb_approx=529,
        license_note="Non-commercial / personal / research (InsightFace)",
    ),
    "gfpgan_1.4": ModelSpec(
        key="gfpgan_1.4",
        filename="gfpgan_1.4.onnx",
        stage="stage2a",
        description="GFPGAN v1.4 ONNX face restoration & detail enhancer",
        urls=(
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
        ),
        size_mb_approx=340,
        license_note="Apache 2.0",
        optional=True,
    ),
    "codeformer": ModelSpec(
        key="codeformer",
        filename="codeformer.onnx",
        stage="stage2a",
        description="CodeFormer ONNX face restoration enhancer",
        urls=(
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/codeformer.onnx",
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx",
        ),
        size_mb_approx=376,
        license_note="S-Lab License 1.0 (Non-commercial)",
        optional=True,
    ),
    "face_occluder": ModelSpec(
        key="face_occluder",
        filename="dfl_xseg.onnx",
        stage="stage2a",
        description="Face occlusion segmentation model (keeps hands/glasses/hair in front)",
        urls=(
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/dfl_xseg.onnx",
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/dfl_xseg.onnx",
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/xseg_1.onnx",
            "https://huggingface.co/facefusion/models-3.1.0/resolve/main/xseg_1.onnx",
        ),
        size_mb_approx=67,
        license_note="Open-source / community weights",
        optional=True,
    ),
    "face_landmarker": ModelSpec(
        key="face_landmarker",
        filename="face_landmarker.task",
        stage="stage2b",
        description="MediaPipe 478-point 3D FaceMesh + 52 ARKit expression blendshapes",
        urls=(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        ),
        size_mb_approx=4,
        license_note="Apache 2.0 (Google MediaPipe)",
        optional=True,
    ),
    "bisenet_resnet_34": ModelSpec(
        key="bisenet_resnet_34",
        filename="bisenet_resnet_34.onnx",
        stage="stage2b",
        description="BiSeNet 19-class semantic face parser (hair, glasses, skin, eyes, brows, lips)",
        urls=(
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/bisenet_resnet_34.onnx",
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
        ),
        size_mb_approx=89,
        license_note="MIT (face-parsing.PyTorch)",
        optional=True,
    ),
    "lama_inpaint": ModelSpec(
        key="lama_inpaint",
        filename="lama_fp32.onnx",
        stage="stage2b",
        description="Big-LaMa ONNX inpainting model for seamless narrower-chin / jawline & neck editing",
        urls=(
            "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
            "https://huggingface.co/Carve/LaMa-ONNX/resolve/e275878a20617ecfa82efabe446be19411685500/lama_fp32.onnx",
        ),
        size_mb_approx=198,
        license_note="Apache 2.0 (LaMa / Carve-Photos)",
        optional=True,
    ),
    "fairface": ModelSpec(
        key="fairface",
        filename="fairface.onnx",
        stage="stage1",
        description="FairFace ResNet-34 ONNX demographic classifier (7-class apparent race, gender, 9 age brackets)",
        urls=(
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/fairface.onnx",
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/fairface.onnx",
        ),
        size_mb_approx=85,
        license_note="CC BY 4.0 / Research & Observational Analytics (FairFace)",
        optional=True,
    ),
    "pose_landmarker": ModelSpec(
        key="pose_landmarker",
        filename="pose_landmarker_lite.task",
        stage="stage1",
        description="MediaPipe 33-point full-body 3D PoseLandmarker (torso, stomach, hands, feet & head association)",
        urls=(
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        ),
        size_mb_approx=6,
        license_note="Apache 2.0 (Google MediaPipe)",
        optional=True,
    ),
    "hand_landmarker": ModelSpec(
        key="hand_landmarker",
        filename="hand_landmarker.task",
        stage="stage1",
        description="MediaPipe 21-point 3D HandLandmarker with left/right handedness classification",
        urls=(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        ),
        size_mb_approx=8,
        license_note="Apache 2.0 (Google MediaPipe)",
        optional=True,
    ),
    "nudenet_detector": ModelSpec(
        key="nudenet_detector",
        filename="nudenet_640m.onnx",
        stage="stage1",
        description="NudeNet v3 YOLOv8 ONNX anatomical covered/exposed detector (read-only attire & body observations)",
        urls=(
            "https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx",
            "https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/320n.onnx",
        ),
        size_mb_approx=50,
        license_note="MIT (notAI-tech/NudeNet — strictly read-only observational tagging)",
        optional=True,
    ),
    "clothes_segmenter": ModelSpec(
        key="clothes_segmenter",
        filename="segformer_b2_clothes.onnx",
        stage="stage1",
        description="SegFormer-B2 18-class ATR human & clothing parser ONNX (top, pants, dress, skirt, shoes, accessories)",
        urls=(
            "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_quantized.onnx",
            "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model.onnx",
        ),
        size_mb_approx=29,
        license_note="MIT (mattmdjaga / Xenova segformer_b2_clothes)",
        optional=True,
    ),
    "xseg_2": ModelSpec(
        key="xseg_2",
        filename="xseg_2.onnx",
        stage="stage2b",
        description="FaceFusion XSeg v2 ONNX face occlusion mask (improved hands, fingers & hair boundaries)",
        urls=(
            "https://huggingface.co/facefusion/models-3.1.0/resolve/main/xseg_2.onnx",
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/xseg_2.onnx",
        ),
        size_mb_approx=67,
        license_note="Open-source / community weights (FaceFusion XSeg v2)",
        optional=True,
    ),
    "xseg_3": ModelSpec(
        key="xseg_3",
        filename="xseg_3.onnx",
        stage="stage2b",
        description="FaceFusion XSeg v3 ONNX face occlusion mask (sharpest generic hand/skin/object cutout)",
        urls=(
            "https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx",
            "https://github.com/facefusion/facefusion-assets/releases/download/models-3.2.0/xseg_3.onnx",
        ),
        size_mb_approx=67,
        license_note="Open-source / community weights (FaceFusion XSeg v3)",
        optional=True,
    ),
}

DFL_PRETRAINED_SPECS: dict[str, DFLPretrainedSpec] = {
    "dfl_wf_224_fast": DFLPretrainedSpec(
        key="dfl_wf_224_fast",
        label="DFL WF 224 Fast (1M iters LIAE-UD)",
        resolution=224,
        archi="liae-ud",
        face_type="wf",
        description="Lightweight 1M-iteration pretrained Whole-Face LIAE-UD base for rapid T4/L4 training.",
        urls=(
            "https://huggingface.co/datasets/dimanchkek/Deepfacelive-DFM-Models/resolve/main/Pretrained/pretrain.LIAE-UD.WF.224res.64-64-256-16%20(1M%20iters).zip",
        ),
        size_mb_approx=462,
        recommended_vram_gb=12,
        default_batch_size=12,
        default_steps=35_000,
        ae_dims=256,
        e_dims=64,
        d_dims=64,
        d_mask_dims=16,
        iterations=1_000_000,
    ),
    "dfl_wf_256_rtm": DFLPretrainedSpec(
        key="dfl_wf_256_rtm",
        label="DFL WF 256 RTM (LIAE-UDT Cinema)",
        resolution=256,
        archi="liae-udt",
        face_type="wf",
        description="Recommended 256px Whole-Face LIAE-UDT pretrained base balancing sharp expressions & speed.",
        urls=(
            "https://huggingface.co/datasets/dimanchkek/Deepfacelive-DFM-Models/resolve/main/Pretrained/RTM%20256%20Liae%20udt%20WF%20model.zip",
        ),
        size_mb_approx=1501,
        recommended_vram_gb=16,
        default_batch_size=8,
        default_steps=50_000,
    ),
    "dfl_wf_320_cinema": DFLPretrainedSpec(
        key="dfl_wf_320_cinema",
        label="DFL WF 320 Cinema (LIAE-UDT High-Res)",
        resolution=320,
        archi="liae-udt",
        face_type="wf",
        description="High-resolution 320px Whole-Face LIAE-UDT pretrained base for close-up cinema shots (L4/A100).",
        urls=(
            "https://huggingface.co/datasets/dimanchkek/Deepfacelive-DFM-Models/resolve/main/Pretrained/320RTM-LIAE-UDT.zip",
        ),
        size_mb_approx=1607,
        recommended_vram_gb=24,
        default_batch_size=6,
        default_steps=80_000,
    ),
    "dfl_df_256_f": DFLPretrainedSpec(
        key="dfl_df_256_f",
        label="DFL DF-UDT 256 Full-Face (447k iters · Direct HF)",
        resolution=256,
        archi="df-udt",
        face_type="f",
        description="Direct zero-login HuggingFace DF-UDT 256px Full-Face (brows-to-chin) pretrained base for preserving reference eye and bone proportions.",
        urls=(
            "https://huggingface.co/datasets/dimanchkek/Deepfacelive-DFM-Models/resolve/main/Pretrained/model-DF-UDT256F.zip",
        ),
        size_mb_approx=1035,
        recommended_vram_gb=12,
        default_batch_size=12,
        default_steps=50_000,
        ae_dims=256,
        e_dims=64,
        d_dims=64,
        d_mask_dims=22,
        iterations=447_515,
        adabelief=True,
    ),
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _has_dfl_weight_files(model_dir: Path) -> bool:
    """Return True if `model_dir` contains unpacked DFL SAEHD checkpoint files (.npy/.dat/.dfm)."""
    if not model_dir.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".npy", ".dat", ".dfm"}
        for p in model_dir.rglob("*")
    )


_ALLOWED_DFL_RESOLUTIONS: tuple[int, ...] = (192, 224, 256, 320, 384)
_IMPORT_META_FILENAME = ".import_meta.json"


def _normalize_dfl_resolution(raw: Any) -> Literal[192, 224, 256, 320, 384] | None:
    if raw is None:
        return None
    try:
        val = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if val in _ALLOWED_DFL_RESOLUTIONS:
        return val  # type: ignore[return-value]
    if 128 <= val <= 512:
        nearest = min(_ALLOWED_DFL_RESOLUTIONS, key=lambda r: abs(r - val))
        return nearest  # type: ignore[return-value]
    return None


def _normalize_dfl_archi(raw: Any) -> Literal["liae-ud", "liae-udt", "df-ud", "df-udt"] | None:
    if not raw:
        return None
    s = str(raw).strip().lower().replace("_", "-")
    if s.startswith("df-udt"):
        return "df-udt"
    if s.startswith("df-ud") or s == "df-u":
        return "df-ud"
    if s.startswith("df-"):
        return "df-udt" if "t" in s else "df-ud"
    if s == "df":
        return "df-udt"
    if s.startswith("liae-udt"):
        return "liae-udt"
    if s.startswith("liae-ud") or s == "liae-u":
        return "liae-ud"
    if s.startswith("liae"):
        return "liae-udt" if "t" in s else "liae-ud"
    return None


def _normalize_dfl_face_type(raw: Any) -> Literal["wf", "f", "head"] | None:
    if not raw:
        return None
    s = str(raw).strip().lower()
    if s in {"wf", "whole_face", "wholeface", "whole-face"}:
        return "wf"
    if s in {"f", "full_face", "fullface", "full-face", "full"}:
        return "f"
    if s == "head":
        return "head"
    return None


def _parse_int_opt(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        cleaned = str(raw).replace(",", "").replace("_", "").strip()
        return int(cleaned)
    except (TypeError, ValueError):
        return None


def _parse_bool_opt(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    return None


def _find_dfl_metadata_files(model_dir: Path, suffix: str) -> list[Path]:
    """Find DFL metadata files at root or 1-level nested subfolders (e.g. `model/`)."""
    hits: list[Path] = []
    if not model_dir.is_dir():
        return hits
    suf_low = suffix.lower()
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.name.lower().endswith(suf_low):
            hits.append(p)
        elif p.is_dir() and not p.name.startswith("."):
            for child in sorted(p.iterdir()):
                if child.is_file() and child.name.lower().endswith(suf_low):
                    hits.append(child)
    return hits


def inspect_dfl_pretrained_dir(model_dir: Path) -> dict[str, Any]:
    """Introspect a DFL SAEHD pretrained directory via `*_SAEHD_data.dat` -> `*_SAEHD_summary.txt` -> `.npy` names."""
    resolution: Literal[192, 224, 256, 320, 384] | None = None
    archi: Literal["liae-ud", "liae-udt", "df-ud", "df-udt"] | None = None
    face_type: Literal["wf", "f", "head"] | None = None
    ae_dims: int | None = None
    e_dims: int | None = None
    d_dims: int | None = None
    d_mask_dims: int | None = None
    iterations: int | None = None
    adabelief: bool | None = None

    # 1. Primary: Read pickled `*_SAEHD_data.dat` (or `*data.dat`)
    dat_files = _find_dfl_metadata_files(model_dir, "_saehd_data.dat") or _find_dfl_metadata_files(
        model_dir, "data.dat"
    )
    for dat_path in dat_files:
        try:
            with open(dat_path, "rb") as fh:
                payload = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001 — Corrupt/incompatible pickle falls through to summary.txt/.npy
            logger.debug("Skipping unreadable DFL metadata file %s (%s)", dat_path, exc)
            continue
        if not isinstance(payload, dict):
            continue
        opts = payload.get("options") if isinstance(payload.get("options"), dict) else payload
        if resolution is None:
            resolution = _normalize_dfl_resolution(opts.get("resolution"))
        if archi is None:
            archi = _normalize_dfl_archi(opts.get("archi"))
        if face_type is None:
            face_type = _normalize_dfl_face_type(opts.get("face_type"))
        if ae_dims is None:
            ae_dims = _parse_int_opt(opts.get("ae_dims"))
        if e_dims is None:
            e_dims = _parse_int_opt(opts.get("e_dims"))
        if d_dims is None:
            d_dims = _parse_int_opt(opts.get("d_dims"))
        if d_mask_dims is None:
            d_mask_dims = _parse_int_opt(opts.get("d_mask_dims"))
        if adabelief is None:
            adabelief = _parse_bool_opt(opts.get("adabelief"))
        if iterations is None:
            iterations = _parse_int_opt(payload.get("iter"))
        break

    # 2. Secondary fallback: Parse `*_SAEHD_summary.txt` (or `*summary.txt`)
    summary_files = _find_dfl_metadata_files(model_dir, "_saehd_summary.txt") or _find_dfl_metadata_files(
        model_dir, "summary.txt"
    )
    for sum_path in summary_files:
        try:
            text = sum_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if resolution is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*resolution\s*:\s*(\d+)", text)
            if m:
                resolution = _normalize_dfl_resolution(m.group(1))
        if archi is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*archi\s*:\s*([A-Za-z0-9_-]+)", text)
            if m:
                archi = _normalize_dfl_archi(m.group(1))
        if face_type is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*face_type\s*:\s*([A-Za-z_-]+)", text)
            if m:
                face_type = _normalize_dfl_face_type(m.group(1))
        if ae_dims is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*ae_dims\s*:\s*(\d+)", text)
            if m:
                ae_dims = _parse_int_opt(m.group(1))
        if e_dims is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*e_dims\s*:\s*(\d+)", text)
            if m:
                e_dims = _parse_int_opt(m.group(1))
        if d_dims is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*d_dims\s*:\s*(\d+)", text)
            if m:
                d_dims = _parse_int_opt(m.group(1))
        if d_mask_dims is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*d_mask_dims\s*:\s*(\d+)", text)
            if m:
                d_mask_dims = _parse_int_opt(m.group(1))
        if adabelief is None:
            m = re.search(r"(?im)^\s*[\|=*\s]*adabelief\s*:\s*(True|False)", text)
            if m:
                adabelief = _parse_bool_opt(m.group(1))
        if iterations is None:
            m = re.search(r"(?im)Current\s+iteration\s*:\s*([0-9,_]+)", text)
            if m:
                iterations = _parse_int_opt(m.group(1))

    # 3. Tertiary fallback: Infer architecture from `.npy` tensor filenames & folder name hints
    if archi is None and model_dir.is_dir():
        npy_names = [p.name.lower() for p in model_dir.rglob("*.npy") if p.is_file()]
        has_dec_src = any("decoder_src" in n for n in npy_names)
        has_dec_dst = any("decoder_dst" in n for n in npy_names)
        has_inter_ab = any("inter_ab" in n or "inter_b" in n for n in npy_names)
        if has_dec_src and has_dec_dst:
            archi = "df-udt"
        elif has_inter_ab:
            archi = "liae-udt"

    folder_low = model_dir.name.lower()
    if archi is None:
        if "df-udt" in folder_low or "df_udt" in folder_low or "dfudt" in folder_low:
            archi = "df-udt"
        elif "df-ud" in folder_low or "df_ud" in folder_low:
            archi = "df-ud"
        elif "liae-udt" in folder_low or "liae_udt" in folder_low:
            archi = "liae-udt"
        elif "liae-ud" in folder_low or "liae_ud" in folder_low:
            archi = "liae-ud"
    if resolution is None:
        for res_cand in (384, 320, 256, 224, 192):
            if str(res_cand) in folder_low:
                resolution = res_cand  # type: ignore[assignment]
                break
    if face_type is None:
        if re.search(r"(?:^|[_\-\s])wf(?:$|[_\-\s])|whole", folder_low):
            face_type = "wf"
        elif re.search(r"(?:^|[_\-\s])head(?:$|[_\-\s])", folder_low):
            face_type = "head"
        elif re.search(r"(?:\d+f(?:$|[_\-\s])|(?:^|[_\-\s])full(?:$|[_\-\s_]))", folder_low):
            face_type = "f"

    eff_res: Literal[192, 224, 256, 320, 384] = resolution or 256
    eff_archi: Literal["liae-ud", "liae-udt", "df-ud", "df-udt"] = archi or "liae-udt"
    eff_ft: Literal["wf", "f", "head"] = face_type or "wf"

    if eff_res <= 224:
        default_bs, rec_vram, default_steps = 16, 12, 35_000
    elif eff_res <= 256:
        default_bs, rec_vram, default_steps = 12, 16, 50_000
    elif eff_res <= 320:
        default_bs, rec_vram, default_steps = 8, 24, 65_000
    else:
        default_bs, rec_vram, default_steps = 4, 24, 80_000

    size_mb = (
        round(sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / (1024 * 1024))
        if model_dir.is_dir()
        else 0
    )

    return {
        "resolution": eff_res,
        "archi": eff_archi,
        "face_type": eff_ft,
        "ae_dims": ae_dims,
        "e_dims": e_dims,
        "d_dims": d_dims,
        "d_mask_dims": d_mask_dims,
        "iterations": iterations,
        "adabelief": adabelief,
        "recommended_vram_gb": rec_vram,
        "default_batch_size": default_bs,
        "default_steps": default_steps,
        "size_mb_approx": size_mb,
    }


def _slugify_dfl_key(name: str) -> str:
    """Turn a user-friendly model label into a safe directory key under `dfl_pretrained/`."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "").strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "custom_dfl_model"
    if cleaned in {"scratch", "finetune"} or cleaned in DFL_PRETRAINED_SPECS:
        cleaned = f"custom_{cleaned}"
    return cleaned[:64]


def _unwrap_single_subdir(root: Path) -> Path:
    """Descend through up to 3 single-directory wrapper layers (e.g. `DF-UDT320/model/`)."""
    cur = root
    for _ in range(3):
        entries = [p for p in cur.iterdir() if p.name != "__MACOSX" and not p.name.startswith(".")]
        if len(entries) == 1 and entries[0].is_dir():
            cur = entries[0]
        else:
            break
    return cur


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive safely (zip-slip guarded) and flatten single wrapper subfolders if present."""
    tmp_extract = dest_dir.parent / f".{dest_dir.name}.extracting"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract, ignore_errors=True)
    tmp_extract.mkdir(parents=True, exist_ok=True)
    try:
        base_resolved = tmp_extract.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                target = (tmp_extract / member.filename).resolve()
                try:
                    target.relative_to(base_resolved)
                except ValueError as exc:
                    raise ValueError(f"Blocked unsafe zip path: {member.filename}") from exc
                zf.extract(member, tmp_extract)

        # Unwrap single wrapper folder(s) like `DF-UDT320/model/` cleanly
        src_root = _unwrap_single_subdir(tmp_extract)
        if not _has_dfl_weight_files(src_root):
            raise ValueError(
                "Archive did not contain any DeepFaceLab SAEHD weight files (.npy, .dat, or .dfm)."
            )

        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        shutil.move(str(src_root), str(dest_dir))
    finally:
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)


class ModelRegistry:
    """Manages shared ONNX/MediaPipe weights & Pretrained DFL Whole-Face models in `<workspace>/models_cache/`."""

    def __init__(self, models_dir: Path | str) -> None:
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @property
    def insightface_root(self) -> Path:
        root = self.models_dir / "insightface"
        root.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def dfl_pretrained_dir(self) -> Path:
        root = self.models_dir / "dfl_pretrained"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def model_path(self, key: str) -> Path:
        if key not in MODEL_SPECS:
            raise KeyError(f"Unknown model key: {key}")
        return self.models_dir / MODEL_SPECS[key].filename

    def dfl_pretrained_path(self, key: str) -> Path:
        clean = Path(key).name
        if not clean or clean in {".", ".."}:
            raise ValueError(f"Invalid DFL pretrained model key: {key}")
        return self.dfl_pretrained_dir / clean

    def is_buffalo_present(self, pack_name: str = "buffalo_l") -> bool:
        pack_dir = self.insightface_root / "models" / pack_name
        return pack_dir.is_dir() and any(pack_dir.glob("*.onnx"))

    def _build_custom_dfl_item(self, child: Path) -> dict[str, Any]:
        meta = inspect_dfl_pretrained_dir(child)
        custom_label: str | None = None
        meta_file = child / _IMPORT_META_FILENAME
        if meta_file.is_file():
            try:
                raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(raw_meta, dict) and isinstance(raw_meta.get("label"), str):
                    custom_label = raw_meta["label"].strip() or None
            except (OSError, ValueError):
                custom_label = None

        archi_upper = str(meta["archi"]).upper()
        ft_upper = str(meta["face_type"]).upper()
        dims_parts = []
        if meta["ae_dims"] is not None:
            dims_parts.append(f"ae{meta['ae_dims']}")
        if meta["e_dims"] is not None:
            dims_parts.append(f"e{meta['e_dims']}")
        if meta["d_dims"] is not None:
            dims_parts.append(f"d{meta['d_dims']}")
        dims_str = "/".join(dims_parts)
        iters_str = f"{round(meta['iterations'] / 1000)}k iters" if meta["iterations"] else ""
        summary_bits = [b for b in [archi_upper, f"{meta['resolution']}px", ft_upper, iters_str, dims_str] if b]

        return {
            "key": child.name,
            "label": custom_label or f"{child.name} ({archi_upper} {meta['resolution']}px {ft_upper})",
            "resolution": meta["resolution"],
            "archi": meta["archi"],
            "face_type": meta["face_type"],
            "ae_dims": meta["ae_dims"],
            "e_dims": meta["e_dims"],
            "d_dims": meta["d_dims"],
            "d_mask_dims": meta["d_mask_dims"],
            "iterations": meta["iterations"],
            "adabelief": meta["adabelief"],
            "description": f"Imported pretrained DeepFaceLab checkpoint ({' · '.join(summary_bits)}) in models_cache/dfl_pretrained/{child.name}",
            "size_mb_approx": meta["size_mb_approx"],
            "recommended_vram_gb": meta["recommended_vram_gb"],
            "default_batch_size": meta["default_batch_size"],
            "default_steps": meta["default_steps"],
            "source": "custom",
            "installed": True,
            "path": str(child),
        }

    def list_dfl_pretrained(self) -> list[dict]:
        """List catalog pretrained DFL models plus introspected custom folders in `dfl_pretrained/`."""
        items: list[dict] = []
        seen: set[str] = set()
        for spec in DFL_PRETRAINED_SPECS.values():
            p = self.dfl_pretrained_path(spec.key)
            installed = _has_dfl_weight_files(p)
            inspected = inspect_dfl_pretrained_dir(p) if installed else {}
            seen.add(spec.key)
            items.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "resolution": spec.resolution,
                    "archi": spec.archi,
                    "face_type": spec.face_type,
                    "ae_dims": spec.ae_dims if spec.ae_dims is not None else inspected.get("ae_dims"),
                    "e_dims": spec.e_dims if spec.e_dims is not None else inspected.get("e_dims"),
                    "d_dims": spec.d_dims if spec.d_dims is not None else inspected.get("d_dims"),
                    "d_mask_dims": spec.d_mask_dims if spec.d_mask_dims is not None else inspected.get("d_mask_dims"),
                    "iterations": spec.iterations if spec.iterations is not None else inspected.get("iterations"),
                    "adabelief": spec.adabelief if spec.adabelief is not None else inspected.get("adabelief"),
                    "description": spec.description,
                    "size_mb_approx": spec.size_mb_approx,
                    "recommended_vram_gb": spec.recommended_vram_gb,
                    "default_batch_size": spec.default_batch_size,
                    "default_steps": spec.default_steps,
                    "source": "catalog",
                    "installed": installed,
                    "path": str(p),
                }
            )

        # Discover & introspect custom user-imported pretrained DFL folders in `models_cache/dfl_pretrained/`
        if self.dfl_pretrained_dir.is_dir():
            for child in sorted(self.dfl_pretrained_dir.iterdir()):
                if child.name.startswith(".") or child.name in seen:
                    continue
                if child.is_dir() and _has_dfl_weight_files(child):
                    items.append(self._build_custom_dfl_item(child))
        return items

    def import_dfl_pretrained_archive(self, zip_path: Path | str, name: str = "") -> dict[str, Any]:
        """Unpack a `.zip` DeepFaceLab SAEHD pretrained checkpoint safely into `models_cache/dfl_pretrained/<key>/`."""
        src_zip = Path(zip_path).expanduser().resolve()
        if not src_zip.is_file():
            raise FileNotFoundError(f"ZIP archive not found: {src_zip}")
        if not zipfile.is_zipfile(src_zip):
            raise ValueError(f"File is not a valid ZIP archive: {src_zip.name}")

        display_name = (name or "").strip() or src_zip.stem
        key = _slugify_dfl_key(display_name)
        dest_dir = self.dfl_pretrained_path(key)
        _safe_extract_zip(src_zip, dest_dir)
        (dest_dir / _IMPORT_META_FILENAME).write_text(
            json.dumps({"label": display_name}, indent=2),
            encoding="utf-8",
        )
        return self._build_custom_dfl_item(dest_dir)

    def import_dfl_pretrained_local_path(self, src_path: Path | str, name: str = "") -> dict[str, Any]:
        """Import a local `.zip` archive or unpacked DeepFaceLab checkpoint directory instantly."""
        raw = str(src_path).strip().strip('"').strip("'")
        if not raw:
            raise ValueError("Source path cannot be empty.")
        src = Path(raw).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Local path not found: {src}")

        if src.is_file():
            if src.suffix.lower() == ".zip" or zipfile.is_zipfile(src):
                return self.import_dfl_pretrained_archive(src, name=name or src.stem)
            raise ValueError(
                f"Expected a .zip archive or unpacked DFL model folder, got file: {src.name}"
            )

        if not src.is_dir():
            raise ValueError(f"Unsupported path type: {src}")

        unwrapped = _unwrap_single_subdir(src)
        if not _has_dfl_weight_files(unwrapped):
            raise ValueError(
                f"Folder '{src}' contains no DeepFaceLab SAEHD weight files (.npy, .dat, or .dfm)."
            )

        display_name = (name or "").strip() or src.name
        key = _slugify_dfl_key(display_name)
        dest_dir = self.dfl_pretrained_path(key)

        if unwrapped.resolve() != dest_dir.resolve():
            staging = dest_dir.parent / f".{dest_dir.name}.importing"
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            try:
                shutil.copytree(unwrapped, staging)
                if dest_dir.exists():
                    shutil.rmtree(dest_dir, ignore_errors=True)
                shutil.move(str(staging), str(dest_dir))
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)

        (dest_dir / _IMPORT_META_FILENAME).write_text(
            json.dumps({"label": display_name}, indent=2),
            encoding="utf-8",
        )
        return self._build_custom_dfl_item(dest_dir)

    def delete_custom_dfl_pretrained(self, key: str) -> bool:
        """Delete a user-imported custom pretrained DFL base; built-in catalog keys are protected."""
        raw = (key or "").strip()
        if not raw or Path(raw).name != raw or raw in {".", ".."} or "/" in raw or "\\" in raw:
            raise ValueError(f"Invalid DFL pretrained model key: {key}")
        if raw in DFL_PRETRAINED_SPECS:
            raise ValueError(f"Cannot delete built-in catalog pretrained base '{raw}'.")
        target = self.dfl_pretrained_path(raw)
        if not target.is_dir():
            return False
        shutil.rmtree(target)
        return True

    def ensure_dfl_pretrained(
        self,
        key: str,
        auto_download: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Return directory containing unpacked pretrained DFL SAEHD model weights, downloading if needed."""
        dest_dir = self.dfl_pretrained_path(key)
        if _has_dfl_weight_files(dest_dir):
            return dest_dir

        if key not in DFL_PRETRAINED_SPECS:
            raise FileNotFoundError(
                f"Custom DFL pretrained model '{key}' not found at {dest_dir}. "
                f"Place unpacked DFL SAEHD weights (.npy/.dat) into {dest_dir} or pick a catalog preset."
            )

        spec = DFL_PRETRAINED_SPECS[key]
        if not auto_download:
            raise FileNotFoundError(
                f"Pretrained DFL model '{key}' not cached at {dest_dir}. "
                f"Run `face-pipeline models download-dfl {key}` or enable Colab pre-warm."
            )

        last_error: Exception | None = None
        for url in spec.urls:
            tmp_zip = self.dfl_pretrained_dir / f".{key}.downloading.zip"
            try:
                with requests.get(url, stream=True, timeout=120, allow_redirects=True) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0))
                    downloaded = 0
                    with open(tmp_zip, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb:
                                    progress_cb(downloaded, total)
                if not zipfile.is_zipfile(tmp_zip):
                    raise RuntimeError(f"Downloaded archive for '{key}' is not a valid ZIP file.")
                _safe_extract_zip(tmp_zip, dest_dir)
                tmp_zip.unlink(missing_ok=True)
                if not _has_dfl_weight_files(dest_dir):
                    raise RuntimeError(f"Archive '{key}' unpacked cleanly but contained no DFL weight files.")
                return dest_dir
            except (requests.RequestException, OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
                last_error = exc
                if tmp_zip.exists():
                    tmp_zip.unlink(missing_ok=True)
                continue

        raise RuntimeError(
            f"Failed to download pretrained DFL model '{key}' from all mirrors: {last_error}."
        )

    def status(self) -> list[dict]:
        items: list[dict] = [
            {
                "key": "buffalo_l",
                "filename": "insightface/models/buffalo_l/*.onnx",
                "stage": "stage1",
                "description": "InsightFace buffalo_l (SCRFD-10G detector + ArcFace w600k_r50 Re-ID)",
                "size_mb_approx": 326,
                "license_note": "Non-commercial / personal / research (InsightFace)",
                "optional": False,
                "installed": self.is_buffalo_present("buffalo_l"),
                "path": str(self.insightface_root / "models" / "buffalo_l"),
            }
        ]
        for spec in MODEL_SPECS.values():
            p = self.model_path(spec.key)
            comp_p = (self.models_dir / spec.companion_filename) if spec.companion_filename else None
            main_ok = p.is_file() and p.stat().st_size > 1024 * 100
            comp_ok = comp_p is None or (comp_p.is_file() and comp_p.stat().st_size > 1024 * 100)
            installed = main_ok and comp_ok
            size_bytes = 0
            if installed:
                size_bytes = p.stat().st_size + (comp_p.stat().st_size if comp_p is not None else 0)
            items.append(
                {
                    "key": spec.key,
                    "filename": spec.filename,
                    "stage": spec.stage,
                    "description": spec.description,
                    "size_mb_approx": spec.size_mb_approx,
                    "license_note": spec.license_note,
                    "optional": spec.optional,
                    "installed": installed,
                    "path": str(p),
                    "size_bytes": size_bytes,
                }
            )
        return items

    def _download_with_mirrors(
        self,
        key: str,
        filename: str,
        dest: Path,
        urls: tuple[str, ...],
        *,
        sha256: str | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Path:
        last_error: Exception | None = None
        for url in urls:
            tmp = dest.with_suffix(dest.suffix + ".downloading")
            try:
                with requests.get(url, stream=True, timeout=120, allow_redirects=True) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0))
                    downloaded = 0
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb:
                                    progress_cb(downloaded, total)
                if tmp.stat().st_size < 1024 * 100:
                    raise RuntimeError(f"Downloaded file too small ({tmp.stat().st_size} bytes)")
                if sha256 and compute_sha256(tmp) != sha256:
                    raise RuntimeError(f"SHA-256 mismatch for {filename}")
                shutil.move(str(tmp), str(dest))
                return dest
            except (requests.RequestException, OSError, RuntimeError) as exc:
                last_error = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                continue

        raise RuntimeError(
            f"Failed to download model '{key}' ({filename}) from all mirrors: {last_error}. "
            f"You can manually place {filename} in {self.models_dir}."
        )

    def ensure_model(
        self,
        key: str,
        auto_download: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Return path to cached ONNX/MediaPipe file (plus external `.onnx_data` companion if needed)."""
        spec = MODEL_SPECS[key]
        dest = self.model_path(key)
        comp_dest = (self.models_dir / spec.companion_filename) if spec.companion_filename else None

        main_ready = (
            dest.is_file()
            and dest.stat().st_size > 1024 * 100
            and (spec.sha256 is None or compute_sha256(dest) == spec.sha256)
        )
        comp_ready = comp_dest is None or (comp_dest.is_file() and comp_dest.stat().st_size > 1024 * 100)

        if main_ready and comp_ready:
            return dest

        if not auto_download:
            missing_name = spec.filename if not main_ready else (spec.companion_filename or spec.filename)
            raise FileNotFoundError(
                f"Model '{key}' ({missing_name}) not found in {self.models_dir}. "
                f"Download it via `face-pipeline models download {key}`."
            )

        if not main_ready:
            self._download_with_mirrors(
                key, spec.filename, dest, spec.urls, sha256=spec.sha256, progress_cb=progress_cb
            )
        if comp_dest is not None and not comp_ready and spec.companion_urls:
            self._download_with_mirrors(
                key,
                spec.companion_filename or comp_dest.name,
                comp_dest,
                spec.companion_urls,
                progress_cb=progress_cb,
            )
        return dest
