"""Centralized Drive-shared model cache, ONNX downloader/registry, and Pretrained DFL Whole-Face catalog."""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import requests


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
    face_type: Literal["wf", "head"]
    description: str
    urls: tuple[str, ...]
    size_mb_approx: int
    recommended_vram_gb: int
    default_batch_size: int
    default_steps: int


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
    "sam2_hiera_small_encoder": ModelSpec(
        key="sam2_hiera_small_encoder",
        filename="sam2.1_hiera_small_encoder.onnx",
        stage="stage1",
        description="SAM 2.1 Hiera-Small Vision Encoder ONNX for crisp foreground occluder matting",
        urls=(
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder_fp16.onnx",
        ),
        size_mb_approx=82,
        license_note="Apache 2.0 (Meta SAM 2.1 / onnx-community)",
        optional=True,
        companion_filename="vision_encoder_fp16.onnx_data",
        companion_urls=(
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder_fp16.onnx_data",
        ),
    ),
    "sam2_hiera_small_decoder": ModelSpec(
        key="sam2_hiera_small_decoder",
        filename="sam2.1_hiera_small_decoder.onnx",
        stage="stage1",
        description="SAM 2.1 Hiera-Small Prompt Encoder & Mask Decoder ONNX for foreground holdout masks",
        urls=(
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_fp16.onnx",
        ),
        size_mb_approx=11,
        license_note="Apache 2.0 (Meta SAM 2.1 / onnx-community)",
        optional=True,
        companion_filename="prompt_encoder_mask_decoder_fp16.onnx_data",
        companion_urls=(
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_fp16.onnx_data",
        ),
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


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive safely (zip-slip guarded) and flatten a single top-level folder if present."""
    tmp_extract = dest_dir.parent / f".{dest_dir.name}.extracting"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract, ignore_errors=True)
    tmp_extract.mkdir(parents=True, exist_ok=True)
    try:
        base_resolved = tmp_extract.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                target = (tmp_extract / member.filename).resolve()
                if not str(target).startswith(str(base_resolved)):
                    raise ValueError(f"Blocked unsafe zip path: {member.filename}")
                zf.extract(member, tmp_extract)

        # If archive wraps all files inside a single root folder, unwrap it cleanly
        entries = [p for p in tmp_extract.iterdir() if p.name != "__MACOSX"]
        src_root = entries[0] if (len(entries) == 1 and entries[0].is_dir()) else tmp_extract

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

    def list_dfl_pretrained(self) -> list[dict]:
        """List catalog pretrained DFL Whole-Face models plus any custom folders dropped in `dfl_pretrained/`."""
        items: list[dict] = []
        seen: set[str] = set()
        for spec in DFL_PRETRAINED_SPECS.values():
            p = self.dfl_pretrained_path(spec.key)
            installed = _has_dfl_weight_files(p)
            seen.add(spec.key)
            items.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "resolution": spec.resolution,
                    "archi": spec.archi,
                    "face_type": spec.face_type,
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

        # Discover custom user-dropped pretrained DFL model folders in Drive `models_cache/dfl_pretrained/`
        if self.dfl_pretrained_dir.is_dir():
            for child in sorted(self.dfl_pretrained_dir.iterdir()):
                if child.name.startswith(".") or child.name in seen:
                    continue
                if child.is_dir() and _has_dfl_weight_files(child):
                    items.append(
                        {
                            "key": child.name,
                            "label": f"Custom Drive Model: {child.name}",
                            "resolution": 256,
                            "archi": "liae-udt",
                            "face_type": "wf",
                            "description": f"User-supplied pretrained DeepFaceLab model in models_cache/dfl_pretrained/{child.name}",
                            "size_mb_approx": round(
                                sum(f.stat().st_size for f in child.rglob("*") if f.is_file()) / (1024 * 1024)
                            ),
                            "recommended_vram_gb": 16,
                            "default_batch_size": 8,
                            "default_steps": 50_000,
                            "source": "custom",
                            "installed": True,
                            "path": str(child),
                        }
                    )
        return items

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
