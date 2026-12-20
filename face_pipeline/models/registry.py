"""Centralized Drive-shared model cache and ONNX downloader/registry."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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


MODEL_SPECS: dict[str, ModelSpec] = {
    "inswapper_128": ModelSpec(
        key="inswapper_128",
        filename="inswapper_128.onnx",
        stage="stage2a",
        description="InsightFace InSwapper 128x128 reference-image face swapper",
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
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class ModelRegistry:
    """Manages shared ONNX weights inside `<workspace>/models_cache/`."""

    def __init__(self, models_dir: Path | str) -> None:
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @property
    def insightface_root(self) -> Path:
        root = self.models_dir / "insightface"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def model_path(self, key: str) -> Path:
        if key not in MODEL_SPECS:
            raise KeyError(f"Unknown model key: {key}")
        return self.models_dir / MODEL_SPECS[key].filename

    def is_buffalo_present(self, pack_name: str = "buffalo_l") -> bool:
        pack_dir = self.insightface_root / "models" / pack_name
        return pack_dir.is_dir() and any(pack_dir.glob("*.onnx"))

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
            installed = p.is_file() and p.stat().st_size > 1024 * 100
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
                    "size_bytes": p.stat().st_size if installed else 0,
                }
            )
        return items

    def ensure_model(
        self,
        key: str,
        auto_download: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Return path to cached ONNX file, optionally downloading from mirror URLs."""
        spec = MODEL_SPECS[key]
        dest = self.model_path(key)
        if (
            dest.is_file()
            and dest.stat().st_size > 1024 * 100
            and (spec.sha256 is None or compute_sha256(dest) == spec.sha256)
        ):
            return dest

        if not auto_download:
            raise FileNotFoundError(
                f"Model '{key}' not found at {dest}. Download it via `face-pipeline models download {key}` "
                f"or place {spec.filename} into {self.models_dir}."
            )

        last_error: Exception | None = None
        for url in spec.urls:
            tmp = dest.with_suffix(".onnx.downloading")
            try:
                with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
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
                if spec.sha256 and compute_sha256(tmp) != spec.sha256:
                    raise RuntimeError(f"SHA-256 mismatch for {spec.filename}")
                shutil.move(str(tmp), str(dest))
                return dest
            except (requests.RequestException, OSError, RuntimeError) as exc:
                last_error = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                continue

        raise RuntimeError(
            f"Failed to download model '{key}' ({spec.filename}) from all mirrors: {last_error}. "
            f"You can manually place {spec.filename} in {self.models_dir}."
        )
