"""Phase 1.2 tests: ModelRegistry cache status, SHA-256 verification, and mirror fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from face_pipeline.models.registry import MODEL_SPECS, ModelRegistry, compute_sha256


def test_model_registry_status_and_sha256(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "models_cache")
    status = reg.status()
    keys = {item["key"] for item in status}
    assert "buffalo_l" in keys
    assert "inswapper_128" in keys
    assert all(not item["installed"] for item in status)

    # Create a fake cached model file > 100KB
    fake_path = reg.model_path("inswapper_128")
    payload = b"ONNX_FAKE_WEIGHTS" * 10000
    fake_path.write_bytes(payload)
    assert len(compute_sha256(fake_path)) == 64

    status_after = {item["key"]: item for item in reg.status()}
    assert status_after["inswapper_128"]["installed"] is True

    # Unknown model raises KeyError
    with pytest.raises(KeyError):
        reg.model_path("nonexistent_model")

    # Missing model with auto_download=False raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        reg.ensure_model("gfpgan_1.4", auto_download=False)


def test_model_registry_mirror_fallback(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "models_cache")
    payload = b"X" * (120 * 1024)

    call_count = {"n": 0}

    def fake_get(url, stream=True, timeout=60, allow_redirects=True):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ConnectionError("Primary mirror unavailable")
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = None
        resp.headers = {"content-length": str(len(payload))}
        resp.iter_content.return_value = [payload]
        resp.raise_for_status.return_value = None
        return resp

    with patch("face_pipeline.models.registry.requests.get", side_effect=fake_get):
        out = reg.ensure_model("face_occluder", auto_download=True)
        assert out.is_file()
        assert out.stat().st_size == len(payload)
        assert call_count["n"] == 2
        assert reg.insightface_root.is_dir()
        assert len(MODEL_SPECS["face_occluder"].urls) >= 2
