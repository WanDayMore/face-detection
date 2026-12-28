"""Phase 12 tests: LaMa registry, DFL_PRETRAINED_SPECS catalog, zip extraction, V3 schemas & zero-torch import."""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from face_pipeline.models import DFL_PRETRAINED_SPECS, MODEL_SPECS, ModelRegistry
from face_pipeline.storage import (
    JobQueue,
    JobTarget,
    JobType,
    TrainingConfig,
    TrainingRunMeta,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
)


def _make_dfl_zip_bytes(nested_folder: str | None = "RTM_256_WF") -> bytes:
    buf = io.BytesIO()
    prefix = f"{nested_folder}/" if nested_folder else ""
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{prefix}SAEHD_data.dat", b"fake-saehd-options")
        zf.writestr(f"{prefix}SAEHD_encoder.npy", b"fake-encoder-weights" * 64)
        zf.writestr(f"{prefix}SAEHD_decoder.npy", b"fake-decoder-weights" * 64)
    return buf.getvalue()


def test_lama_registry_and_dfl_pretrained_catalog_and_custom_discovery(tmp_path: Path):
    assert "lama_inpaint" in MODEL_SPECS
    assert MODEL_SPECS["lama_inpaint"].filename == "lama_fp32.onnx"
    assert set(DFL_PRETRAINED_SPECS.keys()) == {
        "dfl_wf_224_fast",
        "dfl_wf_256_rtm",
        "dfl_wf_320_cinema",
        "dfl_df_256_f",
    }

    reg = ModelRegistry(tmp_path / "models_cache")
    items = reg.list_dfl_pretrained()
    assert len(items) == 4
    assert all(item["source"] == "catalog" and item["installed"] is False for item in items)

    # Drop a custom pretrained DFL model folder into models_cache/dfl_pretrained/
    custom_dir = reg.dfl_pretrained_dir / "my_custom_wf_384"
    custom_dir.mkdir(parents=True)
    (custom_dir / "SAEHD_data.dat").write_bytes(b"custom")
    (custom_dir / "SAEHD_encoder.npy").write_bytes(b"weights")

    items2 = reg.list_dfl_pretrained()
    assert len(items2) == 5
    custom = next(i for i in items2 if i["key"] == "my_custom_wf_384")
    assert custom["source"] == "custom" and custom["installed"] is True

    # ensure_dfl_pretrained returns custom folder directly without network access
    assert reg.ensure_dfl_pretrained("my_custom_wf_384", auto_download=False) == custom_dir


def test_ensure_dfl_pretrained_mocked_zip_download_and_idempotent_cache(
    tmp_path: Path,
    monkeypatch,
):
    zip_bytes = _make_dfl_zip_bytes(nested_folder="RTM_256_WF")
    download_calls = {"count": 0}

    class _FakeResp:
        def __init__(self) -> None:
            self.headers = {"content-length": str(len(zip_bytes))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 1024):
            yield zip_bytes

    def _fake_get(url: str, **kwargs):
        download_calls["count"] += 1
        return _FakeResp()

    import face_pipeline.models.registry as reg_mod

    monkeypatch.setattr(reg_mod.requests, "get", _fake_get)
    reg = ModelRegistry(tmp_path / "models_cache")

    out_dir = reg.ensure_dfl_pretrained("dfl_wf_256_rtm", auto_download=True)
    assert download_calls["count"] == 1
    assert out_dir.is_dir()
    # Single top-level folder inside ZIP was cleanly flattened
    assert (out_dir / "SAEHD_data.dat").is_file()
    assert (out_dir / "SAEHD_encoder.npy").is_file()

    # Second call reuses cached folder without re-downloading
    out_dir2 = reg.ensure_dfl_pretrained("dfl_wf_256_rtm", auto_download=True)
    assert out_dir2 == out_dir
    assert download_calls["count"] == 1


def test_v3_schemas_job_queue_roundtrip_and_zero_torch_import(tmp_path: Path):
    cfg = TrainingConfig(
        preset="dfl_wf_320_cinema",
        pretrained_model="dfl_wf_320_cinema",
        resolution=320,
        archi="liae-udt",
        face_type="wf",
        true_face_power=0.02,
        gan_power=0.02,
    )
    assert cfg.eyes_mouth_prio is True
    assert cfg.use_xseg is True

    vfx = VFXBlendConfig()
    assert vfx.jaw_inpaint_enabled is True
    assert vfx.jaw_inpaint_dilate_px == 10
    assert vfx.temporal_deflicker_strength == 0.35
    assert vfx.temporal_color_stabilize == 0.45

    with pytest.raises(ValidationError):
        VFXBlendConfig(temporal_deflicker_strength=0.95)

    ws = WorkspaceManager(tmp_path / "ws")
    meta = TrainingRunMeta(
        run_id="run_dfl_01",
        project_id="proj_v3",
        track_id=1,
        source_dataset_id="src_01",
        pretrained_model="dfl_wf_320_cinema",
        config=cfg,
        trim_window=TrimWindow(start_sec=0.0, end_sec=120.0),
        dfm_rel_path="training_runs/run_dfl_01/model.dfm",
    )
    ws.save_training_run(meta)
    loaded = ws.load_training_run("proj_v3", "run_dfl_01")
    assert loaded.dfm_rel_path == "training_runs/run_dfl_01/model.dfm"
    assert loaded.pretrained_model == "dfl_wf_320_cinema"

    queue = JobQueue(ws)
    job = queue.create_and_enqueue(
        project_id="proj_v3",
        job_type=JobType.TRAIN_DFL_MODEL,
        target=JobTarget.COLAB,
        training_config=cfg,
        training_run_id="run_dfl_01",
        source_dataset_id="src_01",
        track_id=1,
        vfx_config=vfx,
    )
    fetched = queue.get_job(job.job_id)
    assert fetched is not None
    assert fetched.job_type == JobType.TRAIN_DFL_MODEL
    assert fetched.training_config is not None and fetched.training_config.resolution == 320
    assert fetched.vfx_config is not None and fetched.vfx_config.jaw_inpaint_enabled is True

    # Smoke test: importing face_pipeline and server.app in a fresh subprocess must NOT import torch
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, face_pipeline, server.app; assert 'torch' not in sys.modules, 'torch leaked!'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr
