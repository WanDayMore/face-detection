"""V5.2 Tests: Real SAEHD Checkpoint Introspection, HF DF-UDT 256 F, Full-Face Alignment, Importers & S3 Pre-Stage."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import shutil
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.dense.compatibility import _pick_df_pretrained_key
from face_pipeline.dense.landmarker import (
    RIGID_SKULL_INDICES,
    RIGID_TEMPLATE_256,
    estimate_rigid_skull_affine,
)
from face_pipeline.dfl.exporter import prepare_dfl_workspace
from face_pipeline.models.registry import (
    DFL_PRETRAINED_SPECS,
    ModelRegistry,
    inspect_dfl_pretrained_dir,
)
from face_pipeline.stage2.base import IdentitySpec
from face_pipeline.stage2.dfm_swapper import DFMSwapperPlugin
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.storage.schemas import (
    FrameDetection,
    FrameRecord,
    SourceDiversityReport,
    TrackSwapAssignment,
    VideoMetadata,
)
from face_pipeline.storage.workspace import WorkspaceManager
from face_pipeline.video.writer import ChunkedVideoWriter
from server.app import create_app


def _write_synthetic_saehd_dir(
    dest_dir: Path,
    *,
    prefix: str = "DF-UDT320",
    resolution: int = 320,
    face_type: str = "wf",
    archi: str = "df-udt",
    ae_dims: int = 360,
    e_dims: int = 90,
    d_dims: int = 90,
    d_mask_dims: int = 22,
    adabelief: bool = True,
    iterations: int = 540_000,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "iter": iterations,
        "options": {
            "resolution": resolution,
            "face_type": face_type,
            "archi": archi,
            "ae_dims": ae_dims,
            "e_dims": e_dims,
            "d_dims": d_dims,
            "d_mask_dims": d_mask_dims,
            "adabelief": adabelief,
        },
    }
    with open(dest_dir / f"{prefix}_SAEHD_data.dat", "wb") as fh:
        pickle.dump(payload, fh)
    if archi.startswith("df"):
        (dest_dir / f"{prefix}_SAEHD_decoder_src.npy").write_bytes(b"fake-df-src-weights")
        (dest_dir / f"{prefix}_SAEHD_decoder_dst.npy").write_bytes(b"fake-df-dst-weights")
    else:
        (dest_dir / f"{prefix}_SAEHD_inter_AB.npy").write_bytes(b"fake-liae-inter-ab")
    return dest_dir


def _make_zip_from_dir(src_dir: Path, zip_path: Path, *, inner_prefix: str = "DF-UDT320/model") -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                rel = f.relative_to(src_dir).as_posix()
                zf.write(f, arcname=f"{inner_prefix}/{rel}")
    return zip_path


class _MemoryS3Client:
    """Minimal in-memory boto3 S3 mock supporting list_objects_v2, upload_file, download_file."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def list_objects_v2(self, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        contents = []
        for k, data in sorted(self.objects.items()):
            if k.startswith(Prefix):
                etag = hashlib.md5(data).hexdigest()
                contents.append({"Key": k, "Size": len(data), "ETag": f'"{etag}"'})
        return {"Contents": contents, "IsTruncated": False}

    def upload_file(self, Filename: str, Bucket: str, Key: str, Config: Any = None) -> None:
        self.objects[Key] = Path(Filename).read_bytes()

    def download_file(self, Bucket: str, Key: str, Filename: str, Config: Any = None) -> None:
        Path(Filename).parent.mkdir(parents=True, exist_ok=True)
        Path(Filename).write_bytes(self.objects[Key])


def test_real_saehd_data_dat_introspection_and_fallbacks(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models_cache")

    # 1. Primary: Pickled *_SAEHD_data.dat (DeepfakeVFX DF-UDT WF 320)
    custom_dir = _write_synthetic_saehd_dir(
        reg.dfl_pretrained_dir / "df_udt_wf_320",
        prefix="DF-UDT320",
        resolution=320,
        face_type="wf",
        archi="df-udt",
        ae_dims=360,
        e_dims=90,
        d_dims=90,
        d_mask_dims=22,
        adabelief=True,
        iterations=540_000,
    )
    assert custom_dir.is_dir()

    listed = {m["key"]: m for m in reg.list_dfl_pretrained()}
    assert "df_udt_wf_320" in listed
    item = listed["df_udt_wf_320"]
    assert item["source"] == "custom"
    assert item["archi"] == "df-udt"
    assert item["resolution"] == 320
    assert item["face_type"] == "wf"
    assert item["ae_dims"] == 360
    assert item["e_dims"] == 90
    assert item["d_dims"] == 90
    assert item["d_mask_dims"] == 22
    assert item["iterations"] == 540_000
    assert item["adabelief"] is True
    assert item["default_batch_size"] == 8

    # 2. Secondary fallback: Corrupt .dat + readable *_SAEHD_summary.txt
    sum_dir = tmp_path / "summary_only"
    sum_dir.mkdir(parents=True)
    (sum_dir / "DF224_SAEHD_data.dat").write_bytes(b"corrupt-pickle-bytes")
    (sum_dir / "DF224_SAEHD_summary.txt").write_text(
        (
            "== Model Summary ==\n"
            "Current iteration: 1,000,000\n"
            "== resolution: 224 ==\n"
            "face_type: wf\n"
            "archi: df-udt\n"
            "ae_dims: 256\n"
            "e_dims: 64\n"
            "d_dims: 64\n"
            "d_mask_dims: 22\n"
            "adabelief: True\n"
        ),
        encoding="utf-8",
    )
    parsed = inspect_dfl_pretrained_dir(sum_dir)
    assert parsed["archi"] == "df-udt"
    assert parsed["resolution"] == 224
    assert parsed["face_type"] == "wf"
    assert parsed["ae_dims"] == 256
    assert parsed["e_dims"] == 64
    assert parsed["d_dims"] == 64
    assert parsed["d_mask_dims"] == 22
    assert parsed["iterations"] == 1_000_000
    assert parsed["adabelief"] is True
    assert parsed["default_batch_size"] == 16

    # 3. Tertiary fallback: .npy tensor filename detection when .dat & summary.txt are absent
    npy_only = tmp_path / "mystery_model"
    npy_only.mkdir(parents=True)
    (npy_only / "custom_SAEHD_decoder_src.npy").write_bytes(b"x")
    (npy_only / "custom_SAEHD_decoder_dst.npy").write_bytes(b"y")
    inferred = inspect_dfl_pretrained_dir(npy_only)
    assert inferred["archi"] == "df-udt"


def test_catalog_dfl_df_256_f_and_full_face_alignment_and_exporter(tmp_path: Path) -> None:
    # 1. Verify catalog entry for zero-login HuggingFace DF-UDT 256 Full-Face
    assert "dfl_df_256_f" in DFL_PRETRAINED_SPECS
    spec = DFL_PRETRAINED_SPECS["dfl_df_256_f"]
    assert spec.archi == "df-udt"
    assert spec.resolution == 256
    assert spec.face_type == "f"
    assert spec.ae_dims == 256
    assert spec.e_dims == 64
    assert spec.d_dims == 64
    assert spec.d_mask_dims == 22
    assert spec.iterations == 447_515
    assert spec.adabelief is True
    assert "model-DF-UDT256F.zip" in spec.urls[0]

    # 2. Verify FULL_FACE_TEMPLATE_256 yields ~1.22x tighter scale than WF RIGID_TEMPLATE_256
    pts = np.zeros((478, 3), dtype=np.float32)
    for k, idx in enumerate(RIGID_SKULL_INDICES):
        pts[idx, :2] = RIGID_TEMPLATE_256[k] * 2.0 + np.array([100.0, 80.0], dtype=np.float32)

    m_wf = estimate_rigid_skull_affine(pts, image_size=256, face_type="wf")
    m_f = estimate_rigid_skull_affine(pts, image_size=256, face_type="f")
    scale_wf = float(np.hypot(m_wf[0, 0], m_wf[0, 1]))
    scale_f = float(np.hypot(m_f[0, 0], m_f[0, 1]))
    assert scale_f / scale_wf == pytest.approx(1.22, rel=0.05)

    # 3. Verify DFMSwapperPlugin & Stage2Runner propagate face_type="f" from run.json
    plugin = DFMSwapperPlugin()
    prep = plugin.prepare_identity(
        IdentitySpec(mode="trained_model", model_path=tmp_path / "model.dfm", extra={"face_type": "f"})
    )
    assert prep.metadata["face_type"] == "f"

    run_dir = tmp_path / "run_abc"
    run_dir.mkdir(parents=True)
    (run_dir / "model.dfm").write_bytes(b"fake-dfm")
    (run_dir / "run.json").write_text(json.dumps({"config": {"face_type": "f"}}), encoding="utf-8")
    inferred_ft = Stage2Runner._infer_dfm_face_type(
        TrackSwapAssignment(track_id=1, mode="trained_model", trained_model_path="model.dfm"),
        run_dir / "model.dfm",
    )
    assert inferred_ft == "f"

    # 4. Verify exporter.py maps face_type="f" -> `--face-type full_face`
    ws = WorkspaceManager(tmp_path / "ws")
    vid = tmp_path / "clip.mp4"
    with ChunkedVideoWriter(vid, width=128, height=128, fps=25.0, prefer_nvenc=False) as w:
        frame = np.full((128, 128, 3), 128, dtype=np.uint8)
        for _ in range(4):
            w.write_frame(frame)
    proj = ws.create_project(
        name="FullFace Export",
        video_meta=VideoMetadata(
            filename="clip.mp4",
            relative_path="source/clip.mp4",
            width=128,
            height=128,
            fps=25.0,
            frame_count=4,
            duration_sec=0.16,
            has_audio=False,
        ),
    )
    shutil.copy2(vid, ws.source_dir(proj.project_id) / "clip.mp4")
    chunk_dir = ws.stage1_chunks_dir(proj.project_id)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    with open(chunk_dir / "chunk_0000.jsonl", "w", encoding="utf-8") as fh:
        for i in range(4):
            rec = FrameRecord(
                frame_idx=i,
                pts_sec=i / 25.0,
                faces=[
                    FrameDetection(
                        track_id=1,
                        bbox=[20.0, 20.0, 100.0, 100.0],
                        det_score=0.95,
                        kps=[[45, 50], [75, 50], [60, 65], [50, 80], [70, 80]],
                    )
                ],
            )
            fh.write(rec.model_dump_json() + "\n")
    ds_dir = ws.source_dataset_dir(proj.project_id, "src_1")
    ds_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ds_dir / "ref.jpg"), np.full((128, 128, 3), 140, dtype=np.uint8))
    ws.save_source_dataset(proj.project_id, SourceDiversityReport(dataset_id="src_1", name="Ref"))

    captured_cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str], _cwd: Path | None = None) -> None:
        captured_cmds.append(cmd)
        if "extract" in cmd:
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "00001.jpg"), np.full((64, 64, 3), 120, dtype=np.uint8))

    fake_repo = tmp_path / "dfl_repo"
    fake_repo.mkdir()
    (fake_repo / "main.py").write_text("# stub", encoding="utf-8")
    prepare_dfl_workspace(
        ws,
        proj.project_id,
        "run_f_test",
        "src_1",
        1,
        face_type="f",
        use_xseg=False,
        dfl_python=tmp_path / "python",
        dfl_repo=fake_repo,
        use_gpu=False,
        command_runner=_fake_runner,
    )
    assert len(captured_cmds) == 2
    for cmd in captured_cmds:
        ft_idx = cmd.index("--face-type")
        assert cmd[ft_idx + 1] == "full_face"


def test_importers_zip_slip_guard_delete_protection_and_s3_prestage(tmp_path: Path) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    reg = ModelRegistry(ws.models_dir)

    # 1. Nested ZIP archive import (`DF-UDT320/model/*`)
    raw_dir = _write_synthetic_saehd_dir(tmp_path / "raw_320", resolution=320, archi="df-udt", face_type="wf")
    zip_320 = _make_zip_from_dir(raw_dir, tmp_path / "df_udt_wf_320.zip", inner_prefix="DF-UDT320/model")
    imp_zip = reg.import_dfl_pretrained_archive(zip_320, name="DF-UDT WF 320 (DeepfakeVFX)")
    assert imp_zip["key"] == "df_udt_wf_320_deepfakevfx"
    assert imp_zip["archi"] == "df-udt"
    assert imp_zip["resolution"] == 320
    assert imp_zip["face_type"] == "wf"
    assert imp_zip["iterations"] == 540_000

    # 2. Local folder import
    raw_224 = _write_synthetic_saehd_dir(
        tmp_path / "raw_224" / "model",
        prefix="DF-UDT224",
        resolution=224,
        archi="df-udt",
        face_type="wf",
        ae_dims=256,
        e_dims=64,
        d_dims=64,
        iterations=1_000_000,
    )
    imp_dir = reg.import_dfl_pretrained_local_path(raw_224.parent, name="DF-UDT WF 224 1M")
    assert imp_dir["archi"] == "df-udt"
    assert imp_dir["resolution"] == 224
    assert imp_dir["iterations"] == 1_000_000

    # 3. Zip-slip guard
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escaped.npy", b"evil")
    with pytest.raises(ValueError, match="Blocked unsafe zip path"):
        reg.import_dfl_pretrained_archive(evil_zip, name="evil")

    # 4. Empty / non-weight zip rejected cleanly
    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("readme.txt", "no weights here")
    with pytest.raises(ValueError, match="no DeepFaceLab SAEHD weight files|did not contain"):
        reg.import_dfl_pretrained_archive(empty_zip, name="empty")

    # 5. Built-in catalog delete protection
    with pytest.raises(ValueError, match="Cannot delete built-in catalog"):
        reg.delete_custom_dfl_pretrained("dfl_df_256_f")

    # 6. S3 pre-stage syncs custom pretrained directory to `models_cache/dfl_pretrained/<key>/`
    proj = ws.create_project(
        name="S3 Custom PT",
        video_meta=VideoMetadata(
            filename="v.mp4",
            relative_path="source/v.mp4",
            width=128,
            height=128,
            fps=25.0,
            frame_count=10,
            duration_sec=0.4,
            has_audio=False,
        ),
    )
    mem_s3 = _MemoryS3Client()
    syncer = S3WorkspaceSyncer(bucket="test-bucket", prefix="face-pipeline", region="ap-northeast-2", s3_client=mem_s3)
    stats = syncer.prestage_project_for_aws(
        ws,
        proj.project_id,
        include_stage1_chunks=False,
        dfl_pretrained_keys=[imp_zip["key"]],
    )
    assert stats.uploaded >= 3
    uploaded_keys = set(mem_s3.objects.keys())
    assert f"face-pipeline/models_cache/dfl_pretrained/{imp_zip['key']}/DF-UDT320_SAEHD_data.dat" in uploaded_keys
    assert f"face-pipeline/models_cache/dfl_pretrained/{imp_zip['key']}/DF-UDT320_SAEHD_decoder_src.npy" in uploaded_keys

    # 7. Delete custom base succeeds
    assert reg.delete_custom_dfl_pretrained(imp_dir["key"]) is True
    assert reg.delete_custom_dfl_pretrained(imp_dir["key"]) is False


def test_v5_2_fastapi_import_autolock_guard_compatibility_and_delete(tmp_path: Path) -> None:
    app = create_app(workspace_root=tmp_path / "ws")
    client = TestClient(app)
    ws = app.state.pipeline.ws

    # 1. Built-in catalog already exposes direct HF dfl_df_256_f
    r_list = client.get("/api/workspace/dfl-pretrained")
    assert r_list.status_code == 200
    by_key = {m["key"]: m for m in r_list.json()["models"]}
    assert "dfl_df_256_f" in by_key
    assert by_key["dfl_df_256_f"]["archi"] == "df-udt"
    assert by_key["dfl_df_256_f"]["face_type"] == "f"

    # V5.1 Compatibility picks catalog dfl_df_256_f before any custom WF DF-UDT is imported
    best_before, installed_before, _ = _pick_df_pretrained_key(r_list.json()["models"])
    assert best_before == "dfl_df_256_f"
    assert installed_before is False

    # 2. Import via browser .zip upload endpoint
    raw_320 = _write_synthetic_saehd_dir(tmp_path / "src_320", resolution=320, archi="df-udt", face_type="wf")
    zip_320 = _make_zip_from_dir(raw_320, tmp_path / "upload_320.zip", inner_prefix="model")
    r_up = client.post(
        "/api/workspace/dfl-pretrained/import-upload",
        data={"name": "DF-UDT WF 320"},
        files={"file": ("upload_320.zip", io.BytesIO(zip_320.read_bytes()), "application/zip")},
    )
    assert r_up.status_code == 201, r_up.text
    up_model = r_up.json()["model"]
    assert up_model["key"] == "df_udt_wf_320"
    assert up_model["archi"] == "df-udt"
    assert up_model["resolution"] == 320
    assert up_model["face_type"] == "wf"
    assert up_model["iterations"] == 540_000

    # V5.1 Compatibility now prioritizes installed WF DF-UDT over catalog Full-Face dfl_df_256_f!
    best_after, installed_after, best_ft = _pick_df_pretrained_key(r_up.json()["models"])
    assert best_after == "df_udt_wf_320"
    assert installed_after is True
    assert best_ft == "wf"

    # 3. Import via local folder path endpoint
    raw_224 = _write_synthetic_saehd_dir(
        tmp_path / "local_224",
        prefix="DF224",
        resolution=224,
        archi="df-udt",
        face_type="wf",
        iterations=1_000_000,
    )
    r_path = client.post(
        "/api/workspace/dfl-pretrained/import-path",
        json={"source_path": str(raw_224), "name": "DF-UDT WF 224 Local"},
    )
    assert r_path.status_code == 201, r_path.text
    assert r_path.json()["model"]["resolution"] == 224

    # 4. Create project + source dataset and test training run structural auto-lock & mismatch guard
    proj = ws.create_project(
        name="AutoLock Test",
        video_meta=VideoMetadata(
            filename="v.mp4",
            relative_path="source/v.mp4",
            width=128,
            height=128,
            fps=25.0,
            frame_count=10,
            duration_sec=0.4,
            has_audio=False,
        ),
    )
    ws.save_source_dataset(proj.project_id, SourceDiversityReport(dataset_id="src_1", name="Ref"))

    # Selecting imported custom df_udt_wf_320 auto-locks resolution=320, archi="df-udt", face_type="wf"
    r_run_custom = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": "src_1",
            "preset": "dfl_wf_256_rtm",
            "pretrained_model": "df_udt_wf_320",
            "target": "aws",
            "auto_run_local": False,
        },
    )
    assert r_run_custom.status_code == 201, r_run_custom.text
    cfg_custom = r_run_custom.json()["run"]["config"]
    assert cfg_custom["resolution"] == 320
    assert cfg_custom["archi"] == "df-udt"
    assert cfg_custom["face_type"] == "wf"
    assert cfg_custom["batch_size"] == 8

    # Selecting catalog dfl_df_256_f auto-locks resolution=256, archi="df-udt", face_type="f"
    r_run_f = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": "src_1",
            "preset": "dfl_wf_256_rtm",
            "pretrained_model": "dfl_df_256_f",
            "target": "aws",
            "auto_run_local": False,
        },
    )
    assert r_run_f.status_code == 201, r_run_f.text
    cfg_f = r_run_f.json()["run"]["config"]
    assert cfg_f["resolution"] == 256
    assert cfg_f["archi"] == "df-udt"
    assert cfg_f["face_type"] == "f"

    # Forcing archi="liae-udt" against custom DF-UDT pretrained base is rejected with HTTP 400
    r_mismatch = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": "src_1",
            "preset": "dfl_wf_256_rtm",
            "pretrained_model": "df_udt_wf_320",
            "archi": "liae-udt",
            "target": "aws",
            "auto_run_local": False,
        },
    )
    assert r_mismatch.status_code == 400
    assert "cannot load df pretrained" in r_mismatch.json()["detail"].lower()

    # 5. Built-in delete returns HTTP 400; custom delete returns HTTP 200
    r_del_builtin = client.delete("/api/workspace/dfl-pretrained/dfl_df_256_f")
    assert r_del_builtin.status_code == 400

    r_del_custom = client.delete("/api/workspace/dfl-pretrained/df_udt_wf_320")
    assert r_del_custom.status_code == 200
    assert r_del_custom.json()["deleted"] is True
    assert not any(m["key"] == "df_udt_wf_320" for m in r_del_custom.json()["models"])


def test_dfl_headless_driver_save_preview_uses_get_previews_and_stitches_320px_pred(tmp_path: Path) -> None:
    """Upstream DFL SAEHDModel exposes `get_previews()` (not `get_preview_images()`) and splits >256px previews."""
    from face_pipeline.dfl.dfl_headless_driver import _save_preview_png

    class _StubSAEHD320:
        def __init__(self) -> None:
            self.sample_for_preview: Any = None
            self.last_sample: Any = None
            self.updated_calls = 0

        def update_sample_for_preview(self, choose_preview_history: bool = False, force_new: bool = False) -> None:
            assert choose_preview_history is False
            self.updated_calls += 1
            self.sample_for_preview = "batch"
            self.last_sample = "batch"

        def get_previews(self) -> list[tuple[str, np.ndarray]]:
            assert self.last_sample is not None
            src_src = np.full((64, 64, 3), 0.25, dtype=np.float32)
            dst_dst = np.full((64, 64, 3), 0.50, dtype=np.float32)
            pred = np.full((64, 64, 3), 0.75, dtype=np.float32)
            return [
                ("SAEHD src-src", src_src),
                ("SAEHD dst-dst", dst_dst),
                ("SAEHD pred", pred),
            ]

    stub = _StubSAEHD320()
    assert not hasattr(stub, "get_preview_images")
    out_png = tmp_path / "step_000500.png"
    ok = _save_preview_png(stub, out_png, step=500, target_steps=65000, stage="B", loss_val=0.9123)
    assert ok is True
    assert stub.updated_calls == 1
    assert out_png.is_file() and out_png.stat().st_size > 200
    decoded = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
    assert decoded is not None
    # Header (28px) + 64px height; src-src (64px) + 4px divider + pred (64px) = 132px width
    assert decoded.shape == (92, 132, 3)
    # Right panel ("SAEHD pred") should be brighter than left panel ("SAEHD src-src")
    assert float(decoded[40:, 72:].mean()) > float(decoded[40:, :60].mean()) + 80.0


def test_dfl_headless_driver_zero_step_dfm_export_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When all target steps are already trained (`stage_segments=[]`) and `model.dfm` is missing, export `.dfm` only."""
    import inspect

    from face_pipeline.dfl import dfl_headless_driver as drv

    sig = inspect.signature(drv._export_dfm_in_clean_subprocess)
    assert sig.parameters["timeout_sec"].default >= 900

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "DF-UDT-320_SAEHD_data.dat").write_bytes(b"ckpt")
    dfm_out = tmp_path / "model.dfm"

    called: list[dict[str, Any]] = []

    def _fake_export(cfg: dict[str, Any], *, timeout_sec: int = 900) -> bool:
        called.append(cfg)
        dfm_out.write_bytes(b"ONNX_DFM")
        return True

    monkeypatch.setattr(drv, "_export_dfm_in_clean_subprocess", _fake_export)
    drv.run_driver(
        {
            "model_dir": str(model_dir),
            "dfm_output_path": str(dfm_out),
            "stage_segments": [],
        }
    )
    assert len(called) == 1
    assert dfm_out.read_bytes() == b"ONNX_DFM"


