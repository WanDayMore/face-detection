"""V4.4 Shared Model Library, Cross-Project `.dfm` Reuse & Fast SAEHD Fine-Tuning tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.dfl.exporter import unpack_src_aligned_from_tar
from face_pipeline.dfl.presets import apply_finetune_preset
from face_pipeline.dfl.runner import (
    DFLTrainerRunner,
    _stage_window_for_step,
    compute_stage_segments,
    pack_aligned_cache_tar,
)
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.storage.schemas import (
    FrameDetection,
    FrameRecord,
    TrainingConfig,
    TrainingRunMeta,
    VideoMetadata,
)
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_json
from server.app import create_app


def _make_dummy_mp4(path: Path, n_frames: int = 8, w: int = 128, h: int = 128) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            img = np.full((h, w, 3), (40 + i * 10, 90, 160), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _seed_project_with_stage1(ws: WorkspaceManager, name: str) -> str:
    video_tmp = ws.root / f"_{name}_src.mp4"
    _make_dummy_mp4(video_tmp)
    meta = VideoMetadata(
        filename=video_tmp.name,
        relative_path=f"source/{video_tmp.name}",
        width=128,
        height=128,
        fps=24.0,
        frame_count=8,
        duration_sec=8 / 24.0,
        has_audio=False,
    )
    proj = ws.create_project(name=name, video_meta=meta)
    dest_vid = ws.source_dir(proj.project_id) / video_tmp.name
    dest_vid.parent.mkdir(parents=True, exist_ok=True)
    dest_vid.write_bytes(video_tmp.read_bytes())
    video_tmp.unlink(missing_ok=True)

    # Write minimal Stage 1 chunk with Track #1 across all frames
    chunk_path = ws.stage1_chunks_dir(proj.project_id) / "chunk_0000.jsonl"
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for fidx in range(8):
        rec = FrameRecord(
            frame_idx=fidx,
            pts_sec=fidx / 24.0,
            is_scene_cut=False,
            faces=[
                FrameDetection(
                    track_id=1,
                    bbox=[24.0, 24.0, 104.0, 104.0],
                    det_score=0.95,
                    kps=[[44.0, 48.0], [84.0, 48.0], [64.0, 64.0], [48.0, 82.0], [80.0, 82.0]],
                    reid_sim=0.98,
                    has_embedding=True,
                )
            ],
        )
        lines.append(rec.model_dump_json())
    chunk_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return proj.project_id


def _seed_trained_base_run(ws: WorkspaceManager, project_id: str, run_id: str = "run_base01") -> TrainingRunMeta:
    cfg = TrainingConfig(
        preset="dfl_wf_256_rtm",
        resolution=256,
        archi="liae-udt",
        face_type="wf",
        total_steps=50_000,
    )
    run_dir = ws.training_run_dir(project_id, run_id)
    dfl_ws = run_dir / "dfl_workspace"
    model_dir = dfl_ws / "model"
    src_aln = dfl_ws / "data_src" / "aligned"
    dst_aln = dfl_ws / "data_dst" / "aligned"
    prev_dir = run_dir / "previews"
    for d in (model_dir, src_aln, dst_aln, prev_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Base SAEHD checkpoint + old checkpoint_saved.json (step 26800) + exported model.dfm
    (model_dir / "256_SAEHD_data.dat").write_bytes(b"FAKE_SAEHD_DATA_WEIGHTS")
    (model_dir / "256_SAEHD_encoder.npy").write_bytes(b"FAKE_ENCODER_NPY")
    atomic_write_json(model_dir / "checkpoint_saved.json", {"step": 26800, "stage": "B"})
    (run_dir / "model.dfm").write_bytes(b"FAKE_DFM_ONNX_BYTES")

    img = np.full((64, 64, 3), (80, 140, 200), dtype=np.uint8)
    cv2.imwrite(str(src_aln / "src_00001.jpg"), img)
    cv2.imwrite(str(dst_aln / "old_dst_00001.jpg"), img)
    cv2.imwrite(str(prev_dir / "step_026800.png"), img)
    atomic_write_json(dfl_ws / "export_manifest.json", {"project_id": project_id, "run_id": run_id})
    pack_aligned_cache_tar(dfl_ws, dfl_ws / "aligned_cache.tar")

    meta = TrainingRunMeta(
        run_id=run_id,
        project_id=project_id,
        track_id=1,
        source_dataset_id="ds_orig",
        status="completed",
        current_step=26800,
        target_steps=50_000,
        current_stage="B",
        config=cfg,
        latest_preview_rel_path=f"training_runs/{run_id}/previews/step_026800.png",
        preview_rel_paths=[f"training_runs/{run_id}/previews/step_026800.png"],
        dfm_rel_path=f"training_runs/{run_id}/model.dfm",
    )
    ws.save_training_run(meta)
    return meta


def test_shared_model_library_crud_and_cross_project_discovery(tmp_path: Path):
    app = create_app(workspace_root=tmp_path)
    ws = app.state.pipeline.ws
    proj_a = _seed_project_with_stage1(ws, "Video Alpha")
    _seed_trained_base_run(ws, proj_a, "run_alpha")

    client = TestClient(app)

    # 1. Auto-discover Project A's trained run
    res = client.get("/api/model-library")
    assert res.status_code == 200
    models = res.json()["models"]
    assert len(models) == 1
    assert models[0]["model_id"] == f"run:{proj_a}:run_alpha"
    assert models[0]["has_dfm"] is True
    assert models[0]["can_finetune"] is True
    assert models[0]["has_inherited_src_aligned"] is True

    # 2. Save Project A's run to Shared Model Library
    save_res = client.post(
        "/api/model-library/save-from-run",
        json={"project_id": proj_a, "run_id": "run_alpha", "name": "Hero Subject 256"},
    )
    assert save_res.status_code == 201
    saved = save_res.json()
    assert saved["source_kind"] == "library_saved"
    assert saved["has_dfm"] is True
    assert saved["can_finetune"] is True
    assert saved["dfm_workspace_rel_path"].startswith("models_cache/dfm_library/lib_")
    assert (ws.root / saved["dfm_workspace_rel_path"]).is_file()

    # Preview endpoint serves PNG
    prev_res = client.get(f"/api/model-library/{saved['model_id']}/preview")
    assert prev_res.status_code == 200
    assert prev_res.headers["content-type"] == "image/png"

    # 3. Upload an external `.dfm` file (inference-only)
    up_res = client.post(
        "/api/model-library/upload-dfm",
        data={"name": "External Celebrity", "notes": "From DeepFaceLive"},
        files={"file": ("celeb.dfm", b"FAKE_EXTERNAL_DFM", "application/octet-stream")},
    )
    assert up_res.status_code == 201
    uploaded = up_res.json()
    assert uploaded["source_kind"] == "library_uploaded"
    assert uploaded["has_dfm"] is True
    assert uploaded["can_finetune"] is False

    # Reject non-.dfm uploads
    bad_up = client.post(
        "/api/model-library/upload-dfm",
        data={"name": "Not DFM"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_up.status_code == 400

    # 4. Cannot delete auto-discovered project run via library endpoint; can delete saved library entry
    assert client.delete(f"/api/model-library/run:{proj_a}:run_alpha").status_code == 400
    assert client.delete(f"/api/model-library/{saved['model_id']}").status_code == 200
    # Project A's original run files remain intact
    assert (ws.training_run_dir(proj_a, "run_alpha") / "model.dfm").is_file()


def test_stage2_resolves_cross_project_and_library_dfm(tmp_path: Path):
    ws = WorkspaceManager(tmp_path)
    proj_a = _seed_project_with_stage1(ws, "Proj A")
    proj_b = _seed_project_with_stage1(ws, "Proj B")
    _seed_trained_base_run(ws, proj_a, "run_a")

    lib_dfm = ws.dfm_library_dir / "lib_test" / "model.dfm"
    lib_dfm.parent.mkdir(parents=True, exist_ok=True)
    lib_dfm.write_bytes(b"LIB_DFM")

    runner = Stage2Runner(ws, device="cpu")

    # Cross-project `.dfm` resolved cleanly from Project B
    cross_rel = f"projects/{proj_a}/training_runs/run_a/model.dfm"
    resolved_cross = runner._resolve_model_path(proj_b, cross_rel)
    assert resolved_cross is not None and resolved_cross.is_file()
    assert resolved_cross == (ws.training_run_dir(proj_a, "run_a") / "model.dfm").resolve()

    # Shared Library `.dfm` resolved cleanly from Project B
    lib_rel = "models_cache/dfm_library/lib_test/model.dfm"
    resolved_lib = runner._resolve_model_path(proj_b, lib_rel)
    assert resolved_lib is not None and resolved_lib.is_file()
    assert resolved_lib == lib_dfm.resolve()

    # Path traversal blocked (never resolves outside workspace root)
    outside = tmp_path.parent / "secret_escape.dfm"
    traversal = runner._resolve_model_path(proj_b, f"../../{outside.name}")
    assert traversal is None or not traversal.is_file()


def test_finetune_presets_and_stage_schedule():
    cfg_same = apply_finetune_preset(TrainingConfig(), "same_target_new_scene")
    assert cfg_same.total_steps == 8_000
    assert cfg_same.stage_a_frac == 0.0
    segs_same = compute_stage_segments(0, cfg_same.total_steps, cfg_same)
    assert [s["stage"] for s in segs_same] == ["B", "C"]
    assert segs_same[0]["start_step"] == 0 and segs_same[0]["end_step"] == 5_000
    assert segs_same[1]["start_step"] == 5_000 and segs_same[1]["end_step"] == 8_000
    assert _stage_window_for_step(1, 8_000, cfg_same) == ("B", 0, 5_000)

    cfg_new = apply_finetune_preset(TrainingConfig(), "new_target_person")
    assert cfg_new.total_steps == 15_000
    segs_new = compute_stage_segments(0, cfg_new.total_steps, cfg_new)
    assert [s["stage"] for s in segs_new] == ["A", "B", "C"]


def test_unpack_src_aligned_and_fast_finetune_warm_start(tmp_path: Path):
    ws = WorkspaceManager(tmp_path)
    proj_a = _seed_project_with_stage1(ws, "Proj A")
    proj_b = _seed_project_with_stage1(ws, "Proj B")
    _seed_trained_base_run(ws, proj_a, "run_a")

    # 1. Verify unpack_src_aligned_from_tar ONLY extracts data_src/aligned (zero old data_dst leakage!)
    tar_path = ws.training_run_dir(proj_a, "run_a") / "dfl_workspace" / "aligned_cache.tar"
    isolated_ws = tmp_path / "isolated_check"
    n_extracted = unpack_src_aligned_from_tar(tar_path, isolated_ws)
    assert n_extracted == 1
    assert (isolated_ws / "data_src" / "aligned" / "src_00001.jpg").is_file()
    assert not (isolated_ws / "data_dst" / "aligned" / "old_dst_00001.jpg").exists()
    assert not (isolated_ws / "export_manifest.json").exists()

    # 2. Verify DFLTrainerRunner warm-starts Project B non-destructively, strips checkpoint_saved.json,
    #    skips data_src extract, and runs starting from step 0 in Stage B!
    fake_dfl_repo = tmp_path / "FakeDFL"
    fake_dfl_repo.mkdir()
    (fake_dfl_repo / "main.py").write_text("print('noop')\n", encoding="utf-8")

    # Stub headless driver that records received driver_config.json and emits metrics + model.dfm
    stub_driver = tmp_path / "stub_driver.py"
    stub_driver.write_text(
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser(); p.add_argument('--config', required=True)\n"
        "cfg = json.loads(pathlib.Path(p.parse_args().config).read_text())\n"
        "model_dir = pathlib.Path(cfg['model_dir'])\n"
        "assert (model_dir / '256_SAEHD_data.dat').is_file()\n"
        "assert not (model_dir / 'checkpoint_saved.json').exists(), 'Old checkpoint_saved.json leaked!'\n"
        "assert cfg['start_step'] == 0\n"
        "assert cfg['stage_segments'][0]['stage'] == 'B'\n"
        "pathlib.Path(cfg['metrics_path']).write_text(json.dumps({'step': cfg['target_steps'], 'stage': 'C', 'total_loss': 0.12}) + '\\n')\n"
        "pathlib.Path(cfg['dfm_output_path']).write_bytes(b'NEW_FINETUNED_DFM')\n",
        encoding="utf-8",
    )

    extract_cmds: list[list[str]] = []

    def _stub_extract_runner(cmd: list[str], _cwd: Path | None) -> None:
        extract_cmds.append(cmd)
        out_idx = cmd.index("--output-dir") + 1
        out_d = Path(cmd[out_idx])
        out_d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_d / "dst_000000.jpg"), np.full((32, 32, 3), 120, dtype=np.uint8))

    ft_cfg = apply_finetune_preset(
        TrainingConfig(
            base_run_project_id=proj_a,
            base_run_id="run_a",
            inherit_base_src_aligned=True,
        ),
        "same_target_new_scene",
    )
    trainer = DFLTrainerRunner(
        ws,
        device="cpu",
        dfl_python=Path(sys.executable),
        dfl_repo=fake_dfl_repo,
        driver_script=stub_driver,
        extract_command_runner=_stub_extract_runner,
    )
    meta = trainer.train(
        project_id=proj_b,
        run_id="run_ft_b",
        source_dataset_id=None,
        track_id=1,
        config=ft_cfg,
        run_dfl_extract=True,
        auto_download_pretrained=False,
    )

    assert meta.status == "completed"
    assert meta.current_step == 8_000
    assert meta.dfm_rel_path == "training_runs/run_ft_b/model.dfm"
    assert (ws.training_run_dir(proj_b, "run_ft_b") / "model.dfm").read_bytes() == b"NEW_FINETUNED_DFM"
    # Verify ONLY data_dst extract ran (data_src extract skipped because inherited!)
    assert len(extract_cmds) == 1
    assert "data_dst" in extract_cmds[0][extract_cmds[0].index("--input-dir") + 1]
    # Verify Project A's original checkpoint_saved.json was NOT modified!
    orig_ckpt = json.loads(
        (ws.training_run_dir(proj_a, "run_a") / "dfl_workspace" / "model" / "checkpoint_saved.json").read_text()
    )
    assert orig_ckpt["step"] == 26800


def test_api_create_finetune_run_without_source_dataset_locks_architecture(tmp_path: Path):
    app = create_app(workspace_root=tmp_path)
    ws = app.state.pipeline.ws
    proj_a = _seed_project_with_stage1(ws, "Proj A")
    proj_b = _seed_project_with_stage1(ws, "Proj B")
    _seed_trained_base_run(ws, proj_a, "run_a")

    client = TestClient(app)

    # Reject missing source_dataset_id when NOT inheriting base data_src
    bad = client.post(
        f"/api/projects/{proj_b}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": None,
            "base_run_project_id": proj_a,
            "base_run_id": "run_a",
            "inherit_base_src_aligned": False,
            "target": "local",
            "auto_run_local": False,
        },
    )
    assert bad.status_code == 400

    # Succeed with source_dataset_id=None when inheriting base data_src; lock resolution/archi to base run
    ok = client.post(
        f"/api/projects/{proj_b}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": None,
            "archi": "df-ud",  # Should be ignored/locked to base run's liae-udt
            "base_run_project_id": proj_a,
            "base_run_id": "run_a",
            "inherit_base_src_aligned": True,
            "finetune_mode": "same_target_new_scene",
            "target": "local",
            "auto_run_local": False,
        },
    )
    assert ok.status_code == 201
    run = ok.json()["run"]
    assert run["target_steps"] == 8_000
    assert run["current_stage"] == "B"
    assert run["config"]["resolution"] == 256
    assert run["config"]["archi"] == "liae-udt"
    assert run["config"]["face_type"] == "wf"
    assert run["base_run_project_id"] == proj_a
    assert run["base_run_id"] == "run_a"
