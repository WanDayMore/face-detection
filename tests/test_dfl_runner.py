"""Phase 13 tests: Real DeepFaceLab presets, workspace exporter, headless driver AST & DFLTrainerRunner."""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_pipeline.config import Stage1Config
from face_pipeline.dfl import (
    DFL_PRESETS,
    DFLTrainerRunner,
    build_dfl_training_config,
    build_saehd_stage_options,
    dfl_stage_for_step,
    discover_dfl_runtime,
    prepare_dfl_workspace,
)
from face_pipeline.dfl.exporter import _default_command_runner, build_dfl_subprocess_env
from face_pipeline.dfl.runner import compute_stage_segments
from face_pipeline.models import ModelRegistry
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.storage import (
    TrackEditFile,
    TrackEditOp,
    TrainingConfig,
    TrimWindow,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from tests.test_stage1_pipeline import _StubDetector


def test_dfl_presets_stage_scheduler_and_saehd_options():
    assert set(DFL_PRESETS.keys()) == {
        "dfl_wf_224_fast",
        "dfl_wf_256_rtm",
        "dfl_wf_320_cinema",
        "dfl_df_256_f",
    }
    cfg = build_dfl_training_config("dfl_wf_256_rtm", total_steps=1000)
    assert cfg.resolution == 256
    assert cfg.archi == "liae-udt"
    assert cfg.face_type == "wf"

    assert dfl_stage_for_step(0, 1000, cfg) == "A"
    assert dfl_stage_for_step(349, 1000, cfg) == "A"
    assert dfl_stage_for_step(350, 1000, cfg) == "B"
    assert dfl_stage_for_step(799, 1000, cfg) == "B"
    assert dfl_stage_for_step(800, 1000, cfg) == "C"

    opt_a = build_saehd_stage_options(cfg, "A")
    opt_b = build_saehd_stage_options(cfg, "B")
    opt_c = build_saehd_stage_options(cfg, "C")
    assert opt_a["random_warp"] is True and opt_a["gan_power"] == 0.0 and opt_a["true_face_power"] == 0.0
    assert opt_a["eyes_mouth_prio"] is True and opt_a["uniform_yaw"] is True
    # LIAE architectures do not use D_train (`true_face_power` must stay 0.0); DF architectures enable it
    assert opt_b["random_warp"] is False and opt_b["true_face_power"] == 0.0 and opt_b["gan_power"] > 0
    df_opt_b = build_saehd_stage_options(cfg.model_copy(update={"archi": "df-udt"}), "B")
    assert df_opt_b["true_face_power"] > 0
    assert opt_b["ct_mode"] == "lct"
    assert opt_c["random_warp"] is False and opt_c["random_hsv_power"] == 0.0 and opt_c["lr_dropout"] == "y"

    segs = compute_stage_segments(0, 1000, cfg)
    assert [(s["stage"], s["start_step"], s["end_step"]) for s in segs] == [
        ("A", 0, 350),
        ("B", 350, 800),
        ("C", 800, 1000),
    ]

    ext_cfg = cfg.model_copy(update={"extend_steps": 500, "force_stage": "C"})
    ext_segs = compute_stage_segments(1000, 1500, ext_cfg)
    assert len(ext_segs) == 1 and ext_segs[0]["stage"] == "C"
    assert ext_segs[0]["start_step"] == 1000 and ext_segs[0]["end_step"] == 1500


def test_headless_driver_ast_and_runtime_discovery(tmp_path: Path, monkeypatch):
    driver_path = Path(__file__).resolve().parent.parent / "face_pipeline" / "dfl" / "dfl_headless_driver.py"
    src = driver_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(driver_path))
    # Headless driver MUST remain standalone with zero `face_pipeline` imports
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("face_pipeline")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("face_pipeline")

    fake_py = tmp_path / "dfl_python"
    fake_py.write_text("", encoding="utf-8")
    fake_repo = tmp_path / "DeepFaceLab"
    fake_repo.mkdir()
    (fake_repo / "main.py").write_text("# stub", encoding="utf-8")

    monkeypatch.setenv("FACE_PIPELINE_DFL_PYTHON", str(fake_py))
    monkeypatch.setenv("FACE_PIPELINE_DFL_REPO", str(fake_repo))
    py_found, repo_found = discover_dfl_runtime()
    assert py_found == fake_py
    assert repo_found == fake_repo


def _write_mock_dfl_driver(path: Path) -> Path:
    """Create a fast standalone Python script mimicking `dfl_headless_driver.py` for offline integration testing."""
    code = """
import argparse, json
from pathlib import Path
import cv2, numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
cfg = json.loads(Path(parser.parse_args().config).read_text(encoding="utf-8"))

model_dir = Path(cfg["model_dir"])
model_dir.mkdir(parents=True, exist_ok=True)
pretrain = cfg.get("pretrained_model_dir")
if pretrain and not any(model_dir.glob("*_data.dat")):
    for p in Path(pretrain).glob("*"):
        if p.is_file():
            (model_dir / p.name).write_bytes(p.read_bytes())
if not any(model_dir.glob("*_data.dat")):
    (model_dir / "SAEHD_data.dat").write_bytes(b"saehd-ckpt")

metrics_path = Path(cfg["metrics_path"])
previews_dir = Path(cfg["previews_dir"])
previews_dir.mkdir(parents=True, exist_ok=True)
dfm_out = Path(cfg["dfm_output_path"])

for seg in cfg["stage_segments"]:
    step = int(seg["end_step"])
    stage = str(seg["stage"])
    rec = {"step": step, "stage": stage, "total_loss": round(1.0 / max(1, step), 5), "src_loss": 0.2, "dst_loss": 0.2}
    with open(metrics_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\\n")
    grid = np.full((128, 512, 3), (60, 120, 180), dtype=np.uint8)
    cv2.imwrite(str(previews_dir / f"step_{step:06d}.png"), grid)

dfm_out.write_bytes(b"SYNTHETIC_DFM_ONNX_PAYLOAD")
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")
    return path


def test_prepare_dfl_workspace_and_runner_train_plus_extend_retrain(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws = WorkspaceManager(tmp_path / "ws_dfl")
    meta = probe_video(synthetic_video, relative_path="source/target.mp4")
    proj = ws.create_project("DFLIntegration", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "target.mp4")

    # Stage 1 tracking + ignore Track 2 non-destructively
    Stage1Runner(ws, device="cpu", detector=_StubDetector()).run(
        proj.project_id,
        config=Stage1Config(chunk_frames=30, render_annotated_qa=False),
    )
    ws.save_edits(
        proj.project_id,
        TrackEditFile(operations=[TrackEditOp(id="e1", op="ignore", track_id=2, ignored=True)]),
    )

    # Multi-video source dataset: 2 photos + 2 reference training videos
    src_ds_dir = ws.source_dataset_dir(proj.project_id, "src_multi_dfl")
    src_ds_dir.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        img = np.full((240, 240, 3), 110 + i * 30, dtype=np.uint8)
        cv2.imwrite(str(src_ds_dir / f"headshot_{i}.jpg"), img)
    shutil.copy2(synthetic_video, src_ds_dir / "ref_clip_a.mp4")
    shutil.copy2(synthetic_video, src_ds_dir / "ref_clip_b.mp4")

    # Pre-seed a cached pretrained DFL WF base model + stubbed DFL repo with XSeg dir
    reg = ModelRegistry(ws.models_dir)
    pretrain_dir = reg.dfl_pretrained_path("dfl_wf_256_rtm")
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    (pretrain_dir / "SAEHD_data.dat").write_bytes(b"pretrained-wf-256")
    (pretrain_dir / "SAEHD_encoder.npy").write_bytes(b"pretrained-enc")

    fake_repo = tmp_path / "DeepFaceLab"
    (fake_repo / "modelhub" / "XSeg").mkdir(parents=True)
    (fake_repo / "main.py").write_text("# stub DFL main", encoding="utf-8")

    # 1. Test prepare_dfl_workspace directly with stubbed command_runner
    recorded_cmds: list[list[str]] = []

    def _stub_cmd_runner(cmd: list[str], cwd: Path | None = None) -> None:
        _ = cwd
        recorded_cmds.append(cmd)
        if "extract" in cmd and "--output-dir" in cmd:
            out_d = Path(cmd[cmd.index("--output-dir") + 1])
            out_d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_d / "00000_0.jpg"), np.full((64, 64, 3), 120, dtype=np.uint8))

    trim = TrimWindow(start_sec=0.5, end_sec=2.0)  # frames 10..40 -> 30 target frames
    exp = prepare_dfl_workspace(
        ws,
        proj.project_id,
        "run_exp_smoke",
        "src_multi_dfl",
        track_id=1,
        trim_window=trim,
        face_type="wf",
        use_xseg=True,
        use_gpu=True,
        dfl_python=Path(sys.executable),
        dfl_repo=fake_repo,
        run_dfl_extract=True,
        command_runner=_stub_cmd_runner,
    )
    assert exp["src_photo_count"] == 2
    assert exp["src_video_count"] == 2
    assert exp["src_raw_count"] > 100  # 2 photos + frames from BOTH videos
    assert exp["dst_raw_count"] == 30
    assert len(recorded_cmds) == 4  # 2x extract + 2x xseg apply
    assert any("whole_face" in cmd and "--force-gpu-idxs" in cmd for cmd in recorded_cmds)
    assert any("xseg" in cmd for cmd in recorded_cmds)

    # 2. Full DFLTrainerRunner initial train (0 -> 1000) + Extend/Retrain batch (1000 -> 1500, Stage C)
    mock_driver = _write_mock_dfl_driver(tmp_path / "mock_dfl_driver.py")
    extract_calls = {"count": 0}

    def _counting_extractor(cmd: list[str], cwd: Path | None = None) -> None:
        _ = cwd
        extract_calls["count"] += 1
        if "extract" in cmd and "--output-dir" in cmd:
            out_d = Path(cmd[cmd.index("--output-dir") + 1])
            out_d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_d / "00000_0.jpg"), np.full((64, 64, 3), 120, dtype=np.uint8))

    runner = DFLTrainerRunner(
        ws,
        device="cpu",
        dfl_python=Path(sys.executable),
        dfl_repo=fake_repo,
        driver_script=mock_driver,
        extract_command_runner=_counting_extractor,
    )

    cfg1 = TrainingConfig(
        preset="dfl_wf_256_rtm",
        pretrained_model="dfl_wf_256_rtm",
        total_steps=1000,
        preview_interval=500,
        checkpoint_interval=500,
    )
    meta1 = runner.train(
        proj.project_id,
        "run_dfl_01",
        source_dataset_id="src_multi_dfl",
        track_id=1,
        config=cfg1,
        trim_window=trim,
        auto_download_pretrained=False,
        poll_interval_sec=0.05,
    )
    assert meta1.status == "completed"
    assert meta1.current_step == 1000
    assert meta1.current_stage == "C"
    assert meta1.checkpoint_rel_path == "training_runs/run_dfl_01/dfl_workspace/model"
    assert meta1.dfm_rel_path == "training_runs/run_dfl_01/model.dfm"
    assert len(meta1.preview_rel_paths) == 3  # Stages A(350), B(800), C(1000)
    assert extract_calls["count"] == 4
    # Pretrained WF encoder weights were seeded into model dir
    assert (ws.training_run_dir(proj.project_id, "run_dfl_01") / "dfl_workspace" / "model" / "SAEHD_encoder.npy").is_file()

    # Extend / Retrain batch (+500 steps, Stage C): must skip re-extraction and advance 1000 -> 1500
    cfg2 = cfg1.model_copy(update={"extend_steps": 500, "force_stage": "C"})
    meta2 = runner.train(
        proj.project_id,
        "run_dfl_01",
        source_dataset_id="src_multi_dfl",
        track_id=1,
        config=cfg2,
        trim_window=trim,
        auto_download_pretrained=False,
        poll_interval_sec=0.05,
    )
    assert meta2.status == "completed"
    assert meta2.current_step == 1500
    assert meta2.target_steps == 1500
    assert meta2.current_stage == "C"
    assert len(meta2.preview_rel_paths) == 4
    assert extract_calls["count"] == 4  # Workspace extraction was NOT re-run on extend!
    assert ws.resolve_project_path(proj.project_id, str(meta2.dfm_rel_path)).is_file()


def test_dfl_sitecustomize_shims_headless_input_and_error_capture(tmp_path: Path):
    env = build_dfl_subprocess_env(tmp_path)
    check_script = (
        "import collections, inspect, numpy as np\n"
        "assert np.int is int and np.float is float and hasattr(np, 'bool') and np.object is object\n"
        "assert hasattr(collections, 'Iterable') and hasattr(inspect, 'getargspec')\n"
        "ans = input('Which GPU indexes to choose? : ')\n"
        "assert ans == ''\n"
        "print('SHIMS_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", check_script],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SHIMS_OK" in res.stdout

    # Verify _default_command_runner captures and surfaces real DFL stderr/stdout on failure
    with pytest.raises(RuntimeError, match="Simulated DFL S3FD traceback"):
        _default_command_runner(
            [sys.executable, "-c", "raise ValueError('Simulated DFL S3FD traceback')"],
            cwd=tmp_path,
        )


class _DummyInteract:
    """Top-level dummy replicating DeepFaceLab's `InteractUnix` singleton for ForkingPickler testing."""

    def input_skip_pending(self) -> None:
        raise RuntimeError("Should have been replaced by headless no-op")


def test_dfl_driver_interact_pickling_model_prefix_and_structural_option_preservation(tmp_path: Path):
    import io
    import pickle
    from multiprocessing.reduction import ForkingPickler

    from face_pipeline.dfl.dfl_headless_driver import (
        _patch_interact_object,
        _patch_saehd_options_dat,
        _resolve_or_normalize_model_name,
    )

    # 1. Patched interact singleton MUST be picklable by multiprocessing ForkingPickler (spawn start method)
    dummy_io = _DummyInteract()
    _patch_interact_object(
        dummy_io,
        {"resolution": 256, "face_type": "wf", "archi": "liae-udt", "batch_size": 16, "eyes_mouth_prio": True},
    )
    dummy_io.input_skip_pending()  # Must be a clean no-op
    assert dummy_io.input_int("Resolution ( 64-640 ) : ", 128) == 256  # type: ignore[attr-defined]
    assert dummy_io.input_str("Face type ( h/mf/f/wf/head ) : ", "f") == "wf"  # type: ignore[attr-defined]

    buf = io.BytesIO()
    ForkingPickler(buf).dump(dummy_io)
    restored = pickle.loads(buf.getvalue())
    assert isinstance(restored, _DummyInteract)

    # 2. Pretrained model prefix resolution (`<prefix>_SAEHD_data.dat` & bare `SAEHD_data.dat`)
    m_prefixed = tmp_path / "m_prefixed"
    m_prefixed.mkdir()
    (m_prefixed / "RTM_WF_256_SAEHD_data.dat").write_bytes(b"x")
    assert _resolve_or_normalize_model_name(m_prefixed) == "RTM_WF_256"

    m_bare = tmp_path / "m_bare"
    m_bare.mkdir()
    (m_bare / "SAEHD_data.dat").write_bytes(b"x")
    (m_bare / "SAEHD_encoder.npy").write_bytes(b"y")
    assert _resolve_or_normalize_model_name(m_bare) == "new"
    assert (m_bare / "new_SAEHD_data.dat").is_file()
    assert (m_bare / "new_SAEHD_encoder.npy").is_file()

    # 3. _patch_saehd_options_dat preserves baked-in structural weight-shape keys while updating curriculum options
    m_opts = tmp_path / "m_opts"
    m_opts.mkdir()
    dat_file = m_opts / "RTM_WF_256_SAEHD_data.dat"
    with open(dat_file, "wb") as fh:
        pickle.dump(
            {
                "iter": 12_500_000,
                "options": {
                    "resolution": 256,
                    "archi": "liae-udt",
                    "face_type": "wf",
                    "ae_dims": 384,
                    "e_dims": 96,
                    "d_dims": 96,
                    "d_mask_dims": 32,
                    "pretrain": True,
                    "batch_size": 4,
                    "random_warp": False,
                },
            },
            fh,
        )
    _patch_saehd_options_dat(
        m_opts,
        {
            "resolution": 224,  # Must NOT overwrite existing 256 weight shape!
            "archi": "liae-ud",  # Must NOT overwrite existing liae-udt weight shape!
            "batch_size": 16,
            "random_warp": True,
            "gan_power": 0.1,
        },
    )
    with open(dat_file, "rb") as fh:
        patched = pickle.load(fh)
    assert patched["options"]["resolution"] == 256
    assert patched["options"]["archi"] == "liae-udt"
    assert patched["options"]["ae_dims"] == 384
    assert patched["options"]["pretrain"] is False
    assert patched["options"]["batch_size"] == 16
    assert patched["options"]["random_warp"] is True
    assert patched["options"]["gan_power"] == 0.1


def test_dfl_opencv48_numpy_scalar_shim_and_dead_generator_guard(tmp_path: Path):
    import queue

    from face_pipeline.dfl.dfl_headless_driver import _guarded_generate_next

    # 1. Verify OpenCV 4.8+ shim handles np.int64 / np.float64 scalars in warp.py:146 (`cv2.getRotationMatrix2D`)
    env = build_dfl_subprocess_env(tmp_path)
    probe = (
        "import cv2, numpy as np; "
        "w = np.int64(256); "
        "mat = cv2.getRotationMatrix2D((w // 2, w // 2), np.float64(5.0), np.float64(1.0)); "
        "assert mat.shape == (2, 3); "
        "img = np.zeros((64, 64, 3), dtype=np.uint8); "
        "out = cv2.resize(img, (np.int64(32), np.int64(32))); "
        "assert out.shape == (32, 32, 3); "
        "cv2.circle(out, (np.int64(16), np.int64(16)), np.int64(4), (255, 255, 255), -1); "
        "print('OPENCV48_SHIM_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OPENCV48_SHIM_OK" in res.stdout
    assert "FutureWarning" not in res.stderr

    # 2. Verify `_guarded_generate_next` fails fast for both `self.p` (real DFL) and `self.processes`
    class _DeadProc:
        pid = 12345

        def is_alive(self) -> bool:
            return False

    class _DeadSingleGen:
        def __init__(self) -> None:
            self.p = _DeadProc()
            self.cs_queue: queue.Queue[object] = queue.Queue()

    class _DeadListGen:
        def __init__(self) -> None:
            self.processes = [_DeadProc()]
            self.cs_queue: queue.Queue[object] = queue.Queue()

    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        _guarded_generate_next(_DeadSingleGen())
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        _guarded_generate_next(_DeadListGen())
