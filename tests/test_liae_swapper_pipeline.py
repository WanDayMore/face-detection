"""Phase 9.3 tests: LIAEUDSwapperPlugin registry, micro-train inference, trim window & sample merge previews."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.config import Stage1Config, Stage2Config
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.stage2 import (
    IdentitySpec,
    LIAEUDSwapperPlugin,
    Stage2Runner,
    swapper_registry,
)
from face_pipeline.storage import (
    TrackSwapAssignment,
    TrainingConfig,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
)
from face_pipeline.training.trainer import LIAEUDTrainer
from face_pipeline.video import probe_video
from tests.test_liae_trainer import _seed_synthetic_dense_dir
from tests.test_stage1_pipeline import _StubDetector


def _train_micro_inference_bundle(ws: WorkspaceManager, project_id: str, tmp_path: Path) -> Path:
    src_dir = _seed_synthetic_dense_dir(tmp_path / "src_dense", resolution=192, tint=(185, 130, 115))
    dst_dir = _seed_synthetic_dense_dir(tmp_path / "dst_dense", resolution=192, tint=(110, 145, 175))
    trainer = LIAEUDTrainer(ws, device="cpu")
    meta = trainer.train(
        project_id,
        "run_p9",
        src_dir,
        dst_dir,
        track_id=1,
        source_dataset_id="src_p9",
        config=TrainingConfig(
            preset="quick_192",
            resolution=192,
            ae_dims=128,
            e_dims=32,
            d_dims=32,
            total_steps=2,
            batch_size=2,
            preview_interval=2,
            checkpoint_interval=2,
            use_vgg_loss=False,
            use_gan_loss=False,
        ),
    )
    assert meta.inference_rel_path is not None
    return ws.resolve_project_path(project_id, meta.inference_rel_path)


def test_liae_swapper_registry_and_single_frame_smoke(tmp_path: Path):
    # Registry lookup
    cls = swapper_registry.get("liae_ud")
    assert cls is LIAEUDSwapperPlugin
    assert any(b["name"] == "liae_ud" for b in swapper_registry.list_backends())

    ws = WorkspaceManager(tmp_path / "ws")
    inf_path = _train_micro_inference_bundle(ws, "proj_smoke", tmp_path)
    assert inf_path.is_file()

    plugin = LIAEUDSwapperPlugin()
    plugin.load(providers=["CPUExecutionProvider"], model_path=inf_path)
    assert plugin.input_size == 192

    ident = plugin.prepare_identity(IdentitySpec(mode="trained_model", model_path=inf_path))
    assert ident.backend_name == "liae_ud"

    frame = np.full((320, 420, 3), (90, 110, 130), dtype=np.uint8)
    bbox = np.array([120.0, 60.0, 280.0, 240.0], dtype=np.float32)
    kps = np.array(
        [[165, 120], [235, 120], [200, 155], [172, 195], [228, 195]],
        dtype=np.float32,
    )
    res = plugin.swap_face(frame, bbox, kps, ident)
    assert res.swapped_crop_bgr.shape == (192, 192, 3)
    assert res.target_crop_bgr.shape == (192, 192, 3)
    assert res.affine_matrix.shape == (2, 3)
    assert res.pred_mask is not None
    assert res.pred_mask.shape == (192, 192)
    assert float(res.pred_mask.min()) >= 0.0 and float(res.pred_mask.max()) <= 1.0


def test_stage2_runner_with_liae_plugin_vfx_trim_window_and_merge_previews(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("V2SwapTest", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    # Run Stage 1 tracking
    Stage1Runner(ws, device="cpu", detector=_StubDetector()).run(
        proj.project_id,
        config=Stage1Config(chunk_frames=30, render_annotated_qa=False),
    )

    # Train 2-step CPU LIAE-UD model and export project-relative inference.pt
    _train_micro_inference_bundle(ws, proj.project_id, tmp_path)
    rel_inf_path = "training_runs/run_p9/inference.pt"

    assignments = [
        TrackSwapAssignment(
            track_id=1,
            enabled=True,
            mode="trained_model",
            trained_backend="liae_ud",
            trained_model_path=rel_inf_path,
        )
    ]
    vfx_cfg = VFXBlendConfig(
        blend_mode="laplacian",
        color_transfer_mode="lct",
        directional_relight_strength=0.65,
        grain_match_strength=0.25,
        use_bisenet_parsing=False,
        use_xseg_occluder=False,
    )
    # Trim window: 0.5s to 2.0s on 20fps 3.0s video -> 30 trimmed frames
    trim = TrimWindow(start_sec=0.5, end_sec=2.0)

    runner = Stage2Runner(ws, device="cpu")

    # 1. Sample-frame Merge Previews
    previews = runner.render_sample_merge_previews(
        proj.project_id,
        assignments=assignments,
        config=Stage2Config(enhancer_backend="none"),
        vfx_config=vfx_cfg,
        trim_window=trim,
        num_samples=4,
    )
    assert len(previews) == 4
    for item in previews:
        assert 10 <= int(item["frame_idx"]) < 40
        sw_path = ws.resolve_project_path(proj.project_id, str(item["swapped_rel_path"]))
        cmp_path = ws.resolve_project_path(proj.project_id, str(item["compare_rel_path"]))
        assert sw_path.is_file() and cmp_path.is_file()
        cmp_img = cv2.imread(str(cmp_path))
        assert cmp_img is not None and cmp_img.shape[1] > cmp_img.shape[0]

    # 2. Full trimmed chunked Stage 2 render with audio preserved
    out_mp4 = runner.run(
        proj.project_id,
        assignments=assignments,
        config=Stage2Config(chunk_frames=30, enhancer_backend="none"),
        vfx_config=vfx_cfg,
        trim_window=trim,
        job_id="job_p9_v2",
    )
    assert out_mp4.is_file()
    out_meta = probe_video(out_mp4)
    assert out_meta.frame_count == 30
    assert out_meta.has_audio is True
    assert out_meta.width == meta.width and out_meta.height == meta.height

    updated = ws.load_project(proj.project_id)
    assert updated.stage2_status == "completed"
    assert updated.swapped_output_rel_path == "stage2/output_swapped.mp4"
