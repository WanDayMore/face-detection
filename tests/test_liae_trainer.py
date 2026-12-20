"""Phase 8.3 tests: 3-Stage Progressive LIAEUDTrainer (Stage A->B->C), preview grids & Extend/Retrain resume."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from face_pipeline.storage import TrainingConfig, WorkspaceManager
from face_pipeline.training.trainer import LIAEUDTrainer


def _seed_synthetic_dense_dir(path: Path, resolution: int = 192, tint: tuple[int, int, int] = (140, 160, 190)) -> Path:
    for sub in ("images", "masks", "priority_masks"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(6):
        img = np.full((resolution, resolution, 3), tint, dtype=np.uint8)
        cv2.circle(img, (resolution // 2, resolution // 2), resolution // 4, (220, 200, 180), -1)
        mask = np.zeros((resolution, resolution), dtype=np.uint8)
        cv2.circle(mask, (resolution // 2, resolution // 2), resolution // 3, 255, -1)
        prio = np.zeros((resolution, resolution), dtype=np.uint8)
        cv2.rectangle(prio, (60, 60), (130, 130), 255, -1)
        cv2.imwrite(str(path / "images" / f"f_{i:03d}.png"), img)
        cv2.imwrite(str(path / "masks" / f"f_{i:03d}.png"), mask)
        cv2.imwrite(str(path / "priority_masks" / f"f_{i:03d}.png"), prio)
        samples.append(
            {
                "image": f"images/f_{i:03d}.png",
                "mask": f"masks/f_{i:03d}.png",
                "priority_mask": f"priority_masks/f_{i:03d}.png",
                "cluster_id": i % 3,
            }
        )
    (path / "dense_meta.json").write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return path


def test_liae_trainer_three_stage_micro_train_and_extend_retrain(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    pid = "proj_train"
    src_dir = _seed_synthetic_dense_dir(tmp_path / "src_dense", resolution=192, tint=(180, 130, 110))
    dst_dir = _seed_synthetic_dense_dir(tmp_path / "dst_dense", resolution=192, tint=(100, 150, 185))

    # 1. Run 6-step micro-training traversing Stage A (1-2) -> Stage B (3-4) -> Stage C (5-6)
    cfg_init = TrainingConfig(
        preset="quick_192",
        resolution=192,
        ae_dims=128,
        e_dims=32,
        d_dims=32,
        total_steps=6,
        batch_size=2,
        preview_interval=3,
        checkpoint_interval=3,
        use_vgg_loss=False,  # Avoid network weight download in offline unit test
        use_gan_loss=True,
    )
    trainer = LIAEUDTrainer(ws, device="cpu")
    meta1 = trainer.train(
        pid,
        "run_01",
        src_dir,
        dst_dir,
        track_id=1,
        source_dataset_id="src_a",
        config=cfg_init,
    )
    assert meta1.status == "completed"
    assert meta1.current_step == 6
    assert meta1.current_stage == "C"
    assert meta1.latest_loss is not None and meta1.latest_loss > 0
    assert len(meta1.preview_rel_paths) == 2

    run_dir = ws.training_run_dir(pid, "run_01")
    ckpt_file = run_dir / "checkpoint.pt"
    inf_file = run_dir / "inference.pt"
    metrics_file = run_dir / "metrics.jsonl"
    assert ckpt_file.is_file()
    assert inf_file.is_file()
    assert metrics_file.is_file()

    # Check preview grid PNG dimensions (4 columns * 192 = 768 width)
    prev_img = cv2.imread(str(ws.project_dir(pid) / meta1.latest_preview_rel_path))
    assert prev_img is not None
    assert prev_img.shape[1] == 192 * 4

    # 2. Extend / Retrain Batch: +3 steps forced in Stage C resuming seamlessly from step 6 -> 9
    cfg_extend = cfg_init.model_copy(update={"extend_steps": 3, "force_stage": "C", "preview_interval": 3, "checkpoint_interval": 3})
    meta2 = trainer.train(
        pid,
        "run_01",
        src_dir,
        dst_dir,
        track_id=1,
        source_dataset_id="src_a",
        config=cfg_extend,
    )
    assert meta2.status == "completed"
    assert meta2.current_step == 9
    assert meta2.target_steps == 9
    assert meta2.current_stage == "C"

    # Verify exported inference.pt bundle loads cleanly
    bundle = torch.load(str(inf_file), map_location="cpu", weights_only=False)
    assert bundle["format"] == "liae_ud_v2"
    assert bundle["step"] == 9
    assert bundle["hparams"]["resolution"] == 192
