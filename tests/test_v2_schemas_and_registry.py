"""Phase 7.1 tests: V2 dependencies (mediapipe), ModelRegistry V2 assets, V2 schemas & atomic persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from face_pipeline.models.registry import MODEL_SPECS, ModelRegistry
from face_pipeline.storage import (
    MAX_V2_DURATION_SEC,
    JobType,
    SourceDiversityReport,
    SourceSampleReport,
    TrainingConfig,
    TrainingRunMeta,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
)


def test_v2_trim_window_and_configs():
    assert MAX_V2_DURATION_SEC == 300.0
    tw = TrimWindow(start_sec=10.0, end_sec=310.0)
    assert tw.end_sec - tw.start_sec == 300.0

    # > 5 minutes rejected
    with pytest.raises(ValidationError, match="5 minutes"):
        TrimWindow(start_sec=0.0, end_sec=301.0)

    # Inverted bounds rejected
    with pytest.raises(ValidationError):
        TrimWindow(start_sec=50.0, end_sec=50.0)

    vfx = VFXBlendConfig()
    assert vfx.blend_mode == "laplacian"
    assert vfx.color_transfer_mode == "lct"
    assert vfx.use_bisenet_parsing is True

    tcfg = TrainingConfig()
    assert tcfg.resolution == 256
    assert tcfg.eyes_mouth_prio is True
    assert JobType.TRAIN_DFL_MODEL.value == "train_dfl_model"
    assert JobType.EXTRACT_DENSE_FACESET.value == "extract_dense_faceset"
    assert JobType.RENDER_MERGE_PREVIEW.value == "render_merge_preview"


def test_v2_model_registry_includes_landmarker_and_bisenet(tmp_path: Path):
    import mediapipe as mp

    assert mp is not None
    reg = ModelRegistry(tmp_path / "models_cache")
    status = reg.status()
    keys = {item["key"] for item in status}
    assert "face_landmarker" in keys
    assert "bisenet_resnet_34" in keys
    assert "lama_inpaint" in keys
    assert {"fairface", "pose_landmarker", "hand_landmarker", "nudenet_detector", "clothes_segmenter"} <= keys
    assert {"sam2_hiera_small_encoder", "sam2_hiera_small_decoder"} <= keys
    assert len(status) == 15
    assert "face_landmarker" in MODEL_SPECS
    assert "bisenet_resnet_34" in MODEL_SPECS
    assert "lama_inpaint" in MODEL_SPECS


def test_v2_workspace_persistence_roundtrip(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    pid = "proj_v2"

    report = SourceDiversityReport(
        dataset_id="src_01",
        name="Actor A",
        photo_count=35,
        accepted_count=32,
        yaw_coverage=0.85,
        pitch_coverage=0.75,
        expression_coverage=0.80,
        lighting_coverage=0.70,
        overall_score=0.78,
        readiness="ready",
        missing_tips=[],
        samples=[
            SourceSampleReport(
                filename="p01.jpg",
                relative_path="source/source_datasets/src_01/p01.jpg",
                detected=True,
                accepted=True,
                det_score=0.97,
                sharpness=180.5,
                yaw_deg=-15.2,
                pitch_deg=3.1,
                mouth_open=0.42,
            )
        ],
    )
    ws.save_source_dataset(pid, report)
    loaded_rep = ws.load_source_dataset(pid, "src_01")
    assert loaded_rep.accepted_count == 32
    assert loaded_rep.readiness == "ready"
    assert len(ws.list_source_datasets(pid)) == 1

    run_meta = TrainingRunMeta(
        run_id="run_01",
        project_id=pid,
        track_id=1,
        source_dataset_id="src_01",
        status="queued",
        target_steps=50_000,
        trim_window=TrimWindow(start_sec=0.0, end_sec=180.0),
    )
    ws.save_training_run(run_meta)
    loaded_run = ws.load_training_run(pid, "run_01")
    assert loaded_run.run_id == "run_01"
    assert loaded_run.trim_window is not None and loaded_run.trim_window.end_sec == 180.0
    assert len(ws.list_training_runs(pid)) == 1
