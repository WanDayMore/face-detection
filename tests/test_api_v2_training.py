"""Phase 10.2 & 15.1 tests: FastAPI V3 workspace DFL catalog, 5-min cap, DFL training/extend & .dfm merge previews."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.config import Stage1Config
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.storage import VideoMetadata, WorkspaceManager
from face_pipeline.video import probe_video
from server.app import create_app
from tests.test_stage1_pipeline import _StubDetector
from tests.test_v2_worker_cli import make_mock_dfl_trainer


def _encode_jpg_bytes(tint: tuple[int, int, int]) -> bytes:
    img = np.full((240, 240, 3), tint, dtype=np.uint8)
    cv2.circle(img, (120, 120), 62, (200, 175, 160), -1)
    cv2.rectangle(img, (85, 95), (155, 155), (90, 80, 75), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _wait_for_job(client: TestClient, job_id: str, timeout_sec: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.15)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_sec}s")


def test_workspace_exposes_dfl_pretrained_catalog_custom_dropin_and_dfm_backend(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws_dfl_ws")
    custom_dir = ws.models_dir / "dfl_pretrained" / "my_custom_wf_320"
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / "SAEHD_data.dat").write_bytes(b"custom-wf")

    app = create_app(workspace_root=ws.root)
    client = TestClient(app)

    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    body = r_ws.json()
    backend_names = {b["name"] for b in body["swapper_backends"]}
    assert "dfm" in backend_names
    assert "inswapper_128" in backend_names
    keys = {m["key"] for m in body["dfl_pretrained"]}
    assert {"dfl_wf_224_fast", "dfl_wf_256_rtm", "dfl_wf_320_cinema", "my_custom_wf_320"}.issubset(keys)

    r_dfl = client.get("/api/workspace/dfl-pretrained")
    assert r_dfl.status_code == 200
    custom_entry = next(m for m in r_dfl.json()["models"] if m["key"] == "my_custom_wf_320")
    assert custom_entry["source"] == "custom"
    assert custom_entry["installed"] is True


def test_five_minute_cap_http_400_enforcement(tmp_path: Path):
    ws = WorkspaceManager(tmp_path / "ws")
    long_video = VideoMetadata(
        filename="long_movie.mp4",
        relative_path="source/long_movie.mp4",
        width=640,
        height=360,
        fps=30.0,
        frame_count=12600,
        duration_sec=420.0,  # 7 minutes (> 300s hard cap)
        has_audio=True,
    )
    proj = ws.create_project("LongMovie", long_video)

    app = create_app(workspace_root=ws.root, detector_factory=lambda _reg: _StubDetector())
    client = TestClient(app)

    r_ds = client.post(
        f"/api/projects/{proj.project_id}/source-datasets",
        data={"name": "Actor A", "analyze": "true"},
        files=[
            ("files", ("p1.jpg", _encode_jpg_bytes((110, 130, 160)), "image/jpeg")),
            ("files", ("p2.jpg", _encode_jpg_bytes((150, 140, 130)), "image/jpeg")),
        ],
    )
    assert r_ds.status_code == 201
    ds_id = r_ds.json()["dataset_id"]

    # 1. >300s video WITHOUT trim_window MUST return HTTP 400
    r_reject = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_256_rtm",
            "target": "colab",
        },
    )
    assert r_reject.status_code == 400
    assert "300s" in r_reject.json()["detail"] or "5 minutes" in r_reject.json()["detail"]

    # 2. TrimWindow exceeding 300s span MUST be rejected (422 Pydantic validation)
    r_bad_trim = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_256_rtm",
            "trim_window": {"start_sec": 0.0, "end_sec": 360.0},
            "target": "colab",
        },
    )
    assert r_bad_trim.status_code == 422

    # 3. Valid <= 300s TrimWindow MUST succeed (201)
    r_ok = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_256_rtm",
            "trim_window": {"start_sec": 60.0, "end_sec": 300.0},
            "target": "colab",
        },
    )
    assert r_ok.status_code == 201
    run_id = r_ok.json()["run"]["run_id"]
    assert r_ok.json()["job"]["job_type"] == "train_dfl_model"

    # 4. Extending before any checkpoint exists returns HTTP 400
    r_ext_early = client.post(
        f"/api/projects/{proj.project_id}/training/runs/{run_id}/extend",
        json={"extend_steps": 1000, "force_stage": "C", "target": "colab"},
    )
    assert r_ext_early.status_code == 400


def test_full_v3_api_source_audit_dfl_train_extend_and_dfm_merge_preview(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project("V3ApiFlow", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")

    det = _StubDetector()
    Stage1Runner(ws, device="cpu", detector=det).run(
        proj.project_id,
        config=Stage1Config(chunk_frames=30, render_annotated_qa=False),
    )

    app = create_app(
        workspace_root=ws.root,
        detector_factory=lambda _reg: det,
        dfl_trainer_factory=lambda w: make_mock_dfl_trainer(w, tmp_path),
    )
    client = TestClient(app)

    # 1. Upload multi-video + photo source dataset & inspect SourceDiversityReport
    vid_bytes = synthetic_video.read_bytes()
    r_ds = client.post(
        f"/api/projects/{proj.project_id}/source-datasets",
        data={"name": "Lead Actor", "analyze": "true"},
        files=[
            ("files", (f"face_{i}.jpg", _encode_jpg_bytes((90 + i * 20, 120, 150)), "image/jpeg"))
            for i in range(3)
        ]
        + [("files", ("ref_talk.mp4", vid_bytes, "video/mp4"))],
    )
    assert r_ds.status_code == 201
    ds_body = r_ds.json()
    ds_id = ds_body["dataset_id"]
    assert ds_body["photo_count"] == 3
    assert ds_body["video_count"] == 1
    assert ds_body["accepted_count"] >= 3

    # 2. Enqueue DFL SAEHD training run & wait for completion
    r_train = client.post(
        f"/api/projects/{proj.project_id}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_224_fast",
            "pretrained_model": "dfl_wf_224_fast",
            "total_steps": 400,
            "batch_size": 4,
            "true_face_power": 0.05,
            "gan_power": 0.1,
            "trim_window": {"start_sec": 0.0, "end_sec": 2.0},
            "target": "local",
            "auto_run_local": True,
        },
    )
    assert r_train.status_code == 201
    run_id = r_train.json()["run"]["run_id"]
    job1 = _wait_for_job(client, r_train.json()["job"]["job_id"])
    assert job1["status"] == "completed", job1.get("error")

    r_run = client.get(f"/api/projects/{proj.project_id}/training/runs/{run_id}")
    assert r_run.status_code == 200
    run_data = r_run.json()
    assert run_data["current_step"] == 400
    assert len(run_data["metrics"]) >= 1
    assert len(run_data["preview_rel_paths"]) >= 1
    assert run_data["dfm_rel_path"] == f"training_runs/{run_id}/model.dfm"

    # Confirm live DFL preview PNG is served by media route
    r_prev_img = client.get(f"/api/projects/{proj.project_id}/media/file/{run_data['preview_rel_paths'][-1]}")
    assert r_prev_img.status_code == 200
    assert len(r_prev_img.content) > 500

    # 3. Extend / Retrain batch (+400 steps, forced to Stage C)
    r_ext = client.post(
        f"/api/projects/{proj.project_id}/training/runs/{run_id}/extend",
        json={
            "extend_steps": 400,
            "force_stage": "C",
            "gan_power": 0.15,
            "target": "local",
            "auto_run_local": True,
        },
    )
    assert r_ext.status_code == 201
    job2 = _wait_for_job(client, r_ext.json()["job"]["job_id"])
    assert job2["status"] == "completed", job2.get("error")

    r_run2 = client.get(f"/api/projects/{proj.project_id}/training/runs/{run_id}")
    assert r_run2.status_code == 200
    assert r_run2.json()["current_step"] == 800
    assert r_run2.json()["current_stage"] == "C"
    assert len(r_run2.json()["metrics"]) >= 3

    # 4. Generate sample-frame VFX + LaMa Jaw Inpainting Merge Previews via sync API using `.dfm`
    r_mp = client.post(
        f"/api/projects/{proj.project_id}/merge-preview",
        json={
            "assignments": [
                {
                    "track_id": 1,
                    "enabled": True,
                    "mode": "trained_model",
                    "trained_backend": "dfm",
                    "trained_model_path": run_data["dfm_rel_path"],
                }
            ],
            "vfx_config": {
                "blend_mode": "laplacian",
                "color_transfer_mode": "lct",
                "directional_relight_strength": 0.7,
                "use_bisenet_parsing": False,
                "use_xseg_occluder": False,
                "jaw_inpaint_enabled": True,
                "jaw_inpaint_dilate_px": 10,
                "temporal_deflicker_strength": 0.4,
                "temporal_color_stabilize": 0.45,
            },
            "trim_window": {"start_sec": 0.0, "end_sec": 2.0},
            "num_samples": 3,
            "target": "local",
            "sync": True,
        },
    )
    assert r_mp.status_code == 200, r_mp.text
    mp_body = r_mp.json()
    assert mp_body["mode"] == "sync"
    assert len(mp_body["previews"]) == 3
    assert mp_body["vfx_config"]["jaw_inpaint_enabled"] is True

    # Verify GET /merge-preview lists generated PNGs and media endpoint serves them
    r_mp_get = client.get(f"/api/projects/{proj.project_id}/merge-preview")
    assert r_mp_get.status_code == 200
    assert len(r_mp_get.json()["previews"]) == 3
    first_cmp = mp_body["previews"][0]["compare_rel_path"]
    r_cmp_img = client.get(f"/api/projects/{proj.project_id}/media/file/{first_cmp}")
    assert r_cmp_img.status_code == 200
    assert len(r_cmp_img.content) > 500


def test_multi_video_source_dataset_upload_and_append_media(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws = WorkspaceManager(tmp_path / "ws_multi_api")
    meta = probe_video(synthetic_video, relative_path="source/target.mp4")
    proj = ws.create_project("MultiVideoApi", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "target.mp4")

    app = create_app(workspace_root=ws.root, detector_factory=lambda _reg: _StubDetector())
    client = TestClient(app)
    vid_bytes = synthetic_video.read_bytes()

    # 1. Create source dataset with 1 photo + 2 reference training videos
    r_create = client.post(
        f"/api/projects/{proj.project_id}/source-datasets",
        data={"name": "Actor Multi-Clip", "analyze": "true"},
        files=[
            ("files", ("headshot_1.jpg", _encode_jpg_bytes((120, 140, 165)), "image/jpeg")),
            ("files", ("ref_clip_1.mp4", vid_bytes, "video/mp4")),
            ("files", ("ref_clip_2.mp4", vid_bytes, "video/mp4")),
        ],
    )
    assert r_create.status_code == 201
    body1 = r_create.json()
    ds_id = body1["dataset_id"]
    assert body1["photo_count"] == 1
    assert body1["video_count"] == 2
    assert len(body1["video_filenames"]) == 2
    assert body1["video_frames_extracted"] >= 100

    stale_dense = ws.dense_facesets_dir(proj.project_id) / f"src_{ds_id}_256"
    stale_dense.mkdir(parents=True, exist_ok=True)
    (stale_dense / "dense_meta.json").write_text("{}", encoding="utf-8")

    # 2. Append a 3rd reference training video + 1 more photo
    r_append = client.post(
        f"/api/projects/{proj.project_id}/source-datasets/{ds_id}/media",
        data={"analyze": "true"},
        files=[
            ("files", ("headshot_2.jpg", _encode_jpg_bytes((155, 130, 120)), "image/jpeg")),
            ("files", ("ref_clip_3.mp4", vid_bytes, "video/mp4")),
        ],
    )
    assert r_append.status_code == 200
    body2 = r_append.json()
    assert body2["photo_count"] == 2
    assert body2["video_count"] == 3
    assert len(body2["video_filenames"]) == 3
    assert body2["video_frames_extracted"] > body1["video_frames_extracted"]
    assert not stale_dense.exists()
