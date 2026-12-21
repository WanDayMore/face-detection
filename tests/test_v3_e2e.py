"""Phase 16.2 V3 End-to-End Test: V3 SPA -> Stage 1 -> Multi-Video Source -> DFL (.dfm) -> Extend -> LaMa & Temporal MP4."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.video import probe_video
from server.app import create_app
from tests.test_dfm_inpaint_temporal import _write_synthetic_lama_onnx
from tests.test_stage1_pipeline import _StubDetector
from tests.test_v2_worker_cli import make_mock_dfl_trainer


def _jpg_bytes(tint: tuple[int, int, int]) -> bytes:
    img = np.full((240, 240, 3), tint, dtype=np.uint8)
    cv2.circle(img, (120, 120), 64, (205, 180, 165), -1)
    cv2.circle(img, (98, 105), 8, (40, 40, 45), -1)
    cv2.circle(img, (142, 105), 8, (40, 40, 45), -1)
    cv2.ellipse(img, (120, 145), (20, 10), 0, 0, 180, (70, 50, 55), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _wait_job(client: TestClient, job_id: str, timeout_sec: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(0.15)
    raise TimeoutError(f"Job {job_id} timed out after {timeout_sec}s")


def test_v3_end_to_end_spa_stage1_multivideo_dfl_extend_lama_temporal_mp4(
    synthetic_video: Path,
    tmp_path: Path,
):
    repo_root = Path(__file__).resolve().parent.parent
    web_dist = repo_root / "web" / "dist"
    assert (web_dist / "index.html").is_file(), "Compiled React V3 SPA missing; run `npm run build` in web/."

    ws_root = tmp_path / "e2e_v3_ws"
    # Pre-seed synthetic LaMa ONNX model in workspace models_cache/ so real ORT LaMa jaw inpainting executes
    _write_synthetic_lama_onnx(ws_root / "models_cache" / "lama_fp32.onnx", size=128)

    det = _StubDetector()
    app = create_app(
        workspace_root=ws_root,
        detector_factory=lambda _reg: det,
        dfl_trainer_factory=lambda w: make_mock_dfl_trainer(w, tmp_path),
        web_dist_dir=web_dist,
    )
    client = TestClient(app)

    # 1. Verify FastAPI serves compiled V3 React SPA & lists dfm + inswapper_128 + dfl_pretrained catalog
    r_spa = client.get("/")
    assert r_spa.status_code == 200
    assert "text/html" in r_spa.headers["content-type"]

    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    ws_body = r_ws.json()
    backends = {b["name"] for b in ws_body["swapper_backends"]}
    assert "dfm" in backends and "inswapper_128" in backends
    assert len(ws_body["dfl_pretrained"]) >= 3

    # 2. Ingest <= 5-min video & run Stage 1 tracking
    r_proj = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "V3CinemaDFLE2E"},
    )
    assert r_proj.status_code == 201
    pid = r_proj.json()["project_id"]

    r_s1 = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage1_track",
            "target": "local",
            "stage1_config": {"chunk_frames": 30, "render_annotated_qa": False},
        },
    )
    assert r_s1.status_code == 201
    j_s1 = _wait_job(client, r_s1.json()["job_id"])
    assert j_s1["status"] == "completed", j_s1.get("error")

    # 3. Upload Multi-Video + Photos Source Identity dataset & verify Diversity Report
    vid_bytes = synthetic_video.read_bytes()
    r_ds = client.post(
        f"/api/projects/{pid}/source-datasets",
        data={"name": "Cinema Lead Multi-Clip", "analyze": "true"},
        files=[
            ("files", (f"actor_{i}.jpg", _jpg_bytes((95 + i * 25, 130, 160)), "image/jpeg"))
            for i in range(3)
        ]
        + [
            ("files", ("ref_clip_a.mp4", vid_bytes, "video/mp4")),
            ("files", ("ref_clip_b.mp4", vid_bytes, "video/mp4")),
        ],
    )
    assert r_ds.status_code == 201
    ds_body = r_ds.json()
    ds_id = ds_body["dataset_id"]
    assert ds_body["photo_count"] == 3
    assert ds_body["video_count"] == 2
    assert ds_body["accepted_count"] >= 3

    # 4. Run Real DeepFaceLab Whole-Face SAEHD training (mocked headless driver emitting real ONNX .dfm)
    trim = {"start_sec": 0.5, "end_sec": 2.0}
    r_tr = client.post(
        f"/api/projects/{pid}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "dfl_wf_224_fast",
            "pretrained_model": "dfl_wf_224_fast",
            "total_steps": 400,
            "batch_size": 4,
            "eyes_mouth_prio": True,
            "uniform_yaw": True,
            "true_face_power": 0.02,
            "gan_power": 0.1,
            "ct_mode": "lct",
            "use_xseg": True,
            "trim_window": trim,
            "target": "local",
            "auto_run_local": True,
        },
    )
    assert r_tr.status_code == 201
    run_id = r_tr.json()["run"]["run_id"]
    j_tr = _wait_job(client, r_tr.json()["job"]["job_id"])
    assert j_tr["status"] == "completed", j_tr.get("error")

    # 5. Extend / Retrain batch (+400 steps, Stage C)
    r_ext = client.post(
        f"/api/projects/{pid}/training/runs/{run_id}/extend",
        json={
            "extend_steps": 400,
            "force_stage": "C",
            "gan_power": 0.15,
            "target": "local",
            "auto_run_local": True,
        },
    )
    assert r_ext.status_code == 201
    j_ext = _wait_job(client, r_ext.json()["job"]["job_id"])
    assert j_ext["status"] == "completed", j_ext.get("error")

    r_run = client.get(f"/api/projects/{pid}/training/runs/{run_id}")
    assert r_run.status_code == 200
    run_info = r_run.json()
    assert run_info["current_step"] == 800
    assert run_info["current_stage"] == "C"
    dfm_rel = run_info["dfm_rel_path"]
    assert dfm_rel and dfm_rel.endswith("model.dfm")

    # 6. Render Sample-Frame VFX + LaMa Jaw Inpainting Merge Previews using `.dfm`
    assignments = [
        {
            "track_id": 1,
            "enabled": True,
            "mode": "trained_model",
            "trained_backend": "dfm",
            "trained_model_path": dfm_rel,
        }
    ]
    vfx_cfg = {
        "blend_mode": "laplacian",
        "color_transfer_mode": "lct",
        "directional_relight_strength": 0.65,
        "grain_match_strength": 0.25,
        "use_bisenet_parsing": False,
        "use_xseg_occluder": False,
        "jaw_inpaint_enabled": True,
        "jaw_inpaint_dilate_px": 10,
        "temporal_deflicker_strength": 0.40,
        "temporal_color_stabilize": 0.45,
    }
    r_mp = client.post(
        f"/api/projects/{pid}/merge-preview",
        json={
            "assignments": assignments,
            "vfx_config": vfx_cfg,
            "trim_window": trim,
            "num_samples": 3,
            "target": "local",
            "sync": True,
        },
    )
    assert r_mp.status_code == 200, r_mp.text
    assert len(r_mp.json()["previews"]) == 3

    # 7. Final Stage 2 Swapped MP4 render with `.dfm` + LaMa Jaw Inpaint + Optical-Flow Deflicker + trimmed audio
    r_s2 = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage2_swap",
            "target": "local",
            "stage2_config": {"chunk_frames": 30, "enhancer_backend": "none"},
            "swap_assignments": assignments,
            "vfx_config": vfx_cfg,
            "trim_window": trim,
        },
    )
    assert r_s2.status_code == 201
    j_s2 = _wait_job(client, r_s2.json()["job_id"])
    assert j_s2["status"] == "completed", j_s2.get("error")

    out_mp4 = ws_root / "projects" / pid / "stage2" / "output_swapped.mp4"
    assert out_mp4.is_file()
    out_meta = probe_video(out_mp4)
    assert out_meta.frame_count == 30
    assert out_meta.has_audio is True

    # Verify HTTP 206 Byte-Range streaming serves the final swapped MP4
    r_stream = client.get(
        f"/api/projects/{pid}/media/video/swapped",
        headers={"Range": "bytes=0-1023"},
    )
    assert r_stream.status_code == 206
    assert len(r_stream.content) == 1024
