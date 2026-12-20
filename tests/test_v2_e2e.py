"""Phase 11.4 V2 End-to-End Test: V2 SPA serving + Stage 1 -> Dense -> LIAE-UD A/B/C -> Extend -> VFX Merge -> MP4."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.video import probe_video
from server.app import create_app
from tests.test_stage1_pipeline import _StubDetector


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


def test_v2_end_to_end_spa_stage1_train_extend_merge_preview_and_final_mp4(
    synthetic_video: Path,
    tmp_path: Path,
):
    repo_root = Path(__file__).resolve().parent.parent
    web_dist = repo_root / "web" / "dist"
    assert (web_dist / "index.html").is_file(), "Compiled React V2 SPA missing; run `npm run build` in web/."

    ws_root = tmp_path / "e2e_v2_ws"
    det = _StubDetector()
    app = create_app(
        workspace_root=ws_root,
        detector_factory=lambda _reg: det,
        web_dist_dir=web_dist,
    )
    client = TestClient(app)

    # 1. Verify FastAPI serves compiled V2 React SPA & lists liae_ud backend
    r_spa = client.get("/")
    assert r_spa.status_code == 200
    assert "text/html" in r_spa.headers["content-type"]

    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    backends = [b["name"] for b in r_ws.json()["swapper_backends"]]
    assert "liae_ud" in backends and "inswapper_128" in backends

    # 2. Ingest <= 5-min video & run Stage 1 tracking
    r_proj = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "V2CinemaE2E"},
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

    # 3. Upload Source Identity dataset & verify Diversity Report
    r_ds = client.post(
        f"/api/projects/{pid}/source-datasets",
        data={"name": "Cinema Lead", "analyze": "true"},
        files=[
            ("files", (f"actor_{i}.jpg", _jpg_bytes((95 + i * 25, 130, 160)), "image/jpeg"))
            for i in range(4)
        ],
    )
    assert r_ds.status_code == 201
    ds_id = r_ds.json()["dataset_id"]
    assert r_ds.json()["accepted_count"] == 4

    # 4. Run 3-step CPU LIAE-UD Stage A->B->C micro-training (auto-extracts dense facesets)
    trim = {"start_sec": 0.5, "end_sec": 2.0}
    r_tr = client.post(
        f"/api/projects/{pid}/training/runs",
        json={
            "track_id": 1,
            "source_dataset_id": ds_id,
            "preset": "quick_192",
            "total_steps": 3,
            "batch_size": 2,
            "preview_interval": 3,
            "checkpoint_interval": 3,
            "use_vgg_loss": False,
            "use_gan_loss": True,
            "trim_window": trim,
            "target": "local",
            "auto_run_local": True,
        },
    )
    assert r_tr.status_code == 201
    run_id = r_tr.json()["run"]["run_id"]
    j_tr = _wait_job(client, r_tr.json()["job"]["job_id"])
    assert j_tr["status"] == "completed", j_tr.get("error")

    # 5. Extend / Retrain batch (+2 steps, Stage C)
    r_ext = client.post(
        f"/api/projects/{pid}/training/runs/{run_id}/extend",
        json={
            "extend_steps": 2,
            "force_stage": "C",
            "preview_interval": 2,
            "checkpoint_interval": 2,
            "use_vgg_loss": False,
            "use_gan_loss": False,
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
    assert run_info["current_step"] == 5
    assert run_info["current_stage"] == "C"
    inf_rel = run_info["inference_rel_path"]
    assert inf_rel

    # 6. Render Sample-Frame VFX Merge Previews
    assignments = [
        {
            "track_id": 1,
            "enabled": True,
            "mode": "trained_model",
            "trained_backend": "liae_ud",
            "trained_model_path": inf_rel,
        }
    ]
    vfx_cfg = {
        "blend_mode": "laplacian",
        "color_transfer_mode": "lct",
        "directional_relight_strength": 0.65,
        "grain_match_strength": 0.25,
        "use_bisenet_parsing": False,
        "use_xseg_occluder": False,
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
    assert r_mp.status_code == 200
    assert len(r_mp.json()["previews"]) == 3

    # 7. Final Stage 2 Swapped MP4 render with LIAE-UD + Cinema VFX + trimmed audio preserved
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
