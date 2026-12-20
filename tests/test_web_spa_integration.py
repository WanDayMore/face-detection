"""Phase 5.1 & 5.2 integration tests: FastAPI serves compiled React SPA alongside live workspace/project APIs."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_pipeline.config import Stage1Config
from face_pipeline.stage1.pipeline import Stage1Runner
from server.app import create_app
from tests.test_stage1_pipeline import _StubDetector

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


def test_fastapi_serves_compiled_react_spa_and_api(tmp_path: Path):
    assert (WEB_DIST / "index.html").is_file(), "Run `npm run build` inside web/ first."
    app = create_app(workspace_root=tmp_path / "ws", web_dist_dir=WEB_DIST)
    client = TestClient(app)

    # Root serves SPA HTML
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "text/html" in r_root.headers["content-type"]
    assert "FaceTrack" in r_root.text

    # Client-side route fallback serves index.html
    r_sub = client.get("/projects/proj_demo")
    assert r_sub.status_code == 200
    assert "FaceTrack" in r_sub.text

    # API routes remain active alongside SPA mount
    r_api = client.get("/api/health")
    assert r_api.status_code == 200
    assert r_api.json()["status"] == "ok"


def test_dashboard_workspace_and_project_listing_roundtrip(synthetic_video: Path, tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(workspace_root=ws_dir, web_dist_dir=WEB_DIST)
    client = TestClient(app)

    # Dashboard initial boot fetches workspace + projects + jobs
    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    assert r_ws.json()["root"] == str(ws_dir.resolve())
    assert client.get("/api/projects").json()["projects"] == []

    # Import video project and confirm project listing + SPA asset serving both work cleanly
    r_create = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "Dashboard Roundtrip"},
    )
    assert r_create.status_code == 201
    projects = client.get("/api/projects").json()["projects"]
    assert len(projects) == 1
    assert projects[0]["name"] == "Dashboard Roundtrip"

    # Compiled JS asset referenced by index.html is served with 200
    assets_js = list((WEB_DIST / "assets").glob("*.js"))
    assert assets_js
    r_js = client.get(f"/assets/{assets_js[0].name}")
    assert r_js.status_code == 200


def test_review_studio_scrub_and_windowed_overlay_contract(synthetic_video: Path, tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(workspace_root=ws_dir, web_dist_dir=WEB_DIST)
    client = TestClient(app)

    r_create = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "ReviewStudioScrub"},
    )
    assert r_create.status_code == 201
    pid = r_create.json()["project_id"]

    # Seed Stage 1 tracking across 2 chunks (30 frames each) + QA video
    runner = Stage1Runner(app.state.pipeline.ws, device="cpu", detector=_StubDetector())
    runner.run(pid, config=Stage1Config(chunk_frames=30, render_annotated_qa=True))

    # ReviewStudio loads tracks index + warning markers
    r_tracks = client.get(f"/api/projects/{pid}/tracks")
    assert r_tracks.status_code == 200
    idx = r_tracks.json()["index"]
    assert idx is not None and len(idx["tracks"]) == 2
    assert len(idx["tracks"][0]["spans"]) >= 1

    # Scrubbing fetches chunked frame windows smoothly for live canvas overlays
    w1 = client.get(f"/api/projects/{pid}/tracks/frames?start_frame=0&end_frame=29")
    w2 = client.get(f"/api/projects/{pid}/tracks/frames?start_frame=30&end_frame=59")
    assert w1.status_code == 200 and len(w1.json()["frames"]) == 30
    assert w2.status_code == 200 and len(w2.json()["frames"]) == 30
    assert len(w1.json()["frames"][0]["faces"][0]["kps"]) == 5

    # Both Source and Annotated QA MP4 stream with HTTP 206 Range support
    assert client.get(f"/api/projects/{pid}/media/video/source", headers={"Range": "bytes=0-255"}).status_code == 206
    assert client.get(f"/api/projects/{pid}/media/video/qa", headers={"Range": "bytes=0-255"}).status_code == 206


def test_subphase_5_4_edit_reference_upload_and_swap_queue_flow(synthetic_video: Path, tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(
        workspace_root=ws_dir,
        detector_factory=lambda _reg: _StubDetector(),
        web_dist_dir=WEB_DIST,
    )
    client = TestClient(app)

    pid = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "StudioRepairSwapFlow"},
    ).json()["project_id"]

    Stage1Runner(app.state.pipeline.ws, device="cpu", detector=_StubDetector()).run(
        pid, config=Stage1Config(chunk_frames=30, render_annotated_qa=False)
    )

    # 1. Track repair edits (split + rename + undo/redo via replace)
    r_split = client.post(
        f"/api/projects/{pid}/tracks/edits",
        json={"op": "split", "track_id": 1, "at_frame": 30, "new_track_id": 3},
    )
    assert r_split.status_code == 200
    assert {t["track_id"] for t in r_split.json()["index"]["tracks"]} == {1, 2, 3}

    r_undo = client.post(f"/api/projects/{pid}/tracks/edits/undo")
    assert r_undo.status_code == 200
    removed_op = r_undo.json()["removed"]
    assert removed_op["op"] == "split"

    # Redo via PUT /tracks/edits
    r_redo = client.put(
        f"/api/projects/{pid}/tracks/edits",
        json={"operations": [removed_op]},
    )
    assert r_redo.status_code == 200
    assert {t["track_id"] for t in r_redo.json()["index"]["tracks"]} == {1, 2, 3}

    # 2. Upload multi-reference photo set
    img = np.full((160, 160, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    r_ref = client.post(
        f"/api/projects/{pid}/references",
        data={"name": "Actor A", "analyze": "true"},
        files=[
            ("files", ("a1.png", io.BytesIO(buf.tobytes()), "image/png")),
            ("files", ("a2.png", io.BytesIO(buf.tobytes()), "image/png")),
        ],
    )
    assert r_ref.status_code == 201
    ref_id = r_ref.json()["ref_set_id"]
    assert r_ref.json()["accepted_count"] == 2

    # 3. Queue Stage 2 swap job + Stage 2B faceset export job for Colab
    r_swap = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage2_swap",
            "target": "colab",
            "stage2_config": {"enhancer_backend": "gfpgan", "enhancer_blend": 0.7, "use_occlusion_mask": True},
            "swap_assignments": [
                {"track_id": 1, "enabled": True, "mode": "reference_set", "ref_set_id": ref_id}
            ],
        },
    )
    assert r_swap.status_code == 201
    assert r_swap.json()["status"] == "pending"

    r_fs = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "export_faceset",
            "target": "colab",
            "faceset_config": {"image_size": 512},
        },
    )
    assert r_fs.status_code == 201
    assert len(client.get(f"/api/jobs?project_id={pid}").json()["jobs"]) == 2


