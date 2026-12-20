"""Phase 4.1 tests: FastAPI health, workspace switching, project CRUD, and reference photo sets."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from server.app import create_app
from tests.test_stage1_pipeline import _StubDetector


def _make_png_bytes(seed_color: int) -> bytes:
    img = np.full((180, 180, 3), seed_color, dtype=np.uint8)
    cv2.circle(img, (90, 90), 40, (240, 240, 240), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_workspace_switch_and_404s(tmp_path: Path):
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    app = create_app(workspace_root=ws1, detector_factory=lambda _reg: _StubDetector())
    client = TestClient(app)

    # Smoke: /api/health, /api/workspace, /api/projects
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    assert Path(r_ws.json()["root"]) == ws1.resolve()
    assert r_ws.json()["colab_online"] is False
    assert any(m["key"] == "buffalo_l" for m in r_ws.json()["models"])
    assert any(b["name"] == "inswapper_128" for b in r_ws.json()["swapper_backends"])

    assert client.get("/api/projects").json()["projects"] == []

    # Switch workspace root dynamically
    r_sw = client.put("/api/workspace", json={"root": str(ws2)})
    assert r_sw.status_code == 200
    assert Path(r_sw.json()["root"]) == ws2.resolve()
    assert (ws2 / "models_cache").is_dir()

    # Invalid workspace path (file instead of directory) returns 400
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    assert client.put("/api/workspace", json={"root": str(not_a_dir)}).status_code == 400

    # Unknown model & unknown project return 404
    assert client.post("/api/workspace/models/unknown_key/download").status_code == 404
    assert client.get("/api/projects/does_not_exist").status_code == 404
    assert client.delete("/api/projects/does_not_exist").status_code == 404


def test_project_crud_and_reference_set_integration(synthetic_video: Path, tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(workspace_root=ws_dir, detector_factory=lambda _reg: _StubDetector())
    client = TestClient(app)

    # 1. Create project from local/Drive video path
    r_create = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "StudioClip", "copy_into_workspace": True},
    )
    assert r_create.status_code == 201
    proj = r_create.json()
    pid = proj["project_id"]
    assert proj["name"] == "StudioClip"
    assert proj["video"]["frame_count"] == 60
    assert proj["video"]["has_audio"] is True
    assert (ws_dir / "projects" / pid / "project.json").is_file()
    assert (ws_dir / "projects" / pid / "source" / synthetic_video.name).is_file()

    # 2. Create second project via multipart upload
    with open(synthetic_video, "rb") as fh:
        r_up = client.post(
            "/api/projects/upload",
            data={"name": "UploadedClip"},
            files={"file": ("uploaded.mp4", fh, "video/mp4")},
        )
    assert r_up.status_code == 201
    pid2 = r_up.json()["project_id"]
    assert len(client.get("/api/projects").json()["projects"]) == 2

    # 3. PATCH project metadata
    r_patch = client.patch(f"/api/projects/{pid}", json={"notes": "Two speakers, check cut at 1.5s"})
    assert r_patch.status_code == 200
    assert r_patch.json()["notes"] == "Two speakers, check cut at 1.5s"

    # 4. Upload a multi-photo reference set & verify fused centroid persisted to meta.json
    p1 = _make_png_bytes(80)
    p2 = _make_png_bytes(100)
    p3 = _make_png_bytes(120)
    r_ref = client.post(
        f"/api/projects/{pid}/references",
        data={"name": "Alice Photos", "analyze": "true"},
        files=[
            ("files", ("alice1.png", io.BytesIO(p1), "image/png")),
            ("files", ("alice2.png", io.BytesIO(p2), "image/png")),
            ("files", ("alice3.png", io.BytesIO(p3), "image/png")),
        ],
    )
    assert r_ref.status_code == 201
    ref_data = r_ref.json()
    ref_id = ref_data["ref_set_id"]
    assert ref_data["photo_count"] == 3
    assert ref_data["accepted_count"] == 3
    assert ref_data["centroid_embedding"] is not None
    assert len(ref_data["centroid_embedding"]) == 512
    assert (ws_dir / "projects" / pid / "source" / "references" / ref_id / "meta.json").is_file()

    # Re-analyze endpoint works cleanly
    r_re = client.post(f"/api/projects/{pid}/references/{ref_id}/analyze")
    assert r_re.status_code == 200
    assert r_re.json()["accepted_count"] == 3

    # GET project reflects reference set
    r_get = client.get(f"/api/projects/{pid}")
    assert r_get.status_code == 200
    assert len(r_get.json()["reference_sets"]) == 1

    # Delete reference set and second project
    assert client.delete(f"/api/projects/{pid}/references/{ref_id}").status_code == 200
    assert client.get(f"/api/projects/{pid}/references").json()["reference_sets"] == []
    assert client.delete(f"/api/projects/{pid2}").status_code == 200
    assert len(client.get("/api/projects").json()["projects"]) == 1
