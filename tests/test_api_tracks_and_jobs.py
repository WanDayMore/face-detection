"""Phase 4.2 tests: HTTP 206 Byte-Range streaming, windowed tracks, edits/undo, jobs & SSE."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import create_app
from server.routes.media import parse_byte_range
from tests.test_stage1_pipeline import _StubDetector
from tests.test_stage2_pipeline import _MockSwapper


def test_parse_byte_range_unit():
    assert parse_byte_range("bytes=0-1023", 4096) == (0, 1023)
    assert parse_byte_range("bytes=100-", 500) == (100, 499)
    assert parse_byte_range("bytes=-128", 500) == (372, 499)
    assert parse_byte_range("bytes=0-999999", 500) == (0, 499)


def test_end_to_end_api_media_tracks_edits_and_jobs(synthetic_video: Path, tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(
        workspace_root=ws_dir,
        detector_factory=lambda _reg: _StubDetector(),
        swapper_factory=_MockSwapper,
    )
    client = TestClient(app)

    # 1. Create project
    r_proj = client.post(
        "/api/projects/from-path",
        json={"video_path": str(synthetic_video), "name": "RangeAndJobsTest"},
    )
    assert r_proj.status_code == 201
    pid = r_proj.json()["project_id"]

    # 2. HTTP 206 Byte-Range streaming smoke test on source video
    r_206 = client.get(
        f"/api/projects/{pid}/media/video/source",
        headers={"Range": "bytes=0-1023"},
    )
    assert r_206.status_code == 206
    assert r_206.headers["accept-ranges"] == "bytes"
    assert r_206.headers["content-range"].startswith("bytes 0-1023/")
    assert len(r_206.content) == 1024

    # Out-of-bounds range returns 416
    r_416 = client.get(
        f"/api/projects/{pid}/media/video/source",
        headers={"Range": "bytes=99999999-"},
    )
    assert r_416.status_code == 416

    # 3. Enqueue local Stage 1 job and wait for background completion
    r_job1 = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage1_track",
            "target": "local",
            "stage1_config": {"chunk_frames": 30, "render_annotated_qa": True},
        },
    )
    assert r_job1.status_code == 201
    job1_id = r_job1.json()["job_id"]

    deadline = time.time() + 20.0
    job1_status = None
    while time.time() < deadline:
        cur = client.get(f"/api/jobs/{job1_id}").json()
        job1_status = cur["status"]
        if job1_status in ("completed", "failed"):
            break
        time.sleep(0.15)
    assert job1_status == "completed"

    # QA video should now stream with HTTP 206 too!
    r_qa_206 = client.get(
        f"/api/projects/{pid}/media/video/qa",
        headers={"Range": "bytes=0-511"},
    )
    assert r_qa_206.status_code == 206
    assert len(r_qa_206.content) == 512

    # 4. Fetch resolved tracks & thumbnail asset
    r_tracks = client.get(f"/api/projects/{pid}/tracks")
    assert r_tracks.status_code == 200
    tracks = r_tracks.json()["index"]["tracks"]
    assert len(tracks) == 2
    thumb_rel = tracks[0]["thumbnail_rel_path"]
    assert thumb_rel is not None
    r_thumb = client.get(f"/api/projects/{pid}/media/file/{thumb_rel}")
    assert r_thumb.status_code == 200
    assert len(r_thumb.content) > 100

    # 5. Apply rename + merge edits via API and verify windowed live detections reflect edits immediately
    r_ren = client.post(
        f"/api/projects/{pid}/tracks/edits",
        json={"op": "rename", "track_id": 1, "label": "Speaker A"},
    )
    assert r_ren.status_code == 200
    r_merge = client.post(
        f"/api/projects/{pid}/tracks/edits",
        json={"op": "merge", "source_track_ids": [2], "target_track_id": 1},
    )
    assert r_merge.status_code == 200
    assert len(r_merge.json()["index"]["tracks"]) == 1
    assert r_merge.json()["index"]["tracks"][0]["label"] == "Speaker A"

    r_win = client.get(f"/api/projects/{pid}/tracks/frames?start_frame=0&end_frame=15")
    assert r_win.status_code == 200
    win_data = r_win.json()
    assert len(win_data["frames"]) == 16
    assert win_data["labels"]["1"] == "Speaker A"
    assert all(f["track_id"] == 1 for frame in win_data["frames"] for f in frame["faces"])

    # Undo merge -> restores 2 tracks
    r_undo = client.post(f"/api/projects/{pid}/tracks/edits/undo")
    assert r_undo.status_code == 200
    assert r_undo.json()["removed"]["op"] == "merge"
    assert len(r_undo.json()["index"]["tracks"]) == 2

    # 6. Invalid Stage 2 job (missing or nonexistent ref_set_id) is rejected upfront with HTTP 400
    r_bad_missing = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage2_swap",
            "target": "colab",
            "swap_assignments": [
                {"track_id": 1, "enabled": True, "mode": "reference_set", "ref_set_id": None}
            ],
        },
    )
    assert r_bad_missing.status_code == 400
    assert "Reference Photo Set" in r_bad_missing.json()["detail"]

    r_bad_nonexistent = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage2_swap",
            "target": "colab",
            "swap_assignments": [
                {"track_id": 1, "enabled": True, "mode": "reference_set", "ref_set_id": "ref_missing"}
            ],
        },
    )
    assert r_bad_nonexistent.status_code == 400

    # Seed valid reference set, then queue Colab Stage 2 job and test SSE + cancel
    from face_pipeline.storage import ReferenceSetMeta

    app.state.pipeline.ws.ref_set_dir(pid, "ref_demo").mkdir(parents=True, exist_ok=True)
    app.state.pipeline.ws.save_reference_set(
        pid,
        ReferenceSetMeta(
            ref_set_id="ref_demo",
            name="DemoRef",
            photo_count=1,
            accepted_count=1,
            centroid_embedding=[0.04] * 512,
        ),
    )
    r_job2 = client.post(
        "/api/jobs",
        json={
            "project_id": pid,
            "job_type": "stage2_swap",
            "target": "colab",
            "swap_assignments": [
                {"track_id": 1, "enabled": True, "mode": "reference_set", "ref_set_id": "ref_demo"}
            ],
        },
    )
    assert r_job2.status_code == 201
    job2_id = r_job2.json()["job_id"]
    assert r_job2.json()["status"] == "pending"

    # SSE progress stream returns valid `data: {...}` snapshot
    r_sse = client.get(f"/api/jobs/events/stream?project_id={pid}&max_events=1")
    assert r_sse.status_code == 200
    assert "text/event-stream" in r_sse.headers["content-type"]
    data_line = next(line for line in r_sse.text.splitlines() if line.startswith("data: "))
    sse_payload = json.loads(data_line[len("data: ") :])
    assert len(sse_payload["jobs"]) == 2

    # Cancel pending Colab job
    r_cancel = client.post(f"/api/jobs/{job2_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == "cancelled"
