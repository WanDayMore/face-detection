"""V5 End-to-End FastAPI Voice Studio Regression: Library -> Train -> Stems -> Mimic/Mic -> Approval Gate -> Lossless Dubbed MP4."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from face_pipeline.storage.schemas import VideoMetadata
from face_pipeline.voice.pipeline import VoicePipelineRunner
from server.app import create_app
from tests.test_v5_voice_core import (
    _make_tone_wav,
    _StubVoiceEngine,
    make_synthetic_av_mp4,
)


def test_v5_voice_studio_api_e2e_with_mandatory_approval_gate(tmp_path: Path):
    app = create_app(
        workspace_root=tmp_path,
        voice_runner_factory=lambda ws: VoicePipelineRunner(ws, device="cpu", custom_engine=_StubVoiceEngine()),
    )
    ws = app.state.pipeline.ws
    client = TestClient(app)

    # 1. Seed a project with a real audio-bearing MP4
    raw_mp4 = make_synthetic_av_mp4(tmp_path / "_seed.mp4", duration_sec=1.2, fps=24)
    proj = ws.create_project(
        name="Dubbing E2E",
        video_meta=VideoMetadata(
            filename="scene.mp4",
            relative_path="source/scene.mp4",
            width=128,
            height=128,
            fps=24.0,
            frame_count=29,
            duration_sec=1.2,
            has_audio=True,
        ),
    )
    (ws.source_dir(proj.project_id) / "scene.mp4").write_bytes(raw_mp4.read_bytes())

    # 2. Upload reference voice clip into Shared Voice Library
    ref_wav = _make_tone_wav(tmp_path / "ref_voice.wav", freq_hz=280.0, duration_sec=1.5)
    create_res = client.post(
        "/api/voice-library",
        data={"name": "Lead Actress Voice", "engine": "rvc_v2"},
        files=[("files", ("ref_voice.wav", ref_wav.read_bytes(), "audio/wav"))],
    )
    assert create_res.status_code == 201
    voice = create_res.json()
    vid = voice["voice_id"]
    assert voice["status"] == "draft"
    assert client.get(f"/api/voice-library/{vid}/audio/reference").status_code == 200

    # 3. Train voice via local background worker & wait for completion
    train_res = client.post(
        f"/api/voice-library/{vid}/train",
        json={"engine": "rvc_v2", "total_epochs": 50, "separate_vocals_first": False, "target": "local", "auto_run_local": True},
    )
    assert train_res.status_code == 201
    for _ in range(40):
        vlist = client.get("/api/voice-library").json()["voices"]
        cur = next(v for v in vlist if v["voice_id"] == vid)
        if cur["status"] in {"ready", "failed"}:
            break
        time.sleep(0.1)
    assert cur["status"] == "ready"
    assert cur["pth_rel_path"] is not None

    # 4. Separate stems & detect speakers (sync local)
    stems_res = client.post(
        f"/api/projects/{proj.project_id}/voice/stems/prepare",
        json={"target": "local", "sync": True},
    )
    assert stems_res.status_code == 201
    assert stems_res.json()["stems"]["vocals_rel_path"] is not None

    # 5. Upload a simulated mic recording (Mode 2)
    mic_wav = _make_tone_wav(tmp_path / "mic_line.wav", freq_hz=420.0, duration_sec=0.8)
    rec_res = client.post(
        f"/api/projects/{proj.project_id}/voice/recordings",
        data={"name": "Emotional Line", "source_kind": "mic"},
        files={"file": ("mic_line.wav", mic_wav.read_bytes(), "audio/wav")},
    )
    assert rec_res.status_code == 201
    rec_id = rec_res.json()["recording_id"]

    # 6. Generate Mode 1 (video_mimic) AND Mode 2 (custom_recording) takes
    take1_res = client.post(
        f"/api/projects/{proj.project_id}/voice/takes",
        json={
            "config": {"voice_id": vid, "engine": "rvc_v2", "mode": "video_mimic", "f0_up_key": 2},
            "target": "local",
            "sync": True,
        },
    )
    assert take1_res.status_code == 201
    take1 = take1_res.json()["take"]
    assert take1["approval_status"] == "pending_review"

    take2_res = client.post(
        f"/api/projects/{proj.project_id}/voice/takes",
        json={
            "config": {
                "voice_id": vid,
                "engine": "rvc_v2",
                "mode": "custom_recording",
                "recording_id": rec_id,
                "recording_offset_sec": 0.1,
            },
            "target": "local",
            "sync": True,
        },
    )
    assert take2_res.status_code == 201
    take2_id = take2_res.json()["take"]["take_id"]

    # 7. STRICT APPROVAL GATE: Unapproved take MUST be rejected by /mux (HTTP 400)!
    blocked_mux = client.post(
        f"/api/projects/{proj.project_id}/voice/takes/{take2_id}/mux",
        json={"target_video": "source"},
    )
    assert blocked_mux.status_code == 400
    assert "approved" in blocked_mux.json()["detail"].lower()

    # 8. Local ₱0 remix -> Explicit Approve -> Lossless Mux -> HTTP 206 dubbed video streaming!
    remix_res = client.post(
        f"/api/projects/{proj.project_id}/voice/takes/{take2_id}/remix",
        json={"vocal_gain_db": 2.0, "bgm_gain_db": -4.0, "preserve_bgm": True, "loudness_match": True},
    )
    assert remix_res.status_code == 200
    assert remix_res.json()["approval_status"] == "pending_review"

    approve_res = client.post(
        f"/api/projects/{proj.project_id}/voice/takes/{take2_id}/approval",
        json={"decision": "approved"},
    )
    assert approve_res.status_code == 200
    assert approve_res.json()["take"]["approval_status"] == "approved"
    assert approve_res.json()["project"]["approved_voice_take_id"] == take2_id

    mux_res = client.post(
        f"/api/projects/{proj.project_id}/voice/takes/{take2_id}/mux",
        json={"target_video": "source"},
    )
    assert mux_res.status_code == 200
    assert mux_res.json()["dubbed_output_rel_path"] == "stage2/output_dubbed.mp4"

    # Stream dubbed MP4 via HTTP 206 Byte-Range
    stream_res = client.get(
        f"/api/projects/{proj.project_id}/media/video/dubbed",
        headers={"Range": "bytes=0-1023"},
    )
    assert stream_res.status_code == 206
    assert stream_res.headers["content-range"].startswith("bytes 0-1023/")
