"""V5 Core Voice Studio unit & integration tests (PyAV audio I/O, speaker mask, muxer, RVC v2 & Seed-VC v2)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import av
import numpy as np

from face_pipeline.storage.schemas import (
    VideoMetadata,
    VoiceConvertConfig,
    VoiceModelMeta,
    VoiceRecordingMeta,
    VoiceTakeMeta,
    VoiceTrainConfig,
)
from face_pipeline.storage.workspace import WorkspaceManager
from face_pipeline.video.writer import mux_audio_into_video
from face_pipeline.voice.audio_io import (
    build_speaker_mask_audio,
    compute_waveform_peaks,
    extract_audio_to_wav,
    mix_converted_audio,
    read_wav_float,
    write_wav_float,
)
from face_pipeline.voice.base import BaseVoiceEngine, VoiceTrainResult
from face_pipeline.voice.pipeline import VoicePipelineRunner
from face_pipeline.voice.rvc_engine import ApplioRVCEngine
from face_pipeline.voice.seed_vc_engine import SeedVCv2Engine


def make_synthetic_av_mp4(path: Path, duration_sec: float = 1.5, fps: int = 24, sr: int = 48000) -> Path:
    """Create a valid H.264 MP4 containing both video frames and a sine-wave AAC stereo audio track."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(4, round(duration_sec * fps))
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = 128
        vstream.height = 128
        vstream.pix_fmt = "yuv420p"

        astream = container.add_stream("aac", rate=sr, layout="stereo")

        for i in range(n_frames):
            img = np.full((128, 128, 3), (30 + (i * 5) % 180, 90, 150), dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        total_samples = round(duration_sec * sr)
        t = np.arange(total_samples, dtype=np.float32) / float(sr)
        wave_l = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        wave_r = (0.35 * np.sin(2.0 * np.pi * 554.0 * t)).astype(np.float32)
        chunk = 1024
        for off in range(0, total_samples, chunk):
            end = min(total_samples, off + chunk)
            arr = np.stack([wave_l[off:end], wave_r[off:end]], axis=0)
            af = av.AudioFrame.from_ndarray(arr, format="fltp", layout="stereo")
            af.sample_rate = sr
            for pkt in astream.encode(af):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    return path


def _make_tone_wav(path: Path, freq_hz: float = 330.0, duration_sec: float = 1.5, sr: int = 48000, amp: float = 0.4) -> Path:
    t = np.arange(round(duration_sec * sr), dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return write_wav_float(path, sig[:, None], sample_rate=sr)


class _StubVoiceEngine(BaseVoiceEngine):
    engine_name = "rvc_v2"

    def train(self, voice_id, dataset_clean_dir, output_dir, config, *, device="cuda", progress_cb=None):
        pth = output_dir / "model.pth"
        idx = output_dir / "model.index"
        ref = output_dir / "reference_clip.wav"
        pth.write_bytes(b"STUB_RVC_PTH")
        idx.write_bytes(b"STUB_FAISS_INDEX")
        wavs = sorted(dataset_clean_dir.glob("*.wav"))
        if wavs:
            ref.write_bytes(wavs[0].read_bytes())
        return VoiceTrainResult(pth_path=pth, index_path=idx, reference_clip_path=ref, epochs_completed=config.total_epochs)

    def convert(self, source_wav, output_wav, voice_meta, voice_dir, config, *, device="cuda", progress_cb=None):
        # Produce deterministic pitch-tagged converted waveform matching source length
        samples, sr = read_wav_float(source_wav)
        write_wav_float(output_wav, samples * 0.85, sample_rate=sr)
        return output_wav


def test_audio_io_extract_waveform_speaker_mask_mix_and_lossless_mux(tmp_path: Path):
    mp4 = make_synthetic_av_mp4(tmp_path / "clip.mp4", duration_sec=1.5, fps=24)
    extracted, dur = extract_audio_to_wav(mp4, tmp_path / "orig.wav", sample_rate=48000, channels=2)
    assert extracted.is_file()
    assert 1.3 <= dur <= 1.7

    peaks = compute_waveform_peaks(extracted, num_bins=50)
    assert len(peaks) == 50
    assert max(peaks) == 1.0

    # Speaker mask keeps [0.4, 1.1] in active and [0..0.4, 1.1..end] in passthrough
    active_w, pass_w = build_speaker_mask_audio(
        extracted,
        [(0.4, 1.1)],
        tmp_path / "active.wav",
        tmp_path / "pass.wav",
        crossfade_ms=25.0,
    )
    a_arr, sr = read_wav_float(active_w)
    p_arr, _ = read_wav_float(pass_w)
    assert float(np.max(np.abs(a_arr[: int(0.2 * sr)]))) < 1e-4  # silent before 0.4s
    assert float(np.max(np.abs(a_arr[int(0.55 * sr) : int(0.95 * sr)]))) > 0.1  # active inside
    assert float(np.max(np.abs(p_arr[int(0.55 * sr) : int(0.95 * sr)]))) < 1e-4  # silent inside active

    # Mix converted vocal + BGM with loudness match & anti-clipping
    bgm_w = _make_tone_wav(tmp_path / "bgm.wav", freq_hz=110.0, duration_sec=1.5, amp=0.5)
    mixed_w, mix_dur = mix_converted_audio(
        active_w,
        tmp_path / "mixed.wav",
        bgm_wav=bgm_w,
        passthrough_vocal_wav=pass_w,
        reference_vocal_wav=active_w,
        vocal_gain_db=4.0,
        bgm_gain_db=-3.0,
        loudness_match=True,
    )
    assert mixed_w.is_file()
    assert mix_dur >= 1.4
    m_arr, _ = read_wav_float(mixed_w)
    assert float(np.max(np.abs(m_arr))) <= 0.92  # soft limiter active

    # Lossless video stream-copy + approved AAC audio mux
    dubbed = mux_audio_into_video(mp4, mixed_w, tmp_path / "dubbed.mp4")
    assert dubbed.is_file()
    with av.open(str(dubbed)) as c:
        assert len(c.streams.video) == 1
        assert len(c.streams.audio) == 1
        assert c.streams.audio[0].codec_context.name == "aac"
        v_count = sum(1 for _ in c.decode(video=0))
        assert v_count == round(1.5 * 24)


def test_applio_rvc_and_seed_vc_engines_with_stubbed_subprocesses(tmp_path: Path):
    fake_py = tmp_path / "voice_python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    # 1. Applio RVC v2 headless CLI sequence
    applio_repo = tmp_path / "Applio"
    applio_repo.mkdir()
    (applio_repo / "core.py").write_text("pass\n", encoding="utf-8")
    ds_dir = tmp_path / "ds_clean"
    ds_dir.mkdir()
    _make_tone_wav(ds_dir / "clip_000.wav", duration_sec=2.0)

    rvc_cmds: list[list[str]] = []

    def _rvc_runner(cmd: list[str], cwd: Path | None) -> subprocess.CompletedProcess[str]:
        rvc_cmds.append(cmd)
        sub = cmd[2]
        if sub == "train":
            mname = cmd[cmd.index("--model_name") + 1]
            logs = applio_repo / "logs" / mname
            logs.mkdir(parents=True, exist_ok=True)
            (logs / f"{mname}.pth").write_bytes(b"RVC_WEIGHTS")
            return subprocess.CompletedProcess(cmd, 0, stdout="Epoch 100\nEpoch 200\n", stderr="")
        if sub == "index":
            mname = cmd[cmd.index("--model_name") + 1]
            logs = applio_repo / "logs" / mname
            (logs / f"added_{mname}.index").write_bytes(b"FAISS_IDX")
            return subprocess.CompletedProcess(cmd, 0, stdout="index ok", stderr="")
        if sub == "infer":
            out_p = Path(cmd[cmd.index("--output_path") + 1])
            _make_tone_wav(out_p, duration_sec=1.0)
            return subprocess.CompletedProcess(cmd, 0, stdout="infer ok", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    rvc = ApplioRVCEngine(voice_python=fake_py, applio_repo=applio_repo, command_runner=_rvc_runner)
    vdir = tmp_path / "voice_rvc"
    vdir.mkdir()
    tr = rvc.train("v1", ds_dir, vdir, VoiceTrainConfig(total_epochs=200), device="cuda")
    assert tr.pth_path and tr.pth_path.is_file()
    assert tr.index_path and tr.index_path.is_file()
    assert tr.epochs_completed == 200
    assert [c[2] for c in rvc_cmds] == ["preprocess", "extract", "train", "index"]

    vmeta = VoiceModelMeta(voice_id="v1", name="Hero", engine="rvc_v2", status="ready")
    out_wav = rvc.convert(
        ds_dir / "clip_000.wav",
        tmp_path / "rvc_out.wav",
        vmeta,
        vdir,
        VoiceConvertConfig(voice_id="v1", engine="rvc_v2", f0_up_key=4, index_rate=0.8),
    )
    assert out_wav.is_file()
    assert "--pitch" in rvc_cmds[-1] and "4" in rvc_cmds[-1]

    # 2. Seed-VC v2 companion engine
    seed_repo = tmp_path / "seed-vc"
    seed_repo.mkdir()
    (seed_repo / "inference_v2.py").write_text("pass\n", encoding="utf-8")
    seed_cmds: list[list[str]] = []

    def _seed_runner(cmd: list[str], cwd: Path | None) -> subprocess.CompletedProcess[str]:
        seed_cmds.append(cmd)
        out_dir = Path(cmd[cmd.index("--output") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        _make_tone_wav(out_dir / "vc_result.wav", duration_sec=1.0)
        return subprocess.CompletedProcess(cmd, 0, stdout="done", stderr="")

    seed = SeedVCv2Engine(voice_python=fake_py, seed_vc_repo=seed_repo, command_runner=_seed_runner)
    sdir = tmp_path / "voice_seed"
    sdir.mkdir()
    str_res = seed.train("v_seed", ds_dir, sdir, VoiceTrainConfig(engine="seed_vc_v2"))
    assert str_res.reference_clip_path and str_res.reference_clip_path.is_file()
    seed_out = seed.convert(
        ds_dir / "clip_000.wav",
        tmp_path / "seed_out.wav",
        VoiceModelMeta(voice_id="v_seed", name="ShortClip", engine="seed_vc_v2", status="ready"),
        sdir,
        VoiceConvertConfig(voice_id="v_seed", engine="seed_vc_v2", seed_vc_diffusion_steps=30, f0_up_key=-2),
    )
    assert seed_out.is_file()
    assert "--diffusion-steps" in seed_cmds[-1] and "30" in seed_cmds[-1]


def test_voice_pipeline_runner_full_flow_and_local_remix(tmp_path: Path):
    ws = WorkspaceManager(tmp_path)
    src_mp4 = make_synthetic_av_mp4(tmp_path / "_raw.mp4", duration_sec=1.2)
    proj = ws.create_project(
        name="Voice Test",
        video_meta=VideoMetadata(
            filename="clip.mp4",
            relative_path="source/clip.mp4",
            width=128,
            height=128,
            fps=24.0,
            frame_count=29,
            duration_sec=1.2,
            has_audio=True,
        ),
    )
    (ws.source_dir(proj.project_id) / "clip.mp4").write_bytes(src_mp4.read_bytes())

    # Seed reference voice profile in Shared Voice Library
    vmeta = VoiceModelMeta(voice_id="voice_demo", name="Demo Speaker", engine="rvc_v2")
    ws.save_voice_model(vmeta)
    raw_dir = ws.voice_model_dir("voice_demo") / "dataset_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _make_tone_wav(raw_dir / "ref_01.wav", freq_hz=260.0, duration_sec=1.2)

    runner = VoicePipelineRunner(ws, device="cpu", custom_engine=_StubVoiceEngine())
    trained = runner.train_voice("voice_demo", VoiceTrainConfig(total_epochs=50, separate_vocals_first=False))
    assert trained.status == "ready"
    assert trained.pth_rel_path is not None

    # Prepare stems + convert video_mimic take
    stems = runner.prepare_video_stems(proj.project_id)
    assert stems.vocals_rel_path is not None
    assert len(stems.speakers) >= 1

    cfg_mimic = VoiceConvertConfig(voice_id="voice_demo", mode="video_mimic", engine="rvc_v2")
    ws.save_voice_take(
        VoiceTakeMeta(take_id="take_mimic", project_id=proj.project_id, voice_id="voice_demo", voice_name="Demo", config=cfg_mimic)
    )
    t_mimic = runner.convert_take(proj.project_id, "take_mimic")
    assert t_mimic.status == "completed"
    assert t_mimic.approval_status == "pending_review"
    assert t_mimic.mixed_audio_rel_path is not None

    # Local ₱0 remix updates gain and keeps approval_status at pending_review
    t_mimic.approval_status = "approved"
    ws.save_voice_take(t_mimic)
    remixed = runner.remix_take_local(
        proj.project_id,
        "take_mimic",
        vocal_gain_db=3.0,
        bgm_gain_db=-6.0,
        preserve_bgm=True,
        loudness_match=True,
    )
    assert remixed.config.vocal_gain_db == 3.0
    assert remixed.approval_status == "pending_review"

    # Mode 2: Custom recording imitation
    rec_wav = ws.voice_recordings_dir(proj.project_id) / "rec_1.wav"
    rec_wav.parent.mkdir(parents=True, exist_ok=True)
    _make_tone_wav(rec_wav, freq_hz=500.0, duration_sec=0.8)
    ws.save_voice_recording(
        VoiceRecordingMeta(
            recording_id="rec_1",
            project_id=proj.project_id,
            name="Custom Shout",
            source_kind="mic",
            wav_rel_path="voice/recordings/rec_1.wav",
            duration_sec=0.8,
        )
    )
    cfg_rec = VoiceConvertConfig(
        voice_id="voice_demo",
        mode="custom_recording",
        recording_id="rec_1",
        recording_offset_sec=0.2,
    )
    ws.save_voice_take(
        VoiceTakeMeta(
            take_id="take_rec",
            project_id=proj.project_id,
            voice_id="voice_demo",
            voice_name="Demo",
            mode="custom_recording",
            config=cfg_rec,
        )
    )
    t_rec = runner.convert_take(proj.project_id, "take_rec")
    assert t_rec.status == "completed"
    assert t_rec.mixed_audio_rel_path is not None
