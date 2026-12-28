"""Multi-speaker VAD + ECAPA-TDNN clustering (zero HF auth tokens) with deterministic energy-VAD fallback."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import numpy as np

from face_pipeline.storage.schemas import SpeakerClusterSummary, SpeakerSegment

from .audio_io import read_wav_float, write_wav_float
from .runtime import CommandRunner, default_voice_command_runner, discover_voice_runtime

logger = logging.getLogger(__name__)


def _build_ecapa_diarize_script() -> str:
    """Self-contained Silero VAD + SpeechBrain ECAPA-TDNN speaker clustering script (Apache 2.0, zero HF tokens)."""
    return """
import json, pathlib, sys
import numpy as np
import torch
import torchaudio
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

in_wav, out_json, cache_dir = sys.argv[1:4]
wav, sr = torchaudio.load(in_wav)
if wav.shape[0] > 1:
    wav = wav.mean(dim=0, keepdim=True)
if sr != 16000:
    wav = torchaudio.functional.resample(wav, sr, 16000)
    sr = 16000
mono = wav.squeeze(0)

# 1. Silero VAD speech timestamps
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    trust_repo=True,
    verbose=False,
)
get_speech_timestamps = vad_utils[0]
speech_ts = get_speech_timestamps(mono, vad_model, sampling_rate=16000, min_speech_duration_ms=350, min_silence_duration_ms=250)
if not speech_ts:
    pathlib.Path(out_json).write_text(json.dumps({"segments": []}), encoding="utf-8")
    sys.exit(0)

# 2. SpeechBrain ECAPA-TDNN embeddings per speech segment
from speechbrain.inference.speaker import EncoderClassifier
device = "cuda" if torch.cuda.is_available() else "cpu"
enc = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=str(pathlib.Path(cache_dir) / "ecapa_voxceleb"),
    run_opts={"device": device},
)

segs = []
embs = []
for item in speech_ts:
    s = int(item["start"])
    e = int(item["end"])
    chunk = mono[s:e]
    if chunk.numel() < 4800:
        continue
    with torch.no_grad():
        emb = enc.encode_batch(chunk.unsqueeze(0).to(device)).squeeze().cpu().numpy()
    norm = float(np.linalg.norm(emb)) + 1e-8
    embs.append(emb / norm)
    segs.append({"start_sec": round(s / 16000.0, 3), "end_sec": round(e / 16000.0, 3)})

if not segs:
    pathlib.Path(out_json).write_text(json.dumps({"segments": []}), encoding="utf-8")
    sys.exit(0)

X = np.stack(embs, axis=0)
labels = np.zeros(len(segs), dtype=int)
if len(segs) >= 4:
    best_k = 1
    best_score = 0.28  # Minimum separation threshold to declare 2+ distinct speakers
    for k in range(2, min(4, len(segs)) + 1):
        try:
            cand = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X)
            if len(set(cand)) < 2:
                continue
            sc = float(silhouette_score(X, cand, metric="cosine"))
            if sc > best_score:
                best_score = sc
                best_k = k
                labels = cand
        except Exception:
            continue

out = []
for seg, lab in zip(segs, labels):
    out.append({"speaker_id": f"spk_{int(lab) + 1}", "start_sec": seg["start_sec"], "end_sec": seg["end_sec"]})
pathlib.Path(out_json).write_text(json.dumps({"segments": out}), encoding="utf-8")
"""


def _energy_vad_segments(
    samples: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 30.0,
    min_speech_sec: float = 0.30,
    min_silence_sec: float = 0.30,
) -> list[SpeakerSegment]:
    """Deterministic zero-dependency energy VAD fallback (single speaker `spk_1`) for CPU/offline tests."""
    if samples.shape[0] == 0:
        return []
    mono = np.mean(np.abs(samples), axis=1)
    hop = max(1, round((frame_ms / 1000.0) * sr))
    n_frames = max(1, mono.shape[0] // hop)
    rms = np.array(
        [float(np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2) + 1e-12)) for i in range(n_frames)],
        dtype=np.float32,
    )
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 1e-4:
        return []
    thresh = max(0.008, peak * 0.14)
    active = rms >= thresh

    raw_spans: list[tuple[float, float]] = []
    in_seg = False
    seg_s = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            seg_s = i
            in_seg = True
        elif not flag and in_seg:
            raw_spans.append((seg_s * hop / sr, i * hop / sr))
            in_seg = False
    if in_seg:
        raw_spans.append((seg_s * hop / sr, mono.shape[0] / sr))

    # Merge nearby spans across short pauses
    merged: list[tuple[float, float]] = []
    for s, e in raw_spans:
        if merged and (s - merged[-1][1]) <= min_silence_sec:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    return [
        SpeakerSegment(speaker_id="spk_1", start_sec=round(s, 3), end_sec=round(e, 3))
        for s, e in merged
        if (e - s) >= min_speech_sec
    ]


def diarize_vocals_wav(
    vocals_wav: Path | str,
    samples_output_dir: Path | str,
    *,
    rel_prefix: str = "voice/stems",
    models_cache_dir: Path | None = None,
    voice_python: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> list[SpeakerClusterSummary]:
    """Detect speech segments, cluster speakers (Silero VAD + ECAPA-TDNN), and export audition WAV samples."""
    in_p = Path(vocals_wav)
    out_dir = Path(samples_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, sr = read_wav_float(in_p)

    segments: list[SpeakerSegment] = []
    py_bin = voice_python or discover_voice_runtime().python_bin
    runner = command_runner or default_voice_command_runner
    cache_dir = (models_cache_dir / "voice" / "diarizer") if models_cache_dir else (out_dir / "_diar_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if py_bin is not None and py_bin.is_file():
        with tempfile.TemporaryDirectory(prefix="fp_diar_") as tmpdir:
            out_json = Path(tmpdir) / "segments.json"
            res = runner(
                [str(py_bin), "-c", _build_ecapa_diarize_script(), str(in_p), str(out_json), str(cache_dir)],
                None,
            )
            if res.returncode == 0 and out_json.is_file():
                try:
                    raw = json.loads(out_json.read_text(encoding="utf-8"))
                    segments = [SpeakerSegment(**item) for item in raw.get("segments", [])]
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    logger.warning("Failed to parse diarizer output (%s); falling back to energy VAD.", exc)
            else:
                logger.debug("Neural diarizer skipped (rc=%s); using deterministic energy VAD.", res.returncode)

    if not segments:
        segments = _energy_vad_segments(samples, sr)

    if not segments:
        return []

    by_spk: dict[str, list[SpeakerSegment]] = {}
    for seg in segments:
        by_spk.setdefault(seg.speaker_id, []).append(seg)

    # Sort speakers by total speech duration descending and assign clean Speaker 1, Speaker 2 labels
    ordered_ids = sorted(
        by_spk.keys(),
        key=lambda sid: sum(max(0.0, s.end_sec - s.start_sec) for s in by_spk[sid]),
        reverse=True,
    )
    summaries: list[SpeakerClusterSummary] = []
    for idx, old_sid in enumerate(ordered_ids, start=1):
        norm_sid = f"spk_{idx}"
        segs = sorted(by_spk[old_sid], key=lambda s: s.start_sec)
        norm_segs = [
            SpeakerSegment(speaker_id=norm_sid, start_sec=s.start_sec, end_sec=s.end_sec) for s in segs
        ]
        total_sec = round(sum(max(0.0, s.end_sec - s.start_sec) for s in norm_segs), 3)

        # Export up to 6 seconds of the speaker's longest segment as an audition sample
        best_seg = max(norm_segs, key=lambda s: s.end_sec - s.start_sec)
        s_idx = max(0, min(samples.shape[0], round(best_seg.start_sec * sr)))
        e_idx = max(s_idx, min(samples.shape[0], round(min(best_seg.end_sec, best_seg.start_sec + 6.0) * sr)))
        sample_rel: str | None = None
        if e_idx > s_idx:
            sample_name = f"speaker_{idx}_sample.wav"
            write_wav_float(out_dir / sample_name, samples[s_idx:e_idx], sample_rate=sr)
            sample_rel = f"{rel_prefix.rstrip('/')}/{sample_name}"

        summaries.append(
            SpeakerClusterSummary(
                speaker_id=norm_sid,
                label=f"Speaker {idx}",
                total_sec=total_sec,
                segment_count=len(norm_segs),
                sample_rel_path=sample_rel,
                segments=norm_segs,
            )
        )
    return summaries
