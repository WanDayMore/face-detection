"""Pure PyAV + NumPy/SciPy audio extraction, waveform peaks, speaker masking & loudness-matched mixing."""

from __future__ import annotations

import os
import wave
from pathlib import Path

import av
import numpy as np

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm", ".aac", ".opus", ".wma"}


def read_wav_float(wav_path: Path | str) -> tuple[np.ndarray, int]:
    """Read PCM-16/24/32 WAV into float32 array of shape `(num_samples, channels)` in `[-1.0, 1.0]`."""
    p = Path(wav_path)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if nframes == 0:
        return np.zeros((0, max(1, nch)), dtype=np.float32), sr

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        # Fallback through PyAV for 24-bit or IEEE float WAVs
        return decode_audio_float(p)

    return data.reshape(-1, nch), sr


def write_wav_float(wav_path: Path | str, samples: np.ndarray, sample_rate: int = 48000) -> Path:
    """Atomically write float32 audio `[-1.0, 1.0]` of shape `(N,)` or `(N, C)` as PCM-16 WAV."""
    dest = Path(wav_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    nch = arr.shape[1]
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)

    tmp = dest.with_suffix(".wav.tmp")
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(nch)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dest


def decode_audio_float(
    src_path: Path | str,
    *,
    sample_rate: int = 48000,
    channels: int = 1,
) -> tuple[np.ndarray, int]:
    """Decode any audio or video container (MP4/MKV/WEBM/MP3/M4A/FLAC/WAV) into `(N, C)` float32."""
    p = Path(src_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio/video source missing: {p}")

    layout = "stereo" if channels >= 2 else "mono"
    nch = 2 if channels >= 2 else 1
    resampler = av.AudioResampler(format="flt", layout=layout, rate=sample_rate)
    chunks: list[np.ndarray] = []

    with av.open(str(p)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in: {p.name}")
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            frame.pts = None
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray()
                # Packed `flt` returns shape (1, samples * nch)
                flat = arr.reshape(-1).astype(np.float32)
                if flat.size >= nch:
                    chunks.append(flat[: (flat.size // nch) * nch].reshape(-1, nch))
        for rframe in resampler.resample(None):
            arr = rframe.to_ndarray()
            flat = arr.reshape(-1).astype(np.float32)
            if flat.size >= nch:
                chunks.append(flat[: (flat.size // nch) * nch].reshape(-1, nch))

    if not chunks:
        return np.zeros((0, nch), dtype=np.float32), sample_rate
    return np.concatenate(chunks, axis=0), sample_rate


def extract_audio_to_wav(
    src_path: Path | str,
    dest_wav: Path | str,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
) -> tuple[Path, float]:
    """Extract and normalize any media file's audio stream into a clean PCM-16 WAV and return `(path, duration_sec)`."""
    samples, sr = decode_audio_float(src_path, sample_rate=sample_rate, channels=channels)
    out = write_wav_float(dest_wav, samples, sample_rate=sr)
    dur = float(samples.shape[0]) / float(max(1, sr))
    return out, round(dur, 3)


def probe_audio_duration_sec(path: Path | str) -> float:
    """Return audio duration in seconds without decoding full waveform if WAV."""
    p = Path(path)
    if not p.is_file():
        return 0.0
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                return round(float(wf.getnframes()) / float(max(1, sr)), 3)
        except wave.Error:
            pass
    try:
        with av.open(str(p)) as container:
            if container.duration:
                return round(float(container.duration) / float(av.time_base), 3)
            if container.streams.audio:
                st = container.streams.audio[0]
                if st.duration and st.time_base:
                    return round(float(st.duration * st.time_base), 3)
    except (av.AVError, OSError):
        pass
    return 0.0


def compute_waveform_peaks(wav_path: Path | str, num_bins: int = 200) -> list[float]:
    """Compute normalized `[0.0, 1.0]` peak amplitude envelope for React canvas waveform display."""
    samples, _ = read_wav_float(wav_path)
    if samples.shape[0] == 0 or num_bins <= 0:
        return []
    mono = np.mean(np.abs(samples), axis=1)
    n = mono.shape[0]
    bins = min(num_bins, n)
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    peaks = [float(np.max(mono[edges[i] : max(edges[i] + 1, edges[i + 1])])) for i in range(bins)]
    max_p = max(peaks) if peaks else 0.0
    if max_p > 1e-6:
        peaks = [round(min(1.0, v / max_p), 4) for v in peaks]
    else:
        peaks = [0.0 for _ in peaks]
    return peaks


def _match_channels(arr: np.ndarray, target_ch: int) -> np.ndarray:
    if arr.shape[1] == target_ch:
        return arr
    if arr.shape[1] == 1 and target_ch == 2:
        return np.repeat(arr, 2, axis=1)
    if arr.shape[1] >= 2 and target_ch == 1:
        return np.mean(arr[:, :2], axis=1, keepdims=True)
    return arr[:, :target_ch]


def _resample_linear(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or arr.shape[0] == 0:
        return arr
    n_out = max(1, round(arr.shape[0] * (float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    out = np.empty((n_out, arr.shape[1]), dtype=np.float32)
    for c in range(arr.shape[1]):
        out[:, c] = np.interp(x_new, x_old, arr[:, c]).astype(np.float32)
    return out


def build_speaker_mask_audio(
    vocals_wav: Path | str,
    selected_ranges: list[tuple[float, float]],
    active_out_wav: Path | str,
    passthrough_out_wav: Path | str,
    *,
    crossfade_ms: float = 30.0,
) -> tuple[Path, Path]:
    """Split `vocals_wav` into `(active_to_convert, passthrough_other_speakers)` with smooth cosine crossfades."""
    samples, sr = read_wav_float(vocals_wav)
    n = samples.shape[0]
    mask = np.zeros(n, dtype=np.float32)
    fade_n = max(1, round((crossfade_ms / 1000.0) * sr))

    for start_s, end_s in selected_ranges:
        s_idx = max(0, min(n, round(start_s * sr)))
        e_idx = max(s_idx, min(n, round(end_s * sr)))
        if e_idx <= s_idx:
            continue
        seg = np.ones(e_idx - s_idx, dtype=np.float32)
        fn = min(fade_n, seg.shape[0] // 2)
        if fn > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
            seg[:fn] *= ramp
            seg[-fn:] *= ramp[::-1]
        mask[s_idx:e_idx] = np.maximum(mask[s_idx:e_idx], seg)

    active = samples * mask[:, None]
    passthrough = samples * (1.0 - mask[:, None])
    return (
        write_wav_float(active_out_wav, active, sample_rate=sr),
        write_wav_float(passthrough_out_wav, passthrough, sample_rate=sr),
    )


def _active_rms(samples: np.ndarray, floor: float = 0.008) -> float:
    if samples.shape[0] == 0:
        return 0.0
    mono = np.mean(np.abs(samples), axis=1)
    voiced = mono[mono > floor]
    if voiced.size < 64:
        voiced = mono
    return float(np.sqrt(np.mean(voiced * voiced) + 1e-12))


def mix_converted_audio(
    converted_vocal_wav: Path | str,
    out_wav: Path | str,
    *,
    bgm_wav: Path | str | None = None,
    passthrough_vocal_wav: Path | str | None = None,
    reference_vocal_wav: Path | str | None = None,
    vocal_gain_db: float = 0.0,
    bgm_gain_db: float = 0.0,
    offset_sec: float = 0.0,
    target_duration_sec: float | None = None,
    loudness_match: bool = True,
) -> tuple[Path, float]:
    """Mix converted vocals with preserved BGM/SFX & non-selected speakers, matching loudness cleanly."""
    conv, sr = read_wav_float(converted_vocal_wav)
    target_ch = 2 if (bgm_wav is not None and Path(bgm_wav).is_file()) else conv.shape[1]

    bgm: np.ndarray | None = None
    if bgm_wav is not None and Path(bgm_wav).is_file():
        bgm_raw, bgm_sr = read_wav_float(bgm_wav)
        bgm = _match_channels(_resample_linear(bgm_raw, bgm_sr, sr), target_ch)

    pass_v: np.ndarray | None = None
    if passthrough_vocal_wav is not None and Path(passthrough_vocal_wav).is_file():
        pv_raw, pv_sr = read_wav_float(passthrough_vocal_wav)
        pass_v = _match_channels(_resample_linear(pv_raw, pv_sr, sr), target_ch)

    conv = _match_channels(conv, target_ch)

    # Optional RMS loudness alignment to original isolated vocal stem
    if loudness_match and reference_vocal_wav is not None and Path(reference_vocal_wav).is_file():
        ref_v, _ = read_wav_float(reference_vocal_wav)
        ref_rms = _active_rms(ref_v)
        conv_rms = _active_rms(conv)
        if ref_rms > 1e-4 and conv_rms > 1e-4:
            ratio = float(np.clip(ref_rms / conv_rms, 0.25, 4.0))
            conv = conv * ratio

    vocal_lin = float(10.0 ** (vocal_gain_db / 20.0))
    bgm_lin = float(10.0 ** (bgm_gain_db / 20.0))
    conv = conv * vocal_lin

    offset_n = max(0, round(offset_sec * sr))
    candidates = [offset_n + conv.shape[0]]
    if bgm is not None:
        candidates.append(bgm.shape[0])
    if pass_v is not None:
        candidates.append(pass_v.shape[0])
    if target_duration_sec is not None and target_duration_sec > 0:
        candidates.append(round(target_duration_sec * sr))
    total_n = max(candidates) if candidates else 0

    mix = np.zeros((total_n, target_ch), dtype=np.float32)
    if bgm is not None and bgm.shape[0] > 0:
        n_b = min(total_n, bgm.shape[0])
        mix[:n_b] += bgm[:n_b] * bgm_lin
    if pass_v is not None and pass_v.shape[0] > 0:
        n_p = min(total_n, pass_v.shape[0])
        mix[:n_p] += pass_v[:n_p]
    if conv.shape[0] > 0:
        end_c = min(total_n, offset_n + conv.shape[0])
        mix[offset_n:end_c] += conv[: end_c - offset_n]

    # Soft peak limiter targeting -1 dBFS (~0.891) to prevent harsh digital clipping
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.891:
        mix = np.tanh(mix / peak * 1.15) * (0.891 / np.tanh(1.15))

    out = write_wav_float(out_wav, mix, sample_rate=sr)
    dur = round(float(total_n) / float(max(1, sr)), 3)
    return out, dur
