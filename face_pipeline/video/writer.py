"""Chunked H.264 video writer (3-tier NVENC/multi-core x264), AsyncVideoWriter, lossless concat & audio remux."""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from typing_extensions import Self

from face_pipeline.storage.scratch import AsyncDriveSyncer, copy_file_atomic

logger = logging.getLogger(__name__)

_FFMPEG_NVENC_CACHE: dict[str, bool] = {}


def probe_system_ffmpeg_nvenc(ffmpeg_bin: str | None = None) -> str | None:
    """Return path to system `ffmpeg` if it can execute `h264_nvenc` at runtime, else `None` (cached)."""
    resolved = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved:
        return None
    if resolved in _FFMPEG_NVENC_CACHE:
        return resolved if _FFMPEG_NVENC_CACHE[resolved] else None
    try:
        res = subprocess.run(
            [
                resolved,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.04:r=25",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=8,
            check=False,
        )
        ok = res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _FFMPEG_NVENC_CACHE[resolved] = ok
    return resolved if ok else None


def _choose_video_codec(prefer_nvenc: bool) -> str:
    if prefer_nvenc:
        try:
            av.codec.Codec("h264_nvenc", "w")
            return "h264_nvenc"
        except (av.AVError, ValueError, RuntimeError) as exc:
            logger.debug("NVENC codec unavailable in PyAV, will check fallback tiers: %s", exc)
    return "libx264"


class ChunkedVideoWriter:
    """Writes a video segment to MP4 using a 3-tier smart encoder:

    1. PyAV `h264_nvenc` (zero-copy in-process NVENC when bundled FFmpeg supports it)
    2. System `ffmpeg` `h264_nvenc` pipe (unlocks hardware NVENC on Colab L4/T4 when PyAV lacks NVENC)
    3. All-core multi-threaded PyAV `libx264` (`thread_type="AUTO"`, `thread_count=cpu_count`, `preset="fast"`)
    """

    def __init__(
        self,
        output_path: Path | str,
        width: int,
        height: int,
        fps: float,
        crf: int = 18,
        prefer_nvenc: bool = False,
        *,
        preset: str = "fast",
        ffmpeg_nvenc_bin: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions required by yuv420p H.264
        self.width = width if width % 2 == 0 else width - 1
        self.height = height if height % 2 == 0 else height - 1
        self.fps = fps if fps > 0 else 30.0
        self.crf = crf
        self.prefer_nvenc = prefer_nvenc
        self.preset = preset
        self._ffmpeg_nvenc_bin = ffmpeg_nvenc_bin

        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._codec_name: str = "libx264"
        self._frames_written = 0
        self._open()

    @property
    def codec_name(self) -> str:
        return self._codec_name

    def _init_with_codec(self, name: str) -> None:
        rate = Fraction(self.fps).limit_denominator(10000)
        container = av.open(str(self.output_path), mode="w")
        try:
            stream = container.add_stream(name, rate=rate)
            stream.width = self.width
            stream.height = self.height
            stream.pix_fmt = "yuv420p"
            if name == "h264_nvenc":
                stream.options = {"preset": "p4", "cq": str(self.crf), "rc": "vbr"}
            else:
                # Enable full multi-core CPU encoding so A100/CPU software encoding never stalls the pipeline
                stream.codec_context.thread_type = "AUTO"
                stream.codec_context.thread_count = max(1, os.cpu_count() or 1)
                stream.options = {"crf": str(self.crf), "preset": self.preset, "threads": "0"}
            # Eagerly open codec context (avcodec_open2) so NVENC init failures on A100/Colab
            # trigger immediate fallback here instead of crashing lazily on write_frame().
            stream.codec_context.open()
            self._container = container
            self._stream = stream
            self._codec_name = name
        except Exception:
            try:
                container.close()
            except (av.AVError, OSError, RuntimeError) as close_exc:
                logger.debug("Ignoring failed container close during codec init: %s", close_exc)
            self.output_path.unlink(missing_ok=True)
            raise

    def _init_ffmpeg_nvenc_pipe(self, ffmpeg_bin: str) -> None:
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "pipe:0",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._ffmpeg_proc = proc
        self._codec_name = "ffmpeg_h264_nvenc"

    def _open(self) -> None:
        if self.prefer_nvenc:
            # Tier 1: PyAV in-process h264_nvenc
            codec_name = _choose_video_codec(True)
            if codec_name == "h264_nvenc":
                try:
                    self._init_with_codec("h264_nvenc")
                    return
                except Exception as exc:  # noqa: BLE001 — Graceful encoder tier fallback
                    logger.info("PyAV h264_nvenc unavailable at runtime (%s); checking system FFmpeg NVENC.", exc)

            # Tier 2: System FFmpeg h264_nvenc pipe (common on Colab L4/T4)
            ffmpeg_bin = self._ffmpeg_nvenc_bin or probe_system_ffmpeg_nvenc()
            if ffmpeg_bin:
                try:
                    self._init_ffmpeg_nvenc_pipe(ffmpeg_bin)
                    return
                except (OSError, subprocess.SubprocessError) as exc:
                    logger.info("System FFmpeg h264_nvenc pipe failed (%s); falling back to all-core libx264.", exc)

        # Tier 3: All-core multi-threaded PyAV libx264
        self._init_with_codec("libx264")

    def write_frame(self, bgr: np.ndarray) -> None:
        if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
            bgr = bgr[: self.height, : self.width]

        if self._ffmpeg_proc is not None:
            assert self._ffmpeg_proc.stdin is not None
            raw = np.ascontiguousarray(bgr, dtype=np.uint8).tobytes()
            try:
                self._ffmpeg_proc.stdin.write(raw)
            except (BrokenPipeError, OSError) as exc:
                if self._frames_written == 0:
                    logger.info("System FFmpeg NVENC pipe failed on frame 0 (%s); falling back to libx264.", exc)
                    self._close_ffmpeg_pipe(ignore_error=True)
                    self.output_path.unlink(missing_ok=True)
                    self._init_with_codec("libx264")
                    self.write_frame(bgr)
                    return
                raise RuntimeError(f"FFmpeg NVENC pipe write failed at frame {self._frames_written}: {exc}") from exc
            self._frames_written += 1
            return

        assert self._container is not None and self._stream is not None
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = self._frames_written
        try:
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        except av.AVError as exc:
            if self._frames_written == 0 and self._codec_name != "libx264":
                logger.info("Encoder '%s' failed on first frame (%s); retrying with libx264.", self._codec_name, exc)
                self.close()
                self.output_path.unlink(missing_ok=True)
                self._init_with_codec("libx264")
                assert self._container is not None and self._stream is not None
                for packet in self._stream.encode(frame):
                    self._container.mux(packet)
            else:
                raise
        self._frames_written += 1

    def _close_ffmpeg_pipe(self, *, ignore_error: bool = False) -> None:
        proc = self._ffmpeg_proc
        self._ffmpeg_proc = None
        if proc is None:
            return
        stderr_out = b""
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.stderr is not None:
                stderr_out = proc.stderr.read()
                proc.stderr.close()
            rc = proc.wait(timeout=120)
            if not ignore_error and self._frames_written > 0 and rc != 0:
                msg = stderr_out.decode("utf-8", errors="ignore").strip()
                raise RuntimeError(f"FFmpeg NVENC exited with code {rc}: {msg}")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
            if not ignore_error:
                raise

    def close(self) -> None:
        if self._ffmpeg_proc is not None:
            self._close_ffmpeg_pipe(ignore_error=False)
            return
        if self._container is not None:
            try:
                if self._stream is not None and self._frames_written > 0:
                    for packet in self._stream.encode():
                        self._container.mux(packet)
            finally:
                try:
                    self._container.close()
                except (av.AVError, OSError, RuntimeError) as close_exc:
                    logger.debug("Ignoring container close error: %s", close_exc)
                self._container = None
                self._stream = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class AsyncVideoWriter:
    """Dedicated bounded background encoder thread overlapping H.264 encoding with GPU inference.

    Drop-in replacement for `ChunkedVideoWriter`. Optionally writes to a local NVMe scratch file
    and atomically syncs to `final_sync_path` (e.g., Google Drive) on `close()`.
    """

    def __init__(
        self,
        output_path: Path | str,
        width: int,
        height: int,
        fps: float,
        crf: int = 18,
        prefer_nvenc: bool = False,
        *,
        preset: str = "fast",
        max_queue_size: int = 24,
        final_sync_path: Path | None = None,
        drive_syncer: AsyncDriveSyncer | None = None,
        writer_instance: ChunkedVideoWriter | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self._final_sync_path = Path(final_sync_path) if final_sync_path else None
        self._drive_syncer = drive_syncer
        self._writer = writer_instance or ChunkedVideoWriter(
            output_path=self.output_path,
            width=width,
            height=height,
            fps=fps,
            crf=crf,
            prefer_nvenc=prefer_nvenc,
            preset=preset,
        )
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(2, max_queue_size))
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="async-video-writer", daemon=True)
        self._thread.start()

    @property
    def codec_name(self) -> str:
        return self._writer.codec_name

    def _record_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def _raise_if_failed(self) -> None:
        with self._error_lock:
            err = self._error
        if err is not None:
            raise err

    def _run(self) -> None:
        try:
            while True:
                frame = self._queue.get()
                try:
                    if frame is None:
                        return
                    self._writer.write_frame(frame)
                finally:
                    self._queue.task_done()
        except BaseException as exc:  # noqa: BLE001 — Propagate background encoder failure deterministically
            self._record_error(exc)
            # Drain remaining queued items so producer never deadlocks waiting on a full queue
            while True:
                try:
                    item = self._queue.get_nowait()
                    self._queue.task_done()
                    if item is None:
                        break
                except queue.Empty:
                    break
        finally:
            try:
                self._writer.close()
            except BaseException as close_exc:  # noqa: BLE001
                self._record_error(close_exc)

    def write_frame(self, bgr: np.ndarray) -> None:
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("Cannot write_frame() on a closed AsyncVideoWriter.")
        # Put with periodic timeout so an encoder failure wakes the producer immediately
        while True:
            self._raise_if_failed()
            try:
                self._queue.put(bgr, timeout=0.5)
                return
            except queue.Full:
                continue

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            while True:
                if not self._thread.is_alive():
                    break
                try:
                    self._queue.put(None, timeout=0.5)
                    break
                except queue.Full:
                    continue
            self._thread.join(timeout=300.0)
        self._raise_if_failed()
        if (
            self._final_sync_path is not None
            and self._final_sync_path.resolve() != self.output_path.resolve()
            and self.output_path.is_file()
        ):
            if self._drive_syncer is not None:
                self._drive_syncer.enqueue_file(self.output_path, self._final_sync_path, delete_src=True)
            else:
                copy_file_atomic(self.output_path, self._final_sync_path)
                self.output_path.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def concat_video_chunks_with_audio(
    chunk_paths: list[Path],
    output_path: Path | str,
    source_audio_video_path: Path | str | None = None,
    *,
    audio_start_sec: float = 0.0,
    audio_end_sec: float | None = None,
) -> Path:
    """Losslessly concatenate MP4 video chunks and remux the original audio stream (optionally trimmed)."""
    if not chunk_paths:
        raise ValueError("No video chunk paths provided for concatenation.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".concat.tmp.mp4")

    with av.open(str(tmp_path), mode="w", format="mp4") as out_container:
        # Configure video output stream from the first chunk (stream copy)
        with av.open(str(chunk_paths[0])) as first_in:
            in_v = first_in.streams.video[0]
            out_v = out_container.add_stream_from_template(in_v)

        # Optionally configure audio output stream from source video (stream copy, fallback AAC)
        audio_in_container = None
        in_a = None
        out_a = None
        reencode_audio = False
        if source_audio_video_path and Path(source_audio_video_path).is_file():
            audio_in_container = av.open(str(source_audio_video_path))
            if audio_in_container.streams.audio:
                in_a = audio_in_container.streams.audio[0]
                try:
                    out_a = out_container.add_stream_from_template(in_a)
                except (av.AVError, ValueError, TypeError):
                    out_a = out_container.add_stream("aac", rate=in_a.rate or 44100)
                    reencode_audio = True

        # Stream-copy all video packets across chunks with continuous monotonic PTS/DTS
        pts_offset = 0
        for chunk_path in chunk_paths:
            max_end_pts = 0
            with av.open(str(chunk_path)) as in_container:
                in_v_stream = in_container.streams.video[0]
                in_tb = in_v_stream.time_base
                out_tb = out_v.time_base
                for packet in in_container.demux(in_v_stream):
                    if packet.dts is None:
                        continue
                    # Rescale timestamps if time_base differs
                    if in_tb is not None and out_tb is not None and in_tb != out_tb:
                        scale = float(in_tb / out_tb)
                        if packet.pts is not None:
                            packet.pts = round(packet.pts * scale)
                        packet.dts = round(packet.dts * scale)
                        if packet.duration is not None:
                            packet.duration = max(1, round(packet.duration * scale))

                    dur = packet.duration or 1
                    pkt_pts = packet.pts if packet.pts is not None else packet.dts
                    max_end_pts = max(max_end_pts, pkt_pts + dur)

                    if packet.pts is not None:
                        packet.pts += pts_offset
                    packet.dts += pts_offset
                    packet.stream = out_v
                    out_container.mux(packet)
            pts_offset += max(1, max_end_pts)

        # Copy or transcode audio stream (with optional [audio_start_sec, audio_end_sec] slicing)
        if audio_in_container is not None and in_a is not None and out_a is not None:
            trim_audio = audio_start_sec > 1e-4 or audio_end_sec is not None
            try:
                if not reencode_audio:
                    in_a_tb = in_a.time_base
                    first_dts: int | None = None
                    last_dts = -1
                    for packet in audio_in_container.demux(in_a):
                        if packet.dts is None:
                            continue
                        if trim_audio and in_a_tb is not None:
                            pkt_time = float((packet.pts if packet.pts is not None else packet.dts) * in_a_tb)
                            pkt_dur = float((packet.duration or 0) * in_a_tb)
                            if (pkt_time + pkt_dur) < audio_start_sec:
                                continue
                            if audio_end_sec is not None and pkt_time > audio_end_sec:
                                break
                            if first_dts is None:
                                first_dts = packet.dts
                            new_dts = max(0, packet.dts - first_dts)
                            if new_dts <= last_dts:
                                new_dts = last_dts + 1
                            new_pts = max(new_dts, (packet.pts - first_dts) if packet.pts is not None else new_dts)
                            packet.dts = new_dts
                            packet.pts = new_pts
                            last_dts = new_dts
                        packet.stream = out_a
                        out_container.mux(packet)
                else:
                    for frame in audio_in_container.decode(in_a):
                        if trim_audio and frame.time is not None:
                            if frame.time < audio_start_sec:
                                continue
                            if audio_end_sec is not None and frame.time > audio_end_sec:
                                break
                        frame.pts = None
                        for pkt in out_a.encode(frame):
                            out_container.mux(pkt)
                    for pkt in out_a.encode():
                        out_container.mux(pkt)
            finally:
                audio_in_container.close()
        elif audio_in_container is not None:
            audio_in_container.close()

    tmp_path.replace(out_path)
    return out_path


def mux_audio_into_video(
    video_path: Path | str,
    audio_wav_path: Path | str,
    output_mp4_path: Path | str,
    *,
    audio_bitrate: int = 256_000,
) -> Path:
    """Losslessly stream-copy H.264 video packets and mux an approved WAV audio track as AAC (₱0 local, ~1s)."""
    vpath = Path(video_path)
    apath = Path(audio_wav_path)
    out_path = Path(output_mp4_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file missing for muxing: {vpath}")
    if not apath.is_file():
        raise FileNotFoundError(f"Approved audio file missing for muxing: {apath}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".dubmux.tmp.mp4")

    try:
        with (
            av.open(str(vpath)) as v_in,
            av.open(str(apath)) as a_in,
            av.open(str(tmp_path), mode="w", format="mp4") as out_c,
        ):
            if not v_in.streams.video:
                raise ValueError(f"Input video contains no video stream: {vpath}")
            if not a_in.streams.audio:
                raise ValueError(f"Input audio contains no audio stream: {apath}")

            in_v = v_in.streams.video[0]
            out_v = out_c.add_stream_from_template(in_v)

            in_a = a_in.streams.audio[0]
            target_rate = in_a.rate or 48000
            layout = "stereo" if (in_a.channels or 1) >= 2 else "mono"
            out_a = out_c.add_stream("aac", rate=target_rate, layout=layout)
            out_a.bit_rate = audio_bitrate

            # 1. Stream-copy video packets losslessly (0 re-encoding)
            v_tb = in_v.time_base
            ov_tb = out_v.time_base
            for pkt in v_in.demux(in_v):
                if pkt.dts is None:
                    continue
                if v_tb is not None and ov_tb is not None and v_tb != ov_tb:
                    scale = float(v_tb / ov_tb)
                    if pkt.pts is not None:
                        pkt.pts = round(pkt.pts * scale)
                    pkt.dts = round(pkt.dts * scale)
                    if pkt.duration is not None:
                        pkt.duration = max(1, round(pkt.duration * scale))
                pkt.stream = out_v
                out_c.mux(pkt)

            # 2. Encode approved WAV audio cleanly as high-bitrate AAC
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=target_rate)
            for frame in a_in.decode(in_a):
                frame.pts = None
                for rframe in resampler.resample(frame):
                    rframe.pts = None
                    for pkt in out_a.encode(rframe):
                        out_c.mux(pkt)
            for rframe in resampler.resample(None):
                rframe.pts = None
                for pkt in out_a.encode(rframe):
                    out_c.mux(pkt)
            for pkt in out_a.encode():
                out_c.mux(pkt)

        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path
