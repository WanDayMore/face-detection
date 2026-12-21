"""Chunked H.264 video writer, lossless stream concatenation, and audio remuxing via PyAV."""

from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from typing_extensions import Self

logger = logging.getLogger(__name__)


def _choose_video_codec(prefer_nvenc: bool) -> str:
    if prefer_nvenc:
        try:
            av.codec.Codec("h264_nvenc", "w")
            return "h264_nvenc"
        except (av.AVError, ValueError, RuntimeError) as exc:
            logger.debug("NVENC codec unavailable, falling back to libx264: %s", exc)
    return "libx264"


class ChunkedVideoWriter:
    """Writes a video segment to MP4 using NVENC (when available & requested) or libx264."""

    def __init__(
        self,
        output_path: Path | str,
        width: int,
        height: int,
        fps: float,
        crf: int = 18,
        prefer_nvenc: bool = False,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions required by yuv420p H.264
        self.width = width if width % 2 == 0 else width - 1
        self.height = height if height % 2 == 0 else height - 1
        self.fps = fps if fps > 0 else 30.0
        self.crf = crf
        self.prefer_nvenc = prefer_nvenc

        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._codec_name: str = "libx264"
        self._frames_written = 0
        self._open()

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
                stream.options = {"crf": str(self.crf), "preset": "medium"}
            # Eagerly open codec context (avcodec_open2) so NVENC init failures on A100/Colab
            # trigger immediate libx264 fallback here instead of crashing lazily on write_frame().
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

    def _open(self) -> None:
        codec_name = _choose_video_codec(self.prefer_nvenc)
        try:
            self._init_with_codec(codec_name)
        except Exception as exc:
            if codec_name != "libx264":
                logger.info(
                    "Hardware encoder '%s' unavailable at runtime (%s); falling back to libx264.",
                    codec_name,
                    exc,
                )
                self._init_with_codec("libx264")
            else:
                raise

    def write_frame(self, bgr: np.ndarray) -> None:
        assert self._container is not None and self._stream is not None
        if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
            bgr = bgr[: self.height, : self.width]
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

    def close(self) -> None:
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

    def __exit__(self, exc_type, exc, tb) -> None:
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
