"""O(1)-memory streaming video probing and frame iteration built on PyAV."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from face_pipeline.storage.schemas import VideoMetadata


@dataclass
class DecodedFrame:
    frame_idx: int
    pts_sec: float
    bgr: np.ndarray


def probe_video(video_path: Path | str, relative_path: str | None = None) -> VideoMetadata:
    """Inspect video dimensions, FPS, frame count, duration, and codecs via PyAV."""
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")

    with av.open(str(p)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise ValueError(f"No video stream found in {p}")
        vstream = video_streams[0]
        audio_streams = [s for s in container.streams if s.type == "audio"]

        fps = float(vstream.average_rate or vstream.guessed_rate or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0

        duration_sec = 0.0
        if vstream.duration is not None and vstream.time_base is not None:
            duration_sec = float(vstream.duration * vstream.time_base)
        elif container.duration is not None:
            duration_sec = float(container.duration) / 1_000_000.0

        frame_count = int(vstream.frames or 0)
        if frame_count <= 0 and duration_sec > 0:
            frame_count = max(1, round(duration_sec * fps))

        # Fallback exact frame count for containers lacking metadata (short files)
        if frame_count <= 0:
            count = 0
            last_pts = 0.0
            for frame in container.decode(video=0):
                count += 1
                if frame.time is not None:
                    last_pts = float(frame.time)
            frame_count = count
            if duration_sec <= 0 and last_pts > 0:
                duration_sec = last_pts + (1.0 / fps)

        if duration_sec <= 0 and frame_count > 0:
            duration_sec = frame_count / fps

        return VideoMetadata(
            filename=p.name,
            relative_path=relative_path or p.name,
            width=int(vstream.codec_context.width),
            height=int(vstream.codec_context.height),
            fps=round(fps, 4),
            frame_count=frame_count,
            duration_sec=round(duration_sec, 4),
            has_audio=len(audio_streams) > 0,
            video_codec=vstream.codec_context.name or "",
            audio_codec=audio_streams[0].codec_context.name if audio_streams else "",
        )


def iter_video_frames(
    video_path: Path | str,
    start_frame: int = 0,
    end_frame: int | None = None,
    fps_hint: float | None = None,
) -> Iterator[DecodedFrame]:
    """Stream BGR frames sequentially from `start_frame` (inclusive) to `end_frame` (exclusive).

    Uses sequential decoding from a nearby keyframe when `start_frame > 0` for frame-exact
    resumability without dropping or duplicating VFR frames.
    """
    p = Path(video_path)
    with av.open(str(p)) as container:
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        fps = fps_hint or float(vstream.average_rate or vstream.guessed_rate or 30.0)
        if fps <= 0:
            fps = 30.0

        # For exact frame indices on arbitrary containers (including VFR), sequential decode
        # with skipped RGB conversion for frames < start_frame is fast and 100% frame-exact.
        for idx, frame in enumerate(container.decode(video=0)):
            if end_frame is not None and idx >= end_frame:
                break
            if idx >= start_frame:
                pts_sec = float(frame.time) if frame.time is not None else (idx / fps)
                bgr = frame.to_ndarray(format="bgr24")
                yield DecodedFrame(frame_idx=idx, pts_sec=pts_sec, bgr=bgr)


def iter_video_frames_prefetched(
    video_path: Path | str,
    start_frame: int = 0,
    end_frame: int | None = None,
    fps_hint: float | None = None,
    prefetch_size: int = 16,
) -> Iterator[DecodedFrame]:
    """Decode BGR frames asynchronously in a bounded background thread so GPU inference never waits on decode."""
    buf: queue.Queue[DecodedFrame | BaseException | None] = queue.Queue(maxsize=max(2, prefetch_size))
    stop_event = threading.Event()

    def _producer() -> None:
        try:
            for df in iter_video_frames(
                video_path,
                start_frame=start_frame,
                end_frame=end_frame,
                fps_hint=fps_hint,
            ):
                if stop_event.is_set():
                    return
                while not stop_event.is_set():
                    try:
                        buf.put(df, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001 — Forward decode error cleanly to consumer thread
            while not stop_event.is_set():
                try:
                    buf.put(exc, timeout=0.25)
                    break
                except queue.Full:
                    continue
        finally:
            while True:
                try:
                    buf.put(None, timeout=0.25)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        # Drain one stale item to make room for sentinel
                        try:
                            buf.get_nowait()
                        except queue.Empty:
                            pass

    t = threading.Thread(target=_producer, name="video-decode-prefetch", daemon=True)
    t.start()
    try:
        while True:
            item = buf.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_event.set()
        # Drain queue so producer cannot block on a full queue while exiting
        while not buf.empty():
            try:
                buf.get_nowait()
            except queue.Empty:
                break
        t.join(timeout=5.0)
