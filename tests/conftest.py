"""Shared pytest fixtures including a synthetic MP4 + audio video generator."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest


def create_synthetic_video(
    output_path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: int = 20,
    num_frames: int = 60,
    with_audio: bool = True,
    scene_cut_frame: int | None = 30,
) -> Path:
    """Create a synthetic H.264 MP4 (optionally with AAC sine-wave audio) for tests."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(output_path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=Fraction(fps, 1))
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"crf": "23", "preset": "ultrafast"}

        astream = None
        sample_rate = 44100
        if with_audio:
            astream = container.add_stream("aac", rate=sample_rate)

        for i in range(num_frames):
            # Different background color after scene cut so SceneCutDetector reliably triggers
            if scene_cut_frame is not None and i >= scene_cut_frame:
                img = np.full((height, width, 3), (200, 140, 40), dtype=np.uint8)
            else:
                img = np.full((height, width, 3), (30, 40, 60), dtype=np.uint8)

            # Draw two moving face-like ovals with eyes
            cx1 = int(70 + (i % 30) * 3)
            cy1 = 110
            cv2.ellipse(img, (cx1, cy1), (28, 36), 0, 0, 360, (180, 200, 230), -1)
            cv2.circle(img, (cx1 - 9, cy1 - 8), 4, (30, 30, 30), -1)
            cv2.circle(img, (cx1 + 9, cy1 - 8), 4, (30, 30, 30), -1)

            cx2 = int(240 - (i % 30) * 2)
            cy2 = 125
            cv2.ellipse(img, (cx2, cy2), (24, 32), 0, 0, 360, (140, 175, 220), -1)
            cv2.circle(img, (cx2 - 8, cy2 - 7), 3, (25, 25, 25), -1)
            cv2.circle(img, (cx2 + 8, cy2 - 7), 3, (25, 25, 25), -1)

            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = i
            for pkt in vstream.encode(frame):
                container.mux(pkt)

        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None:
            duration_sec = num_frames / float(fps)
            total_samples = int(duration_sec * sample_rate)
            chunk_samples = 1024
            pts = 0
            while pts < total_samples:
                n = min(chunk_samples, total_samples - pts)
                t = (np.arange(pts, pts + n, dtype=np.float32)) / float(sample_rate)
                wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                samples = np.vstack([wave, wave])  # stereo planar fltp
                aframe = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
                aframe.sample_rate = sample_rate
                aframe.pts = pts
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
                pts += n
            for pkt in astream.encode():
                container.mux(pkt)

    return output_path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    return create_synthetic_video(tmp_path / "sample.mp4", num_frames=60, fps=20, with_audio=True)
