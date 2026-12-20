"""Phase 1.3 tests: PyAV video probing, frame-exact streaming, chunk writing, and audio remuxing."""

from __future__ import annotations

from pathlib import Path

from face_pipeline.video import (
    ChunkedVideoWriter,
    concat_video_chunks_with_audio,
    iter_video_frames,
    probe_video,
)


def test_probe_and_stream_range(synthetic_video: Path):
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    assert meta.width == 320
    assert meta.height == 240
    assert abs(meta.fps - 20.0) < 0.5
    assert meta.frame_count == 60
    assert meta.has_audio is True

    # Full stream
    all_frames = list(iter_video_frames(synthetic_video))
    assert len(all_frames) == 60
    assert all_frames[0].frame_idx == 0
    assert all_frames[-1].frame_idx == 59
    assert all_frames[0].bgr.shape == (240, 320, 3)

    # Partial range stream (exact resumability)
    subset = list(iter_video_frames(synthetic_video, start_frame=20, end_frame=40))
    assert len(subset) == 20
    assert [f.frame_idx for f in subset] == list(range(20, 40))


def test_chunked_write_concat_and_audio_preservation(synthetic_video: Path, tmp_path: Path):
    meta = probe_video(synthetic_video)
    chunk_paths: list[Path] = []

    # Write 3 independent 20-frame chunks
    for cidx in range(3):
        cpath = tmp_path / f"chunk_{cidx:04d}.mp4"
        with ChunkedVideoWriter(
            cpath,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            crf=22,
            prefer_nvenc=False,
        ) as writer:
            for df in iter_video_frames(synthetic_video, start_frame=cidx * 20, end_frame=(cidx + 1) * 20):
                writer.write_frame(df.bgr)
        chunk_paths.append(cpath)

    final_out = tmp_path / "merged_with_audio.mp4"
    concat_video_chunks_with_audio(chunk_paths, final_out, source_audio_video_path=synthetic_video)

    out_meta = probe_video(final_out)
    assert out_meta.frame_count == 60
    assert out_meta.width == meta.width
    assert out_meta.height == meta.height
    assert out_meta.has_audio is True
    assert out_meta.duration_sec > 2.5
