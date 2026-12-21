"""Stage 1 chunked, resumable detection + Re-ID tracking pipeline and annotated QA video renderer."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from face_pipeline.config import Stage1Config
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.storage.schemas import ChunkCheckpoint, FrameRecord, TracksIndex
from face_pipeline.storage.scratch import (
    AsyncDriveSyncer,
    copy_file_atomic,
    resolve_scratch_root,
    stage_file_to_scratch,
)
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_bytes
from face_pipeline.video.reader import iter_video_frames_prefetched
from face_pipeline.video.writer import (
    AsyncVideoWriter,
    concat_video_chunks_with_audio,
)

from .detector import InsightFaceDetector
from .edits import TrackResolver, build_tracks_index_from_chunks, iter_chunk_records
from .scene_cut import SceneCutDetector
from .tracker import ReIDFaceTracker

# Distinct high-contrast BGR palette for tracked faces
TRACK_COLORS_BGR: list[tuple[int, int, int]] = [
    (80, 220, 100),   # Emerald
    (255, 165, 60),   # Sky Blue
    (90, 140, 255),   # Coral Orange
    (230, 110, 220),  # Orchid
    (60, 225, 240),   # Amber
    (200, 220, 80),   # Teal
]


def color_for_track(track_id: int) -> tuple[int, int, int]:
    return TRACK_COLORS_BGR[(track_id - 1) % len(TRACK_COLORS_BGR)]


def draw_frame_annotations(
    frame_bgr: np.ndarray,
    record: FrameRecord,
    resolver: TrackResolver | None = None,
    draw_landmarks: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, confidence scores, Track ID labels, and optional 5-pt landmarks."""
    out = frame_bgr.copy()
    for face in record.faces:
        tid = face.track_id
        if resolver and resolver.is_ignored(tid):
            continue
        color = color_for_track(tid)
        x1, y1, x2, y2 = [round(v) for v in face.bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        label_text = resolver.label_for(tid) if resolver else f"Face {tid}"
        caption = f"{label_text} ({face.det_score:.2f})"
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 10, ty + baseline), color, -1)
        cv2.putText(
            out,
            caption,
            (x1 + 5, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        if draw_landmarks:
            for pt in face.kps:
                cv2.circle(out, (round(pt[0]), round(pt[1])), 2, (255, 255, 255), -1)

    if record.is_scene_cut:
        cv2.putText(
            out,
            "SCENE CUT",
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (60, 220, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def _save_best_crop(frame_bgr: np.ndarray, bbox: list[float], dest_path: Path) -> None:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad = 0.25
    cx1 = max(0, int(x1 - bw * pad))
    cy1 = max(0, int(y1 - bh * pad))
    cx2 = min(w, int(x2 + bw * pad))
    cy2 = min(h, int(y2 + bh * pad))
    if cx2 <= cx1 or cy2 <= cy1:
        return
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    crop = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if ok:
        atomic_write_bytes(dest_path, buf.tobytes())


ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


class Stage1Runner:
    """Executes resumable chunked Stage 1 detection, Re-ID tracking, thumbnails, and optional QA MP4."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        detector: InsightFaceDetector | None = None,
    ) -> None:
        self.ws = workspace
        self.device = device
        self.registry = ModelRegistry(workspace.models_dir)
        self._custom_detector = detector

    def run(
        self,
        project_id: str,
        config: Stage1Config | None = None,
        job_id: str = "cli",
        progress_cb: ProgressCallback | None = None,
    ) -> TracksIndex:
        manifest = self.ws.load_project(project_id)
        cfg = config or manifest.stage1_config
        video_path = self.ws.resolve_project_path(project_id, manifest.video.relative_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Source video missing: {video_path}")

        detector = self._custom_detector or InsightFaceDetector(
            model_registry=self.registry,
            pack_name=cfg.det_model_pack,
            det_size=cfg.det_size,
            det_thresh=cfg.det_thresh,
            min_face_size=cfg.min_face_size,
            device=self.device,
        )
        detector.load()

        total_frames = max(1, manifest.video.frame_count)
        chunk_frames = cfg.chunk_frames
        total_chunks = max(1, math.ceil(total_frames / chunk_frames))

        ckpt_path = self.ws.stage1_checkpoint_path(project_id)
        ckpt = self.ws.load_checkpoint(ckpt_path)
        tracker = ReIDFaceTracker(cfg)
        completed_chunks: set[int] = set()
        start_frame = 0

        if ckpt and ckpt.chunk_frames == chunk_frames and ckpt.completed_chunks:
            completed_chunks = set(ckpt.completed_chunks)
            tracker.load_state(ckpt.tracker_state)
            start_frame = ckpt.last_frame_idx + 1
        else:
            ckpt = ChunkCheckpoint(
                job_id=job_id,
                project_id=project_id,
                stage="stage1",
                chunk_frames=chunk_frames,
            )

        manifest.stage1_config = cfg
        manifest.stage1_status = "running"
        self.ws.save_project(manifest)

        scene_cut = SceneCutDetector(threshold=cfg.scene_cut_threshold)
        thumbs_dir = self.ws.stage1_thumbnails_dir(project_id)
        chunks_dir = self.ws.stage1_chunks_dir(project_id)
        qa_chunks_dir = self.ws.stage1_qa_chunks_dir(project_id)

        best_thumb_quality: dict[int, float] = {}
        thumb_rel_map: dict[int, str] = {}
        # Preserve any already saved thumbnails on resume
        for tf in thumbs_dir.glob("track_*_best.jpg"):
            try:
                tid = int(tf.stem.split("_")[1])
                thumb_rel_map[tid] = f"stage1/thumbnails/{tf.name}"
            except (ValueError, IndexError) as exc:
                logger.debug("Skipping malformed thumbnail filename %s: %s", tf.name, exc)
                continue

        cur_chunk_idx = start_frame // chunk_frames
        chunk_lines: list[str] = []
        qa_writer: AsyncVideoWriter | None = None
        processed_count = start_frame
        t_start = time.perf_counter()
        last_report_t = t_start
        last_seen_frame = start_frame - 1
        prefer_nvenc = self.device == "cuda"

        scratch_root = resolve_scratch_root(self.ws.root)
        drive_syncer = AsyncDriveSyncer() if scratch_root is not None else None
        local_qa_dir = (scratch_root / project_id / "stage1") if scratch_root is not None else None
        if local_qa_dir is not None:
            local_qa_dir.mkdir(parents=True, exist_ok=True)
            read_video_path = stage_file_to_scratch(video_path, scratch_root / project_id / "source")
        else:
            read_video_path = video_path

        def open_qa_writer(cidx: int) -> AsyncVideoWriter | None:
            if not cfg.render_annotated_qa:
                return None
            drive_qa = qa_chunks_dir / f"qa_{cidx:04d}.mp4"
            if local_qa_dir is not None:
                enc_path = local_qa_dir / f"qa_{cidx:04d}.mp4"
                final_sync = drive_qa
            else:
                enc_path = drive_qa
                final_sync = None
            return AsyncVideoWriter(
                output_path=enc_path,
                width=manifest.video.width,
                height=manifest.video.height,
                fps=manifest.video.fps,
                crf=cfg.qa_video_crf,
                prefer_nvenc=prefer_nvenc,
                final_sync_path=final_sync,
                drive_syncer=drive_syncer,
            )

        def flush_chunk(cidx: int, last_fidx: int) -> None:
            nonlocal qa_writer
            if chunk_lines:
                cpath = chunks_dir / f"chunk_{cidx:04d}.jsonl"
                atomic_write_bytes(cpath, ("\n".join(chunk_lines) + "\n").encode("utf-8"))
                chunk_lines.clear()
            if qa_writer is not None:
                qa_writer.close()
                qa_writer = None
            if drive_syncer is not None:
                drive_syncer.flush()
            completed_chunks.add(cidx)
            ckpt.completed_chunks = sorted(completed_chunks)
            ckpt.last_frame_idx = last_fidx
            ckpt.tracker_state = tracker.export_state()
            self.ws.save_checkpoint(ckpt_path, ckpt)

        try:
            qa_writer = open_qa_writer(cur_chunk_idx) if start_frame < total_frames else None
            for df in iter_video_frames_prefetched(
                read_video_path, start_frame=start_frame, fps_hint=manifest.video.fps, prefetch_size=16
            ):
                fidx = df.frame_idx
                target_chunk = fidx // chunk_frames
                if target_chunk != cur_chunk_idx:
                    flush_chunk(cur_chunk_idx, last_seen_frame)
                    cur_chunk_idx = target_chunk
                    qa_writer = open_qa_writer(cur_chunk_idx)

                is_cut = scene_cut.update(df.bgr)
                detections = detector.detect(df.bgr)
                frame_faces = tracker.update(
                    frame_idx=fidx,
                    detections=detections,
                    is_scene_cut=is_cut,
                    embed_fn=lambda d, bgr=df.bgr: detector.extract_embedding(bgr, d.kps),
                )
                rec = FrameRecord(
                    frame_idx=fidx,
                    pts_sec=round(df.pts_sec, 4),
                    is_scene_cut=is_cut,
                    faces=frame_faces,
                )
                chunk_lines.append(rec.model_dump_json())

                # Update best representative thumbnail per Track ID
                for face in frame_faces:
                    area = max(1.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
                    q = face.det_score * float(np.sqrt(area))
                    if q > best_thumb_quality.get(face.track_id, -1.0):
                        best_thumb_quality[face.track_id] = q
                        tname = f"track_{face.track_id}_best.jpg"
                        _save_best_crop(df.bgr, face.bbox, thumbs_dir / tname)
                        thumb_rel_map[face.track_id] = f"stage1/thumbnails/{tname}"

                if qa_writer is not None:
                    annotated = draw_frame_annotations(df.bgr, rec, resolver=None, draw_landmarks=True)
                    qa_writer.write_frame(annotated)

                last_seen_frame = fidx
                processed_count = fidx + 1
                now = time.perf_counter()
                if progress_cb and (now - last_report_t >= 1.5 or processed_count == total_frames):
                    elapsed = max(1e-3, now - t_start)
                    fps_now = max(0.0, (processed_count - start_frame) / elapsed)
                    pct = min(0.95, processed_count / max(1, total_frames))
                    progress_cb(
                        pct,
                        cur_chunk_idx + 1,
                        total_chunks,
                        processed_count,
                        total_frames,
                        fps_now,
                        f"Tracking chunk {cur_chunk_idx + 1}/{total_chunks} ({processed_count}/{total_frames} frames)",
                    )
                    last_report_t = now

            if chunk_lines or qa_writer is not None:
                flush_chunk(cur_chunk_idx, last_seen_frame)

            # Build final TracksIndex
            chunk_paths = sorted(chunks_dir.glob("chunk_*.jsonl"))
            actual_total = max(processed_count, total_frames)
            edits = self.ws.load_edits(project_id)
            index = build_tracks_index_from_chunks(
                project_id=project_id,
                chunk_paths=chunk_paths,
                total_frames=actual_total,
                fps=manifest.video.fps,
                chunk_frames=chunk_frames,
                expected_primary_faces=cfg.expected_primary_faces,
                low_confidence_thresh=cfg.low_confidence_thresh,
                edits=edits,
                existing_thumbnails=thumb_rel_map,
            )
            self.ws.save_tracks_index(index)

            # Concatenate annotated QA video chunks + mux original audio
            if cfg.render_annotated_qa:
                qa_files = sorted(qa_chunks_dir.glob("qa_*.mp4"))
                if qa_files:
                    if progress_cb:
                        progress_cb(0.97, total_chunks, total_chunks, actual_total, actual_total, 0.0, "Muxing annotated QA MP4 with original audio")
                    out_qa = self.ws.stage1_dir(project_id) / "annotated_qa.mp4"
                    if local_qa_dir is not None:
                        local_out_qa = local_qa_dir / "annotated_qa.mp4"
                        concat_video_chunks_with_audio(
                            qa_files, local_out_qa, source_audio_video_path=read_video_path
                        )
                        copy_file_atomic(local_out_qa, out_qa)
                        local_out_qa.unlink(missing_ok=True)
                    else:
                        concat_video_chunks_with_audio(
                            qa_files, out_qa, source_audio_video_path=read_video_path
                        )
                    manifest.annotated_qa_rel_path = "stage1/annotated_qa.mp4"

            manifest.stage1_status = "completed"
            self.ws.save_project(manifest)
            return index
        except Exception:
            if qa_writer is not None:
                qa_writer.close()
            manifest.stage1_status = "failed"
            self.ws.save_project(manifest)
            raise
        finally:
            if drive_syncer is not None:
                drive_syncer.close()


def render_annotated_qa_video(
    workspace: WorkspaceManager,
    project_id: str,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Re-render standalone burned-in annotated QA MP4 incorporating latest `track_edits.json`."""
    manifest = workspace.load_project(project_id)
    video_path = workspace.resolve_project_path(project_id, manifest.video.relative_path)
    chunks_dir = workspace.stage1_chunks_dir(project_id)
    chunk_paths = sorted(chunks_dir.glob("chunk_*.jsonl"))
    if not chunk_paths:
        raise RuntimeError("Stage 1 tracking data not found; run Stage 1 first.")

    edits = workspace.load_edits(project_id)
    resolver = TrackResolver(edits)
    records_by_frame: dict[int, FrameRecord] = {}
    for rec in iter_chunk_records(chunk_paths):
        records_by_frame[rec.frame_idx] = resolver.resolve_frame(rec, drop_ignored=True)

    qa_out_chunk = workspace.stage1_qa_chunks_dir(project_id) / "qa_rebuilt_0000.mp4"
    total_frames = max(1, manifest.video.frame_count)
    t_start = time.perf_counter()
    last_report = t_start

    with AsyncVideoWriter(
        output_path=qa_out_chunk,
        width=manifest.video.width,
        height=manifest.video.height,
        fps=manifest.video.fps,
        crf=manifest.stage1_config.qa_video_crf,
        prefer_nvenc=(device == "cuda"),
    ) as writer:
        for df in iter_video_frames_prefetched(video_path, fps_hint=manifest.video.fps, prefetch_size=16):
            rec = records_by_frame.get(df.frame_idx)
            if rec is not None:
                frame_out = draw_frame_annotations(df.bgr, rec, resolver=resolver, draw_landmarks=True)
            else:
                frame_out = df.bgr
            writer.write_frame(frame_out)
            now = time.perf_counter()
            if progress_cb and (now - last_report >= 1.5):
                fps_now = (df.frame_idx + 1) / max(1e-3, now - t_start)
                progress_cb(
                    min(0.95, (df.frame_idx + 1) / total_frames),
                    1,
                    1,
                    df.frame_idx + 1,
                    total_frames,
                    fps_now,
                    f"Rendering annotated QA video ({df.frame_idx + 1}/{total_frames})",
                )
                last_report = now

    out_qa = workspace.stage1_dir(project_id) / "annotated_qa.mp4"
    concat_video_chunks_with_audio([qa_out_chunk], out_qa, source_audio_video_path=video_path)
    qa_out_chunk.unlink(missing_ok=True)
    manifest.annotated_qa_rel_path = "stage1/annotated_qa.mp4"
    workspace.save_project(manifest)
    return out_qa
