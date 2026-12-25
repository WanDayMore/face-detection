"""Stage 1 chunked, resumable detection + Re-ID tracking, multi-modal observations, and QA video renderer."""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from face_pipeline.config import Stage1Config
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.storage.schemas import (
    ChunkCheckpoint,
    FaceDemographics,
    FrameRecord,
    TracksIndex,
)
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

from .body_scene_analyzer import BodySceneAnalyzer
from .demographics import FairFaceClassifier, TrackDemographicsAggregator
from .detector import InsightFaceDetector
from .edits import TrackResolver, build_tracks_index_from_chunks, iter_chunk_records
from .observations import build_observations_report_from_chunks
from .occluder_tracker import ForegroundOccluderTracker, apply_occluder_edits_to_frame
from .scene_cut import SceneCutDetector
from .steep_angle_bridge import bridge_steep_angle_gaps, make_flow_gray
from .tracker import ReIDFaceTracker

logger = logging.getLogger(__name__)

# Distinct high-contrast BGR palette for tracked faces
TRACK_COLORS_BGR: list[tuple[int, int, int]] = [
    (80, 220, 100),   # Emerald
    (255, 165, 60),   # Sky Blue
    (90, 140, 255),   # Coral Orange
    (230, 110, 220),  # Orchid
    (60, 225, 240),   # Amber
    (200, 220, 80),   # Teal
]

# MediaPipe 21-point hand finger skeleton edges
HAND_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def color_for_track(track_id: int) -> tuple[int, int, int]:
    return TRACK_COLORS_BGR[(track_id - 1) % len(TRACK_COLORS_BGR)]


def _format_demo_badge(demo: FaceDemographics) -> str:
    parts: list[str] = []
    if demo.gender != "unknown":
        parts.append("Female" if demo.gender == "female" else "Male")
    if demo.age is not None:
        parts.append(f"~{demo.age}y")
    elif demo.age_bracket:
        parts.append(f"{demo.age_bracket}y")
    if demo.apparent_race:
        parts.append(demo.apparent_race.replace("_", "/"))
    return " · ".join(parts)


def draw_frame_annotations(
    frame_bgr: np.ndarray,
    record: FrameRecord,
    resolver: TrackResolver | None = None,
    draw_landmarks: bool = True,
    config: Stage1Config | None = None,
) -> np.ndarray:
    """Draw face boxes, 106-pt contours, demographic pills, body/clothes boxes, and observational HUD."""
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    draw_106 = config.qa_draw_landmarks_106 if config is not None else True
    draw_demo = config.qa_draw_demographics if config is not None else True
    draw_body = config.qa_draw_body_parts if config is not None else True
    draw_clothes = config.qa_draw_clothes if config is not None else True
    draw_hud = config.qa_draw_attire_hud if config is not None else True
    draw_occluders = config.qa_draw_occluders if config is not None else True

    # 1. Clothing / Wardrobe Boxes (soft indigo)
    if draw_clothes and record.clothes:
        for cl in record.clothes:
            if cl.track_id is not None and resolver and resolver.is_ignored(cl.track_id):
                continue
            cx1, cy1, cx2, cy2 = [round(v) for v in cl.bbox]
            cloth_color = (235, 145, 115)
            cv2.rectangle(out, (cx1, cy1), (cx2, cy2), cloth_color, 1, lineType=cv2.LINE_AA)
            c_txt = f"{cl.category}"
            cv2.putText(
                out,
                c_txt,
                (cx1 + 3, max(12, cy1 + 13)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                cloth_color,
                1,
                cv2.LINE_AA,
            )

    # 2. Body Parts (`hands`, `stomach`, `torso`, `feet`) + 21-pt Hand Skeleton
    if draw_body and record.body_parts:
        for bp in record.body_parts:
            if bp.track_id is not None and resolver and resolver.is_ignored(bp.track_id):
                continue
            bx1, by1, bx2, by2 = [round(v) for v in bp.bbox]
            if bp.kind in ("hand_left", "hand_right", "hand"):
                bp_color = (240, 225, 75)  # Cyan
            elif bp.kind in ("stomach", "torso"):
                bp_color = (70, 195, 255) if bp.exposure != "exposed" else (110, 130, 255)
            else:
                bp_color = (165, 230, 120)

            cv2.rectangle(out, (bx1, by1), (bx2, by2), bp_color, 1, lineType=cv2.LINE_AA)
            exp_suffix = f" [{bp.exposure}]" if bp.exposure != "unknown" else ""
            b_label = f"{bp.kind}{exp_suffix}"
            cv2.putText(
                out,
                b_label,
                (bx1 + 3, max(12, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                bp_color,
                1,
                cv2.LINE_AA,
            )

            if len(bp.keypoints) == 21:
                pts_i = [(round(p[0]), round(p[1])) for p in bp.keypoints]
                for e0, e1 in HAND_SKELETON_EDGES:
                    cv2.line(out, pts_i[e0], pts_i[e1], bp_color, 1, lineType=cv2.LINE_AA)
                for px, py in pts_i:
                    cv2.circle(out, (px, py), 2, (255, 255, 255), -1)

    # 3. Tracked Faces + 106-pt Dense Contours + Demographic Subtitle Badges
    for face in record.faces:
        tid = face.track_id
        if resolver and resolver.is_ignored(tid):
            continue
        color = color_for_track(tid)
        x1, y1, x2, y2 = [round(v) for v in face.bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        label_text = resolver.label_for(tid) if resolver else f"Face {tid}"
        tag_suffix = " [BRIDGED]" if face.interpolated else (f" [{int(face.rescue_angle_deg):+d}deg]" if face.rescue_angle_deg else "")
        caption = f"{label_text} ({face.det_score:.2f}){tag_suffix}"
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 10, ty + baseline), color, -1)
        cv2.putText(
            out,
            caption,
            (x1 + 5, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        if draw_demo and face.demographics is not None:
            demo_txt = _format_demo_badge(face.demographics)
            if demo_txt:
                (dtw, dth), dbase = cv2.getTextSize(demo_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                by = min(fh - 6, y2 + dth + 8)
                cv2.rectangle(out, (x1, by - dth - 4), (x1 + dtw + 10, by + dbase), (20, 24, 34), -1)
                cv2.rectangle(out, (x1, by - dth - 4), (x1 + dtw + 10, by + dbase), color, 1)
                cv2.putText(
                    out,
                    demo_txt,
                    (x1 + 5, by - 1),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (235, 242, 255),
                    1,
                    cv2.LINE_AA,
                )

        if draw_landmarks:
            if draw_106 and face.kps_106 and len(face.kps_106) == 106:
                pts106 = np.round(np.asarray(face.kps_106, dtype=np.float32)).astype(np.int32)
                # Jawline polyline (0..32 in standard InsightFace 2d106 layout)
                cv2.polylines(
                    out,
                    [pts106[:33].reshape(-1, 1, 2)],
                    isClosed=False,
                    color=color,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
                for idx_pt, (px, py) in enumerate(pts106.tolist()):
                    pt_color = color if idx_pt < 33 else (255, 245, 210)
                    cv2.circle(out, (int(px), int(py)), 1, pt_color, -1, lineType=cv2.LINE_AA)
            else:
                for pt in face.kps:
                    cv2.circle(out, (round(pt[0]), round(pt[1])), 2, (255, 255, 255), -1)

    # 3.5 Foreground Occluders Overlay (V4.2 Holdout Layer Visibility)
    if draw_occluders and record.face_occlusions:
        for occ in record.face_occlusions:
            ox1, oy1, ox2, oy2 = [round(v) for v in occ.bbox[:4]]
            occ_color = (220, 70, 245) if occ.holdout_enabled else (130, 130, 145)
            # Soft tinted fill so foreground objects stand out clearly over faces in QA video
            roi = out[max(0, oy1) : min(fh, oy2), max(0, ox1) : min(fw, ox2)]
            if roi.size > 0:
                tint = np.full_like(roi, occ_color, dtype=np.uint8)
                cv2.addWeighted(tint, 0.22 if occ.holdout_enabled else 0.10, roi, 0.78 if occ.holdout_enabled else 0.90, 0, roi)
            cv2.rectangle(out, (ox1, oy1), (ox2, oy2), occ_color, 2, lineType=cv2.LINE_AA)
            occ_tag = f"OCCLUDER: {occ.label} [{'HOLDOUT' if occ.holdout_enabled else 'OFF'}]"
            (otw, oth), _ = cv2.getTextSize(occ_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            oy_lbl = max(oth + 6, oy1 - 4)
            cv2.rectangle(out, (ox1, oy_lbl - oth - 4), (ox1 + otw + 8, oy_lbl + 2), (24, 14, 34), -1)
            cv2.putText(
                out,
                occ_tag,
                (ox1 + 4, oy_lbl - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                occ_color,
                1,
                cv2.LINE_AA,
            )

    # 4. Read-Only Observational HUD Banner (Top-Right)
    if draw_hud and (record.attire or record.clothes or record.body_parts):
        att_states = sorted({a.state for a in record.attire if a.state != "unknown"})
        cloth_names = sorted({c.category for c in record.clothes})[:4]
        body_names = sorted(
            {
                ("hands" if b.kind.startswith("hand") else ("feet" if b.kind.startswith("foot") else b.kind))
                for b in record.body_parts
            }
        )
        hud_segments: list[str] = []
        if att_states:
            hud_segments.append(f"Attire: {', '.join(att_states)}")
        if cloth_names:
            hud_segments.append(f"Clothes: {', '.join(cloth_names)}")
        if body_names:
            hud_segments.append(f"Body: {', '.join(body_names)}")
        if hud_segments:
            hud_txt = " | ".join(hud_segments)
            (htw, hth), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            hx1 = max(8, fw - htw - 22)
            hy1 = 10
            hx2 = min(fw - 8, hx1 + htw + 14)
            hy2 = hy1 + hth + 12
            overlay = out.copy()
            cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), (15, 20, 30), -1)
            cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
            cv2.rectangle(out, (hx1, hy1), (hx2, hy2), (90, 175, 250), 1)
            cv2.putText(
                out,
                hud_txt,
                (hx1 + 7, hy2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (230, 240, 255),
                1,
                cv2.LINE_AA,
            )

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
    """Executes resumable chunked Stage 1 detection, Re-ID tracking, multi-modal observations, and QA MP4."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        detector: InsightFaceDetector | None = None,
        fairface_classifier: FairFaceClassifier | None = None,
        body_scene_analyzer: BodySceneAnalyzer | None = None,
        occluder_tracker: ForegroundOccluderTracker | None = None,
        auto_download_optional_models: bool = True,
    ) -> None:
        self.ws = workspace
        self.device = device
        self.registry = ModelRegistry(workspace.models_dir)
        self._custom_detector = detector
        self._custom_fairface = fairface_classifier
        self._custom_body_analyzer = body_scene_analyzer
        self._custom_occluder_tracker = occluder_tracker
        self._auto_download_optional = auto_download_optional_models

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

        using_custom_stub = self._custom_detector is not None
        auto_dl = self._auto_download_optional and not using_custom_stub

        detector = self._custom_detector or InsightFaceDetector(
            model_registry=self.registry,
            pack_name=cfg.det_model_pack,
            det_size=cfg.det_size,
            det_thresh=cfg.det_thresh,
            min_face_size=cfg.min_face_size,
            device=self.device,
            enable_landmarks_106=cfg.enable_landmarks_106,
            enable_genderage=cfg.enable_demographics,
        )
        detector.load()

        fairface = self._custom_fairface
        if fairface is None and cfg.enable_demographics:
            fairface = FairFaceClassifier(
                model_registry=self.registry,
                device=self.device,
                auto_download=auto_dl,
            )

        body_analyzer = self._custom_body_analyzer
        if body_analyzer is None and (
            cfg.enable_body_annotations or cfg.enable_clothes_annotations or cfg.enable_attire_tags
        ):
            body_analyzer = BodySceneAnalyzer(
                model_registry=self.registry,
                device=self.device,
                enable_body=cfg.enable_body_annotations,
                enable_clothes=cfg.enable_clothes_annotations,
                enable_attire=cfg.enable_attire_tags,
                interval=cfg.scene_analysis_interval,
                auto_download=auto_dl,
            )

        occluder_tracker = self._custom_occluder_tracker
        if occluder_tracker is None and cfg.enable_occluder_tracking:
            occluder_tracker = ForegroundOccluderTracker(
                occluders_dir=self.ws.stage1_occluders_dir(project_id),
                model_registry=self.registry,
                device=self.device,
                use_sam2=cfg.occluder_use_sam2 and auto_dl,
                enable_xseg_prop_trigger=cfg.occluder_xseg_prop_trigger and not using_custom_stub,
                auto_download=auto_dl,
            )

        total_frames = max(1, manifest.video.frame_count)
        chunk_frames = cfg.chunk_frames
        total_chunks = max(1, math.ceil(total_frames / chunk_frames))

        ckpt_path = self.ws.stage1_checkpoint_path(project_id)
        ckpt = self.ws.load_checkpoint(ckpt_path)
        tracker = ReIDFaceTracker(cfg)
        demo_agg = TrackDemographicsAggregator(interval=cfg.demographics_interval)
        completed_chunks: set[int] = set()
        start_frame = 0

        if ckpt and ckpt.chunk_frames == chunk_frames and ckpt.completed_chunks:
            completed_chunks = set(ckpt.completed_chunks)
            tracker.load_state(ckpt.tracker_state)
            demo_agg.load_state(ckpt.demographics_state)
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
        for tf in thumbs_dir.glob("track_*_best.jpg"):
            try:
                tid = int(tf.stem.split("_")[1])
                thumb_rel_map[tid] = f"stage1/thumbnails/{tf.name}"
            except (ValueError, IndexError) as exc:
                logger.debug("Skipping malformed thumbnail filename %s: %s", tf.name, exc)
                continue

        cur_chunk_idx = start_frame // chunk_frames
        chunk_records: list[FrameRecord] = []
        chunk_grays: dict[int, tuple[np.ndarray, float, float]] = {}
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

        qa_annot_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="stage1-qa-draw")
            if cfg.render_annotated_qa
            else None
        )
        qa_in_flight: deque[Future[np.ndarray]] = deque()

        def drain_qa_queue(*, drain_all: bool = False) -> None:
            limit = 0 if drain_all else 3
            while len(qa_in_flight) > limit:
                fut = qa_in_flight.popleft()
                annotated = fut.result()  # propagates any background draw exception
                if qa_writer is not None:
                    qa_writer.write_frame(annotated)

        def flush_chunk(cidx: int, last_fidx: int) -> None:
            nonlocal qa_writer
            drain_qa_queue(drain_all=True)
            if chunk_records:
                if cfg.max_gap_bridge_frames > 0:
                    bridge_steep_angle_gaps(
                        chunk_records,
                        gray_frames=chunk_grays,
                        max_gap_frames=cfg.max_gap_bridge_frames,
                    )
                cpath = chunks_dir / f"chunk_{cidx:04d}.jsonl"
                serialized = "\n".join(r.model_dump_json() for r in chunk_records) + "\n"
                atomic_write_bytes(cpath, serialized.encode("utf-8"))
                chunk_records.clear()
                chunk_grays.clear()
            if qa_writer is not None:
                qa_writer.close()
                qa_writer = None
            if drive_syncer is not None:
                drive_syncer.flush()
            completed_chunks.add(cidx)
            ckpt.completed_chunks = sorted(completed_chunks)
            ckpt.last_frame_idx = last_fidx
            ckpt.tracker_state = tracker.export_state()
            ckpt.demographics_state = demo_agg.export_state()
            self.ws.save_checkpoint(ckpt_path, ckpt)

        has_genderage_fn = hasattr(detector, "extract_genderage")
        has_roi_rescue_fn = cfg.enable_steep_angle_rescue and hasattr(detector, "detect_in_roi_with_rotations")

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
                rescue_cb = (
                    (
                        lambda pbox, bgr=df.bgr: detector.detect_in_roi_with_rotations(
                            bgr,
                            pbox,
                            angles=cfg.steep_angle_rescue_angles,
                            rescue_thresh=cfg.steep_angle_rescue_thresh,
                        )
                    )
                    if has_roi_rescue_fn
                    else None
                )
                frame_faces = tracker.update(
                    frame_idx=fidx,
                    detections=detections,
                    is_scene_cut=is_cut,
                    embed_fn=lambda d, bgr=df.bgr: detector.extract_embedding(bgr, d.kps),
                    rescue_fn=rescue_cb,
                )

                # Periodic frontality-weighted demographic observation per tracked subject
                if cfg.enable_demographics and frame_faces:
                    for face in frame_faces:
                        if demo_agg.should_sample(face.track_id, fidx):
                            ff_pred = (
                                fairface.predict(df.bgr, face.bbox, np.asarray(face.kps, dtype=np.float32))
                                if fairface is not None
                                else None
                            )
                            ga_pred = (
                                detector.extract_genderage(df.bgr, np.asarray(face.bbox, dtype=np.float32))
                                if has_genderage_fn
                                else None
                            )
                            face.demographics = demo_agg.update(
                                track_id=face.track_id,
                                frame_idx=fidx,
                                det_score=face.det_score,
                                kps=face.kps,
                                fairface_pred=ff_pred,
                                genderage_pred=ga_pred,
                            )
                        else:
                            face.demographics = demo_agg.get(face.track_id)

                # Keyframe-strided body, clothes, and read-only attire observations
                if body_analyzer is not None:
                    scene_obs = body_analyzer.analyze_frame(
                        frame_idx=fidx,
                        frame_bgr=df.bgr,
                        faces=frame_faces,
                        is_scene_cut=is_cut,
                    )
                    body_parts = scene_obs.body_parts
                    clothes = scene_obs.clothes
                    attire = scene_obs.attire
                    scene_tags = scene_obs.scene_tags
                else:
                    body_parts = []
                    clothes = []
                    attire = []
                    scene_tags = []

                # Foreground occluder discovery & SAM 2.1 ONNX crisp matte generation (V4.2)
                face_occlusions = (
                    occluder_tracker.detect_frame_occluders(
                        frame_idx=fidx,
                        frame_bgr=df.bgr,
                        faces=frame_faces,
                        body_parts=body_parts,
                        clothes=clothes,
                    )
                    if occluder_tracker is not None and frame_faces
                    else []
                )

                rec = FrameRecord(
                    frame_idx=fidx,
                    pts_sec=round(df.pts_sec, 4),
                    is_scene_cut=is_cut,
                    faces=frame_faces,
                    body_parts=body_parts,
                    clothes=clothes,
                    attire=attire,
                    scene_tags=scene_tags,
                    face_occlusions=face_occlusions,
                )
                chunk_records.append(rec)
                if cfg.max_gap_bridge_frames > 0:
                    chunk_grays[fidx] = make_flow_gray(df.bgr, max_width=320)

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
                    if qa_annot_pool is not None:
                        qa_in_flight.append(
                            qa_annot_pool.submit(
                                draw_frame_annotations,
                                df.bgr,
                                rec,
                                None,
                                True,
                                cfg,
                            )
                        )
                        drain_qa_queue(drain_all=False)
                    else:
                        annotated = draw_frame_annotations(
                            df.bgr, rec, resolver=None, draw_landmarks=True, config=cfg
                        )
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
                        f"Tracking & observing chunk {cur_chunk_idx + 1}/{total_chunks} ({processed_count}/{total_frames} frames)",
                    )
                    last_report_t = now

            if chunk_records or qa_writer is not None:
                flush_chunk(cur_chunk_idx, last_seen_frame)

            # Build final TracksIndex & structured ProjectObservationsReport
            chunk_paths = sorted(chunks_dir.glob("chunk_*.jsonl"))
            actual_total = max(processed_count, total_frames)
            edits = self.ws.load_edits(project_id)
            occ_edits = self.ws.load_occluder_edits(project_id)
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
                occluder_edits=occ_edits,
            )
            self.ws.save_tracks_index(index)

            obs_report = build_observations_report_from_chunks(
                project_id=project_id,
                chunk_paths=chunk_paths,
                tracks_index=index,
                edits=edits,
            )
            self.ws.save_observations_report(obs_report)

            # Concatenate annotated QA video chunks + mux original audio
            if cfg.render_annotated_qa:
                qa_files = sorted(qa_chunks_dir.glob("qa_*.mp4"))
                if qa_files:
                    if progress_cb:
                        progress_cb(
                            0.97,
                            total_chunks,
                            total_chunks,
                            actual_total,
                            actual_total,
                            0.0,
                            "Muxing annotated QA MP4 with original audio",
                        )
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
            if qa_annot_pool is not None:
                qa_annot_pool.shutdown(wait=True)
            if body_analyzer is not None and self._custom_body_analyzer is None:
                body_analyzer.close()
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
    occ_edits = workspace.load_occluder_edits(project_id)
    resolver = TrackResolver(edits)
    records_by_frame: dict[int, FrameRecord] = {}
    for rec in iter_chunk_records(chunk_paths):
        r_res = resolver.resolve_frame(rec, drop_ignored=True)
        if occ_edits.overrides:
            r_res = r_res.model_copy(
                update={"face_occlusions": apply_occluder_edits_to_frame(r_res, occ_edits)}
            )
        records_by_frame[rec.frame_idx] = r_res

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
                frame_out = draw_frame_annotations(
                    df.bgr,
                    rec,
                    resolver=resolver,
                    draw_landmarks=True,
                    config=manifest.stage1_config,
                )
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
