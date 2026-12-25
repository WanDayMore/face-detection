"""Non-destructive TrackResolver and TracksIndex builder (merge/split/reassign/rename/ignore)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from face_pipeline.storage.schemas import (
    AttireObservation,
    AttireState,
    BodyPartAnnotation,
    ClothingAnnotation,
    FaceDemographics,
    FrameDetection,
    FrameRecord,
    OccluderEditFile,
    TrackEditFile,
    TracksIndex,
    TrackSpan,
    TrackSummary,
    WarningMarker,
)


def merge_face_demographics(samples: list[FaceDemographics]) -> FaceDemographics | None:
    """Delegate demographic snapshot merging across raw/edited tracks."""
    from .observations import merge_face_demographics as _merge_impl

    return _merge_impl(samples)


def _box_iou_list(a: list[float], b: list[float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


class TrackResolver:
    """Applies declarative TrackEditFile operations deterministically over raw detections."""

    def __init__(self, edits: TrackEditFile | None = None) -> None:
        self.edits = edits or TrackEditFile()
        self.labels: dict[int, str] = {}
        self.ignored_tracks: set[int] = set()
        self._compile_metadata_ops()

    def _compile_metadata_ops(self) -> None:
        for op in self.edits.operations:
            if op.op == "rename" and op.track_id is not None and op.label is not None:
                self.labels[op.track_id] = op.label
            elif op.op == "ignore" and op.track_id is not None and op.ignored is not None:
                if op.ignored:
                    self.ignored_tracks.add(op.track_id)
                else:
                    self.ignored_tracks.discard(op.track_id)

    def resolve_track_id(self, raw_track_id: int, frame_idx: int) -> int:
        """Apply sequential ID-transforming operations (merge, split, reassign_range)."""
        tid = raw_track_id
        for op in self.edits.operations:
            if (
                op.op == "merge"
                and op.source_track_ids
                and op.target_track_id is not None
                and tid in op.source_track_ids
            ):
                tid = op.target_track_id
            elif (
                op.op == "split"
                and op.track_id is not None
                and op.at_frame is not None
                and op.new_track_id is not None
                and tid == op.track_id
                and frame_idx >= op.at_frame
            ):
                tid = op.new_track_id
            elif (
                op.op == "reassign_range"
                and op.source_track_id is not None
                and op.target_track_id is not None
                and op.start_frame is not None
                and op.end_frame is not None
                and tid == op.source_track_id
                and op.start_frame <= frame_idx <= op.end_frame
            ):
                tid = op.target_track_id
        return tid

    def resolve_frame(self, record: FrameRecord, drop_ignored: bool = False) -> FrameRecord:
        resolved_faces: list[FrameDetection] = []
        for face in record.faces:
            new_tid = self.resolve_track_id(face.track_id, record.frame_idx)
            if drop_ignored and new_tid in self.ignored_tracks:
                continue
            resolved_faces.append(face.model_copy(update={"track_id": new_tid}))

        resolved_body: list[BodyPartAnnotation] = []
        for bp in record.body_parts:
            if bp.track_id is not None:
                new_tid = self.resolve_track_id(bp.track_id, record.frame_idx)
                if drop_ignored and new_tid in self.ignored_tracks:
                    continue
                resolved_body.append(bp.model_copy(update={"track_id": new_tid}))
            else:
                resolved_body.append(bp)

        resolved_clothes: list[ClothingAnnotation] = []
        for cl in record.clothes:
            if cl.track_id is not None:
                new_tid = self.resolve_track_id(cl.track_id, record.frame_idx)
                if drop_ignored and new_tid in self.ignored_tracks:
                    continue
                resolved_clothes.append(cl.model_copy(update={"track_id": new_tid}))
            else:
                resolved_clothes.append(cl)

        resolved_attire: list[AttireObservation] = []
        for at in record.attire:
            if at.track_id is not None:
                new_tid = self.resolve_track_id(at.track_id, record.frame_idx)
                if drop_ignored and new_tid in self.ignored_tracks:
                    continue
                resolved_attire.append(at.model_copy(update={"track_id": new_tid}))
            else:
                resolved_attire.append(at)

        return record.model_copy(
            update={
                "faces": resolved_faces,
                "body_parts": resolved_body,
                "clothes": resolved_clothes,
                "attire": resolved_attire,
            }
        )

    def label_for(self, track_id: int) -> str:
        return self.labels.get(track_id, f"Face {track_id}")

    def is_ignored(self, track_id: int) -> bool:
        return track_id in self.ignored_tracks


def iter_chunk_records(chunk_paths: Iterable[Path]) -> Iterable[FrameRecord]:
    for cp in chunk_paths:
        if not cp.is_file():
            continue
        with open(cp, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield FrameRecord.model_validate_json(line)


def load_resolved_frame_range(
    chunks_dir: Path,
    chunk_frames: int,
    start_frame: int,
    end_frame: int,
    resolver: TrackResolver | None = None,
    drop_ignored: bool = False,
    occluder_edits: OccluderEditFile | None = None,
) -> list[FrameRecord]:
    """Load only the chunks overlapping `[start_frame, end_frame]` and return resolved records."""
    if end_frame < start_frame:
        return []
    from .occluder_tracker import apply_occluder_edits_to_frame

    first_chunk = max(0, start_frame // chunk_frames)
    last_chunk = max(first_chunk, end_frame // chunk_frames)
    results: list[FrameRecord] = []
    for cidx in range(first_chunk, last_chunk + 1):
        cpath = chunks_dir / f"chunk_{cidx:04d}.jsonl"
        if not cpath.is_file():
            continue
        with open(cpath, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                raw = json.loads(line)
                fidx = int(raw["frame_idx"])
                if fidx < start_frame:
                    continue
                if fidx > end_frame:
                    break
                rec = FrameRecord.model_validate(raw)
                if resolver is not None:
                    rec = resolver.resolve_frame(rec, drop_ignored=drop_ignored)
                if occluder_edits is not None and occluder_edits.overrides:
                    rec = rec.model_copy(
                        update={"face_occlusions": apply_occluder_edits_to_frame(rec, occluder_edits)}
                    )
                results.append(rec)
    return results


def build_tracks_index_from_chunks(
    project_id: str,
    chunk_paths: list[Path],
    total_frames: int,
    fps: float,
    chunk_frames: int,
    expected_primary_faces: int = 2,
    low_confidence_thresh: float = 0.60,
    edits: TrackEditFile | None = None,
    existing_thumbnails: dict[int, str] | None = None,
    occluder_edits: OccluderEditFile | None = None,
) -> TracksIndex:
    """Aggregate chunked JSONL detections (with optional non-destructive edits) into TracksIndex."""
    from .occluder_tracker import (
        apply_occluder_edits_to_frame,
        build_occluder_summaries,
    )

    resolver = TrackResolver(edits)
    existing_thumbnails = existing_thumbnails or {}

    track_frames: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    track_demographics: dict[int, list[FaceDemographics]] = defaultdict(list)
    track_attire_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    track_attire_tags: dict[int, set[str]] = defaultdict(set)
    track_clothing_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    warnings: list[WarningMarker] = []
    seen_tracks: set[int] = set()

    # Track throttling for warning markers so we don't spam every single frame
    last_low_conf_marker: dict[int, int] = {}
    last_bridge_marker: dict[int, int] = {}
    last_occ_marker: int = -999999
    last_overlap_marker: int = -999999
    min_marker_gap = max(15, round(fps * 1.5))

    for raw_rec in iter_chunk_records(chunk_paths):
        rec = resolver.resolve_frame(raw_rec, drop_ignored=False)
        fidx = rec.frame_idx
        pts = rec.pts_sec

        if rec.is_scene_cut and rec.faces:
            warnings.append(
                WarningMarker(
                    frame_idx=fidx,
                    pts_sec=round(pts, 3),
                    kind="scene_cut_handoff",
                    track_ids=[f.track_id for f in rec.faces],
                    message=f"Scene cut with {len(rec.faces)} face(s) tracked",
                )
            )

        # Check multi-face overlap ambiguity
        if len(rec.faces) >= 2 and (fidx - last_overlap_marker) >= min_marker_gap:
            for i in range(len(rec.faces)):
                for j in range(i + 1, len(rec.faces)):
                    iou = _box_iou_list(rec.faces[i].bbox, rec.faces[j].bbox)
                    if iou >= 0.25:
                        warnings.append(
                            WarningMarker(
                                frame_idx=fidx,
                                pts_sec=round(pts, 3),
                                kind="overlap",
                                track_ids=[rec.faces[i].track_id, rec.faces[j].track_id],
                                score=round(iou, 3),
                                message=f"Overlapping faces (IoU {iou:.2f})",
                            )
                        )
                        last_overlap_marker = fidx
                        break

        for face in rec.faces:
            tid = face.track_id
            area = max(1.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
            track_frames[tid].append((fidx, pts, face.det_score, area))
            if face.demographics is not None and face.demographics.sample_count > 0:
                track_demographics[tid].append(face.demographics)

            if tid not in seen_tracks:
                seen_tracks.add(tid)
                if fidx > 0:
                    warnings.append(
                        WarningMarker(
                            frame_idx=fidx,
                            pts_sec=round(pts, 3),
                            kind="track_birth",
                            track_ids=[tid],
                            score=round(face.det_score, 3),
                            message=f"{resolver.label_for(tid)} first appeared",
                        )
                    )

            if face.interpolated:
                prev_b = last_bridge_marker.get(tid, -999999)
                if (fidx - prev_b) >= min_marker_gap:
                    warnings.append(
                        WarningMarker(
                            frame_idx=fidx,
                            pts_sec=round(pts, 3),
                            kind="steep_angle_bridge",
                            track_ids=[tid],
                            score=round(face.det_score, 3),
                            message=f"{resolver.label_for(tid)} steep-angle optical-flow bridge",
                        )
                    )
                    last_bridge_marker[tid] = fidx

            if face.det_score < low_confidence_thresh:
                prev = last_low_conf_marker.get(tid, -999999)
                if (fidx - prev) >= min_marker_gap:
                    warnings.append(
                        WarningMarker(
                            frame_idx=fidx,
                            pts_sec=round(pts, 3),
                            kind="low_confidence",
                            track_ids=[tid],
                            score=round(face.det_score, 3),
                            message=f"{resolver.label_for(tid)} low confidence ({face.det_score:.2f})",
                        )
                    )
                    last_low_conf_marker[tid] = fidx

        eff_occs = apply_occluder_edits_to_frame(rec, occluder_edits)
        if eff_occs and (fidx - last_occ_marker) >= min_marker_gap:
            top_occ = max(eff_occs, key=lambda o: o.overlap_ratio)
            warnings.append(
                WarningMarker(
                    frame_idx=fidx,
                    pts_sec=round(pts, 3),
                    kind="occluder_overlap",
                    track_ids=list(top_occ.target_track_ids),
                    score=round(top_occ.overlap_ratio, 3),
                    message=f"Foreground occluder: {top_occ.label} ({round(top_occ.overlap_ratio * 100)}% overlap)",
                )
            )
            last_occ_marker = fidx

        for at in rec.attire:
            if at.track_id is not None:
                if at.state != "unknown":
                    track_attire_counts[at.track_id][at.state] += 1
                track_attire_tags[at.track_id].update(at.tags)
        for cl in rec.clothes:
            if cl.track_id is not None:
                track_clothing_counts[cl.track_id][cl.category] += 1

    # Compute TrackSummary & importance scores for primary vs minor ranking
    summaries: list[TrackSummary] = []
    rank_scores: list[tuple[float, int]] = []
    span_gap_frames = max(5, round(fps * 0.5))

    for tid, items in sorted(track_frames.items()):
        items.sort(key=lambda x: x[0])
        scores = [x[2] for x in items]
        areas = [x[3] for x in items]
        mean_score = float(np.mean(scores))
        min_score = float(np.min(scores))
        med_area = float(np.median(areas))

        # Best representative frame maximizes score * sqrt(area)
        best_item = max(items, key=lambda x: x[2] * float(np.sqrt(x[3])))

        # Build contiguous presence spans
        spans: list[TrackSpan] = []
        s_start_f, s_start_t = items[0][0], items[0][1]
        prev_f, prev_t = s_start_f, s_start_t
        span_count = 1
        for fidx, pts, _, _ in items[1:]:
            if (fidx - prev_f) > span_gap_frames:
                spans.append(
                    TrackSpan(
                        start_frame=s_start_f,
                        end_frame=prev_f,
                        start_sec=round(s_start_t, 3),
                        end_sec=round(prev_t, 3),
                        frame_count=span_count,
                    )
                )
                s_start_f, s_start_t = fidx, pts
                span_count = 1
            else:
                span_count += 1
            prev_f, prev_t = fidx, pts
        spans.append(
            TrackSpan(
                start_frame=s_start_f,
                end_frame=prev_f,
                start_sec=round(s_start_t, 3),
                end_sec=round(prev_t, 3),
                frame_count=span_count,
            )
        )

        ignored = resolver.is_ignored(tid)
        merged_demo = merge_face_demographics(track_demographics.get(tid, []))
        att_counts = track_attire_counts.get(tid, {})
        dom_attire: AttireState | None = None
        if att_counts:
            dom_attire = max(att_counts.items(), key=lambda kv: kv[1])[0]  # type: ignore[assignment]
        cloth_counts = track_clothing_counts.get(tid, {})
        top_clothes = [k for k, _ in sorted(cloth_counts.items(), key=lambda kv: (-kv[1], kv[0]))]

        summary = TrackSummary(
            track_id=tid,
            label=resolver.label_for(tid),
            role="minor",
            ignored=ignored,
            frame_count=len(items),
            first_frame=items[0][0],
            last_frame=items[-1][0],
            first_sec=round(items[0][1], 3),
            last_sec=round(items[-1][1], 3),
            mean_det_score=round(mean_score, 4),
            min_det_score=round(min_score, 4),
            median_box_area=round(med_area, 1),
            best_frame=best_item[0],
            thumbnail_rel_path=existing_thumbnails.get(tid),
            spans=spans,
            demographics=merged_demo,
            dominant_attire=dom_attire,
            attire_tags=sorted(track_attire_tags.get(tid, set())),
            clothing_tags=top_clothes,
        )
        summaries.append(summary)
        if not ignored:
            importance = len(items) * float(np.sqrt(med_area)) * mean_score
            rank_scores.append((importance, tid))

    rank_scores.sort(reverse=True)
    primary_tids = {tid for _, tid in rank_scores[:expected_primary_faces]}
    for s in summaries:
        s.role = "primary" if s.track_id in primary_tids else "minor"

    # Sort primary tracks first (by importance), then minor tracks
    importance_map = {tid: sc for sc, tid in rank_scores}
    summaries.sort(key=lambda s: (0 if s.role == "primary" else 1, -importance_map.get(s.track_id, 0.0), s.track_id))
    warnings.sort(key=lambda w: w.frame_idx)

    occluder_summaries = build_occluder_summaries(
        chunk_paths,
        fps,
        edits=edits,
        occluder_edits=occluder_edits,
    )

    return TracksIndex(
        project_id=project_id,
        total_frames=total_frames,
        fps=fps,
        chunk_frames=chunk_frames,
        chunk_files=[p.name for p in chunk_paths],
        tracks=summaries,
        warnings=warnings[:2000],  # Cap extreme noise on multi-hour clips
        occluders=occluder_summaries,
    )
