"""Hybrid Motion + ArcFace Gallery Re-ID Face Tracker with serializable checkpoint state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from face_pipeline.config import Stage1Config
from face_pipeline.storage.schemas import FrameDetection

from .detector import DetectedFace, compute_frontality_score


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def bbox_area(b: np.ndarray) -> float:
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


@dataclass
class _TrackMemory:
    track_id: int
    last_bbox: np.ndarray
    velocity: np.ndarray  # [dx1, dy1, dx2, dy2] smoothed velocity
    last_frame_idx: int
    last_reid_frame_idx: int
    hits: int = 1
    best_quality: float = 0.0
    best_frame_idx: int = 0
    # Gallery of (quality_score, L2-normalized embedding list)
    gallery_scores: list[float] = field(default_factory=list)
    gallery_embeddings: list[np.ndarray] = field(default_factory=list)

    def predict_bbox(self, current_frame_idx: int) -> np.ndarray:
        dt = max(1, min(10, current_frame_idx - self.last_frame_idx))
        # Damped linear motion prediction
        damp = 0.7 ** (dt - 1)
        return self.last_bbox + self.velocity * dt * damp

    def add_embedding(self, emb: np.ndarray, quality: float, max_gallery: int) -> None:
        norm = float(np.linalg.norm(emb))
        if norm < 1e-6:
            return
        emb_u = (emb / norm).astype(np.float32)

        # Avoid near-duplicate embeddings in gallery so we keep pose diversity
        if self.gallery_embeddings:
            sims = [float(np.dot(g, emb_u)) for g in self.gallery_embeddings]
            max_idx = int(np.argmax(sims))
            if sims[max_idx] > 0.96:
                if quality > self.gallery_scores[max_idx]:
                    self.gallery_embeddings[max_idx] = emb_u
                    self.gallery_scores[max_idx] = quality
                return

        self.gallery_embeddings.append(emb_u)
        self.gallery_scores.append(quality)
        if len(self.gallery_embeddings) > max_gallery:
            # Drop lowest quality item
            worst = int(np.argmin(self.gallery_scores))
            self.gallery_embeddings.pop(worst)
            self.gallery_scores.pop(worst)

    def similarity_to(self, emb: np.ndarray) -> float:
        if not self.gallery_embeddings:
            return -1.0
        norm = float(np.linalg.norm(emb))
        if norm < 1e-6:
            return -1.0
        emb_u = emb / norm
        sims = sorted((float(np.dot(g, emb_u)) for g in self.gallery_embeddings), reverse=True)
        # Top-3 weighted average reduces single-frame outlier false matches
        top_k = sims[:3]
        return float(sum(top_k) / len(top_k))

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "last_bbox": self.last_bbox.tolist(),
            "velocity": self.velocity.tolist(),
            "last_frame_idx": self.last_frame_idx,
            "last_reid_frame_idx": self.last_reid_frame_idx,
            "hits": self.hits,
            "best_quality": self.best_quality,
            "best_frame_idx": self.best_frame_idx,
            "gallery_scores": self.gallery_scores,
            "gallery_embeddings": [e.tolist() for e in self.gallery_embeddings],
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> _TrackMemory:
        return cls(
            track_id=int(data["track_id"]),
            last_bbox=np.asarray(data["last_bbox"], dtype=np.float32),
            velocity=np.asarray(data["velocity"], dtype=np.float32),
            last_frame_idx=int(data["last_frame_idx"]),
            last_reid_frame_idx=int(data["last_reid_frame_idx"]),
            hits=int(data["hits"]),
            best_quality=float(data["best_quality"]),
            best_frame_idx=int(data["best_frame_idx"]),
            gallery_scores=[float(x) for x in data.get("gallery_scores", [])],
            gallery_embeddings=[
                np.asarray(e, dtype=np.float32) for e in data.get("gallery_embeddings", [])
            ],
        )


class ReIDFaceTracker:
    """Two-stage Motion + ArcFace Gallery Re-ID tracker with checkpoint persistence.

    - Pass 1: Hungarian matching on active tracks using spatial IoU (bypassed on scene cuts).
    - Pass 2: Appearance Re-ID matching against *all* known tracks (active + dormant) using
      ArcFace cosine similarity, keeping Track IDs persistent across camera cuts and exits.
    """

    def __init__(self, config: Stage1Config) -> None:
        self.cfg = config
        self.next_track_id: int = 1
        self.tracks: dict[int, _TrackMemory] = {}

    def export_state(self) -> dict[str, Any]:
        return {
            "next_track_id": self.next_track_id,
            "tracks": {str(tid): tm.to_state_dict() for tid, tm in self.tracks.items()},
        }

    def load_state(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        self.next_track_id = int(state.get("next_track_id", 1))
        self.tracks = {}
        for tid_str, tdict in state.get("tracks", {}).items():
            self.tracks[int(tid_str)] = _TrackMemory.from_state_dict(tdict)

    def _detect_overlapping_indices(self, detections: list[DetectedFace]) -> set[int]:
        overlapping: set[int] = set()
        n = len(detections)
        for i in range(n):
            for j in range(i + 1, n):
                if bbox_iou(detections[i].bbox, detections[j].bbox) > 0.15:
                    overlapping.add(i)
                    overlapping.add(j)
        return overlapping

    def update(
        self,
        frame_idx: int,
        detections: list[DetectedFace],
        is_scene_cut: bool,
        embed_fn: Callable[[DetectedFace], np.ndarray] | None = None,
        rescue_fn: Callable[[np.ndarray], DetectedFace | None] | None = None,
    ) -> list[FrameDetection]:
        """Associate detections on `frame_idx` to persistent Track IDs (with optional steep-angle ROI rescue)."""
        active_ids = [
            tid
            for tid, tm in self.tracks.items()
            if (frame_idx - tm.last_frame_idx) <= self.cfg.max_lost_frames
        ]

        work_detections = list(detections)
        overlapping_det_idxs = self._detect_overlapping_indices(work_detections)

        matched_det_to_tid: dict[int, int] = {}
        matched_tids: set[int] = set()
        det_reid_sim: dict[int, float | None] = {}
        det_has_emb: dict[int, bool] = {}

        def ensure_emb(det_idx: int) -> np.ndarray | None:
            det = work_detections[det_idx]
            if det.embedding is None and embed_fn is not None:
                det.embedding = embed_fn(det)
            if det.embedding is not None:
                det_has_emb[det_idx] = True
            return det.embedding

        # --- Pass 1: Spatial motion matching (disabled on hard scene cuts) ---
        if not is_scene_cut and active_ids and work_detections:
            num_t = len(active_ids)
            num_d = len(work_detections)
            cost = np.full((num_t, num_d), 1.0, dtype=np.float32)

            for ti, tid in enumerate(active_ids):
                pred_box = self.tracks[tid].predict_bbox(frame_idx)
                for di, det in enumerate(work_detections):
                    iou = bbox_iou(pred_box, det.bbox)
                    if iou >= self.cfg.iou_match_thresh:
                        # If detections overlap or track is stale, refine cost with Re-ID
                        if di in overlapping_det_idxs or (frame_idx - self.tracks[tid].last_frame_idx) > 3:
                            emb = ensure_emb(di)
                            sim = self.tracks[tid].similarity_to(emb) if emb is not None else -1.0
                            if sim >= 0.0:
                                combined = 0.45 * iou + 0.55 * max(0.0, sim)
                                cost[ti, di] = 1.0 - combined
                            else:
                                cost[ti, di] = 1.0 - iou
                        else:
                            cost[ti, di] = 1.0 - iou

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[r, c] <= (1.0 - self.cfg.iou_match_thresh):
                    tid = active_ids[r]
                    # Double-check appearance if we already computed an embedding and it conflicts strongly
                    det = work_detections[c]
                    sim_val: float | None = None
                    if det.embedding is not None and self.tracks[tid].gallery_embeddings:
                        sim_val = self.tracks[tid].similarity_to(det.embedding)
                        if sim_val < (self.cfg.reid_similarity_thresh - 0.12):
                            continue
                    matched_det_to_tid[c] = tid
                    matched_tids.add(tid)
                    det_reid_sim[c] = sim_val

        # --- Pass 2: Appearance Re-ID against ALL known tracks (active + dormant) ---
        unmatched_det_idxs = [i for i in range(len(work_detections)) if i not in matched_det_to_tid]
        available_tids = [tid for tid in self.tracks if tid not in matched_tids]

        if unmatched_det_idxs and available_tids:
            # Extract embeddings for all unmatched detections
            valid_unmatched: list[int] = []
            for di in unmatched_det_idxs:
                if ensure_emb(di) is not None:
                    valid_unmatched.append(di)

            if valid_unmatched:
                sim_matrix = np.full((len(available_tids), len(valid_unmatched)), -1.0, dtype=np.float32)
                for ti, tid in enumerate(available_tids):
                    tm = self.tracks[tid]
                    for ui, di in enumerate(valid_unmatched):
                        emb = work_detections[di].embedding
                        if emb is not None:
                            sim_matrix[ti, ui] = tm.similarity_to(emb)

                cost_reid = 1.0 - np.clip(sim_matrix, -1.0, 1.0)
                row_ind, col_ind = linear_sum_assignment(cost_reid)
                for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                    sim = float(sim_matrix[r, c])
                    if sim >= self.cfg.reid_similarity_thresh:
                        tid = available_tids[r]
                        di = valid_unmatched[c]
                        matched_det_to_tid[di] = tid
                        matched_tids.add(tid)
                        det_reid_sim[di] = round(sim, 4)

        # --- Pass 2.5: Triggered Steep-Angle / Top-View ROI Rescue for recently-active missing tracks ---
        if rescue_fn is not None and not is_scene_cut and active_ids:
            missing_recent = [
                tid
                for tid in active_ids
                if tid not in matched_tids
                and (frame_idx - self.tracks[tid].last_frame_idx) <= 4
                and self.tracks[tid].hits >= 2
            ]
            for tid in missing_recent:
                pred_box = self.tracks[tid].predict_bbox(frame_idx)
                rescued = rescue_fn(pred_box)
                if rescued is None:
                    continue
                # Ensure rescued detection does not duplicate an already-matched face
                if any(bbox_iou(rescued.bbox, work_detections[di].bbox) > 0.45 for di in matched_det_to_tid):
                    continue
                if bbox_iou(pred_box, rescued.bbox) < max(0.10, self.cfg.iou_match_thresh * 0.5):
                    continue
                new_idx = len(work_detections)
                work_detections.append(rescued)
                matched_det_to_tid[new_idx] = tid
                matched_tids.add(tid)
                det_reid_sim[new_idx] = None

        if not work_detections:
            return []

        # --- Pass 3: Update matched tracks & spawn new tracks for truly new identities ---
        results: list[FrameDetection] = []
        for di, det in enumerate(work_detections):
            quality = (
                det.det_score
                * float(np.sqrt(max(1.0, bbox_area(det.bbox))))
                * compute_frontality_score(det.kps)
            )
            if di in matched_det_to_tid:
                tid = matched_det_to_tid[di]
                tm = self.tracks[tid]
                dt = max(1, frame_idx - tm.last_frame_idx)
                inst_vel = (det.bbox - tm.last_bbox) / float(dt)
                if is_scene_cut or dt > 5:
                    tm.velocity = np.zeros(4, dtype=np.float32)
                else:
                    tm.velocity = 0.6 * tm.velocity + 0.4 * inst_vel
                tm.last_bbox = det.bbox.copy()
                tm.last_frame_idx = frame_idx
                tm.hits += 1

                # Periodic or quality-driven gallery refresh
                needs_refresh = (
                    (frame_idx - tm.last_reid_frame_idx) >= self.cfg.reid_interval
                    or det.det_score < self.cfg.low_confidence_thresh
                    or len(tm.gallery_embeddings) < 3
                )
                if needs_refresh:
                    emb = ensure_emb(di)
                    if emb is not None:
                        if det_reid_sim.get(di) is None and tm.gallery_embeddings:
                            det_reid_sim[di] = round(tm.similarity_to(emb), 4)
                        tm.add_embedding(emb, quality, self.cfg.max_gallery_size)
                        tm.last_reid_frame_idx = frame_idx
                elif det.embedding is not None:
                    tm.add_embedding(det.embedding, quality, self.cfg.max_gallery_size)
                    tm.last_reid_frame_idx = frame_idx

                if quality > tm.best_quality:
                    tm.best_quality = quality
                    tm.best_frame_idx = frame_idx
            else:
                tid = self.next_track_id
                self.next_track_id += 1
                emb = ensure_emb(di)
                tm = _TrackMemory(
                    track_id=tid,
                    last_bbox=det.bbox.copy(),
                    velocity=np.zeros(4, dtype=np.float32),
                    last_frame_idx=frame_idx,
                    last_reid_frame_idx=frame_idx,
                    hits=1,
                    best_quality=quality,
                    best_frame_idx=frame_idx,
                )
                if emb is not None:
                    tm.add_embedding(emb, quality, self.cfg.max_gallery_size)
                self.tracks[tid] = tm

            results.append(
                FrameDetection(
                    track_id=tid,
                    bbox=[round(float(x), 2) for x in det.bbox.tolist()],
                    det_score=round(float(det.det_score), 4),
                    kps=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in det.kps.tolist()],
                    kps_106=(
                        [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in det.kps_106.tolist()]
                        if det.kps_106 is not None
                        else None
                    ),
                    reid_sim=det_reid_sim.get(di),
                    has_embedding=det_has_emb.get(di, False),
                    interpolated=False,
                    rescue_angle_deg=getattr(det, "rescue_angle_deg", None),
                )
            )

        results.sort(key=lambda f: f.track_id)
        return results
