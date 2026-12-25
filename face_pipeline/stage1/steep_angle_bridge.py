"""Bidirectional Lucas-Kanade optical-flow & linear gap bridger for steep-angle Stage 1 tracking drops."""

from __future__ import annotations

import cv2
import numpy as np

from face_pipeline.storage.schemas import FrameDetection, FrameRecord


def _propagate_points_lk(
    pts_full: np.ndarray,
    gray_sequence: list[tuple[np.ndarray, float, float]],
) -> list[np.ndarray | None]:
    """Propagate `(N, 2)` full-resolution points across consecutive `(gray_small, sx, sy)` frames via LK flow."""
    if len(gray_sequence) < 2:
        return []
    prev_gray, sx0, sy0 = gray_sequence[0]
    curr_pts = np.stack([pts_full[:, 0] * sx0, pts_full[:, 1] * sy0], axis=1).astype(np.float32).reshape(-1, 1, 2)
    outputs: list[np.ndarray | None] = []
    lk_params = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    }
    for next_gray, sx, sy in gray_sequence[1:]:
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, curr_pts, None, **lk_params)
        if nxt is None or status is None or int(np.sum(status.ravel() == 1)) < max(2, len(pts_full) // 2):
            outputs.append(None)
            # Keep advancing with last known positions so remaining steps fail gracefully
            prev_gray = next_gray
            continue
        # Replace any individually lost landmark with previous location
        good = status.ravel() == 1
        merged = curr_pts.copy()
        merged[good] = nxt[good]
        full_xy = np.stack([merged[:, 0, 0] / max(1e-6, sx), merged[:, 0, 1] / max(1e-6, sy)], axis=1)
        outputs.append(full_xy.astype(np.float32))
        curr_pts = merged
        prev_gray = next_gray
    return outputs


def bridge_steep_angle_gaps(
    records: list[FrameRecord],
    *,
    gray_frames: dict[int, tuple[np.ndarray, float, float]] | None = None,
    max_gap_frames: int = 12,
) -> int:
    """Bridge short steep-angle / top-down track drops (`<= max_gap_frames`) within continuous shots.

    Modifies `records` in-place, appending interpolated `FrameDetection(..., interpolated=True)` entries
    for gaps that do NOT cross `is_scene_cut=True`. Returns total interpolated detections inserted.
    """
    if max_gap_frames <= 0 or len(records) < 3:
        return 0

    rec_by_pos = {i: rec for i, rec in enumerate(records)}
    # Group appearances per track_id as sorted list of list-positions
    track_positions: dict[int, list[int]] = {}
    for pos, rec in enumerate(records):
        for face in rec.faces:
            track_positions.setdefault(face.track_id, []).append(pos)

    inserted = 0
    for tid, positions in track_positions.items():
        if len(positions) < 2:
            continue
        for idx in range(len(positions) - 1):
            p_start = positions[idx]
            p_end = positions[idx + 1]
            gap_len = p_end - p_start - 1
            if gap_len <= 0 or gap_len > max_gap_frames:
                continue

            # Never bridge across a hard scene cut
            if any(rec_by_pos[p].is_scene_cut for p in range(p_start + 1, p_end + 1)):
                continue

            f_start = next(f for f in rec_by_pos[p_start].faces if f.track_id == tid)
            f_end = next(f for f in rec_by_pos[p_end].faces if f.track_id == tid)

            bbox_a = np.asarray(f_start.bbox, dtype=np.float32)
            bbox_b = np.asarray(f_end.bbox, dtype=np.float32)
            kps_a = np.asarray(f_start.kps, dtype=np.float32).reshape(5, 2)
            kps_b = np.asarray(f_end.kps, dtype=np.float32).reshape(5, 2)

            # Optional bidirectional optical flow on downscaled grayscale frames
            fwd_kps: list[np.ndarray | None] = [None] * gap_len
            bwd_kps: list[np.ndarray | None] = [None] * gap_len
            if gray_frames is not None:
                fidxs = [rec_by_pos[p].frame_idx for p in range(p_start, p_end + 1)]
                if all(fi in gray_frames for fi in fidxs):
                    seq_fwd = [gray_frames[fi] for fi in fidxs]
                    fwd_all = _propagate_points_lk(kps_a, seq_fwd)
                    if len(fwd_all) >= gap_len:
                        fwd_kps = fwd_all[:gap_len]
                    seq_bwd = list(reversed(seq_fwd))
                    bwd_all = _propagate_points_lk(kps_b, seq_bwd)
                    if len(bwd_all) >= gap_len:
                        bwd_kps = list(reversed(bwd_all[:gap_len]))

            for step in range(1, gap_len + 1):
                pos = p_start + step
                t = float(step) / float(gap_len + 1)
                lin_kps = (1.0 - t) * kps_a + t * kps_b
                lin_bbox = (1.0 - t) * bbox_a + t * bbox_b

                fk = fwd_kps[step - 1]
                bk = bwd_kps[step - 1]
                if fk is not None and bk is not None:
                    flow_kps = (1.0 - t) * fk + t * bk
                    # Blend optical flow with linear interpolation to prevent drift on heavy blur
                    kps_mid = 0.65 * flow_kps + 0.35 * lin_kps
                elif fk is not None:
                    kps_mid = 0.5 * fk + 0.5 * lin_kps
                elif bk is not None:
                    kps_mid = 0.5 * bk + 0.5 * lin_kps
                else:
                    kps_mid = lin_kps

                # Shift linear bbox center by residual landmark motion from optical flow
                delta_xy = np.mean(kps_mid - lin_kps, axis=0)
                bbox_mid = lin_bbox + np.array([delta_xy[0], delta_xy[1], delta_xy[0], delta_xy[1]], dtype=np.float32)

                score_mid = max(0.25, min(float(f_start.det_score), float(f_end.det_score)) * 0.85)
                bridged = FrameDetection(
                    track_id=tid,
                    bbox=[round(float(v), 2) for v in bbox_mid.tolist()],
                    det_score=round(score_mid, 4),
                    kps=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in kps_mid.tolist()],
                    kps_106=None,
                    demographics=f_start.demographics or f_end.demographics,
                    reid_sim=None,
                    has_embedding=False,
                    interpolated=True,
                    rescue_angle_deg=None,
                )
                rec_by_pos[pos].faces.append(bridged)
                rec_by_pos[pos].faces.sort(key=lambda f: f.track_id)
                inserted += 1

    return inserted


def make_flow_gray(frame_bgr: np.ndarray, max_width: int = 320) -> tuple[np.ndarray, float, float]:
    """Build a compact grayscale thumbnail `(gray, sx, sy)` for low-RAM optical-flow gap bridging."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = float(max_width) / float(w)
        nh = max(16, round(h * scale))
        small = cv2.resize(frame_bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
        sx = float(max_width) / float(w)
        sy = float(nh) / float(h)
    else:
        small = frame_bgr
        sx = 1.0
        sy = 1.0
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return gray, sx, sy
