"""Optical-Flow Temporal Deflicker & Skin-Tone Color Stabilizer eliminating shimmer without blink/speech ghosting."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _TrackTemporalState:
    frame_idx: int
    prev_orig_gray: np.ndarray
    prev_comp_bgr: np.ndarray
    ema_lab_offset: np.ndarray  # shape (3,) float32


class OpticalFlowTemporalStabilizer:
    """Stabilizes swapped face pixels across consecutive frames using DIS optical flow & EMA LAB color tracking.

    - Auto-resets on scene cuts (`is_scene_cut=True`), frame gaps > 2, or frame resolution changes.
    - Occlusion & rapid-motion confidence gating prevents ghosting during eye blinks, speech, or fast turns.
    """

    def __init__(
        self,
        *,
        deflicker_strength: float = 0.35,
        color_stabilize_strength: float = 0.45,
    ) -> None:
        self.deflicker_strength = float(np.clip(deflicker_strength, 0.0, 0.85))
        self.color_stabilize_strength = float(np.clip(color_stabilize_strength, 0.0, 0.90))
        self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._state: dict[int, _TrackTemporalState] = {}

    def reset_track(self, track_id: int) -> None:
        self._state.pop(track_id, None)

    def reset_all(self) -> None:
        self._state.clear()

    def stabilize(
        self,
        track_id: int,
        frame_idx: int,
        orig_frame_bgr: np.ndarray,
        comp_frame_bgr: np.ndarray,
        face_bbox: np.ndarray | list[float],
        *,
        is_scene_cut: bool = False,
    ) -> np.ndarray:
        """Apply per-track skin-tone stabilization & optical-flow deflicker inside the face ROI only."""
        if self.deflicker_strength <= 1e-4 and self.color_stabilize_strength <= 1e-4:
            return comp_frame_bgr

        fh, fw = orig_frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in face_bbox]
        bw = max(8.0, x2 - x1)
        bh = max(8.0, y2 - y1)
        pad = round(max(bw, bh) * 0.25)
        rx1 = max(0, round(x1) - pad)
        ry1 = max(0, round(y1) - pad)
        rx2 = min(fw, round(x2) + pad)
        ry2 = min(fh, round(y2) + pad)
        if rx2 - rx1 < 16 or ry2 - ry1 < 16:
            return comp_frame_bgr

        cur_orig_gray = cv2.cvtColor(orig_frame_bgr, cv2.COLOR_BGR2GRAY)
        out = comp_frame_bgr.copy()

        # Soft face mask inside ROI so background pixels outside the swapped face remain 100% untouched
        rh, rw = ry2 - ry1, rx2 - rx1
        roi_mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(
            roi_mask,
            (rw // 2, rh // 2),
            (max(4, round(bw * 0.48)), max(4, round(bh * 0.50))),
            0,
            0,
            360,
            1.0,
            -1,
        )
        bk = max(5, round(min(rh, rw) * 0.12) | 1)
        roi_mask = cv2.GaussianBlur(roi_mask, (bk, bk), 0)

        prev = self._state.get(track_id)
        is_continuous = (
            prev is not None
            and not is_scene_cut
            and 0 < (frame_idx - prev.frame_idx) <= 2
            and prev.prev_orig_gray.shape == cur_orig_gray.shape
        )

        orig_roi = orig_frame_bgr[ry1:ry2, rx1:rx2]
        comp_roi = out[ry1:ry2, rx1:rx2]

        # 1. Temporal Skin-Tone Color Stabilizer (smooths frame-to-frame LAB offset pumping)
        valid_px = roi_mask > 0.35
        cur_lab = cv2.cvtColor(comp_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        orig_lab = cv2.cvtColor(orig_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        if np.any(valid_px):
            cur_offset = (cur_lab[valid_px] - orig_lab[valid_px]).mean(axis=0)
        else:
            cur_offset = np.zeros(3, dtype=np.float32)

        if is_continuous and prev is not None and self.color_stabilize_strength > 1e-4:
            ema_a = self.color_stabilize_strength
            smoothed_offset = ema_a * prev.ema_lab_offset + (1.0 - ema_a) * cur_offset
            delta_lab = np.clip(smoothed_offset - cur_offset, -18.0, 18.0)
            cur_lab = np.clip(cur_lab + delta_lab[None, None, :] * roi_mask[..., None], 0.0, 255.0)
            lab_bgr = cv2.cvtColor(cur_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            # Keep background pixels outside the soft face mask 100% free of BGR<->LAB quantization drift
            m_pos = roi_mask > 1e-3
            comp_roi = np.where(m_pos[..., None], lab_bgr, comp_roi)
        else:
            smoothed_offset = cur_offset

        # 2. Dense DIS Optical-Flow Pixel Deflicker with anti-ghosting confidence gating
        if is_continuous and prev is not None and self.deflicker_strength > 1e-4:
            cur_gray_roi = np.ascontiguousarray(cur_orig_gray[ry1:ry2, rx1:rx2])
            prev_gray_roi = np.ascontiguousarray(prev.prev_orig_gray[ry1:ry2, rx1:rx2])
            prev_comp_roi = prev.prev_comp_bgr[ry1:ry2, rx1:rx2]

            # Flow from current frame -> previous frame maps each current pixel (x, y) to its source in prev
            flow = self._flow.calc(cur_gray_roi, prev_gray_roi, None)
            grid_x, grid_y = np.meshgrid(
                np.arange(rw, dtype=np.float32),
                np.arange(rh, dtype=np.float32),
            )
            map_x = grid_x + flow[:, :, 0]
            map_y = grid_y + flow[:, :, 1]

            warped_prev_comp = cv2.remap(
                prev_comp_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            warped_prev_gray = cv2.remap(
                prev_gray_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

            # Anti-ghosting gate: suppress temporal blend where brightness/motion changed sharply (blinks, speech)
            orig_diff = np.abs(cur_gray_roi.astype(np.float32) - warped_prev_gray.astype(np.float32))
            comp_diff = np.abs(comp_roi.astype(np.float32) - warped_prev_comp.astype(np.float32)).mean(axis=2)
            conf = np.exp(-orig_diff / 14.0) * np.exp(-comp_diff / 26.0)
            blend_w = np.clip(self.deflicker_strength * conf * roi_mask, 0.0, self.deflicker_strength)[..., None]

            stabilized_roi = blend_w * warped_prev_comp.astype(np.float32) + (1.0 - blend_w) * comp_roi.astype(
                np.float32
            )
            comp_roi = np.clip(stabilized_roi, 0.0, 255.0).astype(np.uint8)

        out[ry1:ry2, rx1:rx2] = comp_roi
        self._state[track_id] = _TrackTemporalState(
            frame_idx=frame_idx,
            prev_orig_gray=cur_orig_gray,
            prev_comp_bgr=out,
            ema_lab_offset=smoothed_offset.astype(np.float32),
        )
        return out
