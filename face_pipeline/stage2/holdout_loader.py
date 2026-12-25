"""Stage 2 Foreground Holdout Matte Loader, Layer 3 Crisp Paste-Back & Stage 1 Cutout Verification."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.stage1.occluder_tracker import apply_occluder_edits_to_frame
from face_pipeline.stage2.inpainting import LaMaInpainter
from face_pipeline.storage.schemas import FrameRecord, OccluderEditFile

logger = logging.getLogger(__name__)


def apply_foreground_holdout(
    swapped_frame_bgr: np.ndarray,
    orig_frame_bgr: np.ndarray,
    occ_full_alpha: np.ndarray | None,
    *,
    edge_feather_px: int = 1,
) -> np.ndarray:
    """Layer 3 crisp foreground paste-back: composite untouched original foreground strictly on top.

    Unlike face blending (which uses 11px Gaussian + 5-level Laplacian pyramids), holdout paste-back
    preserves a solid core (`alpha >= 0.98` stays pinned to `1.0`) with at most 1-5px anti-aliased edge
    feathering so hands, fingers, hair, and props have zero blurry halo over the swapped face.
    """
    if occ_full_alpha is None:
        return swapped_frame_bgr
    fh, fw = swapped_frame_bgr.shape[:2]
    alpha = np.clip(occ_full_alpha.astype(np.float32), 0.0, 1.0)
    if alpha.shape[:2] != (fh, fw):
        alpha = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_LINEAR)
    if float(alpha.max()) < 1e-3:
        return swapped_frame_bgr

    feather = max(0, min(5, int(edge_feather_px)))
    if feather > 0:
        k = feather * 2 + 1
        core = alpha >= 0.98
        softened = cv2.GaussianBlur(alpha, (k, k), 0)
        # Pin solid core pixels strictly to 1.0 so foreground interiors stay bit-exact with original frame
        alpha = np.where(core, 1.0, softened).astype(np.float32)

    a3 = alpha[..., None]
    out = a3 * orig_frame_bgr.astype(np.float32) + (1.0 - a3) * swapped_frame_bgr.astype(np.float32)
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)


def _make_checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    grid = (((yy // tile) + (xx // tile)) % 2).astype(np.uint8)
    board = np.where(grid[..., None] == 0, 42, 68).astype(np.uint8)
    return np.repeat(board, 3, axis=2)


def render_greenscreen_test_frame(
    frame_bgr: np.ndarray,
    occ_full_alpha: np.ndarray | None,
    *,
    inpainter: LaMaInpainter | None = None,
    max_panel_w: int = 640,
) -> np.ndarray:
    """Render a Stage 1 holdout verification side-by-side PNG:
    Left: Crisp Foreground Layer isolated over checkerboard (with magenta edge contour).
    Right: Greenscreen / Clean-Plate removal preview (occluded area cleanly lifted for unrestricted swap).
    """
    fh, fw = frame_bgr.shape[:2]
    if occ_full_alpha is None or float(occ_full_alpha.max()) < 1e-3:
        alpha = np.zeros((fh, fw), dtype=np.float32)
    else:
        alpha = np.clip(occ_full_alpha.astype(np.float32), 0.0, 1.0)
        if alpha.shape[:2] != (fh, fw):
            alpha = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_LINEAR)

    # Left panel: Foreground isolated on dark checkerboard
    board = _make_checkerboard(fh, fw, tile=max(12, min(24, fw // 48)))
    a3 = alpha[..., None]
    fg_isolated = np.clip(a3 * frame_bgr.astype(np.float32) + (1.0 - a3) * board.astype(np.float32), 0, 255).astype(
        np.uint8
    )
    # Draw crisp magenta edge outline around foreground matte
    bin_m = (alpha > 0.45).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(fg_isolated, contours, -1, (235, 80, 250), 2, lineType=cv2.LINE_AA)

    # Right panel: Clean-plate greenscreen removal (LaMa inpaint if available, else chroma-green lift)
    if inpainter is not None and float(alpha.max()) > 0.25:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dil_mask = cv2.dilate((alpha > 0.25).astype(np.float32), dil_k)
        clean_plate = inpainter.inpaint(frame_bgr, dil_mask)
        right_label = "Clean-Plate Removal (LaMa)"
    else:
        chroma_green = np.zeros_like(frame_bgr)
        chroma_green[:, :] = (80, 210, 60)
        clean_plate = np.clip(
            a3 * chroma_green.astype(np.float32) + (1.0 - a3) * frame_bgr.astype(np.float32), 0, 255
        ).astype(np.uint8)
        right_label = "Greenscreen Removal Zone"

    if fw > max_panel_w:
        scale = float(max_panel_w) / float(fw)
        nsize = (max_panel_w, max(2, round(fh * scale)))
        left = cv2.resize(fg_isolated, nsize, interpolation=cv2.INTER_AREA)
        right = cv2.resize(clean_plate, nsize, interpolation=cv2.INTER_AREA)
    else:
        left = fg_isolated
        right = clean_plate

    def _badge(img: np.ndarray, txt: str) -> None:
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.rectangle(img, (8, 8), (tw + 22, th + 20), (16, 18, 26), -1)
        cv2.putText(img, txt, (15, th + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 255), 1, cv2.LINE_AA)

    _badge(left, "Foreground Holdout Layer")
    _badge(right, right_label)
    divider = np.full((left.shape[0], 3, 3), 24, dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)


class OccluderHoldoutResolver:
    """Resolves active `holdout_enabled=True` per-frame alpha mattes for Stage 2 3-layer compositing."""

    def __init__(
        self,
        project_dir: Path,
        records_by_frame: dict[int, FrameRecord],
        occluder_edits: OccluderEditFile | None = None,
    ) -> None:
        self.project_dir = project_dir.resolve()
        self._frame_occs: dict[int, list[tuple[list[int], str]]] = {}

        # Merge automatic chunk occlusions + user edits/manual frames
        seen_frames: set[int] = set()
        for fidx, rec in records_by_frame.items():
            seen_frames.add(fidx)
            eff = apply_occluder_edits_to_frame(rec, occluder_edits)
            enabled = [(o.matte_bbox, o.matte_rel_path) for o in eff if o.holdout_enabled and o.matte_rel_path]
            if enabled:
                self._frame_occs[fidx] = enabled

        if occluder_edits is not None:
            for ov in occluder_edits.overrides.values():
                if ov.deleted or ov.holdout_enabled is False:
                    continue
                for mf in ov.manual_frames:
                    if mf.frame_idx in seen_frames:
                        continue
                    if mf.matte_rel_path:
                        self._frame_occs.setdefault(mf.frame_idx, []).append((mf.matte_bbox, mf.matte_rel_path))

    def has_holdout(self, frame_idx: int) -> bool:
        return frame_idx in self._frame_occs

    def occluded_frame_indices(self) -> list[int]:
        return sorted(self._frame_occs.keys())

    def load_frame_alpha(self, frame_idx: int, frame_hw: tuple[int, int]) -> np.ndarray | None:
        """Reconstruct full-frame float32 `[0, 1]` union alpha matte for all enabled holdouts on `frame_idx`."""
        entries = self._frame_occs.get(frame_idx)
        if not entries:
            return None
        fh, fw = frame_hw
        union_alpha = np.zeros((fh, fw), dtype=np.float32)
        loaded_any = False

        for mbox, rel_path in entries:
            p = (self.project_dir / rel_path).resolve()
            if not str(p).startswith(str(self.project_dir)) or not p.is_file():
                continue
            matte_u8 = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if matte_u8 is None or matte_u8.size == 0:
                continue
            matte_f = matte_u8.astype(np.float32) * (1.0 / 255.0)
            if len(mbox) == 4:
                x1, y1, x2, y2 = [int(v) for v in mbox]
                x1_c, y1_c = max(0, x1), max(0, y1)
                x2_c, y2_c = min(fw, x2), min(fh, y2)
                if x2_c <= x1_c or y2_c <= y1_c:
                    continue
                tw, th = x2_c - x1_c, y2_c - y1_c
                if matte_f.shape != (th, tw):
                    matte_f = cv2.resize(matte_f, (tw, th), interpolation=cv2.INTER_LINEAR)
                union_alpha[y1_c:y2_c, x1_c:x2_c] = np.maximum(union_alpha[y1_c:y2_c, x1_c:x2_c], matte_f)
                loaded_any = True
            else:
                if matte_f.shape != (fh, fw):
                    matte_f = cv2.resize(matte_f, (fw, fh), interpolation=cv2.INTER_LINEAR)
                union_alpha = np.maximum(union_alpha, matte_f)
                loaded_any = True

        if not loaded_any or float(union_alpha.max()) < 1e-3:
            return None
        return union_alpha
