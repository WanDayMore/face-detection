"""SAM 2.1 Hiera-Small ONNX interactive & automated foreground occluder matte segmenter."""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Literal

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session, resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
_SAM_INPUT_SIZE = 1024


def crop_alpha_matte(
    alpha_full_u8: np.ndarray,
    pad_px: int = 6,
) -> tuple[np.ndarray, list[int]] | None:
    """Crop an 8-bit full-frame alpha matte to its tight non-zero bounding box (+padding)."""
    h, w = alpha_full_u8.shape[:2]
    ys, xs = np.where(alpha_full_u8 > 8)
    if ys.size == 0 or xs.size == 0:
        return None
    x1 = max(0, int(xs.min()) - pad_px)
    y1 = max(0, int(ys.min()) - pad_px)
    x2 = min(w, int(xs.max()) + 1 + pad_px)
    y2 = min(h, int(ys.max()) + 1 + pad_px)
    if x2 <= x1 or y2 <= y1:
        return None
    return np.ascontiguousarray(alpha_full_u8[y1:y2, x1:x2]), [x1, y1, x2, y2]


def refine_binary_matte(mask_f32: np.ndarray, edge_aa_px: int = 1) -> np.ndarray:
    """Clean small speckles and apply crisp 1-2px anti-aliased edge smoothing (returns uint8 0..255)."""
    m = np.clip(mask_f32, 0.0, 1.0).astype(np.float32)
    binary = (m >= 0.5).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    if edge_aa_px > 0:
        k = int(edge_aa_px) * 2 + 1
        cleaned = cv2.GaussianBlur(cleaned, (k, k), 0)
    return cleaned


def _fallback_grabcut_matte(
    frame_bgr: np.ndarray,
    positive_points: list[list[float]],
    negative_points: list[list[float]],
    bbox: list[float] | None = None,
) -> tuple[np.ndarray, float]:
    """Deterministic OpenCV GrabCut / prompt-hull fallback when SAM 2.1 ONNX weights are unavailable."""
    fh, fw = frame_bgr.shape[:2]
    if bbox is not None and len(bbox) == 4:
        bx1, by1, bx2, by2 = [round(v) for v in bbox]
    elif positive_points:
        pts = np.asarray(positive_points, dtype=np.float32)
        pad = max(24, round(0.08 * max(fh, fw)))
        bx1 = int(np.min(pts[:, 0])) - pad
        by1 = int(np.min(pts[:, 1])) - pad
        bx2 = int(np.max(pts[:, 0])) + pad
        by2 = int(np.max(pts[:, 1])) + pad
    else:
        return np.zeros((fh, fw), dtype=np.uint8), 0.0

    bx1 = max(0, min(fw - 2, bx1))
    by1 = max(0, min(fh - 2, by1))
    bx2 = max(bx1 + 2, min(fw, bx2))
    by2 = max(by1 + 2, min(fh, by2))

    # Work inside an expanded ROI for speed
    roi_pad = max(16, int(0.25 * max(bx2 - bx1, by2 - by1)))
    rx1, ry1 = max(0, bx1 - roi_pad), max(0, by1 - roi_pad)
    rx2, ry2 = min(fw, bx2 + roi_pad), min(fh, by2 + roi_pad)
    roi = frame_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    if rh < 8 or rw < 8:
        return np.zeros((fh, fw), dtype=np.uint8), 0.0

    gc_mask = np.full((rh, rw), cv2.GC_PR_BGD, dtype=np.uint8)
    lx1, ly1 = max(0, bx1 - rx1), max(0, by1 - ry1)
    lx2, ly2 = min(rw, bx2 - rx1), min(rh, by2 - ry1)
    gc_mask[ly1:ly2, lx1:lx2] = cv2.GC_PR_FGD

    rad = max(3, min(12, min(bx2 - bx1, by2 - by1) // 8))
    has_fg = False
    for px, py in positive_points:
        cx, cy = round(px) - rx1, round(py) - ry1
        if 0 <= cx < rw and 0 <= cy < rh:
            cv2.circle(gc_mask, (cx, cy), rad, int(cv2.GC_FGD), -1)
            has_fg = True
    if not has_fg:
        cv2.circle(gc_mask, ((lx1 + lx2) // 2, (ly1 + ly2) // 2), rad, int(cv2.GC_FGD), -1)
    for nx, ny in negative_points:
        cx, cy = round(nx) - rx1, round(ny) - ry1
        if 0 <= cx < rw and 0 <= cy < rh:
            cv2.circle(gc_mask, (cx, cy), rad, int(cv2.GC_BGD), -1)

    fg_only = np.zeros((rh, rw), dtype=np.uint8)
    try:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(roi, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg_only = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg_only = np.zeros((rh, rw), dtype=np.uint8)

    # If GrabCut collapsed (e.g. uniform synthetic frame), draw crisp convex hull / ellipse over prompts
    if int(np.count_nonzero(fg_only)) < 16:
        fg_only = np.zeros((rh, rw), dtype=np.uint8)
        if len(positive_points) >= 3:
            pts_local = np.array(
                [[round(px) - rx1, round(py) - ry1] for px, py in positive_points],
                dtype=np.int32,
            )
            hull = cv2.convexHull(pts_local)
            cv2.fillConvexPoly(fg_only, hull, 255)
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1))
            fg_only = cv2.dilate(fg_only, dil_k)
        else:
            cx, cy = (lx1 + lx2) // 2, (ly1 + ly2) // 2
            ax, ay = max(4, (lx2 - lx1) // 2), max(4, (ly2 - ly1) // 2)
            cv2.ellipse(fg_only, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)

    full = np.zeros((fh, fw), dtype=np.uint8)
    full[ry1:ry2, rx1:rx2] = refine_binary_matte(fg_only.astype(np.float32) / 255.0, edge_aa_px=1)
    return full, 0.72


class SAM2MatteSegmenter:
    """Runs SAM 2.1 Hiera-Small ONNX encoder+decoder on GPU or CPU with LRU embedding caching."""

    def __init__(
        self,
        model_registry: ModelRegistry | None = None,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        *,
        auto_download: bool = False,
        enable_sam2: bool = True,
        max_cache_frames: int = 8,
    ) -> None:
        self.registry = model_registry
        self.device = device
        self.auto_download = auto_download
        self.enable_sam2 = enable_sam2
        self._max_cache_frames = max(1, int(max_cache_frames))

        self._enc_sess: Any = None
        self._dec_sess: Any = None
        self._load_attempted: bool = False
        self._embed_cache: OrderedDict[str, tuple[tuple[int, int], list[np.ndarray]]] = OrderedDict()

    @property
    def is_sam2_loaded(self) -> bool:
        return self._enc_sess is not None and self._dec_sess is not None

    def load(self) -> bool:
        if self._load_attempted:
            return self.is_sam2_loaded
        self._load_attempted = True
        if not self.enable_sam2 or self.registry is None:
            return False

        try:
            enc_path = self.registry.ensure_model("sam2_hiera_small_encoder", auto_download=self.auto_download)
            dec_path = self.registry.ensure_model("sam2_hiera_small_decoder", auto_download=self.auto_download)
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            logger.info("SAM 2.1 ONNX models unavailable (%s); using crisp GrabCut/hull fallback.", exc)
            return False

        providers = resolve_onnx_providers(self.device)
        try:
            self._enc_sess = create_onnx_session(enc_path, providers=providers)
            self._dec_sess = create_onnx_session(dec_path, providers=providers)
            logger.info("Loaded SAM 2.1 Hiera-Small ONNX encoder & decoder on %s.", providers[0])
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize SAM 2.1 ONNX sessions (%s); falling back.", exc)
            self._enc_sess = None
            self._dec_sess = None
            return False

    def _encode_frame(self, frame_bgr: np.ndarray, cache_key: str | None = None) -> list[np.ndarray]:
        assert self._enc_sess is not None
        fh, fw = frame_bgr.shape[:2]
        if cache_key and cache_key in self._embed_cache:
            cached_hw, cached_feats = self._embed_cache[cache_key]
            if cached_hw == (fh, fw):
                self._embed_cache.move_to_end(cache_key)
                return cached_feats

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (_SAM_INPUT_SIZE, _SAM_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        img_f = (resized.astype(np.float32) * (1.0 / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
        nchw = np.transpose(img_f, (2, 0, 1))[None, ...].astype(np.float32)

        enc_in = self._enc_sess.get_inputs()[0]
        if "float16" in str(enc_in.type).lower():
            nchw = nchw.astype(np.float16)
        feats = self._enc_sess.run(None, {enc_in.name: np.ascontiguousarray(nchw)})

        if cache_key:
            self._embed_cache[cache_key] = ((fh, fw), feats)
            while len(self._embed_cache) > self._max_cache_frames:
                self._embed_cache.popitem(last=False)
        return feats

    def _decode_prompts(
        self,
        feats: list[np.ndarray],
        orig_hw: tuple[int, int],
        positive_points: list[list[float]],
        negative_points: list[list[float]],
        bbox: list[float] | None = None,
    ) -> tuple[np.ndarray, float]:
        assert self._dec_sess is not None
        fh, fw = orig_hw
        sx = float(_SAM_INPUT_SIZE) / float(max(1, fw))
        sy = float(_SAM_INPUT_SIZE) / float(max(1, fh))

        pts_list: list[list[float]] = []
        lbl_list: list[int] = []
        for px, py in positive_points:
            pts_list.append([float(px) * sx, float(py) * sy])
            lbl_list.append(1)
        for nx, ny in negative_points:
            pts_list.append([float(nx) * sx, float(ny) * sy])
            lbl_list.append(0)

        # Include box corners as SAM box tokens (labels 2 & 3) if decoder has no dedicated input_boxes
        dec_inputs = self._dec_sess.get_inputs()
        has_box_input = any("box" in i.name.lower() for i in dec_inputs)
        if bbox is not None and len(bbox) == 4 and not has_box_input:
            pts_list.append([float(bbox[0]) * sx, float(bbox[1]) * sy])
            lbl_list.append(2)
            pts_list.append([float(bbox[2]) * sx, float(bbox[3]) * sy])
            lbl_list.append(3)

        if not pts_list:
            # Synthesize center positive point from bbox or image center
            if bbox is not None and len(bbox) == 4:
                pts_list.append([0.5 * (bbox[0] + bbox[2]) * sx, 0.5 * (bbox[1] + bbox[3]) * sy])
            else:
                pts_list.append([_SAM_INPUT_SIZE * 0.5, _SAM_INPUT_SIZE * 0.5])
            lbl_list.append(1)

        feed: dict[str, np.ndarray] = {}
        # Map encoder feature outputs (typically 3 pyramid levels: 256x256, 128x128, 64x64)
        embed_inputs = [
            inp for inp in dec_inputs if "embed" in inp.name.lower() or "feat" in inp.name.lower()
        ]
        # Match by spatial H/W rank so ordering differences between onnx-community & vietanhdev are resolved safely
        feats_by_hw = sorted(feats, key=lambda arr: int(arr.shape[-1]) if arr.ndim >= 3 else 0)
        embed_inputs_sorted = sorted(
            embed_inputs,
            key=lambda inp: (
                int(inp.shape[-1])
                if len(inp.shape) >= 3 and isinstance(inp.shape[-1], int)
                else (64 if "2" in inp.name or "embed" in inp.name else 128 if "1" in inp.name else 256)
            ),
        )
        for inp, f_arr in zip(embed_inputs_sorted, feats_by_hw):
            target_dtype = np.float16 if "float16" in str(inp.type).lower() else np.float32
            feed[inp.name] = np.ascontiguousarray(f_arr.astype(target_dtype))

        pts_arr = np.asarray(pts_list, dtype=np.float32)
        lbl_arr = np.asarray(lbl_list, dtype=np.int64)
        for inp in dec_inputs:
            if inp.name in feed:
                continue
            lname = inp.name.lower()
            rank = len(inp.shape)
            is_fp16 = "float16" in str(inp.type).lower()
            is_f32 = "float" in str(inp.type).lower()
            if "point" in lname and "label" not in lname:
                arr = pts_arr[None, None, :, :] if rank == 4 else pts_arr[None, :, :]
                feed[inp.name] = np.ascontiguousarray(arr.astype(np.float16 if is_fp16 else np.float32))
            elif "label" in lname:
                arr = lbl_arr[None, None, :] if rank == 3 else lbl_arr[None, :]
                dtype = np.float16 if is_fp16 else (np.float32 if is_f32 else np.int64)
                feed[inp.name] = np.ascontiguousarray(arr.astype(dtype))
            elif "box" in lname:
                if bbox is not None and len(bbox) == 4:
                    box_arr = np.array(
                        [[float(bbox[0]) * sx, float(bbox[1]) * sy, float(bbox[2]) * sx, float(bbox[3]) * sy]],
                        dtype=np.float32,
                    )
                else:
                    box_arr = np.zeros((0, 4), dtype=np.float32)
                arr = box_arr[None, :, :] if rank == 3 else box_arr
                feed[inp.name] = np.ascontiguousarray(arr.astype(np.float16 if is_fp16 else np.float32))
            elif "has_mask" in lname:
                feed[inp.name] = np.zeros((1,), dtype=np.float16 if is_fp16 else np.float32)
            elif "mask_input" in lname:
                feed[inp.name] = np.zeros((1, 1, 256, 256), dtype=np.float16 if is_fp16 else np.float32)
            elif "orig_im_size" in lname:
                feed[inp.name] = np.array([fh, fw], dtype=np.int32 if "int32" in str(inp.type).lower() else np.float32)

        raw_outs = self._dec_sess.run(None, feed)
        out_names = [o.name.lower() for o in self._dec_sess.get_outputs()]
        iou_arr = None
        mask_arr = None
        for name, val in zip(out_names, raw_outs):
            if "iou" in name:
                iou_arr = np.asarray(val, dtype=np.float32)
            elif "mask" in name and "low_res" not in name:
                mask_arr = np.asarray(val, dtype=np.float32)
        if mask_arr is None:
            mask_arr = max((np.asarray(v, dtype=np.float32) for v in raw_outs), key=lambda a: a.size)

        # Normalize mask tensor to (M, H, W)
        while mask_arr.ndim > 3:
            mask_arr = mask_arr[0]
        if mask_arr.ndim == 2:
            mask_arr = mask_arr[None, :, :]

        best_idx = 0
        best_iou = 0.85
        if iou_arr is not None and iou_arr.size >= mask_arr.shape[0]:
            flat_iou = iou_arr.reshape(-1)[: mask_arr.shape[0]]
            best_idx = int(np.argmax(flat_iou))
            best_iou = float(np.clip(flat_iou[best_idx], 0.0, 1.0))

        logits = mask_arr[best_idx]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        full_probs = cv2.resize(probs, (fw, fh), interpolation=cv2.INTER_LINEAR)
        alpha_u8 = refine_binary_matte(full_probs, edge_aa_px=1)
        return alpha_u8, best_iou

    def segment_frame(
        self,
        frame_bgr: np.ndarray,
        positive_points: list[list[float]],
        negative_points: list[list[float]] | None = None,
        *,
        bbox: list[float] | None = None,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, list[int], float]:
        """Segment a foreground occluder on `frame_bgr`; returns `(cropped_alpha_u8, matte_bbox, score)`."""
        neg_pts = negative_points or []
        full_alpha: np.ndarray | None = None
        score = 0.0

        if self.load():
            try:
                feats = self._encode_frame(frame_bgr, cache_key=cache_key)
                full_alpha, score = self._decode_prompts(
                    feats,
                    (frame_bgr.shape[0], frame_bgr.shape[1]),
                    positive_points,
                    neg_pts,
                    bbox=bbox,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("SAM 2.1 ONNX inference failed (%s); falling back to GrabCut.", exc)
                full_alpha = None

        if full_alpha is None:
            full_alpha, score = _fallback_grabcut_matte(frame_bgr, positive_points, neg_pts, bbox=bbox)

        cropped = crop_alpha_matte(full_alpha, pad_px=4)
        if cropped is None:
            fh, fw = frame_bgr.shape[:2]
            return np.zeros((2, 2), dtype=np.uint8), [0, 0, min(2, fw), min(2, fh)], 0.0
        matte_u8, matte_bbox = cropped
        return matte_u8, matte_bbox, round(float(score), 4)

    def propagate_prompts(
        self,
        frames_by_idx: dict[int, np.ndarray],
        anchor_frame_idx: int,
        positive_points: list[list[float]],
        negative_points: list[list[float]] | None = None,
        *,
        bbox: list[float] | None = None,
    ) -> dict[int, tuple[np.ndarray, list[int], float]]:
        """Segment `anchor_frame_idx` and propagate prompt points forward & backward via LK optical flow."""
        if anchor_frame_idx not in frames_by_idx:
            return {}
        neg_pts = list(negative_points or [])
        results: dict[int, tuple[np.ndarray, list[int], float]] = {}

        anchor_frame = frames_by_idx[anchor_frame_idx]
        results[anchor_frame_idx] = self.segment_frame(
            anchor_frame,
            positive_points,
            neg_pts,
            bbox=bbox,
            cache_key=f"f{anchor_frame_idx}",
        )

        sorted_idxs = sorted(frames_by_idx.keys())
        anchor_pos = sorted_idxs.index(anchor_frame_idx)
        lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        }

        def _walk(step_indices: list[int]) -> None:
            prev_gray = cv2.cvtColor(anchor_frame, cv2.COLOR_BGR2GRAY)
            cur_pos = np.asarray(positive_points, dtype=np.float32).reshape(-1, 1, 2) if positive_points else None
            cur_neg = np.asarray(neg_pts, dtype=np.float32).reshape(-1, 1, 2) if neg_pts else None
            cur_bbox = list(bbox) if bbox is not None else None
            for fidx in step_indices:
                frame = frames_by_idx[fidx]
                fh, fw = frame.shape[:2]
                nxt_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                shift = np.zeros(2, dtype=np.float32)

                if cur_pos is not None and len(cur_pos) > 0:
                    nxt_p, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, nxt_gray, cur_pos, None, **lk_params)
                    if nxt_p is not None and st is not None and np.any(st.ravel() == 1):
                        good = st.ravel() == 1
                        shift = np.mean(nxt_p[good, 0, :] - cur_pos[good, 0, :], axis=0)
                        merged = cur_pos.copy()
                        merged[good] = nxt_p[good]
                        merged[~good, 0, :] += shift
                        merged[:, 0, 0] = np.clip(merged[:, 0, 0], 0.0, float(fw - 1))
                        merged[:, 0, 1] = np.clip(merged[:, 0, 1], 0.0, float(fh - 1))
                        cur_pos = merged
                if cur_neg is not None and len(cur_neg) > 0:
                    nxt_n, st_n, _ = cv2.calcOpticalFlowPyrLK(prev_gray, nxt_gray, cur_neg, None, **lk_params)
                    if nxt_n is not None and st_n is not None and np.any(st_n.ravel() == 1):
                        good_n = st_n.ravel() == 1
                        merged_n = cur_neg.copy()
                        merged_n[good_n] = nxt_n[good_n]
                        merged_n[:, 0, 0] = np.clip(merged_n[:, 0, 0], 0.0, float(fw - 1))
                        merged_n[:, 0, 1] = np.clip(merged_n[:, 0, 1], 0.0, float(fh - 1))
                        cur_neg = merged_n
                if cur_bbox is not None and len(cur_bbox) == 4:
                    cur_bbox = [
                        float(np.clip(cur_bbox[0] + shift[0], 0.0, float(fw - 1))),
                        float(np.clip(cur_bbox[1] + shift[1], 0.0, float(fh - 1))),
                        float(np.clip(cur_bbox[2] + shift[0], 1.0, float(fw))),
                        float(np.clip(cur_bbox[3] + shift[1], 1.0, float(fh))),
                    ]

                pos_list = cur_pos[:, 0, :].tolist() if cur_pos is not None else []
                neg_list = cur_neg[:, 0, :].tolist() if cur_neg is not None else []
                matte_u8, mbox, sc = self.segment_frame(
                    frame,
                    pos_list,
                    neg_list,
                    bbox=cur_bbox,
                    cache_key=f"f{fidx}",
                )
                if sc > 0.0:
                    results[fidx] = (matte_u8, mbox, sc)
                prev_gray = nxt_gray

        if anchor_pos + 1 < len(sorted_idxs):
            _walk(sorted_idxs[anchor_pos + 1 :])
        if anchor_pos > 0:
            _walk(list(reversed(sorted_idxs[:anchor_pos])))
        return results
