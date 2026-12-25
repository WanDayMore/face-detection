"""Stage 1 Foreground Occluder Detection, Persistent Tracking, Matte Storage & Edit Resolution."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session, resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.storage.schemas import (
    BodyPartAnnotation,
    ClothingAnnotation,
    FaceOcclusionAnnotation,
    FrameDetection,
    FrameRecord,
    OccluderEditFile,
    OccluderTrackSummary,
    TrackEditFile,
    TrackSpan,
)
from face_pipeline.storage.workspace import atomic_write_bytes

from .detector import align_face_5pt
from .edits import TrackResolver, iter_chunk_records
from .sam2_matting import SAM2MatteSegmenter, crop_alpha_matte, refine_binary_matte

logger = logging.getLogger(__name__)

# Clothing/wardrobe categories capable of crossing in front of a face
_FACE_OCCLUDING_CLOTHES: frozenset[str] = frozenset(
    {"hat", "sunglasses", "scarf", "bag", "upper_clothes", "dress", "coat", "hair"}
)


def _expand_box(bbox: list[float], fw: int, fh: int, margin_ratio: float = 0.15) -> list[float]:
    x1, y1, x2, y2 = bbox[:4]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    mx, my = bw * margin_ratio, bh * margin_ratio
    return [
        max(0.0, x1 - mx),
        max(0.0, y1 - my),
        min(float(fw), x2 + mx),
        min(float(fh), y2 + my),
    ]


def _box_intersection(a: list[float], b: list[float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    return max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)


def _box_iou(a: list[float], b: list[float]) -> float:
    inter = _box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _point_in_box(pt: list[float], box: list[float]) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


@dataclass
class _OccluderCandidate:
    kind: str
    label: str
    bbox: list[float]
    target_track_ids: list[int]
    overlap_ratio: float
    positive_points: list[list[float]]
    negative_points: list[list[float]]
    score: float
    prior_mask_full: np.ndarray | None = None


@dataclass
class _ActiveOccluderState:
    occluder_id: str
    kind: str
    label: str
    last_bbox: list[float]
    last_frame_idx: int


class ForegroundOccluderTracker:
    """Detects foreground objects overlapping tracked faces and generates crisp SAM 2.1 ONNX mattes."""

    def __init__(
        self,
        occluders_dir: Path,
        *,
        model_registry: ModelRegistry | None = None,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        use_sam2: bool = True,
        enable_xseg_prop_trigger: bool = True,
        auto_download: bool = False,
        sam2_segmenter: SAM2MatteSegmenter | None = None,
    ) -> None:
        self.occluders_dir = occluders_dir
        self.occluders_dir.mkdir(parents=True, exist_ok=True)
        self.registry = model_registry
        self.device = device
        self.enable_xseg_prop_trigger = enable_xseg_prop_trigger
        self.auto_download = auto_download

        self.sam2 = sam2_segmenter or SAM2MatteSegmenter(
            model_registry=model_registry,
            device=device,
            auto_download=auto_download,
            enable_sam2=use_sam2,
        )
        self._xseg_sess: Any = None
        self._xseg_load_attempted = False
        self._next_occ_num = 1
        self._active: dict[str, _ActiveOccluderState] = {}

    def _load_xseg(self) -> Any:
        if self._xseg_load_attempted:
            return self._xseg_sess
        self._xseg_load_attempted = True
        if not self.enable_xseg_prop_trigger or self.registry is None:
            return None
        try:
            xseg_path = self.registry.model_path("face_occluder")
            if not xseg_path.is_file() and self.auto_download:
                xseg_path = self.registry.ensure_model("face_occluder", auto_download=True)
            if xseg_path.is_file():
                providers = resolve_onnx_providers(self.device)
                self._xseg_sess = create_onnx_session(xseg_path, providers=providers)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Optional XSeg prop trigger unavailable: %s", exc)
            self._xseg_sess = None
        return self._xseg_sess

    def _detect_xseg_unknown_props(
        self,
        frame_bgr: np.ndarray,
        faces: list[FrameDetection],
        existing_boxes: list[list[float]],
    ) -> list[_OccluderCandidate]:
        """Discover arbitrary foreground props (phones, cups, mics, pillows) via `dfl_xseg.onnx` holes."""
        sess = self._load_xseg()
        if sess is None or not faces:
            return []

        fh, fw = frame_bgr.shape[:2]
        in_info = sess.get_inputs()[0]
        in_shape = in_info.shape
        is_nchw = len(in_shape) == 4 and in_shape[1] == 3 and in_shape[3] != 3
        size = int(in_shape[2] if is_nchw else in_shape[1]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 256

        # Inner face ellipse mask in crop coordinates (ignores background corners outside face)
        yy, xx = np.ogrid[:size, :size]
        cy, cx = size * 0.52, size * 0.50
        inner_ellipse = (((xx - cx) / (size * 0.34)) ** 2 + ((yy - cy) / (size * 0.40)) ** 2) <= 1.0

        cands: list[_OccluderCandidate] = []
        for face in faces:
            kps = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
            crop, M = align_face_5pt(frame_bgr, kps, image_size=size)
            inv_m = cv2.invertAffineTransform(M)

            inp = crop.astype(np.float32) * (1.0 / 255.0)
            tensor = np.transpose(inp, (2, 0, 1))[None, ...] if is_nchw else inp[None, ...]
            try:
                raw = sess.run(None, {in_info.name: np.ascontiguousarray(tensor, dtype=np.float32)})[0]
            except Exception as exc:  # noqa: BLE001
                logger.debug("XSeg prop trigger inference skipped: %s", exc)
                continue
            arr = np.asarray(raw, dtype=np.float32)
            while arr.ndim > 2:
                arr = arr[0] if arr.shape[0] == 1 else arr[:, :, 0]
            if arr.max() > 1.5:
                arr = arr / 255.0
            if arr.shape != (size, size):
                arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)

            hole_bin = ((arr < 0.35) & inner_ellipse).astype(np.uint8)
            n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(hole_bin, connectivity=8)
            min_hole_area = max(64, int(size * size * 0.02))
            for lbl in range(1, n_labels):
                area_px = int(stats[lbl, cv2.CC_STAT_AREA])
                if area_px < min_hole_area:
                    continue
                comp_mask = (labels == lbl).astype(np.uint8) * 255
                full_mask = cv2.warpAffine(
                    comp_mask,
                    inv_m,
                    (fw, fh),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                cropped = crop_alpha_matte(full_mask, pad_px=4)
                if cropped is None:
                    continue
                _, mbox = cropped
                mbox_f = [float(v) for v in mbox]
                # Skip if already explained by a hand or clothing trigger
                if any(_box_iou(mbox_f, eb) >= 0.35 for eb in existing_boxes):
                    continue

                # Map hole centroid as positive prompt, high-confidence skin points as negative prompts
                c_xy = np.array([[float(centroids[lbl][0]), float(centroids[lbl][1]), 1.0]], dtype=np.float32)
                pos_full = (c_xy @ inv_m.T)[0]
                neg_pts: list[list[float]] = []
                for pt in face.kps:
                    if not _point_in_box(pt, mbox_f):
                        neg_pts.append([float(pt[0]), float(pt[1])])

                face_area = max(1.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
                ov = min(1.0, _box_intersection(mbox_f, face.bbox) / face_area)
                if ov < 0.02:
                    continue
                cands.append(
                    _OccluderCandidate(
                        kind="object",
                        label="Foreground Prop",
                        bbox=mbox_f,
                        target_track_ids=[face.track_id],
                        overlap_ratio=round(ov, 4),
                        positive_points=[[float(pos_full[0]), float(pos_full[1])]],
                        negative_points=neg_pts,
                        score=0.80,
                        prior_mask_full=full_mask,
                    )
                )
        return cands

    def _collect_candidates(
        self,
        frame_bgr: np.ndarray,
        faces: list[FrameDetection],
        body_parts: list[BodyPartAnnotation],
        clothes: list[ClothingAnnotation],
    ) -> list[_OccluderCandidate]:
        fh, fw = frame_bgr.shape[:2]
        expanded_faces = [(f, _expand_box(f.bbox, fw, fh, margin_ratio=0.15)) for f in faces]
        cands: list[_OccluderCandidate] = []
        used_boxes: list[list[float]] = []

        # 1. MediaPipe Hands & Arms overlapping any tracked face
        for bp in body_parts:
            if bp.kind not in ("hand_left", "hand_right", "hand", "arm"):
                continue
            hit_tids: list[int] = []
            max_ov = 0.0
            neg_pts: list[list[float]] = []
            for face, exp_box in expanded_faces:
                inter = _box_intersection(bp.bbox, exp_box)
                if inter <= 0.0:
                    continue
                face_area = max(1.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
                ov = inter / face_area
                if ov >= 0.025:
                    hit_tids.append(face.track_id)
                    max_ov = max(max_ov, min(1.0, ov))
                    for pt in face.kps:
                        if not _point_in_box(pt, bp.bbox):
                            neg_pts.append([float(pt[0]), float(pt[1])])
            if not hit_tids:
                continue

            # Sample up to 6 spread-out hand keypoints as crisp SAM 2 positive prompts
            pos_pts: list[list[float]] = []
            if bp.keypoints:
                step = max(1, len(bp.keypoints) // 6)
                pos_pts = [[float(p[0]), float(p[1])] for p in bp.keypoints[::step][:6]]
            if not pos_pts:
                pos_pts = [[0.5 * (bp.bbox[0] + bp.bbox[2]), 0.5 * (bp.bbox[1] + bp.bbox[3])]]

            kind = "hand" if bp.kind.startswith("hand") else "arm"
            lbl = (
                "Left Hand"
                if bp.kind == "hand_left"
                else ("Right Hand" if bp.kind == "hand_right" else ("Hand" if kind == "hand" else "Arm"))
            )
            cands.append(
                _OccluderCandidate(
                    kind=kind,
                    label=lbl,
                    bbox=list(bp.bbox),
                    target_track_ids=sorted(set(hit_tids)),
                    overlap_ratio=round(max_ov, 4),
                    positive_points=pos_pts,
                    negative_points=neg_pts,
                    score=float(bp.score),
                )
            )
            used_boxes.append(list(bp.bbox))

        # 2. SegFormer Accessories / Wardrobe / Hair crossing the face interior
        for cl in clothes:
            cat = cl.category.lower().strip()
            if cat not in _FACE_OCCLUDING_CLOTHES:
                continue
            hit_tids = []
            max_ov = 0.0
            neg_pts = []
            for face, exp_box in expanded_faces:
                # Require overlap with the core face box (not just margin) so hats above forehead aren't false positives
                inter = _box_intersection(cl.bbox, face.bbox)
                if inter <= 0.0:
                    continue
                face_area = max(1.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
                ov = inter / face_area
                if ov >= 0.04:
                    hit_tids.append(face.track_id)
                    max_ov = max(max_ov, min(1.0, ov))
                    for pt in face.kps:
                        if not _point_in_box(pt, cl.bbox):
                            neg_pts.append([float(pt[0]), float(pt[1])])
            if not hit_tids:
                continue
            if any(_box_iou(cl.bbox, ub) >= 0.55 for ub in used_boxes):
                continue

            cx = 0.5 * (cl.bbox[0] + cl.bbox[2])
            cy = 0.5 * (cl.bbox[1] + cl.bbox[3])
            cands.append(
                _OccluderCandidate(
                    kind=cat,
                    label=cat.replace("_", " ").title(),
                    bbox=list(cl.bbox),
                    target_track_ids=sorted(set(hit_tids)),
                    overlap_ratio=round(max_ov, 4),
                    positive_points=[[cx, cy]],
                    negative_points=neg_pts,
                    score=float(cl.score),
                )
            )
            used_boxes.append(list(cl.bbox))

        # 3. Unknown foreground prop discovery via `dfl_xseg.onnx` hole discrepancy
        cands.extend(self._detect_xseg_unknown_props(frame_bgr, faces, used_boxes))
        return cands

    def _assign_occluder_id(self, frame_idx: int, cand: _OccluderCandidate) -> str:
        best_id: str | None = None
        best_iou = 0.15
        for oid, st in list(self._active.items()):
            if (frame_idx - st.last_frame_idx) > 20:
                continue
            if st.kind != cand.kind:
                continue
            iou = _box_iou(st.last_bbox, cand.bbox)
            if iou > best_iou:
                best_iou = iou
                best_id = oid
        if best_id is not None:
            st = self._active[best_id]
            st.last_bbox = list(cand.bbox)
            st.last_frame_idx = frame_idx
            return best_id

        oid = f"occ_{self._next_occ_num}"
        self._next_occ_num += 1
        self._active[oid] = _ActiveOccluderState(
            occluder_id=oid,
            kind=cand.kind,
            label=cand.label,
            last_bbox=list(cand.bbox),
            last_frame_idx=frame_idx,
        )
        return oid

    def detect_frame_occluders(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        faces: list[FrameDetection],
        body_parts: list[BodyPartAnnotation],
        clothes: list[ClothingAnnotation],
    ) -> list[FaceOcclusionAnnotation]:
        """Detect foreground occluders on `frame_idx`, generate crisp alpha mattes, and save PNGs."""
        if not faces:
            return []

        cands = self._collect_candidates(frame_bgr, faces, body_parts, clothes)
        if not cands:
            return []

        out: list[FaceOcclusionAnnotation] = []
        for cand in cands:
            occ_id = self._assign_occluder_id(frame_idx, cand)
            # Generate crisp SAM 2.1 ONNX alpha matte (or prior XSeg/GrabCut fallback)
            matte_u8, mbox, seg_score = self.sam2.segment_frame(
                frame_bgr,
                cand.positive_points,
                cand.negative_points,
                bbox=cand.bbox,
                cache_key=f"s1_f{frame_idx}",
            )
            if seg_score <= 0.0 and cand.prior_mask_full is not None:
                refined = refine_binary_matte(cand.prior_mask_full.astype(np.float32) / 255.0, edge_aa_px=1)
                cropped = crop_alpha_matte(refined, pad_px=4)
                if cropped is None:
                    continue
                matte_u8, mbox = cropped
                seg_score = cand.score

            if matte_u8.size == 0 or int(np.count_nonzero(matte_u8 > 24)) < 16:
                continue

            matte_rel = f"stage1/occluders/{occ_id}/f{frame_idx:06d}.png"
            matte_path = self.occluders_dir / occ_id / f"f{frame_idx:06d}.png"
            ok, buf = cv2.imencode(".png", matte_u8)
            if not ok:
                continue
            atomic_write_bytes(matte_path, buf.tobytes())

            out.append(
                FaceOcclusionAnnotation(
                    occluder_id=occ_id,
                    kind=cand.kind,
                    label=self._active[occ_id].label,
                    bbox=[round(float(v), 1) for v in mbox],
                    matte_bbox=[int(v) for v in mbox],
                    matte_rel_path=matte_rel,
                    target_track_ids=cand.target_track_ids,
                    overlap_ratio=cand.overlap_ratio,
                    score=round(float(max(cand.score, seg_score)), 4),
                    holdout_enabled=True,
                    source="auto",
                )
            )
        return out


def apply_occluder_edits_to_frame(
    record: FrameRecord,
    occluder_edits: OccluderEditFile | None = None,
) -> list[FaceOcclusionAnnotation]:
    """Merge automatic `record.face_occlusions` with non-destructive `occluder_edits.json` overrides & manual frames."""
    overrides = occluder_edits.overrides if occluder_edits is not None else {}
    resolved: dict[str, FaceOcclusionAnnotation] = {}

    for occ in record.face_occlusions:
        ov = overrides.get(occ.occluder_id)
        if ov is not None:
            if ov.deleted:
                continue
            resolved[occ.occluder_id] = occ.model_copy(
                update={
                    "label": ov.label if ov.label is not None else occ.label,
                    "holdout_enabled": (
                        ov.holdout_enabled if ov.holdout_enabled is not None else occ.holdout_enabled
                    ),
                }
            )
        else:
            resolved[occ.occluder_id] = occ

    # Inject manual click-created or refined frames
    for oid, ov in overrides.items():
        if ov.deleted or not ov.manual_frames:
            continue
        for mf in ov.manual_frames:
            if mf.frame_idx == record.frame_idx:
                resolved[oid] = FaceOcclusionAnnotation(
                    occluder_id=oid,
                    kind=ov.kind,
                    label=ov.label or "Manual Occluder",
                    bbox=list(mf.bbox),
                    matte_bbox=list(mf.matte_bbox),
                    matte_rel_path=mf.matte_rel_path,
                    target_track_ids=list(mf.target_track_ids),
                    overlap_ratio=mf.overlap_ratio,
                    score=mf.score,
                    holdout_enabled=True if ov.holdout_enabled is None else ov.holdout_enabled,
                    source="manual",
                )

    return sorted(resolved.values(), key=lambda o: o.occluder_id)


def build_occluder_summaries(
    chunk_paths: list[Path],
    fps: float,
    *,
    edits: TrackEditFile | None = None,
    occluder_edits: OccluderEditFile | None = None,
) -> list[OccluderTrackSummary]:
    """Aggregate per-frame foreground occluders (auto + manual edits) into contiguous timeline summaries."""
    resolver = TrackResolver(edits) if edits is not None else None
    safe_fps = fps if fps > 0 else 30.0
    span_gap_frames = max(4, round(safe_fps * 0.4))

    # Map occ_id -> list of (frame_idx, pts_sec, FaceOcclusionAnnotation)
    grouped: dict[str, list[tuple[int, float, FaceOcclusionAnnotation]]] = defaultdict(list)
    seen_frames: set[int] = set()

    for raw_rec in iter_chunk_records(chunk_paths):
        rec = resolver.resolve_frame(raw_rec, drop_ignored=False) if resolver is not None else raw_rec
        seen_frames.add(rec.frame_idx)
        occs = apply_occluder_edits_to_frame(rec, occluder_edits)
        for occ in occs:
            # Remap target_track_ids through TrackResolver if available
            tids = (
                sorted({resolver.resolve_track_id(t, rec.frame_idx) for t in occ.target_track_ids})
                if resolver is not None
                else occ.target_track_ids
            )
            grouped[occ.occluder_id].append(
                (rec.frame_idx, rec.pts_sec, occ.model_copy(update={"target_track_ids": tids}))
            )

    # Also include any manual occluder frames outside existing chunk records (e.g., if added before chunks exist)
    if occluder_edits is not None:
        for oid, ov in occluder_edits.overrides.items():
            if ov.deleted:
                continue
            for mf in ov.manual_frames:
                if mf.frame_idx in seen_frames:
                    continue
                occ = FaceOcclusionAnnotation(
                    occluder_id=oid,
                    kind=ov.kind,
                    label=ov.label or "Manual Occluder",
                    bbox=list(mf.bbox),
                    matte_bbox=list(mf.matte_bbox),
                    matte_rel_path=mf.matte_rel_path,
                    target_track_ids=list(mf.target_track_ids),
                    overlap_ratio=mf.overlap_ratio,
                    score=mf.score,
                    holdout_enabled=True if ov.holdout_enabled is None else ov.holdout_enabled,
                    source="manual",
                )
                grouped[oid].append((mf.frame_idx, round(mf.frame_idx / safe_fps, 4), occ))

    summaries: list[OccluderTrackSummary] = []
    for oid, items in sorted(grouped.items()):
        items.sort(key=lambda x: x[0])
        # Build contiguous TrackSpans
        spans: list[TrackSpan] = []
        s_f, s_t = items[0][0], items[0][1]
        prev_f, prev_t = s_f, s_t
        cnt = 1
        for fidx, pts, _ in items[1:]:
            if (fidx - prev_f) > span_gap_frames:
                spans.append(
                    TrackSpan(
                        start_frame=s_f,
                        end_frame=prev_f,
                        start_sec=round(s_t, 3),
                        end_sec=round(prev_t, 3),
                        frame_count=cnt,
                    )
                )
                s_f, s_t = fidx, pts
                cnt = 1
            else:
                cnt += 1
            prev_f, prev_t = fidx, pts
        spans.append(
            TrackSpan(
                start_frame=s_f,
                end_frame=prev_f,
                start_sec=round(s_t, 3),
                end_sec=round(prev_t, 3),
                frame_count=cnt,
            )
        )

        best_item = max(items, key=lambda x: (x[2].overlap_ratio, x[2].score))
        all_tids = sorted({tid for _, _, occ in items for tid in occ.target_track_ids})
        last_occ = items[-1][2]
        summaries.append(
            OccluderTrackSummary(
                occluder_id=oid,
                kind=last_occ.kind,
                label=last_occ.label,
                source=last_occ.source,
                holdout_enabled=last_occ.holdout_enabled,
                target_track_ids=all_tids,
                frame_count=len(items),
                best_frame=best_item[0],
                max_overlap_ratio=round(float(best_item[2].overlap_ratio), 4),
                sample_matte_rel_path=best_item[2].matte_rel_path or None,
                spans=spans,
            )
        )

    summaries.sort(key=lambda s: (-s.frame_count, s.occluder_id))
    return summaries
