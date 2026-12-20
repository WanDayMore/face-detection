"""Stage 2B Aligned Faceset Exporter (256/512 PNG crops, landmarks JSON, and masks per Track ID)."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from typing import Literal

import cv2
import numpy as np

from face_pipeline.config import FacesetExportConfig, resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import align_face_5pt, compute_frontality_score
from face_pipeline.stage1.edits import TrackResolver, iter_chunk_records
from face_pipeline.storage.schemas import FrameRecord
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_json
from face_pipeline.video.reader import iter_video_frames

from .blending import FaceCompositor
from .reference_fusion import compute_laplacian_sharpness

ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


class AlignedFacesetExporter:
    """Exports aligned training datasets (`facesets/track_<id>/`) ready for Colab custom model training."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        device: Literal["auto", "cpu", "cuda"] = "auto",
    ) -> None:
        self.ws = workspace
        self.device = device
        self.registry = ModelRegistry(workspace.models_dir)

    def run(
        self,
        project_id: str,
        config: FacesetExportConfig | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> dict[int, dict]:
        cfg = config or FacesetExportConfig()
        manifest = self.ws.load_project(project_id)
        video_path = self.ws.resolve_project_path(project_id, manifest.video.relative_path)
        chunk_paths = sorted(self.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
        if not chunk_paths:
            raise RuntimeError("Stage 1 tracking data not found; run Stage 1 before exporting facesets.")

        edits = self.ws.load_edits(project_id)
        resolver = TrackResolver(edits)
        target_tids = set(cfg.track_ids) if cfg.track_ids else None

        # Pre-index eligible detections by frame_idx
        frames_needed: dict[int, FrameRecord] = {}
        for raw_rec in iter_chunk_records(chunk_paths):
            rec = resolver.resolve_frame(raw_rec, drop_ignored=True)
            eligible = [
                f
                for f in rec.faces
                if f.det_score >= cfg.min_det_score
                and (target_tids is None or f.track_id in target_tids)
            ]
            if eligible:
                frames_needed[rec.frame_idx] = rec.model_copy(update={"faces": eligible})

        compositor = FaceCompositor(use_occlusion_mask=cfg.export_masks, color_transfer=False)
        if cfg.export_masks:
            occ_path = self.registry.model_path("face_occluder")
            if occ_path.is_file():
                compositor.load_occluder(resolve_onnx_providers(self.device), occ_path)

        counts: dict[int, int] = defaultdict(int)
        seen_samples: dict[int, int] = defaultdict(int)
        metadata_by_track: dict[int, list[dict]] = defaultdict(list)

        facesets_root = self.ws.facesets_dir(project_id)
        total_frames = max(1, manifest.video.frame_count)
        t_start = time.perf_counter()
        last_report = t_start

        for df in iter_video_frames(video_path, fps_hint=manifest.video.fps):
            rec = frames_needed.get(df.frame_idx)
            if rec is None:
                continue

            for face in rec.faces:
                tid = face.track_id
                if counts[tid] >= cfg.max_images_per_track:
                    continue
                sample_idx = seen_samples[tid]
                seen_samples[tid] += 1
                if sample_idx % cfg.sample_every_n != 0:
                    continue

                kps = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
                aligned, M = align_face_5pt(df.bgr, kps, image_size=cfg.image_size)
                tdir = facesets_root / f"track_{tid}"
                img_dir = tdir / "images"
                mask_dir = tdir / "masks"
                img_dir.mkdir(parents=True, exist_ok=True)
                if cfg.export_masks:
                    mask_dir.mkdir(parents=True, exist_ok=True)

                fname = f"frame_{df.frame_idx:06d}.png"
                cv2.imwrite(str(img_dir / fname), aligned)

                mask_rel = None
                if cfg.export_masks:
                    mask = compositor.build_soft_mask(aligned)
                    cv2.imwrite(str(mask_dir / fname), np.clip(mask * 255.0, 0, 255).astype(np.uint8))
                    mask_rel = f"masks/{fname}"

                # Transform 5-pt landmarks into aligned crop coordinates
                ones = np.ones((5, 1), dtype=np.float32)
                aligned_kps = (np.hstack([kps, ones]) @ M.T).tolist()
                metadata_by_track[tid].append(
                    {
                        "frame_idx": df.frame_idx,
                        "pts_sec": rec.pts_sec,
                        "image": f"images/{fname}",
                        "mask": mask_rel,
                        "det_score": face.det_score,
                        "frontality": round(compute_frontality_score(kps), 4),
                        "sharpness": round(compute_laplacian_sharpness(aligned), 2),
                        "aligned_kps": [[round(p[0], 2), round(p[1], 2)] for p in aligned_kps],
                        "affine_matrix": [[round(float(x), 6) for x in row] for row in M.tolist()],
                    }
                )
                counts[tid] += 1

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
                    f"Exporting aligned facesets ({sum(counts.values())} crops saved)",
                )
                last_report = now

        summary: dict[int, dict] = {}
        for tid, items in metadata_by_track.items():
            tdir = facesets_root / f"track_{tid}"
            manifest_data = {
                "project_id": project_id,
                "track_id": tid,
                "label": resolver.label_for(tid),
                "image_size": cfg.image_size,
                "count": len(items),
                "samples": items,
            }
            atomic_write_json(tdir / "landmarks.json", manifest_data)
            summary[tid] = {
                "track_id": tid,
                "label": resolver.label_for(tid),
                "count": len(items),
                "path": str(tdir),
            }

        return summary
