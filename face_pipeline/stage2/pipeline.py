"""Stage 2 resumable chunked face swapping pipeline supporting multi-track Stage 2A & Stage 2B plugins."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np

from face_pipeline.config import Stage2Config, resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.edits import TrackResolver, iter_chunk_records
from face_pipeline.storage.schemas import (
    ChunkCheckpoint,
    FrameRecord,
    TrackSwapAssignment,
)
from face_pipeline.storage.workspace import WorkspaceManager
from face_pipeline.video.reader import iter_video_frames
from face_pipeline.video.writer import (
    ChunkedVideoWriter,
    concat_video_chunks_with_audio,
)

from .base import BaseFaceSwapper, IdentitySpec, PreparedIdentity, swapper_registry
from .blending import FaceCompositor, LandmarkSmoother
from .enhancer import FaceEnhancer

ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


class Stage2Runner:
    """Executes resumable chunked face swapping across verified tracks with lossless audio preservation."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        custom_swapper: BaseFaceSwapper | None = None,
    ) -> None:
        self.ws = workspace
        self.device = device
        self.registry = ModelRegistry(workspace.models_dir)
        self._custom_swapper = custom_swapper

    def _resolve_swapper_and_identities(
        self,
        project_id: str,
        cfg: Stage2Config,
        assignments: list[TrackSwapAssignment],
        providers: list[str],
    ) -> tuple[dict[int, tuple[BaseFaceSwapper, PreparedIdentity]], list[BaseFaceSwapper]]:
        active_assignments = [a for a in assignments if a.enabled]
        if not active_assignments:
            raise ValueError("No enabled track swap assignments provided.")

        loaded_swappers: dict[tuple[str, str], BaseFaceSwapper] = {}
        per_track: dict[int, tuple[BaseFaceSwapper, PreparedIdentity]] = {}

        for assign in active_assignments:
            backend_name = (
                assign.trained_backend
                if assign.mode == "trained_model" and assign.trained_backend
                else cfg.swapper_backend
            )
            model_path_str = (
                assign.trained_model_path
                if assign.mode == "trained_model" and assign.trained_model_path
                else cfg.swapper_model_path
            )
            cache_key = (backend_name, model_path_str or "")

            if self._custom_swapper is not None:
                swapper = self._custom_swapper
            elif cache_key in loaded_swappers:
                swapper = loaded_swappers[cache_key]
            else:
                swapper_cls = swapper_registry.get(backend_name)
                swapper = swapper_cls()
                resolved_model_path: Path | None = Path(model_path_str) if model_path_str else None
                if resolved_model_path is None and backend_name == "inswapper_128":
                    resolved_model_path = self.registry.ensure_model("inswapper_128", auto_download=True)
                swapper.load(providers=providers, model_path=resolved_model_path)
                loaded_swappers[cache_key] = swapper

            if assign.mode == "reference_set":
                if not assign.ref_set_id:
                    raise ValueError(f"Track {assign.track_id} assignment missing ref_set_id.")
                ref_meta = self.ws.load_reference_set(project_id, assign.ref_set_id)
                if not ref_meta.centroid_embedding:
                    raise ValueError(
                        f"Reference set '{ref_meta.name}' has no fused centroid embedding (accepted photos: {ref_meta.accepted_count})."
                    )
                spec = IdentitySpec(
                    mode="reference_set",
                    ref_set_id=assign.ref_set_id,
                    centroid_embedding=np.asarray(ref_meta.centroid_embedding, dtype=np.float32),
                )
            else:
                spec = IdentitySpec(
                    mode="trained_model",
                    model_path=Path(assign.trained_model_path) if assign.trained_model_path else None,
                )

            prepared = swapper.prepare_identity(spec)
            per_track[assign.track_id] = (swapper, prepared)

        return per_track, list(loaded_swappers.values())

    def run(
        self,
        project_id: str,
        assignments: list[TrackSwapAssignment] | None = None,
        config: Stage2Config | None = None,
        job_id: str = "cli",
        progress_cb: ProgressCallback | None = None,
    ) -> Path:
        manifest = self.ws.load_project(project_id)
        cfg = config or manifest.stage2_config
        assigns = assignments if assignments is not None else manifest.swap_assignments
        video_path = self.ws.resolve_project_path(project_id, manifest.video.relative_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Source video missing: {video_path}")

        chunk_paths = sorted(self.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
        if not chunk_paths:
            raise RuntimeError("Stage 1 tracking data not found; run Stage 1 before Stage 2.")

        providers = resolve_onnx_providers(self.device)
        per_track_swappers, _ = self._resolve_swapper_and_identities(project_id, cfg, assigns, providers)

        # Optional face enhancer
        enhancer = FaceEnhancer(backend=cfg.enhancer_backend, blend=cfg.enhancer_blend)
        if cfg.enhancer_backend != "none":
            enh_key = "gfpgan_1.4" if cfg.enhancer_backend == "gfpgan" else "codeformer"
            enh_path = self.registry.ensure_model(enh_key, auto_download=True)
            enhancer.load(providers=providers, model_path=enh_path)

        # Compositor (occlusion mask + LAB color transfer)
        compositor = FaceCompositor(
            use_occlusion_mask=cfg.use_occlusion_mask,
            color_transfer=cfg.color_transfer,
            mask_feather_ratio=cfg.mask_feather_ratio,
        )
        if cfg.use_occlusion_mask:
            occ_path = self.registry.model_path("face_occluder")
            if occ_path.is_file():
                compositor.load_occluder(providers, occ_path)

        # Resolve tracks non-destructively (applying all user merge/split/reassign/ignore edits)
        edits = self.ws.load_edits(project_id)
        resolver = TrackResolver(edits)
        target_tids = set(per_track_swappers.keys())

        resolved_by_frame: dict[int, FrameRecord] = {}
        for raw_rec in iter_chunk_records(chunk_paths):
            rec = resolver.resolve_frame(raw_rec, drop_ignored=True)
            needed = [f for f in rec.faces if f.track_id in target_tids]
            if needed:
                resolved_by_frame[rec.frame_idx] = rec.model_copy(update={"faces": needed})

        total_frames = max(1, manifest.video.frame_count)
        chunk_frames = cfg.chunk_frames
        total_chunks = max(1, math.ceil(total_frames / chunk_frames))
        swap_chunks_dir = self.ws.stage2_chunks_dir(project_id)
        ckpt_path = self.ws.stage2_checkpoint_path(project_id)
        ckpt = self.ws.load_checkpoint(ckpt_path)

        completed_chunks: set[int] = set()
        start_frame = 0
        if ckpt and ckpt.chunk_frames == chunk_frames and ckpt.completed_chunks:
            completed_chunks = set(ckpt.completed_chunks)
            start_frame = ckpt.last_frame_idx + 1
        else:
            ckpt = ChunkCheckpoint(
                job_id=job_id,
                project_id=project_id,
                stage="stage2",
                chunk_frames=chunk_frames,
            )

        manifest.stage2_config = cfg
        manifest.swap_assignments = assigns
        manifest.stage2_status = "running"
        self.ws.save_project(manifest)

        smoother = LandmarkSmoother(alpha=cfg.landmark_smoothing)
        prefer_nvenc = cfg.prefer_nvenc and self.device == "cuda"
        cur_chunk_idx = start_frame // chunk_frames
        writer: ChunkedVideoWriter | None = None
        last_seen_frame = start_frame - 1
        t_start = time.perf_counter()
        last_report = t_start

        def open_writer(cidx: int) -> ChunkedVideoWriter:
            return ChunkedVideoWriter(
                output_path=swap_chunks_dir / f"swap_{cidx:04d}.mp4",
                width=manifest.video.width,
                height=manifest.video.height,
                fps=manifest.video.fps,
                crf=cfg.output_crf,
                prefer_nvenc=prefer_nvenc,
            )

        def flush_chunk(cidx: int, last_fidx: int) -> None:
            nonlocal writer
            if writer is not None:
                writer.close()
                writer = None
            completed_chunks.add(cidx)
            ckpt.completed_chunks = sorted(completed_chunks)
            ckpt.last_frame_idx = last_fidx
            self.ws.save_checkpoint(ckpt_path, ckpt)

        try:
            writer = open_writer(cur_chunk_idx) if start_frame < total_frames else None
            for df in iter_video_frames(video_path, start_frame=start_frame, fps_hint=manifest.video.fps):
                fidx = df.frame_idx
                target_chunk = fidx // chunk_frames
                if target_chunk != cur_chunk_idx:
                    flush_chunk(cur_chunk_idx, last_seen_frame)
                    cur_chunk_idx = target_chunk
                    writer = open_writer(cur_chunk_idx)

                frame_out = df.bgr
                rec = resolved_by_frame.get(fidx)
                if rec is not None:
                    frame_out = df.bgr.copy()
                    for face in rec.faces:
                        entry = per_track_swappers.get(face.track_id)
                        if entry is None:
                            continue
                        swapper, prepared = entry
                        kps_raw = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
                        kps_smooth = smoother.smooth(face.track_id, fidx, kps_raw)
                        bbox = np.asarray(face.bbox, dtype=np.float32)

                        res = swapper.swap_face(frame_out, bbox, kps_smooth, prepared)
                        swapped_crop = enhancer.enhance(res.swapped_crop_bgr)
                        frame_out = compositor.composite(
                            frame_out,
                            swapped_crop,
                            res.target_crop_bgr,
                            res.affine_matrix,
                        )

                assert writer is not None
                writer.write_frame(frame_out)
                last_seen_frame = fidx

                now = time.perf_counter()
                if progress_cb and (now - last_report >= 1.5 or (fidx + 1) == total_frames):
                    elapsed = max(1e-3, now - t_start)
                    fps_now = max(0.0, (fidx + 1 - start_frame) / elapsed)
                    progress_cb(
                        min(0.95, (fidx + 1) / total_frames),
                        cur_chunk_idx + 1,
                        total_chunks,
                        fidx + 1,
                        total_frames,
                        fps_now,
                        f"Swapping chunk {cur_chunk_idx + 1}/{total_chunks} ({fidx + 1}/{total_frames} frames)",
                    )
                    last_report = now

            if writer is not None:
                flush_chunk(cur_chunk_idx, last_seen_frame)

            chunk_mp4s = sorted(swap_chunks_dir.glob("swap_*.mp4"))
            if not chunk_mp4s:
                raise RuntimeError("No Stage 2 video chunks were produced.")

            if progress_cb:
                progress_cb(0.97, total_chunks, total_chunks, total_frames, total_frames, 0.0, "Muxing final swapped MP4 with original audio")

            out_mp4 = self.ws.stage2_dir(project_id) / "output_swapped.mp4"
            concat_video_chunks_with_audio(chunk_mp4s, out_mp4, source_audio_video_path=video_path)
            manifest.swapped_output_rel_path = "stage2/output_swapped.mp4"
            manifest.stage2_status = "completed"
            self.ws.save_project(manifest)
            return out_mp4
        except Exception:
            if writer is not None:
                writer.close()
            manifest.stage2_status = "failed"
            self.ws.save_project(manifest)
            raise
