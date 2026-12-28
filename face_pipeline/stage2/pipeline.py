"""Stage 2 resumable chunked face swapping pipeline supporting V1 Stage 2A & V3 Real DFL .dfm + Cinema VFX."""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from face_pipeline.cloud.s3_sync import AsyncS3CheckpointSyncer, S3WorkspaceSyncer
from face_pipeline.config import Stage2Config, resolve_onnx_providers
from face_pipeline.dense.landmarker import DenseFaceLandmarker
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.stage1.detector import InsightFaceDetector
from face_pipeline.stage1.edits import TrackResolver, iter_chunk_records
from face_pipeline.storage.schemas import (
    ChunkCheckpoint,
    FrameRecord,
    TrackSwapAssignment,
    TrimWindow,
    VFXBlendConfig,
    validate_v2_duration_or_trim,
)
from face_pipeline.storage.scratch import (
    AsyncDriveSyncer,
    copy_file_atomic,
    resolve_scratch_root,
    stage_file_to_scratch,
)
from face_pipeline.storage.workspace import WorkspaceManager
from face_pipeline.video.reader import iter_video_frames, iter_video_frames_prefetched
from face_pipeline.video.writer import (
    AsyncVideoWriter,
    concat_video_chunks_with_audio,
)

from .base import BaseFaceSwapper, IdentitySpec, PreparedIdentity, swapper_registry
from .blending import LandmarkSmoother
from .dfm_swapper import DFMSwapperPlugin
from .enhancer import FaceEnhancer
from .reference_fusion import analyze_reference_set
from .temporal_stabilizer import OpticalFlowTemporalStabilizer
from .vfx_compositor import (
    PreparedCompositeInput,
    VFXCompositor,
    clamp_frame_with_occ_keep,
    render_mask_debug_overlay,
)

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


def _derive_vfx_config(cfg: Stage2Config, vfx_config: VFXBlendConfig | None) -> VFXBlendConfig:
    """Resolve explicit `VFXBlendConfig` or derive sensible cinema VFX defaults from `Stage2Config`."""
    if vfx_config is not None:
        return vfx_config
    return VFXBlendConfig(
        blend_mode="laplacian",
        color_transfer_mode="lct" if cfg.color_transfer else "none",
        directional_relight_strength=0.65 if cfg.color_transfer else 0.0,
        mask_erode_px=0,
        mask_blur_px=11,
        use_bisenet_parsing=True,
        use_xseg_occluder=cfg.use_occlusion_mask,
        grain_match_strength=0.35,
        temporal_mask_smoothing=0.35,
        codeformer_strength=cfg.enhancer_blend if cfg.enhancer_backend == "codeformer" else 0.0,
    )


def _render_side_by_side_compare(orig_bgr: np.ndarray, swapped_bgr: np.ndarray, max_panel_w: int = 640) -> np.ndarray:
    """Build a side-by-side Original | Swapped comparison PNG with crisp labels."""
    h, w = orig_bgr.shape[:2]
    if w > max_panel_w:
        scale = max_panel_w / float(w)
        new_size = (max_panel_w, max(2, round(h * scale)))
        left = cv2.resize(orig_bgr, new_size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(swapped_bgr, new_size, interpolation=cv2.INTER_AREA)
    else:
        left = orig_bgr.copy()
        right = swapped_bgr.copy()

    def _badge(img: np.ndarray, text: str) -> None:
        cv2.rectangle(img, (8, 8), (156, 34), (18, 18, 22), -1)
        cv2.putText(img, text, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 245), 1, cv2.LINE_AA)

    _badge(left, "Original")
    _badge(right, "Swapped (VFX)")
    divider = np.full((left.shape[0], 3, 3), 24, dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)


def _invoke_swapper(
    swapper: BaseFaceSwapper,
    frame_bgr: np.ndarray,
    bbox: np.ndarray,
    kps: np.ndarray,
    prepared: PreparedIdentity,
    *,
    track_id: int,
):
    if isinstance(swapper, DFMSwapperPlugin):
        return swapper.swap_face(frame_bgr, bbox, kps, prepared, track_id=track_id)
    return swapper.swap_face(frame_bgr, bbox, kps, prepared)


class Stage2Runner:
    """Executes resumable chunked face swapping across verified tracks with Cinema VFX & audio preservation."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        custom_swapper: BaseFaceSwapper | None = None,
        detector: InsightFaceDetector | None = None,
        landmarker: DenseFaceLandmarker | None = None,
        s3_syncer: S3WorkspaceSyncer | None = None,
    ) -> None:
        self.ws = workspace
        self.device = device
        self.registry = ModelRegistry(workspace.models_dir)
        self._custom_swapper = custom_swapper
        self._custom_detector = detector
        self._custom_landmarker = landmarker
        self._s3_syncer = s3_syncer

    def _resolve_s3_mirror(self) -> AsyncS3CheckpointSyncer | None:
        syncer = self._s3_syncer
        if syncer is None:
            bucket = os.environ.get("FACE_PIPELINE_S3_BUCKET", "").strip()
            if bucket:
                prefix = os.environ.get("FACE_PIPELINE_S3_PREFIX", "face-pipeline").strip()
                region = os.environ.get("FACE_PIPELINE_AWS_REGION", "ap-northeast-2").strip()
                syncer = S3WorkspaceSyncer(bucket=bucket, prefix=prefix, region=region)
        return AsyncS3CheckpointSyncer(syncer) if syncer is not None else None

    def _get_optional_landmarker(self) -> DenseFaceLandmarker | None:
        if self._custom_landmarker is not None:
            return self._custom_landmarker
        lm_path = self.registry.model_path("face_landmarker")
        if lm_path.is_file():
            try:
                lm = DenseFaceLandmarker(self.registry, auto_download=False)
                lm.load()
                return lm
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("DenseFaceLandmarker unavailable (%s); falling back to 5-pt alignment.", exc)
        return None

    def _resolve_model_path(self, project_id: str, model_path_str: str | None) -> Path | None:
        if not model_path_str:
            return None
        candidate = Path(model_path_str)
        if candidate.is_absolute():
            return candidate
        # 1. Project-relative path (e.g., training_runs/run_xxx/model.dfm)
        try:
            proj_candidate = self.ws.resolve_project_path(project_id, model_path_str)
            if proj_candidate.is_file():
                return proj_candidate
        except ValueError:
            pass
        # 2. Workspace-relative path (V4.4: models_cache/dfm_library/... or projects/<other>/.../model.dfm)
        try:
            ws_candidate = self.ws.resolve_workspace_path(model_path_str)
            if ws_candidate.is_file():
                return ws_candidate
        except ValueError:
            pass
        return candidate

    @staticmethod
    def _infer_dfm_face_type(
        assign: TrackSwapAssignment,
        resolved_model_path: Path | None,
    ) -> Literal["wf", "f", "head"]:
        """Resolve whether a `.dfm` swapper model uses Whole-Face (`wf`), Full-Face (`f`), or `head` alignment."""
        if assign.face_type in ("wf", "f", "head"):
            return assign.face_type
        if resolved_model_path is not None and resolved_model_path.parent.is_dir():
            import json as _json

            run_json = resolved_model_path.parent / "run.json"
            if run_json.is_file():
                try:
                    data = _json.loads(run_json.read_text(encoding="utf-8"))
                    ft = str(((data.get("config") or {}).get("face_type")) or "").strip().lower()
                    if ft in ("wf", "f", "head"):
                        return ft  # type: ignore[return-value]
                except (OSError, ValueError):
                    pass
            meta_json = resolved_model_path.parent / "meta.json"
            if meta_json.is_file():
                try:
                    data = _json.loads(meta_json.read_text(encoding="utf-8"))
                    ft = str(data.get("face_type") or "").strip().lower()
                    if ft in ("wf", "f", "head"):
                        return ft  # type: ignore[return-value]
                except (OSError, ValueError):
                    pass
        return "wf"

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
            resolved_model_path = self._resolve_model_path(project_id, model_path_str)
            cache_key = (backend_name, str(resolved_model_path or ""))

            if self._custom_swapper is not None:
                swapper = self._custom_swapper
            elif cache_key in loaded_swappers:
                swapper = loaded_swappers[cache_key]
            else:
                swapper_cls = swapper_registry.get(backend_name)
                if swapper_cls is DFMSwapperPlugin:
                    swapper = DFMSwapperPlugin(landmarker=self._get_optional_landmarker())
                else:
                    swapper = swapper_cls()
                if resolved_model_path is None and backend_name == "inswapper_128":
                    resolved_model_path = self.registry.ensure_model("inswapper_128", auto_download=True)
                swapper.load(providers=providers, model_path=resolved_model_path)
                loaded_swappers[cache_key] = swapper

            if assign.mode == "reference_set":
                if not assign.ref_set_id:
                    raise ValueError(f"Track {assign.track_id} assignment missing ref_set_id.")
                ref_meta = self.ws.load_reference_set(project_id, assign.ref_set_id)
                if not ref_meta.centroid_embedding:
                    # Auto-analyze & fuse reference photos on the worker (e.g., Colab GPU) if uploaded unanalyzed locally
                    rdir = self.ws.ref_set_dir(project_id, assign.ref_set_id)
                    if rdir.is_dir():
                        det = self._custom_detector or InsightFaceDetector(
                            model_registry=self.registry,
                            device=self.device,
                        )
                        det.load()
                        ref_meta = analyze_reference_set(
                            ref_set_dir=rdir,
                            ref_set_id=assign.ref_set_id,
                            name=ref_meta.name,
                            detector=det,
                            project_root=self.ws.project_dir(project_id),
                        )
                        self.ws.save_reference_set(project_id, ref_meta)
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
                inferred_ft = self._infer_dfm_face_type(assign, resolved_model_path)
                spec = IdentitySpec(
                    mode="trained_model",
                    model_path=resolved_model_path,
                    extra={"face_type": inferred_ft},
                )

            prepared = swapper.prepare_identity(spec)
            per_track[assign.track_id] = (swapper, prepared)

        return per_track, list(loaded_swappers.values())

    def _build_enhancer(
        self,
        cfg: Stage2Config,
        vfx_cfg: VFXBlendConfig,
        providers: list[str],
    ) -> FaceEnhancer:
        backend = cfg.enhancer_backend
        blend = cfg.enhancer_blend
        if backend == "none" and vfx_cfg.codeformer_strength > 1e-4:
            backend = "codeformer"
            blend = vfx_cfg.codeformer_strength
        enhancer = FaceEnhancer(backend=backend, blend=blend)
        if backend != "none":
            enh_key = "gfpgan_1.4" if backend == "gfpgan" else "codeformer"
            enh_path = self.registry.ensure_model(enh_key, auto_download=True)
            enhancer.load(providers=providers, model_path=enh_path)
        return enhancer

    def _resolve_xseg_model_path(self, vfx_cfg: VFXBlendConfig) -> Path | None:
        if not vfx_cfg.use_xseg_occluder:
            return None
        key_map = {"dfl_xseg": "face_occluder", "xseg_2": "xseg_2", "xseg_3": "xseg_3"}
        primary_key = key_map.get(vfx_cfg.xseg_model, "face_occluder")
        candidate = self.registry.model_path(primary_key)
        if candidate.is_file():
            return candidate
        # Auto-download upgraded XSeg v2/v3 on GPU workers (skip network calls on offline/custom stub tests)
        if self._custom_swapper is None:
            try:
                return self.registry.ensure_model(primary_key, auto_download=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not fetch %s (%s); falling back to cached dfl_xseg.", primary_key, exc)
        fallback = self.registry.model_path("face_occluder")
        return fallback if fallback.is_file() else None

    def _build_vfx_compositor(
        self,
        vfx_cfg: VFXBlendConfig,
        providers: list[str],
    ) -> VFXCompositor:
        compositor = VFXCompositor(config=vfx_cfg)
        bisenet_path = self.registry.model_path("bisenet_resnet_34")
        xseg_path = self._resolve_xseg_model_path(vfx_cfg)
        lama_path = self.registry.model_path("lama_inpaint")
        compositor.load_models(
            providers,
            bisenet_path=bisenet_path if bisenet_path.is_file() else None,
            xseg_path=xseg_path,
            lama_path=lama_path if lama_path.is_file() else None,
        )
        return compositor

    def _resolve_target_frames(
        self,
        project_id: str,
        target_tids: set[int],
        win_start: int,
        win_end: int,
    ) -> dict[int, FrameRecord]:
        chunk_paths = sorted(self.ws.stage1_chunks_dir(project_id).glob("chunk_*.jsonl"))
        if not chunk_paths:
            raise RuntimeError("Stage 1 tracking data not found; run Stage 1 before Stage 2.")

        edits = self.ws.load_edits(project_id)
        resolver = TrackResolver(edits)
        resolved_by_frame: dict[int, FrameRecord] = {}
        for raw_rec in iter_chunk_records(chunk_paths):
            if raw_rec.frame_idx < win_start or raw_rec.frame_idx >= win_end:
                continue
            rec = resolver.resolve_frame(raw_rec, drop_ignored=True)
            needed = [f for f in rec.faces if f.track_id in target_tids]
            if needed:
                resolved_by_frame[rec.frame_idx] = rec.model_copy(update={"faces": needed})
        return resolved_by_frame

    def render_sample_merge_previews(
        self,
        project_id: str,
        assignments: list[TrackSwapAssignment] | None = None,
        config: Stage2Config | None = None,
        vfx_config: VFXBlendConfig | None = None,
        trim_window: TrimWindow | None = None,
        frame_indices: list[int] | None = None,
        num_samples: int = 6,
    ) -> list[dict[str, object]]:
        """Render N tuned before/after sample frames using `VFXCompositor` for the interactive Merge Tuner."""
        manifest = self.ws.load_project(project_id)
        cfg = config or manifest.stage2_config
        vfx_cfg = _derive_vfx_config(cfg, vfx_config)
        assigns = assignments if assignments is not None else manifest.swap_assignments
        video_path = self.ws.resolve_project_path(project_id, manifest.video.relative_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Source video missing: {video_path}")

        if trim_window is not None:
            win_start, win_end = validate_v2_duration_or_trim(manifest.video, trim_window)
        else:
            win_start, win_end = 0, max(1, manifest.video.frame_count)

        providers = resolve_onnx_providers(self.device)
        per_track_swappers, _ = self._resolve_swapper_and_identities(project_id, cfg, assigns, providers)
        enhancer = self._build_enhancer(cfg, vfx_cfg, providers)
        compositor = self._build_vfx_compositor(vfx_cfg, providers)
        resolved_by_frame = self._resolve_target_frames(
            project_id, set(per_track_swappers.keys()), win_start, win_end
        )
        if not resolved_by_frame:
            raise ValueError("No target track frames found inside the selected range for merge preview.")

        available = sorted(resolved_by_frame.keys())
        if frame_indices:
            selected = sorted({idx for idx in frame_indices if idx in resolved_by_frame})
            if not selected:
                selected = available[: max(1, num_samples)]
        else:
            k = max(1, min(num_samples, len(available)))
            if k == 1:
                selected = [available[len(available) // 2]]
            else:
                pick_positions = np.linspace(0, len(available) - 1, k)
                selected = sorted({available[round(p)] for p in pick_positions})

        selected_set = set(selected)
        out_dir = self.ws.merge_previews_dir(project_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old_png in out_dir.glob("*.png"):
            old_png.unlink(missing_ok=True)

        results: list[dict[str, object]] = []
        min_idx, max_idx = selected[0], selected[-1]
        for df in iter_video_frames(
            video_path,
            start_frame=min_idx,
            end_frame=max_idx + 1,
            fps_hint=manifest.video.fps,
        ):
            fidx = df.frame_idx
            if fidx not in selected_set:
                continue
            rec = resolved_by_frame[fidx]
            frame_out = df.bgr.copy()
            mask_debug_img = df.bgr.copy()
            for face in rec.faces:
                entry = per_track_swappers.get(face.track_id)
                if entry is None:
                    continue
                swapper, prepared = entry
                kps_raw = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
                bbox = np.asarray(face.bbox, dtype=np.float32)
                res = _invoke_swapper(
                    swapper,
                    frame_out,
                    bbox,
                    kps_raw,
                    prepared,
                    track_id=face.track_id,
                )
                swapped_crop = enhancer.enhance(res.swapped_crop_bgr)
                prep = compositor.prepare_gpu_stage(
                    frame_out,
                    swapped_crop,
                    res.target_crop_bgr,
                    res.affine_matrix,
                    pred_mask=res.pred_mask,
                    target_mask=res.target_mask,
                    track_id=face.track_id,
                    frame_idx=fidx,
                )
                if prep is not None:
                    rx1, ry1, rx2, ry2, blended_roi = compositor.composite_cpu_stage(prep)
                    frame_out[ry1:ry2, rx1:rx2] = blended_roi
                    if prep.warped_outer_roi is not None and prep.warped_occ_keep_roi is not None:
                        mask_debug_img = render_mask_debug_overlay(
                            mask_debug_img,
                            prep.warped_outer_roi,
                            prep.warped_occ_keep_roi,
                            rx1,
                            ry1,
                            rx2,
                            ry2,
                        )

            swapped_name = f"swapped_f{fidx:06d}.png"
            compare_name = f"compare_f{fidx:06d}.png"
            mask_name = f"mask_f{fidx:06d}.png"
            cv2.imwrite(str(out_dir / swapped_name), frame_out)
            compare_img = _render_side_by_side_compare(df.bgr, frame_out)
            cv2.imwrite(str(out_dir / compare_name), compare_img)
            cv2.imwrite(str(out_dir / mask_name), mask_debug_img)
            results.append(
                {
                    "frame_idx": fidx,
                    "pts_sec": round(df.pts_sec, 3),
                    "swapped_rel_path": f"stage2/merge_previews/{swapped_name}",
                    "compare_rel_path": f"stage2/merge_previews/{compare_name}",
                    "mask_debug_rel_path": f"stage2/merge_previews/{mask_name}",
                }
            )

        return results

    def run(
        self,
        project_id: str,
        assignments: list[TrackSwapAssignment] | None = None,
        config: Stage2Config | None = None,
        vfx_config: VFXBlendConfig | None = None,
        trim_window: TrimWindow | None = None,
        job_id: str = "cli",
        progress_cb: ProgressCallback | None = None,
    ) -> Path:
        manifest = self.ws.load_project(project_id)
        cfg = config or manifest.stage2_config
        vfx_cfg = _derive_vfx_config(cfg, vfx_config)
        assigns = assignments if assignments is not None else manifest.swap_assignments
        video_path = self.ws.resolve_project_path(project_id, manifest.video.relative_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Source video missing: {video_path}")

        if trim_window is not None:
            win_start, win_end = validate_v2_duration_or_trim(manifest.video, trim_window)
        else:
            win_start, win_end = 0, max(1, manifest.video.frame_count)

        providers = resolve_onnx_providers(self.device)
        per_track_swappers, _ = self._resolve_swapper_and_identities(project_id, cfg, assigns, providers)
        enhancer = self._build_enhancer(cfg, vfx_cfg, providers)
        compositor = self._build_vfx_compositor(vfx_cfg, providers)
        resolved_by_frame = self._resolve_target_frames(
            project_id, set(per_track_swappers.keys()), win_start, win_end
        )

        total_frames = max(1, win_end - win_start)
        chunk_frames = cfg.chunk_frames
        total_chunks = max(1, math.ceil(total_frames / chunk_frames))
        swap_chunks_dir = self.ws.stage2_chunks_dir(project_id)
        ckpt_path = self.ws.stage2_checkpoint_path(project_id)
        ckpt = self.ws.load_checkpoint(ckpt_path)

        completed_chunks: set[int] = set()
        start_frame = win_start
        if (
            ckpt
            and ckpt.chunk_frames == chunk_frames
            and ckpt.completed_chunks
            and win_start <= ckpt.last_frame_idx < (win_end - 1)
        ):
            completed_chunks = set(ckpt.completed_chunks)
            start_frame = ckpt.last_frame_idx + 1
        else:
            # Fresh Stage 2 run: clear any stale video chunks from prior completed runs
            for old_chunk in swap_chunks_dir.glob("swap_*.mp4"):
                old_chunk.unlink(missing_ok=True)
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
        stabilizer = OpticalFlowTemporalStabilizer(
            deflicker_strength=vfx_cfg.temporal_deflicker_strength,
            color_stabilize_strength=vfx_cfg.temporal_color_stabilize,
        )
        prefer_nvenc = cfg.prefer_nvenc and self.device == "cuda"
        scratch_root = resolve_scratch_root(self.ws.root)
        drive_syncer = AsyncDriveSyncer() if scratch_root is not None else None
        local_work_dir = (scratch_root / project_id / "stage2") if scratch_root is not None else None
        if local_work_dir is not None:
            local_work_dir.mkdir(parents=True, exist_ok=True)
            read_video_path = stage_file_to_scratch(video_path, scratch_root / project_id / "source")
        else:
            read_video_path = video_path

        cur_chunk_idx = (start_frame - win_start) // chunk_frames
        writer: AsyncVideoWriter | None = None
        last_seen_frame = start_frame - 1
        t_start = time.perf_counter()
        last_report = t_start

        def open_writer(cidx: int) -> AsyncVideoWriter:
            drive_chunk_path = swap_chunks_dir / f"swap_{cidx:04d}.mp4"
            if local_work_dir is not None:
                encode_path = local_work_dir / f"swap_{cidx:04d}.mp4"
                final_sync = drive_chunk_path
            else:
                encode_path = drive_chunk_path
                final_sync = None
            return AsyncVideoWriter(
                output_path=encode_path,
                width=manifest.video.width,
                height=manifest.video.height,
                fps=manifest.video.fps,
                crf=cfg.output_crf,
                prefer_nvenc=prefer_nvenc,
                preset=cfg.encoder_preset,
                final_sync_path=final_sync,
                drive_syncer=drive_syncer,
            )

        def flush_chunk(cidx: int, last_fidx: int) -> None:
            nonlocal writer
            if writer is not None:
                writer.close()
                writer = None
            if drive_syncer is not None:
                drive_syncer.flush()
            completed_chunks.add(cidx)
            ckpt.completed_chunks = sorted(completed_chunks)
            ckpt.last_frame_idx = last_fidx
            self.ws.save_checkpoint(ckpt_path, ckpt)

        def _blend_single_face_cpu(frame_bgr: np.ndarray, prep: PreparedCompositeInput) -> np.ndarray:
            rx1, ry1, rx2, ry2, blended_roi = compositor.composite_cpu_stage(prep)
            out = frame_bgr.copy()
            out[ry1:ry2, rx1:rx2] = blended_roi
            return out

        vfx_workers = min(4, max(2, (os.cpu_count() or 2) // 2)) if cfg.enable_async_pipeline else 1
        max_in_flight = vfx_workers * 2
        # Strict FIFO queue of (fidx, rel_idx, orig_bgr, rec_or_none, clamp_preps, future_or_frame)
        in_flight: deque[
            tuple[
                int,
                int,
                np.ndarray,
                FrameRecord | None,
                list[PreparedCompositeInput],
                Future[np.ndarray] | np.ndarray,
            ]
        ] = deque()

        def _drain_one() -> None:
            nonlocal last_seen_frame, last_report
            fidx_q, rel_q, orig_q, rec_q, clamp_preps, item = in_flight.popleft()
            frame_out = item.result() if isinstance(item, Future) else item
            if rec_q is not None:
                for face in rec_q.faces:
                    if face.track_id in per_track_swappers:
                        frame_out = stabilizer.stabilize(
                            face.track_id,
                            fidx_q,
                            orig_q,
                            frame_out,
                            np.asarray(face.bbox, dtype=np.float32),
                            is_scene_cut=rec_q.is_scene_cut,
                        )
            # Re-enforce sharp occlusion clamp strictly AFTER temporal deflicker so moving hands never smear
            for p_clamp in clamp_preps:
                frame_out = clamp_frame_with_occ_keep(frame_out, orig_q, p_clamp)
            assert writer is not None
            writer.write_frame(frame_out)
            last_seen_frame = fidx_q

            done_frames = rel_q + 1
            now = time.perf_counter()
            if progress_cb and (now - last_report >= 1.5 or done_frames == total_frames):
                elapsed = max(1e-3, now - t_start)
                fps_now = max(0.0, (fidx_q + 1 - start_frame) / elapsed)
                progress_cb(
                    min(0.95, done_frames / total_frames),
                    cur_chunk_idx + 1,
                    total_chunks,
                    done_frames,
                    total_frames,
                    fps_now,
                    f"Swapping chunk {cur_chunk_idx + 1}/{total_chunks} ({done_frames}/{total_frames} frames)",
                )
                last_report = now

        def _drain_all() -> None:
            while in_flight:
                _drain_one()

        frame_iter = (
            iter_video_frames_prefetched(
                read_video_path,
                start_frame=start_frame,
                end_frame=win_end,
                fps_hint=manifest.video.fps,
                prefetch_size=16,
            )
            if cfg.enable_async_pipeline
            else iter_video_frames(
                read_video_path,
                start_frame=start_frame,
                end_frame=win_end,
                fps_hint=manifest.video.fps,
            )
        )

        vfx_pool = (
            ThreadPoolExecutor(max_workers=vfx_workers, thread_name_prefix="stage2-vfx")
            if cfg.enable_async_pipeline
            else None
        )
        try:
            writer = open_writer(cur_chunk_idx) if start_frame < win_end else None
            for df in frame_iter:
                fidx = df.frame_idx
                rel_idx = fidx - win_start
                target_chunk = rel_idx // chunk_frames
                if target_chunk != cur_chunk_idx:
                    _drain_all()
                    flush_chunk(cur_chunk_idx, last_seen_frame)
                    cur_chunk_idx = target_chunk
                    writer = open_writer(cur_chunk_idx)

                rec = resolved_by_frame.get(fidx)
                if rec is None:
                    in_flight.append((fidx, rel_idx, df.bgr, None, [], df.bgr))
                else:
                    active_faces = [f for f in rec.faces if f.track_id in per_track_swappers]
                    if len(active_faces) == 1 and vfx_pool is not None:
                        # Common 1-face fast path: GPU stage on main thread -> GIL-free CPU VFX in thread pool
                        face = active_faces[0]
                        swapper, prepared = per_track_swappers[face.track_id]
                        kps_raw = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
                        kps_smooth = smoother.smooth(face.track_id, fidx, kps_raw)
                        bbox = np.asarray(face.bbox, dtype=np.float32)

                        res = _invoke_swapper(
                            swapper,
                            df.bgr,
                            bbox,
                            kps_smooth,
                            prepared,
                            track_id=face.track_id,
                        )
                        swapped_crop = enhancer.enhance(res.swapped_crop_bgr)
                        prep = compositor.prepare_gpu_stage(
                            df.bgr,
                            swapped_crop,
                            res.target_crop_bgr,
                            res.affine_matrix,
                            pred_mask=res.pred_mask,
                            target_mask=res.target_mask,
                            track_id=face.track_id,
                            frame_idx=fidx,
                        )
                        if prep is not None:
                            fut = vfx_pool.submit(_blend_single_face_cpu, df.bgr, prep)
                            in_flight.append((fidx, rel_idx, df.bgr, rec, [prep], fut))
                        else:
                            in_flight.append((fidx, rel_idx, df.bgr, rec, [], df.bgr))
                    else:
                        # Multi-face or synchronous fallback: composite each face sequentially onto frame_out
                        frame_out = df.bgr.copy()
                        clamp_list: list[PreparedCompositeInput] = []
                        for face in active_faces:
                            swapper, prepared = per_track_swappers[face.track_id]
                            kps_raw = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
                            kps_smooth = smoother.smooth(face.track_id, fidx, kps_raw)
                            bbox = np.asarray(face.bbox, dtype=np.float32)

                            res = _invoke_swapper(
                                swapper,
                                frame_out,
                                bbox,
                                kps_smooth,
                                prepared,
                                track_id=face.track_id,
                            )
                            swapped_crop = enhancer.enhance(res.swapped_crop_bgr)
                            prep = compositor.prepare_gpu_stage(
                                frame_out,
                                swapped_crop,
                                res.target_crop_bgr,
                                res.affine_matrix,
                                pred_mask=res.pred_mask,
                                target_mask=res.target_mask,
                                track_id=face.track_id,
                                frame_idx=fidx,
                            )
                            if prep is not None:
                                rx1, ry1, rx2, ry2, blended_roi = compositor.composite_cpu_stage(prep)
                                frame_out[ry1:ry2, rx1:rx2] = blended_roi
                                clamp_list.append(prep)
                        in_flight.append((fidx, rel_idx, df.bgr, rec, clamp_list, frame_out))

                while len(in_flight) >= max_in_flight:
                    _drain_one()

            _drain_all()
            if writer is not None:
                flush_chunk(cur_chunk_idx, last_seen_frame)

            chunk_mp4s = sorted(swap_chunks_dir.glob("swap_*.mp4"))
            if not chunk_mp4s:
                raise RuntimeError("No Stage 2 video chunks were produced.")

            if progress_cb:
                progress_cb(0.97, total_chunks, total_chunks, total_frames, total_frames, 0.0, "Muxing final swapped MP4 with original audio")

            fps = manifest.video.fps if manifest.video.fps > 0 else 30.0
            audio_start = (win_start / fps) if trim_window is not None else 0.0
            audio_end = (win_end / fps) if trim_window is not None else None

            out_mp4 = self.ws.stage2_dir(project_id) / "output_swapped.mp4"
            if local_work_dir is not None:
                local_out_mp4 = local_work_dir / "output_swapped.mp4"
                concat_video_chunks_with_audio(
                    chunk_mp4s,
                    local_out_mp4,
                    source_audio_video_path=read_video_path,
                    audio_start_sec=audio_start,
                    audio_end_sec=audio_end,
                )
                copy_file_atomic(local_out_mp4, out_mp4)
                local_out_mp4.unlink(missing_ok=True)
            else:
                concat_video_chunks_with_audio(
                    chunk_mp4s,
                    out_mp4,
                    source_audio_video_path=read_video_path,
                    audio_start_sec=audio_start,
                    audio_end_sec=audio_end,
                )
            ckpt_path.unlink(missing_ok=True)
            manifest.swapped_output_rel_path = "stage2/output_swapped.mp4"
            manifest.stage2_status = "completed"
            self.ws.save_project(manifest)
            s3_mirror = self._resolve_s3_mirror()
            if s3_mirror is not None:
                try:
                    s3_mirror.enqueue_file(
                        out_mp4, f"projects/{project_id}/stage2/output_swapped.mp4"
                    )
                    s3_mirror.enqueue_file(
                        self.ws.project_manifest_path(project_id),
                        f"projects/{project_id}/project.json",
                    )
                    s3_mirror.flush()
                finally:
                    s3_mirror.close()
            return out_mp4
        except Exception:
            if writer is not None:
                writer.close()
            manifest.stage2_status = "failed"
            self.ws.save_project(manifest)
            raise
        finally:
            if vfx_pool is not None:
                vfx_pool.shutdown(wait=True)
            if drive_syncer is not None:
                drive_syncer.close()
