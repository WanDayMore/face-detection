"""FastAPI V3 routes: Source Diversity Intake, 5-Min Cap DFL SAEHD Training Runs, Extend/Retrain & Sample Merge Previews."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from face_pipeline.config import Stage2Config
from face_pipeline.dense.dataset_builder import (
    VIDEO_EXTENSIONS,
    analyze_source_dataset,
    validate_v2_duration_or_trim,
)
from face_pipeline.dense.landmarker import DenseFaceLandmarker
from face_pipeline.dfl.presets import FINETUNE_PRESETS, dfl_stage_for_step
from face_pipeline.models.registry import DFL_PRETRAINED_SPECS
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.stage2.reference_fusion import IMAGE_EXTENSIONS
from face_pipeline.storage.schemas import (
    FinetuneMode,
    JobTarget,
    JobType,
    ProjectManifest,
    SourceDiversityReport,
    TrackSwapAssignment,
    TrainingConfig,
    TrainingPresetName,
    TrainingRunMeta,
    TrimWindow,
    VFXBlendConfig,
)
from server.state import AppState, get_state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects/{project_id}", tags=["v2-training"])


class CreateTrainingRunRequest(BaseModel):
    track_id: int = Field(ge=1)
    source_dataset_id: str | None = None
    preset: TrainingPresetName = Field(default="dfl_wf_256_rtm")
    pretrained_model: str | None = None
    face_type: Literal["wf", "f", "head"] | None = None
    archi: Literal["liae-ud", "liae-udt", "df-ud", "df-udt"] | None = None
    total_steps: int | None = Field(default=None, ge=1, le=500_000)
    batch_size: int | None = Field(default=None, ge=2, le=64)
    eyes_mouth_prio: bool | None = None
    uniform_yaw: bool | None = None
    true_face_power: float | None = Field(default=None, ge=0.0, le=0.5)
    gan_power: float | None = Field(default=None, ge=0.0, le=1.0)
    ct_mode: Literal["lct", "rct", "sot", "mkl", "none"] | None = None
    use_xseg: bool | None = None
    preview_interval: int | None = Field(default=None, ge=1)
    checkpoint_interval: int | None = Field(default=None, ge=1)
    trim_window: TrimWindow | None = None
    target: JobTarget = JobTarget.COLAB
    auto_run_local: bool = True
    # V4.4 Fast Cross-Video SAEHD Transfer / Fine-Tuning
    base_run_project_id: str | None = None
    base_run_id: str | None = None
    inherit_base_src_aligned: bool = False
    finetune_mode: FinetuneMode = "none"


class ExtendTrainingRunRequest(BaseModel):
    extend_steps: int = Field(ge=1, le=200_000)
    force_stage: Literal["auto", "A", "B", "C"] = "auto"
    true_face_power: float | None = Field(default=None, ge=0.0, le=0.5)
    gan_power: float | None = Field(default=None, ge=0.0, le=1.0)
    ct_mode: Literal["lct", "rct", "sot", "mkl", "none"] | None = None
    preview_interval: int | None = Field(default=None, ge=1)
    checkpoint_interval: int | None = Field(default=None, ge=1)
    target: JobTarget = JobTarget.COLAB
    auto_run_local: bool = True


class DownloadArtifactsRequest(BaseModel):
    include_aligned: bool = True
    include_checkpoint: bool = True


class RenderMergePreviewRequest(BaseModel):
    assignments: list[TrackSwapAssignment] = Field(default_factory=list)
    stage2_config: Stage2Config | None = None
    vfx_config: VFXBlendConfig = Field(default_factory=VFXBlendConfig)
    trim_window: TrimWindow | None = None
    frame_indices: list[int] | None = None
    num_samples: int = Field(default=6, ge=1, le=16)
    target: JobTarget = JobTarget.LOCAL
    sync: bool = Field(
        default=True,
        description="When target='local' and sync=True, render sample previews immediately and return file paths.",
    )
    auto_run_local: bool = True


def _load_project_or_404(state: AppState, project_id: str) -> ProjectManifest:
    try:
        return state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc


def _sanitize_name(name: str, fallback: str) -> str:
    clean = Path(name).name.strip()
    if not clean or clean in {".", ".."}:
        return fallback
    return clean.replace(" ", "_")


def _read_metrics_jsonl(run_dir: Path) -> list[dict]:
    mpath = run_dir / "metrics.jsonl"
    if not mpath.is_file():
        return []
    out: list[dict] = []
    for line in mpath.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


# --- Source Datasets & Diversity Audit ---


@router.get("/source-datasets")
def list_source_datasets(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    datasets = state.ws.list_source_datasets(project_id)
    return {"datasets": [d.model_dump() for d in datasets]}


@router.get("/source-datasets/{dataset_id}")
def get_source_dataset(
    project_id: str,
    dataset_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    try:
        report = state.ws.load_source_dataset(project_id, dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Source dataset not found: {dataset_id}") from exc
    return report.model_dump()


def _run_optional_diversity_audit(
    state: AppState,
    project_id: str,
    ds_dir: Path,
    dataset_id: str,
    name: str,
    analyze: bool,
) -> SourceDiversityReport:
    photo_files = sorted(
        p for p in ds_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    video_files = sorted(
        p for p in ds_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    report: SourceDiversityReport | None = None
    if analyze:
        try:
            det = state.get_detector()
            lm: DenseFaceLandmarker | None = None
            if state.registry.model_path("face_landmarker").is_file():
                lm = DenseFaceLandmarker(state.registry, auto_download=False)
            report = analyze_source_dataset(
                ds_dir,
                dataset_id,
                name,
                det,
                landmarker=lm,
                project_root=state.ws.project_dir(project_id),
            )
        except Exception as exc:  # noqa: BLE001 — Graceful fallback when local ONNX weights are absent
            logger.warning("Local diversity audit skipped (%s); saving unanalyzed source dataset.", exc)

    if report is None:
        report = SourceDiversityReport(
            dataset_id=dataset_id,
            name=name,
            photo_count=len(photo_files),
            video_count=len(video_files),
            video_filenames=[vp.name for vp in video_files],
            accepted_count=0,
            readiness="insufficient",
            missing_tips=[
                "Source media uploaded; run Dense Extraction or Training on Colab Pro to extract all reference videos & complete full 478-pt audit."
            ],
        )

    state.ws.save_source_dataset(project_id, report)
    return report


def _save_uploaded_source_media(
    ds_dir: Path,
    files: list[UploadFile],
) -> tuple[int, int]:
    saved_photos = 0
    saved_videos = 0
    allowed = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    existing_count = sum(1 for p in ds_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed)
    for idx, up in enumerate(files):
        raw_name = _sanitize_name(up.filename or f"sample_{idx:03d}.jpg", f"sample_{idx:03d}.jpg")
        ext = Path(raw_name).suffix.lower()
        if ext not in allowed:
            continue
        dest = ds_dir / f"{existing_count + idx:03d}_{raw_name}"
        with open(dest, "wb") as out_fh:
            shutil.copyfileobj(up.file, out_fh)
        if ext in VIDEO_EXTENSIONS:
            saved_videos += 1
        else:
            saved_photos += 1
    return saved_photos, saved_videos


@router.post("/source-datasets", status_code=201)
def create_source_dataset(
    project_id: str,
    files: Annotated[list[UploadFile], File(...)],
    state: Annotated[AppState, Depends(get_state)],
    name: Annotated[str, Form()] = "Source Identity",
    analyze: Annotated[bool, Form()] = True,
) -> dict:
    """Upload source photos and/or multiple reference training videos and run Diversity Audit."""
    _load_project_or_404(state, project_id)
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one source photo or reference video.")

    dataset_id = f"src_{uuid.uuid4().hex[:8]}"
    ds_dir = state.ws.source_dataset_dir(project_id, dataset_id)
    ds_dir.mkdir(parents=True, exist_ok=True)

    saved_photos, saved_videos = _save_uploaded_source_media(ds_dir, files)
    if saved_photos == 0 and saved_videos == 0:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail="No supported image (.jpg/.png/.webp) or video (.mp4/.mov/.mkv) files were uploaded.",
        )

    clean_name = name.strip() or dataset_id
    report = _run_optional_diversity_audit(state, project_id, ds_dir, dataset_id, clean_name, analyze)
    return report.model_dump()


@router.post("/source-datasets/{dataset_id}/media", status_code=200)
def append_source_dataset_media(
    project_id: str,
    dataset_id: str,
    files: Annotated[list[UploadFile], File(...)],
    state: Annotated[AppState, Depends(get_state)],
    analyze: Annotated[bool, Form()] = True,
) -> dict:
    """Append additional source photos and/or reference training videos to an existing Source Identity dataset."""
    _load_project_or_404(state, project_id)
    try:
        existing = state.ws.load_source_dataset(project_id, dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Source dataset not found: {dataset_id}") from exc

    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one photo or reference video to append.")

    ds_dir = state.ws.source_dataset_dir(project_id, dataset_id)
    ds_dir.mkdir(parents=True, exist_ok=True)

    saved_photos, saved_videos = _save_uploaded_source_media(ds_dir, files)
    if saved_photos == 0 and saved_videos == 0:
        raise HTTPException(
            status_code=400,
            detail="No supported image (.jpg/.png/.webp) or video (.mp4/.mov/.mkv) files were uploaded.",
        )

    # Invalidate cached dense source facesets for this dataset so next training/extend batch uses all new media
    dense_root = state.ws.dense_facesets_dir(project_id)
    if dense_root.is_dir():
        for stale_dir in dense_root.glob(f"src_{dataset_id}_*"):
            if stale_dir.is_dir():
                shutil.rmtree(stale_dir, ignore_errors=True)

    report = _run_optional_diversity_audit(state, project_id, ds_dir, dataset_id, existing.name, analyze)
    return report.model_dump()


# --- Neural Training Runs & Extend / Retrain Batches ---


def _reconcile_training_run_meta(state: AppState, project_id: str, meta: TrainingRunMeta) -> TrainingRunMeta:
    """Self-heal `dfm_rel_path` / preview paths if `model.dfm` or preview PNGs exist locally on disk."""
    run_dir = state.ws.training_run_dir(project_id, meta.run_id)
    dirty = False
    dfm_file = run_dir / "model.dfm"
    if not meta.dfm_rel_path and dfm_file.is_file() and dfm_file.stat().st_size > 0:
        meta.dfm_rel_path = f"training_runs/{meta.run_id}/model.dfm"
        dirty = True
    previews_dir = run_dir / "previews"
    if previews_dir.is_dir():
        pngs = sorted(previews_dir.glob("step_*.png"))
        rels = [f"training_runs/{meta.run_id}/previews/{p.name}" for p in pngs]
        if rels and rels != meta.preview_rel_paths:
            meta.preview_rel_paths = rels
            meta.latest_preview_rel_path = rels[-1]
            dirty = True
    if dirty:
        state.ws.save_training_run(meta)
    return meta


@router.get("/training/runs")
def list_training_runs(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    state.sync_s3_queue_and_runs_throttled()
    runs = [_reconcile_training_run_meta(state, project_id, r) for r in state.ws.list_training_runs(project_id)]
    return {"runs": [r.model_dump() for r in runs]}


@router.get("/training/runs/{run_id}")
def get_training_run(
    project_id: str,
    run_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    state.sync_s3_queue_and_runs_throttled()
    try:
        meta = _reconcile_training_run_meta(state, project_id, state.ws.load_training_run(project_id, run_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Training run not found: {run_id}") from exc
    run_dir = state.ws.training_run_dir(project_id, run_id)
    metrics = _read_metrics_jsonl(run_dir)
    gallery_rel = (
        f"training_runs/{run_id}/previews/aligned_gallery.png"
        if (run_dir / "previews" / "aligned_gallery.png").is_file()
        else None
    )
    return {
        **meta.model_dump(),
        "metrics": metrics,
        "aligned_gallery_rel_path": gallery_rel,
    }


@router.post("/training/runs/{run_id}/download-artifacts")
def download_training_run_artifacts(
    project_id: str,
    run_id: str,
    body: DownloadArtifactsRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """On-demand download of aligned facesets (`aligned_cache.tar`) and SAEHD checkpoints from S3 to local disk."""
    _load_project_or_404(state, project_id)
    try:
        state.ws.load_training_run(project_id, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Training run not found: {run_id}") from exc
    try:
        return state.download_training_run_artifacts(
            project_id,
            run_id,
            include_aligned=body.include_aligned,
            include_checkpoint=body.include_checkpoint,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to download S3 artifacts: {exc}") from exc


@router.post("/training/runs", status_code=201)
def create_training_run(
    project_id: str,
    body: CreateTrainingRunRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Enforce the <= 5-minute V3 duration cap and enqueue a Real DeepFaceLab Whole-Face SAEHD training run."""
    proj = _load_project_or_404(state, project_id)

    # Hard <= 5-minute (300s) enforcement
    try:
        validate_v2_duration_or_trim(proj.video, body.trim_window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Verify source dataset exists if supplied (optional only during V4.4 Fast Fine-Tune with inherited data_src)
    is_finetune = bool(body.base_run_project_id and body.base_run_id)
    src_ds_id = (body.source_dataset_id or "").strip() or None
    if src_ds_id:
        try:
            state.ws.load_source_dataset(project_id, src_ds_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Source dataset not found: {src_ds_id}",
            ) from exc
    elif not (is_finetune and body.inherit_base_src_aligned):
        raise HTTPException(
            status_code=400,
            detail="source_dataset_id is required unless fine-tuning with inherit_base_src_aligned=True.",
        )

    base_meta: TrainingRunMeta | None = None
    if is_finetune:
        try:
            base_meta = state.ws.load_training_run(body.base_run_project_id or "", body.base_run_id or "")
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Base training run not found: {body.base_run_project_id}/{body.base_run_id}",
            ) from exc

    spec = DFL_PRETRAINED_SPECS.get(body.preset)
    pretrained_by_key = {item["key"]: item for item in state.registry.list_dfl_pretrained()}
    eff_pretrained_req = (body.pretrained_model or body.preset).strip()
    pt_item = (
        pretrained_by_key.get(eff_pretrained_req)
        if (base_meta is None and eff_pretrained_req and eff_pretrained_req != "scratch")
        else None
    )

    cfg_kwargs: dict[str, object] = {
        "preset": body.preset,
        "pretrained_model": eff_pretrained_req or body.preset,
    }
    if spec is not None:
        cfg_kwargs.update(
            {
                "resolution": spec.resolution,
                "archi": spec.archi,
                "face_type": spec.face_type,
                "batch_size": spec.default_batch_size,
                "total_steps": spec.default_steps,
            }
        )

    if base_meta is None and pt_item is not None:
        pt_archi = str(pt_item.get("archi") or "liae-udt").lower()
        if body.archi is not None:
            req_archi = body.archi.lower()
            if req_archi.startswith("df") and not pt_archi.startswith("df"):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Architecture '{req_archi}' cannot load LIAE pretrained base '{eff_pretrained_req}' "
                        f"({pt_archi}). Choose 'scratch' or a DF-UDT pretrained base (e.g., 'dfl_df_256_f' or "
                        "an imported DF-UDT folder under models_cache/dfl_pretrained/)."
                    ),
                )
            if req_archi.startswith("liae") and pt_archi.startswith("df"):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Architecture '{req_archi}' cannot load DF pretrained base '{eff_pretrained_req}' "
                        f"({pt_archi}). Choose 'scratch' or a LIAE pretrained base."
                    ),
                )
        # Auto-lock immutable structural dimensions to the selected catalog or custom pretrained checkpoint
        cfg_kwargs.update(
            {
                "resolution": pt_item["resolution"],
                "archi": pt_item["archi"],
                "face_type": pt_item["face_type"],
                "batch_size": pt_item["default_batch_size"],
                "total_steps": pt_item["default_steps"],
            }
        )

    if base_meta is not None:
        eff_ft_mode: FinetuneMode = (
            body.finetune_mode if body.finetune_mode != "none" else "same_target_new_scene"
        )
        cfg_kwargs.update(
            {
                "preset": base_meta.config.preset,
                "pretrained_model": f"finetune:{base_meta.project_id}/{base_meta.run_id}",
                "resolution": base_meta.config.resolution,
                "archi": base_meta.config.archi,
                "face_type": base_meta.config.face_type,
                "batch_size": base_meta.config.batch_size,
                "base_run_project_id": base_meta.project_id,
                "base_run_id": base_meta.run_id,
                "inherit_base_src_aligned": body.inherit_base_src_aligned,
                "finetune_mode": eff_ft_mode,
                **FINETUNE_PRESETS[eff_ft_mode],
            }
        )

    structural_locked = base_meta is not None or pt_item is not None
    override_fields = (
        ("total_steps", "batch_size", "eyes_mouth_prio", "uniform_yaw", "true_face_power", "gan_power", "ct_mode", "use_xseg", "preview_interval", "checkpoint_interval")
        if structural_locked
        else ("face_type", "archi", "total_steps", "batch_size", "eyes_mouth_prio", "uniform_yaw", "true_face_power", "gan_power", "ct_mode", "use_xseg", "preview_interval", "checkpoint_interval")
    )
    for field_name in override_fields:
        val = getattr(body, field_name)
        if val is not None:
            cfg_kwargs[field_name] = val

    cfg = TrainingConfig(**cfg_kwargs)  # type: ignore[arg-type]
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    meta = TrainingRunMeta(
        run_id=run_id,
        project_id=project_id,
        track_id=body.track_id,
        source_dataset_id=src_ds_id or "",
        pretrained_model=cfg.pretrained_model,
        status="queued",
        current_step=0,
        target_steps=cfg.total_steps,
        current_stage=dfl_stage_for_step(0, cfg.total_steps, cfg),
        config=cfg,
        trim_window=body.trim_window,
        base_run_project_id=cfg.base_run_project_id,
        base_run_id=cfg.base_run_id,
    )
    state.ws.save_training_run(meta)

    job = state.queue.create_and_enqueue(
        project_id=project_id,
        job_type=JobType.TRAIN_DFL_MODEL,
        target=body.target,
        training_config=cfg,
        training_run_id=run_id,
        source_dataset_id=src_ds_id,
        track_id=body.track_id,
        trim_window=body.trim_window,
    )
    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()
    elif body.target == JobTarget.AWS:
        try:
            state.dispatch_or_sync_aws_job(job)
        except Exception as exc:  # noqa: BLE001
            job.message = f"Queued for AWS (auto-launch pending: {exc})"

    return {"run": meta.model_dump(), "job": job.model_dump()}


@router.post("/training/runs/{run_id}/extend", status_code=201)
def extend_training_run(
    project_id: str,
    run_id: str,
    body: ExtendTrainingRunRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Queue an Extend / Retrain batch resuming weights from an existing DFL SAEHD model workspace."""
    _load_project_or_404(state, project_id)
    try:
        meta = state.ws.load_training_run(project_id, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Training run not found: {run_id}") from exc

    dfl_model_dir = state.ws.training_run_dir(project_id, run_id) / "dfl_workspace" / "model"
    if not meta.checkpoint_rel_path and not dfl_model_dir.is_dir() and meta.current_step <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Training run '{run_id}' has no saved DFL checkpoint yet; wait for initial training to save a checkpoint.",
        )

    cfg_updates: dict[str, object] = {
        "extend_steps": body.extend_steps,
        "force_stage": body.force_stage,
    }
    for field_name in ("true_face_power", "gan_power", "ct_mode", "preview_interval", "checkpoint_interval"):
        val = getattr(body, field_name)
        if val is not None:
            cfg_updates[field_name] = val

    new_cfg = meta.config.model_copy(update=cfg_updates)
    meta.config = new_cfg
    meta.status = "queued"
    meta.target_steps = meta.current_step + body.extend_steps
    state.ws.save_training_run(meta)

    job = state.queue.create_and_enqueue(
        project_id=project_id,
        job_type=JobType.TRAIN_DFL_MODEL,
        target=body.target,
        training_config=new_cfg,
        training_run_id=run_id,
        source_dataset_id=meta.source_dataset_id,
        track_id=meta.track_id,
        trim_window=meta.trim_window,
    )
    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()
    elif body.target == JobTarget.AWS:
        try:
            state.dispatch_or_sync_aws_job(job)
        except Exception as exc:  # noqa: BLE001
            job.message = f"Queued for AWS (auto-launch pending: {exc})"

    return {"run": meta.model_dump(), "job": job.model_dump()}


# --- Sample-Frame VFX Merge Previews ---


@router.get("/merge-preview")
def list_merge_previews(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _load_project_or_404(state, project_id)
    out_dir = state.ws.merge_previews_dir(project_id)
    previews: list[dict[str, object]] = []
    if out_dir.is_dir():
        for cmp_path in sorted(out_dir.glob("compare_f*.png")):
            stem = cmp_path.stem  # compare_f000010
            try:
                fidx = int(stem.split("_f", 1)[1])
            except (IndexError, ValueError):
                fidx = 0
            sw_name = f"swapped_f{fidx:06d}.png"
            mask_name = f"mask_f{fidx:06d}.png"
            previews.append(
                {
                    "frame_idx": fidx,
                    "compare_rel_path": f"stage2/merge_previews/{cmp_path.name}",
                    "swapped_rel_path": f"stage2/merge_previews/{sw_name}"
                    if (out_dir / sw_name).is_file()
                    else None,
                    "mask_debug_rel_path": f"stage2/merge_previews/{mask_name}"
                    if (out_dir / mask_name).is_file()
                    else None,
                }
            )
    return {"previews": previews}


@router.post("/merge-preview")
def render_merge_preview(
    project_id: str,
    body: RenderMergePreviewRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Render N tuned before/after sample frames using `VFXCompositor` (sync local or queued Colab)."""
    proj = _load_project_or_404(state, project_id)
    if body.trim_window is not None:
        try:
            validate_v2_duration_or_trim(proj.video, body.trim_window)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    assigns = body.assignments or proj.swap_assignments
    enabled = [a for a in assigns if a.enabled]
    if not enabled:
        raise HTTPException(
            status_code=400,
            detail="Enable at least one TrackSwapAssignment before generating merge previews.",
        )

    if body.target == JobTarget.LOCAL and body.sync:
        runner = Stage2Runner(
            state.ws,
            device="cpu",
            custom_swapper=state.get_custom_swapper(),
        )
        try:
            previews = runner.render_sample_merge_previews(
                project_id=project_id,
                assignments=assigns,
                config=body.stage2_config or proj.stage2_config,
                vfx_config=body.vfx_config,
                trim_window=body.trim_window,
                frame_indices=body.frame_indices,
                num_samples=body.num_samples,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "mode": "sync",
            "previews": previews,
            "vfx_config": body.vfx_config.model_dump(),
        }

    job = state.queue.create_and_enqueue(
        project_id=project_id,
        job_type=JobType.RENDER_MERGE_PREVIEW,
        target=body.target,
        stage2_config=body.stage2_config or proj.stage2_config,
        swap_assignments=assigns,
        vfx_config=body.vfx_config,
        trim_window=body.trim_window,
    )
    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()
    elif body.target == JobTarget.AWS:
        try:
            state.dispatch_or_sync_aws_job(job)
        except Exception as exc:  # noqa: BLE001
            job.message = f"Queued for AWS (auto-launch pending: {exc})"

    return {
        "mode": "queued",
        "job": job.model_dump(),
        "vfx_config": body.vfx_config.model_dump(),
    }
