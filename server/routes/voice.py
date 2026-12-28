"""FastAPI V5 routes: Shared Voice Library, BS-RoFormer Stems, Custom/Mic Recordings, Approval Gate & Lossless Mux."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from face_pipeline.storage.schemas import (
    JobTarget,
    JobType,
    VoiceConvertConfig,
    VoiceEngineName,
    VoiceModelMeta,
    VoiceRecordingMeta,
    VoiceTakeMeta,
    VoiceTrainConfig,
    utc_now_iso,
)
from face_pipeline.video.writer import mux_audio_into_video
from face_pipeline.voice.audio_io import (
    AUDIO_EXTENSIONS,
    compute_waveform_peaks,
    extract_audio_to_wav,
    probe_audio_duration_sec,
)
from face_pipeline.voice.pipeline import VIDEO_EXTS, VoicePipelineRunner
from server.state import AppState, get_state

logger = logging.getLogger(__name__)

voice_library_router = APIRouter(prefix="/api/voice-library", tags=["v5-voice-library"])
project_voice_router = APIRouter(prefix="/api/projects/{project_id}/voice", tags=["v5-voice-studio"])

ALLOWED_VOICE_MEDIA_EXTS = AUDIO_EXTENSIONS | VIDEO_EXTS


def _safe_filename(raw: str | None, fallback: str) -> str:
    base = Path(raw or fallback).name
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base).strip("._")
    return cleaned or fallback


def _get_voice_runner(state: AppState, device: Literal["auto", "cpu", "cuda"] = "cpu") -> VoicePipelineRunner:
    if state._voice_runner_factory is not None:
        return state._voice_runner_factory(state.ws)
    return VoicePipelineRunner(state.ws, device=device)


class TrainVoiceRequest(BaseModel):
    engine: VoiceEngineName = "rvc_v2"
    sample_rate: Literal[32000, 40000, 48000] = 48000
    total_epochs: int = Field(default=200, ge=10, le=1000)
    save_every_epoch: int = Field(default=25, ge=5, le=200)
    batch_size: int = Field(default=8, ge=2, le=32)
    f0_method: Literal["rmvpe", "fcpe", "crepe"] = "rmvpe"
    separate_vocals_first: bool = True
    dereverb_dataset: bool = True
    target: JobTarget = JobTarget.AWS
    auto_run_local: bool = True


class PrepareStemsRequest(BaseModel):
    target: JobTarget = JobTarget.AWS
    sync: bool = False
    auto_run_local: bool = True


class CreateVoiceTakeRequest(BaseModel):
    config: VoiceConvertConfig
    target: JobTarget = JobTarget.AWS
    sync: bool = False
    auto_run_local: bool = True


class RemixVoiceTakeRequest(BaseModel):
    vocal_gain_db: float = Field(default=0.0, ge=-24.0, le=18.0)
    bgm_gain_db: float = Field(default=0.0, ge=-36.0, le=12.0)
    preserve_bgm: bool = True
    loudness_match: bool = True
    recording_offset_sec: float | None = Field(default=None, ge=0.0, le=3600.0)


class ApproveVoiceTakeRequest(BaseModel):
    decision: Literal["approved", "rejected"]


class MuxVoiceTakeRequest(BaseModel):
    target_video: Literal["swapped", "source"] = "swapped"


# --- Shared Voice Library (/api/voice-library) ---


@voice_library_router.get("")
def list_voice_library(
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    state.sync_s3_queue_and_runs_throttled()
    voices = state.ws.list_voice_models()
    return {"voices": [v.model_dump() for v in voices]}


@voice_library_router.post("", status_code=201)
def create_voice_profile(
    state: Annotated[AppState, Depends(get_state)],
    name: Annotated[str, Form(...)],
    engine: Annotated[VoiceEngineName, Form()] = "rvc_v2",
    notes: Annotated[str, Form()] = "",
    import_project_id: Annotated[str | None, Form()] = None,
    import_source_dataset_id: Annotated[str | None, Form()] = None,
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> dict:
    """Create a Shared Voice Library profile from uploaded audio/videos and/or an existing project's source dataset videos."""
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Voice name cannot be empty.")

    voice_id = f"voice_{uuid.uuid4().hex[:10]}"
    vdir = state.ws.voice_model_dir(voice_id)
    raw_dir = vdir / "dataset_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    idx = 0

    # 1. Save directly uploaded audio/video files
    for up in files or []:
        safe = _safe_filename(up.filename, f"clip_{idx:03d}.wav")
        ext = Path(safe).suffix.lower()
        if ext not in ALLOWED_VOICE_MEDIA_EXTS:
            continue
        dest = raw_dir / f"{idx:03d}_{safe}"
        with open(dest, "wb") as out_fh:
            shutil.copyfileobj(up.file, out_fh)
        if dest.stat().st_size > 0:
            saved_paths.append(dest)
            idx += 1

    # 2. Optionally pull videos directly from an existing project's source dataset (1-click reuse!)
    if import_project_id and import_source_dataset_id:
        ds_dir = state.ws.source_dataset_dir(import_project_id, import_source_dataset_id)
        if not ds_dir.is_dir():
            shutil.rmtree(vdir, ignore_errors=True)
            raise HTTPException(
                status_code=404,
                detail=f"Source dataset not found: {import_project_id}/{import_source_dataset_id}",
            )
        for child in sorted(ds_dir.iterdir()):
            if child.is_file() and child.suffix.lower() in ALLOWED_VOICE_MEDIA_EXTS:
                dest = raw_dir / f"{idx:03d}_{child.name}"
                shutil.copy2(child, dest)
                saved_paths.append(dest)
                idx += 1

    if not saved_paths:
        shutil.rmtree(vdir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail="Provide at least one readable audio (.wav/.mp3/.flac/.m4a) or reference video (.mp4/.mov) file.",
        )

    # Probe total duration and prepare a normalized reference_clip.wav immediately (enables instant Seed-VC v2 + audition)
    total_dur = 0.0
    ref_rel: str | None = None
    for p in saved_paths:
        total_dur += probe_audio_duration_sec(p)
    try:
        ref_dest = vdir / "reference_clip.wav"
        _, ref_dur = extract_audio_to_wav(saved_paths[0], ref_dest, sample_rate=48000, channels=1)
        if total_dur <= 0.0:
            total_dur = ref_dur
        ref_rel = f"models_cache/voice_library/{voice_id}/reference_clip.wav"
    except Exception as exc:  # noqa: BLE001 — Keep profile creation resilient if probe fails on exotic codec
        logger.warning("Reference clip extraction skipped for %s: %s", voice_id, exc)

    status: Literal["draft", "ready"] = "ready" if (engine == "seed_vc_v2" and ref_rel) else "draft"
    meta = VoiceModelMeta(
        voice_id=voice_id,
        name=clean_name,
        notes=notes.strip(),
        engine=engine,
        status=status,
        dataset_clip_count=len(saved_paths),
        dataset_duration_sec=round(total_dur, 2),
        reference_clip_rel_path=ref_rel,
        train_config=VoiceTrainConfig(engine=engine),
    )
    state.ws.save_voice_model(meta)
    return meta.model_dump()


@voice_library_router.post("/{voice_id}/train", status_code=201)
def train_voice_profile(
    voice_id: str,
    body: TrainVoiceRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Enqueue Applio RVC v2 training (or Seed-VC v2 reference prep) for a Shared Voice Library profile."""
    try:
        meta = state.ws.load_voice_model(voice_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Voice model not found: {voice_id}") from exc

    cfg = VoiceTrainConfig(
        engine=body.engine,
        sample_rate=body.sample_rate,
        total_epochs=body.total_epochs,
        save_every_epoch=body.save_every_epoch,
        batch_size=body.batch_size,
        f0_method=body.f0_method,
        separate_vocals_first=body.separate_vocals_first,
        dereverb_dataset=body.dereverb_dataset,
    )
    meta.status = "queued"
    meta.engine = cfg.engine
    meta.total_epochs = cfg.total_epochs if cfg.engine == "rvc_v2" else 0
    meta.train_config = cfg
    meta.error = None
    state.ws.save_voice_model(meta)

    job = state.queue.create_and_enqueue(
        project_id="__voice_library__",
        job_type=JobType.VOICE_TRAIN_MODEL,
        target=body.target,
        voice_id=voice_id,
        voice_train_config=cfg,
    )
    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()
    elif body.target == JobTarget.AWS:
        try:
            state.dispatch_or_sync_aws_job(job)
        except Exception as exc:  # noqa: BLE001
            job.message = f"Queued for AWS (auto-launch pending: {exc})"
    return {"voice": meta.model_dump(), "job": job.model_dump()}


@voice_library_router.delete("/{voice_id}")
def delete_voice_profile(
    voice_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    try:
        deleted = state.ws.delete_voice_model(voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Voice model not found: {voice_id}")
    return {"deleted": True, "voice_id": voice_id}


@voice_library_router.get("/{voice_id}/audio/{kind}")
def get_voice_library_audio(
    voice_id: str,
    kind: Literal["reference", "preview"],
    state: Annotated[AppState, Depends(get_state)],
) -> FileResponse:
    try:
        meta = state.ws.load_voice_model(voice_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Voice model not found: {voice_id}") from exc
    rel = meta.reference_clip_rel_path if kind == "reference" else meta.sample_preview_rel_path
    if not rel:
        raise HTTPException(status_code=404, detail=f"Voice '{kind}' audio clip not available yet.")
    path = state.ws.resolve_workspace_path(rel)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Voice audio file missing on disk.")
    return FileResponse(path, media_type="audio/wav")


# --- Per-Project Voice Studio (/api/projects/{project_id}/voice) ---


def _require_project(state: AppState, project_id: str):
    try:
        return state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc


@project_voice_router.get("/stems")
def get_project_voice_stems(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _require_project(state, project_id)
    state.sync_s3_queue_and_runs_throttled()
    stems = state.ws.load_video_audio_analysis(project_id)
    return {"stems": stems.model_dump() if stems else None}


@project_voice_router.post("/stems/prepare", status_code=201)
def prepare_project_voice_stems(
    project_id: str,
    body: PrepareStemsRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Separate video audio into clean vocals + instrumental BGM/SFX (BS-RoFormer) and cluster speakers."""
    _require_project(state, project_id)
    if body.sync and body.target == JobTarget.LOCAL:
        runner = _get_voice_runner(state, device="cpu")
        analysis = runner.prepare_video_stems(project_id)
        return {"mode": "sync", "stems": analysis.model_dump()}

    job = state.queue.create_and_enqueue(
        project_id=project_id,
        job_type=JobType.VOICE_PREPARE_STEMS,
        target=body.target,
    )
    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()
    elif body.target == JobTarget.AWS:
        try:
            state.dispatch_or_sync_aws_job(job)
        except Exception as exc:  # noqa: BLE001
            job.message = f"Queued for AWS (auto-launch pending: {exc})"
    return {"mode": "queued", "job": job.model_dump()}


@project_voice_router.get("/recordings")
def list_voice_recordings(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _require_project(state, project_id)
    recs = state.ws.list_voice_recordings(project_id)
    return {"recordings": [r.model_dump() for r in recs]}


@project_voice_router.post("/recordings", status_code=201)
def upload_voice_recording(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
    file: Annotated[UploadFile, File(...)],
    name: Annotated[str, Form()] = "",
    source_kind: Annotated[Literal["upload", "mic"], Form()] = "upload",
) -> dict:
    """Upload a custom audio recording (or browser MediaRecorder mic clip) normalized to 48kHz WAV."""
    _require_project(state, project_id)
    rec_id = f"rec_{uuid.uuid4().hex[:8]}"
    rdir = state.ws.voice_recordings_dir(project_id)
    rdir.mkdir(parents=True, exist_ok=True)

    safe = _safe_filename(file.filename, f"{rec_id}.webm")
    raw_tmp = rdir / f".raw_{rec_id}_{safe}"
    wav_dest = rdir / f"{rec_id}.wav"
    try:
        with open(raw_tmp, "wb") as out_fh:
            shutil.copyfileobj(file.file, out_fh)
        if raw_tmp.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio recording is empty.")
        _, dur = extract_audio_to_wav(raw_tmp, wav_dest, sample_rate=48000, channels=1)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio recording: {exc}") from exc
    finally:
        raw_tmp.unlink(missing_ok=True)

    peaks = compute_waveform_peaks(wav_dest, num_bins=160)
    clean_label = name.strip() or (f"Mic Recording ({dur:.1f}s)" if source_kind == "mic" else Path(safe).stem)
    rec = VoiceRecordingMeta(
        recording_id=rec_id,
        project_id=project_id,
        name=clean_label,
        source_kind=source_kind,
        wav_rel_path=f"voice/recordings/{rec_id}.wav",
        duration_sec=dur,
        waveform_peaks=peaks,
    )
    state.ws.save_voice_recording(rec)
    return rec.model_dump()


@project_voice_router.get("/takes")
def list_voice_takes(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    _require_project(state, project_id)
    state.sync_s3_queue_and_runs_throttled()
    takes = state.ws.list_voice_takes(project_id)
    return {"takes": [t.model_dump() for t in takes]}


@project_voice_router.post("/takes", status_code=201)
def create_voice_take(
    project_id: str,
    body: CreateVoiceTakeRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Create and enqueue a new converted audio take (`video_mimic` or `custom_recording`), starting as `pending_review`."""
    _require_project(state, project_id)
    cfg = body.config
    try:
        voice = state.ws.load_voice_model(cfg.voice_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Voice model not found: {cfg.voice_id}") from exc

    if cfg.mode == "custom_recording":
        if not cfg.recording_id:
            raise HTTPException(status_code=400, detail="Select or record a custom audio clip first.")
        try:
            state.ws.load_voice_recording(project_id, cfg.recording_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Recording not found: {cfg.recording_id}") from exc

    take_id = f"take_{uuid.uuid4().hex[:8]}"
    take = VoiceTakeMeta(
        take_id=take_id,
        project_id=project_id,
        voice_id=voice.voice_id,
        voice_name=voice.name,
        mode=cfg.mode,
        engine=cfg.engine,
        config=cfg,
        status="queued",
        approval_status="pending_review",
    )
    state.ws.save_voice_take(take)

    if body.sync and body.target == JobTarget.LOCAL:
        runner = _get_voice_runner(state, device="cpu")
        completed = runner.convert_take(project_id, take_id, config=cfg)
        return {"mode": "sync", "take": completed.model_dump()}

    job = state.queue.create_and_enqueue(
        project_id=project_id,
        job_type=JobType.VOICE_CONVERT_AUDIO,
        target=body.target,
        voice_id=voice.voice_id,
        voice_take_id=take_id,
        voice_convert_config=cfg,
    )
    if body.target == JobTarget.LOCAL and body.auto_run_local:
        state.drain_local_jobs_background()
    elif body.target == JobTarget.AWS:
        try:
            state.dispatch_or_sync_aws_job(job)
        except Exception as exc:  # noqa: BLE001
            job.message = f"Queued for AWS (auto-launch pending: {exc})"
    return {"mode": "queued", "take": take.model_dump(), "job": job.model_dump()}


@project_voice_router.post("/takes/{take_id}/remix")
def remix_voice_take(
    project_id: str,
    take_id: str,
    body: RemixVoiceTakeRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Instant local ₱0 rebalance of converted vocal dB, preserved BGM/SFX dB, and loudness matching."""
    _require_project(state, project_id)
    runner = _get_voice_runner(state, device="cpu")
    try:
        updated = runner.remix_take_local(
            project_id,
            take_id,
            vocal_gain_db=body.vocal_gain_db,
            bgm_gain_db=body.bgm_gain_db,
            preserve_bgm=body.preserve_bgm,
            loudness_match=body.loudness_match,
            recording_offset_sec=body.recording_offset_sec,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated.model_dump()


@project_voice_router.post("/takes/{take_id}/approval")
def set_voice_take_approval(
    project_id: str,
    take_id: str,
    body: ApproveVoiceTakeRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Explicit human-in-the-loop approval gate required before muxing converted audio into video."""
    proj = _require_project(state, project_id)
    try:
        take = state.ws.load_voice_take(project_id, take_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Voice take not found: {take_id}") from exc

    if body.decision == "approved" and take.status != "completed":
        raise HTTPException(status_code=400, detail="Only completed voice takes can be approved.")

    take.approval_status = body.decision
    take.approved_at = utc_now_iso() if body.decision == "approved" else None
    state.ws.save_voice_take(take)

    if body.decision == "approved":
        proj.approved_voice_take_id = take_id
    elif proj.approved_voice_take_id == take_id:
        proj.approved_voice_take_id = None
    state.ws.save_project(proj)
    return {"take": take.model_dump(), "project": proj.model_dump()}


@project_voice_router.post("/takes/{take_id}/mux")
def mux_approved_voice_take(
    project_id: str,
    take_id: str,
    body: MuxVoiceTakeRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Losslessly mux an explicitly APPROVED voice take into Swapped MP4 or Source MP4 (local ₱0, ~1s)."""
    proj = _require_project(state, project_id)
    try:
        take = state.ws.load_voice_take(project_id, take_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Voice take not found: {take_id}") from exc

    if take.approval_status != "approved":
        raise HTTPException(
            status_code=400,
            detail="Audio take must be explicitly approved by the user before muxing into video.",
        )
    if take.status != "completed" or not take.mixed_audio_rel_path:
        raise HTTPException(status_code=400, detail="Approved take has no rendered mixed audio WAV.")

    audio_path = state.ws.resolve_project_path(project_id, take.mixed_audio_rel_path)
    if not audio_path.is_file():
        raise HTTPException(status_code=404, detail=f"Mixed audio WAV missing: {take.mixed_audio_rel_path}")

    if body.target_video == "swapped":
        if not proj.swapped_output_rel_path:
            raise HTTPException(
                status_code=400,
                detail="Swapped MP4 does not exist yet. Render Stage 2 first or choose target_video='source'.",
            )
        src_video_rel = proj.swapped_output_rel_path
    else:
        src_video_rel = proj.video.relative_path

    video_path = state.ws.resolve_project_path(project_id, src_video_rel)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Target video file missing: {src_video_rel}")

    out_rel = "stage2/output_dubbed.mp4"
    out_mp4 = state.ws.resolve_project_path(project_id, out_rel)
    mux_audio_into_video(video_path, audio_path, out_mp4)

    proj.dubbed_output_rel_path = out_rel
    proj.approved_voice_take_id = take_id
    state.ws.save_project(proj)
    return {
        "ok": True,
        "take_id": take_id,
        "dubbed_output_rel_path": out_rel,
        "project": proj.model_dump(),
    }
