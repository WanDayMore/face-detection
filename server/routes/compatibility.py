"""FastAPI V5.1 routes: ₱0 Local CPU Face Compatibility Analyzer, Quick Candidate Screener & VFX Mitigations."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from face_pipeline.dense.compatibility import evaluate_face_compatibility
from face_pipeline.dense.landmarker import DenseFaceLandmarker
from face_pipeline.stage2.reference_fusion import IMAGE_EXTENSIONS
from face_pipeline.storage.schemas import ProjectManifest, VFXBlendConfig
from server.state import AppState, get_state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects/{project_id}/compatibility", tags=["v5-1-compatibility"])


class EvaluateDatasetCompatibilityRequest(BaseModel):
    source_dataset_id: str = Field(min_length=1)
    track_id: int = Field(ge=1)


def _load_project_or_404(state: AppState, project_id: str) -> ProjectManifest:
    try:
        return state.ws.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}") from exc


def _resolve_landmarker(state: AppState):
    factory = getattr(state, "_landmarker_factory", None)
    if callable(factory):
        return factory(state.registry)
    return DenseFaceLandmarker(model_registry=state.registry)


def _save_temp_images(files: list[UploadFile], dest_dir: Path, max_files: int) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, up in enumerate(files[:max_files]):
        raw_name = Path(up.filename or f"photo_{idx}.jpg").name
        ext = Path(raw_name).suffix.lower() or ".jpg"
        if ext not in IMAGE_EXTENSIONS:
            continue
        out_path = dest_dir / f"{idx:02d}_{raw_name.replace(' ', '_')}"
        with open(out_path, "wb") as fh:
            shutil.copyfileobj(up.file, fh)
        saved.append(out_path)
    return saved


@router.get("")
def list_compatibility_reports(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """List saved face compatibility reports sorted highest-score-first (ranked candidate leaderboard)."""
    _load_project_or_404(state, project_id)
    reports = state.ws.list_compatibility_reports(project_id)
    return {"reports": [r.model_dump() for r in reports]}


@router.post("/evaluate-dataset", status_code=201)
def evaluate_dataset_compatibility(
    project_id: str,
    body: EvaluateDatasetCompatibilityRequest,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Run ₱0 local CPU compatibility analysis comparing an uploaded Source Dataset against a Stage 1 Track ID."""
    _load_project_or_404(state, project_id)
    try:
        ds_meta = state.ws.load_source_dataset(project_id, body.source_dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Source dataset not found: {body.source_dataset_id}",
        ) from exc

    detector = state.get_detector()
    landmarker = _resolve_landmarker(state)
    available_pretrained = state.registry.list_dfl_pretrained()
    try:
        report = evaluate_face_compatibility(
            state.ws,
            project_id,
            mode="source_dataset",
            candidate_name=ds_meta.name,
            detector=detector,
            landmarker=landmarker,
            source_dataset_id=body.source_dataset_id,
            track_id=body.track_id,
            available_pretrained=available_pretrained,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Compatibility dataset evaluation failed for %s", project_id)
        raise HTTPException(status_code=500, detail=f"Compatibility analysis failed: {exc}") from exc
    return report.model_dump()


@router.post("/screen-candidate", status_code=201)
def screen_candidate_compatibility(
    project_id: str,
    state: Annotated[AppState, Depends(get_state)],
    candidate_name: Annotated[str, Form()] = "Candidate",
    track_id: Annotated[int | None, Form()] = None,
    candidate_photos: Annotated[list[UploadFile], File()] = [],  # noqa: B006
    target_photos: Annotated[list[UploadFile], File()] = [],  # noqa: B006
) -> dict:
    """Quick ₱0 local CPU candidate screener accepting 1–5 reference photos + track_id OR 1–3 target override photos."""
    _load_project_or_404(state, project_id)
    if not candidate_photos:
        raise HTTPException(status_code=400, detail="Upload 1–5 candidate photos to screen.")
    if track_id is None and not target_photos:
        raise HTTPException(
            status_code=400,
            detail="Provide either a Stage 1 track_id or 1–3 target override photos.",
        )

    detector = state.get_detector()
    landmarker = _resolve_landmarker(state)
    available_pretrained = state.registry.list_dfl_pretrained()

    with tempfile.TemporaryDirectory(prefix="fp_compat_") as tmp_str:
        tmp_dir = Path(tmp_str)
        saved_cand = _save_temp_images(candidate_photos, tmp_dir / "candidate", max_files=5)
        if not saved_cand:
            raise HTTPException(
                status_code=400,
                detail="No supported image files (.jpg/.png/.webp/.bmp) found in candidate_photos.",
            )
        saved_tgt = _save_temp_images(target_photos, tmp_dir / "target", max_files=3) if target_photos else None
        try:
            report = evaluate_face_compatibility(
                state.ws,
                project_id,
                mode="quick_candidate",
                candidate_name=candidate_name,
                detector=detector,
                landmarker=landmarker,
                candidate_photo_paths=saved_cand,
                track_id=track_id,
                target_photo_paths=saved_tgt,
                available_pretrained=available_pretrained,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Candidate screening failed for %s", project_id)
            raise HTTPException(status_code=500, detail=f"Candidate screening failed: {exc}") from exc
    return report.model_dump()


@router.get("/{report_id}/overlay")
def get_compatibility_overlay(
    project_id: str,
    report_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> FileResponse:
    """Serve the rendered 512x512 canonical 478-pt wireframe overlay PNG for a compatibility report."""
    _load_project_or_404(state, project_id)
    try:
        report = state.ws.load_compatibility_report(project_id, report_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=f"Compatibility report not found: {report_id}") from exc
    if not report.overlay_rel_path:
        raise HTTPException(status_code=404, detail="Overlay image not available for this report.")
    overlay_path = state.ws.resolve_project_path(project_id, report.overlay_rel_path)
    if not overlay_path.is_file():
        raise HTTPException(status_code=404, detail="Overlay PNG missing on disk.")
    return FileResponse(overlay_path, media_type="image/png")


@router.post("/{report_id}/apply-vfx-mitigation")
def apply_compatibility_vfx_mitigation(
    project_id: str,
    report_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Persist the report's recommended Stage 2 VFX settings onto the project manifest for 3. Merge."""
    proj = _load_project_or_404(state, project_id)
    try:
        report = state.ws.load_compatibility_report(project_id, report_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=f"Compatibility report not found: {report_id}") from exc

    mit = report.mitigation
    base_vfx = proj.recommended_vfx_config or VFXBlendConfig()
    ct_map = {"sot": "sot", "lct": "lct", "none": "none", "rct": "lab", "mkl": "lct"}
    updated_vfx = base_vfx.model_copy(
        update={
            "color_transfer_mode": ct_map.get(mit.recommended_ct_mode, "lct"),
            "jaw_inpaint_enabled": True,
            "jaw_inpaint_dilate_px": mit.recommended_jaw_inpaint_dilate_px,
            "directional_relight_strength": mit.recommended_relight_strength,
        }
    )
    proj.recommended_vfx_config = updated_vfx
    state.ws.save_project(proj)
    return {
        "ok": True,
        "project_id": project_id,
        "report_id": report_id,
        "recommended_vfx_config": updated_vfx.model_dump(),
    }


@router.delete("/{report_id}")
def delete_compatibility_report(
    project_id: str,
    report_id: str,
    state: Annotated[AppState, Depends(get_state)],
) -> dict:
    """Delete a compatibility report from the project's ranked candidate leaderboard."""
    _load_project_or_404(state, project_id)
    try:
        deleted = state.ws.delete_compatibility_report(project_id, report_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Compatibility report not found: {report_id}")
    return {"deleted": True, "report_id": report_id}
