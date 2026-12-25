"""Drive-safe workspace manager using atomic file writes and chunked storage."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

from .schemas import (
    ChunkCheckpoint,
    OccluderEditFile,
    ProjectManifest,
    ProjectObservationsReport,
    ReferenceSetMeta,
    SourceDiversityReport,
    TrackEditFile,
    TracksIndex,
    TrainingRunMeta,
    VideoMetadata,
    utc_now_iso,
)

TModel = TypeVar("TModel", bound=BaseModel)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically using a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(6):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.025 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, data: BaseModel | dict) -> None:
    """Serialize Pydantic model or dict as pretty JSON and write atomically."""
    if isinstance(data, BaseModel):
        payload = data.model_dump_json(indent=2).encode("utf-8")
    else:
        payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    atomic_write_bytes(path, payload)


def read_json_model(path: Path, model_cls: type[TModel]) -> TModel:
    """Read and validate a Pydantic model from a JSON file with transient Windows/Drive retry."""
    for attempt in range(5):
        try:
            raw = path.read_text(encoding="utf-8")
            return model_cls.model_validate_json(raw)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise RuntimeError(f"Unreachable read retry state for {path}")


class WorkspaceManager:
    """Manages Drive-safe folder structure for models, jobs, workers, and projects."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.ensure_layout()

    @property
    def models_dir(self) -> Path:
        return self.root / "models_cache"

    @property
    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    @property
    def workers_dir(self) -> Path:
        return self.root / "workers"

    @property
    def projects_dir(self) -> Path:
        return self.root / "projects"

    def ensure_layout(self) -> None:
        for sub in [
            self.root,
            self.models_dir,
            self.workers_dir,
            self.projects_dir,
            self.jobs_dir / "pending",
            self.jobs_dir / "running",
            self.jobs_dir / "completed",
            self.jobs_dir / "failed",
        ]:
            sub.mkdir(parents=True, exist_ok=True)

    # --- Project paths ---

    def project_dir(self, project_id: str) -> Path:
        return self.projects_dir / project_id

    def project_manifest_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def source_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "source"

    def references_dir(self, project_id: str) -> Path:
        return self.source_dir(project_id) / "references"

    def ref_set_dir(self, project_id: str, ref_set_id: str) -> Path:
        return self.references_dir(project_id) / ref_set_id

    def stage1_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "stage1"

    def stage1_chunks_dir(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "chunks"

    def stage1_thumbnails_dir(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "thumbnails"

    def stage1_qa_chunks_dir(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "qa_chunks"

    def stage1_occluders_dir(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "occluders"

    def stage1_checkpoint_path(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "checkpoint.json"

    def tracks_index_path(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "tracks_index.json"

    def observations_report_path(self, project_id: str) -> Path:
        return self.stage1_dir(project_id) / "observations.json"

    def edits_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "edits" / "track_edits.json"

    def occluder_edits_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "edits" / "occluder_edits.json"

    def facesets_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "facesets"

    def stage2_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "stage2"

    def stage2_chunks_dir(self, project_id: str) -> Path:
        return self.stage2_dir(project_id) / "chunks"

    def stage2_checkpoint_path(self, project_id: str) -> Path:
        return self.stage2_dir(project_id) / "checkpoint.json"

    # --- V2 Dense Datasets, Training Runs & Merge Previews ---

    def source_datasets_dir(self, project_id: str) -> Path:
        return self.source_dir(project_id) / "source_datasets"

    def source_dataset_dir(self, project_id: str, dataset_id: str) -> Path:
        return self.source_datasets_dir(project_id) / dataset_id

    def dense_facesets_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "dense_facesets"

    def training_runs_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "training_runs"

    def training_run_dir(self, project_id: str, run_id: str) -> Path:
        return self.training_runs_dir(project_id) / run_id

    def merge_previews_dir(self, project_id: str) -> Path:
        return self.stage2_dir(project_id) / "merge_previews"

    def resolve_project_path(self, project_id: str, rel_path: str) -> Path:
        """Resolve a project-relative path safely inside project_dir."""
        base = self.project_dir(project_id).resolve()
        candidate = (base / rel_path).resolve()
        if not str(candidate).startswith(str(base)):
            raise ValueError(f"Path traversal blocked: {rel_path}")
        return candidate

    # --- Project CRUD ---

    def create_project(
        self,
        name: str,
        video_meta: VideoMetadata,
        project_id: str | None = None,
    ) -> ProjectManifest:
        pid = project_id or f"proj_{uuid.uuid4().hex[:10]}"
        pdir = self.project_dir(pid)
        for d in [
            pdir,
            self.source_dir(pid),
            self.references_dir(pid),
            self.stage1_chunks_dir(pid),
            self.stage1_thumbnails_dir(pid),
            self.stage1_qa_chunks_dir(pid),
            self.edits_path(pid).parent,
            self.facesets_dir(pid),
            self.stage2_chunks_dir(pid),
        ]:
            d.mkdir(parents=True, exist_ok=True)

        manifest = ProjectManifest(
            project_id=pid,
            name=name,
            video=video_meta,
        )
        self.save_project(manifest)
        self.save_edits(pid, TrackEditFile())
        return manifest

    def list_projects(self) -> list[ProjectManifest]:
        projects: list[ProjectManifest] = []
        if not self.projects_dir.exists():
            return projects
        for child in sorted(self.projects_dir.iterdir()):
            mpath = child / "project.json"
            if mpath.is_file():
                try:
                    projects.append(read_json_model(mpath, ProjectManifest))
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping unreadable project manifest %s: %s", mpath, exc)
                    continue
        projects.sort(key=lambda p: p.updated_at, reverse=True)
        return projects

    def load_project(self, project_id: str) -> ProjectManifest:
        path = self.project_manifest_path(project_id)
        if not path.is_file():
            raise FileNotFoundError(f"Project not found: {project_id}")
        return read_json_model(path, ProjectManifest)

    def reconcile_project_manifest(
        self,
        manifest: ProjectManifest,
        *,
        active_job_types: set[str] | None = None,
        persist: bool = True,
    ) -> ProjectManifest:
        """Self-heal stale `stage1_status` / `annotated_qa_rel_path` / `swapped_output_rel_path` from on-disk artifacts."""
        active = active_job_types or set()
        pid = manifest.project_id
        qa_path = self.stage1_dir(pid) / "annotated_qa.mp4"
        idx_path = self.tracks_index_path(pid)
        sw_path = self.stage2_dir(pid) / "swapped_output.mp4"
        dirty = False

        has_qa_file = qa_path.is_file() and qa_path.stat().st_size > 0
        has_sw_file = sw_path.is_file() and sw_path.stat().st_size > 0

        if not manifest.annotated_qa_rel_path and has_qa_file:
            manifest.annotated_qa_rel_path = "stage1/annotated_qa.mp4"
            dirty = True

        if not manifest.swapped_output_rel_path and has_sw_file:
            manifest.swapped_output_rel_path = "stage2/swapped_output.mp4"
            dirty = True

        if (
            manifest.stage1_status in {"not_started", "queued", "running"}
            and "stage1_track" not in active
            and (idx_path.is_file() or has_qa_file)
        ):
            manifest.stage1_status = "completed"
            dirty = True

        if (
            manifest.stage2_status in {"not_started", "queued", "running"}
            and "stage2_swap" not in active
            and has_sw_file
        ):
            manifest.stage2_status = "completed"
            dirty = True

        if dirty and persist:
            self.save_project(manifest)
        return manifest

    def save_project(self, manifest: ProjectManifest) -> None:
        manifest.updated_at = utc_now_iso()
        atomic_write_json(self.project_manifest_path(manifest.project_id), manifest)

    def delete_project(self, project_id: str) -> None:
        pdir = self.project_dir(project_id)
        if pdir.exists():
            shutil.rmtree(pdir)

    # --- Tracks Index, Edits, Checkpoints, Reference Sets ---

    def load_tracks_index(self, project_id: str) -> TracksIndex | None:
        path = self.tracks_index_path(project_id)
        if not path.is_file():
            return None
        return read_json_model(path, TracksIndex)

    def save_tracks_index(self, index: TracksIndex) -> None:
        index.updated_at = utc_now_iso()
        atomic_write_json(self.tracks_index_path(index.project_id), index)

    def load_observations_report(self, project_id: str) -> ProjectObservationsReport | None:
        path = self.observations_report_path(project_id)
        if not path.is_file():
            return None
        return read_json_model(path, ProjectObservationsReport)

    def save_observations_report(self, report: ProjectObservationsReport) -> None:
        report.updated_at = utc_now_iso()
        atomic_write_json(self.observations_report_path(report.project_id), report)

    def load_edits(self, project_id: str) -> TrackEditFile:
        path = self.edits_path(project_id)
        if not path.is_file():
            return TrackEditFile()
        return read_json_model(path, TrackEditFile)

    def save_edits(self, project_id: str, edits: TrackEditFile) -> None:
        edits.updated_at = utc_now_iso()
        atomic_write_json(self.edits_path(project_id), edits)

    def load_occluder_edits(self, project_id: str) -> OccluderEditFile:
        path = self.occluder_edits_path(project_id)
        if not path.is_file():
            return OccluderEditFile()
        return read_json_model(path, OccluderEditFile)

    def save_occluder_edits(self, project_id: str, edits: OccluderEditFile) -> None:
        edits.updated_at = utc_now_iso()
        atomic_write_json(self.occluder_edits_path(project_id), edits)

    def load_checkpoint(self, path: Path) -> ChunkCheckpoint | None:
        if not path.is_file():
            return None
        return read_json_model(path, ChunkCheckpoint)

    def save_checkpoint(self, path: Path, ckpt: ChunkCheckpoint) -> None:
        ckpt.updated_at = utc_now_iso()
        atomic_write_json(path, ckpt)

    def list_reference_sets(self, project_id: str) -> list[ReferenceSetMeta]:
        rdir = self.references_dir(project_id)
        if not rdir.exists():
            return []
        results: list[ReferenceSetMeta] = []
        for child in sorted(rdir.iterdir()):
            meta_path = child / "meta.json"
            if meta_path.is_file():
                try:
                    results.append(read_json_model(meta_path, ReferenceSetMeta))
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping unreadable reference set %s: %s", meta_path, exc)
                    continue
        return results

    def load_reference_set(self, project_id: str, ref_set_id: str) -> ReferenceSetMeta:
        meta_path = self.ref_set_dir(project_id, ref_set_id) / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Reference set not found: {ref_set_id}")
        return read_json_model(meta_path, ReferenceSetMeta)

    def save_reference_set(self, project_id: str, meta: ReferenceSetMeta) -> None:
        meta.updated_at = utc_now_iso()
        meta_path = self.ref_set_dir(project_id, meta.ref_set_id) / "meta.json"
        atomic_write_json(meta_path, meta)

    # --- V2 Source Diversity Reports & Training Runs ---

    def list_source_datasets(self, project_id: str) -> list[SourceDiversityReport]:
        sdir = self.source_datasets_dir(project_id)
        if not sdir.exists():
            return []
        out: list[SourceDiversityReport] = []
        for child in sorted(sdir.iterdir()):
            rpath = child / "diversity_report.json"
            if rpath.is_file():
                try:
                    out.append(read_json_model(rpath, SourceDiversityReport))
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping unreadable source dataset %s: %s", rpath, exc)
                    continue
        return out

    def load_source_dataset(self, project_id: str, dataset_id: str) -> SourceDiversityReport:
        rpath = self.source_dataset_dir(project_id, dataset_id) / "diversity_report.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"Source dataset not found: {dataset_id}")
        return read_json_model(rpath, SourceDiversityReport)

    def save_source_dataset(self, project_id: str, report: SourceDiversityReport) -> None:
        report.updated_at = utc_now_iso()
        rpath = self.source_dataset_dir(project_id, report.dataset_id) / "diversity_report.json"
        atomic_write_json(rpath, report)

    def list_training_runs(self, project_id: str) -> list[TrainingRunMeta]:
        tdir = self.training_runs_dir(project_id)
        if not tdir.exists():
            return []
        runs: list[TrainingRunMeta] = []
        for child in sorted(tdir.iterdir()):
            mpath = child / "run.json"
            if mpath.is_file():
                try:
                    runs.append(read_json_model(mpath, TrainingRunMeta))
                except (OSError, ValueError) as exc:
                    logger.debug("Skipping unreadable training run %s: %s", mpath, exc)
                    continue
        runs.sort(key=lambda r: r.updated_at, reverse=True)
        return runs

    def load_training_run(self, project_id: str, run_id: str) -> TrainingRunMeta:
        mpath = self.training_run_dir(project_id, run_id) / "run.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Training run not found: {run_id}")
        return read_json_model(mpath, TrainingRunMeta)

    def save_training_run(self, meta: TrainingRunMeta) -> None:
        meta.updated_at = utc_now_iso()
        mpath = self.training_run_dir(meta.project_id, meta.run_id) / "run.json"
        atomic_write_json(mpath, meta)
