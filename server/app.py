"""FastAPI application factory for the Local Control Plane & React QA Studio."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from face_pipeline import __version__
from face_pipeline.models.registry import ModelRegistry
from server.routes.aws import router as aws_router
from server.routes.compatibility import router as compatibility_router
from server.routes.jobs import router as jobs_router
from server.routes.media import router as media_router
from server.routes.models_library import router as models_library_router
from server.routes.projects import router as projects_router
from server.routes.tracks import router as tracks_router
from server.routes.training import router as training_router
from server.routes.voice import project_voice_router, voice_library_router
from server.routes.workspace import router as workspace_router
from server.state import AppState


def create_app(
    workspace_root: Path | str | None = None,
    *,
    detector_factory: Callable[[ModelRegistry], Any] | None = None,
    landmarker_factory: Callable[[ModelRegistry], Any] | None = None,
    swapper_factory: Callable[[], Any] | None = None,
    dfl_trainer_factory: Callable[[Any], Any] | None = None,
    voice_runner_factory: Callable[[Any], Any] | None = None,
    ec2_manager_factory: Callable[[Any], Any] | None = None,
    s3_syncer_factory: Callable[[Any], Any] | None = None,
    tailscale_client_factory: Callable[[Any, Any], Any] | None = None,
    preflight_fn: Callable[[Any], Any] | None = None,
    web_dist_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Face Detection & Modular Swap Studio API",
        version=__version__,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.pipeline = AppState(
        workspace_root=workspace_root,
        detector_factory=detector_factory,
        landmarker_factory=landmarker_factory,
        swapper_factory=swapper_factory,
        dfl_trainer_factory=dfl_trainer_factory,
        voice_runner_factory=voice_runner_factory,
        ec2_manager_factory=ec2_manager_factory,
        s3_syncer_factory=s3_syncer_factory,
        tailscale_client_factory=tailscale_client_factory,
        preflight_fn=preflight_fn,
    )

    @app.get("/api/health", tags=["system"])
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "workspace": str(app.state.pipeline.ws.root),
        }

    app.include_router(workspace_router)
    app.include_router(models_library_router)
    app.include_router(voice_library_router)
    app.include_router(aws_router)
    app.include_router(projects_router)
    app.include_router(media_router)
    app.include_router(tracks_router)
    app.include_router(compatibility_router)
    app.include_router(training_router)
    app.include_router(project_voice_router)
    app.include_router(jobs_router)

    # Mount compiled React SPA if web/dist exists
    dist_dir = web_dist_dir or (Path(__file__).resolve().parent.parent / "web" / "dist")
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
