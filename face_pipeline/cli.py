"""Typer CLI for serving the local Web UI, running Colab/local workers, and executing stages directly."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from face_pipeline.config import (
    FacesetExportConfig,
    Stage1Config,
    Stage2Config,
    resolve_default_workspace,
)
from face_pipeline.models.registry import MODEL_SPECS, ModelRegistry
from face_pipeline.stage1.pipeline import Stage1Runner, render_annotated_qa_video
from face_pipeline.stage2.faceset_exporter import AlignedFacesetExporter
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.storage import JobTarget, TrackSwapAssignment, WorkspaceManager
from face_pipeline.video import probe_video
from face_pipeline.worker import PipelineWorker

app = typer.Typer(
    name="face-pipeline",
    help="Hybrid Face Detection, Re-ID Tracking & Modular Face-Swapping Platform",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Inspect and download shared ONNX model weights.")
app.add_typer(models_app, name="models")
console = Console()


def _normalize_device(device: str) -> Literal["auto", "cpu", "cuda"]:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        return "cuda"
    return "auto"


@app.command("serve")
def serve(
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace root directory (local or Google Drive)."),
    ] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8000,
    reload: Annotated[bool, typer.Option("--reload")] = False,
) -> None:
    """Launch the local FastAPI control plane and React QA Review Studio."""
    import uvicorn

    ws_path = (workspace or resolve_default_workspace()).expanduser().resolve()
    os.environ["FACE_PIPELINE_WORKSPACE"] = str(ws_path)
    console.print(
        f"[bold green]Starting Face Pipeline Studio[/bold green] at http://{host}:{port} (workspace: {ws_path})"
    )
    uvicorn.run("server.app:app", host=host, port=port, reload=reload)


@app.command("worker")
def run_worker(
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Shared Drive/local workspace path."),
    ] = None,
    target: Annotated[
        JobTarget,
        typer.Option("--target", help="Queue target: colab, local, or any."),
    ] = JobTarget.COLAB,
    device: Annotated[
        str,
        typer.Option("--device", help="Execution device: auto, cpu, or cuda."),
    ] = "auto",
    worker_id: Annotated[str | None, typer.Option("--worker-id")] = None,
    poll_interval: Annotated[float, typer.Option("--poll-interval")] = 5.0,
    once: Annotated[
        bool,
        typer.Option("--once", help="Process at most one pending job and exit."),
    ] = False,
) -> None:
    """Start a headless polling worker (used in Google Colab Pro or locally)."""
    ws_path = (workspace or resolve_default_workspace()).expanduser().resolve()
    w = PipelineWorker(
        ws_path,
        worker_id=worker_id,
        target=target,
        device=_normalize_device(device),
        poll_interval_sec=poll_interval,
    )
    if once:
        res = w.run_once()
        if res is None:
            console.print("[dim]No matching pending jobs found.[/dim]")
        else:
            console.print(f"[green]Finished job {res.job_id}: {res.status.value} — {res.message}[/green]")
    else:
        w.run_forever()


@app.command("track")
def track_video(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Input video file path.")],
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    project_name: Annotated[str | None, typer.Option("--name")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    chunk_frames: Annotated[int, typer.Option("--chunk-frames")] = 4500,
    render_qa: Annotated[bool, typer.Option("--render-qa/--no-render-qa")] = True,
) -> None:
    """Ingest a video and run Stage 1 face detection + Re-ID tracking directly."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    meta = probe_video(video, relative_path=f"source/{video.name}")
    proj = ws.create_project(project_name or video.stem, meta)
    shutil.copy2(video, ws.source_dir(proj.project_id) / video.name)

    cfg = Stage1Config(chunk_frames=chunk_frames, render_annotated_qa=render_qa)
    runner = Stage1Runner(ws, device=_normalize_device(device))
    idx = runner.run(proj.project_id, config=cfg)
    console.print(
        f"[bold green]Stage 1 Complete[/bold green] — Project: [cyan]{proj.project_id}[/cyan], "
        f"Tracks: {len(idx.tracks)}, Frames: {idx.total_frames}"
    )


@app.command("render-qa")
def cli_render_qa(
    project_id: Annotated[str, typer.Argument()],
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Re-render burned-in annotated QA MP4 reflecting current track_edits.json."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    out = render_annotated_qa_video(ws, project_id, device=_normalize_device(device))
    console.print(f"[green]Annotated QA MP4 written to {out}[/green]")


@app.command("export-faceset")
def cli_export_faceset(
    project_id: Annotated[str, typer.Argument()],
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    image_size: Annotated[int, typer.Option("--size", help="256 or 512")] = 256,
    sample_every_n: Annotated[int, typer.Option("--sample-every")] = 3,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Export Stage 2B aligned faceset crops + landmarks + masks per Track ID."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    size_lit: Literal[256, 512] = 512 if image_size == 512 else 256
    cfg = FacesetExportConfig(image_size=size_lit, sample_every_n=sample_every_n)
    exporter = AlignedFacesetExporter(ws, device=_normalize_device(device))
    summary = exporter.run(project_id, config=cfg)
    console.print(f"[green]Exported facesets:[/green] {summary}")


@app.command("swap")
def cli_swap(
    project_id: Annotated[str, typer.Argument()],
    ref_set_id: Annotated[str, typer.Option("--ref-set-id")],
    track_id: Annotated[int, typer.Option("--track-id")] = 1,
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    enhancer: Annotated[str, typer.Option("--enhancer", help="none, gfpgan, or codeformer")] = "none",
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Run Stage 2A face swapping for a Track ID mapped to a reference photo set."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    enh_lit: Literal["none", "gfpgan", "codeformer"] = (
        enhancer if enhancer in ("none", "gfpgan", "codeformer") else "none"  # type: ignore[assignment]
    )
    cfg = Stage2Config(enhancer_backend=enh_lit)
    assigns = [TrackSwapAssignment(track_id=track_id, enabled=True, mode="reference_set", ref_set_id=ref_set_id)]
    runner = Stage2Runner(ws, device=_normalize_device(device))
    out = runner.run(project_id, assignments=assigns, config=cfg)
    console.print(f"[bold green]Stage 2 Swap Complete:[/bold green] {out}")


@models_app.command("status")
def models_status(
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
) -> None:
    """Show cached ONNX model availability in `<workspace>/models_cache/`."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    reg = ModelRegistry(ws.models_dir)
    table = Table(title=f"Model Cache ({ws.models_dir})")
    table.add_column("Key", style="cyan")
    table.add_column("Stage")
    table.add_column("Installed")
    table.add_column("Approx MB")
    table.add_column("License")
    for item in reg.status():
        table.add_row(
            item["key"],
            item["stage"],
            "[green]YES[/green]" if item["installed"] else "[yellow]NO[/yellow]",
            str(item["size_mb_approx"]),
            item["license_note"],
        )
    console.print(table)


@models_app.command("download")
def models_download(
    key: Annotated[
        str,
        typer.Argument(help="Model key (inswapper_128, gfpgan_1.4, codeformer, face_occluder, or all)."),
    ],
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
) -> None:
    """Download ONNX model weights into the shared workspace cache."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    reg = ModelRegistry(ws.models_dir)
    keys = list(MODEL_SPECS.keys()) if key == "all" else [key]
    for k in keys:
        console.print(f"[cyan]Downloading {k}...[/cyan]")
        path = reg.ensure_model(k, auto_download=True)
        console.print(f"[green]Cached {k} -> {path}[/green]")
