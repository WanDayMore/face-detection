"""Typer CLI for serving the local Web UI, running Colab/local workers, and executing V1–V3 DFL/VFX stages."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from face_pipeline.cloud.s3_sync import S3WorkspaceSyncer
from face_pipeline.cloud.spot_watchdog import SpotAndBudgetWatchdog
from face_pipeline.cloud.tailscale_agent import TailscaleAgent, detect_tailscale_ipv4
from face_pipeline.config import (
    FacesetExportConfig,
    Stage1Config,
    Stage2Config,
    resolve_default_workspace,
)
from face_pipeline.dense.dataset_builder import (
    extract_dense_source_faceset,
    extract_dense_target_faceset,
)
from face_pipeline.dfl.presets import build_dfl_training_config
from face_pipeline.dfl.runner import DFLTrainerRunner
from face_pipeline.models.registry import (
    DFL_PRETRAINED_SPECS,
    MODEL_SPECS,
    ModelRegistry,
)
from face_pipeline.stage1.detector import InsightFaceDetector
from face_pipeline.stage1.pipeline import Stage1Runner, render_annotated_qa_video
from face_pipeline.stage2.faceset_exporter import AlignedFacesetExporter
from face_pipeline.stage2.pipeline import Stage2Runner
from face_pipeline.storage import (
    JobTarget,
    TrackSwapAssignment,
    TrainingPresetName,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from face_pipeline.worker import AWSBatchWorker, PipelineWorker

app = typer.Typer(
    name="face-pipeline",
    help="Hybrid Face Detection, Re-ID Tracking & Cinema Neural Face-Swapping Platform",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Inspect and download shared ONNX & MediaPipe model weights.")
app.add_typer(models_app, name="models")
console = Console()


def _normalize_device(device: str) -> Literal["auto", "cpu", "cuda"]:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        return "cuda"
    return "auto"


def _parse_trim_window(start_sec: float | None, end_sec: float | None) -> TrimWindow | None:
    if start_sec is None and end_sec is None:
        return None
    if end_sec is None:
        raise typer.BadParameter("--end-sec must be specified whenever --start-sec is set.")
    return TrimWindow(start_sec=start_sec or 0.0, end_sec=end_sec)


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
        typer.Option("--workspace", "-w", help="Shared Drive/local or NVMe scratch workspace path."),
    ] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Worker backend: local or aws (batch-chaining S3+NVMe)."),
    ] = "local",
    target: Annotated[
        str,
        typer.Option("--target", help="Queue target: aws, local, or any (legacy 'colab' aliases to 'aws')."),
    ] = "aws",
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
    s3_bucket: Annotated[str, typer.Option("--s3-bucket", help="S3 bucket for --backend aws.")] = "",
    s3_prefix: Annotated[str, typer.Option("--s3-prefix", help="S3 prefix for --backend aws.")] = "face-pipeline",
    region: Annotated[str, typer.Option("--region", help="AWS region for --backend aws.")] = "ap-northeast-2",
    session_id: Annotated[str, typer.Option("--session-id", help="Ephemeral AWS session ID.")] = "",
    tailscale_port: Annotated[int, typer.Option("--tailscale-port")] = 8765,
    auto_terminate: Annotated[
        bool,
        typer.Option("--auto-terminate/--no-auto-terminate", help="Self-terminate EC2 when AWS queue drains."),
    ] = True,
) -> None:
    """Start a headless polling worker (Local CPU or Ephemeral AWS EC2 S3+NVMe batch-chainer)."""
    ws_path = (workspace or resolve_default_workspace()).expanduser().resolve()
    try:
        resolved_target = JobTarget(target.strip().lower())
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid --target {target!r}; choose aws, local, or any.") from exc

    if backend.strip().lower() == "aws":
        bucket = s3_bucket.strip() or os.environ.get("FACE_PIPELINE_S3_BUCKET", "").strip()
        if not bucket:
            raise typer.BadParameter("--s3-bucket (or FACE_PIPELINE_S3_BUCKET) is required for --backend aws.")
        sid = session_id.strip() or os.environ.get("FACE_PIPELINE_AWS_SESSION_ID", "").strip() or uuid.uuid4().hex[:8]
        hourly_usd = float(os.environ.get("FACE_PIPELINE_HOURLY_USD", "0.57"))
        php_per_usd = float(os.environ.get("FACE_PIPELINE_PHP_PER_USD", "58.0"))
        max_budget_php = float(os.environ.get("FACE_PIPELINE_MAX_BUDGET_PHP", "200.0"))
        idle_sec = float(os.environ.get("FACE_PIPELINE_IDLE_TERMINATE_SEC", "120"))
        alarm_name = os.environ.get("FACE_PIPELINE_ALARM_NAME", "").strip() or None

        syncer = S3WorkspaceSyncer(bucket=bucket, prefix=s3_prefix, region=region)
        watchdog = SpotAndBudgetWatchdog(
            hourly_usd=hourly_usd,
            php_per_usd=php_per_usd,
            max_budget_php=max_budget_php,
            idle_terminate_sec=idle_sec,
            region=region,
            alarm_name=alarm_name,
            enable_os_shutdown=auto_terminate,
        )
        agent: TailscaleAgent | None = None
        ts_ip = detect_tailscale_ipv4()
        if ts_ip:
            agent = TailscaleAgent(
                bind_host=ts_ip,
                port=tailscale_port,
                session_id=sid,
                hourly_usd=hourly_usd,
                php_per_usd=php_per_usd,
                max_budget_php=max_budget_php,
                on_cancel=lambda: watchdog.trigger_shutdown("user_cancel"),
                on_terminate=lambda: watchdog.trigger_shutdown("user_cancel", "Immediate terminate"),
            )
            agent.start()

        aws_worker = AWSBatchWorker(
            ws_path,
            s3_syncer=syncer,
            session_id=sid,
            worker_id=worker_id,
            target=resolved_target,
            device=_normalize_device(device),
            poll_interval_sec=poll_interval,
            watchdog=watchdog,
            tailscale_agent=agent,
            auto_terminate_on_drain=auto_terminate,
        )
        watchdog.on_checkpoint = lambda r: aws_worker.flush_checkpoint_for_shutdown(r)
        import signal

        def _on_term_signal(_signum: int, _frame: object) -> None:
            watchdog.trigger_shutdown("spot_interruption", "SIGTERM received by worker")

        try:
            signal.signal(signal.SIGTERM, _on_term_signal)
        except (ValueError, OSError):
            pass
        watchdog.start()
        try:
            ran_jobs = aws_worker.run_batch(once=once)
            console.print(f"[green]AWS batch session {sid} completed {len(ran_jobs)} job(s).[/green]")
        finally:
            watchdog.stop()
            if agent is not None:
                agent.stop()
        return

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


@app.command("extract-dense")
def cli_extract_dense(
    project_id: Annotated[str, typer.Argument()],
    source_dataset_id: Annotated[
        str | None, typer.Option("--source-dataset-id", help="Source photo/clip dataset ID to align.")
    ] = None,
    track_id: Annotated[
        int | None, typer.Option("--track-id", help="Target Track ID from Stage 1 to extract.")
    ] = None,
    resolution: Annotated[int, typer.Option("--resolution", help="192, 256, or 384")] = 256,
    start_sec: Annotated[float | None, typer.Option("--start-sec", help="Optional trim start (<= 300s window).")] = None,
    end_sec: Annotated[float | None, typer.Option("--end-sec", help="Optional trim end (<= 300s window).")] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Extract V2 478-pt dense rigid-skull facesets, BiSeNet*XSeg masks, and 3x eye/mouth priority maps."""
    if not source_dataset_id and track_id is None:
        raise typer.BadParameter("Provide --source-dataset-id and/or --track-id.")
    res_lit: Literal[192, 256, 384] = 384 if resolution == 384 else (192 if resolution == 192 else 256)
    dev = _normalize_device(device)
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    trim = _parse_trim_window(start_sec, end_sec)

    if source_dataset_id:
        det = InsightFaceDetector(model_registry=ModelRegistry(ws.models_dir), device=dev)
        det.load()
        src_out = extract_dense_source_faceset(
            ws, project_id, source_dataset_id, det, resolution=res_lit, device=dev
        )
        console.print(f"[green]Dense source faceset ready:[/green] {src_out}")

    if track_id is not None:
        dst_out = extract_dense_target_faceset(
            ws, project_id, track_id, trim_window=trim, resolution=res_lit, device=dev
        )
        console.print(f"[green]Dense target faceset ready:[/green] {dst_out}")


@app.command("train")
def cli_train_dfl(
    project_id: Annotated[str, typer.Argument()],
    source_dataset_id: Annotated[str, typer.Option("--source-dataset-id")],
    track_id: Annotated[int, typer.Option("--track-id")] = 1,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Existing run ID to resume/extend, or new ID.")] = None,
    preset: Annotated[
        str, typer.Option("--preset", help="dfl_wf_224_fast, dfl_wf_256_rtm, or dfl_wf_320_cinema")
    ] = "dfl_wf_256_rtm",
    pretrained_model: Annotated[
        str | None,
        typer.Option("--pretrained-model", help="Pretrained WF catalog key or custom folder name under models_cache/dfl_pretrained/."),
    ] = None,
    steps: Annotated[int | None, typer.Option("--steps", help="Override total training steps.")] = None,
    extend_steps: Annotated[int, typer.Option("--extend-steps", help="Additional steps for Extend/Retrain batch.")] = 0,
    force_stage: Annotated[str, typer.Option("--force-stage", help="auto, A, B, or C")] = "auto",
    batch_size: Annotated[int | None, typer.Option("--batch-size", help="Override SAEHD batch size.")] = None,
    true_face_power: Annotated[float | None, typer.Option("--true-face-power", help="True Face power [0.0..0.5].")] = None,
    gan_power: Annotated[float | None, typer.Option("--gan-power", help="GAN detail power [0.0..1.0].")] = None,
    start_sec: Annotated[float | None, typer.Option("--start-sec")] = None,
    end_sec: Annotated[float | None, typer.Option("--end-sec")] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Train or Extend/Retrain a Real DeepFaceLab (DFL) Whole-Face SAEHD model and export `.dfm` ONNX."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    trim = _parse_trim_window(start_sec, end_sec)
    preset_lit: TrainingPresetName = (
        preset
        if preset in ("dfl_wf_224_fast", "dfl_wf_256_rtm", "dfl_wf_320_cinema")
        else "dfl_wf_256_rtm"  # type: ignore[assignment]
    )
    stage_lit: Literal["auto", "A", "B", "C"] = (
        force_stage if force_stage in ("auto", "A", "B", "C") else "auto"  # type: ignore[assignment]
    )
    overrides: dict[str, object] = {
        "extend_steps": extend_steps,
        "force_stage": stage_lit,
    }
    if pretrained_model:
        overrides["pretrained_model"] = pretrained_model
    if steps is not None:
        overrides["total_steps"] = steps
    if batch_size is not None:
        overrides["batch_size"] = batch_size
    if true_face_power is not None:
        overrides["true_face_power"] = true_face_power
    if gan_power is not None:
        overrides["gan_power"] = gan_power

    cfg = build_dfl_training_config(preset_lit, **overrides)
    effective_run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
    runner = DFLTrainerRunner(ws, device=_normalize_device(device))
    meta = runner.train(
        project_id,
        effective_run_id,
        source_dataset_id=source_dataset_id,
        track_id=track_id,
        config=cfg,
        trim_window=trim,
    )
    console.print(
        f"[bold green]DFL SAEHD Training Complete[/bold green] — Run: [cyan]{meta.run_id}[/cyan], "
        f"Step: {meta.current_step}, Stage: {meta.current_stage}, DFM: {meta.dfm_rel_path or 'pending'}"
    )


@app.command("merge-preview")
def cli_merge_preview(
    project_id: Annotated[str, typer.Argument()],
    track_id: Annotated[int, typer.Option("--track-id")] = 1,
    model_path: Annotated[str | None, typer.Option("--model-path", help="Exported DeepFaceLive .dfm ONNX model path.")] = None,
    ref_set_id: Annotated[str | None, typer.Option("--ref-set-id", help="Fast Draft reference set ID.")] = None,
    blend_mode: Annotated[str, typer.Option("--blend-mode", help="laplacian, poisson, or feathered")] = "laplacian",
    color_mode: Annotated[str, typer.Option("--color-mode", help="lct, sot, lab, or none")] = "lct",
    relight: Annotated[float, typer.Option("--relight", help="Directional relight strength [0.0..1.0]")] = 0.65,
    grain: Annotated[float, typer.Option("--grain", help="Sensor grain match strength [0.0..1.0]")] = 0.35,
    jaw_inpaint: Annotated[bool, typer.Option("--jaw-inpaint/--no-jaw-inpaint", help="Enable LaMa jaw/neck silhouette inpainting.")] = True,
    samples: Annotated[int, typer.Option("--samples", help="Number of sample preview frames.")] = 6,
    start_sec: Annotated[float | None, typer.Option("--start-sec")] = None,
    end_sec: Annotated[float | None, typer.Option("--end-sec")] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Render side-by-side sample merge preview frames to tune Cinema VFX & LaMa jaw settings before full export."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    trim = _parse_trim_window(start_sec, end_sec)
    blend_lit: Literal["laplacian", "poisson", "feathered"] = (
        blend_mode if blend_mode in ("laplacian", "poisson", "feathered") else "laplacian"  # type: ignore[assignment]
    )
    color_lit: Literal["lct", "sot", "lab", "none"] = (
        color_mode if color_mode in ("lct", "sot", "lab", "none") else "lct"  # type: ignore[assignment]
    )
    vfx_cfg = VFXBlendConfig(
        blend_mode=blend_lit,
        color_transfer_mode=color_lit,
        directional_relight_strength=relight,
        grain_match_strength=grain,
        jaw_inpaint_enabled=jaw_inpaint,
    )
    if model_path:
        assigns = [
            TrackSwapAssignment(
                track_id=track_id,
                enabled=True,
                mode="trained_model",
                trained_backend="dfm",
                trained_model_path=model_path,
            )
        ]
    elif ref_set_id:
        assigns = [
            TrackSwapAssignment(
                track_id=track_id, enabled=True, mode="reference_set", ref_set_id=ref_set_id
            )
        ]
    else:
        raise typer.BadParameter("Provide either --model-path (DFL .dfm model) or --ref-set-id (Fast Draft).")

    runner = Stage2Runner(ws, device=_normalize_device(device))
    previews = runner.render_sample_merge_previews(
        project_id,
        assignments=assigns,
        vfx_config=vfx_cfg,
        trim_window=trim,
        num_samples=samples,
    )
    console.print(f"[bold green]Rendered {len(previews)} merge preview(s):[/bold green]")
    for item in previews:
        console.print(f"  Frame {item['frame_idx']} ({item['pts_sec']}s) -> {item['compare_rel_path']}")


@app.command("swap")
def cli_swap(
    project_id: Annotated[str, typer.Argument()],
    ref_set_id: Annotated[str | None, typer.Option("--ref-set-id")] = None,
    model_path: Annotated[str | None, typer.Option("--model-path", help="Exported DeepFaceLive .dfm ONNX model path.")] = None,
    track_id: Annotated[int, typer.Option("--track-id")] = 1,
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
    enhancer: Annotated[str, typer.Option("--enhancer", help="none, gfpgan, or codeformer")] = "none",
    jaw_inpaint: Annotated[bool, typer.Option("--jaw-inpaint/--no-jaw-inpaint")] = True,
    deflicker: Annotated[float, typer.Option("--deflicker", help="Optical-flow temporal deflicker [0.0..0.85].")] = 0.35,
    start_sec: Annotated[float | None, typer.Option("--start-sec")] = None,
    end_sec: Annotated[float | None, typer.Option("--end-sec")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Run Stage 2 face swapping (Real DFL .dfm via --model-path or Fast Draft via --ref-set-id)."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    trim = _parse_trim_window(start_sec, end_sec)
    enh_lit: Literal["none", "gfpgan", "codeformer"] = (
        enhancer if enhancer in ("none", "gfpgan", "codeformer") else "none"  # type: ignore[assignment]
    )
    cfg = Stage2Config(enhancer_backend=enh_lit)
    vfx_cfg = VFXBlendConfig(
        jaw_inpaint_enabled=jaw_inpaint,
        temporal_deflicker_strength=deflicker,
    )
    if model_path:
        assigns = [
            TrackSwapAssignment(
                track_id=track_id,
                enabled=True,
                mode="trained_model",
                trained_backend="dfm",
                trained_model_path=model_path,
            )
        ]
    elif ref_set_id:
        assigns = [
            TrackSwapAssignment(track_id=track_id, enabled=True, mode="reference_set", ref_set_id=ref_set_id)
        ]
    else:
        raise typer.BadParameter("Provide either --model-path or --ref-set-id.")
    runner = Stage2Runner(ws, device=_normalize_device(device))
    out = runner.run(project_id, assignments=assigns, config=cfg, vfx_config=vfx_cfg, trim_window=trim)
    console.print(f"[bold green]Stage 2 Swap Complete:[/bold green] {out}")


@models_app.command("status")
def models_status(
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
) -> None:
    """Show cached ONNX, MediaPipe & Pretrained DFL Whole-Face models in `<workspace>/models_cache/`."""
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

    dfl_table = Table(title=f"Pretrained DFL Whole-Face Models ({reg.dfl_pretrained_dir})")
    dfl_table.add_column("Key", style="cyan")
    dfl_table.add_column("Archi / Res")
    dfl_table.add_column("Source")
    dfl_table.add_column("Installed")
    dfl_table.add_column("Approx MB")
    for item in reg.list_dfl_pretrained():
        dfl_table.add_row(
            item["key"],
            f"{item['archi']} {item['resolution']}px" if item["resolution"] else "custom",
            item["source"],
            "[green]YES[/green]" if item["installed"] else "[yellow]NO[/yellow]",
            str(item["size_mb_approx"]),
        )
    console.print(dfl_table)


@models_app.command("download")
def models_download(
    key: Annotated[
        str,
        typer.Argument(
            help="Model key (face_landmarker, bisenet_resnet_34, lama_inpaint, inswapper_128, gfpgan_1.4, codeformer, face_occluder, or all)."
        ),
    ],
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
) -> None:
    """Download ONNX/MediaPipe model weights into the shared workspace cache."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    reg = ModelRegistry(ws.models_dir)
    if key != "all" and key not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS.keys()))
        raise typer.BadParameter(f"Unknown model key '{key}'. Valid keys: {valid}, all")
    keys = list(MODEL_SPECS.keys()) if key == "all" else [key]
    for k in keys:
        console.print(f"[cyan]Downloading {k}...[/cyan]")
        path = reg.ensure_model(k, auto_download=True)
        console.print(f"[green]Cached {k} -> {path}[/green]")


@models_app.command("download-dfl")
def models_download_dfl(
    key: Annotated[
        str,
        typer.Argument(
            help="Pretrained DFL Whole-Face key (dfl_wf_224_fast, dfl_wf_256_rtm, dfl_wf_320_cinema, or all)."
        ),
    ],
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w")] = None,
) -> None:
    """Download and extract Pretrained DeepFaceLab Whole-Face base model weights into models_cache/dfl_pretrained/."""
    ws = WorkspaceManager(workspace or resolve_default_workspace())
    reg = ModelRegistry(ws.models_dir)
    if key != "all" and key not in DFL_PRETRAINED_SPECS:
        valid = ", ".join(sorted(DFL_PRETRAINED_SPECS.keys()))
        raise typer.BadParameter(f"Unknown DFL pretrained key '{key}'. Valid keys: {valid}, all")
    keys = list(DFL_PRETRAINED_SPECS.keys()) if key == "all" else [key]
    for k in keys:
        console.print(f"[cyan]Downloading Pretrained DFL Whole-Face model '{k}'...[/cyan]")
        path = reg.ensure_dfl_pretrained(k, auto_download=True)
        console.print(f"[green]Cached DFL base '{k}' -> {path}[/green]")


if __name__ == "__main__":
    app()
