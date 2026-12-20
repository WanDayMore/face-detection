"""Phase 4.3 & 10.3 tests: Colab Pro notebook schema, V2 PyTorch/MediaPipe/BiSeNet checks & heartbeat."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from face_pipeline.cli import app as cli_app
from server.app import create_app

NOTEBOOK_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "colab_worker.ipynb"


def test_colab_notebook_nbformat_ast_and_cli_flags():
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook at {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    # Valid nbformat 4 structure with 4 executable code cells
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4

    # Every code cell must parse cleanly as valid Python AST
    all_sources = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"colab_worker_cell_{idx + 1}.py")
        all_sources.append(src)

    combined = "\n".join(all_sources)
    assert "drive.mount" in combined
    assert "face_pipeline[colab]" in combined or "[colab]" in combined
    assert "float4_e2m1fn" in combined
    assert "onnxruntime-gpu" in combined
    # Phase 10.3 V2 capability assertions: CUDA PyTorch, MediaPipe, BiSeNet & FaceLandmarker pre-warm
    assert "torch.cuda.is_available()" in combined
    assert "mediapipe" in combined
    assert "face_landmarker" in combined
    assert "bisenet_resnet_34" in combined
    for flag in ("--workspace", "--target", "--device", "--worker-id", "--poll-interval"):
        assert flag in combined

    # Ensure pyproject.toml allows NumPy 2.x alongside ml_dtypes>=0.5.4 (float4_e2m1fn) and mediapipe
    pyproject_text = (NOTEBOOK_PATH.parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert "numpy>=1.26,<3.0" in pyproject_text
    assert "ml_dtypes>=0.5.4" in pyproject_text
    assert "mediapipe" in pyproject_text

    # Confirm CLI `worker --help` actually accepts every flag referenced by the notebook
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["worker", "--help"])
    assert help_res.exit_code == 0
    for flag in ("--workspace", "--target", "--device", "--worker-id", "--poll-interval", "--once"):
        assert flag in help_res.stdout


def test_colab_worker_command_smoke_and_fastapi_online_integration(tmp_path: Path):
    ws_dir = tmp_path / "drive_workspace"
    runner = CliRunner()

    # Dry-run exact notebook worker command locally with --once --device cpu
    res = runner.invoke(
        cli_app,
        [
            "worker",
            "--workspace",
            str(ws_dir),
            "--target",
            "colab",
            "--device",
            "cpu",
            "--worker-id",
            "colab-pro-gpu",
            "--poll-interval",
            "5",
            "--once",
        ],
    )
    assert res.exit_code == 0
    assert "No matching pending jobs" in res.stdout

    # FastAPI /api/workspace/workers & /api/workspace recognize the Colab heartbeat as online
    app = create_app(workspace_root=ws_dir)
    client = TestClient(app)
    r_ws = client.get("/api/workspace")
    assert r_ws.status_code == 200
    assert r_ws.json()["colab_online"] is True

    r_workers = client.get("/api/workspace/workers")
    assert r_workers.status_code == 200
    payload = r_workers.json()
    assert payload["colab_online"] is True
    assert any(
        w["worker_id"] == "colab-pro-gpu" and w["target"] == "colab" and w["online"] is True
        for w in payload["workers"]
    )
