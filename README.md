# Hybrid Face Detection, Re-ID Tracking & Modular Face-Swapping Platform

A two-stage computer vision platform that detects and persistently tracks human faces across videos of **any length** (optimized for 1–2 primary subjects), provides a **Desktop-style Local QA Review & Timeline Studio** (FastAPI + React/Vite) to verify and repair tracks non-destructively, and feeds verified tracks into **Stage 2A (Multi-Reference Face Swapping)** or **Stage 2B (Pluggable Custom-Trained Models)**.

Designed for **hybrid compute**: run the lightweight Studio UI and quick smoke tests on your **local Windows PC (CPU-only ONNX Runtime)** while offloading long videos and heavy GPU swapping/training to **Google Colab Pro + Google Drive**.

---

## Key Capabilities

- **Stage 1 — Swap-Grade Detection & Re-ID Tracking**
  - Streaming **O(1)-RAM** video decoding/encoding via PyAV (bundled FFmpeg, VFR-safe, lossless original audio preservation).
  - Per-frame `SCRFD-10G` detection + 5-point landmarks (`InsightFace buffalo_l`) with selective `ArcFace (w600k_r50)` Re-ID embedding galleries and scene-cut detection to preserve Track IDs across camera cuts, occlusions, and re-entries.
  - Auto-ranks top 1–2 `primary` faces while separating brief background `minor` tracks.
  - Resumable chunked checkpointing (`chunk_XXXX.jsonl` + `checkpoint.json`) so Colab disconnects never lose work.
- **Human-in-the-Loop QA Review Studio (`http://localhost:8000`)**
  - HTTP `206` Byte-Range video playback synced to an HTML5 Canvas overlay drawing bounding boxes, confidence scores, custom labels, and 5-pt landmarks — reflecting edits instantaneously.
  - Zoomable multi-track presence timeline with clickable warning markers (low confidence, scene cuts, overlaps) and optional rendered Annotated QA MP4 + Side-by-Side comparison.
  - Non-destructive track repair: **Rename**, **Ignore/Restore**, **Merge**, **Split at Playhead**, **Reassign `[start, end]` Range**, and **Undo/Redo**.
- **Stage 2A & Stage 2B — Modular Face Swapping & Faceset Export**
  - **Stage 2A**: Multi-reference photo quality scoring, outlier rejection, L2 centroid embedding fusion, `inswapper_128.onnx` swapping, optional `GFPGAN v1.4` / `CodeFormer` enhancement, occlusion masking, and LAB color matching.
  - **Stage 2B**: Aligned faceset exporter (`256×256` / `512×512` PNG crops + `landmarks.json` + masks) and abstract `BaseFaceSwapper` plugin registry for `.onnx` / `.dfm` / PyTorch checkpoints.

---

## Local Quickstart (Windows — CPU Only)

> Requires **Python 3.10+** and **Node.js 18+**. No manual FFmpeg installation or NVIDIA driver upgrade is needed locally.

```powershell
# 1. Create Python 3.10 virtual environment & install local CPU dependencies
py -3.10 -m venv .venv
.\.venv\Scripts\pip.exe install --prefer-binary -e ".[local,dev]"

# 2. Build the React QA Review Studio
cd web
npm install
npm run build
cd ..

# 3. Launch the Local Control Plane & Studio UI (defaults to ./workspace_data)
.\.venv\Scripts\face-pipeline.exe serve --workspace "G:\My Drive\face-pipeline"
```

Open **http://127.0.0.1:8000** in your browser. You can also switch between a local folder and a **Google Drive for Desktop** folder anytime from the header bar.

---

## Google Colab Pro + Google Drive GPU Worker

1. Sync this repository to Google Drive (e.g. `G:\My Drive\face-detection`) or push to GitHub.
2. In your local Studio UI, point your workspace to a Google Drive for Desktop folder (e.g. `G:\My Drive\face-pipeline`).
3. Open [notebooks/colab_worker.ipynb](notebooks/colab_worker.ipynb) in **Google Colab Pro** (`Runtime -> Change runtime type -> T4 / L4 / A100 GPU`).
4. Run Cells 1–4. Within seconds, your local Studio header switches to **Colab Online (GPU)** and automatically processes any Stage 1, QA Render, Stage 2 Swap, or Faceset Export jobs you queue.
5. Cached ONNX weights live in `<workspace>/models_cache/` on Drive, so subsequent Colab sessions skip re-downloading models.

---

## CLI Reference

```powershell
# Launch Web Studio + FastAPI control plane
face-pipeline serve --workspace <path> --port 8000

# Run a headless polling worker (Colab GPU or Local CPU)
face-pipeline worker --workspace <path> --target colab --device cuda

# Inspect or pre-download shared ONNX weights
face-pipeline models status --workspace <path>
face-pipeline models download inswapper_128 --workspace <path>

# Direct CLI pipeline commands
face-pipeline track input.mp4 --workspace <path> --device cpu
face-pipeline render-qa <project_id> --workspace <path>
face-pipeline export-faceset <project_id> --size 256 --workspace <path>
face-pipeline swap <project_id> --track-id 1 --ref-set-id <ref_id> --workspace <path>
```

---

## Running Tests & Linting

```powershell
# Python unit, API, notebook, and end-to-end tests
.\.venv\Scripts\pytest.exe -v tests/
.\.venv\Scripts\ruff.exe check face_pipeline server tests

# Frontend Vitest unit tests & TypeScript build
cd web
npm test
npm run build
```

---

## Documentation & Responsible Use

- [Product Requirements (PRD)](docs/PRD.MD)
- [Technical Architecture](docs/Architecture.MD)
- [SDLC Progress Tracker](docs/Progress.MD)

> **Licensing & Consent**: InsightFace pretrained weights (`buffalo_l`, `inswapper_128`) are for personal, creative, and research (non-commercial) use. Always obtain informed consent from depicted individuals before processing or modifying footage.
