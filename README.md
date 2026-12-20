# Hybrid Face Detection, Re-ID Tracking & V2 Cinema Neural Face-Swapping Platform

A modular computer vision platform combining **Stage 1 arbitrary-length face detection & Re-ID tracking**, a **Desktop-style Local QA Review & Neural Training Studio** (FastAPI + React/Vite), and a **V2 Cinema-Grade Per-Subject Neural Face Swapping & VFX Relighting Engine** (`LIAE-UD` PyTorch Autoencoder + 478-pt MediaPipe Geometry + BiSeNet Semantic Parsing + Directional Relighting + 5-Level Laplacian Pyramid Compositor), with V1 `inswapper_128` retained as a Fast Draft mode.

Designed for **hybrid compute**: run the lightweight Studio UI and quick CPU checks on your **local Windows PC (CPU-only)** while offloading heavy GPU tracking, multi-hour per-subject LIAE-UD training/retraining, and final cinema renders to **Google Colab Pro + Google Drive**.

---

## Key Capabilities

- **Stage 1 — Swap-Grade Detection & Re-ID Tracking**
  - Streaming **O(1)-RAM** video decoding/encoding via PyAV (bundled FFmpeg, VFR-safe, lossless original audio preservation).
  - Per-frame `SCRFD-10G` detection + 5-point landmarks (`InsightFace buffalo_l`) with selective `ArcFace (w600k_r50)` Re-ID embedding galleries and scene-cut detection to preserve Track IDs across camera cuts, occlusions, and re-entries.
  - Non-destructive track repair in the browser: **Rename**, **Ignore/Restore**, **Merge**, **Split at Playhead**, **Reassign `[start, end]` Range**, and **Undo/Redo**.
- **V2 Cinema Neural Training Studio (≤ 5-Minute Cap / Trim Window)**
  - **Source Identity Diversity Audit**: Upload 20–50+ varied photos + optional 15–60s clip; live **Yaw**, **Pitch**, **Expression**, and **Lighting** coverage meters highlight missing angles before spending GPU hours.
  - **478-Point Rigid-Skull Geometry & BiSeNet Parsing**: MediaPipe `FaceLandmarker` (478 3D landmarks + 52 ARKit blendshapes) eliminates jaw wobble, weights Eyes/Brows/Lips **3×** in training loss, and combines BiSeNet 19-class hair/glasses exclusion with XSeg occlusion.
  - **Native PyTorch LIAE-UD 3-Stage Trainer**: Presets `Quick 192`, `Standard 256`, and `Cinema 384` run automatic **Stage A → Stage B → Stage C** training with synthetic directional relighting, VGG19 + PatchGAN, EMA weights, live SVG loss chart, 4-column preview grid step scrubber, and unlimited resumable **Extend / Retrain batches**.
- **Cinema VFX Relighting & Interactive Sample-Frame Merge Tuner**
  - Spatial **Directional Relighting** (edge-preserving shadow & key-light transfer), **3D LCT / SOT** color transfer, **Camera Sensor Grain Matching**, **5-Level Multi-Band Laplacian Pyramid** & **Poisson Seamless Blending**, and **Temporal Mask Smoothing**.
  - Tune sliders interactively on 6 side-by-side before/after sample frames before committing to the full chunked MP4 render (with synchronized original or trimmed audio).
  - V1 `inswapper_128` multi-reference swapping remains available under **Fast Draft** mode (inheriting the upgraded VFX compositor).

---

## Local Quickstart (Windows — CPU Only)

> Requires **Python 3.10+** and **Node.js 18+**. No manual FFmpeg installation or NVIDIA driver upgrade is needed locally.

```powershell
# 1. Create Python 3.10 virtual environment & install local CPU dependencies
py -3.10 -m venv .venv
.\.venv\Scripts\pip.exe install --prefer-binary -e ".[local,dev]"

# 2. Build the React V2 Neural & QA Review Studio
cd web
npm install
npm run build
cd ..

# 3. Launch the Local Control Plane & Studio UI (defaults to ./workspace_data)
.\.venv\Scripts\face-pipeline.exe serve --workspace "G:\My Drive\face-pipeline"
```

Open **http://127.0.0.1:8000** in your browser. Switch between a local folder and a **Google Drive for Desktop** folder anytime from the header bar.

---

## Google Colab Pro + Google Drive GPU Worker

1. Sync this repository to Google Drive (e.g. `G:\My Drive\face-detection`) or push to GitHub.
2. In your local Studio UI, point your workspace to a Google Drive for Desktop folder (e.g. `G:\My Drive\face-pipeline`).
3. Open [notebooks/colab_worker.ipynb](notebooks/colab_worker.ipynb) in **Google Colab Pro** (`Runtime -> Change runtime type -> T4 / L4 / A100 GPU`).
4. Run Cells 1–4. Cell 2 installs `face_pipeline[colab]` and verifies CUDA PyTorch, MediaPipe, `ml_dtypes.float4_e2m1fn`, and `onnxruntime-gpu`; Cell 3 caches `face_landmarker`, `bisenet_resnet_34`, `face_occluder`, and `inswapper_128` in Drive `models_cache/`; Cell 4 starts the resumable polling worker.
5. Your local Studio header switches to **Colab Online (GPU)** and executes Stage 1 tracking, V2 dense extraction, multi-hour LIAE-UD training / Extend batches, VFX merge previews, and final renders automatically.

---

## CLI Reference

```powershell
# Launch Web Studio + FastAPI control plane
face-pipeline serve --workspace <path> --port 8000

# Run a headless polling worker (Colab GPU or Local CPU)
face-pipeline worker --workspace <path> --target colab --device cuda

# Inspect or pre-download shared model weights
face-pipeline models status --workspace <path>
face-pipeline models download all --workspace <path>

# Stage 1 & QA commands
face-pipeline track input.mp4 --workspace <path> --device cpu
face-pipeline render-qa <project_id> --workspace <path>

# V2 Neural Training, Merge Preview & Cinema Render commands
face-pipeline extract-dense <project_id> --source-dataset-id <src_id> --track-id 1 --resolution 256 --workspace <path>
face-pipeline train <project_id> --source-dataset-id <src_id> --track-id 1 --preset standard_256 --workspace <path>
face-pipeline merge-preview <project_id> --track-id 1 --model-path training_runs/<run_id>/inference.pt --workspace <path>
face-pipeline swap <project_id> --track-id 1 --model-path training_runs/<run_id>/inference.pt --workspace <path>
```

---

## Running Tests & Linting

```powershell
# Full Python unit, API, notebook, and V1/V2 end-to-end regression suite
.\.venv\Scripts\pytest.exe -v tests/
.\.venv\Scripts\ruff.exe check face_pipeline server tests

# Frontend Vitest unit tests, TypeScript check & production Vite build
cd web
npm test
npm run build
```

---

## Documentation & Responsible Use

- [Product Requirements (PRD)](docs/PRD.MD)
- [Technical Architecture](docs/Architecture.MD)
- [SDLC Progress Tracker](docs/Progress.MD)

> **Licensing & Consent**: Pretrained weights (`buffalo_l`, `inswapper_128`, `bisenet_resnet_34`, `face_landmarker`) are intended for personal, creative, and research (non-commercial) use. Always obtain informed consent from depicted individuals before processing or modifying footage.
