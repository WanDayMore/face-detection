# Hybrid Face Detection, Re-ID Tracking & V3 Real DeepFaceLab (`.dfm`) Face-Swapping Platform

A modular computer vision platform combining **Stage 1 arbitrary-length face detection & Re-ID tracking**, a **Desktop-style Local QA Review & DFL Training Studio** (FastAPI + React/Vite), and a **V3 Real DeepFaceLab Whole-Face (`WF`) SAEHD + Cinema VFX Engine** (Pretrained Whole-Face `LIAE-UD`/`LIAE-UDT` + DeepFaceLive `.dfm` ONNX Export + `LaMa` Neural Jaw/Neck Shape Inpainting + Optical-Flow Temporal Deflicker & Skin-Tone Stabilizer), with V1 `inswapper_128` retained as a Fast Draft mode.

Designed for **hybrid compute**: run the lightweight Studio UI and quick CPU checks on your **local Windows PC (CPU-only ONNX Runtime — zero local PyTorch/TensorFlow required)** while offloading heavy GPU tracking, isolated Micromamba Real DeepFaceLab training/retraining, and final cinema renders to **Google Colab Pro + Google Drive**.

---

## Key Capabilities

- **Stage 1 — Swap-Grade Detection & Re-ID Tracking**
  - Streaming **O(1)-RAM** video decoding/encoding via PyAV (bundled FFmpeg, VFR-safe, lossless original audio preservation, automatic `h264_nvenc` → `libx264` fallback).
  - Per-frame `SCRFD-10G` detection + 5-point landmarks (`InsightFace buffalo_l`) with selective `ArcFace (w600k_r50)` Re-ID embedding galleries and scene-cut detection to preserve Track IDs across camera cuts, occlusions, and re-entries.
  - Non-destructive track repair in the browser: **Rename**, **Ignore/Restore**, **Merge**, **Split at Playhead**, **Reassign `[start, end]` Range**, and **Undo/Redo**.
- **V3 Real DeepFaceLab Whole-Face (`WF`) Training Studio (≤ 5-Minute Cap / Trim Window)**
  - **Multi-Video & Photo Source Diversity Audit**: Upload 20–50+ varied photos plus **multiple reference training videos** (incrementally appendable); live **Yaw**, **Pitch**, **Expression**, and **Lighting** coverage meters highlight missing angles before spending GPU hours.
  - **Pretrained Whole-Face Base Models + Custom Drive Drop-Ins**: Auto-cached Whole-Face SAEHD presets (`DFL WF 224 Fast`, `DFL WF 256 RTM`, `DFL WF 320 Cinema`) plus automatic discovery of custom user-dropped DFL model folders under `<workspace>/models_cache/dfl_pretrained/`.
  - **Isolated Colab Micromamba DFL Runtime**: Runs official `iperov/DeepFaceLab` (`tensorflow[and-cuda]==2.15.1` + `numpy<2.0`) inside `/content/micromamba/envs/dfl/` with zero dependency conflicts against the main `onnxruntime-gpu` + MediaPipe environment, streaming live SVG loss curves, 4-column preview scrubbers, unlimited **Extend / Retrain batches**, and atomic `.dfm` ONNX export.
- **V3 Face-Shape Editing, Cinema VFX & Optical-Flow Stabilization**
  - **`LaMa` Neural Jaw/Neck Silhouette Inpainting**: `DFMSwapperPlugin` returns dual `out_celeb_face_mask` and `out_face_mask` tensors; whenever the source chin/jaw is narrower or more pointed than the target, `LaMaInpainter` (`lama_fp32.onnx`) cleanly inpaints seamless neck/background over the exposed target jaw *before* multi-band blending.
  - **Cinema VFX Compositor**: BiSeNet 19-class hair/glasses exclusion × XSeg occlusion, spatial **Directional Relighting**, **3D LCT / SOT** color transfer, **Camera Sensor Grain Matching**, and **5-Level Multi-Band Laplacian Pyramid** / **Poisson Seamless Blending**.
  - **Optical-Flow Temporal Deflicker & Skin-Tone Color Stabilizer**: Dense `cv2.DISOpticalFlow` warping with occlusion/rapid-motion confidence gating (eliminating shimmer without eye-blink or speech ghosting), per-track EMA LAB color stabilization, and automatic scene-cut reset.
  - Interactive 6-frame **Merge Tuner** before final render, plus V1 `inswapper_128` under **Fast Draft** mode.

---

## Local Quickstart (Windows — CPU Only)

> Requires **Python 3.10+** and **Node.js 18+**. No manual FFmpeg installation, CUDA upgrade, PyTorch, or TensorFlow is needed locally.

```powershell
# 1. Create Python 3.10 virtual environment & install lean local CPU dependencies
py -3.10 -m venv .venv
.\.venv\Scripts\pip.exe install --prefer-binary -e ".[local,dev]"

# 2. Build the React V3 DFL & QA Review Studio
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
4. Run Cells 1–4:
   - **Cell 2** installs lean `face_pipeline[colab]` (ONNX-GPU + MediaPipe) in the main env **and** builds the isolated Micromamba `dfl` env (`python=3.10`, `tensorflow[and-cuda]==2.15.1`, `numpy<2.0`) + clones `iperov/DeepFaceLab` + verifies `tf.config.list_physical_devices('GPU')`.
   - **Cell 3** caches `face_landmarker`, `bisenet_resnet_34`, `face_occluder`, `lama_inpaint`, `inswapper_128`, and an optional Pretrained DFL Whole-Face base model (`dfl_wf_256_rtm`) once in Drive `models_cache/`.
   - **Cell 4** starts the resumable polling worker with `FACE_PIPELINE_DFL_PYTHON` and `FACE_PIPELINE_DFL_REPO` exported.
5. Your local Studio header switches to **Colab Online (GPU)** and executes Stage 1 tracking, Real DFL Whole-Face training / Extend batches, `.dfm` + LaMa merge previews, and final Optical-Flow stabilized renders automatically.

---

## CLI Reference

```powershell
# Launch Web Studio + FastAPI control plane
face-pipeline serve --workspace <path> --port 8000

# Run a headless polling worker (Colab GPU or Local CPU)
face-pipeline worker --workspace <path> --target colab --device cuda

# Inspect or pre-download ONNX/MediaPipe weights & Pretrained DFL Whole-Face bases
face-pipeline models status --workspace <path>
face-pipeline models download all --workspace <path>
face-pipeline models download-dfl dfl_wf_256_rtm --workspace <path>

# Stage 1 & QA commands
face-pipeline track input.mp4 --workspace <path> --device cpu
face-pipeline render-qa <project_id> --workspace <path>

# V3 Real DFL Training, Merge Preview & Final Cinema Render commands
face-pipeline train <project_id> --source-dataset-id <src_id> --track-id 1 --preset dfl_wf_256_rtm --workspace <path>
face-pipeline merge-preview <project_id> --track-id 1 --model-path training_runs/<run_id>/model.dfm --workspace <path>
face-pipeline swap <project_id> --track-id 1 --model-path training_runs/<run_id>/model.dfm --deflicker 0.35 --workspace <path>
```

---

## Running Tests & Linting

```powershell
# Full Python unit, API, DFL/LaMa/temporal, notebook, and V3 end-to-end regression suite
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

> **Licensing & Consent**: Pretrained weights (`buffalo_l`, `inswapper_128`, `bisenet_resnet_34`, `face_landmarker`, `lama_fp32.onnx`, and community DeepFaceLab Whole-Face base models) are intended for personal, creative, and research (non-commercial) use. Always obtain informed consent from depicted individuals before processing or modifying footage.
