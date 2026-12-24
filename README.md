# Hybrid Face Detection, Re-ID Tracking, Rich Stage 1 Observations & V4 Ephemeral AWS EC2 + Real DeepFaceLab (`.dfm`) Platform

A modular computer vision platform combining **Stage 1 arbitrary-length face detection, Re-ID tracking & rich multi-modal observations** (106-pt landmarks, demographics, body parts, apparel & observational attire), a **Desktop-style Local QA Review & DFL Training Studio** (FastAPI + React/Vite), a **V3 Real DeepFaceLab Whole-Face (`WF`) SAEHD + Cinema VFX Engine** (`.dfm` ONNX export, `LaMa` jaw inpainting, optical-flow deflicker), and **V4 Ephemeral AWS EC2 (`ap-northeast-2` Seoul) + S3 + Tailscale WireGuard Cloud Compute**.

Designed for **budget-first hybrid compute**: run the lightweight Studio UI, Pre-Stage-Before-Boot, and quick CPU checks on your **local Windows PC (₱0)** while launching ephemeral, 90–95%+ GPU-saturated **AWS EC2 Spot** instances (`g6.2xlarge -> g6.xlarge -> g4dn.2xlarge -> g5.2xlarge`) that stream telemetry over an encrypted **0-inbound-port Tailscale WireGuard tunnel** and **auto-terminate immediately** after draining the batch queue (or hitting a hard PHP budget cap / 2-minute Spot notice).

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

## V4 Ephemeral AWS EC2 (`ap-northeast-2` Seoul) + S3 + Tailscale Setup

1. **AWS Credentials & G/VT Spot Quota**:
   - Configure AWS CLI on your Windows PC (`aws configure`) with your IAM user/role.
   - Ensure your `ap-northeast-2` **All G and VT Spot Instance Requests** (`L-3819A6DF`) quota is at least `4` vCPUs (`g6.xlarge`) or `8` vCPUs (`g6.2xlarge`).
2. **One-Time Infra Provisioning** (S3 bucket + 14-day V2 lifecycle, least-privilege IAM role/profile, 0-inbound Security Group, dynamic SSM AL2023 OSS Driver DLAMI lookup):
   ```powershell
   .\.venv\Scripts\python.exe infra/aws/setup_aws_infra.py --bucket <your-unique-bucket> --region ap-northeast-2 --dry-run
   .\.venv\Scripts\python.exe infra/aws/setup_aws_infra.py --bucket <your-unique-bucket> --region ap-northeast-2
   ```
3. **Optional Golden AMI Bake** (reduces Spot boot time from ~5 min to ~35–45s):
   - Launch a temporary GPU instance using the resolved `base-oss-nvidia-driver-gpu-amazon-linux-2023` AMI (or `--os ubuntu22` fallback), run `sudo bash infra/aws/build_golden_ami.sh`, snapshot it as your Golden AMI, and paste the `ami-...` ID into the Studio's **AWS EC2 Compute Drawer**.
4. **Tailscale Ephemeral Auth Key**:
   - Install Tailscale on your Windows PC and set `TAILSCALE_AUTH_KEY` to a **Reusable & Ephemeral** key from the Tailscale Admin Console.
5. **Run from the Studio UI**:
   - Open **http://127.0.0.1:8000**, open the **AWS EC2 Compute Drawer** in the header bar, set your S3 bucket & **Max Session Budget (PHP)**, click **Check Quotas & Live Spot Prices**, and queue jobs on **AWS EC2 (GPU Spot)** — inputs pre-stage to S3 at ₱0, the Spot cascade boots automatically, live GPU %/VRAM/PHP cost & `driver.log` stream over WireGuard, and the EC2 instance self-terminates cleanly on completion, idle timeout, PHP cap, or 2-minute Spot notice.

---

## CLI Reference

```powershell
# Launch Web Studio + FastAPI control plane
face-pipeline serve --workspace <path> --port 8000

# Run a headless worker (Batch-Chaining AWS EC2 S3+NVMe or Local CPU)
face-pipeline worker --backend aws --s3-bucket <bucket> --region ap-northeast-2 --device cuda
face-pipeline worker --workspace <path> --target local --device cpu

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
