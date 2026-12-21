# Product Requirements Document (PRD): Hybrid Face Detection, Re-ID Tracking & Modular Face-Swapping Platform

## 1. Overview & Vision

This project delivers a two-stage, modular computer vision platform that detects and persistently tracks human faces across videos of **arbitrary length** (from short clips to multi-hour footage), provides a **Desktop-style Local QA Review & Timeline Repair Studio** to verify tracking accuracy, and feeds verified face tracks into a **pluggable face-swapping pipeline** supporting both **multi-reference image swapping (Stage 2A)** and **custom-trained model checkpoints (Stage 2B)**.

The platform is engineered for **hybrid compute**:
- **Local PC (Windows, CPU-only ONNX Runtime + FastAPI + React/Vite)**: Minimal-setup control plane for project organization, instant live-overlay QA review, non-destructive track editing, reference image curation, and quick CPU smoke tests.
- **Google Colab Pro + Google Drive (CUDA GPU Headless Worker)**: Offloads heavy Stage 1 tracking, Stage 2A swapping/enhancement, and Stage 2B aligned faceset exports & training to cloud GPUs using a Drive-synced workspace with automatic chunked checkpointing.

---

## 2. Target Use Cases & Users

1. **Primary Scenario**: Videos containing **1 or at most 2 primary subjects** on screen at a time (e.g., interviews, podcasts, creative VFX shots, talking-head films, dramatic scenes), where incidental background faces (bystanders, posters, screens) may briefly appear and must be cleanly separated or discarded.
2. **Human-in-the-Loop QA**: Before spending GPU compute on face swapping, the user reviews the tracked video with bounding boxes, confidence scores, and Track ID labels, jumps directly to low-confidence or ambiguous moments, repairs any track splits/merges, and assigns target identities.
3. **Flexible Downstream Swapping**:
   - **Stage 2A (Zero-Shot Multi-Reference Swapping)**: Supply a folder of multiple reference photos per Track ID; the system fuses them into a robust centroid identity embedding and renders the swapped video with optional face restoration and occlusion masking.
   - **Stage 2B (Custom-Trained Models)**: Export clean, aligned face datasets (`256×256` / `512×512` PNGs + landmarks + masks) per Track ID for Colab training and load custom `.onnx`, `.dfm`, or PyTorch checkpoints through a unified plugin interface.

---

## 3. Functional Requirements

### 3.1 Workspace & Hybrid Compute Sync
- **FR-01 Configurable Workspace Root**: Users can point the app to any local folder or a **Google Drive for Desktop** synced folder (e.g., `G:\My Drive\face-pipeline`), requiring zero OAuth configuration.
- **FR-02 Drive-Safe File Persistence**: All shared manifests, job queues, heartbeats, checkpoints, and edits must use atomic JSON file operations and immutable chunk files (no SQLite lock files across Drive sync).
- **FR-03 Shared Model Cache**: ONNX model weights (`buffalo_l`, `inswapper_128.onnx`, enhancers, occluders) are cached in `<workspace>/models_cache/` so Google Colab Pro sessions reuse weights without re-downloading.
- **FR-04 Job Dispatch & Live Monitoring**: Users can queue Stage 1, QA Render, Stage 2A Swap, and Stage 2B Faceset Export jobs to either **`local` (CPU)** or **`colab` (CUDA GPU)** and monitor worker online status, active chunk progress, FPS, and ETA in real time.
- **FR-05 Fault-Tolerant Resumability**: Long videos are processed in fixed-size frame chunks (e.g., 5-minute segments). If Colab disconnects mid-run, restarting the Colab worker resumes from the last committed chunk with preserved Track ID state.

### 3.2 Stage 1 — Face Detection, Re-ID Tracking & QA Output
- **FR-06 Arbitrary-Length Streaming I/O**: Decode and encode videos of any length with O(1) RAM usage using PyAV (bundled FFmpeg), preserving Variable Frame Rate (VFR) timestamps and copying original audio losslessly.
- **FR-07 Swap-Grade Per-Frame Detection**: Run `SCRFD-10G` on every frame to produce accurate bounding boxes, detection confidence scores, and 5-point facial landmarks (`kps`).
- **FR-08 Persistent Re-ID Tracking**: Maintain consistent Face IDs (`Face 1`, `Face 2`, …) across occlusions, exits/re-entries, and camera cuts using Kalman/IoU motion tracking paired with selective `ArcFace (w600k_r50)` 512-D embedding galleries and shot-boundary detection.
- **FR-09 Primary vs. Minor Track Auto-Ranking**: Automatically rank tracks by screen time, median face size, and mean confidence, tagging the top 1–2 tracks as `primary` and brief background faces as `minor`.
- **FR-10 Optional Rendered Annotated QA MP4**: Produce an annotated MP4 video with bounding boxes, confidence scores, Track ID labels, and preserved original audio for standalone review.

### 3.3 Human-in-the-Loop QA Review & Track Repair Studio
- **FR-11 Live Canvas Overlay Playback**: Stream the source video via HTTP Byte-Range requests with an HTML5 Canvas overlay drawing bounding boxes, confidence scores, Track IDs, and optional landmarks synced to the video playhead — reflecting track edits instantaneously without re-rendering.
- **FR-12 Interactive Multi-Track Timeline**: Display a zoomable timeline showing each Track ID's screen presence spans plus clickable **warning markers** (low-confidence dips, track switches, overlapping faces) to audit multi-hour videos rapidly.
- **FR-13 Full Non-Destructive Track Repair**: Support **Rename**, **Ignore/Restore**, **Merge Tracks**, **Split Track at Playhead**, **Reassign Time Range `[start, end]`**, and **Undo/Redo**, persisted declaratively in `edits/track_edits.json` without mutating raw Stage 1 chunk data.

### 3.4 Stage 2A — Multi-Reference Face Swapping
- **FR-14 Multi-Reference Identity Fusion**: Accept a set of reference photos per target Track ID, detect faces in each photo, score confidence/sharpness, reject outlier embeddings, and compute an L2-normalized centroid ArcFace embedding with per-photo quality feedback in the UI.
- **FR-15 Multi-Subject Mapping**: Allow swapping 1, 2, or N verified tracks independently in a single pass (each mapped to its own reference set or left unswapped).
- **FR-16 Swapping, Restoration & Compositing**: Perform face swap via `inswapper_128.onnx`, apply optional face enhancement (`GFPGAN v1.4` / `CodeFormer`) with blend weight control, apply occlusion masking (`face_occluder` / feathered polygon fallback) so hands/hair/glasses stay in front, perform LAB color matching, and warp smoothly back onto the original frame.
- **FR-17 Side-by-Side Comparison**: Allow viewing the source video, annotated QA video, and final swapped output inside the local Review Studio.

### 3.5 Stage 2B — Custom-Trained Model Plugin Interface & Faceset Export
- **FR-18 Pluggable Swapper Contract**: Define an abstract `BaseFaceSwapper` interface and `SwapperRegistry` so `.onnx`, `.dfm`, or PyTorch custom-trained swapper checkpoints integrate seamlessly without changing the chunked video pipeline.
- **FR-19 Aligned Faceset Exporter**: Export per-Track-ID aligned `256×256` or `512×512` PNG face crops, landmark metadata JSON, quality scores, and optional masks ready for Colab training workflows.

### 3.6 V2 Cinema Neural Face Swapping & VFX Relighting Engine
- **FR-20 Hard 5-Minute Cap & Trim Window**: Enforce a hard maximum of `300s` (5:00) for V2 dense extraction, neural training, and cinema rendering. Videos longer than 5:00 require selecting a `TrimWindow <= 300s`, with synchronized trimmed audio remuxing.
- **FR-21 Source Identity Diversity Intake**: Accept 20–50+ varied source photos plus an optional 15–60s source reference clip, auditing **Yaw**, **Pitch**, **Expression**, and **Lighting** coverage (`SourceDiversityReport`) with actionable tips for missing angles.
- **FR-22 478-Point Rigid-Skull Geometry & BiSeNet Parsing**: Use MediaPipe `FaceLandmarker` (478 3D landmarks + 52 ARKit blendshapes) for rigid upper-skull alignment (zero jaw wobble), 3× eye/mouth priority loss masks, and BiSeNet 19-class semantic parsing × XSeg occlusion masks to exclude hair, glasses, hands, and microphones cleanly.
- **FR-23 Native PyTorch LIAE-UD 3-Stage Trainer & Resumable Retraining**: Train per-subject LIAE-UD autoencoders (`Quick 192`, `Standard 256`, `Cinema 384`) through automatic **Stage A (elastic warp + 3× eye/mouth MS-SSIM/L1) → Stage B (warp OFF + VGG19 + PatchGAN) → Stage C (target-lighting fine-tune)** with synthetic directional relighting augmentation, EMA shadow weights, 4-column live preview grids, atomic `checkpoint.pt`, lightweight `inference.pt`, and unlimited **Extend / Retrain batches**.
- **FR-24 Cinema VFX Relighting & Interactive Merge Tuner**: Composite swapped faces using edge-preserving spatial directional relighting, 3D LCT / SOT color transfer, camera sensor grain matching, 5-level Multi-Band Laplacian Pyramid or Poisson seamless blending, temporal EMA mask smoothing, and a 6-frame **Interactive Merge Tuner** before final render.

### 3.7 V3 Real DeepFaceLab Whole-Face (`WF`), LaMa Face-Shape Editing & Optical-Flow Stabilization
- **FR-25 Real DeepFaceLab Whole-Face SAEHD Engine**: Replace the experimental from-scratch PyTorch trainer with official `iperov/DeepFaceLab` Whole-Face (`WF`) SAEHD (`LIAE-UD` / `LIAE-UDT`) running inside an isolated Colab Pro Micromamba environment (`python=3.10`, `tensorflow[and-cuda]==2.15.1`, `numpy<2.0`) and exporting standard DeepFaceLive `.dfm` ONNX models.
- **FR-26 Pretrained Whole-Face Base Catalog & Custom Drive Drop-Ins**: Auto-cache community Pretrained Whole-Face base models (`dfl_wf_224_fast`, `dfl_wf_256_rtm`, `dfl_wf_320_cinema`) in `<workspace>/models_cache/dfl_pretrained/` and auto-discover custom user-dropped DFL model folders for high-precision lip, eye, eyebrow, cheek, and expression transfer.
- **FR-27 Multi-Video Source Reference Intake**: Support uploading and incrementally appending multiple source reference videos alongside still photos (`POST /source-datasets` & `POST /source-datasets/{id}/media`), with collision-free frame extraction across all clips.
- **FR-28 Neural Face-Shape Silhouette Editing (`LaMa` Jaw/Neck Inpainting)**: Use dual `out_celeb_face_mask` and `out_face_mask` outputs from `.dfm` models to isolate protruding target jaw/chin pixels whenever the source chin is narrower or more pointed, and inpaint seamless neck/background via `lama_fp32.onnx` (with OpenCV Telea offline fallback) prior to multi-band blending.
- **FR-29 Optical-Flow Temporal Deflicker & Skin-Tone Color Stabilizer**: Apply dense `cv2.DISOpticalFlow` warping with occlusion/rapid-motion confidence gating (preventing blink/speech ghosting), per-track EMA LAB color stabilization, and automatic scene-cut resets during final MP4 rendering.

---

## 4. Non-Functional Requirements

| Category | Requirement |
| :--- | :--- |
| **Memory Efficiency** | Constant O(1) memory during video decode/encode; support multi-hour 1080p/4K videos without OOM on Colab T4/L4/A100 or local CPU. |
| **Environment Portability** | Python 3.10+ compatible; CPU-only ONNX Runtime locally (no CUDA driver upgrades required on GTX 1650 driver 462.30); CUDA `onnxruntime-gpu` + NVENC on Colab Pro. |
| **Audio Integrity** | Original audio tracks preserved losslessly via stream copy during annotated QA and final Stage 2 muxing. |
| **Licensing Awareness** | Uses free InsightFace SOTA models (`buffalo_l`, `inswapper_128`) intended for **personal, creative, and research (non-commercial) use**. |
| **Responsible Use** | Intended strictly for authorized, consented creative/VFX, educational, and research footage. Users are responsible for obtaining consent from depicted individuals and complying with applicable laws and platform policies. |

---

## 5. Phasing & Deliverables

- **V1 (Phases 0–6 — Complete)**:
  - Shared Python package `face_pipeline` (Drive-safe storage, job queue, model registry, PyAV streaming video engine, Stage 1 SCRFD + ArcFace Re-ID tracker, non-destructive `TrackResolver`, Stage 2A multi-reference `InSwapper` + enhancer + occluder/blender, Stage 2B `BaseFaceSwapper` plugin registry + aligned faceset exporter, CLI, and headless worker).
  - Local FastAPI control plane + React/Vite/TypeScript QA Review & Timeline Studio + Google Colab Pro worker notebook.
- **V2 (Phases 7–11 — Complete, superseded by V3 trainer)**:
  - 478-point MediaPipe FaceLandmarker + 52 ARKit blendshapes, BiSeNet 19-class semantic parsing, Source Diversity Audit, hard 5-minute (`300s`) cap / trim window enforcement, Cinema `VFXCompositor`, and 3-step React Studio UI.
- **V3 (Phases 12–16 — Complete)**:
  - Lean PyTorch-free main package (`pyproject.toml`), `lama_inpaint` + `DFL_PRETRAINED_SPECS` registry with custom Drive drop-in discovery, and `TRAIN_DFL_MODEL` / V3 `VFXBlendConfig` schemas.
  - Real DeepFaceLab integration package (`face_pipeline/dfl/`: WF presets, verified-track & multi-video workspace exporter, standalone TF 2.15 headless driver, resumable `DFLTrainerRunner`).
  - `DFMSwapperPlugin` (`.dfm` ONNX with dual `pred_mask` + `target_mask`), `LaMaInpainter` (jaw/neck face-shape editing), and `OpticalFlowTemporalStabilizer` (DIS flow deflicker + EMA LAB skin-tone stabilization + scene-cut reset).
  - Upgraded FastAPI V3 workspace/training routes, CLI (`train`, `models download-dfl`), Colab Pro isolated Micromamba DFL notebook, React V3 DFL & VFX Studio UI, and full automated regression suite (`77` Python tests + `15` frontend Vitest tests).
