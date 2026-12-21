# System Architecture: Hybrid Face Detection, Re-ID Tracking & V3 Real DeepFaceLab Studio

## 1. Architectural Principles

1. **Hybrid Compute Separation:** The local Windows PC runs a lightweight CPU-only FastAPI control plane (`server/`) and desktop-style React/Vite QA & Training Studio (`web/dist/`), with zero local PyTorch/TensorFlow requirement. Heavy GPU tracking, isolated Real DeepFaceLab SAEHD training, and final cinema renders execute on **Google Colab Pro** (`notebooks/colab_worker.ipynb`).
2. **Drive-Safe Atomic Persistence:** Both machines share a single Google Drive folder (`<workspace>/`). All manifests, job queue specs, worker heartbeats, checkpoints, and non-destructive track edits use atomic temp-file + `os.replace()` JSON writes and immutable chunk files (zero SQLite lock conflicts across Drive sync).
3. **Isolated Real DeepFaceLab Runtime:** Classic `iperov/DeepFaceLab` requires TensorFlow 2.15 + `numpy<2.0` + Python 3.10, while modern ONNX-GPU + MediaPipe requires `numpy>=1.26,<3.0` + `ml_dtypes>=0.5.4`. Colab Cell 2 provisions an isolated Micromamba `dfl` environment (`/content/micromamba/envs/dfl/bin/python`) invoked via subprocess from `DFLTrainerRunner`, keeping both stacks completely conflict-free.
4. **O(1)-RAM Chunked Video Streaming:** `PyAV` decodes and encodes arbitrary-length videos in resumable chunks (`chunk_XXXX.jsonl` / `swap_XXXX.mp4`), verifies `h264_nvenc` eagerly at open time with automatic `libx264` fallback, and preserves original (or trimmed) audio losslessly.
5. **Pluggable Swapper Contract:** `BaseFaceSwapper` + `SwapperRegistry` unifies Stage 2B Real DFL `.dfm` ONNX models (`DFMSwapperPlugin`) and Stage 2A Fast Draft (`InSwapper128Swapper`) behind the same Cinema VFX compositor and temporal stabilizer.

---

## 2. Repository & Shared Workspace Layout

### 2.1 Repository (`face-detection/`)

```text
face-detection/
├── face_pipeline/
│   ├── config.py                     # Stage1Config, Stage2Config, ONNX provider resolution
│   ├── cli.py                        # Typer CLI (serve, worker, track, train, merge-preview, swap, models)
│   ├── worker.py                     # Headless polling worker & execute_pipeline_job() dispatcher
│   ├── storage/
│   │   ├── schemas.py                # Pydantic V1–V3 schemas (JobSpec, TrainingConfig, VFXBlendConfig, etc.)
│   │   ├── workspace.py              # Atomic JSON & project directory management
│   │   └── queue.py                  # Drive-safe file-based JobQueue & worker heartbeats
│   ├── models/
│   │   └── registry.py               # ONNX/MediaPipe cache (incl. lama_inpaint) + DFL_PRETRAINED_SPECS + custom drop-in discovery
│   ├── video/
│   │   ├── reader.py                 # Streaming PyAV frame reader + probe_video()
│   │   └── writer.py                 # ChunkedVideoWriter (eager NVENC check + libx264 fallback) + lossless audio mux
│   ├── stage1/
│   │   ├── detector.py               # SCRFD-10G + ArcFace (buffalo_l) + 5-pt alignment + scene-cut detector
│   │   ├── tracker.py                # Kalman/IoU + ArcFace gallery Re-ID tracker
│   │   ├── edits.py                  # Non-destructive TrackResolver (rename, ignore, merge, split, reassign)
│   │   └── pipeline.py               # Resumable chunked Stage1Runner + annotated QA MP4 renderer
│   ├── dense/
│   │   ├── landmarker.py             # 478-pt MediaPipe FaceLandmarker + 52 ARKit blendshapes + rigid-skull alignment
│   │   ├── parser.py                 # BiSeNet 19-class hair/glasses/skin semantic face parser
│   │   └── dataset_builder.py        # Multi-video + photo Source Diversity Audit & dense faceset extraction
│   ├── dfl/
│   │   ├── presets.py                # WF SAEHD presets (224/256/320) & Stage A -> B -> C option schedule
│   │   ├── exporter.py               # Multi-video data_src & verified-track data_dst staging + DFL extract/xseg
│   │   ├── dfl_headless_driver.py    # Standalone TF 2.15 / NumPy 1.26 shimmed DFL driver + atomic .dfm export
│   │   └── runner.py                 # Host-side DFLTrainerRunner (pretrained cache, live metrics/previews, Extend/Retrain)
│   └── stage2/
│       ├── base.py                   # BaseFaceSwapper, SwapperResult (pred_mask + target_mask), SwapperRegistry
│       ├── dfm_swapper.py            # DFMSwapperPlugin (NHWC/NCHW auto-detect, dual masks for LaMa jaw inpaint)
│       ├── inswapper.py              # InSwapper128Swapper (Fast Draft multi-reference mode)
│       ├── inpainting.py             # compute_exposed_jaw_mask() + LaMaInpainter (lama_fp32.onnx + Telea fallback)
│       ├── vfx_compositor.py         # BiSeNet*XSeg, LaMa jaw inpaint, 3D LCT/SOT, directional relight, grain, Laplacian/Poisson
│       ├── temporal_stabilizer.py    # OpticalFlowTemporalStabilizer (DIS flow + anti-ghosting + EMA LAB + scene-cut reset)
│       ├── blending.py               # FaceCompositor (XSeg occluder), LandmarkSmoother, LAB transfer
│       ├── enhancer.py               # GFPGAN v1.4 & CodeFormer blended restoration
│       ├── reference_fusion.py       # Multi-photo outlier rejection & centroid ArcFace fusion
│       ├── faceset_exporter.py       # 256/512 aligned faceset exporter
│       └── pipeline.py               # Stage2Runner (6-frame sample merge previews + resumable chunked MP4 render)
├── server/
│   ├── app.py                        # FastAPI app factory + compiled web/dist SPA mount
│   ├── state.py                      # AppState (runtime workspace switching + local CPU background worker)
│   └── routes/                       # workspace.py, projects.py, media.py (HTTP 206), tracks.py, training.py, jobs.py (SSE)
├── web/                              # React 18 + Vite + TypeScript + Tailwind desktop-style Studio UI
├── notebooks/
│   └── colab_worker.ipynb            # 4-cell Colab Pro GPU worker (lean main env + isolated Micromamba `dfl` env)
├── tests/                            # 77 Python unit/smoke/integration/E2E tests
└── docs/                             # PRD.MD, Architecture.MD, Progress.MD
```

### 2.2 Shared Google Drive Workspace (`<workspace>/`)

```text
<workspace>/
├── models_cache/
│   ├── face_landmarker.task          # MediaPipe 478-pt 3D landmarker
│   ├── bisenet_resnet_34.onnx        # 19-class semantic face parser
│   ├── face_occluder.onnx            # DFL XSeg occlusion model
│   ├── lama_fp32.onnx                # Big-LaMa neural jaw/neck inpainter
│   ├── inswapper_128.onnx            # Fast Draft swapper
│   └── dfl_pretrained/
│       ├── dfl_wf_224_fast/          # Auto-cached or custom dropped Pretrained WF base weights
│       ├── dfl_wf_256_rtm/
│       └── dfl_wf_320_cinema/
├── jobs/
│   ├── pending/ | running/ | completed/ | failed/
│   └── workers/                      # Per-worker heartbeat JSON files
└── projects/<project_id>/
    ├── project.json                  # ProjectManifest
    ├── source/                       # Original video
    ├── stage1/                       # chunks/chunk_*.jsonl, tracks_index.json, thumbnails/
    ├── edits/track_edits.json        # Declarative non-destructive track edits
    ├── source_datasets/<ds_id>/      # Source photos + multiple reference training videos + diversity report
    ├── training_runs/<run_id>/       # run_meta.json, metrics.jsonl, previews/, dfl_workspace/, model.dfm
    └── stage2/                       # merge_previews/, chunks/swap_*.mp4, output_swapped.mp4
```

---

## 3. End-to-End V3 Processing Pipeline

1. **Stage 1 Tracking (`Stage1Runner`):** Streams video in chunks via `PyAV`, runs `SCRFD-10G` + selective `ArcFace` Re-ID tracking + scene-cut detection, writes immutable `chunk_*.jsonl` + `tracks_index.json`, and streams via HTTP 206 into the React QA Studio for instant non-destructive Track Repair.
2. **Multi-Video Source Diversity Intake (`dataset_builder.py`):** Users upload 20–50+ photos and/or multiple reference videos (appendable anytime). Frames are extracted with collision-free filenames and audited across Yaw, Pitch, Expression, and Lighting.
3. **Real DeepFaceLab Whole-Face Training (`DFLTrainerRunner`):**
   - Enforces the hard `<= 300s` (5:00) clip/trim window.
   - Stages `data_src/raw` (all source media) and `data_dst/raw` (verified Stage 1 Track ID frames, masking non-target faces in multi-person frames so `s3fd` extracts only the target subject) and runs DFL `extract --face-type whole_face` + `xseg apply` inside the isolated `dfl` Micromamba env.
   - Seeds `dfl_workspace/model/` from the selected Pretrained Whole-Face base model on fresh runs, executes progressive **Stage A (warp + eyes/mouth lock) → Stage B (unwarp + True Face + GAN + LCT) → Stage C (fine lighting polish)** via `dfl_headless_driver.py`, streams live `metrics.jsonl` and 4-column preview PNGs back to Drive, supports unlimited **Extend / Retrain** batches, and atomically exports `model.dfm`.
4. **V3 Face-Shape Editing, Cinema VFX & Optical-Flow Stabilization (`Stage2Runner`):**
   - `DFMSwapperPlugin` runs real ONNX inference on `model.dfm`, returning `swapped_crop_bgr`, `pred_mask` (`out_celeb_face_mask`), and `target_mask` (`out_face_mask`).
   - `VFXCompositor` computes `exposed_jaw = compute_exposed_jaw_mask(target_mask, pred_mask, dilate_px)` (protecting eyes/forehead via post-dilation ramp), inpaints protruding target jaw pixels on `bg_roi` via `LaMaInpainter` (`lama_fp32.onnx`), applies 3D LCT/SOT color transfer, directional relighting, sensor grain matching, BiSeNet × XSeg masking, and 5-level Laplacian Pyramid or Poisson seamless blending.
   - `OpticalFlowTemporalStabilizer` applies dense `cv2.DISOpticalFlow` deflicker with anti-ghosting confidence gating + per-track EMA LAB skin-tone stabilization (zero quantization drift outside the face mask) + exact scene-cut reset before `ChunkedVideoWriter` encodes and remuxes synchronized original/trimmed audio.
