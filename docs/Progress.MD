  # Implementation Progress Tracker (SDLC)

> **Methodology**: Traditional SDLC with strict per-subphase quality gates. Every subphase must complete **Implementation → Unit Tests → Smoke Test → Integration Test** before being marked complete (`[x]`).
>
> **Status Legend**: `[x]` Completed & Verified | `[-]` Code Written (Pending Verification) | `[ ]` Not Started

---

## Phase 0: Requirements, Architecture & Environment Setup

### Subphase 0.1 — Specifications & SDLC Plan (`docs/`)
- [x] Author Product Requirements Document (`docs/PRD.MD`)
- [x] Author Technical Architecture Document (`docs/Architecture.MD`)
- [x] Author SDLC Implementation & Test Tracker (`docs/Progress.MD`)
- [x] **Gate Check**: Plan reviewed and approved by stakeholder

### Subphase 0.2 — Packaging & Local Python 3.10 Environment
- [x] Create `pyproject.toml` with `[local]`, `[colab]`, and `[dev]` extras
- [x] Create `.gitignore`
- [x] Create Python 3.10 virtual environment (`.venv`)
- [x] Install local CPU dependencies (`pip install --prefer-binary -e ".[local,dev]"`)
- [x] **Smoke Test**: Verify imports (`cv2`, `av`, `onnxruntime`, `insightface`, `fastapi`, `pydantic`, `scipy`) inside `.venv`
- [x] **Integration Test**: Verify `resolve_onnx_providers("cpu")` and `resolve_onnx_providers("auto")` return valid providers on local Windows host

---

## Phase 1: Core Infrastructure Modules (`face_pipeline/`)

### Subphase 1.1 — Configuration, Drive-Safe Storage & File Job Queue (`config.py`, `storage/`)
- [x] Implement `face_pipeline/config.py` (`Stage1Config`, `Stage2Config`, `FacesetExportConfig`, provider resolver)
- [x] Implement `face_pipeline/storage/schemas.py` (all Pydantic manifests, detections, edits, job & heartbeat schemas)
- [x] Implement `face_pipeline/storage/workspace.py` (atomic JSON writes, Drive-safe folder layout, project CRUD)
- [x] Implement `face_pipeline/storage/job_queue.py` (pending/running/completed/failed transitions, heartbeats, stale-job recovery)
- [x] **Unit Tests** (`tests/test_storage_and_queue.py`): Atomic write resilience, path traversal guard, schema round-trip serialization, job target filtering (`local` vs `colab` vs `any`)
- [x] **Smoke Test**: Create a temporary workspace, create/list/delete a project, enqueue & claim a job
- [x] **Integration Test**: Simulate worker crash (stale heartbeat > timeout) and verify `requeue_stale_jobs()` recovers job to `pending/` for resume

### Subphase 1.2 — Shared Model Registry & Cache (`models/registry.py`)
- [x] Implement `face_pipeline/models/registry.py` (`MODEL_SPECS`, `ModelRegistry`, SHA-256 check, Drive-shared `models_cache/`)
- [x] **Unit Tests** (`tests/test_model_registry.py`): Status reporting for missing vs. present weights, SHA-256 verification, unknown model key error handling
- [x] **Smoke Test**: Instantiate `ModelRegistry` on temp workspace and inspect `status()` output
- [x] **Integration Test**: Verify InsightFace cache root path resolution and mocked mirror fallback download behavior

### Subphase 1.3 — PyAV Streaming Video Engine (`video/reader.py`, `video/writer.py`)
- [x] Implement `face_pipeline/video/reader.py` (`probe_video`, frame-exact `iter_video_frames` with `start_frame`/`end_frame`)
- [x] Implement `face_pipeline/video/writer.py` (`ChunkedVideoWriter` with NVENC→libx264 fallback, `concat_video_chunks_with_audio`)
- [x] **Unit Tests** (`tests/test_video_chunking.py`): Probe accuracy (width, height, fps, frame count, audio presence), even-dimension clamping, partial range decoding
- [x] **Smoke Test**: Generate synthetic 3-second MP4 with sine-wave audio track and stream-read all frames
- [x] **Integration Test**: Split synthetic video into 3 independent MP4 chunks, concatenate losslessly with original audio remuxed, and verify final frame count, duration, and audio stream integrity

---

## Phase 2: Stage 1 — Detection, Re-ID Tracking & Edit Resolver (`face_pipeline/stage1/`)

### Subphase 2.1 — Detector & Scene-Cut Detection (`detector.py`, `scene_cut.py`)
- [x] Implement `face_pipeline/stage1/detector.py` (`InsightFaceDetector`, `align_face_5pt`, `compute_frontality_score`)
- [x] Implement `face_pipeline/stage1/scene_cut.py` (`SceneCutDetector` HSV histogram + luma diff)
- [x] **Unit Tests** (`tests/test_stage1_components.py`): 5-point affine warp dimensions & round-trip geometry, frontality score symmetry (frontal > profile), scene-cut detection (steady frames = False, abrupt color/scene jump = True)
- [x] **Smoke Test**: Verify `InsightFaceDetector` initialization & scene-cut + alignment geometry locally
- [x] **Integration Test**: Run detector + scene-cut detector sequentially on synthetic multi-shot clip and verify cut flags & valid normalized 512-D embeddings

### Subphase 2.2 — Hybrid Motion + ArcFace Re-ID Tracker (`tracker.py`)
- [x] Implement `face_pipeline/stage1/tracker.py` (`ReIDFaceTracker`, Kalman/velocity prediction, two-stage Hungarian matching, rolling quality gallery, serializable checkpoint state)
- [x] **Unit Tests** (`tests/test_tracker_and_edits.py`):
  - Persistent ID across smooth motion without running embeddings every frame
  - Crossing/overlapping 2 faces maintain distinct Track IDs without ID swap
  - Hard camera cut + position jump re-links original Track ID via ArcFace Re-ID
  - Dormant person leaving for 100+ frames and re-entering recovers original Track ID
  - Checkpoint `export_state()` → `load_state()` preserves exact Track ID continuity
- [x] **Smoke Test**: Run tracker over 60 synthetic frames with 2 primary faces + 1 brief background face
- [x] **Integration Test**: Simulate mid-run interruption at frame 30, restore tracker from exported JSON checkpoint state, complete frames 30–60, and verify identical Track IDs to an uninterrupted run

### Subphase 2.3 — Non-Destructive Edit Resolver & Indexer (`edits.py`)
- [x] Implement `face_pipeline/stage1/edits.py` (`TrackResolver`, `load_resolved_frame_range`, `build_tracks_index_from_chunks`)
- [x] **Unit Tests** (`tests/test_tracker_and_edits.py`):
  - `merge`, `ignore`, `rename`, `split`, `reassign_range` operations and chained ordering
  - Primary (top 2) vs. minor track auto-ranking
  - Contiguous `TrackSpan` merging and warning marker generation (low confidence, scene cut, overlap)
- [x] **Smoke Test**: Write multi-chunk JSONL files and load windowed frame ranges `[start, end]`
- [x] **Integration Test**: Compile `TracksIndex` before and after applying a sequence of `TrackEditOp`s and verify raw chunk JSONLs remain completely unmodified

### Subphase 2.4 — Chunked Stage 1 Pipeline & Annotated QA Renderer (`pipeline.py`)
- [x] Implement `face_pipeline/stage1/pipeline.py` (`Stage1Runner`, `draw_frame_annotations`, `render_annotated_qa_video`)
- [x] **Unit Tests** (`tests/test_stage1_pipeline.py`): Annotation overlay drawing (boxes, labels, confidence, landmarks, ignored-track suppression), thumbnail crop bounds safety
- [x] **Smoke Test**: Execute `Stage1Runner` with stubbed detector on synthetic 2-chunk video with audio and verify `tracks_index.json`, chunk JSONLs, thumbnails, and `annotated_qa.mp4`
- [x] **Integration Test**: Interrupt `Stage1Runner` after chunk 0, re-run on same project, verify automatic resume from chunk 1, apply `track_edits.json`, and re-render `annotated_qa.mp4` via `render_annotated_qa_video()`

---

## Phase 3: Stage 2 — Modular Face Swapping, Faceset Export & Worker/CLI (`face_pipeline/stage2/`)

### Subphase 3.1 — Swapper Plugin Contract & Multi-Reference Identity Fusion (`base.py`, `reference_fusion.py`)
- [x] Implement `face_pipeline/stage2/base.py` (`BaseFaceSwapper`, `IdentitySpec`, `PreparedIdentity`, `SwapperRegistry`)
- [x] Implement `face_pipeline/stage2/reference_fusion.py` (multi-photo detection, sharpness/pose scoring, outlier rejection, L2 centroid fusion, UI report generation)
- [x] **Unit Tests** (`tests/test_reference_fusion.py`): Plugin registration/lookup, centroid L2 normalization, outlier photo rejection, graceful handling of empty/no-face photos
- [x] **Smoke Test**: Fuse a synthetic batch of reference embeddings (3 consistent + 1 outlier) and inspect `ReferenceSetMeta` report
- [x] **Integration Test**: Persist `ReferenceSetMeta` into `WorkspaceManager` and reload for Stage 2 identity preparation

### Subphase 3.2 — InSwapper Backend, Enhancer & Occlusion Compositor (`inswapper.py`, `enhancer.py`, `blending.py`)
- [x] Implement `face_pipeline/stage2/inswapper.py` (`InSwapper128Swapper` with 128×128 Umeyama alignment & EMAP latent projection)
- [x] Implement `face_pipeline/stage2/enhancer.py` (`FaceEnhancer` supporting `none` / `gfpgan` / `codeformer` ONNX + blend weight)
- [x] Implement `face_pipeline/stage2/blending.py` (`FaceCompositor`: `face_occluder` ONNX + feathered polygon fallback, LAB color transfer, inverse-affine warp, One-Euro/EMA landmark smoother)
- [x] **Unit Tests** (`tests/test_stage2_compositor.py`): LAB color transfer bounds & stability, feathered mask falloff, landmark smoother convergence, inverse-affine warp compositing integrity
- [x] **Smoke Test**: Composite a synthetic swapped face patch onto a full-res BGR frame with occlusion mask & color transfer enabled
- [x] **Integration Test**: End-to-end single-frame swap + blend test using registered mock/real `BaseFaceSwapper` plugin

### Subphase 3.3 — Stage 2B Faceset Exporter & Chunked Stage 2 Swap Runner (`faceset_exporter.py`, `pipeline.py`)
- [x] Implement `face_pipeline/stage2/faceset_exporter.py` (`AlignedFacesetExporter` outputting 256/512 PNG crops, `landmarks.json`, masks per Track ID)
- [x] Implement `face_pipeline/stage2/pipeline.py` (`Stage2Runner` with multi-track assignment, chunked MP4 encoding, checkpoint resume, lossless audio mux)
- [x] **Unit Tests** (`tests/test_stage2_pipeline.py`): Multi-track assignment filtering, ignored track skipping, faceset crop sizing (`256` & `512`) and metadata schema
- [x] **Smoke Test**: Run `AlignedFacesetExporter` and `Stage2Runner` (with mock swapper) on a 2-chunk synthetic project
- [x] **Integration Test**: Verify Stage 1 → `track_edits.json` (merge/ignore) → Stage 2 swap respects all user edits and preserves original audio stream across chunk resume

### Subphase 3.4 — Headless Worker Daemon & Typer CLI (`worker.py`, `cli.py`)
- [x] Implement `face_pipeline/worker.py` (polling loop, heartbeat writer, GPU/CPU detection, job dispatch for all 4 `JobType`s)
- [x] Implement `face_pipeline/cli.py` (`serve`, `worker`, `track`, `swap`, `export-faceset`, `models status/download`)
- [x] **Unit Tests** (`tests/test_worker_and_cli.py`): CLI command parsing & `--help` validation, worker single-iteration `run_once()` dispatch, failure handling & error reporting
- [x] **Smoke Test**: Invoke `face-pipeline --help` and `face-pipeline models status` inside `.venv`
- [x] **Integration Test**: Enqueue a job into `JobQueue`, execute `Worker.run_once()`, verify heartbeat file + `completed/` job transition + project status update

---

## Phase 4: Local Control Plane API & Google Colab Pro Worker (`server/`, `notebooks/`)

### Subphase 4.1 — FastAPI App, Workspace, Projects & Reference Sets (`server/app.py`, `routes/workspace.py`, `routes/projects.py`)
- [x] Implement `server/app.py` (FastAPI app factory, CORS, workspace state, static SPA mount)
- [x] Implement `server/routes/workspace.py` (workspace root get/switch, model cache status/download trigger, live worker online status)
- [x] Implement `server/routes/projects.py` (create project via upload or local/Drive path, list/get/delete projects, upload/analyze/delete reference photo sets)
- [x] **Unit Tests** (`tests/test_api_core.py`): Workspace switch validation, project CRUD responses, 404 handling
- [x] **Smoke Test**: Start FastAPI TestClient and hit `/api/health`, `/api/workspace`, `/api/projects`
- [x] **Integration Test**: Create a project with a generated MP4 via API, upload reference images, and verify persisted `project.json` and `meta.json` on disk

### Subphase 4.2 — HTTP Range Media Streaming, Track Edits & Job Queue SSE (`routes/media.py`, `routes/tracks.py`, `routes/jobs.py`)
- [x] Implement `server/routes/media.py` (`206 Partial Content` byte-range video streaming for source/QA/swapped MP4s, thumbnails, reference images)
- [x] Implement `server/routes/tracks.py` (resolved `TracksIndex`, windowed frame detections for live canvas overlay, save/append/undo `track_edits.json`)
- [x] Implement `server/routes/jobs.py` (enqueue Stage 1 / QA Render / Stage 2 / Faceset jobs targeting `local` or `colab`, local background execution thread/subprocess, cancel job, SSE progress stream)
- [x] **Unit Tests** (`tests/test_api_tracks_and_jobs.py`): Byte-range header parsing (`bytes=0-1023`), windowed detection queries, undo/redo edit endpoints
- [x] **Smoke Test**: Stream video bytes with `Range` header and verify `206` status & `Content-Range`
- [x] **Integration Test**: End-to-end API flow: create project → queue local Stage 1 job → fetch resolved tracks → apply merge & rename edit via API → verify live detections reflect edit → queue Stage 2 job

### Subphase 4.3 — Google Colab Pro Headless Worker Notebook (`notebooks/colab_worker.ipynb`)
- [x] Author valid `.ipynb` notebook with 4 clean cells (Mount Drive & GPU check, Install/Sync `face_pipeline[colab]`, Configure Workspace & Model Cache, Run Polling Headless Worker)
- [x] **Unit Tests** (`tests/test_colab_notebook.py`): Validate notebook JSON structure (`nbformat` 4), cell syntax compilation (`ast.parse` on Python code cells), CLI command flag alignment with `face_pipeline/cli.py`
- [x] **Smoke Test**: Dry-run notebook worker command locally with `--once --device cpu`
- [x] **Integration Test**: Verify worker heartbeat format produced by notebook command is recognized as `online: true` by FastAPI `/api/workspace/workers`

---

## Phase 5: Local QA Review & Swap Studio Web Frontend (`web/`)

### Subphase 5.1 — Vite + React + TypeScript + Tailwind Scaffold & API Client (`web/`)
- [x] Initialize `web/` project (`package.json`, `vite.config.ts`, `tsconfig.json`, Tailwind config)
- [x] Implement typed API client (`web/src/api/client.ts`) and TypeScript domain types (`web/src/types.ts`) matching FastAPI schemas
- [x] **Unit / Type Tests**: `npx tsc --noEmit` strict TypeScript validation
- [x] **Smoke Test**: `npm install` and `npm run build` produce clean `web/dist/` bundle
- [x] **Integration Test**: Verify FastAPI serves compiled `web/dist/index.html` cleanly at `/` alongside `/api/*`

### Subphase 5.2 — Workspace Header, Colab Worker Status & Project Dashboard
- [x] Implement `WorkspaceHeader` (workspace path switcher, live Colab/Local worker online badge, Model Cache drawer)
- [x] Implement `ProjectDashboard` (project cards, video import via file path or upload, Stage 1 config & Local/Colab dispatch)
- [x] **Unit / Type Tests**: TypeScript check + state reducer logic verification
- [x] **Smoke Test**: Production build succeeds cleanly
- [x] **Integration Test**: Connect live FastAPI server to React UI and verify workspace & project listing round-trip

### Subphase 5.3 — Review Studio: Synced Video Player, Live Canvas Overlay & Multi-Track Timeline
- [x] Implement `VideoCanvasPlayer` (HTML5 `<video>` synced via `requestAnimationFrame` with HTML5 `<canvas>` drawing bboxes, confidence scores, Track ID labels, 5-pt landmarks; toggle Source+Overlay / Annotated QA MP4 / Swapped MP4 / Side-by-Side)
- [x] Implement `MultiTrackTimeline` (zoomable scrub bar, primary & minor track presence spans, clickable low-confidence / scene-cut / overlap warning markers, frame-step controls)
- [x] **Unit / Type Tests**: Frame-to-pixel coordinate projection math & time-to-frame seek calculations
- [x] **Smoke Test**: Build & render Review Studio against seeded project data
- [x] **Integration Test**: Scrub timeline and verify windowed frame detection fetches & instant overlay rendering without lag

### Subphase 5.4 — Track Repair Toolbar, Reference Photo Manager & Stage 2 Swap Configurator
- [x] Implement `TrackInspectorPanel` (thumbnail cards, primary/minor filter, Rename, Ignore/Restore, Merge selected, Split at playhead, Reassign `[start, end]` range, Undo/Redo)
- [x] Implement `SwapConfiguratorPanel` (per-track target assignment, drag-and-drop multi-reference photo upload with quality badges, Stage 2B custom model selector, enhancer/occluder/blend controls, Export Faceset / Render QA / Proceed to Swap actions)
- [x] Implement `JobMonitorDrawer` (live SSE progress bars, active chunk, FPS, ETA, cancel button)
- [x] **Unit / Type Tests**: TypeScript strict check + edit payload formatting verification
- [x] **Smoke Test**: Full `npm run build` succeeds with zero warnings/errors
- [x] **Integration Test**: Perform track edit + reference upload + job queue action from UI state against live FastAPI backend

---

## Phase 6: System Verification, UAT & Release Readiness

### Subphase 6.1 — Full Automated Regression Suite
- [x] Run full Python test suite (`.\.venv\Scripts\pytest -v tests/`) — 100% pass
- [x] Run linter check (`.\.venv\Scripts\ruff check face_pipeline server tests`)
- [x] Run frontend TypeScript check & production build (`cd web && npx tsc --noEmit && npm run build`)

### Subphase 6.2 — End-to-End Local CPU Verification Run
- [x] Run automated E2E script on a generated multi-shot video with audio:
  1. Probe & ingest video into workspace
  2. Run Stage 1 tracking + annotated QA MP4 generation (confirm audio preserved)
  3. Apply non-destructive track edits (`merge` + `rename` + `ignore`)
  4. Export Stage 2B aligned faceset (`256×256` crops + `landmarks.json`)
  5. Run Stage 2 swap pipeline (verified chunked output + audio preserved)
- [x] Verify FastAPI serves compiled React UI at `http://localhost:8000` and responds cleanly across all routes

### Subphase 6.3 — Documentation & Walkthrough
- [x] Write concise root `README.md` with Local Quickstart and Google Colab Pro + Drive setup steps
- [x] Write final `walkthrough.md` artifact summarizing architecture, test results, and verification evidence

---

# V2 Milestones: Cinema-Grade Per-Subject Neural Face Swapping & VFX Relighting Engine

> **V2 Objective**: Upgrade from zero-shot `inswapper_128` to a native PyTorch per-subject **LIAE-UD** autoencoder (`192` / `256` / `384 px`) trained in 3 progressive stages on Colab Pro GPUs for videos **≤ 5 minutes** using **30–50 source photos** (plus optional short source clip), **478-point 3D FaceMesh + 52 expression blendshapes**, **BiSeNet 19-class semantic parsing**, and a **Multi-Band Laplacian / Poisson + Spatial Directional Relighting VFX Compositor**.

---

## Phase 7: Dense 478-Point 3D Geometry, BiSeNet 19-Class Parser & Source Diversity Engine (`face_pipeline/dense/`)

### Subphase 7.1 — V2 Dependencies, Model Cache Assets & V2 Schemas (`pyproject.toml`, `registry.py`, `schemas.py`)
- [x] Update `pyproject.toml` with `mediapipe>=0.10.14` (core) and `[train]`/`[colab]` PyTorch (`torch`, `torchvision`) extras, and install local dependencies in `.venv`
- [x] Register `face_landmarker` (`face_landmarker.task`) and `bisenet_resnet_34` (`bisenet_resnet_34.onnx`) in `face_pipeline/models/registry.py`
- [x] Add V2 Pydantic schemas in `face_pipeline/storage/schemas.py` (`TrimWindow`, `SourceDiversityReport`, `TrainingConfig`, `TrainingRunMeta`, `VFXBlendConfig`, and new `JobType`s: `EXTRACT_DENSE_FACESET`, `TRAIN_LIAE_MODEL`, `RENDER_MERGE_PREVIEW`)
- [x] **Unit Tests** (`tests/test_v2_schemas_and_registry.py`): Trim window ≤ 300s validation, V2 config bounds, new model registry status & keys
- [x] **Smoke Test**: Verify `mediapipe`, `ModelRegistry.status()` (7 models total), and V2 schema serialization in `.venv`
- [x] **Integration Test**: Round-trip persist & reload `TrainingRunMeta` and `SourceDiversityReport` via atomic `WorkspaceManager`

### Subphase 7.2 — 478-pt 3D FaceLandmarker, Rigid Skull Alignment & Eye/Mouth Priority Mask (`face_pipeline/dense/landmarker.py`)
- [x] Implement `DenseFaceLandmarker` (MediaPipe FaceLandmarker wrapper extracting 478 3D points, 52 ARKit expression blendshapes, and 3D yaw/pitch/roll Euler angles)
- [x] Implement `align_face_rigid_skull()` (aligns strictly on rigid eye-socket / nasal-bridge / skull anchors to prevent jaw wobble during speech)
- [x] Implement `build_eye_mouth_priority_mask()` (float32 training loss weight mask: `3.0` on eyes/eyelids/brows/lips/inner-mouth, `1.0` on cheeks/forehead/jaw)
- [x] **Unit Tests** (`tests/test_dense_geometry.py`): Rigid alignment invariance when mouth landmarks open wide, priority mask weight range & geometry, Euler angle extraction
- [x] **Smoke Test**: Run rigid alignment & priority mask generation on synthetic 478-pt landmarks at `192`, `256`, and `384` px
- [x] **Integration Test**: Verify fallback compatibility between 478-pt rigid alignment and Stage 1 5-pt bounding boxes

### Subphase 7.3 — BiSeNet 19-Class Semantic Face Parser & Combined Occlusion Masking (`face_pipeline/dense/parser.py`)
- [x] Implement `BiSeNetFaceParser` (`bisenet_resnet_34.onnx` 19-class segmentation separating skin, brows, eyes, nose, upper/lower lip, inner mouth, hair, glasses, hat, neck)
- [x] Implement `build_semantic_face_mask()` combining BiSeNet skin/feature mask × hair/glasses exclusion × optional XSeg occlusion mask
- [x] **Unit Tests** (`tests/test_dense_parser.py`): Semantic class ID mapping (hair/glasses zeroed out, skin/eyes/lips preserved), mocked ONNX session tensor shape & normalization, graceful fallback when weights absent
- [x] **Smoke Test**: Generate semantic face mask on synthetic aligned crop with mocked BiSeNet label map containing hair + glasses occluders
- [x] **Integration Test**: Combine BiSeNet semantic mask + `FaceCompositor` XSeg occluder and verify foreground hair & hand occlusions stay preserved

### Subphase 7.4 — Source Diversity Audit, 5-Min Cap Enforcement & Dense Faceset Builder (`face_pipeline/dense/dataset_builder.py`)
- [x] Implement `analyze_source_dataset()` supporting 20–50+ source photos AND optional 15–60s source reference video clip (auto-extracting & pose/expression-clustering diverse frames)
- [x] Compute structured `SourceDiversityReport` (yaw buckets, pitch buckets, expression buckets: neutral/smile/open-mouth/blink, sharpness, lighting spread, actionable missing-angle tips)
- [x] Implement `extract_dense_faceset()` enforcing the **hard 5-minute (`300s`) duration cap** (or valid ≤ 300s `[trim_start_sec, trim_end_sec]` window), exporting aligned RGB crops, BiSeNet×XSeg masks, 3× Eye/Mouth priority masks, and `dense_meta.json` with balanced cluster IDs
- [x] **Unit Tests** (`tests/test_dense_dataset.py`): 5-minute cap rejection (>300s without trim) & valid trim window acceptance, diversity bucket scoring, cluster-balanced sample indexing
- [x] **Smoke Test**: Run `analyze_source_dataset()` on synthetic photos + short source clip and inspect `SourceDiversityReport`
- [x] **Integration Test**: End-to-end Stage 1 tracked project → `extract_dense_faceset()` verifying aligned `images/`, `masks/`, `priority_masks/`, and `dense_meta.json` on disk

---

## Phase 8: Native PyTorch LIAE-UD Neural Autoencoder & 3-Stage Progressive Trainer (`face_pipeline/training/`)

### Subphase 8.1 — Quality Presets & Synthetic Relighting / Elastic Warp Augmentations (`presets.py`, `augmentations.py`)
- [x] Implement `face_pipeline/training/presets.py` (`quick_192`, `standard_256`, `cinema_384`, 3-stage curriculum fractions, `extend_steps` & `force_stage` retraining config)
- [x] Implement `face_pipeline/training/augmentations.py` (elastic grid warp for Stage A, **synthetic directional shadow/highlight relighting**, warm/cool color temperature shifts, blur/JPEG compression matching, and pose/expression-balanced dataset sampler)
- [x] **Unit Tests** (`tests/test_training_augmentations.py`): Preset parameter sanity, elastic warp determinism & bounds, synthetic directional relighting spatial gradient verification, balanced cluster sampler distribution
- [x] **Smoke Test**: Run full augmentation pipeline on a batch of aligned crops + masks + priority maps
- [x] **Integration Test**: Load `dense_meta.json` dataset through the PyTorch `Dataset` / `DataLoader` and yield balanced `(src_batch, dst_batch)` tensors

### Subphase 8.2 — LIAE-UD Architecture, PatchGAN Discriminator, EMA & Multi-Loss Engine (`model.py`, `losses.py`)
- [x] Implement `face_pipeline/training/model.py` (`LIAEUDModel`: shared `Encoder`, `InterAB`, `InterB`, residual PixelShuffle `Decoder` with RGB + mask heads, `PatchGANDiscriminator`, and `ModelEMA`)
- [x] Implement `face_pipeline/training/losses.py` (Multi-Scale SSIM + L1 weighted by 3× Eye/Mouth priority mask, Mask BCE + Dice, VGG19 perceptual loss, Hinge PatchGAN loss, optional ArcFace identity cosine loss)
- [x] **Unit Tests** (`tests/test_liae_model.py`): Exact output shapes & gradient flow across `192`, `256`, and `384` resolutions, `ModelEMA` shadow weight convergence, finite loss computation across Stages A/B/C
- [x] **Smoke Test**: Execute forward + backward pass for generator & PatchGAN discriminator on CPU tensors at `192×192`
- [x] **Integration Test**: Verify `LIAEUDModel.swap(target_tensor)` using EMA weights produces valid `[0, 1]` RGB + `[0, 1]` mask outputs

### Subphase 8.3 — 3-Stage Progressive Trainer, Live Preview Grids & Resumable Retraining (`trainer.py`)
- [x] Implement `face_pipeline/training/trainer.py` (`LIAEUDTrainer` executing Stage A → Stage B → Stage C automatically, AMP mixed precision on CUDA, atomic `checkpoint.pt` saves, `metrics.jsonl` logging, 4-column live preview grid PNGs, and lightweight `inference.pt` export)
- [x] Implement seamless **Extend / Retrain Batch** resume (restoring model, EMA, discriminator, optimizers, step counter, and stage curriculum)
- [x] **Unit Tests** (`tests/test_liae_trainer.py`): Stage transition scheduler (`A → B → C`), preview grid image dimensions & layout, checkpoint atomic persistence
- [x] **Smoke Test**: Run a 3-step CPU micro-training run on synthetic dense facesets and verify `checkpoint.pt`, `metrics.jsonl`, `previews/step_*.png`, and `inference.pt`
- [x] **Integration Test**: Run Stage A→B→C micro-training (steps 0→6), then trigger an **Extend / Retrain batch** (steps 6→10, `force_stage="C"`), verifying continuous step counter, preserved optimizer state, and valid `inference.pt` export

---

## Phase 9: Full VFX Relighting & Multi-Band Compositor + `LIAEUDSwapperPlugin` (`face_pipeline/stage2/`)

### Subphase 9.1 — Spatial Directional Relighting, 3D LCT/SOT Color Transfer & Grain Matching (`vfx_compositor.py`)
- [x] Implement `apply_directional_relighting()` (edge-preserving guided/bilateral low-frequency luminance field transfer preserving left/right shadows & highlights)
- [x] Implement 3D `lct_color_transfer()` (full 3×3 RGB covariance matching) and `sot_color_transfer()` (Sliced Optimal Transport histogram transfer)
- [x] Implement `match_sensor_grain()` (measures target cheek/neck high-frequency noise variance and matches luminance grain on swapped crop)
- [x] **Unit Tests** (`tests/test_vfx_compositor.py`): Directional left-bright/right-dark shadow transfer accuracy, LCT covariance alignment, SOT histogram convergence, grain variance matching
- [x] **Smoke Test**: Apply directional relighting + LCT + grain match on synthetic shaded target & evenly-lit swapped crop
- [x] **Integration Test**: Verify zero NaN/clipping artifacts across extreme dark/bright/colored lighting pairs

### Subphase 9.2 — Multi-Band Laplacian Pyramid Blending, Poisson Cloning & Temporal Mask Smoothing (`vfx_compositor.py`)
- [x] Implement `laplacian_pyramid_blend()` (5-level Gaussian/Laplacian multi-band compositing preserving pores at center while blending lighting seamlessly at seam)
- [x] Implement optional `poisson_seamless_blend()` (`cv2.seamlessClone` wrapper with safe ROI bounds)
- [x] Implement `VFXCompositor` with mask erosion/dilation, feather blur, BiSeNet hair/glasses exclusion, and temporal EMA mask smoothing
- [x] **Unit Tests** (`tests/test_vfx_compositor.py`): Pyramid blend seam continuity vs. center sharpness, Poisson safe bounds near frame borders, temporal mask smoother jitter reduction
- [x] **Smoke Test**: Composite synthetic swapped crop onto full-res BGR frame under all 3 blend modes (`laplacian`, `poisson`, `feathered`)
- [x] **Integration Test**: Run `VFXCompositor` over a 10-frame moving sequence and verify temporal mask stability & background pixel preservation

### Subphase 9.3 — `LIAEUDSwapperPlugin`, Upgraded `Stage2Runner` & Sample-Frame Merge Previews (`liae_swapper.py`, `pipeline.py`)
- [x] Implement `face_pipeline/stage2/liae_swapper.py` (`@swapper_registry.register class LIAEUDSwapperPlugin(BaseFaceSwapper)` loading `inference.pt` with rigid-skull alignment & dual RGB+Mask output)
- [x] Upgrade `Stage2Runner` to integrate `VFXCompositor` for both V2 `LIAEUDSwapperPlugin` and V1 `inswapper_128` Fast Draft, enforce ≤ 5-minute trim window when set, and expose `render_sample_merge_previews()`
- [x] **Unit Tests** (`tests/test_liae_swapper_pipeline.py`): `SwapperRegistry.get("liae_ud")` lookup, trim-window frame slicing, `VFXBlendConfig` propagation
- [x] **Smoke Test**: Export `inference.pt` from a CPU micro-trained model, load via `LIAEUDSwapperPlugin`, and swap a single frame
- [x] **Integration Test**: End-to-end `Stage2Runner` using `LIAEUDSwapperPlugin` + `VFXCompositor` on synthetic video with trim window, verifying sample merge previews + final chunked MP4 with original audio preserved

---

## Phase 10: V2 FastAPI Training / Diversity / Merge-Tuner APIs & Colab Pro Worker Upgrade (`server/`, `notebooks/`)

### Subphase 10.1 — Worker Dispatch & CLI Commands for Dense Extraction, Training & Merge Preview (`worker.py`, `cli.py`)
- [ ] Wire `EXTRACT_DENSE_FACESET`, `TRAIN_LIAE_MODEL`, and `RENDER_MERGE_PREVIEW` into `PipelineWorker.execute_job()` and `AppState._run_local_job()`
- [ ] Add Typer CLI commands: `face-pipeline extract-dense`, `face-pipeline train`, and `face-pipeline merge-preview`
- [ ] **Unit Tests** (`tests/test_v2_worker_cli.py`): CLI `--help` & flag validation for new V2 commands, worker job dispatch routing
- [ ] **Smoke Test**: Run `face-pipeline train --help` and `face-pipeline extract-dense --help` inside `.venv`
- [ ] **Integration Test**: Enqueue `TRAIN_LIAE_MODEL` micro-job and run `PipelineWorker.run_once()` end-to-end

### Subphase 10.2 — FastAPI V2 Training, Source Diversity, Extend/Retrain & Merge Tuner Routes (`server/routes/training.py`)
- [ ] Implement `server/routes/training.py`:
  - `POST /api/projects/{id}/source-datasets` (multi-photo + optional short source video upload + `SourceDiversityReport`)
  - `GET/POST /api/projects/{id}/training/runs` & `POST /api/projects/{id}/training/runs/{run_id}/extend` (enforces ≤ 5-min duration/trim window, serves `metrics.jsonl` + live preview grid PNGs)
  - `POST /api/projects/{id}/merge-preview` (renders 6 tuned before/after sample frames with `VFXBlendConfig`)
- [ ] Wire `training_router` into `server/app.py`
- [ ] **Unit Tests** (`tests/test_api_v2_training.py`): 5-minute cap HTTP `400` enforcement (rejects >300s without trim, accepts valid ≤300s trim), diversity report response schema, extend-batch payload validation
- [ ] **Smoke Test**: Hit `/api/projects/{id}/training/runs` and `/api/projects/{id}/source-datasets` via FastAPI TestClient
- [ ] **Integration Test**: Full API flow: upload source dataset → inspect diversity audit → enqueue training run → extend/retrain batch → generate sample-frame merge previews

### Subphase 10.3 — Google Colab Pro PyTorch + MediaPipe + BiSeNet Notebook Upgrade (`notebooks/colab_worker.ipynb`)
- [ ] Update `notebooks/colab_worker.ipynb` Cell 2 & Cell 3 to verify CUDA PyTorch (`torch.cuda.is_available()`), `mediapipe`, `onnxruntime-gpu`, `ml_dtypes.float4_e2m1fn`, and pre-warm `face_landmarker` + `bisenet_resnet_34` in Drive `models_cache/`
- [ ] **Unit Tests** (`tests/test_colab_notebook.py`): Update notebook AST & capability assertions for PyTorch CUDA, MediaPipe, and BiSeNet verification
- [ ] **Smoke Test**: Validate notebook JSON (`nbformat` 4) and dry-run worker CLI `--once --device cpu`
- [ ] **Integration Test**: Verify Colab heartbeat + V2 capability check against FastAPI `/api/workspace`

---

## Phase 11: React V2 Neural Studio UI, Full Regression & Release Readiness (`web/`, `docs/`)

### Subphase 11.1 — Source Dataset Intake & Live Diversity Coverage Meter (`SourceDatasetPanel.tsx`)
- [ ] Implement `web/src/utils/v2Studio.ts` + Vitest tests (trim-window ≤ 300s math, diversity coverage scoring & missing-angle labels, VFX blend defaults)
- [ ] Implement `web/src/components/SourceDatasetPanel.tsx` (upload 20–50+ photos + optional short source clip, live Yaw/Pitch/Expression/Lighting coverage bars & actionable feedback)
- [ ] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [ ] **Smoke Test**: `npm run build` succeeds cleanly
- [ ] **Integration Test**: Verify source dataset upload & diversity report rendering contract against FastAPI

### Subphase 11.2 — Neural Training Studio & Live Preview Grid Monitor (`TrainingStudioPanel.tsx`)
- [ ] Implement `web/src/components/TrainingStudioPanel.tsx` (5-min trim window guard, `Quick 192` / `Standard 256` / `Cinema 384` preset cards, SVG loss curve chart, 4-column live preview grid step scrubber, and **Extend / Retrain Batch** button)
- [ ] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [ ] **Smoke Test**: `npm run build` succeeds cleanly
- [ ] **Integration Test**: Verify training run creation, live metrics/preview grid polling, and extend/retrain API round-trip

### Subphase 11.3 — Interactive Sample-Frame VFX Merge Tuner & V2 Studio Flow (`MergeTunerPanel.tsx`, `ReviewStudio.tsx`)
- [ ] Implement `web/src/components/MergeTunerPanel.tsx` (6-frame before/after viewer, Blend Mode `Laplacian`/`Poisson`/`Feathered`, Color Transfer `LCT`/`SOT`/`LAB`, Directional Relighting strength, Mask erosion/blur, BiSeNet hair/glasses toggle, Grain Match, subtle CodeFormer slider, and Final Render dispatch)
- [ ] Update `ReviewStudio.tsx` to promote the V2 3-step workflow (`1. Track Repair` → `2. Source & Train (V2)` → `3. Merge Tuner & Render`) with `inswapper_128` Fast Draft available as a secondary option
- [ ] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [ ] **Smoke Test**: Full `npm run build` succeeds with zero warnings/errors
- [ ] **Integration Test**: Verify live FastAPI serves compiled V2 `web/dist/` alongside all V2 training & merge-tuner endpoints

### Subphase 11.4 — Full V2 Automated Regression, End-to-End Micro-Train + VFX Render & Walkthrough
- [ ] Run full Python regression suite (`pytest -v tests/`) + `ruff check face_pipeline server tests` — 100% pass
- [ ] Run full frontend suite (`vitest run` + `tsc --noEmit` + `vite build`) — 0 errors
- [ ] Run automated V2 E2E verification: multi-shot ≤ 5-min video → Stage 1 → Dense 478-pt faceset → CPU LIAE-UD Stage A→B→C micro-train + Extend batch → Sample-Frame VFX Merge Previews → Final Swapped MP4 with audio preserved
- [ ] Update `docs/PRD.MD`, `docs/Architecture.MD`, `README.md`, and final `walkthrough.md` artifact
