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
- [x] Wire `EXTRACT_DENSE_FACESET`, `TRAIN_LIAE_MODEL`, and `RENDER_MERGE_PREVIEW` into `PipelineWorker.execute_job()` and `AppState._run_local_job()`
- [x] Add Typer CLI commands: `face-pipeline extract-dense`, `face-pipeline train`, and `face-pipeline merge-preview`
- [x] **Unit Tests** (`tests/test_v2_worker_cli.py`): CLI `--help` & flag validation for new V2 commands, worker job dispatch routing
- [x] **Smoke Test**: Run `face-pipeline train --help` and `face-pipeline extract-dense --help` inside `.venv`
- [x] **Integration Test**: Enqueue `TRAIN_LIAE_MODEL` micro-job and run `PipelineWorker.run_once()` end-to-end

### Subphase 10.2 — FastAPI V2 Training, Source Diversity, Extend/Retrain & Merge Tuner Routes (`server/routes/training.py`)
- [x] Implement `server/routes/training.py`:
  - `POST /api/projects/{id}/source-datasets` (multi-photo + multiple source reference videos upload + `SourceDiversityReport`, plus `POST .../media` incremental append)
  - `GET/POST /api/projects/{id}/training/runs` & `POST /api/projects/{id}/training/runs/{run_id}/extend` (enforces ≤ 5-min duration/trim window, serves `metrics.jsonl` + live preview grid PNGs)
  - `POST /api/projects/{id}/merge-preview` (renders 6 tuned before/after sample frames with `VFXBlendConfig`)
- [x] Wire `training_router` into `server/app.py`
- [x] **Unit Tests** (`tests/test_api_v2_training.py`): 5-minute cap HTTP `400` enforcement (rejects >300s without trim, accepts valid ≤300s trim), diversity report response schema, extend-batch payload validation
- [x] **Smoke Test**: Hit `/api/projects/{id}/training/runs` and `/api/projects/{id}/source-datasets` via FastAPI TestClient
- [x] **Integration Test**: Full API flow: upload source dataset → inspect diversity audit → enqueue training run → extend/retrain batch → generate sample-frame merge previews

### Subphase 10.3 — Google Colab Pro PyTorch + MediaPipe + BiSeNet Notebook Upgrade (`notebooks/colab_worker.ipynb`)
- [x] Update `notebooks/colab_worker.ipynb` Cell 2 & Cell 3 to verify CUDA PyTorch (`torch.cuda.is_available()`), `mediapipe`, `onnxruntime-gpu`, `ml_dtypes.float4_e2m1fn`, and pre-warm `face_landmarker` + `bisenet_resnet_34` in Drive `models_cache/`
- [x] **Unit Tests** (`tests/test_colab_notebook.py`): Update notebook AST & capability assertions for PyTorch CUDA, MediaPipe, and BiSeNet verification
- [x] **Smoke Test**: Validate notebook JSON (`nbformat` 4) and dry-run worker CLI `--once --device cpu`
- [x] **Integration Test**: Verify Colab heartbeat + V2 capability check against FastAPI `/api/workspace`

---

## Phase 11: React V2 Neural Studio UI, Full Regression & Release Readiness (`web/`, `docs/`)

### Subphase 11.1 — Source Dataset Intake & Live Diversity Coverage Meter (`SourceDatasetPanel.tsx`)
- [x] Implement `web/src/utils/v2Studio.ts` + Vitest tests (trim-window ≤ 300s math, diversity coverage scoring & missing-angle labels, VFX blend defaults)
- [x] Implement `web/src/components/SourceDatasetPanel.tsx` (upload 20–50+ photos + multiple reference videos across folders, live Yaw/Pitch/Expression/Lighting coverage bars & actionable feedback)
- [x] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [x] **Smoke Test**: `npm run build` succeeds cleanly
- [x] **Integration Test**: Verify source dataset upload & diversity report rendering contract against FastAPI

### Subphase 11.2 — Neural Training Studio & Live Preview Grid Monitor (`TrainingStudioPanel.tsx`)
- [x] Implement `web/src/components/TrainingStudioPanel.tsx` (5-min trim window guard, preset cards, SVG loss curve chart, 4-column live preview grid step scrubber, and **Extend / Retrain Batch** button)
- [x] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [x] **Smoke Test**: `npm run build` succeeds cleanly
- [x] **Integration Test**: Verify training run creation, live metrics/preview grid polling, and extend/retrain API round-trip

### Subphase 11.3 — Interactive Sample-Frame VFX Merge Tuner & V2 Studio Flow (`MergeTunerPanel.tsx`, `ReviewStudio.tsx`)
- [x] Implement `web/src/components/MergeTunerPanel.tsx` (6-frame before/after viewer, Blend Mode `Laplacian`/`Poisson`/`Feathered`, Color Transfer `LCT`/`SOT`/`LAB`, Directional Relighting strength, Mask erosion/blur, BiSeNet hair/glasses toggle, Grain Match, subtle CodeFormer slider, and Final Render dispatch)
- [x] Update `ReviewStudio.tsx` to promote the V2 3-step workflow (`1. Track Repair` → `2. Source & Train` → `3. Merge Tuner & Render`) with `inswapper_128` Fast Draft available as a secondary option
- [x] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [x] **Smoke Test**: Full `npm run build` succeeds with zero warnings/errors
- [x] **Integration Test**: Verify live FastAPI serves compiled V2 `web/dist/` alongside all V2 training & merge-tuner endpoints

### Subphase 11.4 — Full V2 Automated Regression, End-to-End Micro-Train + VFX Render & Walkthrough
- [x] Run full Python regression suite (`pytest -v tests/`) + `ruff check face_pipeline server tests` — 100% pass
- [x] Run full frontend suite (`vitest run` + `tsc --noEmit` + `vite build`) — 0 errors
- [x] Run automated V2 E2E verification: multi-shot ≤ 5-min video → Stage 1 → Dense 478-pt faceset → CPU micro-train + Extend batch → Sample-Frame VFX Merge Previews → Final Swapped MP4 with audio preserved
- [x] Update `docs/PRD.MD`, `docs/Architecture.MD`, `README.md`, and `walkthrough.md` artifact

---

# V3 Upgrade: Real DeepFaceLab (`WF` Pretrained + `.dfm`), LaMa Jaw/Neck Shape Inpainting & Optical-Flow Temporal Stabilization

## Phase 12: V3 Model Registry (`LaMa` + Pretrained DFL WF Catalog), Schemas & PyTorch Trainer Removal (`face_pipeline/`)

### Subphase 12.1 — Model Registry (`lama_inpaint` + `DFL_PRETRAINED_SPECS`) & Lean Packaging (`registry.py`, `pyproject.toml`)
- [x] Update `pyproject.toml` to remove heavy local `torch`/`torchvision` requirement from main env (DFL TensorFlow 2.15 runs strictly inside Colab's isolated `dfl` Micromamba env)
- [x] Register `lama_inpaint` (`lama_fp32.onnx`, `Carve/LaMa-ONNX`) in `MODEL_SPECS`
- [x] Add `DFL_PRETRAINED_SPECS` (`dfl_wf_224_fast`, `dfl_wf_256_rtm`, `dfl_wf_320_cinema`) + `ModelRegistry.list_dfl_pretrained()` (catalog + custom Drive drop-in folders under `models_cache/dfl_pretrained/`) and `ensure_dfl_pretrained()`
- [x] **Unit Tests** (`tests/test_v3_dfl_registry.py`): `lama_inpaint` registry entry, `DFL_PRETRAINED_SPECS` lookup, custom drop-in folder discovery, zip extraction atomicity
- [x] **Smoke Test**: Instantiate `ModelRegistry` on temp workspace and inspect `status()` + `list_dfl_pretrained()`
- [x] **Integration Test**: Mocked zip download & extraction into `models_cache/dfl_pretrained/<key>/` with idempotent cache reuse

### Subphase 12.2 — V3 DFL & VFX Schemas + Clean Removal of From-Scratch PyTorch `LIAE-UD` (`schemas.py`, `workspace.py`)
- [x] Update `TrainingConfig` for Real DFL SAEHD (`pretrained_model`, `face_type`, `archi`, `resolution`, `eyes_mouth_prio`, `uniform_yaw`, `true_face_power`, `gan_power`, `ct_mode`, `use_xseg`, `extend_steps`, `force_stage`)
- [x] Update `TrainingRunMeta` (`dfm_rel_path`, `pretrained_model`) and `VFXBlendConfig` (`jaw_inpaint_enabled`, `jaw_inpaint_dilate_px`, `temporal_deflicker_strength`, `temporal_color_stabilize`)
- [x] Switch `JobType` from `TRAIN_LIAE_MODEL` to `TRAIN_DFL_MODEL` (`train_dfl_model`)
- [x] Remove obsolete native PyTorch `face_pipeline/training/*`, `face_pipeline/stage2/liae_swapper.py`, and PyTorch-only unit tests
- [x] **Unit Tests** (`tests/test_v3_dfl_registry.py`): V3 `TrainingConfig`, `VFXBlendConfig`, `TrainingRunMeta`, and `JobSpec` serialization & validation bounds
- [x] **Smoke Test**: Verify clean package import (`import face_pipeline, server.app`) with zero `torch` imports remaining
- [x] **Integration Test**: Round-trip `TrainingRunMeta` & `JobSpec` persistence via `WorkspaceManager` and `JobQueue`

---

## Phase 13: Real DeepFaceLab Integration Package (`face_pipeline/dfl/`)

### Subphase 13.1 — DFL Whole-Face Presets & Multi-Video/Track Workspace Exporter (`presets.py`, `exporter.py`)
- [x] Implement `face_pipeline/dfl/presets.py` (`DFL_PRESETS` for `dfl_wf_224_fast`, `dfl_wf_256_rtm`, `dfl_wf_320_cinema`, plus Stage A → B → C SAEHD option builder)
- [x] Implement `face_pipeline/dfl/exporter.py` preparing real DFL `data_src/raw/` (all source photos + multi-video extracted frames) and `data_dst/raw/` (verified Stage 1 Track ID frames within ≤ 5-min `TrimWindow`), invoking DFL `extract --face-type whole_face` + `xseg apply` inside the isolated `dfl` env
- [x] **Unit Tests** (`tests/test_dfl_runner.py`): Stage A/B/C SAEHD option schedule (`random_warp`, `eyes_mouth_prio`, `true_face_power`, `gan_power`), `data_src`/`data_dst` frame staging respecting `track_edits.json` and `TrimWindow`
- [x] **Smoke Test**: Export a synthetic multi-video source dataset + tracked target video into `dfl_workspace/data_{src,dst}/raw/`
- [x] **Integration Test**: Verify exporter command invocation contract against a stubbed DFL CLI runner & atomic `export_manifest.json` output

### Subphase 13.2 — Headless DFL SAEHD Driver & `DFLTrainerRunner` (`dfl_headless_driver.py`, `runner.py`)
- [x] Implement `face_pipeline/dfl/dfl_headless_driver.py` (standalone TF 2.15 / NumPy 1.26 shimmed script run inside Colab's isolated `dfl` Micromamba env: copies pretrained WF weights on fresh run, drives SAEHD non-interactively across Stages A→B→C, saves live 4-column preview PNGs + `metrics.jsonl`, and exports atomic `model.dfm` via `export_dfm()`)
- [x] Implement `face_pipeline/dfl/runner.py` (`DFLTrainerRunner`: discovers isolated `dfl` Python binary, provisions pretrained WF base model, streams live `metrics.jsonl` progress to `JobQueue`, and supports unlimited **Extend / Retrain** batches resuming existing `dfl_workspace/model/`)
- [x] **Unit Tests** (`tests/test_dfl_runner.py`): Driver script AST validity, `dfl` Python discovery (`FACE_PIPELINE_DFL_PYTHON`), progress/metrics log parsing, Extend/Retrain step calculation
- [x] **Smoke Test**: Execute `DFLTrainerRunner` with a mocked headless driver emitting `metrics.jsonl`, `previews/step_*.png`, and a valid synthetic `.dfm` ONNX file
- [x] **Integration Test**: Run initial DFL training job (steps 0→1000) followed by an **Extend / Retrain** batch (steps 1000→2000, `force_stage="C"`), verifying preserved workspace state, continuous metrics, and updated `model.dfm`

---

## Phase 14: `DFMSwapperPlugin`, `LaMaInpainter` (Face-Shape Editing) & `OpticalFlowTemporalStabilizer` (`face_pipeline/stage2/`)

### Subphase 14.1 — DeepFaceLive `.dfm` ONNX Swapper Plugin (`dfm_swapper.py`)
- [x] Extend `SwapperResult` in `face_pipeline/stage2/base.py` with `target_mask: np.ndarray | None = None` (`out_face_mask` alongside `pred_mask` = `out_celeb_face_mask`)
- [x] Implement `face_pipeline/stage2/dfm_swapper.py` (`@swapper_registry.register class DFMSwapperPlugin(BaseFaceSwapper)`, `name="dfm"`, auto-detecting `NHWC`/`NCHW` & resolution from `in_face`, DFL Whole-Face alignment, BGR float32 `[0, 1]` I/O, optional AMP `morph_value`, dual `pred_mask` + `target_mask` outputs)
- [x] **Unit Tests** (`tests/test_dfm_inpaint_temporal.py`): `SwapperRegistry.get("dfm")` lookup, NHWC & NCHW synthetic `.dfm` ONNX graph inference, exact output shapes and `[0, 1]` mask bounds
- [x] **Smoke Test**: Build a synthetic ONNX `.dfm` file via `onnx.helper`, load with `DFMSwapperPlugin`, and swap a single BGR frame
- [x] **Integration Test**: Verify `DFMSwapperPlugin` integrates with `Stage2Runner.render_sample_merge_previews()` using both 478-pt rigid-skull WF alignment and 5-pt fallback

### Subphase 14.2 — `LaMa` Neural Jaw/Neck Silhouette Inpainting (`inpainting.py`, `vfx_compositor.py`)
- [x] Implement `face_pipeline/stage2/inpainting.py` (`LaMaInpainter` loading `lama_fp32.onnx` with clean `cv2.INPAINT_TELEA` offline fallback, plus `compute_exposed_jaw_mask(target_mask, celeb_mask, dilate_px)` isolating the lower-jaw/chin silhouette delta)
- [x] Integrate `LaMaInpainter` into `VFXCompositor.composite()` to inpaint protruding target jaw/chin pixels on `bg_roi` *before* multi-band Laplacian/Poisson compositing whenever `jaw_inpaint_enabled=True`
- [x] **Unit Tests** (`tests/test_dfm_inpaint_temporal.py`): `compute_exposed_jaw_mask()` isolates narrower/pointed source chin delta while protecting eyes/forehead, `LaMaInpainter` mocked ONNX + OpenCV fallback remove target jaw strip cleanly
- [x] **Smoke Test**: Composite a synthetic narrower pointed-chin swap onto a wider-jawed target frame and verify zero "double-chin / ghost-jaw" ring outside `celeb_mask`
- [x] **Integration Test**: Verify `VFXCompositor` with `LaMaInpainter` produces zero NaN/border artifacts across all 3 blend modes (`laplacian`, `poisson`, `feathered`)

### Subphase 14.3 — Optical-Flow Temporal Deflicker & Skin-Tone Color Stabilizer (`temporal_stabilizer.py`, `pipeline.py`)
- [x] Implement `face_pipeline/stage2/temporal_stabilizer.py` (`OpticalFlowTemporalStabilizer` using `cv2.DISOpticalFlow` dense flow warp + occlusion/rapid-motion confidence gating to prevent blink/speech ghosting + per-track EMA LAB skin-tone color stabilizer + automatic scene-cut reset)
- [x] Wire `OpticalFlowTemporalStabilizer` and `LaMaInpainter` into `Stage2Runner.run()` (passing Stage 1 `is_scene_cut` flags into the stabilizer)
- [x] **Unit Tests** (`tests/test_dfm_inpaint_temporal.py`): Flicker variance reduction on 10-frame alternating-brightness moving sequence, anti-ghosting preservation on sudden mouth/eye change, exact reset on `is_scene_cut=True`
- [x] **Smoke Test**: Run `OpticalFlowTemporalStabilizer` over a 10-frame synthetic BGR sequence and verify background pixels remain untouched
- [x] **Integration Test**: End-to-end `Stage2Runner.run()` with synthetic `.dfm` + `LaMaInpainter` + `OpticalFlowTemporalStabilizer` + `TrimWindow`, verifying output MP4 frame count and preserved trimmed audio

---

## Phase 15: V3 Worker/CLI Dispatch, FastAPI DFL Routes & Colab Isolated Micromamba Upgrade (`server/`, `notebooks/`)

### Subphase 15.1 — Worker Dispatch, CLI & FastAPI V3 Routes (`worker.py`, `cli.py`, `training.py`, `workspace.py`)
- [x] Update `execute_pipeline_job()` in `face_pipeline/worker.py` and `face-pipeline train` in `face_pipeline/cli.py` to dispatch `TRAIN_DFL_MODEL` to `DFLTrainerRunner`
- [x] Expose `dfl_pretrained` catalog & custom drop-in folders in `GET /api/workspace` and `GET /api/workspace/dfl-pretrained`
- [x] Update `server/routes/training.py` (`POST /training/runs`, `POST /training/runs/{run_id}/extend`, `POST /merge-preview`) for DFL SAEHD configs, `.dfm` assignments, and V3 `VFXBlendConfig`
- [x] **Unit Tests** (`tests/test_v2_worker_cli.py`, `tests/test_api_v2_training.py`): CLI `--help` flags, `/api/workspace` `dfl_pretrained` payload, 5-min cap HTTP `400` enforcement, DFL run creation & extend payload validation
- [x] **Smoke Test**: Run `face-pipeline train --help` and `face-pipeline models status` inside `.venv`
- [x] **Integration Test**: Full FastAPI V3 flow: upload multi-video source dataset → create DFL run → extend batch → sync `.dfm` + LaMa merge previews

### Subphase 15.2 — Google Colab Pro Isolated Micromamba DFL Notebook (`notebooks/colab_worker.ipynb`)
- [x] Upgrade `notebooks/colab_worker.ipynb` Cell 2 to install lean `face_pipeline[colab]` (ONNX-GPU + MediaPipe) in main env **and** provision isolated Micromamba `dfl` env (`python=3.10`, `tensorflow[and-cuda]==2.15.1`, `numpy<2.0`) + clone `iperov/DeepFaceLab` + verify `tf.config.list_physical_devices('GPU')`
- [x] Upgrade Cell 3 to pre-warm `face_landmarker`, `bisenet_resnet_34`, `face_occluder`, `lama_inpaint`, `inswapper_128`, and optional `PREWARM_DFL_BASE = 'dfl_wf_256_rtm'` in Drive `models_cache/`
- [x] **Unit Tests** (`tests/test_colab_notebook.py`): Assert `nbformat` 4, valid Python AST on every cell, `micromamba`, `tensorflow`, `DeepFaceLab`, `lama_inpaint`, `FACE_PIPELINE_DFL_PYTHON`, `float4_e2m1fn`, and `onnxruntime-gpu`
- [x] **Smoke Test**: Dry-run `face-pipeline worker --once --device cpu` locally
- [x] **Integration Test**: Verify Colab heartbeat + `/api/workspace` reporting `dfm` & `inswapper_128` backends + `dfl_pretrained` catalog

---

## Phase 16: React V3 DFL & VFX Studio UI, Full Regression & Release Readiness (`web/`, `docs/`)

### Subphase 16.1 — V3 Types, API Client, DFL Training Studio & Merge Tuner UI (`web/src/`)
- [x] Update `web/src/types.ts`, `web/src/api/client.ts`, `web/src/utils/v2Studio.ts` + Vitest tests for DFL WF presets (`DFL WF 224 Fast`, `DFL WF 256 RTM`, `DFL WF 320 Cinema`), `dfl_pretrained` selector, and V3 VFX defaults (`jaw_inpaint_enabled`, `temporal_deflicker_strength`, `temporal_color_stabilize`)
- [x] Update `TrainingStudioPanel.tsx` with Pretrained Whole-Face Base Model selector (catalog + custom Drive drop-in), SAEHD toggles (`True Face Power`, `GAN Power`, `Eyes & Mouth Priority`, `Uniform Yaw`), live loss curve, 4-column DFL preview scrubber, and Extend/Retrain batch
- [x] Update `MergeTunerPanel.tsx`, `ReviewStudio.tsx`, and `JobMonitorDrawer.tsx` to select exported `.dfm` models (`trained_backend="dfm"`), expose **LaMa Jaw/Neck Shape Inpainting** + **Optical-Flow Temporal Deflicker** + **Skin-Tone Stabilizer** sliders, and keep `inswapper_128` as Fast Draft
- [x] **Unit / Type Tests**: `vitest run` + `npx tsc --noEmit`
- [x] **Smoke Test**: `npm run build` succeeds cleanly into `web/dist/`
- [x] **Integration Test**: Verify FastAPI serves compiled V3 `web/dist/` alongside all V3 DFL & Merge Tuner APIs

### Subphase 16.2 — Full V3 Automated Regression, Synthetic `.dfm` E2E Pipeline & Docs Update (`tests/test_v3_e2e.py`, `docs/`)
- [x] Implement & pass `tests/test_v3_e2e.py`: ≤ 5-min video → Stage 1 → Multi-video Source Diversity Audit → DFL Training (mocked headless driver emitting real ONNX `.dfm`) → Extend batch → Merge Previews (`.dfm` + LaMa Jaw Inpaint) → Final Swapped MP4 (Optical-Flow Temporal Deflicker + preserved audio + HTTP 206 streaming)
- [x] Run full Python regression suite (`pytest -v tests/`) + `ruff check face_pipeline server tests` — 100% pass, 0 errors
- [x] Run full frontend suite (`vitest run` + `tsc --noEmit` + `vite build`) — 0 errors
- [x] Update `docs/PRD.MD`, `docs/Architecture.MD`, `README.md`, and final `walkthrough.md` artifact

---

## Phase 17: Full-Pipeline GPU Utilization, Local NVMe Scratchpad & Async Encoding Optimization (`face_pipeline/`, `notebooks/`)

### Subphase 17.1 — Local NVMe Scratchpad, Async Drive Sync & ONNX CUDA Tuning (`scratch.py`, `config.py`)
- [x] Implement `face_pipeline/storage/scratch.py` (`resolve_scratch_root`, `stage_file_to_scratch`, `AsyncDriveSyncer` with atomic Drive sync & zero-copy local SSD pass-through)
- [x] Add `create_onnx_session()` (graph opt `ORT_ENABLE_ALL`, CUDA arena & cuDNN heuristic tuning) and `detect_gpu_vram_mb()` to `face_pipeline/config.py`, and wire `create_onnx_session()` across all ONNX model loaders (`dfm_swapper`, `inpainting`, `parser`, `blending`, `inswapper`, `enhancer`)
- [x] **Unit Tests** (`tests/test_gpu_async_pipeline.py`): `resolve_scratch_root`, `stage_file_to_scratch`, `AsyncDriveSyncer`, and `create_onnx_session`
- [x] **Smoke Test**: Run `AsyncDriveSyncer` directory & file sync to temp Drive dir with atomic replacement
- [x] **Integration Test**: Verify all ONNX plugins load cleanly via `create_onnx_session()`

### Subphase 17.2 — Smart 3-Tier Auto-Encoder & Async Bounded Video Writer/Reader (`writer.py`, `reader.py`)
- [x] Upgrade `ChunkedVideoWriter` with Tier 1 PyAV `h264_nvenc` → Tier 2 system `ffmpeg` `h264_nvenc` pipe → Tier 3 all-core multi-threaded `libx264` (`thread_type="AUTO"`, `thread_count=cpu_count`, `preset="fast"`)
- [x] Implement `AsyncVideoWriter` (bounded background encoder thread, deterministic exception propagation, optional NVMe-to-Drive atomic flush) and `iter_video_frames_prefetched` (bounded decode thread)
- [x] **Unit / Smoke / Integration Tests** (`tests/test_gpu_async_pipeline.py`): Multi-threaded `libx264`, mocked system FFmpeg NVENC tier, `AsyncVideoWriter` frame parity & error propagation, `iter_video_frames_prefetched` order parity & early-stop cleanup

### Subphase 17.3 — 4-Stage Async Stage 2 Pipeline & 3-Stage Async Stage 1 Pipeline (`vfx_compositor.py`, `stage2/pipeline.py`, `stage1/pipeline.py`)
- [x] Split `VFXCompositor` GPU masking/inpainting from GIL-free parallel CPU VFX blending (`prepare_gpu_stage` + `composite_cpu_stage`) while keeping `composite()` 100% backward-compatible
- [x] Upgrade `Stage2Runner.run()` to bounded 4-stage async pipeline (`Prefetch Decode → GPU Inference → Parallel CPU VFX Pool → In-Order Temporal Stabilizer → Async Encoder`) with local NVMe scratchpad staging
- [x] Upgrade `Stage1Runner.run()` & `render_annotated_qa_video()` to use prefetched decode, `AsyncVideoWriter`, and NVMe scratchpad
- [x] **Integration Tests** (`tests/test_gpu_async_pipeline.py`): End-to-end async Stage 1 & Stage 2 runs with scratchpad enabled verifying exact frame counts, FIFO ordering, trimmed audio, and Drive chunk sync

### Subphase 17.4 — DFL VRAM Batch Auto-Scaling, Parallel NVMe Staging & Async Checkpoint Sync (`dfl/`, `colab_worker.ipynb`)
- [x] Add `auto_scale_dfl_batch_size()` in `face_pipeline/dfl/presets.py` (T4 16GB / L4 24GB / A100 40–80GB)
- [x] Upgrade `face_pipeline/dfl/exporter.py` for NVMe workspace staging and parallel JPEG frame writing
- [x] Upgrade `dfl_headless_driver.py` (`TF_FORCE_GPU_ALLOW_GROWTH`, `TF_GPU_THREAD_MODE=gpu_private`, non-blocking background Drive checkpoint/preview/`.dfm` sync) and `DFLTrainerRunner` (NVMe re-hydration on Extend/Retrain + VRAM auto-scaling)
- [x] Update `notebooks/colab_worker.ipynb` Cell 4 to export `FACE_PIPELINE_SCRATCH_DIR` and log GPU VRAM / NVENC status
- [x] **Unit / Integration / Regression Tests**: Verify DFL VRAM scaling, NVMe train + Extend resume after fresh scratch, full `pytest -v tests/`, and `ruff check` (0 errors)

---

## Phase 18: Rich Stage 1 Multi-Modal Annotations, Observational Analytics & Dedicated Classifications UI (`face_pipeline/stage1/`, `server/`, `web/`)

### Subphase 18.1 — Stage 1 Model Registry, Colab Pre-Warm, Config & Observational Schemas (`registry.py`, `config.py`, `schemas.py`, `workspace.py`, `colab_worker.ipynb`)
- [x] Register optional `stage1` models (`fairface`, `pose_landmarker`, `hand_landmarker`, `nudenet_detector`, `clothes_segmenter`) in `face_pipeline/models/registry.py` and add pre-warm keys to `notebooks/colab_worker.ipynb`
- [x] Extend `Stage1Config` in `face_pipeline/config.py` with toggles and `scene_analysis_interval` / `demographics_interval` cadence settings
- [x] Add `FaceDemographics`, `BodyPartAnnotation`, `ClothingAnnotation`, `AttireObservation`, `AttireSpan`, `BodyPartSummaryStat`, `ClothingSummaryStat`, `TrackObservationProfile`, `TagOccurrenceSpan`, and `ProjectObservationsReport` to `face_pipeline/storage/schemas.py` (extending `FrameDetection`, `FrameRecord`, `TrackSummary`, `ChunkCheckpoint`, and `WorkspaceManager`)
- [x] **Unit Tests** (`tests/test_stage1_rich_annotations.py`): Backward-compatible JSONL round-trip of legacy & enriched `FrameRecord`s, `ProjectObservationsReport` schema validation, `ModelRegistry` spec integrity
- [x] **Smoke Test**: Load legacy `FrameRecord` JSON without new keys and confirm zero validation errors
- [x] **Integration Test**: `WorkspaceManager.save_observations_report()` / `load_observations_report()` atomic persistence round-trip

### Subphase 18.2 — 106-pt Dense Landmarks & Frontality-Weighted Demographic Classifier (`detector.py`, `demographics.py`)
- [x] Extend `InsightFaceDetector` (`face_pipeline/stage1/detector.py`) to load `landmark_2d_106` & `genderage` from `buffalo_l`, extracting `kps_106` (`106×2`) per face and numeric age/gender
- [x] Implement `face_pipeline/stage1/demographics.py` (`FairFaceClassifier` 7-class apparent race/ethnicity + gender + 9-bucket age probabilities fused with `genderage.onnx`, plus `TrackDemographicsAggregator` frontality-weighted probability voting & checkpoint serialization)
- [x] **Unit Tests** (`tests/test_stage1_rich_annotations.py`): `106-pt` extraction fallback & shape `(106, 2)`, `TrackDemographicsAggregator` frontality weighting (outlier profile frames do not flip frontal gender/age/race), checkpoint export/restore
- [x] **Smoke Test**: Run `FairFaceClassifier` against a synthetic ONNX graph and verify normalized probability distributions
- [x] **Integration Test**: Multi-frame per-track demographic convergence across simulated checkpoint resume

### Subphase 18.3 — Body-Part (`hands`, `stomach`, `feet`), Apparel (`clothes`) & Observational Attire (`clothed`/`naked`) Analyzers (`body_scene_analyzer.py`)
- [x] Implement `PoseAndHandsAnalyzer` (MediaPipe `PoseLandmarker` + `HandLandmarker` extracting `hands` + 21-pt skeleton, `stomach`, `torso`, and `feet` boxes + pose-head-to-face `Track ID` association)
- [x] Implement `ClothesSegmenter` (`segformer_b2_clothes.onnx` 18-class human parsing → apparel boxes, scores, area ratios, and track association)
- [x] Implement `NudeNetObservationalAnalyzer` (`nudenet_640m.onnx` YOLOv8 ONNX + NMS enriching `stomach`/`feet` covered vs. exposed tags and deriving strictly observational `clothed` / `partially_clothed` / `naked` classifications) and `BodySceneAnalyzer` keyframe stride cache
- [x] **Unit Tests** (`tests/test_stage1_rich_annotations.py`): Pose-to-stomach/hand/foot box geometry, face-to-pose `Track ID` matching, 18-class apparel mask-to-bbox extraction, YOLOv8 NMS + `clothed`/`partially_clothed`/`naked` rule matrix, keyframe carry-forward & scene-cut reset
- [x] **Smoke Test**: Run `BodySceneAnalyzer` across a 6-frame synthetic sequence with `scene_analysis_interval=3`
- [x] **Integration Test**: Verify unassigned body/attire observations are preserved even on frames with zero visible faces

### Subphase 18.4 — Observations Report Builder, Stage 1 Pipeline, QA Renderer & FastAPI Routes (`observations.py`, `edits.py`, `pipeline.py`, `server/routes/tracks.py`)
- [x] Implement `face_pipeline/stage1/observations.py` (`build_observations_report_from_chunks` producing per-track dossiers, contiguous `AttireSpan`s, body exposure stats, wardrobe tables, and searchable `tag_index`)
- [x] Update `TrackResolver` & `build_tracks_index_from_chunks` (`edits.py`) to remap `track_id` on `body_parts`, `clothes`, and `attire` across non-destructive `merge`/`split`/`reassign_range` edits
- [x] Wire 106-pt landmarks, demographics, `BodySceneAnalyzer`, `observations.json`, and upgraded `draw_frame_annotations()` (106-pt polylines, demographic pills, body/clothes boxes, observational HUD) into `Stage1Runner` (`pipeline.py`)
- [x] Expose `GET /api/projects/{project_id}/tracks/observations` in `server/routes/tracks.py` (rebuilding automatically on track edits/undo)
- [x] **Unit / Smoke / Integration Tests** (`tests/test_stage1_rich_annotations.py`): `draw_frame_annotations` rendering all layers without shape/dtype mutation, `TrackResolver` merge/split propagation to `ProjectObservationsReport`, FastAPI `/tracks/observations` endpoint, and **strict verification that Stage 2 & DFL exporter ignore all observational tags**

### Subphase 18.5 — Dedicated React `ClassificationsPanel` UI, Timeline Observation Lane & Live Canvas Layer Toggles (`web/src/`)
- [x] Update `web/src/types.ts` and `web/src/api/client.ts` (`getObservations`)
- [x] Build dedicated `web/src/components/ClassificationsPanel.tsx` (`Subject Profiles` dossier with probability bars + clickable `AttireSpan`s + Body Exposure Matrix + Wardrobe Inventory, `Live Frame Inspector`, `Tag & Attire Explorer`, and JSON export)
- [x] Upgrade `MultiTrackTimeline.tsx` (Scene Attire Observation Lane), `VideoCanvasPlayer.tsx` (6 independent overlay layer toggles + 106-pt contour & body/clothes/HUD canvas rendering), `TrackInspectorPanel.tsx` (summary chips + jump to full classification), and `ReviewStudio.tsx`
- [x] **Unit / Type / Build Tests**: `vitest run` (`web/src/utils/__tests__/classifications.test.ts`), `npx tsc --noEmit`, `npm run build`, full Python `pytest -v tests/` & `ruff check` (0 errors), and update `walkthrough.md`
