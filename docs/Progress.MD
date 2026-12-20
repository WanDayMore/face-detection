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
