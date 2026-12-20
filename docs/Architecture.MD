# Technical Architecture: Hybrid Face Detection, Re-ID Tracking & Modular Face-Swapping Platform

## 1. High-Level Topology

The system separates **interactive human-in-the-loop control** (running locally on Windows CPU + Node.js) from **heavy GPU inference** (running on Google Colab Pro), coordinated through a **Drive-safe file workspace**.

```mermaid
flowchart LR
    subgraph Local["Local PC (Windows — CPU Only)"]
        Web["React + Vite + Tailwind UI\n(Video Player, Canvas Overlay,\nMulti-Track Timeline, Repair Tools)"]
        API["FastAPI Control Plane\n(REST, HTTP Range Stream, SSE)"]
        LocalExec["Local CPU Runner\n(Optional Smoke Tests)"]
        Web <--> API
        API --> LocalExec
    end

    subgraph Sync["Shared Workspace (Google Drive for Desktop / Local Dir)"]
        Models["models_cache/"]
        Jobs["jobs/{pending,running,completed,failed}/"]
        Workers["workers/<worker_id>.json"]
        Projects["projects/<project_id>/"]
    end

    subgraph Cloud["Google Colab Pro (CUDA GPU)"]
        Notebook["notebooks/colab_worker.ipynb"]
        Worker["face_pipeline.worker\n(Polling Loop + Heartbeat + Resumable Chunks)"]
        Notebook --> Worker
    end

    API <--> Sync
    LocalExec <--> Sync
    Worker <--> Sync
```

---

## 2. Shared Workspace Layout & Drive-Safe Storage

Because Google Drive for Desktop syncs individual files asynchronously, **SQLite databases are avoided** for shared state. All coordination uses:
1. **Atomic JSON writes**: Write to `<target>.tmp.<uuid>` in the same directory, flush/fsync, then `os.replace()` to the final path.
2. **Immutable chunk files**: Detection chunks (`chunk_0000.jsonl`) and video chunks (`swap_0000.mp4`) are written once per completed chunk and never edited in place.
3. **Declarative overlays**: User edits are stored in `edits/track_edits.json` and compiled dynamically over immutable Stage 1 chunks.

```text
<workspace_root>/
├── workspace_config.json
├── models_cache/
│   ├── insightface/models/buffalo_l/
│   ├── inswapper_128.onnx
│   ├── GFPGANv1.4.onnx
│   ├── codeformer.onnx
│   └── face_occluder.onnx
├── workers/
│   └── colab-gpu-01.json                 # Worker heartbeat (timestamp, GPU name, current job)
├── jobs/
│   ├── pending/<job_id>.json
│   ├── running/<job_id>.json             # Updated periodically with progress & chunk index
│   ├── completed/<job_id>.json
│   └── failed/<job_id>.json
└── projects/
    └── <project_id>/
        ├── project.json                  # Video probe metadata, settings, pipeline state
        ├── source/
        │   ├── input.<ext>               # Source video (or external path pointer)
        │   └── references/
        │       └── <ref_set_id>/
        │           ├── meta.json         # Per-photo face quality & fusion stats
        │           └── *.jpg / *.png
        ├── stage1/
        │   ├── checkpoint.json           # Last completed chunk + serializable tracker state
        │   ├── chunks/
        │   │   ├── chunk_0000.jsonl      # One JSON record per frame in chunk
        │   │   └── chunk_0001.jsonl
        │   ├── tracks_index.json         # Aggregated TrackSummary list, spans, jump markers
        │   ├── thumbnails/
        │   │   └── track_<id>_best.jpg
        │   ├── qa_chunks/                # Resumable annotated QA MP4 segments
        │   └── annotated_qa.mp4          # Final concatenated QA video with original audio
        ├── edits/
        │   └── track_edits.json          # Ordered undoable TrackEditOp list
        ├── facesets/
        │   └── track_<id>/               # Stage 2B aligned crops + landmarks.json + masks
        └── stage2/
            ├── checkpoint.json           # Last completed swap chunk
            ├── chunks/
            │   └── swap_0000.mp4
            └── output_swapped.mp4        # Final concatenated swapped video + original audio
```

---

## 3. Data Schemas

### 3.1 Frame Detection Record (`stage1/chunks/chunk_NNNN.jsonl`)
Each line represents one frame:
```json
{
  "frame_idx": 142,
  "pts_sec": 4.738,
  "is_scene_cut": false,
  "faces": [
    {
      "track_id": 1,
      "bbox": [412.5, 118.2, 628.0, 394.6],
      "det_score": 0.964,
      "kps": [[470.1, 215.4], [568.3, 214.8], [520.0, 265.2], [482.4, 326.0], [559.1, 324.9]],
      "reid_sim": 0.891,
      "has_embedding": true
    }
  ]
}
```

### 3.2 Track Edits Overlay (`edits/track_edits.json`)
```json
{
  "version": 1,
  "operations": [
    { "id": "op_01", "op": "merge", "source_track_ids": [3], "target_track_id": 1 },
    { "id": "op_02", "op": "rename", "track_id": 1, "label": "Host" },
    { "id": "op_03", "op": "ignore", "track_id": 4, "ignored": true },
    { "id": "op_04", "op": "split", "track_id": 2, "at_frame": 5400, "new_track_id": 5 },
    { "id": "op_05", "op": "reassign_range", "source_track_id": 1, "start_frame": 820, "end_frame": 890, "target_track_id": 2 }
  ]
}
```

---

## 4. Core CV Pipeline Internals

### 4.1 Video Streaming & Chunking (`face_pipeline/video/`)
- Built on **PyAV (`av`)**, which ships bundled FFmpeg libraries across Windows and Linux/Colab.
- **Chunk Size**: Configurable `chunk_frames` (default `4500` frames ≈ 2.5 minutes at 30fps, or `9000` frames ≈ 5 minutes).
- **Resumable Encoding**: Each chunk writes an independent H.264 MP4 segment (using `h264_nvenc` when CUDA GPU is available and encoder initializes cleanly, otherwise `libx264` with `crf=18`). Upon final chunk completion, PyAV concatenates all chunk video streams losslessly (packet remuxing without re-encoding) and copies the original audio stream from the source container.

### 4.2 Stage 1: Detection & Smart Re-ID Tracker (`face_pipeline/stage1/`)
1. **Per-Frame Detection**: `SCRFD-10G` (`buffalo_l`) detects all faces above `det_thresh` (default `0.45`) and `min_face_size` (default `32px`), yielding bounding boxes and 5-point landmarks.
2. **Scene Cut Detection**: Fast HSV histogram correlation + downscaled luma frame-diff detects hard shot boundaries. On a scene cut, Kalman motion predictions are invalidated so the tracker relies purely on ArcFace Re-ID similarity.
3. **Selective ArcFace Embedding Extraction**:
   - Running `w600k_r50` on every frame is unnecessary when motion IoU is unambiguous.
   - Embeddings are extracted only on: **(a)** newly appeared faces, **(b)** scene-cut frames, **(c)** every `reid_interval` frames (default `15`), **(d)** low IoU / overlapping face ambiguity, or **(e)** low detection confidence.
4. **Two-Stage Hungarian Association**:
   - **Pass 1 (Motion + Appearance)**: High-confidence detections match active tracks via combined IoU + cosine similarity (when embedding available) using `scipy.optimize.linear_sum_assignment`.
   - **Pass 2 (Re-ID Recovery)**: Unmatched detections are compared via ArcFace cosine similarity against the rolling **Track Gallery** of *all* known tracks (including dormant tracks that left the frame minutes/hours earlier!). Each track retains up to `20` top quality-scored L2-normalized embeddings (`quality = det_score * sqrt(area) * frontality`). If max/top-3 cosine similarity ≥ `reid_threshold` (default `0.42`), the original Track ID is restored; otherwise a new Track ID is born.
5. **Primary vs. Minor Ranking**:
   - After all chunks finish, tracks are ranked by `frame_count * median_box_area * mean_det_score`.
   - The top `expected_primary_faces` (default `2`) tracks above a minimum presence threshold are marked `role = "primary"`; all others are marked `role = "minor"`.
6. **Warning Marker Extraction**:
   - The indexer scans resolved tracks and emits clickable timeline warning markers for: low-confidence intervals (`det_score < 0.60`), scene cuts with identity handoffs, and multi-face bounding-box overlaps (`IoU > 0.25`).

### 4.3 Stage 2A: Multi-Reference Face Swapping (`face_pipeline/stage2/`)
1. **Multi-Reference Identity Fusion (`reference_fusion.py`)**:
   - Runs `SCRFD-10G` + `ArcFace` on every photo in a reference photo set.
   - Scores each photo (`det_score`, face pixel size, Laplacian sharpness, frontal landmark symmetry).
   - Filters failed/tiny detections and rejects outlier embeddings whose cosine similarity to the median embedding falls below `0.40`.
   - Computes the L2-normalized mean (centroid) embedding and persists a fusion report for the UI.
2. **Swap & Compositing Per Frame**:
   - Resolves active tracks for the frame using `TrackResolver` (respecting all user merges, splits, ignores, and range reassignments).
   - Optional temporal One-Euro smoothing on 5-point landmarks to eliminate high-frequency jitter.
   - **Swapper (`InSwapper128Swapper`)**: Aligns target face to `128×128` via Umeyama 5-point similarity transform, projects the fused identity embedding through the model's `emap` matrix, and runs `inswapper_128.onnx`.
   - **Face Enhancer (`FaceEnhancer`, optional)**: Upsamples/restores facial details via `GFPGANv1.4.onnx` or `CodeFormer.onnx` blended at user-chosen `enhancer_blend` (`0.0–1.0`).
   - **Occlusion Masking & Blending (`FaceCompositor`)**: Runs `face_occluder.onnx` on the aligned target face (with automatic soft-feathered inner-face ellipse fallback if occluder weight is absent) so foreground occluders (hands, glasses, hair, mics) are preserved, applies LAB color transfer from target to swapped face, and warps smoothly back into the original full-resolution frame via inverse affine transform.

### 4.4 Stage 2B: Custom Trained Model Plugin Contract
Custom models (e.g., `.onnx`, `.dfm`, or PyTorch checkpoints trained on Colab) implement `BaseFaceSwapper`:
- `load(providers, model_path)` — initialize model weights.
- `prepare_identity(identity_spec)` — prepare reference embeddings or verify trained checkpoint identity.
- `swap_face(frame_bgr, target_bbox, target_kps, identity)` — return swapped aligned crop + affine transform matrix (or full composited frame).

`AlignedFacesetExporter` exports per-Track-ID training datasets (`256×256` or `512×512` aligned PNGs, 5-point landmarks, quality scores, and optional occlusion masks) directly into `projects/<id>/facesets/track_<N>/`.

---

## 5. Worker Execution & Fault Tolerance

```mermaid
stateDiagram-v2
    [*] --> pending: API publishes job JSON
    pending --> running: Worker atomically moves file\n+ writes heartbeat
    running --> running: Chunk N committed\n(checkpoint.json + progress update)
    running --> pending: Colab disconnect detected\n(heartbeat stale > 120s → auto-reclaim)
    running --> completed: All chunks done + audio muxed
    running --> failed: Unrecoverable error + traceback
```

- **Local PC**: Runs `onnxruntime` (CPU) for zero-driver-friction operation on Windows with Python 3.10.
- **Colab Pro**: Runs `onnxruntime-gpu` (`CUDAExecutionProvider`) via `notebooks/colab_worker.ipynb`, polling the mounted Drive folder every 5 seconds and advertising its GPU model & status in `workers/<id>.json`.
