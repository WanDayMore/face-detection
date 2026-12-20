# System Architecture: Video Face Detection & Swapping Pipeline

## 1. Architectural Principles

1. **Streaming Over Materialization:** Decode frames sequentially via `PyAV`, process in small in-memory batches, and encode directly to chunk files. Never unpack a video into PNG/JPG sequences.
2. **Drive as Cold Storage, Local SSD as Scratchpad:** Google Drive stores persistent inputs, cached ONNX weights, checkpoints, and final outputs. All heavy read/write loops execute on Colab's local NVMe (`/content/work/`).
3. **Thin Notebook, Versioned Package:** All computer vision logic lives in an installable, unit-tested Python package (`src/faceswap/`). Colab runs a 4-cell launcher notebook that pulls from GitHub and invokes the CLI.
4. **Swappable Model Interfaces:** Detectors, recognizers, swappers, maskers, and enhancers implement strict abstract base classes so models (e.g., `HyperSwap` vs. `inswapper_128`, or `SCRFD` vs. `YuNet`) can be switched purely via YAML configuration.
5. **Deterministic Chunk Checkpointing:** Long videos are processed as independent keyframe-aligned chunks tracked in `state.json`, guaranteeing idempotent retries after Colab session interruptions.

---

## 2. Repository & Google Drive Directory Layout

### 2.1 GitHub Repository (`video-faceswap/`)

```text
video-faceswap/
├── configs/
│   ├── colab_l4.yaml            # Default: FP16/FP32, batched, HyperSwap 256 + CodeFormer + NVENC
│   ├── colab_a100.yaml          # High-throughput 4K / large-batch profile
│   └── local_gtx1650.yaml       # 4 GB VRAM budget: FP16, batch_size=1, lightweight enhancer
├── notebooks/
│   └── run_colab.ipynb          # Thin 4-cell launcher (Mount -> Pull/Install -> Stage -> Run CLI)
├── src/
│   └── faceswap/
│       ├── __init__.py
│       ├── cli.py               # CLI entrypoint & argument parsing
│       ├── config.py            # Pydantic config models & YAML loader
│       ├── types.py             # Dataclasses (DetectedFace, EnrolledIdentity, TrackedFace, ChunkState)
│       ├── io/
│       │   ├── storage.py       # Drive <-> local SSD staging, model cache sync, atomic copies
│       │   ├── chunker.py       # FFmpeg keyframe segmentation, concat demuxer, audio remux
│       │   ├── checkpoint.py    # state.json manager (resume tracking & integrity checks)
│       │   └── video_stream.py  # PyAV streaming decoder/encoder + NVENC fallback
│       ├── vision/
│       │   ├── alignment.py     # 5-point Umeyama affine warp & inverse warp helpers
│       │   ├── detector.py      # BaseDetector + SCRFDDetector (ONNX)
│       │   ├── recognizer.py    # BaseRecognizer + ArcFaceRecognizer (ONNX)
│       │   ├── enroller.py      # Reference folder ingestion & mean embedding builder
│       │   └── tracker.py       # 1-to-1 identity matcher + IoU/ByteTrack + EMA landmark smoother
│       ├── synthesis/
│       │   ├── swapper.py       # BaseSwapper + HyperSwap256 / InSwapper128 (ONNX)
│       │   ├── masker.py        # BiSeNet / DFL-XSeg occlusion & face-region mask generator
│       │   ├── enhancer.py      # CodeFormer / GFPGAN face restoration with opacity blending
│       │   └── blender.py       # LAB color transfer, feathered alpha compositing, debug overlay
│       └── pipeline.py          # Orchestrator tying chunking, tracking, swapping & checkpointing
├── tests/
│   ├── unit/                    # Alignment, matcher, EMA smoother, checkpoint state tests
│   └── integration/             # 5-second synthetic/clip end-to-end tests
├── pyproject.toml
├── requirements.txt
├── PRD.md
├── ARCHITECTURE.md
└── PROGRESS.md
```

### 2.2 Google Drive Workspace (`MyDrive/FaceSwapPipeline/`)

```text
MyDrive/FaceSwapPipeline/
├── models/                      # Cached ONNX weights (copied to /content/work/models on boot)
├── inputs/                      # Raw input videos
├── references/
│   ├── swap_1/
│   │   ├── target/              # 1-5 photos of Person A (identity to find)
│   │   └── source/              # 5-15 photos of replacement face for Person A
│   └── swap_2/                  # Optional second identity pair
│       ├── target/
│       └── source/
├── checkpoints/
│   └── <job_id>/
│       ├── state.json           # Chunk manifest & resume metadata
│       └── chunk_0000.mp4 ...   # Completed rendered chunks
└── outputs/                     # Final concatenated videos with original audio
```

---

## 3. End-to-End Processing Flow

1. **Job Initialization & Staging (`storage.py`, `checkpoint.py`):**
   * Generate a deterministic `job_id` from input video filename + file size + reference folder hash.
   * Copy required ONNX models, input video, and reference images from Drive to `/content/work/`.
   * Load existing `state.json` from Drive checkpoints if present; otherwise create a new manifest.
2. **Reference Enrollment (`enroller.py`):**
   * For each active slot (`swap_1`, optional `swap_2`), detect the primary face in every image under `target/` and `source/`.
   * Compute L2-normalized 512-D ArcFace embeddings, average them per folder, and re-normalize to unit length.
   * Result: up to 2 `EnrolledIdentity(slot_id, target_embedding, source_embedding)` records.
3. **Keyframe Segmentation (`chunker.py`):**
   * Probe input video metadata (FPS, resolution, VFR check, audio codecs) via `ffprobe`.
   * If duration exceeds `chunk_duration_sec` (default `300s`), split video-only into keyframe-aligned chunks on local SSD using `ffmpeg -an -c:v copy -f segment`.
   * Extract original audio stream once (or reference directly during final mux).
4. **Per-Chunk Streaming Loop (`pipeline.py`, `video_stream.py`):**
   * Skip any chunk marked `status == "done"` in `state.json` whose output file exists in Drive checkpoints.
   * Reset tracker state cleanly at chunk start (with brief warm-up or carry-over matching via ArcFace).
   * Stream frames from `PyAV` in rolling micro-batches (e.g., `batch_size=8` on L4, `1` on GTX 1650):
     1. **Detect (`detector.py`):** `SCRFD-10GF` finds all faces + 5-point landmarks.
     2. **Recognize (`recognizer.py`):** `ArcFace` extracts 512-D embeddings for detected faces.
     3. **Match & Track (`tracker.py`):** Match detections to active tracks (IoU + embedding distance), assign tracks to `swap_1`/`swap_2` via 1-to-1 linear assignment with threshold hysteresis, and smooth 5-point landmarks via EMA.
     4. **Swap (`swapper.py`):** For matched tracks only, align face to swapper template (256×256 or 128×128), inject `source_embedding`, run ONNX forward pass.
     5. **Mask & Enhance (`masker.py`, `enhancer.py`):** Predict foreground occlusion mask (`BiSeNet` / `DFL-XSeg`) on the original aligned crop; run `CodeFormer`/`GFPGAN` on the swapped crop and alpha-blend with raw swap output (`blend_ratio=0.45`).
     6. **Composite (`blender.py`):** Apply LAB color transfer from target crop to swapped crop inside the inner face mask, erode/feather mask edges, and inverse-affine-warp onto the original frame.
   * Stream processed frames directly to chunk output encoder (`h264_nvenc` on Colab, `libx264` fallback).
5. **Atomic Checkpoint Sync (`storage.py`, `checkpoint.py`):**
   * Copy completed chunk to Drive as `chunk_XXXX.mp4.tmp`, verify file size matches local file, atomically rename to `chunk_XXXX.mp4`, update `state.json`, and delete local chunk intermediates to keep Colab disk usage low.
6. **Final Concatenation & Audio Mux (`chunker.py`):**
   * Once all chunks are `done`, stage chunks (or concat list) locally, concatenate with `ffmpeg -f concat -safe 0 -c copy`, mux original audio with `-map 0:v:0 -map 1:a? -c copy`, and copy the final output to Drive `outputs/`.

---

## 4. Key Technical Designs & Data Contracts

### 4.1 Identity Matching & Anti-Flicker Tracking (1–2 Faces)

Because up to two swapped subjects may cross paths or turn away briefly, naive per-frame argmax matching causes flickering and identity swaps.

* **1-to-1 Assignment Matrix:** Build an `N_detections × M_targets` (`M <= 2`) cosine similarity matrix and solve with `scipy.optimize.linear_sum_assignment` on `-similarity`.
* **Hysteresis Thresholds:**
  * `acquire_threshold = 0.48` — cosine similarity required to assign a new track to a target slot.
  * `retain_threshold = 0.36` — lower threshold allowed while an existing track maintains high spatial IoU (`>= 0.40`) from the previous frame, keeping the swap locked during side profiles or motion blur.
  * `max_missed_frames = 15` — retire lost tracks cleanly so new entrances re-acquire fresh embeddings.
* **EMA Landmark Smoothing:**
  * `smoothed_kps[t] = alpha * raw_kps[t] + (1 - alpha) * smoothed_kps[t-1]` (default `alpha = 0.70`, dynamically increasing toward `0.95` during fast head motion when landmark displacement exceeds a pixel velocity threshold, preventing lag).

### 4.2 Checkpoint Manifest Schema (`state.json`)

```json
{
  "job_id": "interview_clip_8f3a1c2d",
  "input_video": "interview_clip.mp4",
  "fps": 29.97,
  "width": 1920,
  "height": 1080,
  "chunk_duration_sec": 300,
  "total_chunks": 4,
  "chunks": [
    {
      "index": 0,
      "filename": "chunk_0000.mp4",
      "status": "done",
      "frames_processed": 8991,
      "bytes": 148291042,
      "elapsed_sec": 312.4
    },
    {
      "index": 1,
      "filename": "chunk_0001.mp4",
      "status": "pending",
      "frames_processed": 0,
      "bytes": 0,
      "elapsed_sec": 0.0
    }
  ]
}
```

### 4.3 Hardware Execution Profiles

| Parameter | `local_gtx1650.yaml` | `colab_l4.yaml` | `colab_a100.yaml` |
| :--- | :--- | :--- | :--- |
| **ONNX Providers** | `CUDAExecutionProvider` (FP16) | `CUDAExecutionProvider` (FP16/FP32) | `CUDAExecutionProvider` (FP32/FP16) |
| **Detector** | `scrfd_10g_bnkps` (640×640) | `scrfd_10g_bnkps` (640×640) | `scrfd_10g_bnkps` (640×640) |
| **Swapper** | `inswapper_128_fp16` (or `hyperswap_1b_256` FP16) | `hyperswap_1b_256` | `hyperswap_1b_256` |
| **Masker** | `bisenet_resnet_34` | `dfl_xseg` + `bisenet_resnet_34` | `dfl_xseg` + `bisenet_resnet_34` |
| **Enhancer** | Disabled or `gfpgan_1.4` (2nd pass) | `codeformer` (`blend=0.45`) | `codeformer` (`blend=0.50`) |
| **Frame Batch Size** | `1` | `8` | `16` |
| **Video Encoder** | `libx264` (`crf=18`) | `h264_nvenc` (`cq=19`) | `h264_nvenc` (`cq=18`) |
| **Target Peak VRAM** | <= 3.5 GB | ~6–10 GB | ~12–18 GB |

---

## 5. Model Registry & Licensing Notes

| Stage | Model Artifact | Resolution / Dim | Est. VRAM (FP16) | License Note |
| :--- | :--- | :--- | :--- | :--- |
| Detection | `det_10g.onnx` (SCRFD-10GF) | 640×640 input | ~300 MB | InsightFace weights: non-commercial research |
| Recognition | `w600k_r50.onnx` (ArcFace) | 112×112 → 512-D | ~400 MB | InsightFace weights: non-commercial research |
| Swapping (Primary) | `hyperswap_1b_256.onnx` | 256×256 | ~800 MB | Verify upstream model license before commercial use |
| Swapping (Light) | `inswapper_128.onnx` | 128×128 | ~550 MB | Non-commercial research |
| Occlusion Masking | `xseg_1.onnx` / `bisenet.onnx` | 256×256 / 512×512 | ~350 MB | Open-source model weights |
| Restoration | `codeformer.onnx` / `gfpgan_1.4.onnx` | 512×512 | ~700–1100 MB | S-Lab / Apache-2.0 (check model card) |

*Extension hook:* Because `BaseDetector` and `BaseRecognizer` isolate ONNX wrappers, swapping in OpenCV's `FaceDetectorYN` (YuNet) + `FaceRecognizerSF` (SFace) requires adding one class per module without modifying `tracker.py` or `pipeline.py`.

---

## 6. Edge Cases & Failure Modes

* **Variable Frame Rate (VFR) Input (e.g., phone recordings):** `chunker.py` detects VFR via `ffprobe` (`r_frame_rate` vs. `avg_frame_rate`) and optionally normalizes timestamps to CFR during segmentation to prevent audio drift after chunk concatenation.
* **Zero Faces in Frame:** Bypass recognition, swapping, and enhancement completely; write original frame straight to encoder at full decode speed.
* **3+ People in Frame:** Run detection and recognition on all faces, match only against enrolled `swap_1` and `swap_2` vectors, and leave all unmatched bystanders untouched.
* **Colab Local Disk Exhaustion:** Delete each local input chunk and local rendered chunk immediately after verified upload to Drive checkpoints.
* **ONNX CUDA OOM Fallback:** Configure `onnxruntime` session options (`arena_extend_strategy="kSameAsRequested"`, memory limit cap on `local_gtx1650`) and log VRAM telemetry per chunk.
