# System Architecture: Hybrid Local Control Plane & V4 Ephemeral AWS EC2 (`ap-northeast-2`) + S3 + Tailscale Studio

## 1. Architectural Principles

1. **Zero-Cost Local Control Plane + Ephemeral AWS GPU Compute:** The local Windows PC (Philippines) runs a lightweight CPU-only FastAPI control plane (`server/`) and React/Vite Studio UI (`web/dist/`) for **₱0 compute**: project management, video probing, instant live-overlay QA review, non-destructive track editing, Classifications Dossier inspection, multi-video source diversity auditing, and **Pre-Staging inputs to S3 before EC2 launches**. Heavy GPU workloads launch an ephemeral AWS EC2 Spot instance in **`ap-northeast-2` (Seoul)** and self-terminate immediately when done.
2. **Same-Region S3 Resumability + Local NVMe Scratchpad:** Amazon S3 (`ap-northeast-2`) is the authoritative cloud store for `models_cache/`, active jobs, and resumable checkpoints (`$0.00/GB` transfer to/from EC2 at 5–10 Gbps; ~₱1.45/GB-mo storage; 14-day V2 lifecycle expiry on transient scratch). EC2 executes all I/O-heavy processing on its free **225–450 GB local NVMe instance store (`/mnt/nvme_scratch`)** and mirrors checkpoints asynchronously to S3 — never paying `$0.126/GB` internet egress to ship multi-GB raw DFL checkpoints back to the Philippines.
3. **Pre-Baked Golden AMI & Non-Deprecated Fallback Chain:** Uses AWS SSM Parameter Store dynamic lookup of **`Deep Learning Base OSS Nvidia Driver GPU AMI (Amazon Linux 2023)`** (excluding the deprecated `"Single CUDA"` branch), pre-baked once into a custom Golden AMI (~45s boot-to-GPU) with NVENC-enabled `ffmpeg`, lean `face_pipeline[colab]`, isolated Micromamba `dfl` (`python=3.10`, `tensorflow[and-cuda]==2.15.1`, `numpy<2.0`, `onnx==1.16.2`), `iperov/DeepFaceLab`, and `tailscale`. Includes **Ubuntu 22.04 OSS Nvidia Driver DLAMI** and **AL2023 Proprietary Driver DLAMI** as Base-AMI fallbacks.
4. **Encrypted Ephemeral Tailscale WireGuard Tunnel (Zero Public Ports):** EC2 launches with **0 public inbound Security Group rules**, joins the user's private Tailnet via an ephemeral auth key / OAuth client, exposes a WireGuard-only telemetry & cancel daemon (`:8765`), and auto-vanishes from Tailscale upon termination.
5. **3-Layer Zero-Orphan Auto-Termination & Tight PHP Budget Guardrails:** Combines (1) immediate self-termination on queue empty, Cancel (after checkpoint flush), or 2-minute idle timeout (`InstanceInitiatedShutdownBehavior="terminate"`, `DeleteOnTermination=True` EBS), (2) IMDSv2 token-authenticated 2-minute Spot interruption handler + hard per-session **PHP budget / max-hours cap**, and (3) AWS CloudWatch dead-man's-switch alarm (`arn:aws:automate:<region>:ec2:terminate` on `<5%` CPU for 15 minutes).
6. **90–95%+ GPU Saturation:** Overlaps CPU MediaPipe Pose/Hands with GPU ONNX models + background annotation/NVENC encoding in Stage 1, feeds DFL SAEHD via 8-vCPU NVMe multiprocessing + VRAM-scaled batches, and runs Stage 2 through a strict-FIFO 4-stage async pipeline with hardware NVENC.

---

## 2. Verified AWS Fallback Matrix (`ap-northeast-2` Primary)

| Layer | Primary (Default) | Fallback Tier(s) |
| :--- | :--- | :--- |
| **AWS Region** | `ap-northeast-2` (Seoul, ~55–70 ms from PH) | `ap-northeast-1` (Tokyo, ~48–60 ms) → `ap-southeast-1` (Singapore, ~35–45 ms) |
| **Base AMI (SSM)** | `base-oss-nvidia-driver-gpu-amazon-linux-2023` + NVENC FFmpeg | `base-oss-nvidia-driver-gpu-ubuntu-22.04` → `base-proprietary-nvidia-driver-gpu-amazon-linux-2023` |
| **GPU Spot Cascade** | `g6.2xlarge` Spot (L4 24 GB, 8 vCPU, 450 GB NVMe, ~₱33/hr) | `g6.xlarge` Spot (L4 24 GB, 4 vCPU, ~₱27/hr) → `g4dn.2xlarge` Spot (T4 16 GB, 8 vCPU, ~₱19/hr) → `g5.2xlarge` Spot (A10G 24 GB, ~₱41/hr) → Opt-in On-Demand |
| **Quota Pre-Flight** | `service-quotas:GetServiceQuota` (`L-3819A6DF` ≥ 8 vCPU) | Auto-step to 4-vCPU `g6.xlarge` if quota == 4; actionable console/CLI request if quota == 0 |

---

## 3. Repository & Cloud Storage Layout

### 3.1 Repository (`face-detection/`)

```text
face-detection/
├── face_pipeline/
│   ├── config.py                     # Stage1Config, Stage2Config, AWSConfig, ONNX CUDA tuning & VRAM detect
│   ├── cli.py                        # Typer CLI (serve, worker, track, train, merge-preview, swap, models, aws)
│   ├── worker.py                     # Headless polling worker (local CPU & AWS S3/NVMe batch-chaining + auto-terminate)
│   ├── cloud/                        # [V4] AWS EC2 + S3 + Tailscale infrastructure orchestration
│   │   ├── aws_config.py             # AWSConfig, PHP/USD FX & live Spot price estimator, region/tier fallback tables
│   │   ├── preflight.py              # Service Quota (L-3819A6DF), AZ offering & IAM pre-flight validator
│   │   ├── s3_sync.py                # S3WorkspaceSyncer (parallel multipart, ETag skip, Pre-Stage-Before-Boot, async sync)
│   │   ├── ec2_manager.py            # AZ-aware 5-tier Spot cascade RunInstances, orphan discovery, TerminateInstances
│   │   ├── spot_watchdog.py          # IMDSv2 token 2-min Spot interruption poller, 2-min idle & PHP budget watchdog
│   │   └── tailscale_agent.py        # WireGuard-bound (:8765) GPU %/VRAM telemetry, driver.log SSE & graceful cancel daemon
│   ├── storage/
│   │   ├── schemas.py                # Pydantic V1–V4 schemas (JobSpec, FaceDemographics, ProjectObservationsReport, AWSSessionState)
│   │   ├── workspace.py              # Atomic JSON & project directory management
│   │   ├── scratch.py                # Local NVMe scratchpad & AsyncDriveSyncer / S3 hook
│   │   └── job_queue.py              # Atomic file-based JobQueue & worker heartbeats
│   ├── models/
│   │   └── registry.py               # 15 ONNX/MediaPipe models (incl. xseg_2/xseg_3) + DFL_PRETRAINED_SPECS + custom drop-in discovery
│   ├── video/
│   │   ├── reader.py                 # Streaming PyAV frame reader + bounded prefetch thread
│   │   └── writer.py                 # 3-tier smart auto-encoder (PyAV NVENC -> FFmpeg NVENC -> multi-core libx264) + AsyncVideoWriter
│   ├── stage1/
│   │   ├── detector.py               # SCRFD-10G + 106-pt landmarks (2d106det) + ArcFace + GenderAge
│   │   ├── demographics.py           # FairFace ONNX + GenderAge frontality-weighted per-track probability aggregator
│   │   ├── body_scene_analyzer.py    # Parallel MediaPipe Pose/Hands + SegFormer Clothes + NudeNet read-only attire analyzer
│   │   ├── observations.py           # ProjectObservationsReport builder (dossiers, AttireSpans, exposure stats, tag_index)
│   │   ├── tracker.py                # Kalman/IoU + ArcFace gallery Re-ID tracker
│   │   ├── edits.py                  # Non-destructive TrackResolver (propagating edits across faces, body, clothes, attire)
│   │   └── pipeline.py               # Parallelized Stage1Runner + background QA annotation & NVENC encoding
│   ├── dense/                        # 478-pt MediaPipe FaceLandmarker, BiSeNet 19-class parser, multi-video Diversity Audit
│   ├── dfl/                          # Real DeepFaceLab WF presets, multi-video exporter, TF 2.15 headless driver, DFLTrainerRunner
│   └── stage2/                       # DFMSwapperPlugin (.dfm), InSwapper128, LaMa jaw inpaint, VFXCompositor, DIS Optical-Flow Stabilizer
├── infra/
│   └── aws/                          # [V4] Provisioning & Golden AMI scripts
│       ├── build_golden_ami.sh       # Builds AL2023 OSS Driver (+ Ubuntu 22.04 fallback) Golden AMI with NVENC FFmpeg + DFL env
│       ├── iam_worker_policy.json    # Least-privilege IAM policy (single S3 bucket + self-tagged EC2 terminate + CloudWatch)
│       ├── s3_lifecycle.json         # S3 V2 lifecycle policy (14-day expiry on raw/chunk scratch; retain models & final outputs)
│       └── setup_aws_infra.py        # One-shot S3 bucket, IAM role/profile, 0-inbound SG & Golden AMI bootstrapper
├── server/
│   ├── app.py                        # FastAPI app factory + compiled web/dist SPA mount
│   ├── state.py                      # AppState (local workspace, AWS EC2 manager, Tailscale client)
│   └── routes/                       # workspace.py, projects.py, media.py (HTTP 206), tracks.py (+ /observations), training.py, jobs.py (SSE), aws.py
├── web/                              # React 18 + Vite + TypeScript + Tailwind Studio UI (ClassificationsPanel + AWSComputeDrawer)
├── tests/                            # Automated unit, smoke, integration & mocked AWS E2E test suites
└── docs/                             # PRD.MD, Architecture.MD, Progress.MD
```

### 3.2 Amazon S3 Cloud Workspace Layout (`s3://<bucket>/`)

```text
s3://<bucket>/
├── models_cache/                     # Retained indefinitely; synced to EC2 NVMe in ~3s at $0/GB
│   ├── insightface/models/buffalo_l/ # det_10g, w600k_r50, 2d106det, genderage
│   ├── fairface.onnx                 # 7-class apparent race + gender + 9 age brackets
│   ├── pose_landmarker_lite.task     # MediaPipe 33-pt full-body Pose
│   ├── hand_landmarker.task          # MediaPipe 21-pt Hands
│   ├── nudenet_640m.onnx             # Read-only covered/exposed anatomical region detector
│   ├── segformer_b2_clothes.onnx     # 18-class ATR clothing parser
│   ├── face_landmarker.task          # MediaPipe 478-pt 3D FaceMesh
│   ├── bisenet_resnet_34.onnx        # 19-class semantic face parser
│   ├── dfl_xseg.onnx                 # XSeg v1 face occluder
│   ├── xseg_2.onnx                   # XSeg v2 face occluder
│   ├── xseg_3.onnx                   # XSeg v3 face occluder (default)
│   ├── lama_fp32.onnx                # Big-LaMa jaw/neck inpainter
│   ├── inswapper_128.onnx            # Fast Draft swapper
│   └── dfl_pretrained/               # Pretrained WF base weights (224 / 256 / 320 / custom)
├── jobs/                             # Pending/running/completed/failed atomic JobSpec JSONs
└── projects/<project_id>/
    ├── project.json                  # ProjectManifest
    ├── source/                       # Pre-staged source video (14-day lifecycle optional)
    ├── stage1/                       # chunks/chunk_*.jsonl, tracks_index.json, observations.json, thumbnails/, annotated_qa.mp4
    ├── edits/track_edits.json        # Non-destructive track repair operations
    ├── source_datasets/<ds_id>/      # Multi-video + photo source reference media & diversity report
    ├── training_runs/<run_id>/       # run.json, metrics.jsonl, previews/, dfl_workspace/model/ (14d raw expiry), model.dfm (retained)
    └── stage2/                       # merge_previews/, chunks/ (14d expiry), output_swapped.mp4 (retained)
```

---

## 4. End-to-End V4 Execution & Tailscale Control Protocol

1. **Local Intake & Pre-Staging (₱0):** User creates a project, uploads/probes video, audits source photos/videos, and queues one or more `aws` jobs (Stage 1, DFL Train/Extend, Merge Preview, or Stage 2 Swap). Before launching EC2, the local FastAPI server runs `/api/aws/preflight` (verifying `L-3819A6DF` quota and live AZ Spot availability) and uploads all required inputs to S3 (`ap-northeast-2`).
2. **Ephemeral EC2 Launch (~45s Boot):** `EC2ComputeManager` selects the lowest-cost available tier & AZ across the Spot cascade (`g6.2xlarge` → `g6.xlarge` → `g4dn.2xlarge` → `g5.2xlarge`), launches from the Golden AMI with `InstanceInitiatedShutdownBehavior="terminate"`, `DeleteOnTermination=True`, 0 public inbound ports, CloudWatch dead-man's-switch alarm, and an ephemeral Tailscale auth key in `user-data`.
3. **Encrypted Tailscale Telemetry & Control (`http://<tailscale-ip>:8765`):**
   - `GET /telemetry`: Returns live `nvidia-smi` GPU utilization %, VRAM used/total, GPU temp/power, active job ID/step/FPS, elapsed seconds, and live **PHP & USD cost**.
   - `GET /logs/stream`: Server-Sent Events (SSE) stream of live worker & `driver.log` output.
   - `GET /preview/latest`: Streams the latest 4-column DFL preview PNG directly from NVMe without waiting for S3.
   - `POST /cancel`: Signals active job to save an immediate checkpoint to S3, mark cancelled, and proceed to termination.
4. **90–95%+ GPU Parallelized Execution on Local NVMe:**
   - **Stage 1**: Prefetch decode → GPU SCRFD + batched `2d106det` / `FairFace` → concurrent `ThreadPoolExecutor` overlapping CPU MediaPipe Pose/Hands with GPU SegFormer Clothes & NudeNet → background CPU `draw_frame_annotations` → hardware NVENC `AsyncVideoWriter`.
   - **DFL Whole-Face Training**: 8-vCPU `SampleGeneratorFace` multiprocessing reading from 450 GB NVMe → L4/T4 VRAM-scaled SAEHD training (`Stages A → B → C`) → background S3 checkpoint/preview/`.dfm` sync.
   - **Stage 2 Cinema Render**: 4-stage async pipeline (`Prefetch Decode → GPU DFM/BiSeNet/XSeg/LaMa → Parallel CPU VFX ThreadPool → In-Order DIS Optical-Flow Stabilizer → NVENC AsyncVideoWriter`).
5. **Immediate Zero-Orphan Cleanup:** On batch queue drain, user Cancel, PHP budget cap, or IMDSv2 2-minute Spot warning, the worker flushes final checkpoints/outputs to S3, calls `ec2:TerminateInstances` on itself, and halts — leaving **₱0/hr** running compute, zero EBS leftovers, and no stale Tailscale devices.

---

## V4.2 / V4.3 Architecture — Steep-Angle Tracking & Sharp Traditional Dual-Edge Face Masking (Phases 25, 29–31)

1. **Steep-Angle / Top-View Tracking (`face_pipeline/stage1/detector.py`, `tracker.py`, `steep_angle_bridge.py`, `stage2/dfm_swapper.py`):**
   - Pass 2.5 in `ReIDFaceTracker.update()` triggers `InsightFaceDetector.detect_in_roi_with_rotations()` strictly inside a `2.2×` zoomed crop around missing recently-active tracks (`0°`, `±20°`, `±35°`, lowered threshold `0.28`), mapping recovered bboxes/landmarks back to full-frame coordinates with zero cost on upright frames.
   - `bridge_steep_angle_gaps()` runs bidirectional Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`) over compact 320px grayscale frames to bridge `1..12` frame drops within a single continuous shot (`interpolated=True`), strictly halting at `is_scene_cut=True`.
   - `DFMSwapperPlugin` stabilizes steep-angle affine fallbacks when MediaPipe 478-pt FaceLandmarker drops.
2. **Stage 2 Sharp Traditional Dual-Edge Masking & Hard Occlusion Clamp (`face_pipeline/stage2/blending.py`, `vfx_compositor.py`, `pipeline.py`):**
   - **Native BGR Unblurred XSeg (`FaceCompositor.predict_raw_occluder`):** Passes native OpenCV BGR float32 `[0, 1]` directly to `xseg_3.onnx` (default), `xseg_2.onnx`, or `dfl_xseg.onnx` with zero 31px pre-blur and zero elliptical cropping.
   - **Decoupled Dual Masks (`VFXCompositor.build_dual_masks`):**
     - `outer_seam_mask`: Soft feathered outer cheek/jaw/forehead blend mask (`mask_erode_px`, `mask_blur_px`, `TemporalMaskSmoother`) for invisible skin transitions.
     - `sharp_occ_keep_mask`: Crisp per-frame interior occlusion gate (`1.0` = visible face, `0.0` = hand/finger/hair/glasses/prop) fusing raw XSeg + single-pass BiSeNet `{6, 16, 17, 18}` via `_sharpen_occluder_gate(threshold, erode_px, edge_blur_px=0..5)` with **zero temporal smear** and solid occluded core pinned strictly to `0.0`.
   - **Occluder-Excluded VFX & Hard Post-Pyramid / Post-Deflicker Clamp:** `stats_mask = outer_mask * occ_keep_crop` excludes hands/props from LCT/SOT color transfer, directional relighting, sensor grain, and LaMa jaw inpainting. After 5-level Laplacian/Poisson blending and after `OpticalFlowTemporalStabilizer` (`clamp_frame_with_occ_keep`), original frame pixels are hard-clamped onto `warped_occ_keep_roi == 0` so zero pyramid halo or deflicker drift ever touches hands/skin interactions.
   - **Mask Debug Verification (`render_mask_debug_overlay`):** `Stage2Runner.render_sample_merge_previews()` writes `mask_fXXXXXX.png` alongside `compare_fXXXXXX.png`, surfaced via a **Compare | Mask Debug** toggle in `MergeTunerPanel.tsx`.
   - *(The experimental V4.2 Stage 1 SAM 2 foreground-occluder tracker/routes/UI were cleanly retired in V4.3 while preserving 16-thread parallel S3 sync, Windows `os.replace()` retry, and Tailscale resilience.)*
