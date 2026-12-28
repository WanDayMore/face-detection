# Product Requirements Document (PRD): Hybrid Face Detection, Re-ID Tracking & V4 AWS Ephemeral GPU Studio

## 1. Overview & Vision

This project delivers a modular, production-grade computer vision platform that detects and persistently tracks human faces across videos of **arbitrary length**, enriches every frame and subject with **multi-modal facial, demographic, body-part, wardrobe, and read-only attire observations**, provides a **Desktop-style Local QA Review, Classifications & Timeline Repair Studio**, and feeds verified face tracks into a **Real DeepFaceLab Whole-Face (`.dfm`) + LaMa Face-Shape Editing + Optical-Flow Stabilized Cinema VFX pipeline**.

As of **V4**, the platform replaces Google Colab Pro + Google Drive with a **cost-optimized, ephemeral AWS EC2 + S3 + Tailscale hybrid architecture** engineered for tight budgets (billed in USD / tracked live in **PHP**) and low latency from the **Philippines**:
- **Local PC (Windows, CPU-only ONNX Runtime + FastAPI + React/Vite — ₱0 Compute)**: Always-on control plane for project CRUD, video probing, instant live-overlay QA review, non-destructive track editing, dedicated Classifications & Scene Observations inspection, multi-video/photo source diversity auditing, and **Pre-Staging inputs to Amazon S3 before any EC2 instance boots**.
- **Ephemeral AWS EC2 GPU Workers (`ap-northeast-2` Seoul, `g6.2xlarge` Spot — ~₱33/hr)**: Launched on demand from a pre-baked **Golden AMI (~45s boot-to-GPU)**, connected over an **encrypted ephemeral Tailscale WireGuard tunnel (0 public inbound ports)**, saturating the GPU at **90–95%+** across parallelized Stage 1, Real DeepFaceLab Whole-Face SAEHD training, and Stage 2 NVENC renders, syncing checkpoints to **same-region Amazon S3 (`$0/GB` transfer)**, and **self-terminating immediately** upon job completion, cancellation, idle timeout, budget cap, or 2-minute Spot interruption notice.

---

## 2. Target Use Cases & Users

1. **Primary Scenario**: Videos containing **1 or at most 2 primary subjects** on screen at a time (interviews, podcasts, creative VFX shots, dramatic scenes), where incidental background faces must be cleanly separated or ignored.
2. **Human-in-the-Loop QA & Observational Analytics**: Before spending cloud GPU compute on neural training or face swapping, the user reviews tracked faces (106-pt contours, confidence scores, Track IDs) and structured read-only classifications (gender, age, apparent race, hands, stomach, feet, clothes, and clothed/partially_clothed/naked observation spans) locally at **₱0**, repairs any track splits/merges, and assigns target identities.
3. **Flexible Downstream Swapping**:
   - **Stage 2B (Cinema V3/V4 — Real DeepFaceLab Whole-Face `.dfm`)**: Train per-subject Whole-Face (`WF`) SAEHD models on ephemeral AWS Spot GPUs from pretrained base weights, export `.dfm` ONNX models, and render with LaMa jaw/neck face-shape inpainting, directional relighting, and optical-flow temporal deflickering.
   - **Stage 2A (Fast Draft — Zero-Shot Multi-Reference Swapping)**: Supply multiple reference photos per Track ID; fuse into a centroid ArcFace embedding and swap via `inswapper_128.onnx`.

---

## 3. Functional Requirements

### 3.1 Workspace, Local Staging & Hybrid Cloud Sync
- **FR-01 Configurable Local Workspace + AWS S3 Cloud Backing**: Users configure a local workspace directory (for zero-cost local review and caching) paired with an **Amazon S3 bucket in `ap-northeast-2` (Seoul)** as the authoritative cloud store for models, active jobs, and resumable checkpoints.
- **FR-02 Atomic File Persistence**: All local/cloud manifests, job queues, heartbeats, checkpoints, and non-destructive edits use atomic temp-file + `os.replace()` JSON writes and immutable chunk files (no lock-file corruption).
- **FR-03 Shared S3 Model Cache**: All Stage 1, Stage 2, and Pretrained DeepFaceLab Whole-Face weights are cached once in `s3://<bucket>/models_cache/` and synced to EC2's local 225–450 GB NVMe SSD at **5–10 Gbps (`$0.00/GB` same-region transfer)**.
- **FR-04 Job Dispatch & Live Monitoring**: Users queue Stage 1, QA Render, DFL Training / Extend-Retrain, Merge Preview, and Stage 2 Swap jobs to either **`local` (CPU, ₱0)** or **`aws` (Ephemeral EC2 GPU)** and monitor live instance state, GPU %/VRAM, FPS, ETA, and real-time **PHP/USD session cost**.
- **FR-05 Fault-Tolerant Resumability**: Long videos and multi-hour DFL training runs commit chunked checkpoints (`chunk_XXXX.jsonl`, `swap_XXXX.mp4`, `dfl_workspace/model/`) asynchronously to S3 so Spot interruptions, cancellations, or budget-cap stops resume seamlessly with zero lost work.

### 3.2 Stage 1 — Face Detection, Re-ID Tracking & QA Output
- **FR-06 Arbitrary-Length Streaming I/O**: Decode and encode videos of any length with O(1) RAM usage using PyAV (bundled FFmpeg), preserving Variable Frame Rate (VFR) timestamps and copying original audio losslessly.
- **FR-07 Swap-Grade Per-Frame Detection & 106-pt Contours**: Run `SCRFD-10G` + `2d106det.onnx` on every frame to produce bounding boxes, confidence scores, 5-point alignment keypoints (`kps`), and 106-point dense facial contours (`kps_106`).
- **FR-08 Persistent Re-ID Tracking**: Maintain consistent Face IDs (`Face 1`, `Face 2`, …) across occlusions, exits/re-entries, and camera cuts using Kalman/IoU motion tracking paired with selective `ArcFace (w600k_r50)` 512-D embedding galleries and shot-boundary detection.
- **FR-09 Primary vs. Minor Track Auto-Ranking**: Automatically rank tracks by screen time, median face size, and mean confidence, tagging the top 1–2 tracks as `primary` and brief background faces as `minor`.
- **FR-10 Optional Rendered Annotated QA MP4**: Produce an annotated MP4 video with configurable overlays (106-pt contours, demographic pills, body/clothes boxes, observational HUD) and preserved original audio.

### 3.3 Human-in-the-Loop QA Review & Track Repair Studio
- **FR-11 Live Canvas Overlay Playback**: Stream the source video via HTTP Byte-Range requests with an HTML5 Canvas overlay offering 6 independent layer toggles (`Faces`, `106-pt Mesh`, `Demographics`, `Body Parts`, `Clothes`, `Attire HUD`) synced at 60fps to the video playhead — reflecting track edits instantaneously without re-rendering.
- **FR-12 Interactive Multi-Track Timeline**: Display a zoomable timeline showing each Track ID's screen presence spans, clickable **warning markers** (low-confidence dips, scene cuts, overlapping faces, track births), and a color-coded **Scene Attire Observation Lane**.
- **FR-13 Full Non-Destructive Track Repair**: Support **Rename**, **Ignore/Restore**, **Merge Tracks**, **Split Track at Playhead**, **Reassign Time Range `[start, end]`**, and **Undo/Redo**, persisted declaratively in `edits/track_edits.json` and automatically propagating across `TracksIndex` and `ProjectObservationsReport`.

### 3.4 Stage 2A — Multi-Reference Face Swapping (Fast Draft)
- **FR-14 Multi-Reference Identity Fusion**: Accept multiple reference photos per target Track ID, score confidence/sharpness, reject outliers, and compute an L2-normalized centroid ArcFace embedding.
- **FR-15 Multi-Subject Mapping**: Swap 1, 2, or N verified tracks independently in a single pass.
- **FR-16 Swapping, Restoration & Compositing**: Perform face swap via `inswapper_128.onnx`, optional restoration (`GFPGAN v1.4` / `CodeFormer`), occlusion masking (`dfl_xseg.onnx`), LAB color matching, and smooth back-warping.
- **FR-17 Side-by-Side Comparison**: View original, annotated QA, and final swapped output inside the local Review Studio.

### 3.5 Stage 2B — Pluggable Swapper Contract & Aligned Faceset Export
- **FR-18 Pluggable Swapper Contract**: Unified `BaseFaceSwapper` interface and `SwapperRegistry` supporting `DFMSwapperPlugin` (`.dfm` ONNX) and `InSwapper128Swapper`.
- **FR-19 Aligned Faceset Exporter**: Export per-Track-ID aligned `256×256` / `512×512` PNG face crops, landmark metadata, and masks.

### 3.6 V2 Dense Geometry & Cinema VFX Relighting Engine
- **FR-20 Hard 5-Minute Cap & Trim Window**: Enforce a hard maximum of `300s` (5:00) for dense extraction, neural training, and cinema rendering, with synchronized trimmed audio remuxing.
- **FR-21 Source Identity Diversity Intake**: Audit 20–50+ source photos and multiple source reference videos across **Yaw**, **Pitch**, **Expression**, and **Lighting** (`SourceDiversityReport`).
- **FR-22 478-Point Rigid-Skull Geometry & BiSeNet Parsing**: Use MediaPipe `FaceLandmarker` (478 3D landmarks + 52 ARKit blendshapes) for rigid upper-skull alignment and BiSeNet 19-class semantic parsing × XSeg occlusion masks.
- **FR-24 Cinema VFX Relighting & Interactive Merge Tuner**: Edge-preserving spatial directional relighting, 3D LCT / SOT color transfer, camera sensor grain matching, 5-level Multi-Band Laplacian Pyramid or Poisson seamless blending, temporal EMA mask smoothing, and a 6-frame **Interactive Merge Tuner**.

### 3.7 V3 Real DeepFaceLab Whole-Face (`WF`), LaMa Face-Shape Editing & Optical-Flow Stabilization
- **FR-25 Real DeepFaceLab Whole-Face SAEHD Engine**: Official `iperov/DeepFaceLab` Whole-Face (`WF`) SAEHD (`LIAE-UD` / `LIAE-UDT`) running inside an isolated Micromamba environment (`python=3.10`, `tensorflow[and-cuda]==2.15.1`, `numpy<2.0`, `onnx==1.16.2`) and exporting DeepFaceLive `.dfm` ONNX models.
- **FR-26 Pretrained Whole-Face Base Catalog & Custom Drop-Ins**: Auto-cache community Pretrained Whole-Face base models (`dfl_wf_224_fast`, `dfl_wf_256_rtm`, `dfl_wf_320_cinema`) and discover custom drop-in model folders.
- **FR-27 Multi-Video Source Reference Intake**: Upload and append multiple source reference videos alongside still photos with collision-free frame extraction.
- **FR-28 Neural Face-Shape Silhouette Editing (`LaMa` Jaw/Neck Inpainting)**: Use dual `out_celeb_face_mask` + `out_face_mask` outputs from `.dfm` models to isolate protruding target jaw/chin pixels and inpaint seamless neck/background via `lama_fp32.onnx`.
- **FR-29 Optical-Flow Temporal Deflicker & Skin-Tone Color Stabilizer**: Dense `cv2.DISOpticalFlow` warping with anti-ghosting confidence gating, per-track EMA LAB skin-tone stabilization, and automatic scene-cut resets.

### 3.8 Phase 18 — Rich Stage 1 Multi-Modal Observations & Dedicated Classifications UI
- **FR-30 Multi-Modal Observational Analytics & Dedicated Classifications Panel**: Extract smoothed per-track demographic probability profiles (`FairFace` 7-class apparent race + gender + 9 age brackets fused with `genderage.onnx`), body-part spatial boxes (`hands` with 21-pt finger skeletons, `stomach`, `torso`, `feet` via MediaPipe Pose & Hands), 18-class wardrobe detections (`SegFormer-B2 Clothes`), and strictly **read-only** `clothed` / `partially_clothed` / `naked` observational tags & time-spans (`NudeNet v3 ONNX`). Surface them in `ProjectObservationsReport` (`GET /api/projects/{id}/tracks/observations`) and a dedicated **`ClassificationsPanel`** workspace (`Subject Profiles`, `Live Frame Inspector`, `Tag & Attire Explorer`, JSON export) with **zero censorship and zero effect on Stage 2**.

### 3.9 V4 — Ephemeral AWS EC2 (`ap-northeast-2` Seoul), S3 Storage, Tailscale Tunnel & Cost Controls
- **FR-31 Non-Deprecated Golden AMI & 5-Tier AZ-Aware Spot GPU Cascade**:
  - Dynamically resolve active AWS Deep Learning AMIs via SSM Parameter Store — primary **`Deep Learning Base OSS Nvidia Driver GPU AMI (Amazon Linux 2023)`** (`/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id`), with **Ubuntu 22.04 OSS Nvidia Driver DLAMI** and **AL2023 Proprietary Nvidia Driver DLAMI** as Base-AMI fallbacks (excluding the deprecated `"Single CUDA"` DLAMI branch).
  - Pre-bake a custom **Golden AMI** (~45s boot-to-GPU) bundling NVENC-enabled `ffmpeg`, `face_pipeline[colab]`, isolated Micromamba `dfl` (`TF 2.15.1` + `onnx==1.16.2`), `iperov/DeepFaceLab`, and `tailscale`.
  - Query live AZ offerings and Spot pricing across all AZs in the active region and cascade automatically across **`g6.2xlarge` Spot (~₱33/hr) → `g6.xlarge` Spot (~₱27/hr) → `g4dn.2xlarge` Spot (~₱19/hr) → `g5.2xlarge` Spot (~₱41/hr) → opt-in On-Demand** (disabled by default).
- **FR-32 Regional & Service-Quota Pre-Flight Readiness**:
  - Default to **`ap-northeast-2` (Seoul)** with one-config regional fallbacks to **`ap-northeast-1` (Tokyo, ~48–60 ms)** and **`ap-southeast-1` (Singapore, ~35–45 ms)**.
  - Run an automated pre-flight check querying AWS Service Quotas (`L-3819A6DF` for G/VT Spot vCPUs, `L-DB2E81BA` for On-Demand) and AZ offerings before S3 staging or launch, automatically stepping down to 4-vCPU `g6.xlarge` if quota is `4` and displaying actionable quota-increase guidance if quota is `0`.
- **FR-33 Hybrid S3 + Local NVMe Resumability & Pre-Stage-Before-Boot**:
  - Upload source videos, source datasets, and `track_edits.json` to S3 from the local PC **at ₱0 before EC2 boots** so Philippines ISP upload latency never burns EC2 minutes.
  - EC2 mounts its local 225–450 GB NVMe instance store (`/mnt/nvme_scratch`), syncs inputs/models from S3 at 5–10 Gbps (`$0/GB`), and streams only lightweight outputs (`metrics.jsonl`, `previews/*.png`, final `.dfm`, final MP4) back to the local PC (never downloading multi-GB raw DFL checkpoints over \$0.126/GB AWS internet egress).
  - Apply an S3 V2 Lifecycle Rule expiring transient scratch/raw/chunk objects after 14 days while preserving `models_cache/` and final outputs.
- **FR-34 Encrypted Ephemeral Tailscale WireGuard Tunnel (Zero Public Inbound Ports)**:
  - Launch EC2 in a Security Group with **0 public inbound rules** (no open SSH/HTTP ports).
  - Join the user's Tailnet on boot using a reusable **ephemeral** Tailscale auth key / OAuth client, exposing a local WireGuard-only telemetry/control daemon (`:8765`) for real-time GPU %/VRAM/power metrics, live `driver.log` SSE streaming, preview fetching, and instant graceful-checkpoint cancellation. Terminated nodes auto-vanish from Tailscale.
- **FR-35 IMDSv2 2-Minute Spot Interruption & 3-Layer Zero-Orphan Cleanup**:
  - **Layer 1 (Immediate Self-Termination + Batch Chaining)**: Drain all queued `aws` jobs back-to-back in a single boot, flush checkpoints/outputs to S3, then self-terminate immediately on queue empty, user Cancel (after checkpoint flush), or **2-minute idle timeout** (`ec2:TerminateInstances` + `shutdown -h now` + `InstanceInitiatedShutdownBehavior="terminate"` + `DeleteOnTermination=True` EBS).
  - **Layer 2 (IMDSv2 Spot Warning & Hard PHP Budget Cap)**: Poll IMDSv2 (with required session token on AL2023) every 5s for AWS's 2-minute Spot interruption notice and enforce a user-configurable per-session **Max PHP Budget / Max Hours Cap**, gracefully flushing checkpoints to S3 before terminating.
  - **Layer 3 (AWS CloudWatch Dead-Man's-Switch)**: Attach a CloudWatch alarm (`arn:aws:automate:<region>:ec2:terminate`) that terminates any instance stuck below `<5%` CPU utilization for 15 minutes even if the local PC loses power or internet.
- **FR-36 90–95%+ GPU Parallelization Across Stage 1, DFL & Stage 2**:
  - **Stage 1**: Run CPU MediaPipe Pose & Hands concurrently in a `ThreadPoolExecutor` alongside GPU SegFormer Clothes & NudeNet ONNX on keyframes, batch `2d106det`/`FairFace` face crops, and offload `draw_frame_annotations()` to a background CPU thread ahead of NVENC `AsyncVideoWriter`.
  - **DFL & Stage 2**: Run on 450 GB local NVMe with 8-vCPU `SampleGeneratorFace` multiprocessing, VRAM-scaled batch size (`batch_size=12` on L4 24 GB / `8` on T4 16 GB), async S3 checkpoint sync, and hardware dual-NVENC encoding.
- **FR-37 AWS Cloud Compute Studio UI (Full Colab Replacement)**:
  - Remove all Google Colab UI controls/targets from the React Studio and introduce a dedicated **AWS Cloud Compute Bar & Drawer** showing live instance state (`Stopped ₱0/hr` / `Pre-Staging S3` / `Booting Spot` / `Running g6.2xlarge` / `Flushing & Terminating`), live **GPU % & VRAM gauges**, real-time **PHP & USD Session Cost Meter**, Tailscale latency badge, Region & Spot/On-Demand controls, Max PHP Budget Cap input, live streaming `driver.log`, and a red **Checkpoint & Terminate Now** emergency kill switch.

---

## 4. Non-Functional Requirements

| Category | Requirement |
| :--- | :--- |
| **Cost Efficiency (PHP)** | Target **~₱33/hr** (`g6.2xlarge` Spot in Seoul) with **< ₱1.15** idle overhead per session via Pre-Stage-Before-Boot, Golden AMI (~45s boot), 2-min idle self-termination, and zero raw-checkpoint egress fees. |
| **GPU Utilization** | Sustain **90–95%+ GPU utilization** on EC2 L4/T4/A10G across Stage 1, DFL training, and Stage 2 via multi-core CPU/GPU overlap, NVMe scratchpad, and NVENC hardware encoding. |
| **Zero-Orphan Reliability** | Guarantee zero forgotten/orphaned EC2 instances or lingering EBS volumes via self-termination, `DeleteOnTermination=True`, IMDSv2 Spot flush, PHP budget caps, and CloudWatch dead-man's-switch alarms. |
| **Network Security** | Zero public inbound ports on EC2 Security Groups; all control, log streaming, and preview traffic flows exclusively over an encrypted ephemeral Tailscale WireGuard tunnel; least-privilege IAM Instance Profile scoped to a single S3 bucket and self-tagged EC2 termination. |
| **Memory & Audio Integrity** | Constant O(1) RAM during streaming video decode/encode; original or trimmed audio tracks preserved losslessly via stream copy. |
| **Responsible Use & Observational Isolation** | Demographic, body-part, clothing, and attire/nudity tags are strictly read-only observations with zero censorship or downstream pipeline impact. Intended strictly for authorized, consented creative/VFX, educational, and research footage. |

---

## 5. Phasing & Deliverables

- **V1 (Phases 0–6 — Complete)**: Core `face_pipeline` package, SCRFD + ArcFace Re-ID Stage 1, non-destructive `TrackResolver`, Stage 2A `InSwapper` + enhancer/occluder, FastAPI + React QA Studio.
- **V2 (Phases 7–11 — Complete, superseded by V3 trainer)**: 478-pt MediaPipe FaceLandmarker, BiSeNet 19-class parsing, Source Diversity Audit, hard 5-minute cap, Cinema `VFXCompositor`, 3-step React Studio UI.
- **V3 (Phases 12–18 — Complete)**: Real DeepFaceLab Whole-Face SAEHD + `.dfm` swapper, `LaMa` jaw/neck inpainting, Optical-Flow temporal deflicker, NVMe/async GPU optimization, and Phase 18 Rich Multi-Modal Stage 1 Annotations + dedicated `ClassificationsPanel` UI (`89` Python tests + `19` frontend Vitest tests passing).
- **V4 (Phases 19–24 — Completed)**: Migration from Google Colab/Drive to ephemeral AWS EC2 (`g6.2xlarge`/`g5.2xlarge` Spot in `ap-northeast-2` Seoul with 5-tier GPU & regional fallbacks), Golden AMI + NVENC FFmpeg, S3 resumable storage + Pre-Stage-Before-Boot, encrypted ephemeral Tailscale WireGuard control tunnel, 3-layer zero-orphan cleanup + PHP budget guardrails, 90–95%+ Stage 1/DFL/Stage 2 GPU parallelization, and full AWS Cloud Compute Studio UI.
- **V4.2 (Phase 25 — Active; Phases 26–28 Retired in V4.3)**: **Steep-Angle / Top-View Tracking Hardening**:
  - Triggered ROI-cropped rotated SCRFD rescue (`±20°`, `±35°`) on dropped active tracks, pitch-aware frontality scoring, bidirectional Lucas-Kanade optical-flow gap bridging (`<= 12` frames, blocked on scene cuts), and `DFMSwapperPlugin` steep-angle alignment continuity damping.
  - *(The experimental Stage 1 SAM 2 foreground-occluder greenscreen holdout from V4.2 was retired in V4.3 after live footage testing showed automatic CV object-box selection missed hands touching facial skin and added thousands of unneeded matte PNGs.)*
- **V4.3 (Phases 29–31 — Completed)**: **Sharp Traditional Dual-Edge Face Masking & Upgraded XSeg v2/v3**:
  - **Root-Cause Halo Fixes**: Eliminated the 31px pre-blur in `FaceCompositor`, fixed BGR channel order for native FaceFusion/DFL XSeg models, decoupled moving interior occlusions from `TemporalMaskSmoother` (zero hand ghosting/lag), and added a hard post-Laplacian + post-deflicker occlusion clamp so hands, fingers, hair, and glasses touching facial skin stay bit-exact with zero blurry halo bleed.
  - **Upgraded XSeg Models & Merge Tuner UX**: Registered `xseg_2.onnx` and `xseg_3.onnx` alongside `dfl_xseg.onnx` (`15` total ONNX/MediaPipe models), added Stage 2 sharp occlusion controls (`XSeg Model`, `Occluder Edge Blur 0–5px`, `Hand / Occluder Margin -12..+12px`, `Occluder Cutout Threshold 0.10–0.90`), and added a **Compare | Mask Debug** toggle in the 6-frame Merge Viewer showing green swap area vs. crisp red protected occlusions.
  - **16-Thread Parallel S3 Sync & Tailscale Resilience**: Parallelized S3 uploads/downloads with single-RTT fast small-file pulls, Windows `os.replace()` retry on transient file locks, non-blocking sync lock, and Tailscale 1.80+ CLI compatibility (`HKCU\Environment` fallback for `TAILSCALE_AUTH_KEY`).
- **V4.4 (Phase 32 — Completed)**: **Cross-Video Model Reuse, Shared Model Library & Fast SAEHD Fine-Tuning**:
  - **Shared Model Library + Cross-Project Discovery**: Auto-discovers every trained `.dfm` & SAEHD checkpoint across all projects, supports 1-click **Save to Library** (copying only lightweight `.dfm` + preview while linking S3 checkpoints by reference) and direct **Upload `.dfm`** for external DeepFaceLive models (`/api/model-library`).
  - **Path A — Instant Zero-Training `.dfm` Reuse (₱0 Training)**: Select any project's or library `.dfm` directly in **3. Merge** (with automatic S3 pre-staging & EC2 pull) and apply the 1-click **Cross-Video Compensation** VFX preset (`SOT` color transfer + 75% directional relighting + 12px LaMa jaw inpainting + 45% optical-flow deflicker + 55% skin-tone stabilizer + 15% CodeFormer + `XSeg v3`).
  - **Path B — Fast Cross-Video SAEHD Fine-Tune (`8k` / `15k` steps)**: Warm-starts a new project from an existing run's SAEHD checkpoint (local or same-region S3 `$0/GB`, non-destructive copy stripping `checkpoint_saved.json`, locking architecture), auto-inherits `data_src/aligned/` from `aligned_cache.tar` (skipping source re-upload/re-extraction with optional extra source merge), extracts **only** the new video's `data_dst`, and runs either **Same Target · New Scene (`8k`: 5k B → 3k C)** or **New Target Person (`15k`: 4k A → 7k B → 4k C)**.
- **V5 (Phases 33–38 — Completed)**: **Voice Studio — Frontier Open-Source Voice Cloning, Video Audio Mimicry, Custom-Recording Imitation & Mandatory Audio Approval Gate**:
  - **Hybrid Frontier Open-Source Engines (Isolated EC2 Micromamba `voice` env — ₱0 local PyTorch bloat)**: **Applio RVC v2** (`IAHispano/Applio`, 48 kHz, `RMVPE` F0 pitch, ContentVec + FAISS `.index`, NSF-HiFiGAN) for high-fidelity reusable voices preserving non-speech vocalizations (breaths, laughs, cries, grunts, moans, whispers, shouts), paired with **Seed-VC v2** (`Plachtaa/seed-vc`) for zero-shot / 5–30s short-clip conversion, behind a pluggable `BaseVoiceEngine` contract (ready for V5.1 Expressive TTS).
  - **Shared Reusable Voice Library (`models_cache/voice_library/`)**: Upload reference audio (`.wav`/`.mp3`/`.flac`/`.m4a`), upload reference videos (auto-extracting audio), or 1-click import audio directly from an existing project's `source_dataset` videos.
  - **Dual Conversion Workflows**:
    - **Mode 1 — Mimic Video Audio**: BS-RoFormer (`python-audio-separator`) vocal/BGM separation + optional UVR de-reverb + Silero VAD + SpeechBrain ECAPA-TDNN zero-token speaker clustering allowing **All Vocals** or selected speaker(s) + optional time ranges while leaving original BGM/SFX and non-selected speakers untouched.
    - **Mode 2 — Imitate Custom Recording**: Upload a recording or record live in-browser via `MediaRecorder` microphone capture, convert into the target voice, and optionally place/mix over the video's BGM/SFX bed.
  - **Mandatory User Audio Approval Gate & Lossless Local Mux (₱0)**: Every generated take starts at `approval_status = "pending_review"`, audited in a synced A/B waveform player (`Final Mix` | `Converted Dry` | `Isolated Vocals` | `Original`) with instant local ₱0 vocal/BGM dB remixing. `POST /api/projects/{id}/voice/takes/{take_id}/mux` strictly rejects non-approved takes (`HTTP 400`) and performs lossless H.264 stream-copy + 256k AAC muxing into `stage2/output_dubbed.mp4`, playable via the **Dubbed MP4** view in `VideoCanvasPlayer`.
- **V5.1 (Phases 39–41 — Completed)**: **₱0 Local CPU Face Compatibility Analyzer, Quick Candidate Screener & `DF-UDT` Architecture Mitigation**:
  - **8-Criterion Scale-Invariant Anthropometric & Visual Scoring (`0–100`)**: Runs 100% locally on Windows CPU in ~2–5 seconds (zero AWS) using cached MediaPipe 478-pt 3D FaceLandmarker + 52 ARKit blendshapes (filtering out blinking/talking/smiling frames) + OpenCV CIELAB across Eye-to-Face Ratio & Palpebral Aperture (`22%`), Face Aspect Ratio (`18%`), Vertical Facial Thirds (`15%`), Asymmetric Directional Jaw & Chin Silhouette (`12%`), Nose Proportions (`10%`), Mouth & Lip Proportions (`8%`), Brow Geometry (`5%`), and Skin Tone & Pose Overlap (`10%`), with critical-bottleneck damping to flag "mysterious third-person" morph risks before spending GPU credits.
  - **Canonical 478-pt Wireframe Visual Proof & Ranked Multi-Candidate Screener**: Renders a skull-width-normalized `512×512` Target (cyan) vs. Reference (emerald) contour overlay PNG and supports both **Active Dataset Compatibility Checks** and a **Quick Candidate Screener (`1–5` photos per named candidate + optional `1–3` Target Photo override)** persisted in a ranked leaderboard inside `2. Train (DFL)`.
  - **Advisory Warnings, `DF-UDT` Override & 1-Click Mitigation**: Surfaces non-blocking advisory banners above **Start Training**, exposes explicit `LIAE-UDT` vs. `DF-UDT` architecture selection with a backend pretrained safety guard (`HTTP 400` blocking incompatible LIAE weights from loading into `DF-UDT`), and provides **1-Click Apply Recommended Settings** updating training architecture/`true_face_power`/`ct_mode` and saving recommended Stage 2 VFX mitigations (`SOT` color transfer, `LaMa` jaw dilation, relighting) onto `ProjectManifest.recommended_vfx_config`.
- **V5.2 (Phases 42–44 — Completed)**: **`DF-UDT` Pretrained Base Manager, Real Checkpoint Introspection, `.zip`/Local Importer & Full-Face (`f`) Alignment**:
  - **Real `*_SAEHD_data.dat` Checkpoint Introspection**: Reads actual `archi`, `resolution`, `face_type`, `ae_dims`, `e_dims`, `d_dims`, `d_mask_dims`, `adabelief`, and `iterations` from every custom drop-in folder under `models_cache/dfl_pretrained/` (with `*_SAEHD_summary.txt` and `.npy` filename fallbacks), replacing hardcoded `liae-udt` / `256px` / `wf` assumptions.
  - **Zero-Login HuggingFace `dfl_df_256_f` + End-to-End Full-Face (`f`) Alignment**: Registers `dfl_df_256_f` (`dimanchkek/Deepfacelive-DFM-Models/Pretrained/model-DF-UDT256F.zip`, `256px`, `df-udt`, `f`, 447k iters, direct zero-login HF), maps `"f" -> "full_face"` in DFL extraction, and adds a matched ~1.22× tighter `FULL_FACE_TEMPLATE_256` alignment template in `landmarker.py` + `DFMSwapperPlugin` (auto-inferred from `run.json` / `meta.json`).
  - **Dual-Mode Pretrained Importer + Automatic S3 Pre-Staging & Structural Locking**: Supports importing 1–2 GB DeepfakeVFX Whole-Face `DF-UDT` archives (`WF 320` 540k iters, `WF 224` 1M iters, `WF 384` 1M iters) via streaming browser `.zip` upload or instant local Windows path (`.zip` or extracted folder) from both **`2. Train (DFL)`** and the top-bar **Shared Model Cache** drawer, automatically pre-stages custom bases to S3 (`models_cache/dfl_pretrained/<key>/`, ETag-skipped) at ₱0 before EC2 boots, enforces structural auto-locking (`resolution`/`archi`/`face_type`) on both frontend and backend, and prioritizes installed `WF` `DF-UDT` bases over `F` or `scratch` in V5.1 Compatibility 1-Click Mitigation.
