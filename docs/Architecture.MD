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
│   ├── dense/                        # 478-pt MediaPipe FaceLandmarker, BiSeNet 19-class parser, Diversity Audit & V5.1 Face Compatibility Analyzer
│   ├── dfl/                          # Real DeepFaceLab WF presets, multi-video exporter, TF 2.15 headless driver, DFLTrainerRunner
│   ├── stage2/                       # DFMSwapperPlugin (.dfm), InSwapper128, LaMa jaw inpaint, VFXCompositor, DIS Optical-Flow Stabilizer
│   └── voice/                        # [V5] Applio RVC v2 + Seed-VC v2 voice cloning, BS-RoFormer stems, ECAPA-TDNN diarizer, local PyAV/NumPy DSP
├── infra/
│   └── aws/                          # [V4/V5] Provisioning & Golden AMI scripts (main venv + isolated dfl & voice Micromamba envs)
│       ├── build_golden_ami.sh       # Builds AL2023 OSS Driver (+ Ubuntu 22.04 fallback) Golden AMI with NVENC FFmpeg + DFL env
│       ├── iam_worker_policy.json    # Least-privilege IAM policy (single S3 bucket + self-tagged EC2 terminate + CloudWatch)
│       ├── s3_lifecycle.json         # S3 V2 lifecycle policy (14-day expiry on raw/chunk scratch; retain models & final outputs)
│       └── setup_aws_infra.py        # One-shot S3 bucket, IAM role/profile, 0-inbound SG & Golden AMI bootstrapper
├── server/
│   ├── app.py                        # FastAPI app factory + compiled web/dist SPA mount
│   ├── state.py                      # AppState (local workspace, AWS EC2 manager, Tailscale client)
│   └── routes/                       # workspace.py, models_library.py, projects.py, media.py (HTTP 206), tracks.py (+ /observations), compatibility.py, training.py, voice.py, jobs.py (SSE), aws.py
├── web/                              # React 18 + Vite + TypeScript + Tailwind Studio UI (ClassificationsPanel, AWSComputeDrawer, FaceCompatibilityPanel, VoiceStudioPanel)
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
│   ├── dfm_library/<lib_id>/         # [V4.4] Shared Model Library (meta.json, model.dfm, preview.png)
│   ├── voice_library/<voice_id>/     # [V5] Shared Voice Library (meta.json, reference_media/, rvc/model.pth + .index, seed_vc/ref_clip.wav)
│   └── dfl_pretrained/               # Pretrained WF base weights (224 / 256 / 320 / custom)
├── jobs/                             # Pending/running/completed/failed atomic JobSpec JSONs
└── projects/<project_id>/
    ├── project.json                  # ProjectManifest
    ├── source/                       # Pre-staged source video (14-day lifecycle optional)
    ├── stage1/                       # chunks/chunk_*.jsonl, tracks_index.json, observations.json, thumbnails/, annotated_qa.mp4
    ├── edits/track_edits.json        # Non-destructive track repair operations
    ├── source_datasets/<ds_id>/      # Multi-video + photo source reference media & diversity report
    ├── training_runs/<run_id>/       # run.json, metrics.jsonl, previews/, dfl_workspace/model/ (14d raw expiry), model.dfm (retained)
    ├── voice/                        # [V5] stems/ (vocals/instrumental/dry), diarization (analysis.json + speaker clips), recordings/, takes/<take_id>/
    └── stage2/                       # merge_previews/, chunks/ (14d expiry), output_swapped.mp4, output_dubbed.mp4 (retained)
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
3. **Cross-Video Model Reuse, Shared Model Library & Fast SAEHD Fine-Tuning (V4.4 — Phase 32):**
   - **Shared Library & Cross-Project Discovery (`workspace.py`, `server/routes/models_library.py`):** `WorkspaceManager.discover_reusable_models()` unifies `models_cache/dfm_library/` (saved/uploaded `.dfm` models) with auto-discovered runs across all projects, checking local & S3 availability for `.dfm`, SAEHD checkpoints (`*_data.dat`), and `aligned_cache.tar`.
   - **Instant Cross-Video `.dfm` Staging (`stage2/pipeline.py`, `s3_sync.py`, `worker.py`, `server/state.py`):** `Stage2Runner._resolve_model_path()` safely resolves workspace-relative paths (`models_cache/dfm_library/...` or `projects/<other>/.../model.dfm`), and `S3WorkspaceSyncer.prestage_project_for_aws(extra_workspace_rel_paths=...)` + `AWSBatchWorker.sync_job_external_models_from_s3()` stage and fetch cross-project `.dfm`s transparently.
   - **Fast Cross-Video SAEHD Fine-Tuning (`dfl/presets.py`, `exporter.py`, `runner.py`, `server/routes/training.py`):** `DFLTrainerRunner.train()` warm-starts from a base run's SAEHD weights (local or same-region S3 `$0/GB`, stripping `checkpoint_saved.json` so steps start cleanly at `0 / target_steps`), extracts **only** `data_src/aligned/` via `unpack_src_aligned_from_tar()` (zero old `data_dst` leakage), locks base `resolution`/`archi`/`face_type`, skips `data_src` extraction when inherited, and executes `FINETUNE_PRESETS` (`same_target_new_scene` 8k B→C or `new_target_person` 15k A→B→C).

---

## V5 Architecture — Voice Studio: Frontier Open-Source Cloning, Video Mimicry & Mandatory Approval Gate (Phases 33–38)

1. **Isolated 3-Environment Compute Strategy (`face_pipeline/voice/runtime.py`, `infra/aws/build_golden_ami.sh`):**
   - Keeps local Windows CPU lightweight (PyAV + NumPy DSP only, zero local PyTorch).
   - EC2 Golden AMI Step `[5b/7]` (plus lazy on-demand bootstrap on older AMIs via `ensure_voice_runtime()`) provisions a dedicated Micromamba environment `/opt/face-pipeline/micromamba/envs/voice` (`python=3.10`, `torch==2.3.1+cu121`, `audio-separator[gpu]`, `speechbrain`, `faiss-cpu`, `IAHispano/Applio`, `Plachtaa/seed-vc`), isolated from DFL (`TF 2.15`, `numpy<2.0`) and the main ONNX-GPU venv.
2. **Audio DSP, Stem Separation & Zero-Token Diarization (`face_pipeline/voice/audio_io.py`, `separator.py`, `diarizer.py`):**
   - `audio_io.py` handles pure PyAV + NumPy audio extraction (`extract_audio_to_wav`), peak waveform downsampling, cosine-crossfaded speaker segment isolation (`build_speaker_mask_audio`), RMS loudness-matched mixing with `-1 dBFS` soft-clip protection (`mix_converted_audio`), and lossless H.264 stream-copy + 256k AAC muxing (`video/writer.py:mux_audio_into_video`).
   - `separator.py` runs BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) + optional UVR de-reverb in the `voice` env; `diarizer.py` runs Silero VAD + SpeechBrain `speechbrain/spkrec-ecapa-voxceleb` (Apache 2.0, zero HuggingFace token required) + agglomerative speaker clustering with 6s audition clips per detected speaker.
3. **Pluggable Voice Engine Contract & Pipeline Runner (`face_pipeline/voice/base.py`, `rvc_engine.py`, `seed_vc_engine.py`, `pipeline.py`):**
   - `BaseVoiceEngine` + `VoiceEngineRegistry` unify `ApplioRVCEngine` (`applio_rvc_v2`: `preprocess` → `extract rmvpe` → `train` → `index` & `infer`) and `SeedVCv2Engine` (`seed_vc_v2`: 5–30s reference clip prep & zero-shot conversion), ready for future V5.1 Expressive TTS plugins without API breakage.
   - `VoicePipelineRunner` orchestrates `VOICE_PREPARE_STEMS`, `VOICE_TRAIN_MODEL` (using sentinel `project_id="__voice_library__"` synced cleanly via `models_cache/voice_library/{voice_id}` in `s3_sync.py` & `AWSBatchWorker`), `VOICE_CONVERT_AUDIO` (`mimic_video` and `imitate_recording` modes), and instant local ₱0 `remix_take_local()`.
4. **Mandatory Approval Gate & Synced A/B Waveform Studio (`server/routes/voice.py`, `media.py`, `VoiceStudioPanel.tsx`, `AudioWaveformDeck.tsx`):**
   - Every generated `VoiceTakeMeta` begins at `approval_status="pending_review"`. `POST /api/projects/{id}/voice/takes/{take_id}/mux` enforces `approval_status == "approved"` (`HTTP 400` otherwise) before running lossless local H.264 stream-copy muxing into `stage2/output_dubbed.mp4` (`GET /api/projects/{id}/media/video?kind=dubbed`, HTTP 206 Byte-Range).
   - `VoiceStudioPanel.tsx` (`4. Voice` tab in `ReviewStudio.tsx`) provides Shared Voice Library management (including 1-click import from project `source_dataset` videos), RVC v2 training, BS-RoFormer speaker picker, in-browser `MediaRecorder` microphone recording, `AudioWaveformDeck.tsx` (instant playhead-preserving A/B flipping across `Final Mix` / `Converted Dry` / `Isolated Vocals` / `Original`), local ₱0 dB remixing, Approve/Reject controls, and **Dubbed MP4** playback in `VideoCanvasPlayer.tsx`.

---

## V5.1 Architecture — ₱0 Local CPU Face Compatibility Analyzer & Candidate Screener (Phases 39–41)

1. **Pure-CPU 478-pt Anthropometric Scorer & Wireframe Renderer (`face_pipeline/dense/compatibility.py`):**
   - `extract_facial_profile()` computes 16 scale-invariant ratios normalized by bizygomatic width (`234–454`) and face height (`10–152`), samples cheek/forehead CIELAB skin patches, and normalizes landmarks into a skull-width-anchored `512×512` similarity space (`234, 454, 168`) so relative eye, nose, lip, and jaw proportions render faithfully without distortion.
   - `score_compatibility_profiles()` filters strictly neutral frontal frames (`|yaw| ≤ 15°`, `|pitch| ≤ 12°`, `eye_blink < 0.22`, `mouth_open < 0.14`, `smile_score < 0.30`) with graceful relaxed fallback, computes 8 weighted criteria with asymmetric jaw risk (`LaMa`-fixable narrower reference jaw vs. clipped wider reference jaw) and critical-bottleneck damping on `eye_ratio` / `face_aspect`, and emits a `CompatibilityMitigation` (`LIAE-UDT` vs. `DF-UDT` + `true_face_power`, `SOT` color transfer, `LaMa` jaw dilate px).
   - `render_compatibility_wireframe_png()` renders a `512×512` dark-theme canonical contour overlay (Target cyan vs. Reference emerald) with inset neutral thumbnails and top-mismatch callouts.
2. **FastAPI Compatibility Routes & `DF-UDT` Safety Guard (`server/routes/compatibility.py`, `training.py`, `workspace.py`):**
   - Persists reports under `projects/<project_id>/compatibility/<report_id>/` ranked highest-score-first (`GET /api/projects/{id}/compatibility`), exposes `/evaluate-dataset`, `/screen-candidate` (`1–5` candidate photos + `track_id` OR `1–3` target override photos), `/overlay` (`image/png`), `/apply-vfx-mitigation` (persisting `ProjectManifest.recommended_vfx_config`), and `DELETE /{report_id}`.
   - Enforces an `HTTP 400` safety guard in `POST /api/projects/{id}/training/runs` blocking built-in LIAE pretrained bases from being paired with `df-ud` / `df-udt`.
3. **Studio UI Integration (`FaceCompatibilityPanel.tsx`, `TrainingStudioPanel.tsx`, `MergeTunerPanel.tsx`, `ReviewStudio.tsx`):**
   - Embeds `FaceCompatibilityPanel` in `2. Train (DFL)` with Active Dataset + Quick Candidate Screener tabs, ranked leaderboard, wireframe overlay viewer, 8-criterion bars, and **1-Click Apply Recommended Settings**.
   - Exposes `LIAE-UDT` vs. `DF-UDT` architecture selection + non-blocking Compatibility Advisory Banner in `TrainingStudioPanel.tsx`, and auto-applies persisted `recommended_vfx_config` mitigations in `MergeTunerPanel.tsx`.

---

## V5.2 Architecture — `DF-UDT` Pretrained Base Manager, Checkpoint Introspection & Full-Face (`f`) Alignment (Phases 42–44)

1. **Real Checkpoint Introspection & Safe Importers (`face_pipeline/models/registry.py`):**
   - `inspect_dfl_pretrained_dir()` reads pickled `*_SAEHD_data.dat` headers (`options.{resolution, face_type, archi, ae_dims, e_dims, d_dims, d_mask_dims, adabelief}` + `iter`), falling back cleanly to `*_SAEHD_summary.txt` regex parsing and `.npy` tensor naming (`decoder_src`/`decoder_dst` vs `inter_AB`), plus VRAM-safe batch/step defaults (`384px` capped at `batch_size=4` on 24 GB GPUs in `presets.py`).
   - Registers zero-login HuggingFace **`dfl_df_256_f`** (`256px`, `df-udt`, `f`, 447,515 iters, `ae256/e64/d64/m22`) in `DFL_PRETRAINED_SPECS`, adds zip-slip-guarded `import_dfl_pretrained_archive()`, local `.zip`/folder `import_dfl_pretrained_local_path()` (flattening nested `model/` wrappers), and built-in-protected `delete_custom_dfl_pretrained()`.
2. **End-to-End Full-Face (`f`) Alignment & S3 Custom Pretrain Sync (`exporter.py`, `landmarker.py`, `dfm_swapper.py`, `stage2/pipeline.py`, `s3_sync.py`, `server/state.py`, `worker.py`):**
   - `exporter.py` maps `{"wf": "whole_face", "f": "full_face", "head": "head"}`; `landmarker.py` adds `FULL_FACE_TEMPLATE_256` (~1.22× tighter brows-to-chin crop) and `HEAD_TEMPLATE_256`; `Stage2Runner._infer_dfm_face_type()` reads `face_type` from `TrackSwapAssignment` or sibling `run.json`/`meta.json` and threads it into `DFMSwapperPlugin` → `align_face_rigid_skull(..., face_type=...)`.
   - `S3WorkspaceSyncer.prestage_project_for_aws(..., dfl_pretrained_keys=...)`, `AppState._collect_dfl_pretrained_keys_*()`, and `AWSBatchWorker.sync_job_external_models_from_s3()` automatically sync custom `models_cache/dfl_pretrained/<key>/` weights to S3 at ₱0 before EC2 boots (ETag-skipped) and pull them onto EC2.
3. **FastAPI Routes, Backend Structural Auto-Lock & Studio UI (`server/routes/workspace.py`, `training.py`, `DFLPretrainedImportModal.tsx`, `WorkspaceHeader.tsx`, `TrainingStudioPanel.tsx`):**
   - Exposes `POST /api/workspace/dfl-pretrained/import-upload` (4 MB streaming chunks), `POST /api/workspace/dfl-pretrained/import-path`, and `DELETE /api/workspace/dfl-pretrained/{key}` (`HTTP 400` on catalog keys).
   - `POST /api/projects/{id}/training/runs` looks up both catalog and custom bases, auto-locks `resolution`, `archi`, and `face_type` to the selected checkpoint, and blocks cross-family mismatches (`DF`↔`LIAE`, `HTTP 400`).
   - `DFLPretrainedImportModal.tsx` powers dual-mode import from both **`2. Train (DFL)`** (inline `+ Import .zip / Folder` + `Locked to Pretrained` badge) and the top-bar **Shared Model Cache** drawer (`WorkspaceHeader.tsx`), while V5.1 `compatibility.py` & `web/src/utils/compatibility.ts` prioritize installed `WF` `DF-UDT` bases over `F` or `scratch`.
