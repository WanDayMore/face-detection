export type JobType =
  | "stage1_track"
  | "render_qa"
  | "stage2_swap"
  | "export_faceset"
  | "extract_dense_faceset"
  | "train_dfl_model"
  | "render_merge_preview"
  | "voice_prepare_stems"
  | "voice_train_model"
  | "voice_convert_audio";
export type JobTarget = "any" | "local" | "aws";
export type JobStatus = "pending" | "running" | "completed" | "failed" | "cancelled";
export type StageStatus = "not_started" | "queued" | "running" | "completed" | "failed";

export interface VideoMetadata {
  filename: string;
  relative_path: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
  has_audio: boolean;
  video_codec: string;
  audio_codec: string;
}

export interface Stage1Config {
  det_model_pack: string;
  det_size: [number, number];
  det_thresh: number;
  min_face_size: number;
  expected_primary_faces: number;
  reid_interval: number;
  reid_similarity_thresh: number;
  iou_match_thresh: number;
  max_lost_frames: number;
  max_gallery_size: number;
  scene_cut_threshold: number;
  low_confidence_thresh: number;
  chunk_frames: number;
  render_annotated_qa: boolean;
  qa_video_crf: number;
  enable_landmarks_106?: boolean;
  enable_demographics?: boolean;
  demographics_interval?: number;
  enable_body_annotations?: boolean;
  enable_clothes_annotations?: boolean;
  enable_attire_tags?: boolean;
  scene_analysis_interval?: number;
  qa_draw_landmarks_106?: boolean;
  qa_draw_demographics?: boolean;
  qa_draw_body_parts?: boolean;
  qa_draw_clothes?: boolean;
  qa_draw_attire_hud?: boolean;
  enable_steep_angle_rescue?: boolean;
  max_gap_bridge_frames?: number;
}

export interface Stage2Config {
  swapper_backend: string;
  swapper_model_path: string | null;
  enhancer_backend: "none" | "gfpgan" | "codeformer";
  enhancer_blend: number;
  use_occlusion_mask: boolean;
  color_transfer: boolean;
  landmark_smoothing: number;
  mask_feather_ratio: number;
  chunk_frames: number;
  output_crf: number;
  prefer_nvenc: boolean;
}

export interface FacesetExportConfig {
  track_ids: number[];
  image_size: 256 | 512;
  sample_every_n: number;
  min_det_score: number;
  max_images_per_track: number;
  export_masks: boolean;
}

export interface TrackSwapAssignment {
  track_id: number;
  enabled: boolean;
  mode: "reference_set" | "trained_model";
  ref_set_id: string | null;
  trained_backend: string | null;
  trained_model_path: string | null;
  face_type?: "wf" | "f" | "head" | null;
}

export interface ProjectManifest {
  project_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  video: VideoMetadata;
  stage1_config: Stage1Config;
  stage2_config: Stage2Config;
  stage1_status: StageStatus;
  stage2_status: StageStatus;
  annotated_qa_rel_path: string | null;
  swapped_output_rel_path: string | null;
  dubbed_output_rel_path?: string | null;
  approved_voice_take_id?: string | null;
  swap_assignments: TrackSwapAssignment[];
  recommended_vfx_config?: VFXBlendConfig | null;
  notes: string;
}

export type AttireState = "clothed" | "partially_clothed" | "naked" | "unknown";

export interface FaceDemographics {
  gender: "female" | "male" | "unknown";
  gender_score: number;
  gender_probs?: Record<string, number>;
  age: number | null;
  age_bracket: string | null;
  age_bracket_probs?: Record<string, number>;
  apparent_race: string | null;
  race_score: number | null;
  race_probs?: Record<string, number>;
  sample_count: number;
}

export interface BodyPartAnnotation {
  kind:
    | "hand_left"
    | "hand_right"
    | "hand"
    | "stomach"
    | "torso"
    | "foot_left"
    | "foot_right"
    | "feet"
    | "arm"
    | "leg";
  bbox: [number, number, number, number];
  score: number;
  track_id: number | null;
  exposure: "covered" | "exposed" | "unknown";
  keypoints: [number, number][];
}

export interface ClothingAnnotation {
  category: string;
  bbox: [number, number, number, number];
  score: number;
  area_ratio: number;
  track_id: number | null;
}

export interface AttireObservation {
  state: AttireState;
  score: number;
  track_id: number | null;
  tags: string[];
  exposed_regions: string[];
  covered_regions: string[];
}

export interface FrameDetection {
  track_id: number;
  bbox: [number, number, number, number];
  det_score: number;
  kps: [number, number][];
  kps_106?: [number, number][] | null;
  demographics?: FaceDemographics | null;
  reid_sim: number | null;
  has_embedding: boolean;
  interpolated?: boolean;
  rescue_angle_deg?: number | null;
}

export interface FrameRecord {
  frame_idx: number;
  pts_sec: number;
  is_scene_cut: boolean;
  faces: FrameDetection[];
  body_parts?: BodyPartAnnotation[];
  clothes?: ClothingAnnotation[];
  attire?: AttireObservation[];
  scene_tags?: string[];
}

export interface TrackSpan {
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  frame_count: number;
}

export interface AttireSpan {
  state: AttireState;
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  frame_count: number;
  tags: string[];
}

export interface BodyPartSummaryStat {
  kind: string;
  frame_count: number;
  presence_ratio: number;
  covered_frames: number;
  exposed_frames: number;
  best_frame: number;
  best_score: number;
}

export interface ClothingSummaryStat {
  category: string;
  frame_count: number;
  presence_ratio: number;
  mean_area_ratio: number;
  first_frame: number;
  best_frame: number;
}

export interface TrackObservationProfile {
  track_id: number;
  label: string;
  role: "primary" | "minor";
  ignored: boolean;
  frame_count: number;
  thumbnail_rel_path: string | null;
  demographics: FaceDemographics | null;
  dominant_attire: AttireState;
  attire_frame_counts: Record<string, number>;
  attire_ratios: Record<string, number>;
  attire_spans: AttireSpan[];
  body_parts: BodyPartSummaryStat[];
  wardrobe: ClothingSummaryStat[];
  observed_tags: string[];
}

export interface TagOccurrenceSpan {
  tag: string;
  total_frames: number;
  spans: TrackSpan[];
}

export interface ProjectObservationsReport {
  version: number;
  project_id: string;
  total_frames: number;
  fps: number;
  dominant_scene_attire: AttireState;
  scene_attire_ratios: Record<string, number>;
  scene_attire_spans: AttireSpan[];
  tracks: TrackObservationProfile[];
  scene_wardrobe: ClothingSummaryStat[];
  scene_body_parts: BodyPartSummaryStat[];
  tag_index: TagOccurrenceSpan[];
  updated_at: string;
}

export interface TrackSummary {
  track_id: number;
  label: string;
  role: "primary" | "minor";
  ignored: boolean;
  frame_count: number;
  first_frame: number;
  last_frame: number;
  first_sec: number;
  last_sec: number;
  mean_det_score: number;
  min_det_score: number;
  median_box_area: number;
  best_frame: number;
  thumbnail_rel_path: string | null;
  spans: TrackSpan[];
  demographics?: FaceDemographics | null;
  dominant_attire?: AttireState | null;
  attire_tags?: string[];
  clothing_tags?: string[];
}

export interface WarningMarker {
  frame_idx: number;
  pts_sec: number;
  kind:
    | "low_confidence"
    | "scene_cut_handoff"
    | "overlap"
    | "track_birth"
    | "steep_angle_bridge";
  track_ids: number[];
  score: number | null;
  message: string;
}

export interface TracksIndex {
  version: number;
  project_id: string;
  total_frames: number;
  fps: number;
  chunk_frames: number;
  chunk_files: string[];
  tracks: TrackSummary[];
  warnings: WarningMarker[];
  updated_at: string;
}

export type TrackEditOpKind = "merge" | "ignore" | "rename" | "split" | "reassign_range";

export interface TrackEditOp {
  id: string;
  op: TrackEditOpKind;
  source_track_ids?: number[] | null;
  target_track_id?: number | null;
  track_id?: number | null;
  ignored?: boolean | null;
  label?: string | null;
  at_frame?: number | null;
  new_track_id?: number | null;
  source_track_id?: number | null;
  start_frame?: number | null;
  end_frame?: number | null;
  created_at?: string;
}

export interface TrackEditFile {
  version: number;
  operations: TrackEditOp[];
  updated_at: string;
}

export interface ReferencePhotoReport {
  filename: string;
  relative_path: string;
  detected: boolean;
  det_score: number;
  face_size: number;
  sharpness: number;
  similarity_to_centroid: number | null;
  accepted: boolean;
  reason: string;
}

export interface ReferenceSetMeta {
  ref_set_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  photo_count: number;
  accepted_count: number;
  photos: ReferencePhotoReport[];
  centroid_embedding: number[] | null;
}

export interface JobSpec {
  job_id: string;
  project_id: string;
  job_type: JobType;
  target: JobTarget;
  status: JobStatus;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  updated_at: string;
  worker_id: string | null;
  worker_device: string | null;
  progress: number;
  current_chunk: number;
  total_chunks: number;
  processed_frames: number;
  total_frames: number;
  fps: number;
  message: string;
  error: string | null;
}

export interface WorkerHeartbeat {
  worker_id: string;
  target: JobTarget;
  hostname: string;
  device: string;
  gpu_name: string | null;
  status: "idle" | "busy" | "offline";
  current_job_id: string | null;
  updated_at: string;
  age_sec: number;
  online: boolean;
}

export interface ModelStatusItem {
  key: string;
  filename: string;
  stage: string;
  description: string;
  size_mb_approx: number;
  license_note: string;
  optional: boolean;
  installed: boolean;
  path: string;
  size_bytes?: number;
}

export interface SwapperBackendInfo {
  name: string;
  input_size: number;
  supports_multi_reference: boolean;
  requires_trained_checkpoint: boolean;
}

export interface DFLPretrainedItem {
  key: string;
  label: string;
  archi: string;
  resolution: number;
  face_type: string;
  ae_dims?: number | null;
  e_dims?: number | null;
  d_dims?: number | null;
  d_mask_dims?: number | null;
  iterations?: number | null;
  adabelief?: boolean | null;
  recommended_vram_gb?: number;
  default_steps: number;
  default_batch_size: number;
  size_mb_approx: number;
  description: string;
  source: "catalog" | "custom";
  installed: boolean;
  path: string;
}

export interface WorkspaceInfo {
  root: string;
  models_dir: string;
  aws_online: boolean;
  local_online: boolean;
  aws_session?: AWSSessionState;
  workers: WorkerHeartbeat[];
  models: ModelStatusItem[];
  dfl_pretrained: DFLPretrainedItem[];
  downloads: Record<string, { status: string; downloaded?: number; total?: number; error?: string | null }>;
  swapper_backends: SwapperBackendInfo[];
}

export interface ProjectDetailResponse {
  project: ProjectManifest;
  has_tracks: boolean;
  track_count: number;
  edit_count: number;
  reference_sets: ReferenceSetMeta[];
}

export interface FrameWindowResponse {
  start_frame: number;
  end_frame: number;
  labels: Record<string, string>;
  ignored_tracks: number[];
  frames: FrameRecord[];
}

// --- V3 Real DeepFaceLab (WF + .dfm), LaMa Jaw Inpainting & Temporal VFX Types ---

export interface TrimWindow {
  start_sec: number;
  end_sec: number;
}

export interface VFXBlendConfig {
  blend_mode: "laplacian" | "poisson" | "feathered";
  color_transfer_mode: "lct" | "sot" | "lab" | "none";
  directional_relight_strength: number;
  mask_erode_px: number;
  mask_blur_px: number;
  use_bisenet_parsing: boolean;
  use_xseg_occluder: boolean;
  xseg_model: "dfl_xseg" | "xseg_2" | "xseg_3";
  occluder_threshold: number;
  occluder_erode_px: number;
  occluder_edge_blur_px: number;
  jaw_inpaint_enabled: boolean;
  jaw_inpaint_dilate_px: number;
  grain_match_strength: number;
  temporal_mask_smoothing: number;
  temporal_deflicker_strength: number;
  temporal_color_stabilize: number;
  codeformer_strength: number;
}

export type TrainingPresetName =
  | "dfl_wf_224_fast"
  | "dfl_wf_256_rtm"
  | "dfl_wf_320_cinema"
  | "dfl_df_256_f";
export type FinetuneMode = "none" | "same_target_new_scene" | "new_target_person";

export interface TrainingConfig {
  preset: TrainingPresetName;
  pretrained_model: string;
  face_type: "wf" | "f" | "head";
  archi: "liae-ud" | "liae-udt" | "df-ud" | "df-udt";
  resolution: number;
  total_steps: number;
  batch_size: number;
  stage_a_frac: number;
  stage_b_frac: number;
  stage_c_frac: number;
  preview_interval: number;
  checkpoint_interval: number;
  eyes_mouth_prio: boolean;
  uniform_yaw: boolean;
  true_face_power: number;
  gan_power: number;
  ct_mode: "lct" | "rct" | "sot" | "mkl" | "none";
  use_xseg: boolean;
  extend_steps: number;
  force_stage: "auto" | "A" | "B" | "C";
  base_run_project_id?: string | null;
  base_run_id?: string | null;
  inherit_base_src_aligned?: boolean;
  finetune_mode?: FinetuneMode;
}

export interface SourceSampleReport {
  filename: string;
  relative_path: string;
  source_kind: "photo" | "video_frame";
  detected: boolean;
  accepted: boolean;
  det_score: number;
  sharpness: number;
  yaw_deg: number;
  pitch_deg: number;
  roll_deg: number;
  mean_luma: number;
  mouth_open: number;
  smile_score: number;
  eye_blink: number;
  cluster_id: number;
  reason: string;
}

export interface SourceDiversityReport {
  dataset_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  photo_count: number;
  video_count: number;
  video_filenames: string[];
  video_frames_extracted: number;
  accepted_count: number;
  yaw_coverage: number;
  pitch_coverage: number;
  expression_coverage: number;
  lighting_coverage: number;
  overall_score: number;
  readiness: "ready" | "fair" | "insufficient";
  missing_tips: string[];
  samples: SourceSampleReport[];
}

export interface TrainingMetricPoint {
  step: number;
  stage: "A" | "B" | "C";
  loss_total?: number;
  total_loss?: number;
  loss_src?: number;
  loss_dst?: number;
  src_loss?: number;
  dst_loss?: number;
  steps_per_sec?: number;
  lr?: number;
}

export interface TrainingRunMeta {
  run_id: string;
  project_id: string;
  track_id: number;
  source_dataset_id: string;
  pretrained_model: string;
  status: "queued" | "running" | "completed" | "failed" | "paused";
  current_step: number;
  target_steps: number;
  current_stage: "A" | "B" | "C";
  config: TrainingConfig;
  trim_window: TrimWindow | null;
  latest_loss: number | null;
  latest_preview_rel_path: string | null;
  preview_rel_paths: string[];
  checkpoint_rel_path: string | null;
  dfm_rel_path: string | null;
  inference_rel_path?: string | null;
  base_run_project_id?: string | null;
  base_run_id?: string | null;
  created_at: string;
  updated_at: string;
}

export interface LibraryModelEntry {
  model_id: string;
  name: string;
  notes: string;
  source_kind: "library_saved" | "library_uploaded" | "project_run";
  dfm_workspace_rel_path: string | null;
  has_dfm: boolean;
  can_finetune: boolean;
  has_inherited_src_aligned: boolean;
  base_project_id: string | null;
  base_project_name: string | null;
  base_run_id: string | null;
  resolution: number | null;
  archi: string | null;
  face_type: string | null;
  steps_trained: number;
  preview_workspace_rel_path: string | null;
  created_at: string;
  updated_at: string;
}

export interface TrainingRunDetailResponse extends TrainingRunMeta {
  metrics: TrainingMetricPoint[];
  aligned_gallery_rel_path?: string | null;
}

export interface DownloadRunArtifactsResponse {
  ok: boolean;
  run_id: string;
  local_dfl_workspace: string;
  downloaded_files: number;
  bytes_transferred: number;
  aligned_unpacked: boolean;
  src_aligned_count: number;
  dst_aligned_count: number;
  model_file_count: number;
}

export interface MergePreviewItem {
  frame_idx: number;
  pts_sec?: number;
  swapped_rel_path: string | null;
  compare_rel_path: string;
  mask_debug_rel_path?: string | null;
}

// --- V4 Ephemeral AWS EC2 + S3 + Tailscale Types ---

export interface AWSConfig {
  enabled: boolean;
  region: string;
  fallback_regions: string[];
  s3_bucket: string;
  s3_prefix: string;
  golden_ami_id: string;
  ami_os_preference: "al2023" | "ubuntu22" | "al2023_proprietary";
  preferred_instance_type: string;
  instance_cascade: string[];
  use_spot: boolean;
  require_fallback_confirmation: boolean;
  allow_ondemand_fallback: boolean;
  max_session_budget_php: number;
  max_session_hours: number;
  php_per_usd: number;
  idle_terminate_sec: number;
  s3_scratch_lifecycle_days: number;
  iam_instance_profile: string;
  security_group_name: string;
  security_group_id: string;
  subnet_id: string;
  tailscale_auth_key_env: string;
  tailscale_agent_port: number;
  auto_launch_ec2: boolean;
}

export interface SpotTierQuote {
  instance_type: string;
  gpu_name: string;
  vcpus: number;
  ram_gb: number;
  vram_gb: number;
  nvme_gb: number;
  available_azs: string[];
  cheapest_az: string | null;
  spot_usd_hr: number | null;
  spot_php_hr: number | null;
  ondemand_usd_hr: number;
  ondemand_php_hr: number;
  eligible_for_quota: boolean;
  notes: string;
}

export interface AWSPreflightReport {
  ok: boolean;
  region: string;
  account_id: string | null;
  caller_arn: string | null;
  spot_g_vcpu_quota: number;
  ondemand_g_vcpu_quota: number;
  quota_ok: boolean;
  quota_help_cmd: string;
  resolved_base_ami_id: string | null;
  resolved_base_ami_ssm_path: string | null;
  golden_ami_ready: boolean;
  s3_bucket_ready: boolean;
  tailscale_key_configured: boolean;
  recommended_tier: string | null;
  recommended_az: string | null;
  tier_quotes: SpotTierQuote[];
  warnings: string[];
  errors: string[];
  checked_at: string;
}

export type AWSSessionStatus =
  | "stopped"
  | "prestaging"
  | "booting"
  | "running"
  | "flushing"
  | "terminating"
  | "terminated"
  | "error";

export interface AWSSessionState {
  session_id: string;
  status: AWSSessionStatus;
  region: string;
  availability_zone: string | null;
  instance_id: string | null;
  instance_type: string | null;
  market_type: "spot" | "on_demand";
  hourly_usd: number;
  hourly_php: number;
  elapsed_sec: number;
  estimated_cost_usd: number;
  estimated_cost_php: number;
  max_budget_php: number;
  tailscale_hostname: string | null;
  tailscale_ip: string | null;
  tailscale_latency_ms: number | null;
  gpu_util_pct: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  gpu_temp_c: number | null;
  gpu_power_w: number | null;
  active_job_id: string | null;
  termination_reason: string | null;
  started_at: string | null;
  updated_at: string;
}

export interface AWSFallbackOption {
  instance_type: string;
  market_type: "spot" | "on_demand";
  gpu_name: string;
  vcpus: number;
  vram_gb: number;
  hourly_usd: number;
  hourly_php: number;
  available_azs: string[];
  recommended_az: string | null;
  label: string;
  note: string;
}

export interface AWSFallbackConfirmationPayload {
  code: "FALLBACK_CONFIRMATION_REQUIRED";
  detail: string;
  requested_tier: string;
  requested_market: "spot" | "on_demand";
  region: string;
  fallback_options: AWSFallbackOption[];
  attempts?: string[];
}

export interface AWSConfigResponse {
  config: AWSConfig;
  regions: Record<string, { region: string; label: string; est_ph_latency_ms: string; notes: string }>;
  instance_specs: Record<string, { instance_type: string; gpu_name: string; vcpus: number; vram_gb: number }>;
}

// --- V5 Frontier Open-Source Voice Studio Types ---

export type VoiceEngineName = "rvc_v2" | "seed_vc_v2";
export type VoiceConvertMode = "video_mimic" | "custom_recording";
export type VoiceApprovalStatus = "pending_review" | "approved" | "rejected";

export interface VoiceTrainConfig {
  engine: VoiceEngineName;
  sample_rate: 32000 | 40000 | 48000;
  total_epochs: number;
  save_every_epoch: number;
  batch_size: number;
  f0_method: "rmvpe" | "fcpe" | "crepe";
  separate_vocals_first: boolean;
  dereverb_dataset: boolean;
}

export interface VoiceConvertConfig {
  engine: VoiceEngineName;
  mode: VoiceConvertMode;
  voice_id: string;
  recording_id: string | null;
  recording_offset_sec: number;
  selected_speaker_ids: string[];
  time_ranges: [number, number][];
  f0_up_key: number;
  f0_method: "rmvpe" | "fcpe" | "crepe";
  index_rate: number;
  protect: number;
  rms_mix_rate: number;
  seed_vc_diffusion_steps: number;
  vocal_gain_db: number;
  bgm_gain_db: number;
  preserve_bgm: boolean;
  loudness_match: boolean;
}

export interface VoiceModelMeta {
  voice_id: string;
  name: string;
  notes: string;
  engine: VoiceEngineName;
  status: "draft" | "queued" | "training" | "ready" | "failed";
  sample_rate: number;
  current_epoch: number;
  total_epochs: number;
  dataset_clip_count: number;
  dataset_duration_sec: number;
  pth_rel_path: string | null;
  index_rel_path: string | null;
  reference_clip_rel_path: string | null;
  sample_preview_rel_path: string | null;
  train_config: VoiceTrainConfig;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface SpeakerSegment {
  speaker_id: string;
  start_sec: number;
  end_sec: number;
}

export interface SpeakerClusterSummary {
  speaker_id: string;
  label: string;
  total_sec: number;
  segment_count: number;
  sample_rel_path: string | null;
  segments: SpeakerSegment[];
}

export interface VideoAudioAnalysis {
  project_id: string;
  duration_sec: number;
  sample_rate: number;
  original_audio_rel_path: string | null;
  vocals_rel_path: string | null;
  instrumental_rel_path: string | null;
  speakers: SpeakerClusterSummary[];
  waveform_peaks: number[];
  updated_at: string;
}

export interface VoiceRecordingMeta {
  recording_id: string;
  project_id: string;
  name: string;
  source_kind: "upload" | "mic";
  wav_rel_path: string;
  duration_sec: number;
  waveform_peaks: number[];
  created_at: string;
}

export interface VoiceTakeMeta {
  take_id: string;
  project_id: string;
  voice_id: string;
  voice_name: string;
  mode: VoiceConvertMode;
  engine: VoiceEngineName;
  config: VoiceConvertConfig;
  status: "queued" | "running" | "completed" | "failed";
  approval_status: VoiceApprovalStatus;
  approved_at: string | null;
  dry_vocal_rel_path: string | null;
  mixed_audio_rel_path: string | null;
  duration_sec: number;
  waveform_peaks: number[];
  error: string | null;
  created_at: string;
  updated_at: string;
}

// --- V5.1 Local CPU Face Compatibility Analyzer & Candidate Screener ---

export type CompatibilityGrade = "excellent" | "good" | "moderate" | "high_risk";
export type CompatibilityDirection =
  | "match"
  | "ref_smaller"
  | "ref_larger"
  | "ref_narrower"
  | "ref_wider"
  | "ref_shorter"
  | "ref_longer"
  | "tone_shift";

export interface CompatibilityCriterionScore {
  key: string;
  label: string;
  weight: number;
  score: number;
  status: "good" | "warn" | "risk";
  ref_value_summary: string;
  target_value_summary: string;
  delta_pct: number;
  direction: CompatibilityDirection;
  explanation: string;
}

export interface CompatibilityMitigation {
  recommended_archi: "liae-udt" | "df-udt";
  recommended_pretrained_model: string;
  recommended_true_face_power: number;
  recommended_total_steps: number;
  recommended_ct_mode: "lct" | "rct" | "sot" | "mkl" | "none";
  recommended_jaw_inpaint_dilate_px: number;
  recommended_relight_strength: number;
  uses_scratch_df: boolean;
  summary: string;
  rationale: string[];
}

export interface FaceCompatibilityReport {
  report_id: string;
  project_id: string;
  mode: "source_dataset" | "quick_candidate";
  candidate_name: string;
  source_dataset_id: string | null;
  target_source: "track" | "target_photos";
  track_id: number | null;
  ref_samples_used: number;
  ref_neutral_used: number;
  target_samples_used: number;
  target_neutral_used: number;
  overall_score: number;
  grade: CompatibilityGrade;
  third_person_risk_summary: string;
  criteria: CompatibilityCriterionScore[];
  warnings: string[];
  mitigation: CompatibilityMitigation;
  overlay_rel_path: string | null;
  ref_thumb_rel_path: string | null;
  target_thumb_rel_path: string | null;
  created_at: string;
}
