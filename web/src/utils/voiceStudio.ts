import type { VoiceApprovalStatus, VoiceConvertConfig, VoiceModelMeta, VoiceTakeMeta } from "../types";

export function formatSemitones(st: number): string {
  if (st === 0) return "0 st (Same)";
  return st > 0 ? `+${st} st` : `${st} st`;
}

export function formatDb(db: number): string {
  const rounded = Math.round(db * 10) / 10;
  if (Math.abs(rounded) < 0.05) return "0.0 dB";
  return rounded > 0 ? `+${rounded.toFixed(1)} dB` : `${rounded.toFixed(1)} dB`;
}

export function canMuxVoiceTake(take: VoiceTakeMeta | null): boolean {
  return Boolean(
    take &&
      take.status === "completed" &&
      take.approval_status === "approved" &&
      take.mixed_audio_rel_path,
  );
}

export function approvalBadgeMeta(status: VoiceApprovalStatus): {
  label: string;
  pillClass: string;
} {
  if (status === "approved") {
    return {
      label: "Approved",
      pillClass: "bg-emerald-500/20 border-emerald-400/50 text-emerald-200",
    };
  }
  if (status === "rejected") {
    return {
      label: "Rejected",
      pillClass: "bg-rose-500/20 border-rose-400/50 text-rose-200",
    };
  }
  return {
    label: "Pending Approval",
    pillClass: "bg-amber-500/20 border-amber-400/50 text-amber-200",
  };
}

export function isVoiceReadyForEngine(voice: VoiceModelMeta | null, engine: "rvc_v2" | "seed_vc_v2"): boolean {
  if (!voice) return false;
  if (engine === "rvc_v2") {
    return voice.status === "ready" && Boolean(voice.pth_rel_path);
  }
  return Boolean(voice.reference_clip_rel_path);
}

export function buildDefaultVoiceConvertConfig(voiceId: string): VoiceConvertConfig {
  return {
    engine: "rvc_v2",
    mode: "video_mimic",
    voice_id: voiceId,
    recording_id: null,
    recording_offset_sec: 0,
    selected_speaker_ids: [],
    time_ranges: [],
    f0_up_key: 0,
    f0_method: "rmvpe",
    index_rate: 0.75,
    protect: 0.33,
    rms_mix_rate: 0.25,
    seed_vc_diffusion_steps: 25,
    vocal_gain_db: 0,
    bgm_gain_db: 0,
    preserve_bgm: true,
    loudness_match: true,
  };
}
