import { describe, expect, it } from "vitest";
import type { VoiceModelMeta, VoiceTakeMeta } from "../../types";
import {
  approvalBadgeMeta,
  buildDefaultVoiceConvertConfig,
  canMuxVoiceTake,
  formatDb,
  formatSemitones,
  isVoiceReadyForEngine,
} from "../voiceStudio";

describe("voiceStudio utilities (V5)", () => {
  it("formats semitones and decibel values cleanly", () => {
    expect(formatSemitones(0)).toBe("0 st (Same)");
    expect(formatSemitones(6)).toBe("+6 st");
    expect(formatSemitones(-12)).toBe("-12 st");
    expect(formatDb(0)).toBe("0.0 dB");
    expect(formatDb(3.5)).toBe("+3.5 dB");
    expect(formatDb(-6)).toBe("-6.0 dB");
  });

  it("enforces mandatory approval gate before muxing", () => {
    const base = {
      status: "completed",
      approval_status: "pending_review",
      mixed_audio_rel_path: "voice/takes/t1/mixed_output.wav",
    } as VoiceTakeMeta;
    expect(canMuxVoiceTake(base)).toBe(false);
    expect(canMuxVoiceTake({ ...base, approval_status: "rejected" })).toBe(false);
    expect(canMuxVoiceTake({ ...base, approval_status: "approved", status: "running" })).toBe(false);
    expect(canMuxVoiceTake({ ...base, approval_status: "approved" })).toBe(true);
    expect(approvalBadgeMeta("approved").label).toBe("Approved");
    expect(approvalBadgeMeta("pending_review").label).toBe("Pending Approval");
  });

  it("checks voice readiness per engine and builds valid default config", () => {
    const seedOnly = {
      status: "ready",
      pth_rel_path: null,
      reference_clip_rel_path: "models_cache/voice_library/v1/reference_clip.wav",
    } as VoiceModelMeta;
    expect(isVoiceReadyForEngine(seedOnly, "rvc_v2")).toBe(false);
    expect(isVoiceReadyForEngine(seedOnly, "seed_vc_v2")).toBe(true);

    const trained = { ...seedOnly, pth_rel_path: "models_cache/voice_library/v1/model.pth" };
    expect(isVoiceReadyForEngine(trained, "rvc_v2")).toBe(true);

    const cfg = buildDefaultVoiceConvertConfig("v1");
    expect(cfg.engine).toBe("rvc_v2");
    expect(cfg.mode).toBe("video_mimic");
    expect(cfg.preserve_bgm).toBe(true);
  });
});
