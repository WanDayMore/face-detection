import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Film,
  Mic,
  MicOff,
  Music,
  Play,
  Plus,
  RefreshCw,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  XCircle,
} from "lucide-react";
import { api } from "../api/client";
import type {
  JobTarget,
  ProjectManifest,
  SourceDiversityReport,
  VideoAudioAnalysis,
  VoiceConvertMode,
  VoiceEngineName,
  VoiceModelMeta,
  VoiceRecordingMeta,
  VoiceTakeMeta,
} from "../types";
import {
  approvalBadgeMeta,
  buildDefaultVoiceConvertConfig,
  canMuxVoiceTake,
  formatDb,
  formatSemitones,
  isVoiceReadyForEngine,
} from "../utils/voiceStudio";
import { AudioWaveformDeck, type AudioDeckSource } from "./AudioWaveformDeck";

interface VoiceStudioPanelProps {
  project: ProjectManifest;
  sourceDatasets: SourceDiversityReport[];
  awsOnline: boolean;
  onProjectMutated: () => void;
  onOpenJobs: () => void;
}

export function VoiceStudioPanel({
  project,
  sourceDatasets,
  awsOnline,
  onProjectMutated,
  onOpenJobs,
}: VoiceStudioPanelProps) {
  const [voices, setVoices] = useState<VoiceModelMeta[]>([]);
  const [selectedVoiceId, setSelectedVoiceId] = useState<string>("");
  const [stems, setStems] = useState<VideoAudioAnalysis | null>(null);
  const [recordings, setRecordings] = useState<VoiceRecordingMeta[]>([]);
  const [takes, setTakes] = useState<VoiceTakeMeta[]>([]);
  const [selectedTakeId, setSelectedTakeId] = useState<string>("");

  // New voice profile creator state
  const [showCreateVoice, setShowCreateVoice] = useState(false);
  const [newVoiceName, setNewVoiceName] = useState("");
  const [newVoiceEngine, setNewVoiceEngine] = useState<VoiceEngineName>("rvc_v2");
  const [newVoiceFiles, setNewVoiceFiles] = useState<File[]>([]);
  const [importDatasetId, setImportDatasetId] = useState<string>("");
  const [trainEpochs, setTrainEpochs] = useState<number>(200);
  const [creatingVoice, setCreatingVoice] = useState(false);
  const [trainingVoice, setTrainingVoice] = useState(false);

  // Conversion parameters state
  const [mode, setMode] = useState<VoiceConvertMode>("video_mimic");
  const [engine, setEngine] = useState<VoiceEngineName>("rvc_v2");
  const [selectedSpeakers, setSelectedSpeakers] = useState<string[]>([]);
  const [rangeStartStr, setRangeStartStr] = useState("");
  const [rangeEndStr, setRangeEndStr] = useState("");
  const [selectedRecordingId, setSelectedRecordingId] = useState<string>("");
  const [recordingOffsetSec, setRecordingOffsetSec] = useState<number>(0);
  const [f0UpKey, setF0UpKey] = useState<number>(0);
  const [f0Method, setF0Method] = useState<"rmvpe" | "fcpe" | "crepe">("rmvpe");
  const [indexRate, setIndexRate] = useState<number>(0.75);
  const [protect, setProtect] = useState<number>(0.33);
  const [diffusionSteps, setDiffusionSteps] = useState<number>(25);
  const [preserveBgm, setPreserveBgm] = useState<boolean>(true);
  const [target, setTarget] = useState<JobTarget>(awsOnline ? "aws" : "local");

  // Browser Mic Recorder state
  const [isRecordingMic, setIsRecordingMic] = useState(false);
  const [micSeconds, setMicSeconds] = useState(0);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const micChunksRef = useRef<Blob[]>([]);
  const micTimerRef = useRef<number | null>(null);

  // Local Remix & Approval / Mux state
  const [remixVocalDb, setRemixVocalDb] = useState<number>(0);
  const [remixBgmDb, setRemixBgmDb] = useState<number>(0);
  const [remixPreserveBgm, setRemixPreserveBgm] = useState<boolean>(true);
  const [remixLoudnessMatch, setRemixLoudnessMatch] = useState<boolean>(true);
  const [muxTargetVideo, setMuxTargetVideo] = useState<"swapped" | "source">(
    project.swapped_output_rel_path ? "swapped" : "source",
  );
  const [cacheBust, setCacheBust] = useState(0);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [vRes, sRes, rRes, tRes] = await Promise.all([
        api.listVoiceLibrary(),
        api.getProjectVoiceStems(project.project_id),
        api.listVoiceRecordings(project.project_id),
        api.listVoiceTakes(project.project_id),
      ]);
      setVoices(vRes.voices);
      setStems(sRes.stems);
      setRecordings(rRes.recordings);
      setTakes(tRes.takes);
      if (vRes.voices.length > 0) {
        setSelectedVoiceId((prev) =>
          prev && vRes.voices.some((v) => v.voice_id === prev) ? prev : vRes.voices[0].voice_id,
        );
      }
      if (rRes.recordings.length > 0) {
        setSelectedRecordingId((prev) =>
          prev && rRes.recordings.some((r) => r.recording_id === prev)
            ? prev
            : rRes.recordings[0].recording_id,
        );
      }
      if (tRes.takes.length > 0) {
        setSelectedTakeId((prev) =>
          prev && tRes.takes.some((t) => t.take_id === prev) ? prev : tRes.takes[0].take_id,
        );
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [project.project_id]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const activeVoice = voices.find((v) => v.voice_id === selectedVoiceId) ?? null;
  const activeTake = takes.find((t) => t.take_id === selectedTakeId) ?? null;

  useEffect(() => {
    if (activeVoice) {
      setEngine(activeVoice.pth_rel_path ? "rvc_v2" : activeVoice.engine);
    }
  }, [activeVoice]);

  useEffect(() => {
    if (activeTake) {
      setRemixVocalDb(activeTake.config.vocal_gain_db);
      setRemixBgmDb(activeTake.config.bgm_gain_db);
      setRemixPreserveBgm(activeTake.config.preserve_bgm);
      setRemixLoudnessMatch(activeTake.config.loudness_match);
    }
  }, [activeTake]);

  // --- Shared Voice Library Handlers ---
  const handleCreateVoice = async () => {
    if (!newVoiceName.trim()) {
      setError("Enter a name for the voice profile.");
      return;
    }
    if (newVoiceFiles.length === 0 && !importDatasetId) {
      setError("Upload reference audio/video clips or pick a Source Dataset to import vocals from.");
      return;
    }
    setCreatingVoice(true);
    setError(null);
    setStatusMsg(null);
    try {
      const created = await api.createVoiceProfile({
        name: newVoiceName.trim(),
        engine: newVoiceEngine,
        files: newVoiceFiles,
        importProjectId: importDatasetId ? project.project_id : undefined,
        importSourceDatasetId: importDatasetId || undefined,
      });
      await loadAll();
      setSelectedVoiceId(created.voice_id);
      setShowCreateVoice(false);
      setNewVoiceName("");
      setNewVoiceFiles([]);
      setImportDatasetId("");
      setStatusMsg(
        created.status === "ready"
          ? `Voice "${created.name}" ready for Seed-VC v2 (${created.dataset_duration_sec.toFixed(1)}s reference).`
          : `Created "${created.name}" (${created.dataset_clip_count} clips, ${created.dataset_duration_sec.toFixed(1)}s). Click "Train RVC v2" below.`,
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingVoice(false);
    }
  };

  const handleTrainVoice = async () => {
    if (!activeVoice) return;
    setTrainingVoice(true);
    setError(null);
    setStatusMsg(null);
    try {
      await api.trainVoiceProfile(activeVoice.voice_id, {
        engine: "rvc_v2",
        sample_rate: 48000,
        total_epochs: trainEpochs,
        f0_method: f0Method,
        separate_vocals_first: true,
        dereverb_dataset: true,
        target,
        auto_run_local: true,
      });
      await loadAll();
      setStatusMsg(`Queued Applio RVC v2 training (${trainEpochs} epochs) for "${activeVoice.name}".`);
      onOpenJobs();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setTrainingVoice(false);
    }
  };

  const handleDeleteVoice = async () => {
    if (!activeVoice) return;
    if (!window.confirm(`Delete voice profile "${activeVoice.name}" from Shared Voice Library?`)) return;
    try {
      await api.deleteVoiceProfile(activeVoice.voice_id);
      setSelectedVoiceId("");
      await loadAll();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  // --- Stem Separation & Speaker Detection ---
  const handlePrepareStems = async () => {
    setBusyMsg("Preparing stems...");
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.prepareProjectVoiceStems(project.project_id, {
        target,
        sync: target === "local",
        auto_run_local: true,
      });
      if (res.mode === "sync" && res.stems) {
        setStems(res.stems);
        setStatusMsg(`Extracted audio & detected ${res.stems.speakers.length} speaker(s).`);
      } else {
        setStatusMsg("Queued BS-RoFormer vocal/BGM separation & speaker detection on AWS EC2 GPU.");
        onOpenJobs();
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMsg(null);
    }
  };

  // --- Custom Recording Upload & Browser Mic Recorder ---
  const handleUploadRecording = async (file: File) => {
    setBusyMsg("Uploading recording...");
    setError(null);
    try {
      const rec = await api.uploadVoiceRecording(
        project.project_id,
        file,
        file.name.replace(/\.[^.]+$/, ""),
        "upload",
      );
      await loadAll();
      setSelectedRecordingId(rec.recording_id);
      setStatusMsg(`Uploaded "${rec.name}" (${rec.duration_sec.toFixed(1)}s).`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMsg(null);
    }
  };

  const startMicRecording = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Browser microphone API is unavailable in this context. Upload a recording file instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      micChunksRef.current = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) micChunksRef.current.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (micTimerRef.current) {
          window.clearInterval(micTimerRef.current);
          micTimerRef.current = null;
        }
        const blob = new Blob(micChunksRef.current, { type: rec.mimeType || "audio/webm" });
        if (blob.size > 0) {
          setBusyMsg("Saving mic recording...");
          try {
            const saved = await api.uploadVoiceRecording(
              project.project_id,
              blob,
              `Mic Take ${recordings.length + 1}`,
              "mic",
              "mic_recording.webm",
            );
            await loadAll();
            setSelectedRecordingId(saved.recording_id);
            setStatusMsg(`Saved mic recording "${saved.name}" (${saved.duration_sec.toFixed(1)}s).`);
          } catch (err: unknown) {
            setError(err instanceof Error ? err.message : String(err));
          } finally {
            setBusyMsg(null);
          }
        }
      };
      mediaRecRef.current = rec;
      rec.start();
      setIsRecordingMic(true);
      setMicSeconds(0);
      micTimerRef.current = window.setInterval(() => setMicSeconds((s) => s + 1), 1000);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Microphone permission denied.");
    }
  };

  const stopMicRecording = () => {
    if (mediaRecRef.current && mediaRecRef.current.state !== "inactive") {
      mediaRecRef.current.stop();
    }
    setIsRecordingMic(false);
  };

  // --- Generate Conversion Take ---
  const handleConvert = async () => {
    if (!activeVoice) {
      setError("Select or create a voice in the Shared Voice Library first.");
      return;
    }
    if (mode === "custom_recording" && !selectedRecordingId) {
      setError("Record with your microphone or upload an audio recording first.");
      return;
    }
    setBusyMsg("Generating voice take...");
    setError(null);
    setStatusMsg(null);
    try {
      const cfg = buildDefaultVoiceConvertConfig(activeVoice.voice_id);
      cfg.engine = engine;
      cfg.mode = mode;
      cfg.recording_id = mode === "custom_recording" ? selectedRecordingId : null;
      cfg.recording_offset_sec = mode === "custom_recording" ? recordingOffsetSec : 0;
      cfg.selected_speaker_ids = mode === "video_mimic" ? selectedSpeakers : [];
      const rs = Number(rangeStartStr);
      const re = Number(rangeEndStr);
      cfg.time_ranges =
        mode === "video_mimic" && rangeStartStr.trim() !== "" && rangeEndStr.trim() !== "" && re > rs
          ? [[rs, re]]
          : [];
      cfg.f0_up_key = f0UpKey;
      cfg.f0_method = f0Method;
      cfg.index_rate = indexRate;
      cfg.protect = protect;
      cfg.seed_vc_diffusion_steps = diffusionSteps;
      cfg.preserve_bgm = preserveBgm;

      const res = await api.createVoiceTake(project.project_id, {
        config: cfg,
        target,
        sync: target === "local",
        auto_run_local: true,
      });
      await loadAll();
      setSelectedTakeId(res.take.take_id);
      setCacheBust((v) => v + 1);
      if (res.mode === "sync") {
        setStatusMsg(`Take ${res.take.take_id} ready — audition below and Approve before muxing.`);
      } else {
        setStatusMsg(`Queued voice conversion take ${res.take.take_id} on AWS EC2 GPU.`);
        onOpenJobs();
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMsg(null);
    }
  };

  // --- Local ₱0 Remix, Mandatory Approval & Lossless Mux ---
  const handleRemixLocal = async () => {
    if (!activeTake) return;
    setBusyMsg("Remixing locally (₱0)...");
    setError(null);
    try {
      await api.remixVoiceTake(project.project_id, activeTake.take_id, {
        vocal_gain_db: remixVocalDb,
        bgm_gain_db: remixBgmDb,
        preserve_bgm: remixPreserveBgm,
        loudness_match: remixLoudnessMatch,
      });
      await loadAll();
      setCacheBust((v) => v + 1);
      setStatusMsg("Remixed locally at ₱0 — audition the updated Final Mix and Approve to unlock muxing.");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMsg(null);
    }
  };

  const handleApproval = async (decision: "approved" | "rejected") => {
    if (!activeTake) return;
    setBusyMsg(decision === "approved" ? "Approving take..." : "Rejecting take...");
    setError(null);
    try {
      await api.setVoiceTakeApproval(project.project_id, activeTake.take_id, decision);
      await loadAll();
      onProjectMutated();
      setStatusMsg(
        decision === "approved"
          ? `Approved ${activeTake.take_id}! Lossless video mux is now unlocked.`
          : `Marked ${activeTake.take_id} as rejected — tweak pitch/index/engine and generate a fresh take.`,
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMsg(null);
    }
  };

  const handleMuxVideo = async () => {
    if (!activeTake || !canMuxVoiceTake(activeTake)) return;
    setBusyMsg("Muxing approved audio into video (lossless ₱0)...");
    setError(null);
    try {
      const res = await api.muxApprovedVoiceTake(project.project_id, activeTake.take_id, muxTargetVideo);
      onProjectMutated();
      setStatusMsg(
        `Lossless dubbed MP4 ready (${res.dubbed_output_rel_path})! Switch the video player above to "Dubbed MP4".`,
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMsg(null);
    }
  };

  const deckSources: AudioDeckSource[] = useMemo(() => {
    const out: AudioDeckSource[] = [];
    if (activeTake?.mixed_audio_rel_path) {
      out.push({
        id: "mixed",
        label: "Final Mix (Voice + BGM)",
        url: `${api.assetUrl(project.project_id, activeTake.mixed_audio_rel_path)}?v=${cacheBust}`,
        peaks: activeTake.waveform_peaks,
        accentHex: "#34d399",
      });
    }
    if (activeTake?.dry_vocal_rel_path) {
      out.push({
        id: "dry",
        label: "Converted Voice (Dry)",
        url: `${api.assetUrl(project.project_id, activeTake.dry_vocal_rel_path)}?v=${cacheBust}`,
        peaks: activeTake.waveform_peaks,
        accentHex: "#38bdf8",
      });
    }
    if (stems?.original_audio_rel_path) {
      out.push({
        id: "original",
        label: "Original Video Audio",
        url: `${api.assetUrl(project.project_id, stems.original_audio_rel_path)}?v=${cacheBust}`,
        peaks: stems.waveform_peaks,
        accentHex: "#f59e0b",
      });
    }
    if (stems?.vocals_rel_path) {
      out.push({
        id: "vocals",
        label: "Original Isolated Vocals",
        url: `${api.assetUrl(project.project_id, stems.vocals_rel_path)}?v=${cacheBust}`,
        accentHex: "#a78bfa",
      });
    }
    return out;
  }, [activeTake, cacheBust, project.project_id, stems]);

  const voiceReady = isVoiceReadyForEngine(activeVoice, engine);

  return (
    <div className="space-y-3">
      {/* 1. Reference Voice Trainer & Shared Voice Library */}
      <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Volume2 className="w-4 h-4 text-violet-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              Voice Trainer &amp; Shared Library ({voices.length})
            </h3>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setShowCreateVoice((v) => !v)}
              className="px-2 py-0.5 rounded bg-violet-500/20 hover:bg-violet-500/30 border border-violet-400/40 text-[10px] font-semibold text-violet-200 inline-flex items-center gap-1"
            >
              <Plus className="w-3 h-3" />
              New Voice
            </button>
            <button
              type="button"
              onClick={loadAll}
              title="Refresh voice library & takes"
              className="p-1 rounded bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
            >
              <RefreshCw className="w-3 h-3" />
            </button>
          </div>
        </div>

        {showCreateVoice && (
          <div className="bg-studio-bg border border-violet-500/35 rounded-lg p-2.5 space-y-2 text-xs">
            <input
              type="text"
              value={newVoiceName}
              onChange={(e) => setNewVoiceName(e.target.value)}
              placeholder="Voice name (e.g. Subject A Studio Voice)"
              className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
            />
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              <button
                type="button"
                onClick={() => setNewVoiceEngine("rvc_v2")}
                className={`p-1.5 rounded border text-left ${
                  newVoiceEngine === "rvc_v2"
                    ? "bg-violet-500/20 border-violet-400 text-white"
                    : "bg-studio-card border-studio-border text-slate-400"
                }`}
              >
                <div className="font-semibold">Applio RVC v2 (Best)</div>
                <div className="text-[9px] text-slate-400">Train on 3–15m clips · 48kHz RMVPE</div>
              </button>
              <button
                type="button"
                onClick={() => setNewVoiceEngine("seed_vc_v2")}
                className={`p-1.5 rounded border text-left ${
                  newVoiceEngine === "seed_vc_v2"
                    ? "bg-sky-500/20 border-sky-400 text-white"
                    : "bg-studio-card border-studio-border text-slate-400"
                }`}
              >
                <div className="font-semibold">Seed-VC v2 (Short Clip)</div>
                <div className="text-[9px] text-slate-400">Zero-shot from 5–30s clip</div>
              </button>
            </div>

            <label className="block text-[11px] text-slate-300 space-y-1">
              <span>Upload Reference Audio or Videos (.wav, .mp3, .flac, .mp4)</span>
              <input
                type="file"
                multiple
                accept="audio/*,video/*"
                onChange={(e) => setNewVoiceFiles(Array.from(e.target.files ?? []))}
                className="w-full text-[11px] text-slate-300 file:mr-2 file:py-1 file:px-2 file:rounded file:border-0 file:bg-slate-800 file:text-slate-200"
              />
            </label>

            {sourceDatasets.some((d) => d.video_count > 0) && (
              <label className="block text-[11px] text-slate-400 space-y-1">
                <span>Or pull vocals directly from this project&apos;s Source Dataset videos</span>
                <select
                  value={importDatasetId}
                  onChange={(e) => setImportDatasetId(e.target.value)}
                  className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
                >
                  <option value="">(None — use uploaded files above)</option>
                  {sourceDatasets
                    .filter((d) => d.video_count > 0)
                    .map((d) => (
                      <option key={d.dataset_id} value={d.dataset_id}>
                        {d.name} ({d.video_count} reference video(s))
                      </option>
                    ))}
                </select>
              </label>
            )}

            <button
              type="button"
              disabled={creatingVoice}
              onClick={handleCreateVoice}
              className="w-full py-1.5 rounded-md bg-violet-500 hover:bg-violet-400 disabled:opacity-50 text-slate-950 font-semibold text-xs"
            >
              {creatingVoice ? "Creating Voice Profile..." : "Save Reference Voice Profile"}
            </button>
          </div>
        )}

        {voices.length === 0 ? (
          <p className="text-[11px] text-slate-400 bg-studio-bg border border-dashed border-studio-border rounded-md p-2.5 text-center">
            No saved voices yet. Click <strong>+ New Voice</strong> to train a reusable RVC v2 voice or add a 5–30s Seed-VC v2 reference clip.
          </p>
        ) : (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5">
              <select
                value={selectedVoiceId}
                onChange={(e) => setSelectedVoiceId(e.target.value)}
                className="flex-1 bg-studio-bg border border-studio-border rounded px-2 py-1.5 text-xs text-slate-100"
              >
                {voices.map((v) => (
                  <option key={v.voice_id} value={v.voice_id}>
                    {v.name} — {v.engine === "rvc_v2" ? "RVC v2" : "Seed-VC v2"} [{v.status}] ({v.dataset_duration_sec.toFixed(0)}s)
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={handleDeleteVoice}
                title="Delete selected voice"
                className="p-1.5 rounded bg-studio-bg hover:bg-rose-950/50 border border-studio-border text-slate-400 hover:text-rose-300"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>

            {activeVoice && (
              <div className="bg-studio-bg border border-studio-border rounded-md p-2 space-y-2 text-[11px]">
                <div className="flex flex-wrap items-center justify-between gap-1">
                  <span className="text-slate-300">
                    {activeVoice.dataset_clip_count} clip(s) · {activeVoice.dataset_duration_sec.toFixed(1)}s
                    {activeVoice.pth_rel_path ? ` · ${activeVoice.current_epoch} ep trained` : ""}
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-semibold capitalize ${
                      activeVoice.status === "ready"
                        ? "bg-emerald-500/20 text-emerald-300"
                        : activeVoice.status === "failed"
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-amber-500/20 text-amber-300"
                    }`}
                  >
                    {activeVoice.status}
                  </span>
                </div>

                {activeVoice.reference_clip_rel_path && (
                  <audio
                    controls
                    src={api.voiceLibraryAudioUrl(activeVoice.voice_id, "reference")}
                    className="w-full h-7"
                  />
                )}

                {!activeVoice.pth_rel_path && (
                  <div className="flex items-center gap-2 pt-1 border-t border-studio-border/60">
                    <label className="inline-flex items-center gap-1 text-[10px] text-slate-400">
                      <span>Epochs</span>
                      <input
                        type="number"
                        min={50}
                        max={600}
                        step={25}
                        value={trainEpochs}
                        onChange={(e) => setTrainEpochs(Number(e.target.value) || 200)}
                        className="w-14 bg-studio-card border border-studio-border rounded px-1.5 py-0.5 text-slate-100 font-mono"
                      />
                    </label>
                    <button
                      type="button"
                      disabled={trainingVoice}
                      onClick={handleTrainVoice}
                      className="flex-1 py-1 px-2 rounded bg-violet-500 hover:bg-violet-400 disabled:opacity-50 text-slate-950 font-semibold text-[11px] inline-flex items-center justify-center gap-1"
                    >
                      <Sparkles className="w-3 h-3" />
                      {trainingVoice ? "Queuing Training..." : "Train Applio RVC v2 (48kHz)"}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* 2. Conversion Mode: Mimic Video Audio vs Imitate Custom Recording */}
      <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-2.5">
        <div className="inline-flex w-full rounded-lg bg-studio-bg p-0.5 border border-studio-border text-[11px]">
          <button
            type="button"
            onClick={() => setMode("video_mimic")}
            className={`flex-1 py-1.5 px-2 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
              mode === "video_mimic"
                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Music className="w-3 h-3" />
            Mimic Video Audio
          </button>
          <button
            type="button"
            onClick={() => setMode("custom_recording")}
            className={`flex-1 py-1.5 px-2 rounded-md font-medium inline-flex items-center justify-center gap-1 transition ${
              mode === "custom_recording"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Mic className="w-3 h-3" />
            Imitate Recording
          </button>
        </div>

        {mode === "video_mimic" ? (
          <div className="space-y-2 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-300 font-medium">
                BS-RoFormer Stems &amp; Speakers
              </span>
              <button
                type="button"
                disabled={Boolean(busyMsg)}
                onClick={handlePrepareStems}
                className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-studio-border text-[10px] text-sky-300 font-medium"
              >
                {stems ? "Re-Split Stems" : "Separate Vocals & Speakers"}
              </button>
            </div>

            {stems ? (
              <div className="bg-studio-bg border border-studio-border rounded-md p-2 space-y-1.5">
                <div className="flex items-center justify-between text-[10px] text-slate-400">
                  <span>
                    Duration {stems.duration_sec.toFixed(1)}s · {stems.speakers.length} speaker(s)
                  </span>
                  <span className="text-emerald-300">
                    {selectedSpeakers.length === 0
                      ? "Converting All Vocals"
                      : `Converting ${selectedSpeakers.length} speaker(s)`}
                  </span>
                </div>
                {stems.speakers.map((spk) => {
                  const checked = selectedSpeakers.includes(spk.speaker_id);
                  return (
                    <div
                      key={spk.speaker_id}
                      className="flex items-center justify-between gap-2 p-1.5 rounded bg-studio-card/70 border border-studio-border/70"
                    >
                      <label className="inline-flex items-center gap-1.5 text-slate-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) =>
                            setSelectedSpeakers((prev) =>
                              e.target.checked
                                ? [...prev, spk.speaker_id]
                                : prev.filter((id) => id !== spk.speaker_id),
                            )
                          }
                          className="accent-emerald-400"
                        />
                        <span className="font-medium">{spk.label}</span>
                        <span className="text-[10px] font-mono text-slate-400">
                          {spk.total_sec.toFixed(1)}s ({spk.segment_count} segs)
                        </span>
                      </label>
                      {spk.sample_rel_path && (
                        <audio
                          controls
                          src={api.assetUrl(project.project_id, spk.sample_rel_path)}
                          className="h-6 w-32"
                        />
                      )}
                    </div>
                  );
                })}
                <div className="grid grid-cols-2 gap-2 pt-1">
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    placeholder="Optional start (s)"
                    value={rangeStartStr}
                    onChange={(e) => setRangeStartStr(e.target.value)}
                    className="bg-studio-card border border-studio-border rounded px-2 py-1 text-[11px] text-slate-100"
                  />
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    placeholder="Optional end (s)"
                    value={rangeEndStr}
                    onChange={(e) => setRangeEndStr(e.target.value)}
                    className="bg-studio-card border border-studio-border rounded px-2 py-1 text-[11px] text-slate-100"
                  />
                </div>
              </div>
            ) : (
              <p className="text-[10px] text-slate-400">
                Click <strong>Separate Vocals &amp; Speakers</strong> to isolate vocals from background music/SFX (or generate directly to auto-split).
              </p>
            )}
          </div>
        ) : (
          <div className="space-y-2 text-[11px]">
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={isRecordingMic ? stopMicRecording : startMicRecording}
                className={`py-1.5 px-2 rounded-md font-semibold text-xs inline-flex items-center justify-center gap-1.5 ${
                  isRecordingMic
                    ? "bg-rose-500 hover:bg-rose-400 text-slate-950 animate-pulse"
                    : "bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/40 text-sky-200"
                }`}
              >
                {isRecordingMic ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                {isRecordingMic ? `Stop Mic (${micSeconds}s)` : "Record via Mic"}
              </button>
              <label className="py-1.5 px-2 rounded-md bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-200 font-medium text-xs inline-flex items-center justify-center gap-1.5 cursor-pointer">
                <Upload className="w-3.5 h-3.5 text-sky-400" />
                Upload Audio
                <input
                  type="file"
                  accept="audio/*,video/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleUploadRecording(f);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>

            {recordings.length > 0 && (
              <div className="space-y-1.5">
                <select
                  value={selectedRecordingId}
                  onChange={(e) => setSelectedRecordingId(e.target.value)}
                  className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1.5 text-xs text-slate-100"
                >
                  {recordings.map((r) => (
                    <option key={r.recording_id} value={r.recording_id}>
                      {r.name} ({r.source_kind === "mic" ? "Mic" : "Upload"} · {r.duration_sec.toFixed(1)}s)
                    </option>
                  ))}
                </select>
                <label className="flex items-center justify-between gap-2 text-slate-400">
                  <span>Placement Offset in Video (sec)</span>
                  <input
                    type="number"
                    min={0}
                    step={0.1}
                    value={recordingOffsetSec}
                    onChange={(e) => setRecordingOffsetSec(Math.max(0, Number(e.target.value) || 0))}
                    className="w-20 bg-studio-bg border border-studio-border rounded px-2 py-0.5 text-slate-100 font-mono"
                  />
                </label>
              </div>
            )}
          </div>
        )}

        {/* Engine & Vocal Imitation Controls */}
        <div className="bg-studio-bg border border-studio-border rounded-lg p-2.5 space-y-2 text-[11px]">
          <div className="grid grid-cols-2 gap-2">
            <label className="space-y-0.5">
              <span className="text-slate-400">Conversion Engine</span>
              <select
                value={engine}
                onChange={(e) => setEngine(e.target.value as VoiceEngineName)}
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              >
                <option value="rvc_v2">Applio RVC v2 (Trained · Best)</option>
                <option value="seed_vc_v2">Seed-VC v2 (Zero-Shot 5–30s)</option>
              </select>
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-400">Pitch Tracker</span>
              <select
                value={f0Method}
                onChange={(e) => setF0Method(e.target.value as typeof f0Method)}
                className="w-full bg-studio-card border border-studio-border rounded px-2 py-1 text-xs text-slate-100"
              >
                <option value="rmvpe">RMVPE (Best Breaths/Shouts)</option>
                <option value="fcpe">FCPE (Fast)</option>
                <option value="crepe">CREPE</option>
              </select>
            </label>
          </div>

          <label className="block space-y-0.5">
            <div className="flex items-center justify-between text-slate-300">
              <span>Pitch Shift (Semitones)</span>
              <div className="flex items-center gap-1">
                {[-12, 0, 12].map((st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setF0UpKey(st)}
                    className={`px-1.5 py-0.2 rounded text-[9px] font-mono border ${
                      f0UpKey === st
                        ? "bg-violet-500/25 border-violet-400 text-violet-200"
                        : "bg-studio-card border-studio-border text-slate-400"
                    }`}
                  >
                    {st > 0 ? `+${st}` : st}
                  </button>
                ))}
                <span className="font-mono text-violet-200 ml-1">{formatSemitones(f0UpKey)}</span>
              </div>
            </div>
            <input
              type="range"
              min={-18}
              max={18}
              step={1}
              value={f0UpKey}
              onChange={(e) => setF0UpKey(Number(e.target.value))}
              className="w-full accent-violet-400"
            />
          </label>

          {engine === "rvc_v2" ? (
            <div className="grid grid-cols-2 gap-2.5">
              <label className="block space-y-0.5">
                <div className="flex justify-between text-slate-300">
                  <span>Timbre Index Rate</span>
                  <span className="font-mono">{indexRate.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={indexRate}
                  onChange={(e) => setIndexRate(Number(e.target.value))}
                  className="w-full accent-violet-400"
                />
              </label>
              <label className="block space-y-0.5">
                <div className="flex justify-between text-slate-300">
                  <span>Breath/Consonant Protect</span>
                  <span className="font-mono">{protect.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.02}
                  value={protect}
                  onChange={(e) => setProtect(Number(e.target.value))}
                  className="w-full accent-emerald-400"
                />
              </label>
            </div>
          ) : (
            <label className="block space-y-0.5">
              <div className="flex justify-between text-slate-300">
                <span>Seed-VC Diffusion Steps</span>
                <span className="font-mono">{diffusionSteps}</span>
              </div>
              <input
                type="range"
                min={10}
                max={50}
                step={5}
                value={diffusionSteps}
                onChange={(e) => setDiffusionSteps(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            </label>
          )}

          <div className="flex items-center justify-between gap-2 pt-0.5">
            <label className="inline-flex items-center gap-1.5 text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={preserveBgm}
                onChange={(e) => setPreserveBgm(e.target.checked)}
                className="accent-emerald-400"
              />
              <span>Preserve Original BGM &amp; SFX</span>
            </label>
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value as JobTarget)}
              className="bg-studio-card border border-studio-border rounded px-2 py-1 text-[11px] text-slate-100"
            >
              <option value="aws">AWS EC2 GPU</option>
              <option value="local">Local CPU</option>
            </select>
          </div>
        </div>

        <button
          type="button"
          disabled={Boolean(busyMsg) || !activeVoice || !voiceReady}
          onClick={handleConvert}
          className="w-full py-2 px-3 rounded-lg bg-violet-500 hover:bg-violet-400 disabled:opacity-45 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
        >
          <Play className="w-3.5 h-3.5" />
          {busyMsg
            ? busyMsg
            : !voiceReady && activeVoice
              ? engine === "rvc_v2"
                ? "Train RVC v2 Above or Switch to Seed-VC v2"
                : "Reference Clip Missing"
              : "Generate Converted Audio Take (For Approval)"}
        </button>
      </section>

      {/* 3. Mandatory User Audio Approval Deck & Lossless Local Mux */}
      <section className="bg-studio-card border border-studio-border rounded-lg p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Sliders className="w-4 h-4 text-emerald-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              Audio Review &amp; Approval Gate ({takes.length})
            </h3>
          </div>
          {activeTake && (
            <span
              className={`px-2 py-0.5 rounded border text-[10px] font-semibold ${
                approvalBadgeMeta(activeTake.approval_status).pillClass
              }`}
            >
              {approvalBadgeMeta(activeTake.approval_status).label}
            </span>
          )}
        </div>

        {takes.length === 0 ? (
          <p className="text-[11px] text-slate-400 bg-studio-bg border border-dashed border-studio-border rounded-md p-2.5 text-center">
            Generated audio takes appear here for A/B auditioning, local ₱0 vocal/BGM balancing, and mandatory approval before muxing.
          </p>
        ) : (
          <div className="space-y-2.5">
            <select
              value={selectedTakeId}
              onChange={(e) => setSelectedTakeId(e.target.value)}
              className="w-full bg-studio-bg border border-studio-border rounded px-2 py-1.5 text-xs text-slate-100"
            >
              {takes.map((t) => (
                <option key={t.take_id} value={t.take_id}>
                  {t.take_id} — {t.voice_name} ({t.mode === "video_mimic" ? "Video Mimic" : "Recording"} · {t.engine}) [{t.approval_status}]
                </option>
              ))}
            </select>

            {activeTake && deckSources.length > 0 && (
              <AudioWaveformDeck sources={deckSources} defaultSourceId="mixed" />
            )}

            {/* Instant Local ₱0 Mix Rebalancer */}
            {activeTake?.status === "completed" && (
              <div className="bg-studio-bg border border-studio-border rounded-md p-2 space-y-2 text-[11px]">
                <div className="grid grid-cols-2 gap-2.5">
                  <label className="block space-y-0.5">
                    <div className="flex justify-between text-slate-300">
                      <span>Vocal Gain</span>
                      <span className="font-mono text-emerald-300">{formatDb(remixVocalDb)}</span>
                    </div>
                    <input
                      type="range"
                      min={-12}
                      max={12}
                      step={0.5}
                      value={remixVocalDb}
                      onChange={(e) => setRemixVocalDb(Number(e.target.value))}
                      className="w-full accent-emerald-400"
                    />
                  </label>
                  <label className="block space-y-0.5">
                    <div className="flex justify-between text-slate-300">
                      <span>BGM / SFX Gain</span>
                      <span className="font-mono text-sky-300">{formatDb(remixBgmDb)}</span>
                    </div>
                    <input
                      type="range"
                      min={-24}
                      max={6}
                      step={0.5}
                      value={remixBgmDb}
                      onChange={(e) => setRemixBgmDb(Number(e.target.value))}
                      className="w-full accent-sky-400"
                    />
                  </label>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-3 text-[10px] text-slate-300">
                    <label className="inline-flex items-center gap-1 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={remixPreserveBgm}
                        onChange={(e) => setRemixPreserveBgm(e.target.checked)}
                        className="accent-emerald-400"
                      />
                      Keep BGM
                    </label>
                    <label className="inline-flex items-center gap-1 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={remixLoudnessMatch}
                        onChange={(e) => setRemixLoudnessMatch(e.target.checked)}
                        className="accent-emerald-400"
                      />
                      Match Loudness
                    </label>
                  </div>
                  <button
                    type="button"
                    disabled={Boolean(busyMsg)}
                    onClick={handleRemixLocal}
                    className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-studio-border text-[10px] text-slate-100 font-medium"
                  >
                    Re-Mix Locally (₱0)
                  </button>
                </div>
              </div>
            )}

            {/* Explicit User Approval Buttons */}
            {activeTake?.status === "completed" && (
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={Boolean(busyMsg)}
                  onClick={() => handleApproval("approved")}
                  className={`py-1.5 px-2.5 rounded-md font-semibold text-xs inline-flex items-center justify-center gap-1 transition ${
                    activeTake.approval_status === "approved"
                      ? "bg-emerald-500 text-slate-950"
                      : "bg-emerald-500/20 hover:bg-emerald-500/35 border border-emerald-400/50 text-emerald-200"
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  {activeTake.approval_status === "approved" ? "Approved ✓" : "Approve Audio Take"}
                </button>
                <button
                  type="button"
                  disabled={Boolean(busyMsg)}
                  onClick={() => handleApproval("rejected")}
                  className="py-1.5 px-2.5 rounded-md bg-rose-500/15 hover:bg-rose-500/30 border border-rose-400/40 text-rose-200 font-medium text-xs inline-flex items-center justify-center gap-1"
                >
                  <XCircle className="w-3.5 h-3.5" />
                  Reject &amp; Retry
                </button>
              </div>
            )}

            {/* Strictly Gated Lossless Local Video Mux */}
            <div className="border-t border-studio-border pt-2 flex items-center gap-2">
              <select
                value={muxTargetVideo}
                onChange={(e) => setMuxTargetVideo(e.target.value as "swapped" | "source")}
                className="bg-studio-bg border border-studio-border rounded px-2 py-1.5 text-xs text-slate-100"
              >
                <option value="swapped" disabled={!project.swapped_output_rel_path}>
                  Swapped MP4 {!project.swapped_output_rel_path ? "(Render Step 3 first)" : ""}
                </option>
                <option value="source">Source MP4</option>
              </select>
              <button
                type="button"
                disabled={Boolean(busyMsg) || !canMuxVoiceTake(activeTake)}
                onClick={handleMuxVideo}
                className="flex-1 py-1.5 px-2.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-slate-950 font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition"
              >
                <Film className="w-3.5 h-3.5" />
                Mux Approved Audio (₱0)
              </button>
            </div>
          </div>
        )}

        {statusMsg && <p className="text-xs text-emerald-300">{statusMsg}</p>}
        {error && <p className="text-xs text-rose-400">{error}</p>}
      </section>
    </div>
  );
}
