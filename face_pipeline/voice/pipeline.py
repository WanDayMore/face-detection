"""High-level V5 Voice Studio orchestrator: Stem Separation, Speaker Clustering, Voice Training & Take Conversion."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Literal

from face_pipeline.storage.schemas import (
    VideoAudioAnalysis,
    VoiceConvertConfig,
    VoiceModelMeta,
    VoiceTakeMeta,
    VoiceTrainConfig,
)
from face_pipeline.storage.workspace import WorkspaceManager

# Ensure built-in voice engines register themselves
from . import rvc_engine, seed_vc_engine
from .audio_io import (
    AUDIO_EXTENSIONS,
    build_speaker_mask_audio,
    compute_waveform_peaks,
    extract_audio_to_wav,
    mix_converted_audio,
    probe_audio_duration_sec,
)
from .base import BaseVoiceEngine, VoiceProgressCallback, voice_engine_registry
from .diarizer import diarize_vocals_wav
from .runtime import CommandRunner
from .separator import separate_vocals_and_bgm

logger = logging.getLogger(__name__)
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


class VoicePipelineRunner:
    """Orchestrates V5 voice training, BS-RoFormer stem separation, speaker masking, conversion & local remix."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        *,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        custom_engine: BaseVoiceEngine | None = None,
        voice_python: Path | None = None,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self.ws = workspace
        self.device = device
        self._custom_engine = custom_engine
        self._voice_python = voice_python
        self._command_runner = command_runner

    def _get_engine(self, name: str) -> BaseVoiceEngine:
        if self._custom_engine is not None:
            return self._custom_engine
        cls = voice_engine_registry.get(name)
        if cls is rvc_engine.ApplioRVCEngine:
            return cls(voice_python=self._voice_python, command_runner=self._command_runner)
        if cls is seed_vc_engine.SeedVCv2Engine:
            return cls(voice_python=self._voice_python, command_runner=self._command_runner)
        return cls()

    def prepare_video_stems(
        self,
        project_id: str,
        *,
        progress_cb: VoiceProgressCallback | None = None,
    ) -> VideoAudioAnalysis:
        """Extract original 48kHz audio, separate vocals/BGM via BS-RoFormer, and cluster speakers."""
        proj = self.ws.load_project(project_id)
        video_path = self.ws.resolve_project_path(project_id, proj.video.relative_path)
        stems_dir = self.ws.voice_stems_dir(project_id)
        stems_dir.mkdir(parents=True, exist_ok=True)

        orig_wav = stems_dir / "original_audio.wav"
        vocals_wav = stems_dir / "vocals.wav"
        inst_wav = stems_dir / "instrumental_bg.wav"

        if progress_cb:
            progress_cb(0.10, 1, 3, 0, 3, 0.0, "Extracting 48kHz stereo audio from source video...")
        _, duration_sec = extract_audio_to_wav(video_path, orig_wav, sample_rate=48000, channels=2)

        if progress_cb:
            progress_cb(0.40, 2, 3, 1, 3, 0.0, "Separating vocals & background music/SFX (BS-RoFormer)...")
        separate_vocals_and_bgm(
            orig_wav,
            vocals_wav,
            inst_wav,
            models_cache_dir=self.ws.models_dir,
            dereverb=False,
            voice_python=self._voice_python,
            command_runner=self._command_runner,
            allow_fallback_copy=True,
        )

        if progress_cb:
            progress_cb(0.75, 3, 3, 2, 3, 0.0, "Detecting speakers & speech segments (Silero VAD + ECAPA)...")
        speakers = diarize_vocals_wav(
            vocals_wav,
            stems_dir,
            rel_prefix="voice/stems",
            models_cache_dir=self.ws.models_dir,
            voice_python=self._voice_python,
            command_runner=self._command_runner,
        )

        peaks = compute_waveform_peaks(orig_wav, num_bins=200)
        analysis = VideoAudioAnalysis(
            project_id=project_id,
            duration_sec=duration_sec,
            sample_rate=48000,
            original_audio_rel_path="voice/stems/original_audio.wav",
            vocals_rel_path="voice/stems/vocals.wav",
            instrumental_rel_path="voice/stems/instrumental_bg.wav",
            speakers=speakers,
            waveform_peaks=peaks,
        )
        self.ws.save_video_audio_analysis(analysis)
        if progress_cb:
            progress_cb(1.0, 3, 3, 3, 3, 0.0, f"Audio stems ready ({len(speakers)} speaker(s) detected)")
        return analysis

    def train_voice(
        self,
        voice_id: str,
        config: VoiceTrainConfig | None = None,
        *,
        progress_cb: VoiceProgressCallback | None = None,
    ) -> VoiceModelMeta:
        """Clean reference audio/video dataset (optional BS-RoFormer) and train a reusable Shared Library voice."""
        meta = self.ws.load_voice_model(voice_id)
        cfg = config or meta.train_config
        vdir = self.ws.voice_model_dir(voice_id)
        raw_dir = vdir / "dataset_raw"
        clean_dir = vdir / "dataset_clean"
        clean_dir.mkdir(parents=True, exist_ok=True)

        meta.status = "training"
        meta.engine = cfg.engine
        meta.sample_rate = cfg.sample_rate
        meta.total_epochs = cfg.total_epochs if cfg.engine == "rvc_v2" else 0
        meta.train_config = cfg
        meta.error = None
        self.ws.save_voice_model(meta)

        try:
            raw_files = sorted(
                p
                for p in (raw_dir.iterdir() if raw_dir.is_dir() else [])
                if p.is_file() and p.suffix.lower() in (AUDIO_EXTENSIONS | VIDEO_EXTS)
            )
            if not raw_files:
                raise ValueError(f"Voice '{meta.name}' has no uploaded reference audio or video clips.")

            # Step 1: Normalize all uploaded audio/video files to clean dry 48kHz vocal WAVs
            total_dur = 0.0
            for old in clean_dir.glob("*.wav"):
                old.unlink(missing_ok=True)

            for idx, rf in enumerate(raw_files):
                if progress_cb:
                    progress_cb(
                        0.05 + 0.10 * (idx / max(1, len(raw_files))),
                        1,
                        4,
                        idx,
                        len(raw_files),
                        0.0,
                        f"Preparing reference clip {idx + 1}/{len(raw_files)}: {rf.name}",
                    )
                norm_wav = clean_dir / f"raw_{idx:03d}.wav"
                _, dur = extract_audio_to_wav(rf, norm_wav, sample_rate=cfg.sample_rate, channels=1)
                if cfg.separate_vocals_first:
                    dry_wav = clean_dir / f"clip_{idx:03d}.wav"
                    bg_tmp = clean_dir / f"_bg_{idx:03d}.wav"
                    separate_vocals_and_bgm(
                        norm_wav,
                        dry_wav,
                        bg_tmp,
                        models_cache_dir=self.ws.models_dir,
                        dereverb=cfg.dereverb_dataset,
                        voice_python=self._voice_python,
                        command_runner=self._command_runner,
                        allow_fallback_copy=True,
                    )
                    norm_wav.unlink(missing_ok=True)
                    bg_tmp.unlink(missing_ok=True)
                else:
                    shutil.move(str(norm_wav), str(clean_dir / f"clip_{idx:03d}.wav"))
                total_dur += dur

            meta.dataset_clip_count = len(raw_files)
            meta.dataset_duration_sec = round(total_dur, 2)
            self.ws.save_voice_model(meta)

            # Step 2: Run engine training (Applio RVC v2 or Seed-VC v2 reference prep)
            engine = self._get_engine(cfg.engine)
            eff_device = "cpu" if self.device == "cpu" else "cuda"
            res = engine.train(
                voice_id=voice_id,
                dataset_clean_dir=clean_dir,
                output_dir=vdir,
                config=cfg,
                device=eff_device,
                progress_cb=progress_cb,
            )

            base_rel = f"models_cache/voice_library/{voice_id}"
            meta.pth_rel_path = f"{base_rel}/{res.pth_path.name}" if res.pth_path and res.pth_path.is_file() else None
            meta.index_rel_path = f"{base_rel}/{res.index_path.name}" if res.index_path and res.index_path.is_file() else None
            meta.reference_clip_rel_path = (
                f"{base_rel}/{res.reference_clip_path.name}"
                if res.reference_clip_path and res.reference_clip_path.is_file()
                else None
            )
            meta.current_epoch = res.epochs_completed
            meta.status = "ready"
            self.ws.save_voice_model(meta)
            return meta
        except Exception as exc:
            meta.status = "failed"
            meta.error = str(exc)
            self.ws.save_voice_model(meta)
            raise

    def convert_take(
        self,
        project_id: str,
        take_id: str,
        config: VoiceConvertConfig | None = None,
        *,
        progress_cb: VoiceProgressCallback | None = None,
    ) -> VoiceTakeMeta:
        """Convert video vocals (or a custom recording) into the trained voice, creating a `pending_review` take."""
        take = self.ws.load_voice_take(project_id, take_id)
        cfg = config or take.config
        voice_meta = self.ws.load_voice_model(cfg.voice_id)
        voice_dir = self.ws.voice_model_dir(cfg.voice_id)
        take_dir = self.ws.voice_take_dir(project_id, take_id)
        take_dir.mkdir(parents=True, exist_ok=True)

        take.status = "running"
        take.approval_status = "pending_review"
        take.approved_at = None
        take.error = None
        self.ws.save_voice_take(take)

        try:
            proj = self.ws.load_project(project_id)
            stems = self.ws.load_video_audio_analysis(project_id)
            bgm_wav: Path | None = None
            passthrough_wav: Path | None = None
            ref_vocal_wav: Path | None = None
            source_to_convert: Path

            if cfg.mode == "video_mimic":
                if stems is None or not stems.vocals_rel_path or not (
                    self.ws.resolve_project_path(project_id, stems.vocals_rel_path).is_file()
                ):
                    stems = self.prepare_video_stems(project_id, progress_cb=progress_cb)
                vocals_wav = self.ws.resolve_project_path(project_id, stems.vocals_rel_path or "voice/stems/vocals.wav")
                if cfg.preserve_bgm and stems.instrumental_rel_path:
                    cand_bg = self.ws.resolve_project_path(project_id, stems.instrumental_rel_path)
                    if cand_bg.is_file():
                        bgm_wav = cand_bg

                # Build optional speaker/time-range mask so non-selected speakers stay untouched
                selected_ranges: list[tuple[float, float]] = []
                if cfg.selected_speaker_ids:
                    sel_set = set(cfg.selected_speaker_ids)
                    for spk in stems.speakers:
                        if spk.speaker_id in sel_set:
                            for seg in spk.segments:
                                selected_ranges.append((seg.start_sec, seg.end_sec))
                for tr in cfg.time_ranges:
                    if len(tr) == 2 and tr[1] > tr[0]:
                        selected_ranges.append((float(tr[0]), float(tr[1])))

                if selected_ranges:
                    active_w, pass_w = build_speaker_mask_audio(
                        vocals_wav,
                        selected_ranges,
                        take_dir / "source_active_vocals.wav",
                        take_dir / "passthrough_vocals.wav",
                    )
                    source_to_convert = active_w
                    passthrough_wav = pass_w
                    ref_vocal_wav = active_w
                else:
                    source_to_convert = vocals_wav
                    ref_vocal_wav = vocals_wav
            else:
                # Mode 2: Custom Recording Imitation
                if not cfg.recording_id:
                    raise ValueError("Custom recording mode requires `recording_id`.")
                rec_meta = self.ws.load_voice_recording(project_id, cfg.recording_id)
                source_to_convert = self.ws.resolve_project_path(project_id, rec_meta.wav_rel_path)
                ref_vocal_wav = source_to_convert
                if cfg.preserve_bgm and stems is not None and stems.instrumental_rel_path:
                    cand_bg = self.ws.resolve_project_path(project_id, stems.instrumental_rel_path)
                    if cand_bg.is_file():
                        bgm_wav = cand_bg

            engine = self._get_engine(cfg.engine)
            eff_device = "cpu" if self.device == "cpu" else "cuda"
            dry_out = take_dir / "converted_vocal.wav"
            engine.convert(
                source_wav=source_to_convert,
                output_wav=dry_out,
                voice_meta=voice_meta,
                voice_dir=voice_dir,
                config=cfg,
                device=eff_device,
                progress_cb=progress_cb,
            )

            if progress_cb:
                progress_cb(0.90, 1, 1, 1, 1, 0.0, "Mixing converted voice with preserved BGM/SFX & loudness match...")

            mixed_out = take_dir / "mixed_output.wav"
            target_dur = proj.video.duration_sec if cfg.mode == "video_mimic" else (
                proj.video.duration_sec if bgm_wav is not None else None
            )
            _, dur = mix_converted_audio(
                dry_out,
                mixed_out,
                bgm_wav=bgm_wav,
                passthrough_vocal_wav=passthrough_wav,
                reference_vocal_wav=ref_vocal_wav,
                vocal_gain_db=cfg.vocal_gain_db,
                bgm_gain_db=cfg.bgm_gain_db,
                offset_sec=cfg.recording_offset_sec if cfg.mode == "custom_recording" else 0.0,
                target_duration_sec=target_dur,
                loudness_match=cfg.loudness_match,
            )

            take.dry_vocal_rel_path = f"voice/takes/{take_id}/converted_vocal.wav"
            take.mixed_audio_rel_path = f"voice/takes/{take_id}/mixed_output.wav"
            take.duration_sec = dur or probe_audio_duration_sec(mixed_out)
            take.waveform_peaks = compute_waveform_peaks(mixed_out, num_bins=200)
            take.status = "completed"
            take.approval_status = "pending_review"
            self.ws.save_voice_take(take)
            return take
        except Exception as exc:
            take.status = "failed"
            take.error = str(exc)
            self.ws.save_voice_take(take)
            raise

    def remix_take_local(
        self,
        project_id: str,
        take_id: str,
        *,
        vocal_gain_db: float,
        bgm_gain_db: float,
        preserve_bgm: bool,
        loudness_match: bool,
        recording_offset_sec: float | None = None,
    ) -> VoiceTakeMeta:
        """Instant local ₱0 remix of an existing converted take's dry vocal + preserved BGM/SFX."""
        take = self.ws.load_voice_take(project_id, take_id)
        if not take.dry_vocal_rel_path:
            raise ValueError("Voice take has no converted dry vocal track yet.")
        dry_wav = self.ws.resolve_project_path(project_id, take.dry_vocal_rel_path)
        if not dry_wav.is_file():
            raise FileNotFoundError(f"Dry converted vocal WAV missing: {dry_wav}")

        take_dir = self.ws.voice_take_dir(project_id, take_id)
        stems = self.ws.load_video_audio_analysis(project_id)
        proj = self.ws.load_project(project_id)

        bgm_wav: Path | None = None
        if preserve_bgm and stems and stems.instrumental_rel_path:
            cand = self.ws.resolve_project_path(project_id, stems.instrumental_rel_path)
            if cand.is_file():
                bgm_wav = cand

        pass_cand = take_dir / "passthrough_vocals.wav"
        passthrough_wav = pass_cand if pass_cand.is_file() else None
        ref_cand = take_dir / "source_active_vocals.wav"
        if not ref_cand.is_file() and stems and stems.vocals_rel_path:
            ref_cand = self.ws.resolve_project_path(project_id, stems.vocals_rel_path)
        ref_vocal_wav = ref_cand if ref_cand.is_file() else None

        offset = (
            float(recording_offset_sec)
            if recording_offset_sec is not None
            else (take.config.recording_offset_sec if take.mode == "custom_recording" else 0.0)
        )
        target_dur = proj.video.duration_sec if (take.mode == "video_mimic" or bgm_wav is not None) else None
        mixed_out = take_dir / "mixed_output.wav"
        _, dur = mix_converted_audio(
            dry_wav,
            mixed_out,
            bgm_wav=bgm_wav,
            passthrough_vocal_wav=passthrough_wav,
            reference_vocal_wav=ref_vocal_wav,
            vocal_gain_db=vocal_gain_db,
            bgm_gain_db=bgm_gain_db,
            offset_sec=offset if take.mode == "custom_recording" else 0.0,
            target_duration_sec=target_dur,
            loudness_match=loudness_match,
        )

        take.config = take.config.model_copy(
            update={
                "vocal_gain_db": vocal_gain_db,
                "bgm_gain_db": bgm_gain_db,
                "preserve_bgm": preserve_bgm,
                "loudness_match": loudness_match,
                "recording_offset_sec": offset,
            }
        )
        take.mixed_audio_rel_path = f"voice/takes/{take_id}/mixed_output.wav"
        take.duration_sec = dur
        take.waveform_peaks = compute_waveform_peaks(mixed_out, num_bins=200)
        # Remixing changes the final audio, so require fresh user approval before muxing
        take.approval_status = "pending_review"
        take.approved_at = None
        self.ws.save_voice_take(take)
        return take
