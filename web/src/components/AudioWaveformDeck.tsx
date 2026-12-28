import { useEffect, useRef, useState } from "react";
import { Pause, Play, Volume2 } from "lucide-react";

export interface AudioDeckSource {
  id: string;
  label: string;
  url: string;
  peaks?: number[];
  accentHex: string;
}

interface AudioWaveformDeckProps {
  sources: AudioDeckSource[];
  defaultSourceId?: string;
}

export function AudioWaveformDeck({ sources, defaultSourceId }: AudioWaveformDeckProps) {
  const [activeId, setActiveId] = useState<string>(defaultSourceId ?? sources[0]?.id ?? "");
  const [playing, setPlaying] = useState(false);
  const [curTime, setCurTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const pendingSeekRef = useRef<{ time: number; resume: boolean } | null>(null);

  useEffect(() => {
    if (sources.length > 0 && !sources.some((s) => s.id === activeId)) {
      setActiveId(defaultSourceId && sources.some((s) => s.id === defaultSourceId) ? defaultSourceId : sources[0].id);
    }
  }, [activeId, defaultSourceId, sources]);

  const activeSource = sources.find((s) => s.id === activeId) ?? sources[0] ?? null;

  const switchSource = (nextId: string) => {
    if (nextId === activeId) return;
    const el = audioRef.current;
    if (el) {
      pendingSeekRef.current = { time: el.currentTime, resume: !el.paused };
      el.pause();
    }
    setActiveId(nextId);
  };

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  };

  if (!activeSource) {
    return null;
  }

  const peaks = activeSource.peaks && activeSource.peaks.length > 0 ? activeSource.peaks : [];
  const progress = duration > 0 ? Math.min(1, curTime / duration) : 0;

  return (
    <div className="bg-studio-bg border border-studio-border rounded-lg p-2.5 space-y-2">
      {/* A/B Source Switcher Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="inline-flex flex-wrap rounded-md bg-studio-card p-0.5 border border-studio-border text-[10px] gap-0.5">
          {sources.map((src) => (
            <button
              key={src.id}
              type="button"
              onClick={() => switchSource(src.id)}
              className={`px-2 py-0.5 rounded font-medium transition ${
                src.id === activeSource.id
                  ? "bg-sky-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              {src.label}
            </button>
          ))}
        </div>
        <span className="text-[10px] font-mono text-slate-400">
          {curTime.toFixed(1)}s / {duration.toFixed(1)}s
        </span>
      </div>

      {/* Clickable Waveform Bar */}
      <div
        onClick={(e) => {
          const el = audioRef.current;
          if (!el || duration <= 0) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
          el.currentTime = frac * duration;
          setCurTime(el.currentTime);
        }}
        className="relative h-12 rounded bg-slate-950/90 border border-slate-800 px-1 flex items-center gap-[1px] cursor-pointer overflow-hidden"
        title="Click anywhere on waveform to seek — keeps position when A/B switching"
      >
        {peaks.length > 0 ? (
          peaks.map((pk, idx) => {
            const played = idx / peaks.length <= progress;
            return (
              <div
                key={idx}
                style={{
                  height: `${Math.max(10, Math.round(pk * 92))}%`,
                  backgroundColor: played ? activeSource.accentHex : "#334155",
                }}
                className="flex-1 rounded-sm transition-colors"
              />
            );
          })
        ) : (
          <div className="w-full h-1.5 rounded bg-slate-800 overflow-hidden">
            <div
              className="h-full transition-all"
              style={{ width: `${progress * 100}%`, backgroundColor: activeSource.accentHex }}
            />
          </div>
        )}
        <div
          style={{ left: `${progress * 100}%` }}
          className="absolute inset-y-0 w-0.5 bg-white/90 pointer-events-none"
        />
      </div>

      {/* Play Controls */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={togglePlay}
          className="px-2.5 py-1 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-[11px] inline-flex items-center gap-1"
        >
          {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
          {playing ? "Pause" : "Play"}
        </button>
        <span className="text-[10px] text-slate-400 inline-flex items-center gap-1 truncate">
          <Volume2 className="w-3 h-3 text-slate-400 shrink-0" />
          Auditioning: <strong className="text-slate-200">{activeSource.label}</strong>
        </span>
      </div>

      <audio
        ref={audioRef}
        src={activeSource.url}
        onLoadedMetadata={(e) => {
          const el = e.currentTarget;
          setDuration(Number.isFinite(el.duration) ? el.duration : 0);
          if (pendingSeekRef.current) {
            const { time, resume } = pendingSeekRef.current;
            pendingSeekRef.current = null;
            el.currentTime = Math.min(time, Number.isFinite(el.duration) ? el.duration : time);
            if (resume) el.play().catch(() => {});
          }
        }}
        onTimeUpdate={(e) => setCurTime(e.currentTarget.currentTime)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        className="hidden"
      />
    </div>
  );
}
