import { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Columns2,
  Eye,
  EyeOff,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import type { FrameRecord, ProjectManifest } from "../types";
import {
  computeContainedVideoRect,
  frameToTime,
  projectBox,
  projectPoint,
  timeToFrame,
  trackHexColor,
} from "../utils/overlayMath";
import { formatDuration } from "../utils/studioState";

export type VideoViewMode = "live_overlay" | "qa_video" | "swapped" | "side_by_side";

interface VideoCanvasPlayerProps {
  project: ProjectManifest;
  currentFrame: number;
  frameCache: Map<number, FrameRecord>;
  trackLabels: Record<string, string>;
  ignoredTracks: Set<number>;
  selectedTrackId: number | null;
  onFrameChange: (frameIdx: number) => void;
  onSelectTrack?: (trackId: number) => void;
}

export function VideoCanvasPlayer({
  project,
  currentFrame,
  frameCache,
  trackLabels,
  ignoredTracks,
  selectedTrackId,
  onFrameChange,
  onSelectTrack,
}: VideoCanvasPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const compareVideoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const [viewMode, setViewMode] = useState<VideoViewMode>("live_overlay");
  const [playing, setPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [showIgnored, setShowIgnored] = useState(false);

  const fps = project.video.fps || 30;
  const totalFrames = Math.max(1, project.video.frame_count);
  const hasQa = Boolean(project.annotated_qa_rel_path);
  const hasSwapped = Boolean(project.swapped_output_rel_path);

  // Sync external seeks (e.g. timeline click / warning jump) to the video element
  const lastReportedFrameRef = useRef<number>(currentFrame);
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;
    if (Math.abs(currentFrame - lastReportedFrameRef.current) >= 1) {
      const targetTime = frameToTime(currentFrame, fps);
      if (Math.abs(vid.currentTime - targetTime) > 0.5 / fps) {
        vid.currentTime = targetTime;
        if (compareVideoRef.current) {
          compareVideoRef.current.currentTime = targetTime;
        }
      }
      lastReportedFrameRef.current = currentFrame;
    }
  }, [currentFrame, fps]);

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = playbackRate;
    if (compareVideoRef.current) compareVideoRef.current.playbackRate = playbackRate;
  }, [playbackRate]);

  // Draw live bounding boxes, confidence scores, labels, and 5-pt landmarks onto HTML5 canvas
  const drawOverlay = useCallback(
    (frameIdx: number) => {
      const canvas = canvasRef.current;
      const stage = stageRef.current;
      if (!canvas || !stage) return;

      const dpr = window.devicePixelRatio || 1;
      const cw = stage.clientWidth;
      const ch = stage.clientHeight;
      if (cw <= 0 || ch <= 0) return;

      const targetW = Math.round(cw * dpr);
      const targetH = Math.round(ch * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      if (viewMode !== "live_overlay" || !showBoxes) return;

      const rec = frameCache.get(frameIdx);
      if (!rec) return;

      const videoW = videoRef.current?.videoWidth || project.video.width;
      const videoH = videoRef.current?.videoHeight || project.video.height;
      const rect = computeContainedVideoRect(cw, ch, videoW, videoH);

      if (rec.is_scene_cut) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.9)";
        ctx.fillRect(rect.x + 12, rect.y + 12, 92, 22);
        ctx.fillStyle = "#0b0f17";
        ctx.font = "bold 11px Inter, sans-serif";
        ctx.fillText("SCENE CUT", rect.x + 22, rect.y + 27);
      }

      for (const face of rec.faces) {
        const isIgnored = ignoredTracks.has(face.track_id);
        if (isIgnored && !showIgnored) continue;

        const color = isIgnored ? "#64748b" : trackHexColor(face.track_id);
        const box = projectBox(face.bbox, videoW, videoH, rect);
        const isSelected = selectedTrackId === face.track_id;

        ctx.save();
        if (isIgnored) ctx.setLineDash([5, 4]);
        ctx.strokeStyle = color;
        ctx.lineWidth = isSelected ? 3 : 2;
        ctx.strokeRect(box.x, box.y, box.width, box.height);
        ctx.restore();

        // Label + confidence pill
        const label = trackLabels[String(face.track_id)] ?? `Face ${face.track_id}`;
        const caption = `${label} · ${(face.det_score * 100).toFixed(0)}%${isIgnored ? " [ignored]" : ""}`;
        ctx.font = "600 12px Inter, sans-serif";
        const textW = ctx.measureText(caption).width;
        const pillH = 20;
        const pillY = Math.max(rect.y + 2, box.y - pillH - 2);
        ctx.fillStyle = color;
        ctx.fillRect(box.x, pillY, textW + 12, pillH);
        ctx.fillStyle = "#0b0f17";
        ctx.fillText(caption, box.x + 6, pillY + 14);

        // 5-point facial landmarks
        if (showLandmarks) {
          ctx.fillStyle = "#ffffff";
          for (const kp of face.kps) {
            const [lx, ly] = projectPoint(kp[0], kp[1], videoW, videoH, rect);
            ctx.beginPath();
            ctx.arc(lx, ly, 2.3, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    },
    [
      frameCache,
      ignoredTracks,
      project.video.height,
      project.video.width,
      selectedTrackId,
      showBoxes,
      showIgnored,
      showLandmarks,
      trackLabels,
      viewMode,
    ],
  );

  // Sync overlay continuously via requestAnimationFrame while playing + on any state/cache change
  useEffect(() => {
    let rafId = 0;
    const tick = () => {
      const vid = videoRef.current;
      if (vid && !vid.paused && !vid.ended) {
        const fidx = timeToFrame(vid.currentTime, fps, totalFrames);
        if (fidx !== lastReportedFrameRef.current) {
          lastReportedFrameRef.current = fidx;
          onFrameChange(fidx);
        }
        drawOverlay(fidx);
        if (compareVideoRef.current && Math.abs(compareVideoRef.current.currentTime - vid.currentTime) > 0.08) {
          compareVideoRef.current.currentTime = vid.currentTime;
        }
        rafId = requestAnimationFrame(tick);
      } else {
        drawOverlay(currentFrame);
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [currentFrame, drawOverlay, fps, onFrameChange, playing, totalFrames]);

  // Redraw on resize
  useEffect(() => {
    const onResize = () => drawOverlay(currentFrame);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [currentFrame, drawOverlay]);

  const togglePlay = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.play().catch(() => {});
      compareVideoRef.current?.play().catch(() => {});
      setPlaying(true);
    } else {
      vid.pause();
      compareVideoRef.current?.pause();
      setPlaying(false);
    }
  };

  const stepFrames = (delta: number) => {
    const vid = videoRef.current;
    if (vid && !vid.paused) {
      vid.pause();
      compareVideoRef.current?.pause();
      setPlaying(false);
    }
    const next = Math.max(0, Math.min(totalFrames - 1, currentFrame + delta));
    onFrameChange(next);
  };

  // Click directly on a face box on the canvas to select that Track ID
  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (viewMode !== "live_overlay" || !onSelectTrack) return;
    const stage = stageRef.current;
    const rec = frameCache.get(currentFrame);
    if (!stage || !rec) return;

    const bounds = stage.getBoundingClientRect();
    const cx = e.clientX - bounds.left;
    const cy = e.clientY - bounds.top;
    const videoW = videoRef.current?.videoWidth || project.video.width;
    const videoH = videoRef.current?.videoHeight || project.video.height;
    const rect = computeContainedVideoRect(bounds.width, bounds.height, videoW, videoH);

    for (const face of rec.faces) {
      const box = projectBox(face.bbox, videoW, videoH, rect);
      if (cx >= box.x && cx <= box.x + box.width && cy >= box.y && cy <= box.y + box.height) {
        onSelectTrack(face.track_id);
        return;
      }
    }
  };

  const primaryVideoSrc =
    viewMode === "qa_video" && hasQa
      ? api.videoUrl(project.project_id, "qa", project.updated_at)
      : viewMode === "swapped" && hasSwapped
        ? api.videoUrl(project.project_id, "swapped", project.updated_at)
        : api.videoUrl(project.project_id, "source");

  return (
    <section className="bg-studio-panel border border-studio-border rounded-xl overflow-hidden flex flex-col">
      {/* Top Mode & Overlay Bar */}
      <div className="px-3 py-2 border-b border-studio-border flex flex-wrap items-center justify-between gap-2 bg-studio-card/50">
        <div className="inline-flex rounded-lg bg-studio-bg p-0.5 border border-studio-border text-xs">
          <button
            type="button"
            onClick={() => setViewMode("live_overlay")}
            className={`px-2.5 py-1 rounded-md font-medium transition ${
              viewMode === "live_overlay"
                ? "bg-sky-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Source + Live Overlay
          </button>
          <button
            type="button"
            disabled={!hasQa}
            onClick={() => setViewMode("qa_video")}
            className={`px-2.5 py-1 rounded-md font-medium transition disabled:opacity-40 ${
              viewMode === "qa_video"
                ? "bg-sky-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Annotated QA MP4
          </button>
          <button
            type="button"
            disabled={!hasSwapped}
            onClick={() => setViewMode("swapped")}
            className={`px-2.5 py-1 rounded-md font-medium inline-flex items-center gap-1 transition disabled:opacity-40 ${
              viewMode === "swapped"
                ? "bg-emerald-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Sparkles className="w-3 h-3" />
            Swapped MP4
          </button>
          <button
            type="button"
            disabled={!hasSwapped}
            onClick={() => setViewMode("side_by_side")}
            className={`px-2.5 py-1 rounded-md font-medium inline-flex items-center gap-1 transition disabled:opacity-40 ${
              viewMode === "side_by_side"
                ? "bg-emerald-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Columns2 className="w-3 h-3" />
            Side-by-Side
          </button>
        </div>

        {viewMode === "live_overlay" && (
          <div className="flex items-center gap-2 text-[11px]">
            <button
              type="button"
              onClick={() => setShowBoxes((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded border ${
                showBoxes
                  ? "bg-sky-500/15 border-sky-500/40 text-sky-300"
                  : "bg-studio-bg border-studio-border text-slate-400"
              }`}
            >
              {showBoxes ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
              Boxes
            </button>
            <label className="inline-flex items-center gap-1 text-slate-300 select-none">
              <input
                type="checkbox"
                checked={showLandmarks}
                onChange={(e) => setShowLandmarks(e.target.checked)}
              />
              5-pt Landmarks
            </label>
            <label className="inline-flex items-center gap-1 text-slate-300 select-none">
              <input
                type="checkbox"
                checked={showIgnored}
                onChange={(e) => setShowIgnored(e.target.checked)}
              />
              Show Ignored
            </label>
          </div>
        )}
      </div>

      {/* Video Stage */}
      {viewMode === "side_by_side" && hasSwapped ? (
        <div className="grid grid-cols-2 bg-black aspect-video max-h-[54vh]">
          <div className="relative border-r border-studio-border">
            <span className="absolute top-2 left-2 z-10 px-2 py-0.5 rounded bg-black/70 text-[10px] text-slate-200">
              Original
            </span>
            <video
              ref={videoRef}
              src={api.videoUrl(project.project_id, "source")}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => setPlaying(false)}
              className="w-full h-full object-contain"
              playsInline
            />
          </div>
          <div className="relative">
            <span className="absolute top-2 left-2 z-10 px-2 py-0.5 rounded bg-emerald-500/80 text-[10px] font-semibold text-slate-950">
              Swapped
            </span>
            <video
              ref={compareVideoRef}
              src={api.videoUrl(project.project_id, "swapped", project.updated_at)}
              muted
              className="w-full h-full object-contain"
              playsInline
            />
          </div>
        </div>
      ) : (
        <div
          ref={stageRef}
          className="relative bg-black w-full aspect-video max-h-[54vh] flex items-center justify-center select-none"
        >
          <video
            ref={videoRef}
            src={primaryVideoSrc}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
            onLoadedMetadata={() => drawOverlay(currentFrame)}
            className="w-full h-full object-contain"
            playsInline
          />
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            className="absolute inset-0 w-full h-full cursor-crosshair"
          />
        </div>
      )}

      {/* Transport Controls */}
      <div className="px-3 py-2 border-t border-studio-border bg-studio-card/50 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={togglePlay}
            className="px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs inline-flex items-center gap-1.5"
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            title="Back 1 second"
            onClick={() => stepFrames(-Math.round(fps))}
            className="p-1.5 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            title="Previous frame"
            onClick={() => stepFrames(-1)}
            className="p-1.5 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            title="Next frame"
            onClick={() => stepFrames(1)}
            className="p-1.5 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            title="Forward 1 second"
            onClick={() => stepFrames(Math.round(fps))}
            className="p-1.5 rounded-lg bg-studio-bg hover:bg-slate-800 border border-studio-border text-slate-300"
          >
            <RotateCw className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono text-slate-300">
          <span>
            {formatDuration(frameToTime(currentFrame, fps))} /{" "}
            {formatDuration(project.video.duration_sec)}
          </span>
          <span className="px-2 py-0.5 rounded bg-studio-bg border border-studio-border text-sky-300">
            Frame {currentFrame} / {totalFrames - 1}
          </span>
        </div>

        <div className="flex items-center gap-1 text-[11px]">
          {[0.5, 1, 2].map((rate) => (
            <button
              key={rate}
              type="button"
              onClick={() => setPlaybackRate(rate)}
              className={`px-2 py-0.5 rounded border ${
                playbackRate === rate
                  ? "bg-sky-500/20 border-sky-500/40 text-sky-300"
                  : "bg-studio-bg border-studio-border text-slate-400 hover:text-slate-200"
              }`}
            >
              {rate}x
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
