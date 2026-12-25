import { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Columns2,
  Crosshair,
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
import { attireBadgeMeta, formatDemographicsBadge } from "../utils/classifications";
import {
  computeContainedVideoRect,
  frameToTime,
  projectBox,
  projectPoint,
  timeToFrame,
  trackHexColor,
} from "../utils/overlayMath";
import { formatDuration } from "../utils/studioState";

const HAND_SKELETON_EDGES: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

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
  onOccludersMutated?: () => Promise<void>;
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
  onOccludersMutated,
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
  const [showDemographics, setShowDemographics] = useState(true);
  const [showBodyParts, setShowBodyParts] = useState(true);
  const [showClothes, setShowClothes] = useState(false);
  const [showAttireHud, setShowAttireHud] = useState(true);
  const [showOccluders, setShowOccluders] = useState(true);
  const [showIgnored, setShowIgnored] = useState(false);

  // V4.2 Interactive SAM 2.1 Click-to-Add Occluder Picker
  const [pickMode, setPickMode] = useState(false);
  const [pickPosPts, setPickPosPts] = useState<[number, number][]>([]);
  const [pickNegPts, setPickNegPts] = useState<[number, number][]>([]);
  const [pickLabel, setPickLabel] = useState("Foreground Object");
  const [pickPropFrames, setPickPropFrames] = useState(12);
  const [pickPreviewBox, setPickPreviewBox] = useState<number[] | null>(null);
  const [pickBusy, setPickBusy] = useState(false);
  const [pickStatus, setPickStatus] = useState<string | null>(null);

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

      if (
        viewMode !== "live_overlay" ||
        (!showBoxes && !showBodyParts && !showClothes && !showAttireHud && !showOccluders && !pickMode)
      ) {
        return;
      }

      const rec = frameCache.get(frameIdx);
      const videoW = videoRef.current?.videoWidth || project.video.width;
      const videoH = videoRef.current?.videoHeight || project.video.height;
      const rect = computeContainedVideoRect(cw, ch, videoW, videoH);

      if (rec) {

      if (rec.is_scene_cut) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.9)";
        ctx.fillRect(rect.x + 12, rect.y + 12, 92, 22);
        ctx.fillStyle = "#0b0f17";
        ctx.font = "bold 11px Inter, sans-serif";
        ctx.fillText("SCENE CUT", rect.x + 22, rect.y + 27);
      }

      // 1. Clothing / Wardrobe Boxes
      if (showClothes && rec.clothes) {
        for (const cl of rec.clothes) {
          if (cl.track_id != null && ignoredTracks.has(cl.track_id) && !showIgnored) continue;
          const cbox = projectBox(cl.bbox, videoW, videoH, rect);
          ctx.save();
          ctx.strokeStyle = "rgba(129, 140, 248, 0.85)";
          ctx.lineWidth = 1.25;
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(cbox.x, cbox.y, cbox.width, cbox.height);
          ctx.restore();
          ctx.font = "500 10px Inter, sans-serif";
          ctx.fillStyle = "#c7d2fe";
          ctx.fillText(cl.category, cbox.x + 4, Math.max(rect.y + 12, cbox.y + 12));
        }
      }

      // 2. Body Parts (Hands + 21-pt skeleton, Stomach, Torso, Feet)
      if (showBodyParts && rec.body_parts) {
        for (const bp of rec.body_parts) {
          if (bp.track_id != null && ignoredTracks.has(bp.track_id) && !showIgnored) continue;
          const bbox = projectBox(bp.bbox, videoW, videoH, rect);
          const isHand = bp.kind.startsWith("hand");
          const bpColor = isHand
            ? "#22d3ee"
            : bp.kind === "stomach" || bp.kind === "torso"
              ? bp.exposure === "exposed"
                ? "#fb7185"
                : "#fbbf24"
              : "#4ade80";

          ctx.save();
          ctx.strokeStyle = bpColor;
          ctx.lineWidth = 1.4;
          ctx.strokeRect(bbox.x, bbox.y, bbox.width, bbox.height);
          ctx.restore();

          const expSuffix = bp.exposure !== "unknown" ? ` [${bp.exposure}]` : "";
          ctx.font = "600 10px Inter, sans-serif";
          ctx.fillStyle = bpColor;
          ctx.fillText(`${bp.kind}${expSuffix}`, bbox.x + 3, Math.max(rect.y + 11, bbox.y - 3));

          if (bp.keypoints && bp.keypoints.length === 21) {
            const pts21 = bp.keypoints.map(([kx, ky]) =>
              projectPoint(kx, ky, videoW, videoH, rect),
            );
            ctx.strokeStyle = bpColor;
            ctx.lineWidth = 1.1;
            for (const [e0, e1] of HAND_SKELETON_EDGES) {
              ctx.beginPath();
              ctx.moveTo(pts21[e0][0], pts21[e0][1]);
              ctx.lineTo(pts21[e1][0], pts21[e1][1]);
              ctx.stroke();
            }
            ctx.fillStyle = "#ffffff";
            for (const [px, py] of pts21) {
              ctx.beginPath();
              ctx.arc(px, py, 1.8, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
      }

      // 3. Faces + 106-pt Dense Contours + Demographic Subtitle Pills
      if (showBoxes) {
        for (const face of rec.faces) {
          const isIgnored = ignoredTracks.has(face.track_id);
          if (isIgnored && !showIgnored) continue;

          const color = isIgnored ? "#64748b" : trackHexColor(face.track_id);
          const box = projectBox(face.bbox, videoW, videoH, rect);
          const isSelected = selectedTrackId === face.track_id;

          ctx.save();
          if (isIgnored) ctx.setLineDash([5, 4]);
          else if (face.interpolated) ctx.setLineDash([6, 3]);
          ctx.strokeStyle = face.interpolated && !isIgnored ? "#fb923c" : color;
          ctx.lineWidth = isSelected ? 3 : 2;
          ctx.strokeRect(box.x, box.y, box.width, box.height);
          ctx.restore();

          // Label + confidence pill
          const label = trackLabels[String(face.track_id)] ?? `Face ${face.track_id}`;
          const bridgeTag = face.interpolated
            ? " [BRIDGED]"
            : face.rescue_angle_deg
              ? ` [${face.rescue_angle_deg > 0 ? "+" : ""}${Math.round(face.rescue_angle_deg)}°]`
              : "";
          const caption = `${label} · ${(face.det_score * 100).toFixed(0)}%${bridgeTag}${isIgnored ? " [ignored]" : ""}`;
          ctx.font = "600 12px Inter, sans-serif";
          const textW = ctx.measureText(caption).width;
          const pillH = 20;
          const pillY = Math.max(rect.y + 2, box.y - pillH - 2);
          ctx.fillStyle = color;
          ctx.fillRect(box.x, pillY, textW + 12, pillH);
          ctx.fillStyle = "#0b0f17";
          ctx.fillText(caption, box.x + 6, pillY + 14);

          // Demographic subtitle pill
          if (showDemographics && face.demographics) {
            const demoTxt = formatDemographicsBadge(face.demographics);
            if (demoTxt) {
              ctx.font = "500 10px Inter, sans-serif";
              const dW = ctx.measureText(demoTxt).width;
              const dY = Math.min(rect.y + rect.height - 18, box.y + box.height + 3);
              ctx.fillStyle = "rgba(11, 15, 23, 0.85)";
              ctx.fillRect(box.x, dY, dW + 10, 16);
              ctx.strokeStyle = color;
              ctx.lineWidth = 1;
              ctx.strokeRect(box.x, dY, dW + 10, 16);
              ctx.fillStyle = "#e2e8f0";
              ctx.fillText(demoTxt, box.x + 5, dY + 11.5);
            }
          }

          // 106-point dense facial contours (fallback to 5-point landmarks)
          if (showLandmarks) {
            if (face.kps_106 && face.kps_106.length === 106) {
              const pts106 = face.kps_106.map(([kx, ky]) =>
                projectPoint(kx, ky, videoW, videoH, rect),
              );
              ctx.save();
              ctx.strokeStyle = color;
              ctx.lineWidth = 1.15;
              ctx.beginPath();
              for (let idx = 0; idx <= 32; idx++) {
                const [px, py] = pts106[idx];
                if (idx === 0) ctx.moveTo(px, py);
                else ctx.lineTo(px, py);
              }
              ctx.stroke();
              ctx.restore();

              for (let idx = 0; idx < pts106.length; idx++) {
                const [px, py] = pts106[idx];
                ctx.fillStyle = idx <= 32 ? color : "rgba(255, 248, 220, 0.92)";
                ctx.beginPath();
                ctx.arc(px, py, 1.45, 0, Math.PI * 2);
                ctx.fill();
              }
            } else {
              ctx.fillStyle = "#ffffff";
              for (const kp of face.kps) {
                const [lx, ly] = projectPoint(kp[0], kp[1], videoW, videoH, rect);
                ctx.beginPath();
                ctx.arc(lx, ly, 2.3, 0, Math.PI * 2);
                ctx.fill();
              }
            }
          }
        }
      }

      // 3.5 Foreground Occluders Holdout Overlay (V4.2)
      if (showOccluders && rec.face_occlusions && rec.face_occlusions.length > 0) {
        for (const occ of rec.face_occlusions) {
          const obox = projectBox(occ.bbox, videoW, videoH, rect);
          const stroke = occ.holdout_enabled ? "#e879f9" : "#94a3b8";
          ctx.save();
          ctx.fillStyle = occ.holdout_enabled ? "rgba(232, 121, 249, 0.22)" : "rgba(148, 163, 184, 0.12)";
          ctx.fillRect(obox.x, obox.y, obox.width, obox.height);
          if (!occ.holdout_enabled) ctx.setLineDash([4, 3]);
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 2;
          ctx.strokeRect(obox.x, obox.y, obox.width, obox.height);
          ctx.restore();

          const occText = `${occ.label} [${occ.holdout_enabled ? "HOLDOUT" : "OFF"}]`;
          ctx.font = "600 10px Inter, sans-serif";
          const oW = ctx.measureText(occText).width;
          const oY = Math.max(rect.y + 14, obox.y - 4);
          ctx.fillStyle = "rgba(24, 14, 36, 0.88)";
          ctx.fillRect(obox.x, oY - 12, oW + 8, 15);
          ctx.fillStyle = stroke;
          ctx.fillText(occText, obox.x + 4, oY - 1);
        }
      }

      // 4. Read-Only Observational HUD Banner (Top-Right)
      if (
        showAttireHud &&
        ((rec.attire && rec.attire.length > 0) ||
          (rec.clothes && rec.clothes.length > 0) ||
          (rec.body_parts && rec.body_parts.length > 0))
      ) {
        const attStates = Array.from(
          new Set(
            (rec.attire ?? [])
              .filter((a) => a.state !== "unknown")
              .map((a) => attireBadgeMeta(a.state).label),
          ),
        );
        const clothCats = Array.from(new Set((rec.clothes ?? []).map((c) => c.category))).slice(
          0,
          4,
        );
        const bodyGroups = Array.from(
          new Set(
            (rec.body_parts ?? []).map((b) =>
              b.kind.startsWith("hand")
                ? "hands"
                : b.kind.startsWith("foot")
                  ? "feet"
                  : b.kind,
            ),
          ),
        );
        const hudParts: string[] = [];
        if (attStates.length > 0) hudParts.push(`Attire: ${attStates.join(", ")}`);
        if (clothCats.length > 0) hudParts.push(`Clothes: ${clothCats.join(", ")}`);
        if (bodyGroups.length > 0) hudParts.push(`Body: ${bodyGroups.join(", ")}`);
        if (hudParts.length > 0) {
          const hudText = hudParts.join("  |  ");
          ctx.font = "600 11px Inter, sans-serif";
          const hW = ctx.measureText(hudText).width;
          const hx = Math.max(rect.x + 8, rect.x + rect.width - hW - 22);
          const hy = rect.y + 10;
          ctx.fillStyle = "rgba(11, 15, 23, 0.82)";
          ctx.fillRect(hx, hy, hW + 14, 22);
          ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
          ctx.lineWidth = 1;
          ctx.strokeRect(hx, hy, hW + 14, 22);
          ctx.fillStyle = "#e0f2fe";
          ctx.fillText(hudText, hx + 7, hy + 14.5);
        }
      }
      } // end if (rec)

      // 5. Interactive SAM 2.1 Click-to-Add Prompt Markers
      if (pickMode) {
        if (pickPreviewBox && pickPreviewBox.length === 4) {
          const pb = projectBox(
            pickPreviewBox as [number, number, number, number],
            videoW,
            videoH,
            rect,
          );
          ctx.save();
          ctx.fillStyle = "rgba(232, 121, 249, 0.28)";
          ctx.fillRect(pb.x, pb.y, pb.width, pb.height);
          ctx.strokeStyle = "#f0abfc";
          ctx.lineWidth = 2;
          ctx.setLineDash([5, 3]);
          ctx.strokeRect(pb.x, pb.y, pb.width, pb.height);
          ctx.restore();
        }
        for (const [px, py] of pickPosPts) {
          const [sx, sy] = projectPoint(px, py, videoW, videoH, rect);
          ctx.fillStyle = "#22c55e";
          ctx.beginPath();
          ctx.arc(sx, sy, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        for (const [nx, ny] of pickNegPts) {
          const [sx, sy] = projectPoint(nx, ny, videoW, videoH, rect);
          ctx.fillStyle = "#f43f5e";
          ctx.beginPath();
          ctx.arc(sx, sy, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    },
    [
      frameCache,
      ignoredTracks,
      pickMode,
      pickNegPts,
      pickPosPts,
      pickPreviewBox,
      project.video.height,
      project.video.width,
      selectedTrackId,
      showAttireHud,
      showBodyParts,
      showBoxes,
      showClothes,
      showDemographics,
      showIgnored,
      showLandmarks,
      showOccluders,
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

  const mapCanvasEventToVideoXY = (
    e: React.MouseEvent<HTMLCanvasElement>,
  ): [number, number] | null => {
    const stage = stageRef.current;
    if (!stage) return null;
    const bounds = stage.getBoundingClientRect();
    const cx = e.clientX - bounds.left;
    const cy = e.clientY - bounds.top;
    const videoW = videoRef.current?.videoWidth || project.video.width;
    const videoH = videoRef.current?.videoHeight || project.video.height;
    const rect = computeContainedVideoRect(bounds.width, bounds.height, videoW, videoH);
    if (cx < rect.x || cx > rect.x + rect.width || cy < rect.y || cy > rect.y + rect.height) {
      return null;
    }
    const vx = ((cx - rect.x) / Math.max(1, rect.width)) * videoW;
    const vy = ((cy - rect.y) / Math.max(1, rect.height)) * videoH;
    return [Math.round(vx * 10) / 10, Math.round(vy * 10) / 10];
  };

  const runSegment = async (save: boolean) => {
    if (pickPosPts.length === 0) return;
    setPickBusy(true);
    setPickStatus(null);
    try {
      const res = await api.segmentOccluder(project.project_id, {
        frame_idx: currentFrame,
        label: pickLabel.trim() || "Foreground Object",
        kind: "object",
        positive_points: pickPosPts,
        negative_points: pickNegPts,
        propagate_backward: save ? pickPropFrames : 0,
        propagate_forward: save ? pickPropFrames : 0,
        save,
      });
      setPickPreviewBox(res.matte_bbox);
      if (save) {
        setPickStatus(`Saved "${pickLabel}" across ${res.frames_segmented} frame(s).`);
        setPickPosPts([]);
        setPickNegPts([]);
        setPickPreviewBox(null);
        setPickMode(false);
        if (onOccludersMutated) await onOccludersMutated();
      } else {
        setPickStatus(`Preview matte ready (score ${(res.score * 100).toFixed(0)}%). Click Save to commit.`);
      }
    } catch (err: unknown) {
      setPickStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setPickBusy(false);
    }
  };

  // Click directly on a face box (or pick SAM 2 foreground point in Pick Occluder mode)
  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (viewMode !== "live_overlay") return;
    if (pickMode) {
      const pt = mapCanvasEventToVideoXY(e);
      if (pt) {
        setPickPosPts((prev) => [...prev, pt]);
        setPickStatus(null);
      }
      return;
    }
    if (!onSelectTrack) return;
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

  const handleCanvasContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (viewMode !== "live_overlay" || !pickMode) return;
    e.preventDefault();
    const pt = mapCanvasEventToVideoXY(e);
    if (pt) {
      setPickNegPts((prev) => [...prev, pt]);
      setPickStatus(null);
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
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            {(
              [
                [showBoxes, setShowBoxes, "Faces"],
                [showLandmarks, setShowLandmarks, "106-pt Mesh"],
                [showDemographics, setShowDemographics, "Demographics"],
                [showBodyParts, setShowBodyParts, "Body Parts"],
                [showClothes, setShowClothes, "Clothes"],
                [showAttireHud, setShowAttireHud, "Attire HUD"],
                [showOccluders, setShowOccluders, "Occluders"],
              ] as const
            ).map(([active, setter, label]) => (
              <button
                key={label}
                type="button"
                onClick={() => setter((v) => !v)}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border transition ${
                  active
                    ? label === "Occluders"
                      ? "bg-fuchsia-500/20 border-fuchsia-400/50 text-fuchsia-200"
                      : "bg-sky-500/15 border-sky-500/40 text-sky-300"
                    : "bg-studio-bg border-studio-border text-slate-400 hover:text-slate-200"
                }`}
              >
                {active ? <Eye className="w-2.5 h-2.5" /> : <EyeOff className="w-2.5 h-2.5" />}
                {label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => {
                setPickMode((v) => !v);
                setPickPosPts([]);
                setPickNegPts([]);
                setPickPreviewBox(null);
                setPickStatus(null);
              }}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border font-medium transition ${
                pickMode
                  ? "bg-fuchsia-500 text-slate-950 border-fuchsia-400"
                  : "bg-studio-bg border-fuchsia-500/40 text-fuchsia-200 hover:bg-fuchsia-500/15"
              }`}
            >
              <Crosshair className="w-2.5 h-2.5" />
              {pickMode ? "Picking Occluder..." : "+ Pick Occluder"}
            </button>
            <label className="inline-flex items-center gap-1 text-slate-400 select-none ml-1">
              <input
                type="checkbox"
                checked={showIgnored}
                onChange={(e) => setShowIgnored(e.target.checked)}
              />
              Ignored
            </label>
          </div>
        )}
      </div>

      {viewMode === "live_overlay" && pickMode && (
        <div className="px-3 py-2 border-b border-fuchsia-500/30 bg-fuchsia-950/25 flex flex-wrap items-center gap-2 text-[11px]">
          <span className="text-fuchsia-200 font-medium">
            Left-click = Foreground (+{pickPosPts.length}) · Right-click = Background (-{pickNegPts.length})
          </span>
          <input
            type="text"
            value={pickLabel}
            onChange={(e) => setPickLabel(e.target.value)}
            placeholder="Label (e.g. Phone, Hand)"
            className="bg-studio-bg border border-studio-border rounded px-2 py-0.5 text-slate-100 w-36"
          />
          <label className="inline-flex items-center gap-1 text-slate-300">
            <span>Propagate ±</span>
            <input
              type="number"
              min={0}
              max={60}
              value={pickPropFrames}
              onChange={(e) => setPickPropFrames(Math.max(0, Math.min(60, Number(e.target.value) || 0)))}
              className="bg-studio-bg border border-studio-border rounded px-1.5 py-0.5 text-slate-100 w-12 font-mono"
            />
            <span>f</span>
          </label>
          <button
            type="button"
            disabled={pickBusy || pickPosPts.length === 0}
            onClick={() => runSegment(false)}
            className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 border border-studio-border text-slate-100"
          >
            Preview Matte
          </button>
          <button
            type="button"
            disabled={pickBusy || pickPosPts.length === 0}
            onClick={() => runSegment(true)}
            className="px-2.5 py-0.5 rounded bg-fuchsia-500 hover:bg-fuchsia-400 disabled:opacity-40 text-slate-950 font-semibold"
          >
            {pickBusy ? "Segmenting..." : "Save Holdout"}
          </button>
          <button
            type="button"
            onClick={() => {
              setPickPosPts([]);
              setPickNegPts([]);
              setPickPreviewBox(null);
              setPickStatus(null);
            }}
            className="px-2 py-0.5 rounded bg-studio-bg border border-studio-border text-slate-300 hover:text-white"
          >
            Clear
          </button>
          {pickStatus && <span className="text-fuchsia-200 ml-auto">{pickStatus}</span>}
        </div>
      )}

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
            onContextMenu={handleCanvasContextMenu}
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
