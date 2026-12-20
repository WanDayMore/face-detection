export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

const TRACK_PALETTE = [
  "#34d399", // Emerald
  "#38bdf8", // Sky
  "#fb923c", // Orange
  "#e879f9", // Fuchsia
  "#facc15", // Amber
  "#2dd4bf", // Teal
];

export function trackHexColor(trackId: number): string {
  const idx = ((trackId - 1) % TRACK_PALETTE.length + TRACK_PALETTE.length) % TRACK_PALETTE.length;
  return TRACK_PALETTE[idx];
}

export function timeToFrame(timeSec: number, fps: number, totalFrames: number): number {
  if (!Number.isFinite(timeSec) || !Number.isFinite(fps) || fps <= 0) return 0;
  const raw = Math.round(timeSec * fps);
  const maxIdx = Math.max(0, totalFrames - 1);
  return Math.max(0, Math.min(maxIdx, raw));
}

export function frameToTime(frameIdx: number, fps: number): number {
  if (!Number.isFinite(frameIdx) || !Number.isFinite(fps) || fps <= 0) return 0;
  return Math.max(0, frameIdx / fps);
}

/**
 * Compute the rendered pixel rectangle of an `object-contain` video inside a container
 * so HTML5 Canvas overlays align pixel-accurately regardless of letterboxing/pillarboxing.
 */
export function computeContainedVideoRect(
  containerW: number,
  containerH: number,
  videoW: number,
  videoH: number,
): Rect {
  if (containerW <= 0 || containerH <= 0 || videoW <= 0 || videoH <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const containerRatio = containerW / containerH;
  const videoRatio = videoW / videoH;

  if (videoRatio > containerRatio) {
    const width = containerW;
    const height = containerW / videoRatio;
    return { x: 0, y: (containerH - height) / 2, width, height };
  }
  const height = containerH;
  const width = containerH * videoRatio;
  return { x: (containerW - width) / 2, y: 0, width, height };
}

export function projectPoint(
  x: number,
  y: number,
  videoW: number,
  videoH: number,
  rect: Rect,
): [number, number] {
  if (videoW <= 0 || videoH <= 0) return [rect.x, rect.y];
  return [
    rect.x + (x / videoW) * rect.width,
    rect.y + (y / videoH) * rect.height,
  ];
}

export function projectBox(
  bbox: [number, number, number, number],
  videoW: number,
  videoH: number,
  rect: Rect,
): Rect {
  const [x1, y1] = projectPoint(bbox[0], bbox[1], videoW, videoH, rect);
  const [x2, y2] = projectPoint(bbox[2], bbox[3], videoW, videoH, rect);
  return {
    x: x1,
    y: y1,
    width: Math.max(0, x2 - x1),
    height: Math.max(0, y2 - y1),
  };
}

/**
 * Compute an aligned frame prefetch window `[start, end]` around `centerFrame`.
 */
export function computeFetchWindow(
  centerFrame: number,
  totalFrames: number,
  windowSize = 600,
): { start: number; end: number } {
  const maxFrame = Math.max(0, totalFrames - 1);
  const clamped = Math.max(0, Math.min(maxFrame, centerFrame));
  const bucket = Math.floor(clamped / windowSize);
  const start = bucket * windowSize;
  const end = Math.min(maxFrame, start + windowSize - 1);
  return { start, end };
}
