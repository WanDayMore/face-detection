import { describe, expect, it } from "vitest";
import {
  computeContainedVideoRect,
  computeFetchWindow,
  frameToTime,
  projectBox,
  projectPoint,
  timeToFrame,
  trackHexColor,
} from "./overlayMath";

describe("overlayMath utilities", () => {
  it("converts between time and frame indices with clamping", () => {
    expect(timeToFrame(0, 30, 300)).toBe(0);
    expect(timeToFrame(1.5, 30, 300)).toBe(45);
    expect(timeToFrame(999, 30, 300)).toBe(299);
    expect(timeToFrame(-2, 30, 300)).toBe(0);
    expect(frameToTime(45, 30)).toBeCloseTo(1.5, 5);
  });

  it("computes letterboxed and pillarboxed video rectangles accurately", () => {
    // 16:9 video inside 1000x1000 square -> letterboxed top/bottom
    const lb = computeContainedVideoRect(1000, 1000, 1920, 1080);
    expect(lb.x).toBeCloseTo(0);
    expect(lb.width).toBeCloseTo(1000);
    expect(lb.height).toBeCloseTo(562.5);
    expect(lb.y).toBeCloseTo(218.75);

    // 9:16 vertical video inside 1000x500 landscape -> pillarboxed left/right
    const pb = computeContainedVideoRect(1000, 500, 1080, 1920);
    expect(pb.y).toBeCloseTo(0);
    expect(pb.height).toBeCloseTo(500);
    expect(pb.width).toBeCloseTo(281.25);
    expect(pb.x).toBeCloseTo(359.375);
  });

  it("projects video pixel boxes and keypoints into canvas coordinates", () => {
    const rect = computeContainedVideoRect(1000, 1000, 1920, 1080);
    const [px, py] = projectPoint(960, 540, 1920, 1080, rect);
    expect(px).toBeCloseTo(500);
    expect(py).toBeCloseTo(500);

    const box = projectBox([192, 108, 384, 324], 1920, 1080, rect);
    expect(box.x).toBeCloseTo(100);
    expect(box.width).toBeCloseTo(100);
    expect(box.height).toBeCloseTo(112.5);
  });

  it("computes aligned prefetch windows and deterministic track colors", () => {
    expect(computeFetchWindow(0, 2000, 600)).toEqual({ start: 0, end: 599 });
    expect(computeFetchWindow(650, 2000, 600)).toEqual({ start: 600, end: 1199 });
    expect(computeFetchWindow(1900, 2000, 600)).toEqual({ start: 1800, end: 1999 });
    expect(trackHexColor(1)).toBe("#34d399");
    expect(trackHexColor(2)).toBe("#38bdf8");
  });
});
