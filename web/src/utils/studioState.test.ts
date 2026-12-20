import { describe, expect, it } from "vitest";
import type { JobSpec, ModelStatusItem, ProjectManifest, WorkerHeartbeat } from "../types";
import {
  activeJobForProject,
  computeModelReadiness,
  filterAndSortProjects,
  formatBytes,
  formatDuration,
  summarizeWorkers,
} from "./studioState";

describe("studioState utilities", () => {
  it("formats short and multi-hour durations cleanly", () => {
    expect(formatDuration(0)).toBe("0:00");
    expect(formatDuration(65)).toBe("1:05");
    expect(formatDuration(3661)).toBe("1:01:01");
    expect(formatBytes(529 * 1024 * 1024)).toBe("529.0 MB");
  });

  it("summarizes online Colab GPU and local workers accurately", () => {
    const workers: WorkerHeartbeat[] = [
      {
        worker_id: "colab-pro-gpu",
        target: "colab",
        hostname: "colab-vm",
        device: "cuda",
        gpu_name: "NVIDIA L4",
        status: "busy",
        current_job_id: "job_1",
        updated_at: "2026-12-19T00:00:00Z",
        age_sec: 3,
        online: true,
      },
      {
        worker_id: "local-old",
        target: "local",
        hostname: "win-pc",
        device: "cpu",
        gpu_name: null,
        status: "offline",
        current_job_id: null,
        updated_at: "2026-12-18T00:00:00Z",
        age_sec: 999,
        online: false,
      },
    ];
    const summary = summarizeWorkers(workers);
    expect(summary.colabOnline).toBe(true);
    expect(summary.colabGpu).toBe("NVIDIA L4");
    expect(summary.colabBusy).toBe(true);
    expect(summary.localOnline).toBe(false);
    expect(summary.onlineCount).toBe(1);
  });

  it("computes model cache readiness flags", () => {
    const models: ModelStatusItem[] = [
      {
        key: "buffalo_l",
        filename: "buffalo_l",
        stage: "stage1",
        description: "SCRFD + ArcFace",
        size_mb_approx: 326,
        license_note: "NC",
        optional: false,
        installed: true,
        path: "/m/buffalo_l",
      },
      {
        key: "inswapper_128",
        filename: "inswapper_128.onnx",
        stage: "stage2a",
        description: "InSwapper",
        size_mb_approx: 529,
        license_note: "NC",
        optional: false,
        installed: false,
        path: "/m/inswapper_128.onnx",
      },
    ];
    const r = computeModelReadiness(models);
    expect(r.stage1Installed).toBe(true);
    expect(r.stage2CoreInstalled).toBe(false);
    expect(r.installedCount).toBe(1);
    expect(r.totalCount).toBe(2);
  });

  it("filters projects by search query and finds active running jobs", () => {
    const baseVideo = {
      filename: "interview.mp4",
      relative_path: "source/interview.mp4",
      width: 1920,
      height: 1080,
      fps: 30,
      frame_count: 900,
      duration_sec: 30,
      has_audio: true,
      video_codec: "h264",
      audio_codec: "aac",
    };
    const p1 = {
      project_id: "proj_1",
      name: "Podcast Ep 1",
      updated_at: "2026-12-18T10:00:00Z",
      video: baseVideo,
    } as ProjectManifest;
    const p2 = {
      project_id: "proj_2",
      name: "Film Scene A",
      updated_at: "2026-12-19T10:00:00Z",
      video: { ...baseVideo, filename: "scene_a.mkv" },
    } as ProjectManifest;

    expect(filterAndSortProjects([p1, p2], "").map((p) => p.project_id)).toEqual(["proj_2", "proj_1"]);
    expect(filterAndSortProjects([p1, p2], "scene").map((p) => p.project_id)).toEqual(["proj_2"]);

    const jobs = [
      { job_id: "j1", project_id: "proj_1", status: "completed" } as JobSpec,
      { job_id: "j2", project_id: "proj_2", status: "running" } as JobSpec,
    ];
    expect(activeJobForProject(jobs, "proj_2")?.job_id).toBe("j2");
    expect(activeJobForProject(jobs, "proj_1")).toBeUndefined();
  });
});
