import type {
  JobSpec,
  ModelStatusItem,
  ProjectManifest,
  WorkerHeartbeat,
} from "../types";

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const total = Math.floor(seconds);
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function formatBytes(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export interface WorkerSummary {
  colabOnline: boolean;
  colabGpu: string | null;
  colabBusy: boolean;
  localOnline: boolean;
  onlineCount: number;
}

export function summarizeWorkers(workers: WorkerHeartbeat[]): WorkerSummary {
  const online = workers.filter((w) => w.online);
  const colab = online.find((w) => w.target === "colab");
  const local = online.find((w) => w.target === "local");
  return {
    colabOnline: Boolean(colab),
    colabGpu: colab?.gpu_name ?? null,
    colabBusy: colab?.status === "busy",
    localOnline: Boolean(local),
    onlineCount: online.length,
  };
}

export interface ModelReadiness {
  stage1Installed: boolean;
  stage2CoreInstalled: boolean;
  installedCount: number;
  totalCount: number;
}

export function computeModelReadiness(models: ModelStatusItem[]): ModelReadiness {
  const byKey = new Map(models.map((m) => [m.key, m]));
  return {
    stage1Installed: Boolean(byKey.get("buffalo_l")?.installed),
    stage2CoreInstalled: Boolean(byKey.get("inswapper_128")?.installed),
    installedCount: models.filter((m) => m.installed).length,
    totalCount: models.length,
  };
}

export function activeJobForProject(jobs: JobSpec[], projectId: string): JobSpec | undefined {
  return jobs.find(
    (j) => j.project_id === projectId && (j.status === "running" || j.status === "pending"),
  );
}

export function filterAndSortProjects(
  projects: ProjectManifest[],
  query: string,
): ProjectManifest[] {
  const q = query.trim().toLowerCase();
  const filtered = q
    ? projects.filter(
        (p) =>
          p.name.toLowerCase().includes(q) ||
          p.video.filename.toLowerCase().includes(q) ||
          p.project_id.toLowerCase().includes(q),
      )
    : [...projects];
  filtered.sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  return filtered;
}
