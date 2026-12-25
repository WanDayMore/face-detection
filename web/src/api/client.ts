import type {
  AWSConfig,
  AWSConfigResponse,
  AWSFallbackConfirmationPayload,
  AWSPreflightReport,
  AWSSessionState,
  DFLPretrainedItem,
  DownloadRunArtifactsResponse,
  FacesetExportConfig,
  FrameWindowResponse,
  JobSpec,
  JobTarget,
  JobType,
  MergePreviewItem,
  OccluderTrackSummary,
  ProjectDetailResponse,
  ProjectManifest,
  ProjectObservationsReport,
  ReferenceSetMeta,
  SegmentOccluderResponse,
  SourceDiversityReport,
  Stage1Config,
  Stage2Config,
  TrackEditFile,
  TrackEditOp,
  TracksIndex,
  TrackSwapAssignment,
  TrainingConfig,
  TrainingPresetName,
  TrainingRunDetailResponse,
  TrainingRunMeta,
  TrimWindow,
  VFXBlendConfig,
  WorkerHeartbeat,
  WorkspaceInfo,
} from "../types";

export class FallbackConfirmationError extends Error {
  readonly payload: AWSFallbackConfirmationPayload;

  constructor(payload: AWSFallbackConfirmationPayload) {
    super(payload.detail);
    this.name = "FallbackConfirmationError";
    this.payload = payload;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Fallback to status text
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  // --- System & Workspace ---
  health: () => requestJson<{ status: string; version: string; workspace: string }>("/api/health"),

  getWorkspace: () => requestJson<WorkspaceInfo>("/api/workspace"),

  switchWorkspace: (root: string) =>
    requestJson<WorkspaceInfo>("/api/workspace", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root }),
    }),

  downloadModel: (key: string) =>
    requestJson<{ key: string; status: string }>(`/api/workspace/models/${encodeURIComponent(key)}/download`, {
      method: "POST",
    }),

  listDflPretrained: () =>
    requestJson<{ dfl_pretrained_dir: string; models: DFLPretrainedItem[] }>("/api/workspace/dfl-pretrained"),

  downloadDflPretrained: (key: string) =>
    requestJson<{ key: string; status: string }>(
      `/api/workspace/dfl-pretrained/${encodeURIComponent(key)}/download`,
      { method: "POST" },
    ),

  // --- Projects ---
  listProjects: () => requestJson<{ projects: ProjectManifest[] }>("/api/projects"),

  getProject: (projectId: string) =>
    requestJson<ProjectDetailResponse>(`/api/projects/${encodeURIComponent(projectId)}`),

  createProjectFromPath: (videoPath: string, name?: string, copyIntoWorkspace = true) =>
    requestJson<ProjectManifest>("/api/projects/from-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_path: videoPath,
        name: name || null,
        copy_into_workspace: copyIntoWorkspace,
      }),
    }),

  uploadProject: (file: File, name?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (name) form.append("name", name);
    return requestJson<ProjectManifest>("/api/projects/upload", {
      method: "POST",
      body: form,
    });
  },

  updateProject: (
    projectId: string,
    patch: {
      name?: string;
      notes?: string;
      stage1_config?: Partial<Stage1Config>;
      stage2_config?: Partial<Stage2Config>;
      swap_assignments?: TrackSwapAssignment[];
    },
  ) =>
    requestJson<ProjectManifest>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),

  deleteProject: (projectId: string) =>
    requestJson<{ deleted: boolean; project_id: string }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    }),

  // --- Reference Photo Sets ---
  listReferenceSets: (projectId: string) =>
    requestJson<{ reference_sets: ReferenceSetMeta[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/references`,
    ),

  uploadReferenceSet: (projectId: string, name: string, files: File[], analyze = true) => {
    const form = new FormData();
    form.append("name", name);
    form.append("analyze", String(analyze));
    for (const f of files) {
      form.append("files", f);
    }
    return requestJson<ReferenceSetMeta>(`/api/projects/${encodeURIComponent(projectId)}/references`, {
      method: "POST",
      body: form,
    });
  },

  reanalyzeReferenceSet: (projectId: string, refSetId: string) =>
    requestJson<ReferenceSetMeta>(
      `/api/projects/${encodeURIComponent(projectId)}/references/${encodeURIComponent(refSetId)}/analyze`,
      { method: "POST" },
    ),

  deleteReferenceSet: (projectId: string, refSetId: string) =>
    requestJson<{ deleted: boolean; ref_set_id: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/references/${encodeURIComponent(refSetId)}`,
      { method: "DELETE" },
    ),

  // --- Media URLs ---
  videoUrl: (projectId: string, kind: "source" | "qa" | "swapped", cacheBust?: string | number) => {
    const base = `/api/projects/${encodeURIComponent(projectId)}/media/video/${kind}`;
    return cacheBust !== undefined ? `${base}?v=${cacheBust}` : base;
  },

  assetUrl: (projectId: string, relPath: string) =>
    `/api/projects/${encodeURIComponent(projectId)}/media/file/${relPath
      .split("/")
      .map(encodeURIComponent)
      .join("/")}`,

  // --- Tracks & Non-Destructive Edits ---
  getTracks: (projectId: string) =>
    requestJson<{ index: TracksIndex | null; edits: TrackEditFile }>(
      `/api/projects/${encodeURIComponent(projectId)}/tracks`,
    ),

  getObservations: (projectId: string) =>
    requestJson<{ observations: ProjectObservationsReport | null }>(
      `/api/projects/${encodeURIComponent(projectId)}/tracks/observations`,
    ),

  getFrameWindow: (projectId: string, startFrame: number, endFrame: number, dropIgnored = false) =>
    requestJson<FrameWindowResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/tracks/frames?start_frame=${startFrame}&end_frame=${endFrame}&drop_ignored=${dropIgnored}`,
    ),

  appendTrackEdit: (projectId: string, op: Omit<TrackEditOp, "id" | "created_at">) =>
    requestJson<{ operation: TrackEditOp; edits: TrackEditFile; index: TracksIndex }>(
      `/api/projects/${encodeURIComponent(projectId)}/tracks/edits`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(op),
      },
    ),

  replaceTrackEdits: (projectId: string, operations: TrackEditOp[]) =>
    requestJson<{ edits: TrackEditFile; index: TracksIndex }>(
      `/api/projects/${encodeURIComponent(projectId)}/tracks/edits`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ operations }),
      },
    ),

  undoTrackEdit: (projectId: string) =>
    requestJson<{ removed: TrackEditOp | null; edits: TrackEditFile; index: TracksIndex }>(
      `/api/projects/${encodeURIComponent(projectId)}/tracks/edits/undo`,
      { method: "POST" },
    ),

  // --- V4.2 Foreground Occluders & Interactive SAM 2.1 Holdout ---
  listOccluders: (projectId: string) =>
    requestJson<{ occluders: OccluderTrackSummary[]; occluded_frame_count: number }>(
      `/api/projects/${encodeURIComponent(projectId)}/occluders`,
    ),

  updateOccluder: (
    projectId: string,
    occluderId: string,
    patch: { holdout_enabled?: boolean; label?: string; deleted?: boolean },
  ) =>
    requestJson<{ occluders: OccluderTrackSummary[]; index: TracksIndex | null }>(
      `/api/projects/${encodeURIComponent(projectId)}/occluders/${encodeURIComponent(occluderId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      },
    ),

  segmentOccluder: (
    projectId: string,
    payload: {
      frame_idx: number;
      occluder_id?: string | null;
      label?: string;
      kind?: string;
      positive_points: [number, number][];
      negative_points?: [number, number][];
      bbox?: [number, number, number, number] | null;
      propagate_backward?: number;
      propagate_forward?: number;
      save?: boolean;
    },
  ) =>
    requestJson<SegmentOccluderResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/occluders/segment`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),

  occluderCutoutTestUrl: (projectId: string, frameIdx: number, cacheBust?: string | number) => {
    const base = `/api/projects/${encodeURIComponent(projectId)}/occluders/cutout-test?frame_idx=${frameIdx}`;
    return cacheBust !== undefined ? `${base}&v=${cacheBust}` : base;
  },

  // --- Jobs & SSE ---
  listJobs: (projectId?: string) => {
    const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    return requestJson<{ jobs: JobSpec[] }>(`/api/jobs${qs}`);
  },

  enqueueJob: (payload: {
    project_id: string;
    job_type: JobType;
    target: JobTarget;
    stage1_config?: Partial<Stage1Config>;
    stage2_config?: Partial<Stage2Config>;
    faceset_config?: Partial<FacesetExportConfig>;
    swap_assignments?: TrackSwapAssignment[];
    training_config?: Partial<TrainingConfig>;
    training_run_id?: string;
    source_dataset_id?: string;
    track_id?: number;
    trim_window?: TrimWindow | null;
    vfx_config?: VFXBlendConfig | null;
  }) =>
    requestJson<JobSpec>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  // --- V2 Source Diversity, Neural Training & VFX Merge Previews ---
  listSourceDatasets: (projectId: string) =>
    requestJson<{ datasets: SourceDiversityReport[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/source-datasets`,
    ),

  uploadSourceDataset: (projectId: string, name: string, files: File[], analyze = true) => {
    const form = new FormData();
    form.append("name", name);
    form.append("analyze", String(analyze));
    for (const f of files) {
      form.append("files", f);
    }
    return requestJson<SourceDiversityReport>(
      `/api/projects/${encodeURIComponent(projectId)}/source-datasets`,
      { method: "POST", body: form },
    );
  },

  appendSourceDatasetMedia: (projectId: string, datasetId: string, files: File[], analyze = true) => {
    const form = new FormData();
    form.append("analyze", String(analyze));
    for (const f of files) {
      form.append("files", f);
    }
    return requestJson<SourceDiversityReport>(
      `/api/projects/${encodeURIComponent(projectId)}/source-datasets/${encodeURIComponent(datasetId)}/media`,
      { method: "POST", body: form },
    );
  },

  listTrainingRuns: (projectId: string) =>
    requestJson<{ runs: TrainingRunMeta[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/training/runs`,
    ),

  getTrainingRun: (projectId: string, runId: string) =>
    requestJson<TrainingRunDetailResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/training/runs/${encodeURIComponent(runId)}`,
    ),

  downloadTrainingRunArtifacts: (
    projectId: string,
    runId: string,
    payload: { include_aligned?: boolean; include_checkpoint?: boolean } = {
      include_aligned: true,
      include_checkpoint: true,
    },
  ) =>
    requestJson<DownloadRunArtifactsResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/training/runs/${encodeURIComponent(runId)}/download-artifacts`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),

  createTrainingRun: (
    projectId: string,
    payload: {
      track_id: number;
      source_dataset_id: string;
      preset: TrainingPresetName;
      pretrained_model?: string;
      face_type?: "wf" | "head";
      archi?: "liae-ud" | "liae-udt" | "df-ud" | "df-udt";
      total_steps?: number;
      batch_size?: number;
      eyes_mouth_prio?: boolean;
      uniform_yaw?: boolean;
      true_face_power?: number;
      gan_power?: number;
      ct_mode?: "lct" | "rct" | "sot" | "mkl" | "none";
      use_xseg?: boolean;
      trim_window?: TrimWindow | null;
      target: JobTarget;
      auto_run_local?: boolean;
    },
  ) =>
    requestJson<{ run: TrainingRunMeta; job: JobSpec }>(
      `/api/projects/${encodeURIComponent(projectId)}/training/runs`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),

  extendTrainingRun: (
    projectId: string,
    runId: string,
    payload: {
      extend_steps: number;
      force_stage: "auto" | "A" | "B" | "C";
      true_face_power?: number;
      gan_power?: number;
      ct_mode?: "lct" | "rct" | "sot" | "mkl" | "none";
      target: JobTarget;
      auto_run_local?: boolean;
    },
  ) =>
    requestJson<{ run: TrainingRunMeta; job: JobSpec }>(
      `/api/projects/${encodeURIComponent(projectId)}/training/runs/${encodeURIComponent(runId)}/extend`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),

  listMergePreviews: (projectId: string) =>
    requestJson<{ previews: MergePreviewItem[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/merge-preview`,
    ),

  renderMergePreview: (
    projectId: string,
    payload: {
      assignments: TrackSwapAssignment[];
      stage2_config?: Partial<Stage2Config>;
      vfx_config: VFXBlendConfig;
      trim_window?: TrimWindow | null;
      num_samples?: number;
      target: JobTarget;
      sync?: boolean;
    },
  ) =>
    requestJson<{
      mode: "sync" | "queued";
      previews?: MergePreviewItem[];
      job?: JobSpec;
      vfx_config: VFXBlendConfig;
    }>(`/api/projects/${encodeURIComponent(projectId)}/merge-preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  cancelJob: (jobId: string) =>
    requestJson<JobSpec>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),

  // --- V4 AWS EC2 Cloud Compute Control Plane ---
  getAwsConfig: () => requestJson<AWSConfigResponse>("/api/aws/config"),

  updateAwsConfig: (config: AWSConfig) =>
    requestJson<{ config: AWSConfig }>("/api/aws/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),

  runAwsPreflight: () => requestJson<AWSPreflightReport>("/api/aws/preflight"),

  launchAwsSession: async (payload?: {
    project_id?: string | null;
    source_dataset_id?: string | null;
    instance_type_override?: string | null;
    market_type_override?: "spot" | "on_demand" | null;
    confirmed_fallback?: boolean;
    dry_run?: boolean;
  }): Promise<AWSSessionState> => {
    const res = await fetch("/api/aws/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? {}),
    });
    if (res.status === 409) {
      const body = (await res.json()) as Partial<AWSFallbackConfirmationPayload> & { detail?: string };
      if (body.code === "FALLBACK_CONFIRMATION_REQUIRED" && Array.isArray(body.fallback_options)) {
        throw new FallbackConfirmationError(body as AWSFallbackConfirmationPayload);
      }
      throw new Error(body.detail ?? "409 Conflict");
    }
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const body = (await res.json()) as { detail?: string };
        if (body.detail) detail = body.detail;
      } catch {
        // Fallback to status text
      }
      throw new Error(detail);
    }
    return (await res.json()) as AWSSessionState;
  },

  getAwsStatus: () => requestJson<AWSSessionState>("/api/aws/status"),

  cancelAndTerminateAws: () =>
    requestJson<{ ok: boolean; cancel_sent: boolean; instance_id: string | null; session: AWSSessionState }>(
      "/api/aws/cancel-and-terminate",
      { method: "POST" },
    ),

  cleanupAwsOrphans: () =>
    requestJson<{ terminated_instance_ids: string[]; count: number }>("/api/aws/cleanup-orphans", {
      method: "POST",
    }),

  subscribeAwsLogs: (onLine: (line: string) => void, onError?: (err: string) => void): (() => void) => {
    const es = new EventSource("/api/aws/logs/stream?tail=80");
    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data) as { line?: string; error?: string };
        if (parsed.line !== undefined) onLine(parsed.line);
        if (parsed.error && onError) onError(parsed.error);
      } catch {
        // Ignore malformed SSE frame
      }
    };
    es.onerror = () => {
      if (onError) onError("Log stream disconnected");
    };
    return () => es.close();
  },

  subscribeJobEvents: (
    onMessage: (data: {
      jobs: JobSpec[];
      workers: WorkerHeartbeat[];
      aws_online: boolean;
      local_online: boolean;
      aws_session?: AWSSessionState;
    }) => void,
    projectId?: string,
  ): (() => void) => {
    const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    const es = new EventSource(`/api/jobs/events/stream${qs}`);
    es.onmessage = (ev) => {
      try {
        onMessage(JSON.parse(ev.data));
      } catch {
        // Ignore malformed frame
      }
    };
    return () => es.close();
  },
};
