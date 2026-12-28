import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import { AWSComputeDrawer } from "./components/AWSComputeDrawer";
import { JobMonitorDrawer } from "./components/JobMonitorDrawer";
import { ProjectDashboard } from "./components/ProjectDashboard";
import { ReviewStudio } from "./components/ReviewStudio";
import { WorkspaceHeader } from "./components/WorkspaceHeader";
import type {
  JobSpec,
  JobTarget,
  ProjectManifest,
  Stage1Config,
  WorkspaceInfo,
} from "./types";

export default function App() {
  const [workspace, setWorkspace] = useState<WorkspaceInfo | null>(null);
  const [projects, setProjects] = useState<ProjectManifest[]>([]);
  const [jobs, setJobs] = useState<JobSpec[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [jobsDrawerOpen, setJobsDrawerOpen] = useState(false);
  const [awsDrawerOpen, setAwsDrawerOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const terminalJobsRef = useRef<Set<string>>(new Set());

  const refreshAll = useCallback(async () => {
    try {
      const [ws, projRes, jobsRes] = await Promise.all([
        api.getWorkspace(),
        api.listProjects(),
        api.listJobs(),
      ]);
      setWorkspace(ws);
      setProjects(projRes.projects);
      setJobs(jobsRes.jobs);
      setError(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    refreshAll();
    const unsub = api.subscribeJobEvents((ev) => {
      setJobs(ev.jobs);
      let newlyFinished = false;
      for (const j of ev.jobs) {
        if (j.status === "completed" || j.status === "failed") {
          if (!terminalJobsRef.current.has(j.job_id)) {
            terminalJobsRef.current.add(j.job_id);
            newlyFinished = true;
          }
        }
      }
      if (newlyFinished) {
        api
          .listProjects()
          .then((projRes) => setProjects(projRes.projects))
          .catch(() => {});
      }
      setWorkspace((prev) =>
        prev
          ? {
              ...prev,
              workers: ev.workers,
              aws_online: ev.aws_online,
              local_online: ev.local_online,
              aws_session: ev.aws_session ?? prev.aws_session,
            }
          : prev,
      );
    });
    return unsub;
  }, [refreshAll]);

  const handleSwitchWorkspace = async (newRoot: string) => {
    const updated = await api.switchWorkspace(newRoot);
    setWorkspace(updated);
    setActiveProjectId(null);
    const [projRes, jobsRes] = await Promise.all([api.listProjects(), api.listJobs()]);
    setProjects(projRes.projects);
    setJobs(jobsRes.jobs);
  };

  const handleDownloadModel = async (key: string) => {
    await api.downloadModel(key);
    const ws = await api.getWorkspace();
    setWorkspace(ws);
  };

  const handleCreateFromPath = async (
    videoPath: string,
    name?: string,
    copyIntoWorkspace = true,
  ) => {
    await api.createProjectFromPath(videoPath, name, copyIntoWorkspace);
    await refreshAll();
  };

  const handleUploadVideo = async (file: File, name?: string) => {
    await api.uploadProject(file, name);
    await refreshAll();
  };

  const handleDeleteProject = async (projectId: string) => {
    await api.deleteProject(projectId);
    if (activeProjectId === projectId) setActiveProjectId(null);
    await refreshAll();
  };

  const handleQueueStage1 = async (
    projectId: string,
    target: JobTarget,
    config: Partial<Stage1Config>,
  ) => {
    await api.enqueueJob({
      project_id: projectId,
      job_type: "stage1_track",
      target,
      stage1_config: config,
    });
    setJobsDrawerOpen(true);
    await refreshAll();
  };

  const handleCancelJob = async (jobId: string) => {
    await api.cancelJob(jobId);
    await refreshAll();
  };

  const handleAwsSessionUpdated = useCallback((aws_session: NonNullable<WorkspaceInfo["aws_session"]>) => {
    setWorkspace((prev) =>
      prev
        ? {
            ...prev,
            aws_session,
            aws_online:
              aws_session.status === "booting" || aws_session.status === "running",
          }
        : prev,
    );
  }, []);

  const activeProject = projects.find((p) => p.project_id === activeProjectId) ?? null;

  return (
    <div className="min-h-screen bg-studio-bg text-slate-100 flex flex-col">
      <WorkspaceHeader
        workspace={workspace}
        jobs={jobs}
        activeProjectName={activeProject?.name ?? null}
        onBackToDashboard={() => {
          setActiveProjectId(null);
          refreshAll();
        }}
        onSwitchWorkspace={handleSwitchWorkspace}
        onDownloadModel={handleDownloadModel}
        onRefreshWorkspace={refreshAll}
        onOpenJobs={() => setJobsDrawerOpen(true)}
        onOpenAws={() => setAwsDrawerOpen(true)}
      />

      {error && (
        <div className="max-w-7xl w-full mx-auto px-4 pt-4">
          <div className="p-3 rounded-lg bg-rose-500/15 border border-rose-500/40 text-xs text-rose-300">
            API Error: {error}
          </div>
        </div>
      )}

      {activeProject ? (
        <ReviewStudio
          project={activeProject}
          awsOnline={Boolean(workspace?.aws_online)}
          swapperBackends={workspace?.swapper_backends ?? []}
          dflPretrained={workspace?.dfl_pretrained ?? []}
          onProjectMutated={refreshAll}
          onOpenJobs={() => setJobsDrawerOpen(true)}
        />
      ) : (
        <ProjectDashboard
          projects={projects}
          jobs={jobs}
          awsOnline={Boolean(workspace?.aws_online)}
          onCreateFromPath={handleCreateFromPath}
          onUploadVideo={handleUploadVideo}
          onDeleteProject={handleDeleteProject}
          onOpenProject={setActiveProjectId}
          onQueueStage1={handleQueueStage1}
        />
      )}

      <JobMonitorDrawer
        open={jobsDrawerOpen}
        jobs={jobs}
        onClose={() => setJobsDrawerOpen(false)}
        onCancelJob={handleCancelJob}
      />

      <AWSComputeDrawer
        open={awsDrawerOpen}
        session={workspace?.aws_session}
        activeProjectId={activeProjectId}
        onClose={() => setAwsDrawerOpen(false)}
        onSessionUpdated={handleAwsSessionUpdated}
      />
    </div>
  );
}
