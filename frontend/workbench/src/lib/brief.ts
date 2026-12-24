import { useQuery } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import type { DesignBriefDoc, PreviewMesh, Project } from "../api/types";
import { inWorkspace, workspaceOfPreview } from "./faceRoles";

/** Reads the saved brief of a workspace, or null when there is none. */
export async function readBrief(path: string): Promise<DesignBriefDoc | null> {
  try {
    return await api.artifactJson<DesignBriefDoc>(path);
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  }
}

/** The workspace folder a result file belongs to ("study_3d/results_3d/latest_fem_3d.npz" gives "study_3d"). */
export function workspaceOfResult(path: string): string {
  const parts = path.split("/").filter((p) => p !== "");
  const i = parts.findIndex((p) => p === "results_3d" || p === "geometry_3d");
  const dir = i >= 0 ? parts.slice(0, i) : parts.slice(0, -1);
  return dir.length === 0 ? "." : dir.join("/");
}

/** The saved design brief of a workspace, read only when the project scan says one exists. */
export function useBrief(project: Project | undefined, workspace: string | null) {
  const row = workspace ? project?.briefs?.find((b) => b.workspace === workspace) : undefined;
  return useQuery({
    queryKey: ["design-brief", workspace, row?.mtime ?? 0],
    queryFn: () => (row && workspace ? readBrief(inWorkspace(workspace, "design_brief_3d.json")) : Promise.resolve(null)),
    enabled: Boolean(workspace) && Boolean(project),
    retry: false,
  });
}

/** The surface of the part in a workspace, with its faces, or nothing when the project holds none. */
export function usePartPreview(project: Project | undefined, workspace: string | null) {
  const path = project?.previews.find((p) => workspaceOfPreview(p.path) === workspace)?.path ?? "";
  return useQuery({
    queryKey: ["preview-mesh", path],
    queryFn: () => api.artifactJson<PreviewMesh>(path),
    enabled: path !== "",
  });
}
