import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy, useEffect, useState } from "react";
import { api } from "../api/client";
import type { FieldSet, PreviewMesh, Project } from "../api/types";
import { EmptyState, Spinner } from "../kit";

const Viewer3D = lazy(() => import("./Viewer3D"));

const base = (p: string) => p.split("/").pop() ?? p;

/** Mesh preview with an optional analysis result drawn on it. */
export function MeshPanel({ project, withResults = false }: { project: Project; withResults?: boolean }) {
  const previews = [...project.previews].sort((a, b) => b.mtime - a.mtime);
  const results = [...project.results].sort((a, b) => b.mtime - a.mtime);
  const [previewPath, setPreviewPath] = useState<string>("");
  const [resultPath, setResultPath] = useState<string>("");

  useEffect(() => {
    if (!previews.some((p) => p.path === previewPath)) setPreviewPath(previews[0]?.path ?? "");
  }, [previews, previewPath]);
  useEffect(() => {
    if (!withResults) return;
    if (!results.some((r) => r.path === resultPath)) setResultPath(results[0]?.path ?? "");
  }, [results, resultPath, withResults]);

  const mesh = useQuery({
    queryKey: ["preview-mesh", previewPath],
    queryFn: () => api.artifactJson<PreviewMesh>(previewPath),
    enabled: previewPath !== "",
  });
  const fields = useQuery<FieldSet>({
    queryKey: ["fields", resultPath],
    queryFn: () => api.fields(resultPath),
    enabled: withResults && resultPath !== "",
    retry: false,
  });

  if (previews.length === 0) {
    return (
      <EmptyState
        title="No 3D geometry yet"
        detail="Generate a sample part or import a STEP or STL file to see it here."
      />
    );
  }

  const stale = resultPath !== "" && project.stale_results.includes(resultPath);

  return (
    <div className="stack">
      <div className="row">
        {previews.length > 1 ? (
          <select aria-label="Geometry" style={{ width: "auto" }} value={previewPath} onChange={(e) => setPreviewPath(e.target.value)}>
            {previews.map((p) => (
              <option key={p.path} value={p.path}>
                {p.path.split("/").slice(0, -2).join("/") || base(p.path)}
              </option>
            ))}
          </select>
        ) : null}
        {withResults && results.length > 0 ? (
          <select aria-label="Result" style={{ width: "auto" }} value={resultPath} onChange={(e) => setResultPath(e.target.value)}>
            {results.map((r) => (
              <option key={r.path} value={r.path}>
                {r.path}
              </option>
            ))}
          </select>
        ) : null}
        {stale ? (
          <span className="badge badge-fallback">older than the geometry, re-run the analysis</span>
        ) : null}
      </div>
      {mesh.isLoading ? <Spinner /> : null}
      {mesh.data ? (
        <Suspense fallback={<Spinner />}>
          <Viewer3D mesh={mesh.data} fieldSet={withResults ? (fields.data ?? null) : null} />
        </Suspense>
      ) : null}
    </div>
  );
}
