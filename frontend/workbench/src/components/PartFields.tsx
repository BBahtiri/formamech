import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy } from "react";
import { api } from "../api/client";
import type { FieldSet, PreviewMesh } from "../api/types";
import { Spinner } from "../kit";
import { inWorkspace } from "../lib/faceRoles";

const Viewer3D = lazy(() => import("./Viewer3D"));

/** The part of a workspace with the fields of one result file on it. */
export function PartFields({
  workspace,
  file,
  version,
  trueScale,
}: {
  workspace: string;
  file: string;
  /** Changes when the file is written again, e.g. the receipt of its result. */
  version?: string | undefined;
  trueScale?: boolean;
}) {
  const preview = useQuery({
    queryKey: ["preview-mesh", workspace],
    queryFn: () => api.artifactJson<PreviewMesh>(inWorkspace(workspace, "geometry_3d/preview_3d.json")),
  });
  const fields = useQuery<FieldSet>({
    queryKey: ["fields", file, version],
    queryFn: () => api.fields(file),
    retry: false,
  });
  if (preview.isLoading || fields.isLoading) return <Spinner />;
  if (!preview.data || !fields.data) return null;
  return (
    <Suspense fallback={<Spinner />}>
      <Viewer3D mesh={preview.data} fieldSet={fields.data} height={380} {...(trueScale ? { trueScale } : {})} />
    </Suspense>
  );
}
