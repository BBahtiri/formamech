import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy, useMemo } from "react";
import { api } from "../api/client";
import type { FieldSet, InnerSurface, PreviewMesh } from "../api/types";
import { Spinner } from "../kit";
import { inWorkspace } from "../lib/faceRoles";

const Viewer3D = lazy(() => import("./Viewer3D"));

/** The part of a workspace with the fields of one result file on it. */
export function PartFields({
  workspace,
  file,
  version,
  trueScale,
  mesh,
  opensWith,
  onlyFaces,
  crack,
}: {
  workspace: string;
  file: string;
  /** Changes when the file is written again, e.g. the receipt of its result. */
  version?: string | undefined;
  trueScale?: boolean;
  /** Surface the fields belong to, when the solve ran on a finer mesh than the part's own. */
  mesh?: string | undefined;
  /** Field to open with. */
  opensWith?: string | undefined;
  /** Show only the faces whose names begin with this: one of the parts of a mesh of several. */
  onlyFaces?: string | undefined;
  /** File with the surface around a crack, drawn inside the part. */
  crack?: string | undefined;
}) {
  const preview = useQuery({
    queryKey: ["preview-mesh", workspace, ...(mesh ? [mesh, version] : [])],
    queryFn: () => api.artifactJson<PreviewMesh>(mesh ?? inWorkspace(workspace, "geometry_3d/preview_3d.json")),
  });
  const fields = useQuery<FieldSet>({
    queryKey: ["fields", file, version],
    queryFn: () => api.fields(file),
    retry: false,
  });
  const inside = useQuery({
    queryKey: ["inner-surface", crack, version],
    queryFn: () => api.artifactJson<InnerSurface>(crack as string),
    enabled: crack !== undefined,
    retry: false,
  });
  const shown = useMemo(() => {
    const whole = preview.data;
    if (!whole || !onlyFaces) return whole;
    const kept = whole.face_groups.filter((g) => g.face_tag.startsWith(onlyFaces));
    // Whoever asks for a part that the mesh does not name sees all of it.
    if (kept.length === 0) return whole;
    const triangles = kept.flatMap((g) => g.triangle_indices.map((i) => whole.triangles[i]).filter((t) => t !== undefined));
    return { ...whole, triangles, face_groups: [] };
  }, [preview.data, onlyFaces]);
  if (preview.isLoading || fields.isLoading || inside.isLoading) return <Spinner />;
  if (!shown || !fields.data) return null;
  return (
    <Suspense fallback={<Spinner />}>
      <Viewer3D
        mesh={shown}
        fieldSet={fields.data}
        height={380}
        {...(trueScale ? { trueScale } : {})}
        {...(opensWith ? { opensWith } : {})}
        {...(inside.data ? { crack: inside.data } : {})}
      />
    </Suspense>
  );
}
