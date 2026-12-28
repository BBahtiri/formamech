import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy, useMemo } from "react";
import { api } from "../api/client";
import type { FieldSet, PreviewMesh } from "../api/types";
import { Spinner } from "../kit";
import { type JudgedDesign, force } from "../lib/judgedDesigns";

const Viewer3D = lazy(() => import("./Viewer3D"));

const inThrees = (flat: number[]) =>
  Array.from({ length: Math.floor(flat.length / 3) }, (_, i) => flat.slice(3 * i, 3 * i + 3));

/** A result file that brings its own surface along: the surface, and the fields on it. */
export function withOwnSurface(file: FieldSet): { mesh: PreviewMesh; fields: FieldSet } | null {
  const { nodes_mm: nodes, triangles, ...fields } = file.fields;
  if (!nodes || !triangles) return null;
  const mesh = {
    nodes_mm: inThrees(nodes.data),
    triangles: inThrees(triangles.data),
    face_groups: [],
    node_count: nodes.shape[0] ?? 0,
    cell_count: 0,
  };
  return { mesh, fields: { ...file, fields } };
}

/** A judged design: the stress that opens a crack in it, and the places where one may start. */
export function DesignShape({ design, file, version }: { design: JudgedDesign; file: string; version: string }) {
  const fields = useQuery<FieldSet>({
    queryKey: ["fields", file, version],
    queryFn: () => api.fields(file),
    retry: false,
  });
  const shown = useMemo(() => (fields.data ? withOwnSurface(fields.data) : null), [fields.data]);
  if (fields.isLoading) return <Spinner />;
  if (!shown) return <p className="muted">The picture of {design.name} is gone. Rank the designs again to see it.</p>;
  const load = design.breaks_at_n;
  return (
    <figure style={{ margin: 0 }}>
      <Suspense fallback={<Spinner />}>
        <Viewer3D mesh={shown.mesh} fieldSet={shown.fields} height={380} marks={design.starts_near_mm} />
      </Suspense>
      <figcaption className="muted">
        {design.name}
        {load ? ` at ${force(load.value)}` : ""}, as the operator sees it. The crack should start at 1, or else at 2 or 3. No crack
        starts next to the holes it is held and loaded at.
      </figcaption>
    </figure>
  );
}
