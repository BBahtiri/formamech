import type { FieldArray, FieldSet, PreviewMesh } from "../api/types";

/** Rows of a 2D field array (the API sends arrays flat with a shape). */
export function rows(field: FieldArray | undefined, width: number): number[][] | null {
  if (!field || field.shape.length !== 2 || field.shape[1] !== width) return null;
  const n = field.shape[0] ?? 0;
  const out: number[][] = [];
  for (let i = 0; i < n; i++) out.push(field.data.slice(i * width, (i + 1) * width));
  return out;
}

/**
 * Outer surface of a tetrahedral mesh: faces that belong to exactly one of the
 * kept tetrahedra. Interior faces are shared by two and drop out.
 */
export function tetSurface(cells: number[][], keep?: boolean[]): number[][] {
  const faces = new Map<string, number[]>();
  const counts = new Map<string, number>();
  cells.forEach((c, i) => {
    if (keep && !keep[i]) return;
    const [a, b, d, e] = c as [number, number, number, number];
    for (const f of [
      [a, b, d],
      [a, b, e],
      [a, d, e],
      [b, d, e],
    ] as [number, number, number][]) {
      const key = [...f].sort((x, y) => x - y).join(",");
      counts.set(key, (counts.get(key) ?? 0) + 1);
      faces.set(key, f);
    }
  });
  const out: number[][] = [];
  for (const [key, f] of faces) if (counts.get(key) === 1) out.push(f);
  return out;
}

/** Averages an element value onto the nodes of the kept elements. */
export function nodalFromElements(
  nodeCount: number,
  cells: number[][],
  values: number[],
  keep?: boolean[],
): number[] {
  const sum = new Array<number>(nodeCount).fill(0);
  const n = new Array<number>(nodeCount).fill(0);
  cells.forEach((c, i) => {
    if (keep && !keep[i]) return;
    for (const node of c) {
      sum[node] = (sum[node] ?? 0) + (values[i] ?? 0);
      n[node] = (n[node] ?? 0) + 1;
    }
  });
  return sum.map((s, i) => ((n[i] ?? 0) > 0 ? s / (n[i] as number) : 0));
}

export function toPreviewMesh(nodes: number[][], triangles: number[][], cellCount: number): PreviewMesh {
  return {
    nodes_mm: nodes,
    triangles,
    face_groups: [],
    node_count: nodes.length,
    cell_count: cellCount,
  };
}

export function scalarField(path: string, name: string, data: number[]): FieldSet {
  // A loop, not Math.min(...data): spreading a large field overflows the call stack.
  let min = data.length ? Infinity : 0;
  let max = data.length ? -Infinity : 0;
  for (const v of data) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { path, fields: { [name]: { shape: [data.length], min, max, data } } };
}

export type DesignKind = "topology" | "shape";

export interface DesignMeshes {
  kind: DesignKind;
  /** Meshes to show; shape designs have an initial and an optimized one. */
  views: { id: string; label: string; mesh: PreviewMesh; fieldSet: FieldSet | null }[];
  history: number[] | null;
}

/** Builds renderable meshes from the arrays of a topology or shape result file. */
export function designMeshes(set: FieldSet): DesignMeshes | null {
  const f = set.fields;
  const cells = rows(f["cells"], 4);
  if (!cells) return null;
  if (f["element_densities"] && f["nodes"]) {
    const nodes = rows(f["nodes"], 3);
    if (!nodes) return null;
    const dens = f["element_densities"].data;
    const mask = f["solid_element_mask"]?.data;
    const keep = mask ? mask.map((v) => v > 0.5) : undefined;
    const tris = tetSurface(cells, keep);
    const nodal = nodalFromElements(nodes.length, cells, dens, keep);
    return {
      kind: "topology",
      views: [
        {
          id: "result",
          label: "Retained material",
          mesh: toPreviewMesh(nodes, tris, cells.length),
          fieldSet: scalarField(set.path, "element_density", nodal),
        },
      ],
      history: f["compliance_history"]?.data ?? null,
    };
  }
  if (f["initial_nodes"] && f["optimized_nodes"]) {
    const a = rows(f["initial_nodes"], 3);
    const b = rows(f["optimized_nodes"], 3);
    if (!a || !b) return null;
    const surf = rows(f["surface_triangles"], 3) ?? tetSurface(cells);
    return {
      kind: "shape",
      views: [
        { id: "initial", label: "Initial", mesh: toPreviewMesh(a, surf, cells.length), fieldSet: null },
        { id: "optimized", label: "Optimized", mesh: toPreviewMesh(b, surf, cells.length), fieldSet: null },
      ],
      history: null,
    };
  }
  return null;
}
