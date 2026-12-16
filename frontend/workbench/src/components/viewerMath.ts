import type { FieldArray, PreviewMesh } from "../api/types";

export type Rgb = [number, number, number];

// Perceptually uniform, no rainbow (viridis control points).
const STOPS: Rgb[] = [
  [0.267, 0.005, 0.329],
  [0.231, 0.322, 0.546],
  [0.128, 0.567, 0.551],
  [0.369, 0.789, 0.383],
  [0.993, 0.906, 0.144],
];

export function colormap(t: number): Rgb {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const a = STOPS[i] as Rgb;
  const b = STOPS[i + 1] as Rgb;
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function bounds(nodes: number[][]): { min: number[]; max: number[]; size: number } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const p of nodes) {
    for (let k = 0; k < 3; k++) {
      const v = p[k] ?? 0;
      if (v < (min[k] as number)) min[k] = v;
      if (v > (max[k] as number)) max[k] = v;
    }
  }
  let size = 1e-9;
  for (let k = 0; k < 3; k++) size = Math.max(size, (max[k] as number) - (min[k] as number));
  return { min, max, size };
}

/** Scalar per node: the field itself, or the magnitude of a vector field. */
export function nodalScalar(field: FieldArray, nodeCount: number): number[] | null {
  const [n, dim] = field.shape;
  if (n !== nodeCount) return null;
  if (field.shape.length === 1) return field.data.slice(0, n);
  if (field.shape.length === 2 && dim && dim > 0) {
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k < dim; k++) s += (field.data[i * dim + k] ?? 0) ** 2;
      out.push(Math.sqrt(s));
    }
    return out;
  }
  return null;
}

/** Names of fields that can be drawn on this mesh. */
export function drawableFields(fields: Record<string, FieldArray>, mesh: PreviewMesh): string[] {
  return Object.entries(fields)
    .filter(([, f]) => nodalScalar(f, mesh.nodes_mm.length) !== null)
    .map(([name]) => name);
}

export function normalize(values: number[]): { t: number[]; min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const span = max - min || 1;
  return { t: values.map((v) => (v - min) / span), min, max };
}

/** Largest absolute value, without spreading into Math.max (which overflows the call stack on large meshes). */
export function maxAbs(values: ArrayLike<number>, floor = 0): number {
  let m = floor;
  for (let i = 0; i < values.length; i++) {
    const v = Math.abs(values[i] as number);
    if (v > m) m = v;
  }
  return m;
}
