import type { FieldSet, PreviewMesh } from "../api/types";

/**
 * The saved bracket study, as `scripts/verify_part_answers.py --replay` writes it
 * (`formamech.part-answers-replay-v1`), and what the page counts from it.
 */

export const QUANTITIES = [
  ["peak_von_mises_mpa", "Peak stress, nodes", "MPa"],
  ["quadrature_peak_von_mises_mpa", "Peak stress, Gauss points", "MPa"],
  ["max_displacement_mm", "Largest movement", "mm"],
] as const;

export type Quantity = (typeof QUANTITIES)[number][0];
export type Numbers = Record<Quantity, number>;
export type Point = [number, number, number];

export interface Picture {
  states: number;
  stress_max_mpa: number;
  moved_max_mm: number;
  data: string;
}

export interface Asked {
  /** Multiple of the load that the part was taught around. */
  size: number;
  /** Angle between the force and that load. */
  turned_deg: number;
  force_n: number;
}

export interface ReplayLoad extends Asked {
  model: Numbers;
  fem: Numbers;
  doubts: string[];
  /** Forces out of balance in the predicted shape, relative to the load. */
  out_of_balance: number;
  answer_s: number;
  solve_s: number;
  picture: Picture;
}

export interface Places {
  held_mm: Point;
  pushed_mm: Point;
}

/** A load or a part of another kind, which the model did not answer. */
export interface OtherCase {
  doubts: string[];
  fem: Numbers;
  solve_s: number;
  /** `null` when the part has another mesh, which the picture cannot show. */
  picture: Picture | null;
  places: Places | null;
}

export interface OtherKind extends OtherCase {
  kind: string;
  asked: number;
  answered_by_model: number;
}

export interface ReplayData {
  schema: "formamech.part-answers-replay-v1";
  revision: string;
  tolerance: number;
  bands: {
    coverage: number;
    confidence: number;
    test_loads: number;
    out_of_balance: number;
    quantities: Numbers;
  };
  family: { load_from: number; load_to: number; turn_deg: number };
  setup: {
    training_solves: number;
    training_check_solves: number;
    training_seconds: number;
    calibration_solves: number;
    calibration_seconds: number;
  };
  surface: Places & { mesh_nodes: number; nodes_mm: number[][]; triangles: number[][] };
  loads: ReplayLoad[];
  reversed: OtherCase & { of: number };
  others: OtherKind[];
}

export const answered = (load: ReplayLoad): boolean => load.doubts.length === 0;

/** How far the model is from the solver, relative to what the model said. */
export const gap = (load: ReplayLoad, q: Quantity): number =>
  Math.abs(load.fem[q] - load.model[q]) / load.model[q];

export const insideEveryBand = (load: ReplayLoad, data: ReplayData): boolean =>
  QUANTITIES.every(([q]) => gap(load, q) <= data.bands.quantities[q]);

export interface Summary {
  loads: number;
  answered: number;
  declined: number;
  answeredInside: number;
  declinedInside: number;
  setupSolves: number;
  solves: number;
  answerSeconds: number;
  solveSeconds: number;
  otherAsked: number;
  otherAnswered: number;
}

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const half = sorted.length >> 1;
  return sorted.length % 2 ? (sorted[half] ?? 0) : ((sorted[half - 1] ?? 0) + (sorted[half] ?? 0)) / 2;
};

export function summary(data: ReplayData): Summary {
  const mine = data.loads.filter(answered);
  const declined = data.loads.filter((l) => !answered(l));
  const { training_solves, training_check_solves, calibration_solves } = data.setup;
  const setupSolves = training_solves + training_check_solves + calibration_solves;
  return {
    loads: data.loads.length,
    answered: mine.length,
    declined: declined.length,
    answeredInside: mine.filter((l) => insideEveryBand(l, data)).length,
    declinedInside: declined.filter((l) => insideEveryBand(l, data)).length,
    setupSolves,
    solves: setupSolves + declined.length,
    answerSeconds: median(data.loads.map((l) => l.answer_s)),
    solveSeconds: median(data.loads.map((l) => l.solve_s)),
    otherAsked: data.others.reduce((n, o) => n + o.asked, 0),
    otherAnswered: data.others.reduce((n, o) => n + o.answered_by_model, 0),
  };
}

export interface Unpacked {
  /** Von Mises stress at the surface nodes, MPa, one array for each state. */
  stress: number[][];
  /** Movement of the surface nodes, mm, as x, y, z of each node in a row. */
  moved: number[][];
}

/** The reverse of `_Surface.pictures` in `scripts/part_answers_replay.py`. */
export function unpack(picture: Picture, nodes: number): Unpacked {
  const text = atob(picture.data);
  const view = new DataView(new ArrayBuffer(text.length));
  for (let i = 0; i < text.length; i++) view.setUint8(i, text.charCodeAt(i));
  const { states, stress_max_mpa, moved_max_mm } = picture;
  if (view.byteLength !== states * nodes * 5) throw new Error("the picture does not fit the part");
  const stress = Array.from({ length: states }, (_, s) =>
    Array.from({ length: nodes }, (_, i) => (view.getUint16((s * nodes + i) * 2, true) / 65535) * stress_max_mpa),
  );
  const start = states * nodes * 2;
  const moved = Array.from({ length: states }, (_, s) =>
    Array.from({ length: nodes * 3 }, (_, i) => (view.getInt8(start + s * nodes * 3 + i) / 127) * moved_max_mm),
  );
  return { stress, moved };
}

/**
 * The surface as the shape of state `shape` bends it, with the stress of every state as a
 * field of its own, and the held and the pushed face marked where they end up.
 */
export function bend(
  surface: ReplayData["surface"],
  picture: Picture,
  places: Places,
  names: string[],
  shape: number,
): { mesh: PreviewMesh; fieldSet: FieldSet; marks: number[][] } {
  const nodes = surface.nodes_mm.length;
  const { stress, moved } = unpack(picture, nodes);
  const by = moved[shape] ?? [];
  const bent = surface.nodes_mm.map((p, i) => p.map((v, k) => v + (by[i * 3 + k] ?? 0)));
  // A face moves as the node next to its middle does.
  const mark = (at: Point): number[] => {
    const far = surface.nodes_mm.map((p) => Math.hypot(...at.map((v, k) => v - (p[k] ?? 0))));
    const near = far.indexOf(Math.min(...far));
    return at.map((v, k) => v + (by[near * 3 + k] ?? 0));
  };
  const field = (data: number[]) => ({ shape: [nodes], data, min: 0, max: 0 });
  const fields = Object.fromEntries(names.map((n, i) => [n, field(stress[i] ?? [])]));
  if (stress.length === 2) {
    fields["model_minus_fem_mpa"] = field((stress[0] ?? []).map((v, i) => v - (stress[1]?.[i] ?? 0)));
  }
  return {
    mesh: {
      nodes_mm: bent,
      triangles: surface.triangles,
      face_groups: [],
      node_count: nodes,
      cell_count: surface.triangles.length,
    },
    fieldSet: { path: "replay", fields },
    marks: [mark(places.held_mm), mark(places.pushed_mm)],
  };
}
