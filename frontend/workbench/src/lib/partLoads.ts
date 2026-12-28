import { ApiError, api } from "../api/client";
import { inWorkspace } from "./faceRoles";

export const CALIBRATE_PART = "surrogate.calibrate_part_3d";
export const PREDICT_PART = "surrogate.predict_part_3d";

export type Vector = [number, number, number];

/** A value with the band an exact solve is expected in. Solved values have no width. */
export interface Estimate {
  value: number;
  lower: number;
  upper: number;
  unit?: string;
}

export interface AnswerBandsDoc {
  coverage: number;
  confidence: number;
  share_of_part: number;
  test_loads: number;
  quantities: Record<string, number>;
  fields: Record<string, number>;
  bands_sha256: string;
}

/** How far the loads of the part can grow, shrink and tilt within what was learned. */
export interface LoadRange {
  scale: [number, number] | null;
  tilts: { towards: Vector; up_to_deg: number | null }[];
  share: number | null;
  forces_n: Record<string, Vector>;
}

export interface AnsweredLoad {
  name: string;
  asked: { scale?: number; tilt_deg?: number[] };
  forces_n: Record<string, Vector>;
  answered_by: "model" | "solver" | "nobody";
  doubts: string[];
  quantities: Record<string, Estimate> | null;
  safety_factor: Estimate | null;
}

export interface AnsweredLoads {
  workspace_dir: string;
  mode: string;
  requirement: { allowable_von_mises_mpa: number; safety_factor: number } | null;
  range: LoadRange;
  bands: AnswerBandsDoc | null;
  why_no_bands: string | null;
  loads: AnsweredLoad[];
  counts: { from_model: number; solved: number; unanswered: number };
  largest_load:
    | { found: false; reason: string }
    | { found: true; scale: number; at_least: boolean; confirmed: boolean; load: AnsweredLoad }
    | null;
  fields_npz: string | null;
  meaning: string;
  warnings: string[];
  limits: string[];
}

export interface CalibrationGap {
  max_displacement_mm: number;
  peak_von_mises_mpa: number;
  quadrature_peak_von_mises_mpa: number;
}

export interface CalibrationDoc {
  meaning: string;
  warnings: string[];
  limits: string[];
  bands: AnswerBandsDoc;
  report: { closer_solves: number; test_solves: number; seconds: number; gaps: CalibrationGap[] };
}

/** What is kept in the project for quick answers about one part. */
export interface QuickAnswers {
  bands: AnswerBandsDoc;
  range: LoadRange;
  /** Which model answers, by its name in {@link METHOD_NAMES}. */
  method: string;
}

/** The bands of a part and what can be asked of it, or `null` when they were never measured. */
export async function quickAnswers(workspace: string): Promise<QuickAnswers | null> {
  const at = (file: string) => inWorkspace(workspace, `part_answers_3d/${file}`);
  try {
    const [bands, report] = await Promise.all([
      api.artifactJson<AnswerBandsDoc>(at("answer_bands.json")),
      api.artifactJson<{ training: { range: LoadRange; method?: string } }>(at("report.json")),
    ]);
    // A part that was calibrated without comparing methods has the reduced-order model.
    return { bands, range: report.training.range, method: report.training.method ?? "reduced_order_model" };
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  }
}

/** `1.3 %` */
export const percent = (share: number): string => `${Number((share * 100).toPrecision(2))} %`;

/** "+z", or the vector itself when it points along no axis. */
export function direction(v: Vector): string {
  const axis = v.findIndex((c) => Math.abs(c) > 0.999);
  if (axis >= 0) return `${(v[axis] ?? 0) > 0 ? "+" : "−"}${"xyz"[axis]}`;
  return `(${v.map((c) => c.toFixed(2)).join(", ")})`;
}

/** The size of all forces on the part together, in newton. */
export function totalForce(forces: Record<string, Vector>): number {
  const sum = Object.values(forces).reduce<Vector>((a, f) => [a[0] + f[0], a[1] + f[1], a[2] + f[2]], [0, 0, 0]);
  return Math.hypot(...sum);
}

const SWEEP = 13;

/** The load that is asked about, then the same load in other sizes for the curve. */
export function askedLoads(scale: number, tilt: [number, number], range: LoadRange): Record<string, unknown>[] {
  const tilted = tilt.some((t) => t !== 0) ? { tilt_deg: tilt } : {};
  const loads: Record<string, unknown>[] = [{ name: "this load", scale, ...tilted }];
  if (!range.scale) return loads;
  const [from, to] = range.scale;
  for (let i = 0; i < SWEEP; i++) {
    const at = from + ((to - from) * i) / (SWEEP - 1);
    loads.push({ name: `${Number(at.toPrecision(3))} times`, scale: Number(at.toPrecision(6)), ...tilted });
  }
  return loads;
}
