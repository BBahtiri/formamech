import type { Estimate, Vector } from "./partLoads";

export const JUDGE_DESIGNS = "surrogate.judge_designs_3d";
export const TEACH_JUDGE = "surrogate.teach_design_judge_3d";
export const ADOPT_JUDGED_DESIGN = "design.adopt_judged_design_3d";

/** One design of a ranking: when it breaks, where, and whether it carries the load it has to. */
export interface JudgedDesign {
  name: string;
  file: string | null;
  answered_by: "model" | "nobody";
  doubts: string[];
  volume_cm3: number | null;
  breaks_at_n: Estimate | null;
  carries_the_load: "yes" | "no" | "open";
  starts_near_mm: Vector[];
  /** File with its shape and the stress in it, for the designs that can be looked at. */
  view?: string | null;
}

/** How far the judge's loads are from the solver's, as shares of them. */
export interface JudgeBand {
  lower: number;
  upper: number;
  coverage: number;
  confidence: number;
  designs: number;
  median_error: number;
  one_place_right: number;
}

/** What the page reads from a `formamech.design-judgements-3d-v1` document. */
export interface JudgedDesigns {
  schema: string;
  workspace_dir: string;
  meaning: string;
  judge: {
    family: string;
    sha256: string;
    band: JudgeBand;
  };
  needed_load_n: number;
  designs: JudgedDesign[];
  counts: { judged: number; unknown: number; carry: number; break: number; open: number };
  seconds: number;
  warnings: string[];
  limits: string[];
}

/** What the page reads from a `formamech.taught-design-judge-3d-v1` document. */
export interface TaughtJudge {
  schema: string;
  meaning: string;
  judge: { family: string; sha256: string; band: JudgeBand };
  tested: { name: string; solver_n: number; judge_n: number; off_mm: number }[];
  left_out: { name: string; because: string }[];
  warnings: string[];
  limits: string[];
}

/** A design made a part of its own, with the call that breaks it. */
export interface AdoptedDesign {
  workspace_dir: string;
  design: string;
  note: string;
  break_with: { capability: string; arguments: Record<string, unknown> };
}

export function judgedDesigns(result: unknown): JudgedDesigns | null {
  const doc = result as Partial<JudgedDesigns> | null;
  return doc?.schema === "formamech.design-judgements-3d-v1" && doc.designs?.length ? (doc as JudgedDesigns) : null;
}

export function taughtJudge(result: unknown): TaughtJudge | null {
  const doc = result as Partial<TaughtJudge> | null;
  return doc?.schema === "formamech.taught-design-judge-3d-v1" ? (doc as TaughtJudge) : null;
}

/** `35586` → `35.6 kN`, and small forces in N. */
export function force(newton: number): string {
  const kilo = Math.abs(newton) >= 1000;
  return `${Number((kilo ? newton / 1000 : newton).toPrecision(3))} ${kilo ? "kN" : "N"}`;
}
