/** Reads the convergence report of a nonlinear solve (`piginot.convergence-report-v1`), defensively. */

import type { Envelope } from "../api/types";

export const CONVERGENCE_SCHEMA = "piginot.convergence-report-v1";
const CRACK_PATH = "crack-path";
/** The argument that lets a solve go on from the last solved step of an earlier run. */
export const RESUME = "resume_from";

export interface Increment {
  /** 1-based position on the load path. */
  number: number;
  /** Fraction of the load (or of the simulated time) at the end of this increment. */
  load: number | null;
  solved: boolean;
  /** Residual over its tolerance per iteration: 1 or less is solved, null is not a finite number. */
  residuals: (number | null)[];
}

export interface Convergence {
  converged: boolean;
  status: string;
  reason: string;
  /** Fraction of the load path up to which every increment was solved. Null where no load was set to reach. */
  reached: number | null;
  iterations: number;
  cutbacks: number;
  incrementsSolved: number;
  irreversibilityViolations: number | null;
  energyBalanceError: number | null;
  /** The last increments, the ones whose residuals travel with the result. */
  history: Increment[];
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const rec = (v: unknown): Record<string, unknown> | null =>
  v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

export function parseConvergence(result: Record<string, unknown> | null): Convergence | null {
  const doc = rec(result?.convergence);
  if (!doc || doc.schema !== CONVERGENCE_SCHEMA) return null;
  const solved = rec(doc.increments)?.converged;
  const first = num(rec(doc.increments)?.first) ?? 1;
  const rows = Array.isArray(doc.residual_history) ? doc.residual_history : [];
  return {
    converged: doc.converged === true,
    status: String(doc.status ?? ""),
    reason: String(doc.reason ?? ""),
    // A crack is followed to wherever it takes the load, so no load was set.
    reached: doc.solver === CRACK_PATH ? null : (num(doc.last_converged_load_factor) ?? 0),
    iterations: num(doc.total_iterations) ?? 0,
    cutbacks: num(doc.cutbacks) ?? 0,
    // Increments left out of a long report came before those in it, and were solved.
    incrementsSolved: first - 1 + (Array.isArray(solved) ? solved.filter((v) => v === true).length : 0),
    irreversibilityViolations: num(doc.irreversibility_violations),
    energyBalanceError: num(doc.energy_balance_error_rel),
    history: rows.flatMap((row) => {
      const r = rec(row);
      if (!r || !Array.isArray(r.residuals)) return [];
      return [
        {
          number: num(r.increment) ?? 0,
          load: num(r.load_factor),
          solved: r.converged === true,
          residuals: r.residuals.map(num),
        },
      ];
    }),
  };
}

/** A run that ended without a solution: it is not refused, but nothing downstream should build on it. */
export function noSolution(env: Envelope): boolean {
  if (!env.ok || env.dry_run) return false;
  // Results kept by an older FormaMech have the flag and no error code.
  return env.error_code !== null || (env.result as { converged?: unknown } | null)?.converged === false;
}

const UNSOLVED_LABELS: Record<string, string> = {
  LOAD_PATH_INCOMPLETE: "solved in part",
  LIMIT_EXCEEDED_ON_FINER_MESH: "over the limit on a finer mesh",
  STILL_CHANGES_ON_FINER_MESH: "still changes on a finer mesh",
  NOT_CHECKED_ON_FINER_MESH: "not checked on a finer mesh",
};

/** The status word of a run that ended without a result to build on. */
export function unsolvedLabel(errorCode: string | null | undefined): string {
  return UNSOLVED_LABELS[errorCode ?? ""] ?? "did not converge";
}
