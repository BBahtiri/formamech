import type { ReferenceSolver, ReferenceSolverList, ReferenceSolverRecord } from "../api/types";

/** "CalculiX 2.21", or just "CalculiX" when the program did not report a version. */
export function solverName(s: Pick<ReferenceSolver | ReferenceSolverRecord, "label" | "version">): string {
  return s.version ? `${s.label} ${s.version}` : s.label;
}

/** The solver the project has chosen, from the list the server reports (undefined while it loads). */
export function selectedSolver(list: ReferenceSolverList | undefined): ReferenceSolver | undefined {
  return list?.solvers.find((s) => s.id === list.selected);
}

/**
 * What the choice means for a reader of a claim. An independent program is the stronger
 * statement; the built-in solver is also the one that shaped the surrogate.
 */
export function independenceNote(s: { independent_of_training_solver: boolean }): string {
  return s.independent_of_training_solver
    ? "An independent program, not the solver that shaped the surrogate."
    : "The solver built into FormaMech, which also shaped the surrogate.";
}

export const STATUS_LABEL: Record<ReferenceSolver["status"], string> = {
  ready: "ready",
  not_installed: "not installed",
  not_supported: "not available yet",
};
