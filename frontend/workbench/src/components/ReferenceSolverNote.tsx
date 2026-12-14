import { Link } from "react-router-dom";
import { useReferenceSolvers } from "../lib/queries";
import { selectedSolver, solverName } from "../lib/referenceSolver";

/**
 * One line naming the solver the project's claims are stated against, with the way to
 * change it. Says so when the chosen solver can not run on this machine any more,
 * because a qualification started now would be refused.
 */
export function ReferenceSolverNote({ verb = "compares with" }: { verb?: string }) {
  const { data } = useReferenceSolvers();
  const chosen = selectedSolver(data);
  if (!data || !chosen) return null;
  return (
    <span className="muted" data-testid="reference-solver-note">
      This project {verb} <strong>{solverName(chosen)}</strong>
      {chosen.selectable ? "" : ", which is not available on this machine now"}.{" "}
      <Link to="/p/validate">Change it on Validate</Link>.
    </span>
  );
}
