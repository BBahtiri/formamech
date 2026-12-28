import { useState } from "react";
import type { Envelope } from "../api/types";
import { Button, CostChip, Stat } from "../kit";
import { type Convergence, noSolution, parseConvergence, RESUME } from "../lib/convergence";
import { formatNumber } from "../lib/run";
import { fieldTitle } from "../lib/schemaLabels";
import { ConvergenceChart } from "./ConvergenceChart";

const plural = (n: number, one: string) => `${n} ${n === 1 ? one : `${one}s`}`;

/** "Run again with 4 load steps", or, where the solved part was kept, "Continue from …". */
export function retryLabel(suggested: Record<string, unknown>): string {
  const changes = Object.entries(suggested)
    .filter(([name]) => name !== RESUME)
    .map(([name, value]) => {
      const { label, unit } = fieldTitle(name);
      // A count reads "4 load steps", a quantity reads "design mesh limit 0.02 mm".
      return unit ? `${label.toLowerCase()} ${String(value)} ${unit}` : `${String(value)} ${label.toLowerCase()}`;
    })
    .join(" and ");
  if (RESUME in suggested) return `Continue from the last solved step${changes ? ` with ${changes}` : ""}`;
  return `Run again with ${changes}`;
}

function Figures({ c }: { c: Convergence }) {
  return (
    <>
      <div className="grid grid-3">
        {c.reached !== null ? <Stat label="Load solved" value={`${formatNumber(100 * c.reached)} %`} /> : null}
        <Stat label="Load steps solved" value={c.incrementsSolved} hint={c.cutbacks ? `${plural(c.cutbacks, "cutback")} to a smaller step` : undefined} />
        <Stat label="Iterations" value={c.iterations} />
        {c.energyBalanceError !== null ? (
          <Stat label="Energy balance error" value={`${formatNumber(100 * c.energyBalanceError)} %`} />
        ) : null}
        {c.irreversibilityViolations !== null ? (
          <Stat label="Places where damage healed" value={c.irreversibilityViolations} hint="0 is right: a crack does not close up" />
        ) : null}
      </div>
      <ConvergenceChart history={c.history} />
    </>
  );
}

/** What the numbers are worth, and the change to try where no button offers it. */
function advice(env: Envelope, c: Convergence | null, offered: boolean): string {
  if (env.error_code !== null && env.recovery_hint && !offered) return env.recovery_hint;
  // Its solve did converge; it is the optimiser's mesh that was too stiff.
  if (env.error_code === "LIMIT_EXCEEDED_ON_FINER_MESH") {
    return "The button runs it again with the optimiser held to less on its own mesh, and checks the same limit.";
  }
  if (!offered) return "The numbers are not a solution. Try a smaller load, more load steps or a finer mesh.";
  // Other solvers hand back the iterate they stopped at, also after steps that were solved.
  return c && c.reached !== null && env.error_code === "LOAD_PATH_INCOMPLETE"
    ? `The result is solved up to ${formatNumber(100 * c.reached)} % of the load and says nothing about the rest.`
    : "The numbers are not a solution.";
}

/**
 * How a nonlinear solve ended. A solution keeps this folded away; without one it is the first thing
 * shown: what stopped the solver, how much of the load it carried, and the change worth trying.
 */
export function ConvergencePanel({
  env,
  onRetry,
}: {
  env: Envelope;
  /** Starts the same run again with these arguments changed. */
  onRetry?: (suggested: Record<string, unknown>) => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const c = parseConvergence(env.result);
  if (!noSolution(env)) {
    if (!env.ok || !c) return null;
    return (
      <details>
        <summary className="muted">
          How the solver got there: {plural(c.incrementsSolved, "load step")}, {plural(c.iterations, "iteration")}
        </summary>
        <div className="stack" style={{ marginTop: 12 }}>
          <Figures c={c} />
        </div>
      </details>
    );
  }
  const reason = c?.reason ?? (env.result as { reason?: string } | null)?.reason;
  const suggested = env.suggested_arguments;
  const retry = async () => {
    if (!onRetry || !suggested) return;
    setBusy(true);
    setError(null);
    try {
      await onRetry(suggested);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="stack" aria-label={env.error_code?.endsWith("_ON_FINER_MESH") ? "Finer mesh check" : "Convergence"}>
      <div className="banner banner-danger" role="alert">
        <div>
          <strong>{env.error_message ?? `The solve did not converge${reason ? `: ${reason}` : ""}`}</strong>
          <p style={{ margin: "4px 0 0" }}>{advice(env, c, Boolean(onRetry && suggested))}</p>
        </div>
      </div>
      {onRetry && suggested ? (
        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void retry()}>
            {retryLabel(suggested)}
          </Button>
          <CostChip cost="SOLVER_ORACLE" />
        </div>
      ) : null}
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
      {c ? <Figures c={c} /> : null}
    </section>
  );
}
