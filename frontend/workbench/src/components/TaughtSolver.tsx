import { Link } from "react-router-dom";
import type { Envelope, SolveStart } from "../api/types";
import { Bar, Card, EpistemicBanner, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";

export const TEACH_SOLVER = "surrogate.teach_solver_3d";

interface HeldOut {
  cold_iterations: number;
  trained_iterations: number;
  max_displacement_mm: number | null;
  prediction_error: number | null;
}

interface TaughtSolver {
  kept: boolean;
  meaning: string;
  warnings: string[];
  limits: string[];
  training: {
    solves: number;
    nodes: number;
    seconds: number;
    held_out: HeldOut[];
    largest_difference: number | null;
    pays_off_after_solves: number | null;
    on_part_mesh: {
      nodes: number;
      cold_iterations: number;
      trained_iterations: number;
      cold_seconds: number;
      trained_seconds: number;
      measured: boolean;
    };
  };
}

interface LessonPlanDoc {
  training_solves: number;
  held_out_solves: number;
  part_mesh_solves: number;
  training_mesh_nodes: number;
  part_mesh_nodes: number;
  estimated_seconds: number | null;
  estimated_pays_off_after_solves: number | null;
  estimate_basis: string;
}

export function duration(seconds: number): string {
  if (seconds < 1) return `${formatNumber(seconds)} s`;
  return seconds < 120 ? `${seconds.toFixed(0)} s` : `${(seconds / 60).toFixed(0)} min`;
}

const solves = (n: number) => `${n} ${n === 1 ? "solve" : "solves"}`;
const iterations = (n: number) => `${formatNumber(n)} ${n === 1 ? "iteration" : "iterations"}`;

const teachAgain = <Link to="/p/surrogate#teach-solver">Teach the solver this part again</Link>;

/** One line under a static solve that had a trained start to choose from. Without one there is nothing to say. */
export function SolveStartNote({ start, count }: { start: SolveStart | null | undefined; count: number }) {
  if (!start) return null;
  const usual = start.median_cold_iterations;
  if (start.from === "trained_model") {
    return (
      <p>
        This solve started from what the solver was taught about the part and took {iterations(count)}.
        {usual ? ` From the undeformed part, loads like these took about ${formatNumber(usual)}.` : null}{" "}
        <span className="muted">The result is solved to the same tolerance either way.</span>
      </p>
    );
  }
  if (start.from === "earlier_solution") {
    return <p>This solve started from the last solution of the part and took {iterations(count)}.</p>;
  }
  if (start.repeated_from_undeformed_part) {
    return (
      <p>
        The start did not lead to a solution, so the part was solved again from its undeformed shape. That cost{" "}
        {iterations(start.iterations_lost ?? 0)}.
      </p>
    );
  }
  if (start.model_does_not_fit) {
    return (
      <p>
        What the solver was taught does not fit this part: {start.model_does_not_fit}. The solve started from the
        undeformed part. {teachAgain}.
      </p>
    );
  }
  if (start.outside_training?.length) {
    return (
      <p>
        The solver was not taught {start.outside_training.join(", ")}, so the solve started from the undeformed part.{" "}
        {teachAgain} with a wider range.
      </p>
    );
  }
  return <p>The solver&apos;s prediction was too uncertain here, so the solve started from the undeformed part.</p>;
}

/** Before a lesson: what it solves, how long that takes and when it has paid off. */
export function LessonPlan({ env }: { env: Envelope }) {
  const plan = (env.result as { details?: LessonPlanDoc } | null)?.details;
  if (env.capability !== TEACH_SOLVER || !env.dry_run || !plan) return null;
  const known = plan.estimated_seconds !== null;
  return (
    <div className="stack">
      <div className="grid grid-3">
        <Stat
          label="FEM solves"
          value={plan.training_solves + plan.held_out_solves + plan.part_mesh_solves}
          hint={
            `${plan.training_solves} to learn from and ${plan.held_out_solves} to test it, on about ${plan.training_mesh_nodes} nodes` +
            (plan.part_mesh_solves ? `, then ${plan.part_mesh_solves} on your part's own ${plan.part_mesh_nodes}` : "")
          }
        />
        {known ? <Stat label="Time it takes (estimate)" value={duration(plan.estimated_seconds!)} /> : null}
        {plan.estimated_pays_off_after_solves !== null ? (
          <Stat
            label="Paid off after (estimate)"
            value={solves(plan.estimated_pays_off_after_solves)}
            hint="static solves of this part"
          />
        ) : null}
      </div>
      <p className="muted">{plan.estimate_basis}</p>
    </div>
  );
}

/** What a lesson brought: iterations and time of a solve before and after, and when it has paid off. */
export function TaughtSolverResult({ result }: { result: unknown }) {
  const r = result as Partial<TaughtSolver> | null;
  if (!r?.training || r.meaning === undefined) return null;
  const { training } = r;
  const own = training.on_part_mesh;
  const apart = training.largest_difference;
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <StatusBadge tone={r.kept ? "ok" : "refused"}>{r.kept ? "in use" : "not kept"}</StatusBadge>
          <span className="muted">
            {solves(training.solves)} on a mesh of {training.nodes} nodes, {duration(training.seconds)}
          </span>
        </div>
        <p>{r.meaning}</p>
        {(r.warnings ?? []).map((w) => (
          <div key={w} className="banner" role="note">
            {w}
          </div>
        ))}
        <div className="stack" style={{ gap: 6 }}>
          <h4 style={{ margin: 0 }}>One static solve of your part</h4>
          <Bar
            label="From the undeformed part"
            value={own.cold_iterations}
            max={own.cold_iterations}
            display={`${iterations(own.cold_iterations)} · ${duration(own.cold_seconds)}`}
          />
          <Bar
            label="From the prediction"
            value={own.trained_iterations}
            max={own.cold_iterations}
            tone={r.kept ? "ok" : "neutral"}
            display={`${iterations(own.trained_iterations)} · ${duration(own.trained_seconds)}`}
          />
          <span className="muted">
            {own.measured
              ? `Measured on your part's own mesh, ${own.nodes} nodes.`
              : `Iterations are the medians of the test loads below, times are scaled to your mesh of ${own.nodes} nodes.`}
          </span>
        </div>
        <details>
          <summary>
            {solves(training.held_out.length)} it had not seen
            {apart !== null ? `, results at most ${apart.toExponential(0)} apart` : ""}
          </summary>
          <table className="table" aria-label="Test loads">
            <thead>
              <tr>
                <th>Largest displacement</th>
                <th>From the undeformed part</th>
                <th>From the prediction</th>
                <th>The prediction was off by</th>
              </tr>
            </thead>
            <tbody>
              {training.held_out.map((h, i) => (
                <tr key={i}>
                  <td className="mono">{h.max_displacement_mm === null ? "no solution" : `${formatNumber(h.max_displacement_mm)} mm`}</td>
                  <td className="mono">{h.cold_iterations}</td>
                  <td className="mono">{h.trained_iterations}</td>
                  <td className="mono">{h.prediction_error === null ? "–" : `${formatNumber(h.prediction_error * 100)} %`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <ul className="stack muted" style={{ gap: 4, margin: 0, paddingLeft: 18 }} aria-label="Limits">
          {(r.limits ?? []).map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
        <EpistemicBanner>
          A place to start the solver from, never a result. Each solve keeps the claim of the exact solve it is.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
