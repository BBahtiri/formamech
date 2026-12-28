import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, ReceiptChip, StatusBadge } from "../kit";
import { noSolution, unsolvedLabel } from "../lib/convergence";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import { BandRecheckPlan } from "../components/BandChecks";
import { ConvergencePanel } from "../components/ConvergencePanel";
import { PlanCheckView, StepInputsView, stepInputsOf } from "../components/PlanCheck";
import { CredibilityResult } from "../components/CredibilityTable";
import { HeatingPlan } from "../components/HeatingMap";
import { MoreSolves } from "../components/MoreSolves";
import { MethodChoiceOfRun } from "../components/MethodChoiceResult";
import { AnswersPlan } from "../components/PartAnswers";
import { RevisionOfRun } from "../components/RevisionResult";
import { LessonPlan } from "../components/TaughtSolver";
import type { PlanCheck } from "../api/types";

/** The one status word of a run: a converged solve says so, everything else completes or is refused. */
export function outcomeLabel(env: Envelope): string {
  if (!env.ok) return "refused";
  if (env.dry_run) return stepInputsOf(env.result)?.ready === false ? "dry run: inputs missing" : "dry run passed";
  if (noSolution(env)) return unsolvedLabel(env.error_code);
  return (env.result as { converged?: unknown } | null)?.converged === true ? "converged" : "completed";
}

/** A dry run whose arguments pass but whose inputs are not all in the project. */
function inputsMissing(env: Envelope): boolean {
  return env.ok && env.dry_run && stepInputsOf(env.result)?.ready === false;
}

function planOf(env: Envelope): PlanCheck | null {
  const r = env.result as Partial<PlanCheck> | null;
  return env.ok && !env.dry_run && r?.schema === "formamech.plan-check-v1" ? (r as PlanCheck) : null;
}

/**
 * Renders a harness envelope: one status line, the refusal and how to recover, the headline numbers a
 * page passes as children, artifacts, and the next steps as plain-language links.
 */
export function ResultView({
  env,
  logHref,
  onRetry,
  children,
}: {
  env: Envelope;
  /** The job log, when the run was a background job. */
  logHref?: string;
  /** Runs the same capability again with these arguments changed, for a solve that did not converge. */
  onRetry?: (suggested: Record<string, unknown>) => Promise<void>;
  children?: ReactNode;
}) {
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <StatusBadge tone={!env.ok ? "refused" : noSolution(env) || inputsMissing(env) ? "fallback" : "ok"}>
              {outcomeLabel(env)}
            </StatusBadge>
            <span>{capabilityLabel(env.capability)}</span>
            <span className="muted mono">{env.capability}</span>
            <ReceiptChip sha={env.receipt_sha256} />
          </div>
          <div className="row">
            <span className="muted mono">{env.wall_time_s.toFixed(2)} s</span>
            {logHref ? (
              <Link to={logHref} className="muted">
                Open log
              </Link>
            ) : null}
          </div>
        </div>

        {!env.ok ? (
          <div className="stack">
            <p>
              {env.error_message} <span className="muted mono">({env.error_code})</span>
            </p>
            {env.recovery_hint ? (
              <p>
                <span className="eyebrow">How to fix it</span> {env.recovery_hint}
              </p>
            ) : null}
          </div>
        ) : null}

        {env.dry_run && stepInputsOf(env.result) ? <StepInputsView inputs={stepInputsOf(env.result)!} /> : null}
        <LessonPlan env={env} />
        <AnswersPlan env={env} />
        <MethodChoiceOfRun env={env} />
        <RevisionOfRun env={env} />
        <HeatingPlan env={env} />
        <BandRecheckPlan env={env} />
        <CredibilityResult env={env} />
        <MoreSolves env={env} />
        {planOf(env) ? <PlanCheckView plan={planOf(env)!} /> : null}

        {noSolution(env) ? <ConvergencePanel env={env} onRetry={onRetry} /> : null}
        {children}
        {noSolution(env) ? null : <ConvergencePanel env={env} />}

        {env.artifact_paths.length > 0 ? (
          <div className="stack">
            <span className="eyebrow">Artifacts</span>
            {env.artifact_paths.map((p) => (
              <div className="row" key={p}>
                <span className="mono">{p}</span>
                <Button variant="secondary" onClick={() => void api.downloadArtifact(p)}>
                  Download
                </Button>
              </div>
            ))}
          </div>
        ) : null}

        {env.ok && !noSolution(env) && env.allowed_next_actions.length > 0 ? (
          <nav className="stack" aria-label="Next steps">
            <span className="eyebrow">Next steps</span>
            <div className="row">
              {env.allowed_next_actions.map((n) => (
                <Link key={n} to={capabilityHref(n)} className="btn btn-secondary" title={n}>
                  {capabilityLabel(n)}
                </Link>
              ))}
            </div>
          </nav>
        ) : null}

        {env.result ? (
          <details>
            <summary className="muted">Result data</summary>
            <pre className="json">{JSON.stringify(env.result, null, 2)}</pre>
          </details>
        ) : null}
      </div>
    </Card>
  );
}
