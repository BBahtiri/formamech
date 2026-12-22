import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { PlanCheck, PlanNeed, PlanStepReport, StepInputs } from "../api/types";
import { Card, EpistemicBanner, Spinner, StatusBadge } from "../kit";
import { capabilityHref, capabilityLabel } from "../lib/labels";

const NEED_TONE = { present: "ok", planned: "neutral", stale: "fallback", missing: "refused" } as const;
const NEED_WORD = { present: "in the project", planned: "made earlier", stale: "out of date", missing: "missing" } as const;

const STEP_TONE = {
  ready: "ok",
  blocked: "refused",
  undeclared: "unverified",
  unknown_capability: "refused",
  invalid_arguments: "refused",
} as const;
const STEP_WORD = {
  ready: "ready",
  blocked: "blocked",
  undeclared: "inputs not declared",
  unknown_capability: "unknown",
  invalid_arguments: "bad arguments",
} as const;

const VERDICT = {
  READY: { tone: "ok", word: "every step can run" },
  BLOCKED: { tone: "refused", word: "a step would fail" },
  UNCHECKED: { tone: "unverified", word: "some steps unchecked" },
} as const;

/** One input: its state, where it is, and what makes it when it is not there. */
function NeedRow({ need }: { need: PlanNeed }) {
  const makers = need.made_by.slice(0, 3);
  return (
    <li className="row" style={{ gap: 8, alignItems: "baseline" }}>
      <StatusBadge tone={NEED_TONE[need.status]}>{NEED_WORD[need.status]}</StatusBadge>
      <span>{need.label}</span>
      {need.status === "planned" && need.from_step ? <span className="muted">by step {need.from_step}</span> : null}
      {need.path ? <span className="muted mono">{need.path}</span> : null}
      {need.reason && need.status !== "present" ? <span className="muted">{need.reason}.</span> : null}
      {(need.status === "missing" || need.status === "stale") && makers.length > 0 ? (
        <span className="row" style={{ gap: 6 }}>
          <span className="muted">Made by</span>
          {makers.map((m) => (
            <Link key={m} to={capabilityHref(m)} title={m}>
              {capabilityLabel(m)}
            </Link>
          ))}
        </span>
      ) : null}
    </li>
  );
}

/** The inputs block of a dry run: what the run will read and whether each is there. */
export function StepInputsView({ inputs }: { inputs: StepInputs }) {
  const also = inputs.also_reads ?? [];
  return (
    <section className="stack" style={{ gap: 6 }} aria-label="What this run needs">
      <span className="eyebrow">What this run needs{inputs.workspace_dir ? ` (in ${inputs.workspace_dir})` : ""}</span>
      {inputs.needs.length === 0 ? (
        <span className="muted">{also.length === 0 ? "Nothing from the project." : "Nothing it cannot run without."}</span>
      ) : (
        <ul className="stack" style={{ gap: 4, margin: 0, paddingLeft: 0, listStyle: "none" }}>
          {inputs.needs.map((n) => (
            <NeedRow key={`${n.kind}-${n.path ?? ""}`} need={n} />
          ))}
        </ul>
      )}
      {also.length > 0 ? (
        <span className="muted">
          Also reads: {also.map((n) => (n.status === "stale" ? `${n.label} (${NEED_WORD.stale})` : n.label)).join(", ")}.
        </span>
      ) : null}
      {inputs.produces.length > 0 ? (
        <span className="muted">
          Writes: {inputs.produces.map((o) => o.label).join(", ")}.
        </span>
      ) : null}
    </section>
  );
}

/** A dry run's inputs block when the result carries one. */
export function stepInputsOf(result: Record<string, unknown> | null): StepInputs | null {
  const inputs = result?.inputs as StepInputs | undefined;
  return inputs && Array.isArray(inputs.needs) ? inputs : null;
}

function StepRow({ s, left }: { s: PlanStepReport; left: number }) {
  const name = s.capability ?? "?";
  const blockers = (s.needs ?? []).filter((n) => n.status === "missing" || n.status === "stale");
  return (
    <li className="stack" style={{ gap: 4 }} data-testid={`plan-step-${s.step}`}>
      <div className="row" style={{ gap: 8 }}>
        <span className="mono muted">{s.step}</span>
        <StatusBadge tone={STEP_TONE[s.status]}>{STEP_WORD[s.status]}</StatusBadge>
        <Link to={capabilityHref(name)} title={name}>
          {capabilityLabel(name)}
        </Link>
        {s.estimated_fem_solves !== undefined ? (
          <span className={`mono ${s.budget_ok === false ? "" : "muted"}`}>
            {s.estimated_fem_solves} FEM {s.estimated_fem_solves === 1 ? "solve" : "solves"}
            {s.cumulative_fem_solves !== undefined ? ` (${s.cumulative_fem_solves} of ${left} by here)` : ""}
          </span>
        ) : null}
      </div>
      {s.argument_error ? <span className="muted">{s.argument_error}</span> : null}
      {blockers.length > 0 ? (
        <ul className="stack" style={{ gap: 4, margin: 0, paddingLeft: 24, listStyle: "none" }}>
          {blockers.map((n) => (
            <NeedRow key={`${n.kind}-${n.path ?? ""}`} need={n} />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

/** A plan check: the verdict, each step with what blocks it, and the FEM solves against the budget. */
export function PlanCheckView({ plan, title }: { plan: PlanCheck; title?: string }) {
  const v = VERDICT[plan.verdict];
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row spread">
        {title ? <h3 style={{ margin: 0 }}>{title}</h3> : <span />}
        <div className="row">
          <StatusBadge tone={v.tone}>{v.word}</StatusBadge>
          <span className="mono muted">
            {plan.fem_solves_planned} of {plan.fem_solves_left} FEM solves left
          </span>
        </div>
      </div>
      <ol className="stack" style={{ gap: 8, margin: 0, paddingLeft: 0, listStyle: "none" }}>
        {plan.steps.map((s) => (
          <StepRow key={s.step} s={s} left={plan.fem_solves_left} />
        ))}
      </ol>
      <EpistemicBanner>{plan.scope}</EpistemicBanner>
    </div>
  );
}

/**
 * A planned chain of runs checked against the project before anything is spent. Read-only: it is not
 * ledgered and solves nothing, so the page shows it on every visit and it refreshes with the project.
 */
export function PlanPreview({
  title,
  intro,
  steps,
}: {
  title: string;
  intro: string;
  steps: { capability: string; arguments?: Record<string, unknown> }[];
}) {
  const q = useQuery({
    queryKey: ["plan", steps],
    queryFn: () => api.checkPlan(steps),
    enabled: steps.length > 0,
  });
  return (
    <Card>
      <div className="stack">
        <p className="muted" style={{ margin: 0 }}>
          {intro}
        </p>
        {q.isLoading ? <Spinner label="Checking the plan" /> : null}
        {q.isError ? (
          <div className="banner banner-danger" role="alert">
            The plan could not be checked: {String(q.error)}
          </div>
        ) : null}
        {q.data ? <PlanCheckView plan={q.data} title={title} /> : null}
      </div>
    </Card>
  );
}
