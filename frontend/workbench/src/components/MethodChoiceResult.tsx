import type { Envelope } from "../api/types";
import { Card, Stat, StatusBadge } from "../kit";
import { CHOOSE_METHOD, METHOD_NAMES, type MethodChoiceDoc } from "../lib/methodChoice";
import { percent } from "../lib/partLoads";
import { formatSeconds } from "../lib/run";
import { Limits, Warnings } from "./PartAnswers";
import { duration } from "./TaughtSolver";

const NOWRAP = { whiteSpace: "nowrap" } as const;

const time = (seconds: number | null) => (seconds === null ? "–" : formatSeconds(seconds));

function holds({ coverage, confidence, question }: MethodChoiceDoc): string {
  const of = question === "other_shapes" ? "designs" : "loads";
  const sure = confidence === null ? "" : `, with ${percent(confidence)} confidence`;
  return `An error band holds for at least ${percent(coverage)} of ${of}${sure}.`;
}

/** What was chosen, and what every way of answering the loads costs and why it was not taken. */
export function MethodChoiceResult({ doc }: { doc: MethodChoiceDoc }) {
  return (
    <Card>
      <div className="stack">
        <p>{doc.meaning}</p>
        <Warnings of={doc.warnings} />
        <table className="table" aria-label="Ways of answering the loads">
          <thead>
            <tr>
              <th scope="col">Way</th>
              <th scope="col">Error band</th>
              <th scope="col">Time per load</th>
              <th scope="col">Time for all {doc.expected_loads}</th>
              <th scope="col">Solves for all</th>
              <th scope="col">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {doc.methods.map((m) => (
              <tr key={m.method}>
                <td>{METHOD_NAMES[m.method] ?? m.method}</td>
                <td className="mono" style={NOWRAP}>{m.band !== null ? `± ${percent(m.band)}` : m.admissible ? "solver" : "–"}</td>
                <td className="mono" style={NOWRAP}>{time(m.seconds_per_load)}</td>
                <td className="mono" style={NOWRAP}>{time(m.total_seconds)}</td>
                <td className="mono" style={NOWRAP}>{m.solves_for_all_loads ?? "–"}</td>
                <td>
                  {m.chosen ? (
                    <StatusBadge tone="ok">chosen</StatusBadge>
                  ) : m.admissible ? (
                    "accurate enough"
                  ) : (
                    <span className="muted">{m.why_not}</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {doc.methods.some((m) => m.band !== null) ? <span className="muted">{holds(doc)}</span> : null}
        <Limits of={doc.limits} />
      </div>
    </Card>
  );
}

interface Plan {
  question: MethodChoiceDoc["question"];
  measures: boolean;
  solves: number;
  train_loads?: number;
  test_loads?: number;
  model_already_measured?: boolean;
  estimated_seconds?: number | null;
}

function why(plan: Plan): string {
  if (plan.question === "other_shapes") return "one design is solved to time it";
  if (plan.model_already_measured) return "a model that was measured earlier is used";
  if (!plan.measures) return "measuring a model would not pay off for these loads";
  const train = plan.train_loads ?? 0;
  const tests = plan.test_loads ?? 0;
  const done = train + tests - plan.solves;
  return `${train} to learn from and ${tests} to test` + (done > 0 ? `, ${done} of them done already` : "");
}

/** A run of the selector: its choice, or before the run what it takes. */
export function MethodChoiceOfRun({ env }: { env: Envelope }) {
  if (env.capability !== CHOOSE_METHOD || !env.ok || !env.result) return null;
  if (!env.dry_run) return <MethodChoiceResult doc={env.result as unknown as MethodChoiceDoc} />;
  const plan = (env.result as { details?: Plan }).details;
  if (!plan) return null;
  return (
    <div className="grid grid-3">
      <Stat label="FEM solves" value={plan.solves} hint={why(plan)} />
      {plan.measures && plan.estimated_seconds != null ? (
        <Stat label="Time it takes (estimate)" value={duration(plan.estimated_seconds)} />
      ) : null}
    </div>
  );
}
