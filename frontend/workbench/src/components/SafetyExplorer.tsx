import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, EpistemicBanner, ReceiptChip, Spinner, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import {
  type ClosedLoop,
  SCENARIOS,
  type SafetyResult,
  parseNumber,
  summarize,
  timeAxis,
} from "../lib/robotics";
import { MultiLineChart } from "./MultiLineChart";

const FIELDS = [
  ["state0", "Start position"],
  ["state1", "Start velocity"],
  ["uNominal", "Nominal command"],
  ["low", "Uncertainty, low"],
  ["high", "Uncertainty, high"],
  ["truth", "Actual value"],
  ["steps", "Steps"],
] as const;

type FieldKey = (typeof FIELDS)[number][0];
const DEFAULTS: Record<FieldKey, string> = {
  state0: "0.2",
  state1: "0.5",
  uNominal: "3",
  low: "0.8",
  high: "1.2",
  truth: "1.0",
  steps: "60",
};

/** The arguments for the capability, or the first thing wrong with the form. */
export function safetyArguments(
  scenario: string,
  text: Record<FieldKey, string>,
): { args: Record<string, unknown> | null; problem: string | null } {
  const n = Object.fromEntries(FIELDS.map(([k]) => [k, parseNumber(text[k])])) as Record<FieldKey, number | null>;
  for (const [k, label] of FIELDS) {
    if (n[k] === null) return { args: null, problem: `${label} needs a number.` };
  }
  const low = n.low as number;
  const high = n.high as number;
  const steps = Math.round(n.steps as number);
  if (low > high) return { args: null, problem: "The low end of the uncertainty must not exceed the high end." };
  if (steps < 1 || steps > 400) return { args: null, problem: "Steps must be between 1 and 400." };
  return {
    args: {
      scenario,
      state: [n.state0, n.state1],
      u_nominal: n.uNominal,
      uncertainty_range: [low, high],
      true_uncertainty: n.truth,
      simulate_steps: steps,
      compare_unfiltered: true,
    },
    problem: null,
  };
}

export function Outcome({ title, loop }: { title: string; loop: ClosedLoop }) {
  const s = summarize(loop);
  return (
    <Stat
      label={title}
      value={
        <StatusBadge tone={loop.violated ? "refused" : "ok"}>
          {loop.violated ? `exceeds the limit by ${formatNumber(s.exceededBy)}` : "stays inside the limit"}
        </StatusBadge>
      }
      hint={`furthest position ${formatNumber(loop.max_position)} of ${formatNumber(loop.limit)}`}
    />
  );
}

function Charts({ safe, bare }: { safe: ClosedLoop; bare: ClosedLoop | undefined }) {
  const t = timeAxis(safe);
  return (
    <div className="stack">
      <MultiLineChart
        ariaLabel="Position over time with and without the safety filter"
        x={t}
        xLabel="Time (s)"
        yLabel="Position"
        series={[
          { label: "With the filter", y: safe.position, color: "var(--chart-2)" },
          ...(bare ? [{ label: "Without the filter", y: bare.position, color: "var(--chart-3)", dashed: true }] : []),
        ]}
        refs={[
          { y: safe.limit, label: "safe limit", color: "var(--danger)" },
          ...(safe.wall !== safe.limit ? [{ y: safe.wall, label: "wall", color: "var(--ink-subtle)" }] : []),
        ]}
      />
      <MultiLineChart
        ariaLabel="Command over time, nominal and applied"
        x={t}
        xLabel="Time (s)"
        yLabel="Command"
        series={[
          { label: "Nominal command", y: safe.u_nominal, color: "var(--chart-3)", dashed: true },
          { label: "Applied after the filter", y: safe.u_applied, color: "var(--chart-2)" },
        ]}
      />
    </div>
  );
}

/** Run the rollout safety filter on a built-in contact scenario and compare it with no filter. */
export function SafetyExplorer() {
  const qc = useQueryClient();
  const [scenario, setScenario] = useState<(typeof SCENARIOS)[number]["id"]>("block_wall");
  const [text, setText] = useState<Record<FieldKey, string>>(DEFAULTS);
  const [env, setEnv] = useState<Envelope | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const info = SCENARIOS.find((s) => s.id === scenario) ?? SCENARIOS[0];

  const run = async () => {
    const { args, problem } = safetyArguments(scenario, text);
    if (!args) {
      setError(problem);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setEnv(await api.invoke("control.filter_rollout_cbf", args, false));
      for (const k of ["ledger", "session"]) void qc.invalidateQueries({ queryKey: [k] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  const result = env?.ok ? (env.result as unknown as SafetyResult) : null;
  const safe = result?.closed_loop;
  const bare = result?.closed_loop_unfiltered;
  const safeSummary = safe ? summarize(safe) : null;

  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Contact safety filter</h3>
          <span className="muted">no FEM solve, runs in seconds</span>
        </div>
        <p className="muted">
          The filter checks each command by simulating what would happen over the next moments under every
          plausible value of the unknown, and replaces the command if any of them would cross the limit. It does
          not need derivatives of the dynamics.
        </p>

        <div className="row">
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Scenario</span>
            <select
              aria-label="Scenario"
              value={scenario}
              onChange={(e) => setScenario(e.target.value as typeof scenario)}
            >
              {SCENARIOS.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <span className="muted">{info.hint}</span>
        </div>

        <div className="grid grid-3">
          {FIELDS.map(([key, label]) => (
            <label key={key} className="stack" style={{ gap: 4 }}>
              <span className="muted">
                {key === "low" || key === "high"
                  ? `${label} (${info.uncertain})`
                  : key === "truth"
                    ? `Actual ${info.uncertain}`
                    : label}
              </span>
              <input
                aria-label={label}
                inputMode="decimal"
                value={text[key]}
                onChange={(e) => setText((t) => ({ ...t, [key]: e.target.value }))}
              />
            </label>
          ))}
        </div>

        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void run()}>
            Run with and without the filter
          </Button>
          {busy ? <Spinner label="Simulating" /> : null}
        </div>
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
        {env && !env.ok ? (
          <div className="banner" role="alert">
            <span className="mono">{env.error_code}</span>: {env.error_message}
            {env.recovery_hint ? ` ${env.recovery_hint}` : ""}
          </div>
        ) : null}

        {result && safe ? (
          <div className="stack">
            <div className="grid grid-3">
              {bare ? <Outcome title="Without the filter" loop={bare} /> : null}
              <Outcome title="With the filter" loop={safe} />
              <Stat
                label="Filter changed the command"
                value={`${safeSummary?.modifiedSteps ?? 0} of ${safeSummary?.steps ?? 0} steps`}
              />
            </div>
            <Charts safe={safe} bare={bare} />
            <div className="row">
              <StatusBadge tone={result.decision.modified ? "fallback" : "neutral"}>
                first step: {result.decision.state.toLowerCase().replace(/_/g, " ")}
              </StatusBadge>
              <span className="muted">{result.decision.reason}</span>
              <ReceiptChip sha={env?.receipt_sha256 ?? result.decision.receipt_sha256} />
            </div>
          </div>
        ) : null}

        <EpistemicBanner>
          A one-dimensional demonstration of the method on two built-in scenarios. It shows how the filter
          behaves, and it is not a safety case for a real robot: your own dynamics cannot be plugged in here yet.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
