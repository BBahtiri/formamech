import { useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { ApiError, api } from "../api/client";
import type { RobotStep, RobotStepState } from "../api/types";
import { Card, StatusBadge } from "../kit";
import { refreshProjectViews, useRobotStatus } from "../lib/queries";
import { robotNameOf } from "../lib/robotStatus";
import { RobotStepLink } from "./RobotStepLink";

const TONE = { done: "ok", check: "refused", out_of_date: "fallback", to_do: "neutral" } as const;
const WORD: Record<RobotStepState, string> = {
  done: "done",
  check: "not good yet",
  out_of_date: "out of date",
  to_do: "to do",
};

function StepRow({ step }: { step: RobotStep }) {
  const waits = step.missing ?? [];
  return (
    <li className="row" style={{ gap: 10, alignItems: "baseline" }} data-testid={`robot-step-${step.capability}`}>
      <StatusBadge tone={TONE[step.state]}>{WORD[step.state]}</StatusBadge>
      <RobotStepLink capability={step.capability}>{step.label}</RobotStepLink>
      <span className="muted">{step.detail ?? step.asks}</span>
      {step.state !== "done" && waits.length > 0 ? (
        <span className="muted">
          Needs a {waits.map((w) => w.label).join(" and a ")}
          {waits.every((w) => w.status === "stale") ? " made for the robot as it is now" : ""}.
        </span>
      ) : null}
    </li>
  );
}

function Steps({ steps }: { steps: RobotStep[] }) {
  return (
    <ul className="stack" style={{ gap: 8, margin: 0, paddingLeft: 0, listStyle: "none" }}>
      {steps.map((s) => (
        <StepRow key={s.capability} step={s} />
      ))}
    </ul>
  );
}

/** Which of the project's robots every step below works on. */
function RobotChoice({ robots, current }: { robots: string[]; current: string }) {
  const qc = useQueryClient();
  const id = useId();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const choose = async (robot: string) => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke("robotics.robot_status", { robot, make_current: true }, false);
      if (!env.ok) setError(env.error_message ?? "The robot could not be opened.");
      refreshProjectViews(qc);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="row" style={{ gap: 8 }}>
      <label htmlFor={id} className="muted">
        Work on
      </label>
      <select id={id} style={{ width: "auto" }} value={current} disabled={busy} onChange={(e) => void choose(e.target.value)}>
        {robots.map((r) => (
          <option key={r} value={r}>
            {robotNameOf(r)}
          </option>
        ))}
      </select>
      {error ? <span role="alert">{error}</span> : null}
    </div>
  );
}

/**
 * Where the project's robot stands: what was run on it and what came out, what no longer fits because the robot
 * changed, and what to run next. Read from the ledger (`robotics.robot_status`), so runs of an agent count too.
 */
export function RobotCard() {
  const { data: status, error } = useRobotStatus();
  if (error) {
    return (
      <div className="banner banner-danger" role="alert">
        The robot&apos;s status could not be read: {error.message}
      </div>
    );
  }
  if (!status?.robot) return null;
  // An optional step that was run counts like the others; the rest wait in the fold.
  const main = status.steps.filter((s) => !s.optional || s.state !== "to_do");
  const extra = status.steps.filter((s) => s.optional && s.state === "to_do");
  const done = main.filter((s) => s.state === "done").length;
  const next = status.next_steps[0];
  return (
    <Card featured>
      <section className="stack" aria-label="Your robot">
        <div className="row spread">
          <h3 className="h-card" style={{ margin: 0 }}>
            {status.robot.name}
          </h3>
          <StatusBadge tone={done === main.length ? "ok" : "neutral"}>
            {done} of {main.length} steps done
          </StatusBadge>
        </div>
        {status.robots.length > 1 ? <RobotChoice robots={status.robots} current={status.robot.file} /> : null}
        {next ? (
          <p style={{ margin: 0 }}>
            <span className="eyebrow">Next</span>{" "}
            <RobotStepLink capability={next.capability} />{" "}
            <span className="muted">{next.why}</span>
          </p>
        ) : null}
        <Steps steps={main} />
        {extra.length > 0 ? (
          <details>
            <summary>Optional steps ({extra.length})</summary>
            <div style={{ marginTop: 8 }}>
              <Steps steps={extra} />
            </div>
          </details>
        ) : null}
        <p className="muted" style={{ margin: 0 }}>
          A step counts as done while the robot and the files it read are unchanged. Runs of an agent or the command line
          count too. Done says it was run, not that the real robot will do the same.
        </p>
      </section>
    </Card>
  );
}
