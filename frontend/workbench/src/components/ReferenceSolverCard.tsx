import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { ReferenceSolver } from "../api/types";
import { Card, Spinner, StatusBadge, type Tone } from "../kit";
import { refreshProjectViews, useReferenceSolvers } from "../lib/queries";
import { STATUS_LABEL, independenceNote, solverName } from "../lib/referenceSolver";

const TONE: Record<ReferenceSolver["status"], Tone> = {
  ready: "ok",
  not_installed: "fallback",
  not_supported: "neutral",
};

/**
 * Which solver this project's accuracy claims are stated against. The choice applies to
 * qualification and exact predictions, is recorded in every report and receipt it
 * produces, and is itself a ledger entry. Solvers that are missing or have no adapter
 * that could be trusted are listed with the reason instead of being hidden.
 */
export function ReferenceSolverCard() {
  const qc = useQueryClient();
  const { data, isLoading, error: loadError } = useReferenceSolvers();
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);

  const choose = async (id: string) => {
    setBusy(id);
    setError(null);
    setNote(null);
    try {
      const env = await api.invoke("validate.select_reference_solver", { solver: id }, false);
      if (!env.ok) {
        setError(env.error_message ?? env.error_code ?? "The solver could not be selected.");
      } else {
        const earlier = (env.result as { earlier_claims?: string } | null)?.earlier_claims;
        setNote(earlier ?? null);
      }
      refreshProjectViews(qc);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card>
      <div className="stack" style={{ gap: 10 }} data-testid="reference-solver-card">
        <span className="eyebrow">Reference solver</span>
        <p className="muted" style={{ margin: 0 }}>
          A claim says a surrogate agrees with a solver. Choose the one your users already trust, and qualification and
          exact predictions on the <Link to="/p/surrogate">Surrogate</Link> page compare against it. Every report and
          receipt names the solver it used.
        </p>
        {isLoading ? <Spinner /> : null}
        {loadError ? (
          <div className="banner" role="alert">
            Could not read the solver list: {String(loadError)}
          </div>
        ) : null}
        {data ? (
          <div className="stack" style={{ gap: 8 }} role="radiogroup" aria-label="Reference solver">
            {data.solvers.map((s) => {
              const chosen = s.id === data.selected;
              const id = `ref-solver-${s.id}`;
              return (
                <div key={s.id} className="row" style={{ alignItems: "flex-start", gap: 10 }}>
                  <input
                    id={id}
                    type="radio"
                    name="reference-solver"
                    checked={chosen}
                    disabled={!s.selectable || busy !== null}
                    onChange={() => void choose(s.id)}
                    style={{ marginTop: 4 }}
                  />
                  <label htmlFor={id} className="stack" style={{ gap: 2, flex: 1 }}>
                    <span className="row" style={{ gap: 8 }}>
                      <strong>{solverName(s)}</strong>
                      <StatusBadge tone={TONE[s.status]}>{STATUS_LABEL[s.status]}</StatusBadge>
                      {chosen ? <StatusBadge tone="certified">in use</StatusBadge> : null}
                      {busy === s.id ? <Spinner label="Selecting" /> : null}
                    </span>
                    <span className="muted">{s.summary}</span>
                    <span className="muted">{independenceNote(s)}</span>
                    {s.reason ? <span data-testid={`reason-${s.id}`}>{s.reason}</span> : null}
                    {s.executable_path ? <span className="muted mono">{s.executable_path}</span> : null}
                  </label>
                </div>
              );
            })}
          </div>
        ) : null}
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
        {note ? (
          <div className="banner" role="status">
            {note}
          </div>
        ) : null}
        <span className="muted">
          A claim earned against a solver is numerical agreement with that solver on designs inside the trained range. It
          is not experimental validation.
        </span>
      </div>
    </Card>
  );
}
