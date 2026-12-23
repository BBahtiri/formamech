import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button } from "../kit";

interface Plan {
  estimated_fem_solves?: number;
  fem_solves_left?: number;
  budget_ok?: boolean;
  details?: { estimated_seconds?: number | null };
}

/** Longest time that is granted in one go (s). */
const A_DAY = 86400;

/**
 * Shown where a run needs more FEM solves than the session has left. The limit keeps agents from
 * spending without end; the person at the Workbench can raise it here instead of starting it again.
 */
export function MoreSolves({ env }: { env: Envelope }) {
  const plan = env.dry_run && env.ok ? (env.result as Plan | null) : null;
  const short = plan?.budget_ok === false;
  if (!short && env.error_code !== "BUDGET_OR_RESOURCE_LIMIT") return null;
  const need = Math.min(2000, Math.max(1, plan?.estimated_fem_solves ?? 100));
  return (
    <div className="stack" style={{ gap: 8 }}>
      {short ? (
        <p>
          This needs {need} FEM solves, and {plan?.fem_solves_left} are left in this project.
        </p>
      ) : null}
      <Allow need={need} time={plan?.details?.estimated_seconds ?? null} />
    </div>
  );
}

function Allow({ need, time }: { need: number; time: number | null }) {
  const qc = useQueryClient();
  const [state, setState] = useState<"ask" | "busy" | "done">("ask");
  const [error, setError] = useState<string | null>(null);
  const allow = async () => {
    setState("busy");
    setError(null);
    try {
      // Twice the estimate, because this computer may be busier than it was then.
      await api.allowSolves(need, time ? Math.min(A_DAY, Math.max(1800, 2 * time)) : undefined);
      for (const k of ["session", "ledger", "plan"]) void qc.invalidateQueries({ queryKey: [k] });
      setState("done");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      setState("ask");
    }
  };
  if (state === "done") {
    return (
      <p role="status">
        {need} FEM solves are allowed now. You can start the run.
      </p>
    );
  }
  return (
    <>
      <div className="row">
        <Button onClick={() => void allow()} disabled={state === "busy"}>
          Allow {need} FEM solves
        </Button>
        <span className="muted">The ledger records it.</span>
      </div>
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
    </>
  );
}
