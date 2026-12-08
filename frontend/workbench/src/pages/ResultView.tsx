import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, ReceiptChip, StatusBadge } from "../kit";

/** Renders a harness envelope: outcome, recovery hint, next steps, artifacts. */
export function ResultView({ env }: { env: Envelope }) {
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <StatusBadge tone={env.ok ? "ok" : "refused"}>
              {env.ok ? (env.dry_run ? "dry run passed" : "completed") : "refused"}
            </StatusBadge>
            <span className="mono">{env.capability}</span>
            <ReceiptChip sha={env.receipt_sha256} />
          </div>
          <span className="muted mono">{env.wall_time_s.toFixed(2)} s</span>
        </div>

        {!env.ok ? (
          <div className="stack">
            <p>
              <span className="mono">{env.error_code}</span>: {env.error_message}
            </p>
            {env.recovery_hint ? <p className="muted">{env.recovery_hint}</p> : null}
          </div>
        ) : null}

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

        {env.allowed_next_actions.length > 0 ? (
          <div className="row">
            <span className="eyebrow">Next</span>
            {env.allowed_next_actions.map((n) => (
              <Link key={n} to={`/c/${encodeURIComponent(n)}`} className="chip">
                {n}
              </Link>
            ))}
          </div>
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
