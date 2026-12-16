import { Link } from "react-router-dom";
import { Card, StatusBadge } from "../kit";
import { readiness, type ReadinessState } from "../lib/readiness";
import { useLedger, usePages, useProject } from "../lib/queries";
import { useLedgerVerification } from "./LedgerPanel";

const WORD: Record<ReadinessState, string> = { done: "done", warn: "check", todo: "to do" };
const TONE = { done: "ok", warn: "fallback", todo: "neutral" } as const;

/** Release checklist built from the project itself, with a link to fix each open item. */
export function ReadinessCard({ heading = "Release readiness", here }: { heading?: string; here?: string }) {
  const project = useProject().data;
  const pages = usePages().data ?? [];
  const titleOf = (id: string) => pages.find((p) => p.id === id)?.title ?? id;
  const ledger = useLedger().data;
  const verify = useLedgerVerification();
  if (!project || !ledger) return null;
  // An empty ledger has nothing to verify, so it counts as not yet checked.
  const verified = ledger.total === 0 ? null : (verify.data?.ok ?? null);
  const { items, ready } = readiness(project, ledger.entries, verified);
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h2 className="h-card" style={{ margin: 0 }}>{heading}</h2>
          <StatusBadge tone={ready ? "ok" : "fallback"}>{ready ? "ready to release" : "not ready yet"}</StatusBadge>
        </div>
        <div className="stack" style={{ gap: 8 }}>
          {items.map((i) => (
            <div key={i.id} className="row spread" data-testid={`ready-${i.id}`}>
              <span className="row" style={{ gap: 10 }}>
                <StatusBadge tone={TONE[i.state]}>{WORD[i.state]}</StatusBadge>
                <span>
                  {i.label}
                  {i.required ? "" : " (optional)"}
                </span>
                <span className="muted">{i.detail}</span>
              </span>
              {i.state === "done" ? null : i.page === here ? (
                <span className="muted">On this page</span>
              ) : (
                <Link to={`/p/${i.page}`}>Open {titleOf(i.page)}</Link>
              )}
            </div>
          ))}
        </div>
      </div>
    </Card>
  );
}
