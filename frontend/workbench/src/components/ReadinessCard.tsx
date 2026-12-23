import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Card, StatusBadge } from "../kit";
import { indexLineage, traceHref } from "../lib/lineage";
import { readiness, releaseApproval, type Signoffs, type ReadinessState } from "../lib/readiness";
import { useLedger, usePages, useProject } from "../lib/queries";
import { useParametricBundles } from "../lib/bundles";
import { useRedTeam } from "./BundleRedTeam";
import { useLedgerVerification } from "./LedgerPanel";
import { useLineage } from "./LineageView";

const WORD: Record<ReadinessState, string> = { done: "done", warn: "check", todo: "to do" };
const TONE = { done: "ok", warn: "fallback", todo: "neutral" } as const;

/** The approval the release rests on, compared with the files in the project. */
function useSignoffs(): Signoffs {
  const { data, isError } = useLineage();
  const ix = useMemo(() => (data ? indexLineage(data) : null), [data]);
  const found = ix && data ? releaseApproval(ix, data.ledgers) : null;
  // A signed file that no recorded run read or wrote (a report added by hand) is not in the lineage: ask for its hash.
  const unlisted = found?.standing === "unknown" ? found.path : null;
  const disk = useQuery({
    queryKey: ["ledger", "signed-file", unlisted],
    queryFn: () =>
      api.sha256(unlisted as string).then(
        (r) => r.sha256,
        (e: unknown) => {
          if (e instanceof ApiError && (e.status === 404 || e.status === 403)) return null;
          throw e;
        },
      ),
    enabled: unlisted !== null,
    retry: false,
  });
  if (isError && !data) return "error";
  if (!ix || !data) return null;
  if (unlisted === null || disk.data === undefined) return { ix, approval: found };
  return { ix, approval: releaseApproval(ix, data.ledgers, { path: unlisted, sha256: disk.data }) };
}

/** Release checklist built from the project itself, with a link to fix each open item. */
export function ReadinessCard({ heading = "Release readiness", here }: { heading?: string; here?: string }) {
  const project = useProject().data;
  const pages = usePages().data ?? [];
  const titleOf = (id: string) => pages.find((p) => p.id === id)?.title ?? id;
  const ledger = useLedger().data;
  const verify = useLedgerVerification();
  // The red team of the surrogate the session uses (or the first one).
  const { bundles, preferred } = useParametricBundles();
  const surrogate = bundles.find((b) => b.dir === preferred);
  const rtQuery = useRedTeam(preferred, surrogate?.manifest.bundle_hash ?? "");
  const rt = rtQuery.data;
  const signoffs = useSignoffs();
  if (!project || !ledger) return null;
  // An empty ledger has nothing to verify, so it counts as not yet checked.
  const verified = ledger.total === 0 ? null : (verify.data?.ok ?? null);
  const { items, ready } = readiness(
    project,
    ledger.entries,
    verified,
    rtQuery.isError
      ? { verdict: null, counterexamples: 0, probes: 0 }
      : rt
        ? { verdict: rt.verdict, counterexamples: rt.counterexamples.length, probes: rt.summary.probes_solved }
        : null,
    signoffs,
  );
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
              {i.state === "done" ? null : i.trace ? (
                <Link to={traceHref(i.trace)}>See what changed</Link>
              ) : i.page === here ? (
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
