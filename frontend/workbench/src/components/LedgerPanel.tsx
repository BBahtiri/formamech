import { useQueryClient } from "@tanstack/react-query";
import { Fragment, Suspense, lazy, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, EmptyState, ReceiptChip, Spinner, StatusBadge, Tabs } from "../kit";
import type { RunOrigin } from "../api/types";
import { useLedger, useLedgerVerification } from "../lib/queries";
import { originBadge, originText } from "../lib/runs";
import { useHashScroll } from "../lib/scroll";
import { BandCheckLine } from "./BandChecks";
import { LineageView } from "./LineageView";

// The layout engine is only needed once someone opens the graph.
const LineageGraph = lazy(() => import("./LineageGraph").then((m) => ({ default: m.LineageGraph })));

const VIEWS = [
  { id: "runs", label: "Runs" },
  { id: "lineage", label: "File lineage" },
  { id: "graph", label: "Provenance graph" },
] as const;
type View = (typeof VIEWS)[number]["id"];

/** A ledger entry's client kind, as the runs API names its origin. */
const ORIGIN_OF: Record<string, RunOrigin> = { mcp: "agent", cli: "cli", workbench: "workbench" };

/** Every capability call this project made, with a button that re-checks the chain. */
export function LedgerPanel() {
  const qc = useQueryClient();
  const { data, isLoading } = useLedger();
  const verify = useLedgerVerification();
  const [filter, setFilter] = useState("");
  const [onlyProblems, setOnlyProblems] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // In the address, so a graph can be linked to from a result and shared.
  const [params, setParams] = useSearchParams();
  const view: View = VIEWS.find((v) => v.id === params.get("ledger"))?.id ?? "runs";
  const setView = (next: View) =>
    setParams(
      (prev) => {
        prev.set("ledger", next);
        return prev;
      },
      { replace: true },
    );
  useHashScroll("audit-trail", Boolean(data && data.total > 0));

  const entries = [...(data?.entries ?? [])].reverse();
  const shown = entries.filter(
    (e) => e.capability.includes(filter.trim()) && (!onlyProblems || !e.ok || Boolean(e.error_code)),
  );

  const recheck = async () => {
    setError(null);
    try {
      await qc.invalidateQueries({ queryKey: ["ledger"] });
      await qc.fetchQuery({ queryKey: ["ledger-verify"], queryFn: api.verifyLedger, staleTime: 0 });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  if (isLoading) return <Spinner />;
  if (!data || data.total === 0) {
    return (
      <EmptyState
        title="Nothing recorded yet"
        detail="Every capability you run is written to a tamper-evident ledger. It appears here after your first run."
      />
    );
  }

  const v = verify.data;
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            {v ? (
              <StatusBadge tone={v.ok ? "ok" : "refused"}>
                {v.ok ? `hash chain intact, ${data.total} entries` : "hash chain broken"}
              </StatusBadge>
            ) : (
              <Spinner label="Checking" />
            )}
            <span className="muted">Each entry contains the hash of the one before it, so edits show.</span>
          </div>
          <Button onClick={() => void recheck()}>Verify again</Button>
        </div>
        {v && !v.ok ? (
          <div className="banner" role="alert">
            {v.errors.join("; ")}
          </div>
        ) : null}
        {v?.ok && v.restarts && v.restarts.length > 0 ? (
          <p className="muted">
            An older FormaMech started a new chain when another session opened this project (at{" "}
            {v.restarts.length === 1 ? "entry" : "entries"} {v.restarts.join(", ")}). Each part checks out, and new
            entries link into one chain.
          </p>
        ) : null}
        {v?.band_checks?.map((b) => (
          <BandCheckLine
            key={b.bands_sha256}
            of={b}
            prefix={`Error bands of ${b.bands_of === "self_heating" ? "how warm a part gets" : "quick answers for other loads"} (entry ${b.entry}): `}
          />
        ))}
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
        <Tabs label="Ledger view" tabs={VIEWS} value={view} onChange={setView}>
          {view === "lineage" ? (
            <LineageView />
          ) : view === "graph" ? (
            <Suspense fallback={<Spinner label="Loading the graph" />}>
              <LineageGraph />
            </Suspense>
          ) : (
            <>
              <div className="row">
                <input
                  aria-label="Filter by capability"
                  placeholder="Filter by capability"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  style={{ width: 260 }}
                />
                <label className="row muted" style={{ gap: 6 }}>
                  <input type="checkbox" checked={onlyProblems} onChange={(e) => setOnlyProblems(e.target.checked)} /> Only
                  refusals, failures and unsolved runs
                </label>
                <span className="muted">
                  {shown.length} of {entries.length} shown
                  {data.total > entries.length ? ` (latest ${entries.length} of ${data.total})` : ""}
                </span>
              </div>
              <table className="table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Capability</th>
                    <th>Outcome</th>
                    <th>Time</th>
                    <th>Receipt</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.map((e) => (
                    <Fragment key={e.entry_sha256}>
                      <tr onClick={() => setOpen(open === e.entry_sha256 ? null : e.entry_sha256)} style={{ cursor: "pointer" }}>
                        <td className="muted mono">{e.index}</td>
                        <td className="mono">
                          {e.capability}
                          {e.client && e.client.kind !== "workbench" ? (
                            <span className="muted" title={`Run by ${originText(ORIGIN_OF[e.client.kind] ?? "unrecorded", e.client)}`}>
                              {" "}
                              · {originBadge(ORIGIN_OF[e.client.kind] ?? "unrecorded", e.client)}
                            </span>
                          ) : null}
                          {typeof e.resolved_arguments?.reference_solver === "string" ? (
                            <span className="muted" title="The reference solver this call used">
                              {" "}
                              · {e.resolved_arguments.reference_solver}
                            </span>
                          ) : null}
                        </td>
                        <td>
                          <StatusBadge tone={!e.ok ? "refused" : e.error_code ? "fallback" : "ok"}>
                            {e.error_code?.toLowerCase() ?? (!e.ok ? "failed" : e.dry_run ? "dry run" : "ok")}
                          </StatusBadge>
                        </td>
                        <td className="muted mono">
                          {e.timestamp_utc.replace("T", " ").replace("Z", "")} · {e.wall_time_s.toFixed(2)} s
                        </td>
                        <td>
                          <ReceiptChip sha={e.receipt_sha256} />
                        </td>
                      </tr>
                      {open === e.entry_sha256 ? (
                        <tr>
                          <td colSpan={5}>
                            <pre className="json">{JSON.stringify({ arguments: e.arguments, resolved_arguments: e.resolved_arguments, artifacts: e.artifact_paths, used_files: e.used_files, inputs_declared: e.inputs_declared, generated_files: e.generated_files, entry_sha256: e.entry_sha256 }, null, 2)}</pre>
                          </td>
                        </tr>
                      ) : null}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </Tabs>
      </div>
    </Card>
  );
}
