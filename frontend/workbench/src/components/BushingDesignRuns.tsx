import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";
import type { RunSummary } from "../api/types";
import { Button, Card, ReceiptChip, Spinner, StatusBadge } from "../kit";
import { BUSHING_DESIGN_CAPABILITY } from "../lib/bushingDesign";
import { useProject, useRuns } from "../lib/queries";
import { originBadge, originText, runTime, runsOf } from "../lib/runs";
import { BushingDesignResult } from "./BushingDesignResult";

const nums = (v: unknown): number[] =>
  Array.isArray(v) ? v.filter((x): x is number => typeof x === "number" && Number.isFinite(x)) : [];

/** What a search asked for, in a few words, from its arguments. */
export function designTargetText(args: Record<string, unknown>): string {
  const source = typeof args.target_source === "string" ? args.target_source : "typed";
  const parts: string[] = [];
  if (source === "bundled_twin") {
    parts.push(`like ${typeof args.target_bushing === "string" ? args.target_bushing : "bush1"}`);
  } else if (source === "project_twin") {
    parts.push("like the calibrated bushing");
  } else {
    const n = Array.isArray(args.targets) ? args.targets.length : 0;
    parts.push(n === 1 ? "1 typed target" : `${n} typed targets`);
  }
  const outer = nums(args.outer_radius_range_mm);
  if (outer.length === 2) parts.push(`outer radius ${outer[0]}–${outer[1]} mm`);
  const length = nums(args.length_range_mm);
  if (length.length === 2) parts.push(`length ${length[0]}–${length[1]} mm`);
  return parts.join(", ");
}

function RunResult({ run, adoptedLatest }: { run: RunSummary; adoptedLatest?: unknown }) {
  const detail = useQuery({
    queryKey: ["run", run.entry_sha256],
    queryFn: () => api.run(run.entry_sha256),
    staleTime: Infinity,
  });
  if (detail.isLoading) return <Spinner label="Loading the search" />;
  const d = detail.data;
  if (!d || d.result_status !== "verified" || !d.result) {
    return (
      <div className="banner" role="status">
        {d?.result_status === "changed"
          ? "The kept result of this search no longer matches the hash in the ledger, so it is not shown. Run the search again."
          : "The result of this search was not kept, so it cannot be shown here. Its files are listed in the ledger."}
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 8 }}>
      <p className="muted" style={{ margin: 0 }}>
        Run by {originText(d.origin, d.client)} on {runTime(d.timestamp_utc)}, in this project's session and ledger. Its
        verified candidates can be made the project's part like those of your own searches.
      </p>
      <BushingDesignResult result={d.result} adoptedLatest={adoptedLatest} />
    </div>
  );
}

/**
 * Every hysteresis-to-part search of this project, whoever ran it: you on this page, an agent over MCP or the
 * command line. They share the project's session, so an agent's search opens here with its loops and verified
 * candidates and can be taken over like your own. The newest one opens by itself when an agent ran it.
 */
export function BushingDesignRuns({ adoptedLatest, fallback }: { adoptedLatest?: unknown; fallback?: unknown }) {
  const runs = runsOf(useRuns().data?.runs, BUSHING_DESIGN_CAPABILITY);
  const project = useProject().data;
  const [chosen, setChosen] = useState<string | null | undefined>(undefined);
  const newest = runs[0];
  const open = chosen === undefined ? (newest && newest.origin !== "workbench" ? newest.entry_sha256 : null) : chosen;
  const shown = runs.find((r) => r.entry_sha256 === open) ?? null;

  if (!newest) {
    return (
      <div className="stack" style={{ gap: 8 }}>
        {fallback ? (
          <details>
            <summary className="muted">Latest design search in this project</summary>
            <BushingDesignResult result={fallback} adoptedLatest={adoptedLatest} />
          </details>
        ) : null}
        <p className="muted" style={{ margin: 0 }}>
          An agent can run this search too. Point its MCP server at this project, for example{" "}
          <span className="mono">formamech mcp serve --workspace {project?.root ?? "<project folder>"}</span>, and its
          searches appear here.
        </p>
      </div>
    );
  }

  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Design searches in this project</h3>
          <span className="muted">
            {runs.length === 1 ? "1 search" : `${runs.length} searches`}, from this page, agents over MCP and the
            command line
          </span>
        </div>
        <table className="table">
          <thead>
            <tr>
              <th>When</th>
              <th>Run by</th>
              <th>Asked for</th>
              <th>Receipt</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const isOpen = r.entry_sha256 === open;
              return (
                <tr key={r.entry_sha256}>
                  <td className="mono" style={{ whiteSpace: "nowrap" }}>
                    {runTime(r.timestamp_utc)}
                  </td>
                  <td>
                    <span title={originText(r.origin, r.client)}>
                      <StatusBadge tone="neutral">{originBadge(r.origin, r.client)}</StatusBadge>
                    </span>
                  </td>
                  <td>{designTargetText(r.arguments)}</td>
                  <td>
                    <ReceiptChip sha={r.receipt_sha256} />
                  </td>
                  <td>
                    <Button
                      variant="tertiary"
                      aria-pressed={isOpen}
                      aria-label={`${isOpen ? "Hide" : "Show"} the search of ${runTime(r.timestamp_utc)}`}
                      onClick={() => setChosen(isOpen ? null : r.entry_sha256)}
                    >
                      {isOpen ? "Hide" : "Show"}
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {shown ? <RunResult key={shown.entry_sha256} run={shown} adoptedLatest={adoptedLatest} /> : null}
      </div>
    </Card>
  );
}
