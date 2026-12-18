/**
 * Runs of the project from every client: the Workbench, an agent over MCP, the CLI. They share one session and one
 * ledger, and the harness keeps each successful result, so a page shows an agent's run the way it shows its own.
 */
import type { RunClient, RunOrigin, RunSummary } from "../api/types";

/** Who ran it, for a sentence: "an agent over MCP (claude-code)", "the Workbench", "the command line". */
export function originText(origin: RunOrigin, client: RunClient | null | undefined): string {
  switch (origin) {
    case "agent":
      return client?.name ? `an agent over MCP (${client.name})` : "an agent over MCP";
    case "workbench":
      return "the Workbench";
    case "cli":
      return "the command line";
    default:
      return "a client that did not record itself";
  }
}

/** A short badge label for who ran it. */
export function originBadge(origin: RunOrigin, client: RunClient | null | undefined): string {
  switch (origin) {
    case "agent":
      return client?.name ? `Agent · ${client.name}` : "Agent";
    case "workbench":
      return "Workbench";
    case "cli":
      return "CLI";
    default:
      return "Unrecorded";
  }
}

/** Successful runs of a capability whose result can be shown, newest first. */
export function runsOf(runs: readonly RunSummary[] | undefined, capability: string): RunSummary[] {
  return (runs ?? []).filter((r) => r.capability === capability && r.result_available);
}

/** "17 Dec, 17:42" in the browser's time zone, from the ledger's UTC stamp. */
export function runTime(timestampUtc: string): string {
  const d = new Date(timestampUtc);
  if (Number.isNaN(d.getTime())) return timestampUtc;
  return d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}
