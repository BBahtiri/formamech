import { useQueries } from "@tanstack/react-query";
import { api } from "../api/client";
import type { RunClient, RunOrigin } from "../api/types";
import { useJobs, useRuns } from "./queries";
import { runsOf } from "./runs";

export interface EffectiveStiffness {
  /** Axis the load acts along: 0 = x, 1 = y, 2 = z. */
  axis: number;
  loadN: number;
  peakDisplacementMm: number;
  /** Load over peak displacement, in N/m. A secant estimate along the load axis, not a stiffness matrix. */
  nPerM: number;
}

/**
 * Effective stiffness of the part along its load from a static solve: the largest face reaction
 * divided by the peak displacement. It is a single-number estimate for handing a compliant link to a
 * robot simulator, and the UI says so.
 */
export function effectiveStiffness(result: unknown): EffectiveStiffness | null {
  if (!result || typeof result !== "object") return null;
  const r = result as { reactions_n?: Record<string, number[]>; max_displacement_mm?: number };
  const disp = r.max_displacement_mm;
  if (typeof disp !== "number" || !(disp > 0) || !r.reactions_n) return null;
  let best: number[] | null = null;
  let bestNorm = 0;
  for (const v of Object.values(r.reactions_n)) {
    if (!Array.isArray(v) || v.length !== 3) continue;
    const n = Math.hypot(v[0] ?? 0, v[1] ?? 0, v[2] ?? 0);
    if (n > bestNorm) {
      bestNorm = n;
      best = v;
    }
  }
  if (!best || !(bestNorm > 0)) return null;
  const abs = best.map((c) => Math.abs(c));
  const axis = abs.indexOf(Math.max(abs[0] ?? 0, abs[1] ?? 0, abs[2] ?? 0));
  return { axis, loadN: bestNorm, peakDisplacementMm: disp, nPerM: (bestNorm / disp) * 1000 };
}

/** The newest usable result of a capability, and who made it. */
export interface LatestResult {
  /** The Workbench job that made it, or null when another client of the project (an agent, the CLI) did. */
  jobId: string | null;
  result: Record<string, unknown>;
  origin: RunOrigin;
  client: RunClient | null;
  /** UTC time it finished, when known. */
  at: string | null;
}

/**
 * The newest successful run of a capability whose result passes `usable` (for example: the solve converged), from
 * the Workbench's own jobs or from any other client of the project, such as an agent over MCP. Looks at the last few
 * runs of each, newest first.
 */
export function useLatestResult(
  capability: string,
  usable: (result: Record<string, unknown>) => boolean = () => true,
): LatestResult | null {
  const jobs = useJobs().data ?? [];
  const recent = jobs.filter((j) => j.capability === capability && j.state === "SUCCEEDED" && !j.dry_run).slice(0, 5);
  const details = useQueries({
    queries: recent.map((j) => ({ queryKey: ["job", j.id], queryFn: () => api.job(j.id), staleTime: Infinity })),
  });
  const runs = runsOf(useRuns().data?.runs, capability).slice(0, 5);
  const runDetails = useQueries({
    queries: runs.map((r) => ({
      queryKey: ["run", r.entry_sha256],
      queryFn: () => api.run(r.entry_sha256),
      staleTime: Infinity,
    })),
  });
  let fromJob: LatestResult | null = null;
  for (const d of details) {
    const r = d.data?.result;
    if (d.data && r?.ok && r.result && usable(r.result)) {
      fromJob = { jobId: d.data.id, result: r.result, origin: "workbench", client: null, at: d.data.finished_at };
      break;
    }
  }
  let fromRun: LatestResult | null = null;
  for (const d of runDetails) {
    const r = d.data;
    if (r && r.result_status === "verified" && r.result && usable(r.result)) {
      fromRun = { jobId: null, result: r.result, origin: r.origin, client: r.client, at: r.timestamp_utc };
      break;
    }
  }
  if (!fromRun) return fromJob;
  if (!fromJob) return fromRun;
  // Both stamps are UTC "YYYY-MM-DDTHH:MM:SSZ", so they order as text. A job's own run is in the ledger too and
  // finishes a moment before the job does, so a tie or near-tie keeps the job.
  return (fromRun.at ?? "") > (fromJob.at ?? "") ? fromRun : fromJob;
}
