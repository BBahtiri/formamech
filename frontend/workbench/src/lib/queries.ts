import { type QueryClient, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { api } from "../api/client";

export const usePages = () => useQuery({ queryKey: ["pages"], queryFn: api.pages, staleTime: Infinity });
export const useCapabilities = () =>
  useQuery({ queryKey: ["capabilities"], queryFn: api.capabilities, staleTime: 60_000 });
export const useCapability = (name: string) =>
  useQuery({ queryKey: ["capability", name], queryFn: () => api.capability(name) });
export const useProject = () => useQuery({ queryKey: ["project"], queryFn: api.project });
export const useJobs = () =>
  useQuery({
    queryKey: ["jobs"],
    queryFn: api.jobs,
    refetchInterval: (q) =>
      q.state.data?.some((j) => j.state === "RUNNING" || j.state === "PENDING") ? 1500 : 10_000,
  });
export const useFiles = (suffixes: string[] = []) =>
  useQuery({ queryKey: ["files", suffixes.join(",")], queryFn: () => api.files(suffixes) });
export const useLedger = () => useQuery({ queryKey: ["ledger"], queryFn: () => api.ledger(200) });

/** What the ledger says when its hash chain is walked, and the checks of error bands that it holds. */
export const useLedgerVerification = () =>
  useQuery({ queryKey: ["ledger-verify"], queryFn: api.verifyLedger, staleTime: 30_000, retry: false });
/**
 * Runs of every client of the project. Polled, because an agent over MCP or the CLI can add one at any time
 * without the Workbench knowing.
 */
export const useRuns = () =>
  useQuery({ queryKey: ["runs"], queryFn: () => api.runs(200), refetchInterval: 10_000 });
/** Where the project's robot stands: what is done, out of date or missing, and what comes next. */
export const useRobotStatus = () => useQuery({ queryKey: ["robot"], queryFn: api.robotStatus });
export const useSession = () => useQuery({ queryKey: ["session"], queryFn: api.session });
export const useDoctor = () => useQuery({ queryKey: ["doctor"], queryFn: api.doctor });
export const useReferenceSolvers = () =>
  useQuery({ queryKey: ["reference-solvers"], queryFn: api.referenceSolvers });

const TERMINAL = ["SUCCEEDED", "REFUSED", "FAILED", "CANCELLED"];

export const isTerminal = (state: string) => TERMINAL.includes(state);

/** Whether a real (not dry-run) job of any of these capabilities is still pending or running. */
export function useActiveJob(capabilities: readonly string[]): boolean {
  const jobs = useJobs().data ?? [];
  return jobs.some((j) => capabilities.includes(j.capability) && !j.dry_run && !isTerminal(j.state));
}

export const useJob = (id: string | null) =>
  useQuery({
    queryKey: ["job", id],
    queryFn: () => api.job(id as string),
    enabled: id !== null,
    refetchInterval: (q) => (q.state.data && isTerminal(q.state.data.state) ? false : 1500),
  });

const PROJECT_VIEWS = [
  "jobs",
  "project",
  "measurements",
  "fields",
  "files",
  "session",
  "ledger",
  "ledger-verify",
  "credibility",
  "runs",
  "qualification",
  "discretization",
  "red-team",
  "part-answers",
  "method-choice",
  "heating-map",
  "bundle-manifest",
  "reference-solvers",
  "plan",
  "robot",
];

/** Refresh every view that is derived from the project (new geometry, results, timings, ledger entries). */
export function refreshProjectViews(qc: QueryClient): void {
  for (const key of PROJECT_VIEWS) void qc.invalidateQueries({ queryKey: [key] });
}

/**
 * When a job reaches a terminal state the project changed, so every view
 * derived from it is refreshed. Mounted once in the shell. A job first seen
 * already finished (it ended between two polls of the job list) counts too,
 * once the first list has been read.
 */
export function useJobCompletionSync(): void {
  const qc = useQueryClient();
  const jobs = useJobs().data;
  const seen = useRef<Map<string, string>>(new Map());
  const primed = useRef(false);
  useEffect(() => {
    if (!jobs) return;
    let changed = false;
    for (const j of jobs) {
      const before = seen.current.get(j.id);
      if (primed.current && before !== j.state && isTerminal(j.state)) changed = true;
      seen.current.set(j.id, j.state);
    }
    primed.current = true;
    if (changed) refreshProjectViews(qc);
  }, [jobs, qc]);
}

/**
 * When another client of the project (an agent over MCP, the CLI) finishes a run, the project changed under the
 * Workbench: a new part, a new design, new fields. Every derived view is refreshed, as after a job. Mounted once in
 * the shell next to {@link useJobCompletionSync}; the Workbench's own runs are already covered by that.
 */
export function useOutsideRunSync(): void {
  const qc = useQueryClient();
  const runs = useRuns().data?.runs;
  const newest = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    if (!runs) return;
    const outside = runs.find((r) => r.origin !== "workbench");
    const sha = outside?.entry_sha256 ?? null;
    if (newest.current !== undefined && sha !== null && sha !== newest.current) refreshProjectViews(qc);
    newest.current = sha;
  }, [runs, qc]);
}
