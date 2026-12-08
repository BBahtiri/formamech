import { useQuery, useQueryClient } from "@tanstack/react-query";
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
export const useSession = () => useQuery({ queryKey: ["session"], queryFn: api.session });
export const useDoctor = () => useQuery({ queryKey: ["doctor"], queryFn: api.doctor });

const TERMINAL = ["SUCCEEDED", "REFUSED", "FAILED", "CANCELLED"];

export const isTerminal = (state: string) => TERMINAL.includes(state);

export const useJob = (id: string | null) =>
  useQuery({
    queryKey: ["job", id],
    queryFn: () => api.job(id as string),
    enabled: id !== null,
    refetchInterval: (q) => (q.state.data && isTerminal(q.state.data.state) ? false : 1500),
  });

/**
 * When a job reaches a terminal state the project changed (new geometry,
 * results, measured timings, ledger entries), so every view derived from it
 * is refreshed. Mounted once in the shell.
 */
export function useJobCompletionSync(): void {
  const qc = useQueryClient();
  const jobs = useJobs().data;
  const seen = useRef<Map<string, string>>(new Map());
  useEffect(() => {
    if (!jobs) return;
    let changed = false;
    for (const j of jobs) {
      const before = seen.current.get(j.id);
      if (before !== j.state && isTerminal(j.state) && before !== undefined) changed = true;
      seen.current.set(j.id, j.state);
    }
    if (changed) {
      for (const key of ["project", "measurements", "fields", "files", "session", "ledger", "qualification"]) void qc.invalidateQueries({ queryKey: [key] });
    }
  }, [jobs, qc]);
}
