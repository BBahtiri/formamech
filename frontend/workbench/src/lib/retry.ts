import { useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Job } from "../api/types";

/**
 * Starts a finished job again with some arguments changed, for the suggestion a stopped solve makes.
 * Undefined while the job has not said what it was started with.
 */
export function useJobRetry(
  job: Job | undefined,
  onJob: (job: Job, suggested: Record<string, unknown>) => void,
): ((suggested: Record<string, unknown>) => Promise<void>) | undefined {
  const qc = useQueryClient();
  const args = job?.arguments;
  if (!job || !args) return undefined;
  return async (suggested) => {
    const next = await api.submitJob(job.capability, { ...args, ...suggested }, false);
    void qc.invalidateQueries({ queryKey: ["jobs"] });
    onJob(next, suggested);
  };
}
