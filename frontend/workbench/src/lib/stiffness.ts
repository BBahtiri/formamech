import { useQueries } from "@tanstack/react-query";
import { api } from "../api/client";
import { useJobs } from "./queries";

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

/**
 * The newest successful job of a capability whose result passes `usable` (for example: the solve
 * converged). Looks at the last few runs only, newest first.
 */
export function useLatestResult(
  capability: string,
  usable: (result: Record<string, unknown>) => boolean = () => true,
): { jobId: string; result: Record<string, unknown> } | null {
  const jobs = useJobs().data ?? [];
  const recent = jobs.filter((j) => j.capability === capability && j.state === "SUCCEEDED" && !j.dry_run).slice(0, 5);
  const details = useQueries({
    queries: recent.map((j) => ({ queryKey: ["job", j.id], queryFn: () => api.job(j.id), staleTime: Infinity })),
  });
  for (const d of details) {
    const r = d.data?.result;
    if (d.data && r?.ok && r.result && usable(r.result)) return { jobId: d.data.id, result: r.result };
  }
  return null;
}
