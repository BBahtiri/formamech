import type { CapabilitySummary } from "../api/types";

/**
 * Long or unpredictable work runs as a background job so the page never hangs:
 * every FEM or training capability, and CAD generation (the first call loads
 * the OpenCASCADE kernel and can take a minute).
 */
export function runsAsJob(cap: Pick<CapabilitySummary, "name" | "cost_class">): boolean {
  return (
    cap.cost_class === "SOLVER_ORACLE" ||
    cap.cost_class === "TRAINING_JOB" ||
    cap.name.startsWith("cad.")
  );
}

/** "nodal_von_mises_mpa" -> "Nodal von mises mpa" */
export function humanize(key: string): string {
  const s = key.replace(/_/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function formatNumber(n: number): string {
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e5 || a < 1e-3) return n.toExponential(2);
  return Number(n.toPrecision(4)).toString();
}

export function formatSeconds(s: number): string {
  if (s < 1) return `${(s * 1000).toFixed(0)} ms`;
  if (s < 120) return `${s.toFixed(1)} s`;
  if (s < 7200) return `${(s / 60).toFixed(1)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}
