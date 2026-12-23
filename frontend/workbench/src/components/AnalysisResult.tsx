import type { Envelope, SolveStart } from "../api/types";
import { Stat } from "../kit";
import { useProject } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { FractureResult } from "./FractureResult";
import { LoadHistoryResult } from "./LoadHistoryResult";
import { PostBucklingResult } from "./PostBucklingResult";
import { SelfHeatingResult } from "./SelfHeatingResult";
import { SolveStartNote } from "./TaughtSolver";
import { Utilisation } from "./Utilisation";

const SUMMARY_FIELDS: [string, string][] = [
  ["max_displacement_mm", "Max displacement (mm)"],
  ["peak_von_mises_mpa", "Peak von Mises (MPa)"],
  ["total_strain_energy_n_mm", "Strain energy (N·mm)"],
  ["max_fbg_microstrain", "Peak fibre strain (µε)"],
  ["total_newton_iterations", "Newton iterations"],
  ["iterations", "Iterations"],
];

/** The headline numbers of a solve that converged, so the result is not only a JSON blob. */
export function SolveSummary({ env }: { env: Envelope }) {
  const r = env.result as Record<string, unknown> | null;
  if (!env.ok || !r || r.converged !== true) return null;
  const stats: [string, string][] = [];
  for (const [key, label] of SUMMARY_FIELDS) {
    const v = r[key];
    if (typeof v === "number" && Number.isFinite(v)) stats.push([label, formatNumber(v)]);
  }
  const tip = r.tip_position_mm;
  if (Array.isArray(tip) && tip.length === 3 && tip.every((v) => typeof v === "number")) {
    stats.unshift(["Tip position (mm)", (tip as number[]).map((v) => formatNumber(v)).join(", ")]);
  }
  if (stats.length === 0) return null;
  return (
    <div className="grid grid-3">
      {stats.map(([label, value]) => (
        <Stat key={label} label={label} value={value} />
      ))}
    </div>
  );
}

/** What an analysis found, drawn the same way right after the run and when its job is opened later. */
export function AnalysisResult({ env }: { env: Envelope }) {
  const project = useProject().data;
  const solve = env.result as { start?: SolveStart; total_newton_iterations?: number } | null;
  return (
    <>
      <SolveSummary env={env} />
      <SolveStartNote start={solve?.start} count={solve?.total_newton_iterations ?? 0} />
      <Utilisation env={env} project={project} />
      <SelfHeatingResult env={env} />
      <FractureResult env={env} />
      <PostBucklingResult env={env} />
      <LoadHistoryResult env={env} />
    </>
  );
}
