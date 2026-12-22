import type { Envelope } from "../api/types";
import { Stat } from "../kit";
import { parseConvergence } from "../lib/convergence";
import { formatNumber } from "../lib/run";
import { CurveChart } from "./CurveChart";

export const FRACTURE_CAPABILITY = "multiphysics.solve_phase_field_fracture_3d";

const nums = (v: unknown): number[] =>
  Array.isArray(v) && v.every((x) => typeof x === "number" && Number.isFinite(x)) ? (v as number[]) : [];

/** The force a cracking part still carries, and how far the damage has come, over the solved load steps. */
export function FractureResult({ env }: { env: Envelope }) {
  if (!env.ok || env.capability !== FRACTURE_CAPABILITY) return null;
  const curve = env.result?.curve as Record<string, unknown> | undefined;
  const u = nums(curve?.displacement_mm);
  const force = nums(curve?.reaction_force_n);
  const damage = nums(curve?.max_damage);
  if (u.length === 0 || force.length !== u.length || damage.length !== u.length) return null;
  const peak = force.reduce((best, f, i) => (Math.abs(f) > Math.abs(force[best] ?? 0) ? i : best), 0);
  const c = parseConvergence(env.result);
  const partial = c !== null && !c.converged;
  return (
    <div className="stack">
      <div className="grid grid-3">
        <Stat
          label={partial ? "Largest force so far (N)" : "Peak force (N)"}
          value={formatNumber(force[peak] ?? 0)}
          hint={`at ${formatNumber(u[peak] ?? 0)} mm`}
        />
        <Stat label="Largest damage" value={formatNumber(damage[damage.length - 1] ?? 0)} hint="0 is intact, 1 is broken" />
        <Stat label="Pulled to (mm)" value={formatNumber(u[u.length - 1] ?? 0)} hint={partial ? "the last solved load step" : undefined} />
      </div>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))" }}>
        <CurveChart
          x={[0, ...u]}
          y={[0, ...force]}
          xLabel="Displacement of the pulled face (mm)"
          yLabel="Force (N)"
          label="Force against displacement over the solved load steps"
        />
        <CurveChart
          x={[0, ...u]}
          y={[0, ...damage]}
          xLabel="Displacement of the pulled face (mm)"
          yLabel="Largest damage"
          label="Largest damage against displacement over the solved load steps"
        />
      </div>
    </div>
  );
}
