import { Link } from "react-router-dom";
import type { Envelope, MaterialIdentification } from "../api/types";
import { Card, EpistemicBanner, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import { CurveChart } from "./CurveChart";

// Admissibility is checked to numerical precision, so the bars are tight.
export const STRESS_FREE_TOL_MPA = 1e-6;
export const OBJECTIVITY_TOL = 1e-6;

export function materialChecks(r: MaterialIdentification): { label: string; ok: boolean; value: string }[] {
  return [
    {
      label: "Stress-free at rest",
      ok: r.checks.stress_free_reference_max_abs_mpa <= STRESS_FREE_TOL_MPA,
      value: `${formatNumber(r.checks.stress_free_reference_max_abs_mpa)} MPa`,
    },
    {
      label: "Objective (frame-indifferent)",
      ok: r.checks.objectivity_rel_error <= OBJECTIVITY_TOL,
      value: `${formatNumber(r.checks.objectivity_rel_error)} rel. error`,
    },
    { label: "All values finite", ok: r.checks.all_finite, value: r.checks.all_finite ? "yes" : "no" },
  ];
}

/** Identified material: admissibility checks, the stress-stretch curve and its claim level. */
export function MaterialResult({ env }: { env: Envelope }) {
  if (!env.ok || !env.result || env.dry_run) return null;
  const r = env.result as unknown as MaterialIdentification;
  if (!r.uniaxial_response) return null;
  const checks = materialChecks(r);
  const allOk = checks.every((c) => c.ok);
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Identified material</h3>
            <StatusBadge tone={allOk ? "ok" : "refused"}>{allOk ? "admissible" : "check failed"}</StatusBadge>
            <StatusBadge tone="unverified">{r.claim_level.toLowerCase()}</StatusBadge>
          </div>
          <span className="muted mono">{r.inference_ms.toFixed(1)} ms · {r.theta_size} parameters</span>
        </div>
        <div className="grid grid-3">
          {checks.map((c) => (
            <Card key={c.label}>
              <Stat label={c.label} value={<StatusBadge tone={c.ok ? "ok" : "refused"}>{c.ok ? "pass" : "fail"}</StatusBadge>} hint={c.value} />
            </Card>
          ))}
        </div>
        <span className="eyebrow">Uniaxial response</span>
        <CurveChart
          x={r.uniaxial_response.stretch}
          y={r.uniaxial_response.nominal_stress_mpa}
          xLabel="Stretch (current length / original length)"
          yLabel="Nominal stress (MPa)"
          label="Uniaxial nominal stress against stretch"
        />
        {r.material_state_path ? (
          <p className="muted">
            Saved as <span className="mono">{r.material_state_path}</span>. To use it in Abaqus or CalculiX, export it as a
            UMAT on the <Link to="/p/deliver">Deliver</Link> page.
          </p>
        ) : null}
        <EpistemicBanner>{r.epistemic_note}</EpistemicBanner>
      </div>
    </Card>
  );
}
