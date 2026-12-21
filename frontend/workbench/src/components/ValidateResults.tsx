import { Link } from "react-router-dom";
import { Bar, Card, EpistemicBanner, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import {
  linearEquivalentModulusMpa,
  tierLabel,
  type GroundingResult,
  type PicpResult,
  type ScreeningReport,
  type TestPlan,
  type Vv10Dossier,
} from "../lib/validate";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function Heading({ title, passed, tier }: { title: string; passed: boolean; tier?: string }) {
  const t = tier ? tierLabel(tier) : null;
  return (
    <div className="row spread">
      <div className="row">
        <h3 style={{ margin: 0 }}>{title}</h3>
        <StatusBadge tone={passed ? "ok" : "refused"}>{passed ? "passed" : "not passed"}</StatusBadge>
        {t ? <StatusBadge tone={t.validated ? "heldout" : "unverified"}>{t.label}</StatusBadge> : null}
      </div>
    </div>
  );
}

/** Acceptance rule of ASME V&V 10: the comparison error must stay inside twice the validation uncertainty. */
function ErrorBudget({ error, u, unit }: { error: number; u: number; unit: string }) {
  const limit = 2 * u;
  const max = Math.max(error, limit) * 1.15;
  return (
    <Bar
      label="Error on blind holdout"
      value={error}
      max={max}
      display={`${formatNumber(error)} ${unit}`}
      tone={error <= limit ? "ok" : "bad"}
      marker={{ at: limit, label: `limit 2·u_val = ${formatNumber(limit)} ${unit}` }}
    />
  );
}

export function isGroundingResult(r: unknown): r is GroundingResult {
  return typeof r === "object" && r !== null && "grounding_dossier" in r;
}

export function isVv10Dossier(r: unknown): r is Vv10Dossier {
  return typeof r === "object" && r !== null && "calibrated_parameters" in r;
}

export function isTestPlan(r: unknown): r is TestPlan {
  return typeof r === "object" && r !== null && "recommendations" in r;
}

export function isScreeningReport(r: unknown): r is ScreeningReport {
  return typeof r === "object" && r !== null && "accepted_count" in r;
}

export function isPicpResult(r: unknown): r is PicpResult {
  return typeof r === "object" && r !== null && "picp_holdout" in r;
}

/** Simulation grounded with physical tests: how much of the simulation's error the tests removed. */
export function GroundingView({ result }: { result: GroundingResult }) {
  const d = result.grounding_dossier;
  const max = Math.max(d.raw_sim_holdout_rmse, d.grounded_holdout_rmse) * 1.1;
  return (
    <Card featured>
      <div className="stack">
        <Heading title="Simulation grounded with tests" passed={d.passed} tier={d.experimental_validation_tier} />
        <p>{d.reason}</p>
        <div className="grid grid-3">
          <Card>
            <Stat label="Error removed" value={pct(d.bias_reduction_fraction)} hint="of the simulation's holdout error" />
          </Card>
          <Card>
            <Stat
              label="Fit on holdouts (R²)"
              value={`${formatNumber(d.raw_sim_holdout_r2)} → ${formatNumber(d.grounded_holdout_r2)}`}
              hint="simulation alone → grounded"
            />
          </Card>
          <Card>
            <Stat label="Prior scale ρ" value={formatNumber(d.fitted_prior_scale_rho)} hint="how far the tests rescale the simulation" />
          </Card>
        </div>
        <div className="stack" style={{ gap: 8 }}>
          <span className="eyebrow">Holdout error (RMSE, {d.unit})</span>
          <Bar label="Simulation alone" value={d.raw_sim_holdout_rmse} max={max} display={formatNumber(d.raw_sim_holdout_rmse)} tone="bad" />
          <Bar label="Grounded with tests" value={d.grounded_holdout_rmse} max={max} display={formatNumber(d.grounded_holdout_rmse)} tone="ok" />
          <ErrorBudget error={d.grounded_holdout_rmse} u={d.u_val} unit={d.unit} />
        </div>
        <details>
          <summary className="muted">Uncertainty budget</summary>
          <table className="table">
            <tbody>
              {(
                [
                  ["Numerical (u_num)", d.u_num],
                  ["Inputs (u_input)", d.u_input],
                  ["Model discrepancy", d.u_discrepancy],
                  ["Measurement (u_exp)", d.u_exp],
                  ["Combined (u_val)", d.u_val],
                ] as const
              ).map(([label, v]) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td className="mono">
                    {formatNumber(v)} {d.unit}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <p className="muted">
          Calibrated on {d.calibration_specimen_ids.length} test{d.calibration_specimen_ids.length === 1 ? "" : "s"} and
          checked on {d.holdout_specimen_ids.length} held back.
        </p>
        <EpistemicBanner>
          Passing means the grounded model agrees with your blind physical tests within their uncertainty, for
          the conditions you tested. It does not cover conditions outside that range.
        </EpistemicBanner>
      </div>
    </Card>
  );
}

/** The next physical tests, ranked by what each one teaches per unit of cost. */
export function TestPlanView({ plan }: { plan: TestPlan }) {
  const top = Math.max(...plan.recommendations.map((r) => r.utility_score), 1e-9);
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Recommended next tests</h3>
          <span className="muted">
            {plan.eligible_candidate_count} candidates considered, {plan.observed_count} tests so far
            {plan.refused_inadmissible_count > 0 ? `, ${plan.refused_inadmissible_count} refused as unsafe` : ""}
          </span>
        </div>
        {plan.recommendations.length === 0 ? (
          <p className="muted">No candidate is admissible. Check the candidates in your file.</p>
        ) : (
          <div className="stack" style={{ gap: 8 }}>
            {plan.recommendations.map((r) => (
              <Bar
                key={r.candidate_id}
                label={`${r.rank}. ${r.candidate_id}`}
                value={r.utility_score}
                max={top}
                display={`${formatNumber(r.utility_score)} · cost ${formatNumber(r.test_cost)}`}
                tone="ok"
              />
            ))}
          </div>
        )}
        <p className="muted">
          Score is expected information gain plus how uncertain the simulation is there, divided by the cost of
          the test. Run the top test, add its result to your file, and ground again.
        </p>
      </div>
    </Card>
  );
}

/** Material calibrated from coupon tests, with the hand-off to an analysis. */
export function Vv10View({ dossier }: { dossier: Vv10Dossier }) {
  const d = dossier;
  const e = linearEquivalentModulusMpa(d);
  return (
    <Card featured>
      <div className="stack">
        <Heading title="Calibrated material" passed={d.passed} tier={d.experimental_validation_tier} />
        <p>{d.reason}</p>
        <table className="table">
          <thead>
            <tr>
              <th>Parameter ({d.model_family.replace(/_/g, " ")})</th>
              <th>Value</th>
              <th>Standard error</th>
            </tr>
          </thead>
          <tbody>
            {d.calibrated_parameters.map((p) => (
              <tr key={p.name}>
                <td className="mono">{p.name}</td>
                <td className="mono">
                  {formatNumber(p.value)} {p.unit}
                </td>
                <td className="mono">± {formatNumber(p.std_error)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="stack" style={{ gap: 8 }}>
          <Bar
            label="Fit on calibration coupons"
            value={d.calibration_rmse_mpa}
            max={Math.max(d.holdout_comparison_error_e_mpa, d.calibration_rmse_mpa, 2 * d.u_val_mpa) * 1.15}
            display={`${formatNumber(d.calibration_rmse_mpa)} MPa`}
          />
          <ErrorBudget error={d.holdout_comparison_error_e_mpa} u={d.u_val_mpa} unit="MPa" />
        </div>
        {e !== null ? (
          <div className="banner">
            <span>
              Near rest this material behaves like a linear solid with E ≈ {formatNumber(e)} MPa (three times the
              initial shear modulus, for an incompressible material).{" "}
              <Link to={`/p/analysis?physics=fem.solve_3d_solid&youngs_modulus_mpa=${encodeURIComponent(e.toPrecision(4))}`}>
                Use it in a 3D analysis
              </Link>
              . Large strains need the full hyperelastic response, which a linear solve does not capture.
            </span>
          </div>
        ) : null}
        <EpistemicBanner>
          This is the one place a physical claim can be earned: the model reproduces coupons that were held back
          from calibration, within the measurement uncertainty. It holds for the strain range you tested.
        </EpistemicBanner>
      </div>
    </Card>
  );
}

const ROLE_ORDER = ["TRAIN", "DEV", "HOLDOUT"];

/** An external CAE archive after screening: what was kept, what was set aside and why. */
export function ScreeningView({ report }: { report: ScreeningReport }) {
  const roles = ROLE_ORDER.map((role) => [role, report.samples.filter((s) => s.partition_role === role).length] as const);
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Archive screened</h3>
            <StatusBadge tone={report.quarantined_count === 0 ? "ok" : "fallback"}>
              {report.quarantined_count === 0 ? "nothing set aside" : `${report.quarantined_count} set aside`}
            </StatusBadge>
          </div>
          <span className="muted">{report.total_samples} samples read</span>
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat label="Accepted" value={report.accepted_count} />
          </Card>
          <Card>
            <Stat label="Set aside" value={report.quarantined_count} />
          </Card>
          <Card>
            <Stat label="Split (train / dev / holdout)" value={roles.map(([, n]) => n).join(" / ")} hint="no sample appears in two parts" />
          </Card>
        </div>
        {report.flags.length > 0 ? (
          <div className="stack" style={{ gap: 6 }}>
            <span className="eyebrow">Why samples were set aside</span>
            {report.flags.map((f) => (
              <div className="row" key={`${f.sample_id}-${f.metric_name}`}>
                <span className="mono">{f.sample_id}</span>
                <span className="muted">{f.detail}</span>
              </div>
            ))}
          </div>
        ) : null}
        <details>
          <summary className="muted">All samples</summary>
          <table className="table">
            <thead>
              <tr>
                <th>Sample</th>
                <th>Format</th>
                <th>Mesh</th>
                <th>Fields</th>
                <th>Part</th>
              </tr>
            </thead>
            <tbody>
              {report.samples.map((s) => (
                <tr key={s.sample_id}>
                  <td className="mono">{s.sample_id}</td>
                  <td>{s.source_format}</td>
                  <td>
                    {s.node_count} nodes, {s.cell_count} cells
                  </td>
                  <td>{s.field_names.join(", ")}</td>
                  <td>{s.admissible ? s.partition_role.toLowerCase() : "set aside"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <div className="row">
          <span className="eyebrow">Next</span>
          <Link to="/c/surrogate.estimate_archive_breakeven" className="chip">
            Does training on this archive pay off?
          </Link>
        </div>
      </div>
    </Card>
  );
}

/** An outside surrogate qualified by conformal prediction. */
export function PicpView({ result }: { result: PicpResult }) {
  const h = result.picp_holdout;
  const tier = result.epistemic_assurance["2_experimental_validation"];
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>External surrogate</h3>
            <StatusBadge tone={result.qualified ? "ok" : "refused"}>{result.verdict.toLowerCase().replace(/_/g, " ")}</StatusBadge>
            <StatusBadge tone="heldout">{result.granted_claim_level.toLowerCase().replace(/_/g, " ")}</StatusBadge>
          </div>
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat
              label="Holdout coverage"
              value={pct(h.empirical_coverage)}
              hint={`target ${pct(h.nominal_coverage)} · ${h.covered_count} of ${h.total_count} inside the interval`}
            />
          </Card>
          <Card>
            <Stat
              label="Interval half-width"
              value={`${formatNumber(h.mean_half_width)} ${h.unit}`}
              hint={`plain conformal: ${formatNumber(h.baseline_split_cp_half_width)}`}
            />
          </Card>
          <Card>
            <Stat label="Sent back to the solver" value={pct(h.fallback_rate)} hint="predictions too uncertain to serve" />
          </Card>
        </div>
        <div className="stack" style={{ gap: 6 }}>
          <span className="eyebrow">Checks</span>
          {result.checks.map((c) => (
            <div className="row" key={c.check_id}>
              <StatusBadge tone={c.status === "PASS" ? "ok" : "refused"}>{c.status.toLowerCase()}</StatusBadge>
              <span className="muted">{c.detail}</span>
            </div>
          ))}
        </div>
        {result.amortization?.breaks_even === false ? (
          <p className="muted">
            With {pct(result.amortization.fem_fallback_rate ?? 0)} of predictions sent back to the solver, this surrogate
            never pays off: each of those costs a prediction and a full solve.
          </p>
        ) : result.amortization?.break_even_queries != null ? (
          <p className="muted">
            Training and validating this surrogate pays off after about {formatNumber(result.amortization.break_even_queries)}{" "}
            queries
            {result.amortization.fem_fallback_rate != null
              ? `, counting the ${pct(result.amortization.fem_fallback_rate)} sent back to the solver`
              : ""}
            .
          </p>
        ) : null}
        <EpistemicBanner>
          {tierLabel(tier.experimental_validation_tier).label}. {tier.note}
        </EpistemicBanner>
      </div>
    </Card>
  );
}
