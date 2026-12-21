import type { Envelope, ParametricPrediction } from "../api/types";
import { Bar, Card, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
import { formatNumber } from "../lib/run";
import { solverName } from "../lib/referenceSolver";
import { ReceiptVerify } from "./ReceiptVerify";

/**
 * How much to trust the number. The mode the user asked for decides the tone
 * (serving_path is an engine detail such as "operator+dwr_3d"), a refusal or an
 * escalation overrides it.
 */
export function servingTone(p: Pick<ParametricPrediction, "mode" | "accepted" | "escalated" | "serving_path">): Tone {
  if (!p.accepted || p.serving_path === "refused") return "refused";
  // The FEM fallback ran but did not converge: the number is the surrogate's, unchecked.
  if (p.escalated && p.serving_path === "solve_failed") return "unverified";
  if (p.escalated) return "fallback";
  switch (p.mode) {
    case "exact":
      return "ok";
    case "certified":
      return "certified";
    case "fast":
      return "unverified";
    default:
      return "neutral";
  }
}

export function servingLabel(p: Pick<ParametricPrediction, "mode" | "accepted" | "escalated" | "serving_path">): string {
  if (!p.accepted || p.serving_path === "refused") return "refused, outside the training range";
  if (p.escalated && p.serving_path === "solve_failed") return "FEM fallback did not converge, not verified";
  if (p.escalated) return "fell back to a FEM solve";
  switch (p.mode) {
    case "exact":
      return "exact FEM solve";
    case "certified":
      return "surrogate checked against FEM";
    default:
      return "surrogate only, not verified";
  }
}

/**
 * The peak stress comes in two definitions that differ by a few percent: at the
 * Gauss points (what the elements compute, and what qualification and the red
 * team compare with FEM) and at the nodes (what the contour plot shows). Both are
 * named, so the number here can be matched with the one in a red-team report.
 */
const QOIS: { key: keyof ParametricPrediction; label: string; unit: string; percent?: boolean; hint?: string }[] = [
  {
    key: "quadrature_peak_von_mises_mpa",
    label: "Peak von Mises, Gauss points",
    unit: "MPa",
    hint: "compared with FEM by qualification and the red team",
  },
  { key: "peak_von_mises_mpa", label: "Peak von Mises, nodes", unit: "MPa", hint: "as in the contour plot" },
  { key: "max_displacement_mm", label: "Max displacement", unit: "mm" },
  { key: "compliance_n_mm", label: "Compliance", unit: "N·mm" },
  { key: "volume_mm3", label: "Volume", unit: "mm³" },
  { key: "min_det_f", label: "Min det F", unit: "" },
  { key: "displacement_rel_l2_error", label: "Surrogate error vs FEM", unit: "%", percent: true },
];

const CHECK_LABELS: Record<string, string> = {
  displacement_field_rel_l2: "Displacement field",
  compliance: "Compliance",
  total_strain_energy: "Strain energy",
  smoothed_peak_von_mises_3d: "Peak von Mises (smoothed)",
};

const TOLERANCE_SOURCE: Record<string, string> = {
  argument: "set for this prediction",
  red_team: "the tightest tolerance of this surrogate's red team",
  default: "the default that qualification and the red team also use",
};

const pct = (v: number) => `${formatNumber(v * 100)} %`;

/**
 * What a checked answer checked: each of its linearised error estimates against the tolerance, and what happened
 * when one was too large. Shown for certified predictions only, so the badge above can be read for what it is.
 */
export function ErrorCheck({ p }: { p: ParametricPrediction }) {
  const dwr = p.dwr_3d;
  if (p.mode !== "certified" || !dwr) return null;
  const tol = p.error_tolerance ?? dwr.escalation_tolerance;
  const rows: { key: string; value: number | null }[] = [
    { key: "displacement_field_rel_l2", value: dwr.one_step_disp_rel_l2 },
    ...dwr.estimates.map((e) => ({ key: e.qoi_name, value: e.relative_dwr_estimate })),
  ];
  const failed = p.escalated && p.serving_path === "solve_failed";
  let outcome: string;
  if (failed) {
    outcome =
      "FEM was asked to solve this design but did not converge, so the numbers above are the surrogate's, unchecked. Try Exact, or a finer load stepping.";
  } else if (p.escalated) {
    outcome = "The surrogate answer was not served: FEM solved this design, and the numbers above are FEM's.";
  } else if (p.escalation_reason) {
    outcome = "The fallback to FEM was switched off for this prediction, so the surrogate answer is shown unchecked.";
  } else {
    outcome = "Every estimate is within the tolerance, so the surrogate answer stands.";
  }
  return (
    <div className="stack" style={{ gap: 6 }} data-testid="error-check">
      <h4 style={{ margin: 0 }}>Error check</h4>
      {p.escalation_reason ? (
        <div className={`banner${failed ? " banner-danger" : ""}`} role="note">
          <span className="eyebrow">Why FEM</span>
          <span>{p.escalation_reason}</span>
        </div>
      ) : null}
      {tol != null
        ? rows.map((r) => (
            <Bar
              key={r.key}
              label={CHECK_LABELS[r.key] ?? r.key}
              value={r.value ?? 0}
              max={2 * tol}
              tone={r.value == null ? "bad" : r.value <= tol ? "ok" : "bad"}
              display={r.value == null ? "no estimate" : pct(r.value)}
              marker={{ at: tol, label: `tolerance ${pct(tol)}` }}
            />
          ))
        : null}
      <span className="muted">
        {outcome}
        {tol != null ? (
          <>
            {" "}
            The tick is the {pct(tol)} tolerance
            {p.error_tolerance_source ? `, ${TOLERANCE_SOURCE[p.error_tolerance_source] ?? p.error_tolerance_source}` : ""}.
          </>
        ) : null}{" "}
        The estimates are linearised at the surrogate's field, so they are estimates of its error, not bounds.
      </span>
    </div>
  );
}

const BAND_QOIS: { key: string; label: string }[] = [
  { key: "quadrature_peak_von_mises_mpa", label: "Peak von Mises, Gauss points" },
  { key: "peak_von_mises_mpa", label: "Peak von Mises, nodes" },
  { key: "max_displacement_mm", label: "Max displacement" },
  { key: "compliance_n_mm", label: "Compliance" },
];

const FIELD_LABELS: Record<string, string> = {
  von_mises_mpa: "Whole von Mises field",
  displacement_mm: "Whole displacement field",
};

/**
 * How far the surrogate's answer may be from FEM, from the bands calibrated on fresh FEM solves of this
 * surrogate. A refused or FEM-solved answer carries none; a surrogate answer without bands says how to get them.
 */
export function ErrorBands({ p }: { p: ParametricPrediction }) {
  const eb = p.error_bands;
  if (!eb || !p.accepted) return null;
  if (!eb.available) {
    if (p.mode === "exact" || p.escalated) return null;
    return (
      <span className="muted" data-testid="error-bands-missing">
        No error bands for this answer ({eb.reason}). Calibrate them under Error bands on the Surrogate page to see how far a
        fast answer may be from FEM.
      </span>
    );
  }
  const cov = `${formatNumber(eb.nominal_coverage * 100)} %`;
  const quantities = BAND_QOIS.flatMap((q) => {
    const band = eb.quantities[q.key];
    return band ? [{ ...q, band }] : [];
  });
  return (
    <div className="stack" style={{ gap: 6 }} data-testid="error-bands">
      <h4 style={{ margin: 0 }}>Error bands ({cov})</h4>
      {Object.entries(eb.fields).map(([name, f]) => (
        <span key={name}>
          {FIELD_LABELS[name] ?? name}: every node within{" "}
          <span className="mono">
            ±{formatNumber(f.half_width)} {f.unit}
          </span>{" "}
          of this answer <span className="muted">({formatNumber(f.fraction_of_peak * 100)} % of its peak)</span>.
        </span>
      ))}
      {quantities.length > 0 ? (
        <table className="table" aria-label="Error bands by quantity">
          <thead>
            <tr>
              <th scope="col">Quantity</th>
              <th scope="col">Surrogate</th>
              <th scope="col">Band</th>
              <th scope="col">Conservative upper</th>
            </tr>
          </thead>
          <tbody>
            {quantities.map((q) => {
              const b = q.band;
              return (
                <tr key={q.key}>
                  <td>
                    {q.label} ({b.unit})
                  </td>
                  <td className="mono">{formatNumber(b.predicted)}</td>
                  <td className="mono">
                    {formatNumber(b.lower)} to {formatNumber(b.upper)}
                  </td>
                  <td className="mono">{formatNumber(b.conservative_upper)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : null}
      <span className="muted">
        Calibrated on {eb.design_count} designs solved with{" "}
        {eb.reference_solver ? solverName(eb.reference_solver) : "the built-in FEM"}: about {cov} of answers on designs drawn
        inside the trained range fall inside these bands. This is numerical agreement with FEM, not experimental validation.
      </span>
    </div>
  );
}

/** Distance to the training distribution as a bar against its acceptance threshold. */
export function OodGauge({ distance, threshold }: { distance: number; threshold: number }) {
  const max = Math.max(distance, threshold) * 1.25 || 1;
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div
        role="img"
        aria-label={`Distance ${distance.toFixed(2)} against limit ${threshold.toFixed(2)}`}
        style={{ position: "relative", height: 8, borderRadius: 4, background: "var(--surface-2)" }}
      >
        <div
          style={{
            width: `${(Math.min(distance, max) / max) * 100}%`,
            height: "100%",
            borderRadius: 4,
            background: distance <= threshold ? "var(--success)" : "var(--danger)",
          }}
        />
        <div
          style={{ position: "absolute", top: -3, bottom: -3, left: `${(threshold / max) * 100}%`, width: 2, background: "var(--ink)" }}
        />
      </div>
      <span className="muted mono" style={{ fontSize: 12 }}>
        distance {distance.toFixed(2)} · limit {threshold.toFixed(2)}
      </span>
    </div>
  );
}

export function PredictionResult({ env, claim }: { env: Envelope; claim?: string }) {
  if (!env.ok || !env.result || env.dry_run) return null;
  const p = env.result as unknown as ParametricPrediction;
  if (!p.serving_path) return null;
  const tone = servingTone(p);
  // A red-team fence lowers whatever the bundle earned, for this design only, and a
  // refused prediction has no answer to carry a claim at all.
  const fence = p.red_team_fence ?? null;
  const shownClaim = !p.accepted || fence ? "NOT_VERIFIED" : (claim ?? p.earned_claim_level ?? p.claim_level);
  const shown = QOIS.filter((q) => typeof p[q.key] === "number");
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <StatusBadge tone={tone}>{servingLabel(p)}</StatusBadge>
            <span
              className="muted"
              title={
                !p.accepted
                  ? "A refused prediction carries no claim"
                  : fence
                    ? "Inside a red-team fence"
                    : claim
                      ? "From this surrogate's qualification report"
                      : undefined
              }
            >
              claim: {shownClaim.toLowerCase().replace(/_/g, " ")}
            </span>
            <span className="muted mono">{p.serving_path}</span>
            <ReceiptChip sha={p.trust_receipt_sha256} />
          </div>
          <span className="muted mono">{p.wall_time_s.toFixed(2)} s</span>
        </div>
        {!p.accepted ? (
          <div className="stack">
            <p>{p.reason}</p>
            <p className="muted">
              These parameters are further from the training designs than the surrogate can vouch for, and the
              check applies in every mode. Move the sliders closer to the training designs, or train on more
              designs.
            </p>
          </div>
        ) : null}
        {fence && p.accepted && p.mode !== "exact" && !p.escalated ? (
          <div className="banner" role="note" data-testid="red-team-fence">
            <span className="eyebrow">Red team</span>
            <span>
              This design is inside the fence of counterexample <span className="mono">{fence.counterexample_id}</span>, where exact
              FEM showed the surrogate wrong by {fence.score.toFixed(1)}× the tolerance. Treat this number as not verified and use
              Exact for this design.
            </span>
          </div>
        ) : null}
        {p.reference_solver ? (
          <span className="muted" data-testid="prediction-solver">
            The FEM solve was run by {solverName(p.reference_solver)}.
          </span>
        ) : null}
        {p.trust_receipt ? (
          <ReceiptVerify receipt={p.trust_receipt} fileName={`trust-receipt-${(p.trust_receipt_sha256 ?? "unsigned").slice(0, 12)}.json`} />
        ) : null}
        {p.ood_report ? <OodGauge distance={p.ood_report.mahalanobis_distance} threshold={p.ood_report.threshold} /> : null}
        {shown.length > 0 ? (
          <div className="grid grid-3">
            {shown.map((q) => (
              <Card key={q.key}>
                <Stat
                  label={`${q.label}${q.unit ? ` (${q.unit})` : ""}`}
                  value={q.percent ? formatNumber((p[q.key] as number) * 100) : formatNumber(p[q.key] as number)}
                  hint={
                    q.key === "displacement_rel_l2_error" && p.mode === "certified" && !p.escalated
                      ? "estimated from one linearised FEM step"
                      : q.hint
                  }
                />
              </Card>
            ))}
          </div>
        ) : null}
        {p.accepted ? <ErrorCheck p={p} /> : null}
        <ErrorBands p={p} />
      </div>
    </Card>
  );
}
