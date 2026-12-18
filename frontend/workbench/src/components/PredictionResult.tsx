import type { Envelope, ParametricPrediction } from "../api/types";
import { Card, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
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
  if (p.escalated) return "escalated to a FEM solve";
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
        {fence && p.accepted && p.mode !== "exact" ? (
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
                  hint={q.hint}
                />
              </Card>
            ))}
          </div>
        ) : null}
      </div>
    </Card>
  );
}
