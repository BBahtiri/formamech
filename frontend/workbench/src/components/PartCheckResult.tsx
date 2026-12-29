import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { FaceSensitivityRow, PartCheckDoc, PartCheckScenario, PartVerdict } from "../api/types";
import { Bar, Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
import { designLinks } from "../lib/designLinks";
import { traceHref } from "../lib/lineage";
import { cyclesText, forCycles, untilCrackText } from "../lib/loadCycles";
import { capabilityHref } from "../lib/labels";
import { formatNumber } from "../lib/run";
import { CredibilityTable } from "./CredibilityTable";
import { PartFields } from "./PartFields";
import { PeakStress, SharpCorners } from "./PeakStress";
import { downloadJson } from "./ReceiptVerify";

export const VERDICT_LABEL: Record<PartVerdict, string> = {
  PASS: "passes",
  NEAR_MISS: "near miss",
  UNPROVEN: "unproven",
  FAIL: "fails",
  REFUSED: "refused",
};

/** The trust tone of a verdict: certified only when the Tier 1.25 certificate also held. */
export function verdictTone(verdict: PartVerdict, tier: string): Tone {
  if (verdict === "PASS") return tier === "HYPERCIRCLE_CERTIFIED" ? "certified" : "ok";
  if (verdict === "NEAR_MISS") return "fallback";
  if (verdict === "UNPROVEN") return "unverified";
  return "refused";
}

const SCENARIO_LABEL: Record<PartCheckScenario["name"], string> = {
  nominal: "Your load",
  overload: "Load turned up",
  direction_shift: "Load direction turned",
};

export function scenarioLabel(s: PartCheckScenario): string {
  if (s.name === "overload") return `Load +${formatNumber((s.load_factor - 1) * 100)}%`;
  if (s.name === "direction_shift") return `Load direction turned ${formatNumber(s.shift_deg)}°`;
  return SCENARIO_LABEL[s.name];
}

/**
 * The Tier 1.25 row. The interval is a bound only when the stress behind its upper
 * side is in equilibrium with the loads; otherwise it is an estimate, and the row says
 * why instead of "not reached", which would suggest a finer mesh helps.
 */
function EnergyCertificateRow({ tier }: { tier: NonNullable<PartCheckDoc["tier1_25"]> }) {
  const unbalanced = !tier.passed_tolerance && tier.static_admissibility?.admissible === false;
  const balanced = tier.dual_stress?.method === "equilibrated";
  const why = tier.dual_stress?.note ?? null;
  const width =
    tier.bound.relative_half_width !== null ? (
      <span className="muted mono">±{formatNumber(tier.bound.relative_half_width * 100)}%</span>
    ) : null;
  if (tier.passed_tolerance) {
    return (
      <li className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <StatusBadge tone="certified">certified</StatusBadge>
        <span>Prager–Synge bound on the energy</span>
        {width}
        {balanced ? <span className="muted">from a stress in exact balance with the loads</span> : null}
      </li>
    );
  }
  if (unbalanced) {
    return (
      <li className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <StatusBadge tone="unverified">estimate</StatusBadge>
        <span>Energy interval, not a bound</span>
        {width}
        <span className="muted">
          {why ? `A stress in exact balance with the loads could not be built: ${why}. ` : null}
          The recovered stress is not in equilibrium with the loads, so the interval is not proven. A finer mesh
          does not change this.
        </span>
      </li>
    );
  }
  return (
    <li className="row" style={{ gap: 8 }}>
      <StatusBadge tone="fallback">not reached</StatusBadge>
      <span>Prager–Synge bound on the energy</span>
      {width}
    </li>
  );
}

const TIER0_LABEL: Record<string, string> = {
  mesh_health: "Mesh is healthy",
  incompressibility_locking: "No locking risk",
  converged: "Solver converged",
  positive_jacobian: "No element inverted",
  clamp_compliance: "Clamped faces did not move",
};

/** Whether a Tier 0 check passed; mesh health reports `passed`, the others `ok`. */
const tierOk = (c: { ok?: boolean; passed?: boolean }): boolean => (c.ok ?? c.passed) === true;

function PassportVerify({ path }: { path: string }) {
  const qc = useQueryClient();
  const [state, setState] = useState<{ verified: boolean; errors: string[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke("governance.verify_credibility_passport", { target_path: path }, false);
      if (!env.ok || !env.result) setError(env.error_message ?? "The passport could not be checked.");
      else setState(env.result as unknown as { verified: boolean; errors: string[] });
      void qc.invalidateQueries({ queryKey: ["ledger"] });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <span className="row">
      <Button variant="tertiary" disabled={busy} onClick={() => void run()}>
        Verify passport
      </Button>
      {state ? (
        <StatusBadge tone={state.verified ? "ok" : "refused"}>
          {state.verified ? "passport verified" : "passport does not match"}
        </StatusBadge>
      ) : null}
      {error ? <span className="muted">{error}</span> : null}
    </span>
  );
}

function Sensitivities({ doc }: { doc: PartCheckDoc }) {
  const s = doc.sensitivities;
  if (!s) return null;
  if ("skipped" in s) {
    return <p className="muted">Face sensitivities were skipped: {s.skipped}.</p>;
  }
  const rows: FaceSensitivityRow[] = s.face_sensitivities;
  return (
    <div className="stack" style={{ gap: 6 }}>
      <h4 style={{ margin: 0 }}>What to change first</h4>
      <p className="muted">
        Free faces nearest the stress peak, ranked by how much moving each one changes it. Each row is one extra exact
        solve.
      </p>
      <table className="table" aria-label="Face sensitivities">
        <thead>
          <tr>
            <th>#</th>
            <th>Face</th>
            <th>Edit</th>
            <th>Peak stress per mm</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.face_tag}>
              <td>{r.priority_rank}</td>
              <td className="mono">{r.face_tag}</td>
              <td>{r.recommended_action}</td>
              <td className="mono">{formatNumber(r.d_peak_vm_mpa_per_mm)} MPa</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Strength beyond what the brief asks for from which on a lighter part is worth a look. */
const TO_SPARE = 1.3;

/** The step that changes the part when the check says it is too weak, or far stronger than it has to be. */
function ChangeThePart({ doc }: { doc: PartCheckDoc }) {
  const { safety_factor_target: target, held_out_margin: margin } = doc.requirement;
  const reached = doc.scenarios.flatMap((s) =>
    s.safety_factor === null ? [] : [s.safety_factor / (target * (s.name === "nominal" ? 1 : margin))],
  );
  if (reached.length === 0 || !doc.workspace_dir) return null;
  const least = Math.min(...reached);
  const weak = least < 1 && (doc.verdict === "FAIL" || doc.verdict === "NEAR_MISS");
  if (!weak && !(doc.verdict === "PASS" && least >= TO_SPARE)) return null;
  const links = designLinks(weak ? ["design.reshape_part_3d"] : ["design.lighten_part_3d", "design.reshape_part_3d"], doc.workspace_dir);
  return (
    <div role="note" aria-label="Change the part">
      {weak
        ? `It carries ${Math.round(100 * least)}% of what your brief asks for. Its faces can move until it is strong enough: `
        : `It is ${Math.round(100 * (least - 1))}% stronger than your brief asks for. A lighter version may do: `}
      {links.map((l, k) => (
        <span key={l.to}>
          {k > 0 ? " or " : ""}
          <Link to={l.to}>{l.label}</Link>
        </span>
      ))}
    </div>
  );
}

/** The verdict of a part check with the numbers behind it, the checks that ran, and what to do next. */
export function PartCheckResult({ doc, onCheckAgain }: { doc: PartCheckDoc; onCheckAgain?: () => void }) {
  const tone = verdictTone(doc.verdict, doc.claim.verification_tier);
  const req = doc.requirement;
  const nominal = doc.scenarios.find((s) => s.name === "nominal");
  const allowed = req.limit_mpa ?? req.allowable_von_mises_mpa;
  const limit = allowed / req.safety_factor_target;
  const stresses = doc.scenarios.map((s) => s.stress_for_sf_mpa ?? 0);
  const max = Math.max(allowed, ...stresses) * 1.1;
  const untilCrack = nominal ? untilCrackText(nominal) : null;
  // The count of a hole that a pin rubs is a lower bound, and must not read as the life to expect.
  const rubbed = nominal?.pin_hole?.sets_the_count ? nominal.pin_hole : null;
  const tier0 = Object.entries(doc.tier0);
  const taught = doc.scenarios.filter((s) => s.start && s.start.from !== "undeformed_part").length;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <StatusBadge tone={tone}>{VERDICT_LABEL[doc.verdict]}</StatusBadge>
            <span className="muted">{doc.claim.verification_tier.toLowerCase().replace(/_/g, " ")}</span>
            <ReceiptChip sha={doc.receipt_sha256} />
          </div>
          <span className="muted mono">{doc.fem_solves_executed} exact solves</span>
        </div>

        <ul className="stack" style={{ gap: 4, margin: 0, paddingLeft: 18 }} aria-label="Why">
          {doc.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
        {doc.warnings.map((w) => (
          <div key={w} className="banner" role="note">
            {w}
          </div>
        ))}

        {nominal ? (
          <div className={untilCrack === null ? "grid grid-3" : "grid grid-4"}>
            <Card>
              <Stat
                label="Safety factor (target)"
                value={nominal.safety_factor !== null ? formatNumber(nominal.safety_factor) : "none"}
                hint={`target ${formatNumber(req.safety_factor_target)}`}
              />
            </Card>
            <Card>
              <Stat
                label="Peak von Mises (MPa)"
                value={nominal.stress_for_sf_mpa !== null ? formatNumber(nominal.stress_for_sf_mpa) : "none"}
                hint={`allowable ${formatNumber(allowed)}${forCycles(req.load_cycles)}`}
              />
            </Card>
            {untilCrack !== null ? (
              <Card>
                <Stat
                  label={rubbed ? "Load cycles, at least" : "Load cycles until a crack starts"}
                  value={untilCrack}
                  hint={req.load_cycles ? `${cyclesText(req.load_cycles.planned_cycles, 4)} planned` : undefined}
                />
              </Card>
            ) : null}
            <Card>
              <Stat label="Mass (g)" value={formatNumber(doc.part.mass_g)} hint={`${formatNumber(doc.part.volume_mm3)} mm³`} />
            </Card>
          </div>
        ) : null}

        {rubbed ? (
          <p className="muted" style={{ margin: 0 }}>
            A lower bound for the hole that the pin rubs (<span className="mono">{rubbed.face_tag}</span>), not the life to
            expect: on test lugs of aluminium it came out 8 to 14 times short.
          </p>
        ) : untilCrack !== null ? (
          <p className="muted" style={{ margin: 0 }}>
            A part often lasts longer than that, while the crack grows.{" "}
            <Link to={capabilityHref("multiphysics.solve_fatigue_life_3d")}>Follow the crack until the part breaks</Link>
          </p>
        ) : null}

        <ChangeThePart doc={doc} />

        {doc.scenarios.length > 0 ? (
          <div className="stack" style={{ gap: 6 }}>
            <h4 style={{ margin: 0 }}>Stress under each load</h4>
            {doc.scenarios.map((s) => {
              const stress = s.stress_for_sf_mpa;
              const sf = s.safety_factor;
              const barTone = stress === null || !s.converged ? "bad" : stress <= limit ? "ok" : stress <= allowed ? "warn" : "bad";
              return (
                <Bar
                  key={s.name}
                  label={scenarioLabel(s)}
                  value={stress ?? 0}
                  max={max}
                  tone={barTone}
                  display={stress === null ? "no solution" : `${formatNumber(stress)} MPa · SF ${sf !== null ? formatNumber(sf) : "none"}`}
                  marker={{ at: limit, label: `limit for the target, ${formatNumber(limit)} MPa` }}
                />
              );
            })}
            <span className="muted">
              The tick is the stress at which the safety factor equals the target. The turned loads are held out: the
              part was not adjusted to them.
            </span>
            {taught > 0 ? (
              <span className="muted">
                {taught} of {doc.scenarios.length} loads were solved from what the solver was taught about this part, to
                the same tolerance as without it.
              </span>
            ) : null}
          </div>
        ) : null}

        <PeakStress doc={doc.peak_stress} limit={limit} />
        <SharpCorners
          corners={doc.sharp_corners}
          assumed={req.corner_radius_mm}
          workspace={doc.workspace_dir}
          onCheckAgain={onCheckAgain}
        />

        <div className="stack" style={{ gap: 6 }}>
          <h4 style={{ margin: 0 }}>Checks that ran</h4>
          <ul className="stack" style={{ gap: 2, margin: 0, padding: 0, listStyle: "none" }} aria-label="Tier 0 checks">
            {tier0.map(([key, c]) => (
              <li key={key} className="row" style={{ gap: 8 }}>
                <StatusBadge tone={tierOk(c) ? "ok" : "refused"}>{tierOk(c) ? "ok" : "failed"}</StatusBadge>
                <span>{TIER0_LABEL[key] ?? key}</span>
                {c.reason && !tierOk(c) ? <span className="muted">{c.reason}</span> : null}
              </li>
            ))}
            {doc.tier1_25 ? <EnergyCertificateRow tier={doc.tier1_25} /> : null}
          </ul>
        </div>

        {doc.hotspot ? (
          <p>
            The stress peaks on face <span className="mono">{doc.hotspot.face_tag}</span>
            {doc.hotspot.on_clamped_face ? ", which is clamped" : doc.hotspot.on_loaded_face ? ", which is loaded" : ""}.
          </p>
        ) : null}
        <Sensitivities doc={doc} />
        {doc.workspace_dir !== undefined && doc.fields_npz !== undefined ? (
        <PartFields workspace={doc.workspace_dir} file={doc.fields_npz} />
      ) : null}

        <CredibilityTable check={doc} />

        <div className="row">
          {doc.passport_path ? <PassportVerify path={doc.passport_path} /> : null}
          <Button variant="tertiary" onClick={() => downloadJson(`part-check-${doc.receipt_sha256.slice(0, 12)}.json`, doc)}>
            Download report
          </Button>
          {doc.report_path ? <Link to={traceHref(doc.report_path)}>See what it was made from</Link> : null}
        </div>
        <EpistemicBanner>{doc.claim.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
