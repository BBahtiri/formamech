import type { ParametricRedTeam, RedTeamLineage, RedTeamVerdict } from "../api/types";
import { Button, EpistemicBanner, ReceiptChip, StatusBadge } from "../kit";
import type { Tone } from "../kit";
import { independenceNote, solverName } from "../lib/referenceSolver";
import { ProbeChart } from "./RedTeamChart";

const percent = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
const value = (x: number) => `${Number(x.toPrecision(4))}`;

const VERDICTS: Record<RedTeamVerdict, { tone: Tone; label: string; headline: string }> = {
  COUNTEREXAMPLES_FOUND: {
    tone: "refused",
    label: "counterexamples found",
    headline: "Exact FEM showed the surrogate wrong inside its envelope",
  },
  NONE_FOUND: {
    tone: "unverified",
    label: "none found",
    headline: "The search did not break it this time (that is not a proof)",
  },
  INCOMPLETE: {
    tone: "unverified",
    label: "incomplete",
    headline: "Not every budgeted FEM solve could be compared, so this search proves nothing either way",
  },
};

/**
 * For a retrained surrogate: whether retraining fixed the base bundle's
 * counterexamples, and whether it started answering designs the base refused.
 */
export function LineageNote({ l }: { l: RedTeamLineage }) {
  const checked = l.base_counterexamples_rechecked;
  const fixed = checked.filter((c) => c.status === "WITHIN_TOLERANCE").length;
  const still = checked.filter((c) => c.status === "COUNTEREXAMPLE").length;
  const widened = l.base_ood_threshold != null && l.ood_threshold > l.base_ood_threshold;
  return (
    <div className="stack" style={{ gap: 4 }} data-testid="red-team-lineage">
      <span className="muted">
        Retrained from surrogate <span className="mono">{l.base_bundle_hash.slice(0, 12)}</span>.
        {checked.length
          ? ` Its ${checked.length} counterexample${checked.length === 1 ? " was" : "s were"} checked again first: ${fixed} now within tolerance, ${still} still wrong.`
          : ""}
        {l.base_counterexamples_not_answered.length
          ? ` ${l.base_counterexamples_not_answered.length} could not be checked (refused or unbuildable now).`
          : ""}
      </span>
      {widened ? (
        <span className="muted">
          Retraining widened the out-of-distribution limit from{" "}
          <span className="mono">{l.base_ood_threshold?.toFixed(2)}</span> to{" "}
          <span className="mono">{l.ood_threshold.toFixed(2)}</span>, so {l.newly_answered_screened ?? 0} screened design
          {l.newly_answered_screened === 1 ? "" : "s"} the old surrogate refused {l.newly_answered_screened === 1 ? "is" : "are"}{" "}
          answered now. {l.newly_answered_probed} {l.newly_answered_probed === 1 ? "was" : "were"} checked with FEM and{" "}
          {l.newly_answered_wrong} {l.newly_answered_wrong === 1 ? "is" : "are"} wrong.
        </span>
      ) : null}
      {l.note ? <span className="muted">{l.note}.</span> : null}
    </div>
  );
}

/** What one red-team search found: verdict, probes, counterexamples, fences and scope. */
export function Result({
  d,
  onInspect,
}: {
  d: ParametricRedTeam;
  onInspect?: (parameters: Record<string, number>) => void;
}) {
  const v = VERDICTS[d.verdict];
  const s = d.summary;
  const tol = d.config.tolerances;
  const unit = (name: string) => d.envelope.find((e) => e.name === name)?.unit ?? "";
  const budget = s.fem_budget ?? d.config.fem_budget;
  const carried = s.carried_counterexamples ?? 0;
  const earlier = s.carried_probes ?? 0;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row">
        <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
        <span>{v.headline}.</span>
      </div>
      <span className="muted">
        {s.probes_solved} of {budget} budgeted exact FEM solve{budget === 1 ? "" : "s"} compared after screening{" "}
        {d.screen.screened} designs with the surrogate alone.
        {carried ? ` ${carried} counterexample${carried === 1 ? "" : "s"} kept from an earlier search of this surrogate.` : ""}
        {earlier ? ` ${earlier} earlier probe${earlier === 1 ? " was" : "s were"} kept and not solved again.` : ""} Worst error found: {percent(s.worst_field_error)} on the displacement field and{" "}
        {percent(s.worst_peak_stress_error)} on the peak stress at the Gauss points (tolerance {percent(tol.displacement_field_rel_l2)} and{" "}
        {percent(tol.peak_von_mises_rel)}).
        {s.qualification_mean_field_error != null
          ? ` Qualification measured a mean of ${percent(s.qualification_mean_field_error)} on ${s.qualification_holdout_count} random designs.`
          : ""}
      </span>
      {s.stopped_at_time_limit ? (
        <span className="muted" data-testid="red-team-time-limit">
          Stopped before the per-call time limit
          {s.seconds_per_solve != null ? (
            <>
              {" "}
              (about <span className="mono">{s.seconds_per_solve.toFixed(0)} s</span> per exact solve)
            </>
          ) : null}
          ; only the solves that ran were charged. Run the search again to continue where it stopped.
        </span>
      ) : null}
      {s.lineage ? <LineageNote l={s.lineage} /> : null}
      <ProbeChart probes={d.probes} />
      {d.counterexamples.length ? (
        <table className="table" aria-label="Counterexamples">
          <thead>
            <tr>
              <th>Counterexample</th>
              <th>Design</th>
              <th>Field error</th>
              <th title="Peak von Mises stress at the Gauss points, the value the prediction card lists first">
                Peak stress error (Gauss points)
              </th>
              <th>Receipt</th>
              {onInspect ? <th /> : null}
            </tr>
          </thead>
          <tbody>
            {d.counterexamples.map((c) => (
              <tr key={c.id}>
                <td className="mono">{c.id}</td>
                <td className="mono" style={{ fontSize: 12 }}>
                  {Object.entries(c.parameters)
                    .map(([k, x]) => `${k} ${value(x)} ${unit(k)}`.trimEnd())
                    .join(" · ")}
                </td>
                <td className="mono">{percent(c.errors.displacement_field_rel_l2)}</td>
                <td className="mono">{percent(c.errors.peak_von_mises_rel)}</td>
                <td>
                  <ReceiptChip sha={c.sha256} />
                </td>
                {onInspect ? (
                  <td>
                    <Button variant="tertiary" onClick={() => onInspect(c.parameters)} aria-label={`Show ${c.id} in the explorer`}>
                      Show
                    </Button>
                  </td>
                ) : null}
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {d.fences.length ? (
        <span className="muted">
          {d.fences.length} fenced region{d.fences.length === 1 ? "" : "s"} (±{Math.round(d.config.fence_half_width * 100)}% of each
          range around a counterexample). Predictions there read not verified, here, in agent calls and in an exported FMU.
        </span>
      ) : null}
      {d.findings.length ? (
        <ul className="muted" style={{ margin: 0, paddingLeft: 18 }}>
          {d.findings.map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
      ) : null}
      <span className="muted" data-testid="red-team-solver">
        {d.reference_solver
          ? `Reference solves by ${solverName(d.reference_solver)}. ${independenceNote(d.reference_solver)}`
          : "Reference solves by the built-in FEM."}
      </span>
      <EpistemicBanner>
        A counterexample is a measured disagreement with the FEM model on the surrogate&apos;s own mesh. Finding none in a few
        solves is not evidence that none exists and raises no claim. Fences are declared neighbourhoods, not proven failure
        regions. Not experimental validation.
      </EpistemicBanner>
    </div>
  );
}
