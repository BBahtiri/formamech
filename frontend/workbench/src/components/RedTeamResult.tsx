import type { ParametricRedTeam, RedTeamVerdict } from "../api/types";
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
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row">
        <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
        <span>{v.headline}.</span>
      </div>
      <span className="muted">
        {s.probes_solved} of {budget} budgeted exact FEM solve{budget === 1 ? "" : "s"} compared after screening{" "}
        {d.screen.screened} designs with the surrogate alone.
        {carried ? ` ${carried} counterexample${carried === 1 ? "" : "s"} kept from an earlier search of this surrogate.` : ""} Worst error found: {percent(s.worst_field_error)} on the displacement field and{" "}
        {percent(s.worst_peak_stress_error)} on peak stress (tolerance {percent(tol.displacement_field_rel_l2)} and{" "}
        {percent(tol.peak_von_mises_rel)}).
        {s.qualification_mean_field_error != null
          ? ` Qualification measured a mean of ${percent(s.qualification_mean_field_error)} on ${s.qualification_holdout_count} random designs.`
          : ""}
      </span>
      <ProbeChart probes={d.probes} />
      {d.counterexamples.length ? (
        <table className="table" aria-label="Counterexamples">
          <thead>
            <tr>
              <th>Counterexample</th>
              <th>Design</th>
              <th>Field error</th>
              <th>Peak stress error</th>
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
