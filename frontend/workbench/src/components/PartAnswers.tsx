import type { Envelope } from "../api/types";
import { Card, EpistemicBanner, Stat, StatusBadge, type Tone } from "../kit";
import {
  CALIBRATE_PART,
  PREDICT_PART,
  percent,
  totalForce,
  type AnsweredLoad,
  type AnsweredLoads,
  type CalibrationDoc,
  type Estimate,
} from "../lib/partLoads";
import { formatNumber } from "../lib/run";
import { MultiLineChart, type Series } from "./MultiLineChart";
import { PartFields } from "./PartFields";
import { duration } from "./TaughtSolver";

export const BY: Record<AnsweredLoad["answered_by"], { label: string; tone: Tone }> = {
  model: { label: "within the error band", tone: "certified" },
  solver: { label: "solved with FEM", tone: "ok" },
  nobody: { label: "not answered", tone: "refused" },
};

export const width = (e: Estimate) => Math.max(e.upper - e.value, e.value - e.lower);

/** `0.349 ± 0.0045 MPa` */
export function Value({ of, unit = of.unit }: { of: Estimate; unit?: string | undefined }) {
  const off = width(of);
  return (
    <span className="mono">
      {formatNumber(of.value)}
      {off > 0 ? ` ± ${Number(off.toPrecision(2))}` : ""}
      {unit ? ` ${unit}` : ""}
    </span>
  );
}

export const Warnings = ({ of }: { of: string[] }) => (
  <>
    {of.map((w) => (
      <div key={w} className="banner" role="note">
        {w}
      </div>
    ))}
  </>
);

/** How good quick answers about the part are: the bands, and the test loads they come from. */
export function CalibrationResult({ result }: { result: unknown }) {
  const r = result as Partial<CalibrationDoc> | null;
  if (!r?.bands || !r.report) return null;
  const { bands, report } = r;
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <StatusBadge tone="certified">quick answers ready</StatusBadge>
          <span className="muted">
            {report.closer_solves + report.test_solves} solves on your part&apos;s own mesh, {duration(report.seconds)}
          </span>
        </div>
        <p>{r.meaning}</p>
        <Warnings of={r.warnings ?? []} />
        <div className="grid grid-3">
          <Stat label="Peak von Mises, nodes" value={`± ${percent(bands.quantities.peak_von_mises_mpa ?? 0)}`} />
          <Stat
            label="Peak von Mises, Gauss points"
            value={`± ${percent(bands.quantities.quadrature_peak_von_mises_mpa ?? 0)}`}
          />
          <Stat label="Max displacement" value={`± ${percent(bands.quantities.max_displacement_mm ?? 0)}`} />
        </div>
        <details>
          <summary>{report.gaps.length} loads it was tested on</summary>
          <table className="table" aria-label="Test loads of the error bands">
            <thead>
              <tr>
                <th>Load</th>
                <th>Peak stress was off by</th>
                <th>Gauss point peak</th>
                <th>Max displacement</th>
              </tr>
            </thead>
            <tbody>
              {report.gaps.map((g, i) => (
                <tr key={i}>
                  <td className="mono">{i + 1}</td>
                  <td className="mono">{percent(g.peak_von_mises_mpa)}</td>
                  <td className="mono">{percent(g.quadrature_peak_von_mises_mpa)}</td>
                  <td className="mono">{percent(g.max_displacement_mm)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <Limits of={r.limits ?? []} />
      </div>
    </Card>
  );
}

export const Limits = ({ of }: { of: string[] }) =>
  of.length ? (
    <EpistemicBanner>
      <ul style={{ margin: 0, paddingLeft: 18 }}>
        {of.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
    </EpistemicBanner>
  ) : null;

/** Safety factor over the size of the load, or peak stress when no brief says what is allowed. */
/** Says that a curve has gaps, which the line between its points would hide. */
export function LeftOut({ shown, asked }: { shown: number; asked: number }) {
  if (shown >= asked) return null;
  return (
    <span className="muted">
      {asked - shown} of {asked} points are left out, because the answer there did not pass its checks.
    </span>
  );
}

function LoadCurve({ doc }: { doc: AnsweredLoads }) {
  // Loads that differ in size alone.
  const kind = ({ scale: _, ...others }: AnsweredLoad["asked"]) => JSON.stringify(others);
  const at = doc.loads
    .filter((l) => kind(l.asked) === kind(doc.loads[0]?.asked ?? {}))
    .sort((a, b) => (a.asked.scale ?? 1) - (b.asked.scale ?? 1));
  const allowed = doc.requirement;
  const values = at.map((l) => (allowed ? l.safety_factor : (l.quantities?.quadrature_peak_von_mises_mpa ?? null)));
  const known = values.filter((v) => v !== null);
  if (known.length < 3) return null;
  const what = allowed ? "Safety factor" : "Peak von Mises (MPa)";
  const series: Series[] = [{ label: what, y: values.map((v) => v && v.value), color: "var(--accent)" }];
  const spread = Math.max(...known.map((v) => v.upper)) - Math.min(...known.map((v) => v.lower));
  const widest = Math.max(...known.map(width));
  // A band that is thinner than two lines would only blur the curve.
  const seen = widest > 0.02 * spread;
  if (seen) {
    series.push(
      { label: "Lower end of the band", y: values.map((v) => v && v.lower), color: "var(--ink-subtle)", dashed: true },
      { label: "Upper end of the band", y: values.map((v) => v && v.upper), color: "var(--ink-tertiary)", dashed: true },
    );
  }
  const chart = (
    <MultiLineChart
      x={at.map((l) => totalForce(l.forces_n))}
      series={series}
      refs={allowed ? [{ y: allowed.safety_factor, label: "required", color: "var(--danger)" }] : []}
      xLabel="Force on the part (N)"
      yLabel={what}
      ariaLabel={`${what} over the size of the load`}
    />
  );
  return (
    <div className="stack" style={{ gap: 4 }}>
      {chart}
      {!seen && widest > 0 ? (
        <span className="muted">The error band, at most ± {Number(widest.toPrecision(2))}, is thinner than the line.</span>
      ) : null}
      <LeftOut shown={known.length} asked={at.length} />
    </div>
  );
}

function OneLoad({ load, doc }: { load: AnsweredLoad; doc: AnsweredLoads }) {
  const by = BY[load.answered_by];
  const q = load.quantities;
  const need = doc.requirement?.safety_factor;
  const safe = load.safety_factor;
  return (
    <>
      <div className="row">
        <StatusBadge tone={by.tone}>{by.label}</StatusBadge>
        <span className="muted">{formatNumber(totalForce(load.forces_n))} N on the part</span>
      </div>
      {q ? (
        <div className={`grid ${safe ? "grid-4" : "grid-3"}`}>
          {safe && need !== undefined ? (
            <Stat
              label="Safety factor"
              value={<Value of={safe} />}
              hint={
                safe.lower >= need
                  ? `above the ${formatNumber(need)} of the brief`
                  : safe.upper < need
                    ? `below the ${formatNumber(need)} of the brief`
                    : `the band includes the ${formatNumber(need)} of the brief, solve it to be sure`
              }
            />
          ) : null}
          {q.peak_von_mises_mpa ? <Stat label="Peak von Mises, nodes" value={<Value of={q.peak_von_mises_mpa} />} /> : null}
          {q.quadrature_peak_von_mises_mpa ? (
            <Stat label="Peak von Mises, Gauss points" value={<Value of={q.quadrature_peak_von_mises_mpa} />} />
          ) : null}
          {q.max_displacement_mm ? <Stat label="Max displacement" value={<Value of={q.max_displacement_mm} />} /> : null}
        </div>
      ) : null}
      {load.doubts.length ? (
        <p>
          {q ? "It was solved because " : "The model does not answer this load: "}
          {load.doubts.join("; ")}.
        </p>
      ) : null}
    </>
  );
}

/** What loads do to the part: the first in full, the others as a curve and a table. */
export function PartAnswersResult({ result, version }: { result: unknown; version?: string | undefined }) {
  const doc = result as Partial<AnsweredLoads> | null;
  if (!doc?.loads?.length || !doc.counts) return null;
  const r = doc as AnsweredLoads;
  const [first, ...rest] = r.loads as [AnsweredLoad, ...AnsweredLoad[]];
  const largest = r.largest_load;
  return (
    <Card>
      <div className="stack">
        <OneLoad load={first} doc={r} />
        {largest ? (
          largest.found ? (
            <div className="row">
              <StatusBadge tone={largest.confirmed ? "ok" : "unverified"}>
                {largest.confirmed ? "confirmed with FEM" : "not confirmed"}
              </StatusBadge>
              <span>
                The part keeps its safety factor up to {largest.at_least ? "at least " : ""}
                <span className="mono">{formatNumber(totalForce(largest.load.forces_n))} N</span>,{" "}
                {formatNumber(largest.scale)} times its load
                {largest.at_least ? ". That is the largest load that was learned" : ""}.
              </span>
            </div>
          ) : (
            <p>No largest load was found: {largest.reason}.</p>
          )
        ) : null}
        <Warnings of={r.warnings ?? []} />
        <LoadCurve doc={r} />
        {r.fields_npz && first.quantities ? (
          <PartFields workspace={r.workspace_dir} file={r.fields_npz} version={version} />
        ) : null}
        {rest.length ? (
          <details>
            <summary>
              All {r.loads.length} loads: {r.counts.from_model} from the model, {r.counts.solved} solved
              {r.counts.unanswered ? `, ${r.counts.unanswered} not answered` : ""}
            </summary>
            <table className="table" aria-label="Answers for every load">
              <thead>
                <tr>
                  <th>Load</th>
                  <th>Force</th>
                  <th>Peak von Mises, Gauss points</th>
                  <th>Max displacement</th>
                  <th>Safety factor</th>
                  <th>Answered</th>
                </tr>
              </thead>
              <tbody>
                {r.loads.map((l, i) => (
                  <tr key={i}>
                    <td>{l.name}</td>
                    <td className="mono">{formatNumber(totalForce(l.forces_n))} N</td>
                    <td>{l.quantities?.quadrature_peak_von_mises_mpa ? <Value of={l.quantities.quadrature_peak_von_mises_mpa} /> : "–"}</td>
                    <td>{l.quantities?.max_displacement_mm ? <Value of={l.quantities.max_displacement_mm} /> : "–"}</td>
                    <td>{l.safety_factor ? <Value of={l.safety_factor} /> : "–"}</td>
                    <td title={l.doubts.join("; ")}>{BY[l.answered_by].label}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        ) : null}
        <Limits of={r.limits ?? []} />
      </div>
    </Card>
  );
}

/** Before a run: what measuring the bands takes, or which loads need the solver. */
export function AnswersPlan({ env }: { env: Envelope }) {
  const details = (env.result as { details?: Record<string, unknown> } | null)?.details;
  if (!env.dry_run || !details) return null;
  if (env.capability === CALIBRATE_PART) {
    const d = details as { closer_solves: number; test_solves: number; solves_kept: number; part_mesh_nodes: number; estimated_seconds: number };
    return (
      <div className="grid grid-3">
        <Stat
          label="FEM solves"
          value={d.closer_solves + d.test_solves - d.solves_kept}
          hint={
            `${d.closer_solves} to fit your part's own mesh of ${d.part_mesh_nodes} nodes and ${d.test_solves} to test it` +
            (d.solves_kept ? `, ${d.solves_kept} of them done already` : "")
          }
        />
        <Stat label="Time it takes (estimate)" value={duration(d.estimated_seconds)} />
      </div>
    );
  }
  if (env.capability === PREDICT_PART) {
    const d = details as { from_model: number; solves: number; loads: { name: string; doubts: string[] }[] };
    return (
      <div className="stack">
        <div className="grid grid-3">
          <Stat label="Loads answered at once" value={d.from_model} />
          <Stat label="FEM solves" value={d.solves} />
        </div>
        {d.loads
          .filter((l) => l.doubts.length)
          .slice(0, 5)
          .map((l) => (
            <p key={l.name} className="muted">
              {l.name}: {l.doubts.join("; ")}.
            </p>
          ))}
      </div>
    );
  }
  return null;
}
