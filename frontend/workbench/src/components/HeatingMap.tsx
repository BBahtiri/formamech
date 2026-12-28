import type { Envelope } from "../api/types";
import { Card, Stat, StatusBadge } from "../kit";
import { MAP_HEATING, type HeatingAnswer, type HeatingAnswers, type HeatingMapReport } from "../lib/heatingMap";
import { percent } from "../lib/partLoads";
import { formatNumber } from "../lib/run";
import { MultiLineChart, type Series } from "./MultiLineChart";
import { BY, LeftOut, Limits, Value, Warnings, width } from "./PartAnswers";
import { PartFields } from "./PartFields";
import { duration } from "./TaughtSolver";

const COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)"];

/** How warm the part gets over the whole range of the map, and how far that is from the solver. */
export function HeatingMapResult({ result }: { result: unknown }) {
  const r = result as Partial<HeatingMapReport> | null;
  if (!r?.map || !r.grid || !r.report) return null;
  const { map, grid, report } = r;
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <StatusBadge tone="certified">map ready</StatusBadge>
          <span className="muted">
            {report.learned_runs + report.test_runs} runs through the load cycles, {duration(report.seconds)}
          </span>
        </div>
        <p>{r.meaning}</p>
        <Warnings of={r.warnings ?? []} />
        <div className="grid grid-3">
          <Stat label="Peak temperature rise" value={`± ${percent(map.quantities.peak_temperature_rise_k ?? 0)}`} />
          <Stat label="Dissipated energy" value={`± ${percent(map.quantities.total_dissipation_mj ?? 0)}`} />
          <Stat
            label="Adiabatic rise per cycle"
            value={`± ${percent(map.quantities.adiabatic_rise_per_cycle_k_max ?? 0)}`}
          />
        </div>
        <MultiLineChart
          x={grid.frequency_hz}
          logX
          series={grid.peak_strain.map((e, i) => ({
            label: `${percent(e)} peak strain`,
            y: grid.peak_temperature_rise_k[i] ?? [],
            color: COLORS[i % COLORS.length] as string,
          }))}
          xLabel="Frequency (Hz)"
          yLabel="Peak temperature rise (K)"
          ariaLabel="Peak temperature rise over frequency for several peak strains"
        />
        <details>
          <summary>{report.gaps.length} runs it was tested on</summary>
          <table className="table" aria-label="Test runs of the map">
            <thead>
              <tr>
                <th>Peak strain</th>
                <th>Frequency</th>
                <th>Peak temperature rise was off by</th>
                <th>Dissipated energy</th>
              </tr>
            </thead>
            <tbody>
              {report.gaps.map((g, i) => (
                <tr key={i}>
                  <td className="mono">{percent(g.peak_strain)}</td>
                  <td className="mono">{formatNumber(g.frequency_hz)} Hz</td>
                  <td className="mono">{percent(g.peak_temperature_rise_k)}</td>
                  <td className="mono">{percent(g.total_dissipation_mj)}</td>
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

/** Temperature rise over frequency at the stretch that was asked about, against what is allowed. */
function HeatingCurve({ doc }: { doc: HeatingAnswers }) {
  const strain = doc.loads[0]?.peak_strain;
  const at = doc.loads.filter((l) => l.peak_strain === strain).sort((a, b) => a.frequency_hz - b.frequency_hz);
  const peaks = at.map((l) => l.quantities?.peak_temperature_rise_k ?? null);
  const known = peaks.filter((p) => p !== null);
  if (known.length < 3 || strain === undefined) return null;
  const series: Series[] = [
    { label: `At ${percent(strain)} peak strain`, y: peaks.map((p) => p && p.value), color: "var(--accent)" },
  ];
  const widest = Math.max(...known.map(width));
  return (
    <div className="stack" style={{ gap: 4 }}>
      <MultiLineChart
        x={at.map((l) => l.frequency_hz)}
        logX
        series={series}
        refs={doc.allowed_rise_k ? [{ y: doc.allowed_rise_k, label: "allowed", color: "var(--danger)" }] : []}
        xLabel="Frequency (Hz)"
        yLabel="Peak temperature rise (K)"
        ariaLabel="Peak temperature rise over frequency at this peak strain"
      />
      {widest > 0 ? <span className="muted">The error band is at most ± {Number(widest.toPrecision(2))} K.</span> : null}
      <LeftOut shown={known.length} asked={at.length} />
    </div>
  );
}

function CoolEnough({ load, allowed }: { load: HeatingAnswer; allowed: number }) {
  const cool = load.stays_cool_enough;
  if (!cool) return null;
  return (
    <div className="row">
      {cool.passed === null ? null : (
        <StatusBadge tone={cool.passed ? "ok" : "refused"}>
          {cool.passed ? `within ${formatNumber(allowed)} K` : `more than ${formatNumber(allowed)} K`}
        </StatusBadge>
      )}
      {cool.largest_strain !== null ? (
        <span>
          At {formatNumber(load.frequency_hz)} Hz the part stays below that up to {cool.at_least ? "at least " : ""}
          <span className="mono">{percent(cool.largest_strain)}</span> peak strain
          {cool.at_least ? ", the largest in the map" : ""}.
        </span>
      ) : null}
    </div>
  );
}

/** How warm loads make the part: the first in full, the others as a curve. */
export function HeatingAnswersResult({ result, version }: { result: unknown; version?: string | undefined }) {
  const doc = result as Partial<HeatingAnswers> | null;
  const first = doc?.loads?.[0];
  if (!doc || !first) return null;
  const r = doc as HeatingAnswers;
  const by = BY[first.answered_by];
  const q = first.quantities;
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <StatusBadge tone={by.tone}>{by.label}</StatusBadge>
          <span className="muted">
            {percent(first.peak_strain)} peak strain at {formatNumber(first.frequency_hz)} Hz
          </span>
        </div>
        {q ? (
          <div className="grid grid-3">
            {q.peak_temperature_rise_k ? (
              <Stat label="Peak temperature rise" value={<Value of={q.peak_temperature_rise_k} />} />
            ) : null}
            {q.total_dissipation_mj ? <Stat label="Dissipated energy" value={<Value of={q.total_dissipation_mj} />} /> : null}
            {q.adiabatic_rise_per_cycle_k_max ? (
              <Stat
                label="Adiabatic rise per cycle"
                value={<Value of={q.adiabatic_rise_per_cycle_k_max} />}
                hint="if no heat left the part"
              />
            ) : null}
          </div>
        ) : null}
        {first.doubts.length ? (
          <p>
            {q ? "It was solved because " : "The map does not answer this load: "}
            {first.doubts.join("; ")}.
          </p>
        ) : null}
        <Warnings of={r.warnings ?? []} />
        {r.allowed_rise_k ? <CoolEnough load={first} allowed={r.allowed_rise_k} /> : null}
        <HeatingCurve doc={r} />
        {r.fields_npz && q ? (
          <PartFields workspace={r.workspace_dir} file={r.fields_npz} version={version} opensWith="nodal_temperature_rise_k" />
        ) : null}
        <Limits of={r.limits ?? []} />
      </div>
    </Card>
  );
}

/** Before a map is made: how many runs that takes, and how long where one was already made. */
export function HeatingPlan({ env }: { env: Envelope }) {
  const plan = env.result as { estimated_fem_solves?: number; details?: Record<string, unknown> } | null;
  if (!env.dry_run || env.capability !== MAP_HEATING || !plan?.details) return null;
  const d = plan.details as {
    learned_runs: number;
    test_runs: number;
    runs_kept: number;
    cycles_per_run: number;
    estimated_seconds: number | null;
  };
  return (
    <div className="grid grid-3">
      <Stat
        label="Runs through the load cycles"
        value={d.learned_runs + d.test_runs - d.runs_kept}
        hint={
          `${d.learned_runs} to learn from and ${d.test_runs} to test it` +
          (d.runs_kept ? `, ${d.runs_kept} of them done already` : "")
        }
      />
      <Stat label="FEM solves" value={plan.estimated_fem_solves ?? 0} hint={`one for each of ${d.cycles_per_run} cycles in a run`} />
      <Stat
        label="Time it takes (estimate)"
        value={d.estimated_seconds === null ? "–" : duration(d.estimated_seconds)}
        hint={d.estimated_seconds === null ? "each run takes as long as one Cyclic self-heating analysis" : undefined}
      />
    </div>
  );
}
