import { useState } from "react";
import { Link } from "react-router-dom";
import { Card, EpistemicBanner, Stat, StatusBadge, Tabs } from "../kit";
import { type BushingResult as Bushing, parseBushing, pct, plottedAmplitudes, seriesAt, sharedAmplitude } from "../lib/bushing";
import { formatNumber } from "../lib/run";
import { XYChart, type XYSeries } from "./XYChart";

const COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)"];

/** The twin next to its physics part and to plain interpolation, on the same held-out runs. */
function Comparison({ r }: { r: Bushing }) {
  const skipped = r.interpolationUnanswered;
  const rows = [
    ["Twin", r.hybrid, ""],
    ["Physics part alone", r.physicsOnly, ""],
    ["Interpolation of the calibration runs", r.interpolation, skipped > 0 ? ` (${skipped} with no answer)` : ""],
  ] as const;
  const total = r.hybrid.n;
  const interpolationWins = (r.interpolation?.withinBoth ?? 0) > (r.hybrid.withinBoth ?? Infinity);
  return (
    <div className="stack" style={{ gap: 8 }}>
      <span className="eyebrow">The same held-out runs, compared</span>
      <table className="table">
        <thead>
          <tr>
            <th>Method</th>
            <th>Runs meeting both targets</th>
            <th>Largest stiffness error</th>
            <th>Largest loss factor error</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, m, note]) =>
            m ? (
              <tr key={name}>
                <td>{name}</td>
                <td>{m.withinBoth === null ? "–" : `${m.withinBoth} of ${total}${note}`}</td>
                <td>{pct(m.stiffnessMax)}</td>
                <td>{pct(m.lossMax)}</td>
              </tr>
            ) : null,
          )}
        </tbody>
      </table>
      {interpolationWins ? (
        <p style={{ margin: 0 }}>
          Plain interpolation meets both targets on more held-out runs than the twin here. If you only need stiffness and loss factor between
          tested settings, interpolation is enough.
        </p>
      ) : null}
      {r.interpolationUnavailable ? (
        <p className="muted" style={{ margin: 0 }}>
          No interpolation baseline: {r.interpolationUnavailable}.
        </p>
      ) : null}
    </div>
  );
}

function TargetRow({ label, value, target, share }: { label: string; value: number; target: number; share: number }) {
  const ok = value <= target;
  return (
    <tr>
      <td>{label}</td>
      <td>{pct(value)}</td>
      <td>{pct(target, 0)}</td>
      <td>{pct(share, 0)}</td>
      <td>
        <StatusBadge tone={ok ? "ok" : "fallback"}>{ok ? "meets target" : "misses on some runs"}</StatusBadge>
      </td>
    </tr>
  );
}

/**
 * The curves to draw: with the specimen split, every specimen at one shared amplitude (the calibrated one solid, the
 * held-out ones dashed); otherwise the held-out amplitudes and the calibration extremes of the one specimen.
 */
function curves(r: Bushing): { amplitude: number; specimen?: string; set: "calibration" | "held-out"; tag: string }[] {
  const amplitudeTag = (a: number, set: string) => `${formatNumber(a)} mm${set === "held-out" ? " (held out)" : ""}`;
  if (r.split.calibrationSpecimen !== null) {
    const a = sharedAmplitude(r.points);
    if (a === null) return [];
    return [r.split.calibrationSpecimen, ...r.split.heldOutSpecimens].map((specimen) => {
      const set = specimen === r.split.calibrationSpecimen ? ("calibration" as const) : ("held-out" as const);
      return { amplitude: a, specimen, set, tag: `${specimen} ${amplitudeTag(a, set)}` };
    });
  }
  return plottedAmplitudes(r.points).map(({ amplitude, set }) => ({ amplitude, set, tag: amplitudeTag(amplitude, set) }));
}

function CharacteristicCharts({ r }: { r: Bushing }) {
  const kSeries: XYSeries[] = [];
  const eSeries: XYSeries[] = [];
  curves(r).forEach(({ amplitude, specimen, set, tag }, i) => {
    const s = seriesAt(r.points, amplitude, specimen);
    const color = COLORS[i % COLORS.length] as string;
    kSeries.push({ label: `measured ${tag}`, x: s.frequency, y: s.measuredK, color, markers: true });
    // Held-out amplitudes get dashed model lines, so the split reads without relying on hue.
    kSeries.push({ label: `twin ${tag}`, x: s.frequency, y: s.predictedK, color, dashed: set === "held-out" });
    eSeries.push({ label: `measured ${tag}`, x: s.frequency, y: s.measuredEta, color, markers: true });
    eSeries.push({ label: `twin ${tag}`, x: s.frequency, y: s.predictedEta, color, dashed: set === "held-out" });
  });
  return (
    <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(420px, 1fr))" }}>
      <div className="stack" style={{ gap: 8 }}>
        <span className="eyebrow">Dynamic stiffness against frequency</span>
        <XYChart series={kSeries} xLabel="Frequency (Hz)" yLabel="Dynamic stiffness (N/mm)" ariaLabel="Measured and predicted dynamic stiffness" />
      </div>
      <div className="stack" style={{ gap: 8 }}>
        <span className="eyebrow">Loss factor against frequency</span>
        <XYChart series={eSeries} xLabel="Frequency (Hz)" yLabel="Loss factor tan δ" ariaLabel="Measured and predicted loss factor" />
      </div>
    </div>
  );
}

function Loops({ r }: { r: Bushing }) {
  const [idx, setIdx] = useState(0);
  if (r.loops.length === 0) return null;
  const tabs = r.loops.map((l, i) => ({
    id: String(i),
    label: `${l.kind === "quasi-static" ? "quasi-static " : ""}${l.amplitudeMm.toFixed(2)} mm, ${
      l.frequencyHz < 1 ? l.frequencyHz.toFixed(2) : Math.round(l.frequencyHz)
    } Hz`,
  }));
  const loop = r.loops[Math.min(idx, r.loops.length - 1)];
  if (!loop) return null;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <span className="eyebrow">Hysteresis loops: force against displacement</span>
      <Tabs label="Loop" tabs={tabs} value={String(idx)} onChange={(v) => setIdx(Number(v))}>
      <XYChart
        series={[
          { label: "measured (phase-averaged)", ...loop.measured, color: "var(--chart-1)" },
          { label: "component model, time domain", ...loop.physics, color: "var(--chart-2)" },
          { label: "twin, first harmonic", ...loop.firstHarmonic, color: "var(--chart-3)" },
        ]}
        xLabel="Displacement (mm)"
        yLabel="Force (N)"
        ariaLabel="Measured and predicted hysteresis loop"
      />
      </Tabs>
      <p className="muted" style={{ margin: 0 }}>
        {loop.inRange ? (
          <>
            Inside the calibrated range. Measured {loop.measuredK !== null ? `${formatNumber(loop.measuredK)} N/mm` : "stiffness not recorded"}
            {loop.measuredAngle !== null ? `, loss angle ${loop.measuredAngle.toFixed(1)}°` : ""}; twin {formatNumber(loop.predictedK)} N/mm,{" "}
            {loop.predictedAngle.toFixed(1)}°.
          </>
        ) : (
          <>
            Outside the calibrated range, so this is an extrapolation with the physics part alone (no data
            correction): measured {loop.measuredK !== null ? `${formatNumber(loop.measuredK)} N/mm` : "n/a"}
            {loop.measuredAngle !== null ? ` at ${loop.measuredAngle.toFixed(1)}°` : ""}, model {formatNumber(loop.predictedK)} N/mm at{" "}
            {loop.predictedAngle.toFixed(1)}°. Read it as a check of how far the twin carries, not as a prediction.
          </>
        )}
      </p>
    </div>
  );
}

/** What a calibrated bushing twin tells the user: how well it predicts runs it did not see, and what it cannot say. */
export function BushingResult({ result }: { result: unknown }) {
  const r = parseBushing(result);
  if (!r) return null;
  const chosen = r.hybrid;
  const g = r.geometry;
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Bushing twin: calibrated and checked on held-out runs</h3>
          <div className="row">
            <StatusBadge tone="heldout">{r.claim.level}</StatusBadge>
            <StatusBadge tone={r.claim.meets ? "ok" : "fallback"}>
              {r.claim.meets ? "meets both targets on every held-out run" : "misses a target on some held-out runs"}
            </StatusBadge>
          </div>
        </div>
        <p style={{ margin: 0 }}>{r.claim.statement}</p>

        <table className="table">
          <thead>
            <tr>
              <th>Held-out runs ({chosen.n})</th>
              <th>Largest error</th>
              <th>Target</th>
              <th>Runs within target</th>
              <th />
            </tr>
          </thead>
          <tbody>
            <TargetRow label="Dynamic stiffness" value={chosen.stiffnessMax} target={r.targets.stiffness} share={chosen.shareStiffness} />
            <TargetRow label="Loss factor" value={chosen.lossMax} target={r.targets.loss} share={chosen.shareLoss} />
          </tbody>
        </table>
        <Comparison r={r} />
        <p className="muted" style={{ margin: 0 }}>
          The physics part is the spring, Maxwell arms and friction sliders without the data correction. Split:{" "}
          {r.split.name.replace(/-/g, " ")}
          {r.split.heldOutAmplitudes.length > 0 ? `, held-out amplitudes ${r.split.heldOutAmplitudes.map((a) => formatNumber(a)).join(", ")} mm` : ""}
          {r.split.calibrationSpecimen !== null
            ? `, calibrated on ${r.split.calibrationSpecimen}, checked on ${r.split.heldOutSpecimens.join(", ")}`
            : ""}
          .
          Data: {r.data.source}
          {r.data.bushing ? `, ${r.data.bushing} ${r.data.specimens.join(", ")} (${r.data.direction})` : ""}, {r.data.nCalibration} runs to
          calibrate and {r.data.nHeldOut} to check.
          {r.nExtrapolated > 0
            ? ` Held-out runs outside the calibrated range, answered by the physics part alone: ${r.nExtrapolated}.`
            : ""}
        </p>

        <CharacteristicCharts r={r} />
        <Loops r={r} />

        {r.operating ? (
          <div className="stack" style={{ gap: 8 }}>
            <span className="eyebrow">
              Operating point: {formatNumber(r.operating.amplitudeMm)} mm at {formatNumber(r.operating.frequencyHz)} Hz
            </span>
            <div className="grid grid-4">
              <Stat label="Dynamic stiffness (N/mm)" value={formatNumber(r.operating.stiffness)} />
              <Stat label="Loss factor" value={r.operating.lossFactor.toFixed(3)} />
              <Stat label="Heat released (W)" value={formatNumber(r.operating.heatW)} />
              <Stat
                label="Steady peak temperature rise (K)"
                value={g ? formatNumber(g.heat.peakK) : "–"}
                hint={g ? "a model prediction: the data has no temperature" : "needs a bushing geometry"}
              />
            </div>
            {!r.operating.inRange ? (
              <div className="banner" role="alert">
                The operating point lies outside the calibrated amplitudes or frequencies: the numbers come from the physics part alone,
                without the data correction, and are an extrapolation.
              </div>
            ) : null}
          </div>
        ) : null}

        {g ? (
          <div className="stack" style={{ gap: 8 }}>
            <span className="eyebrow">Material card for this geometry, checked with 3D FEM</span>
            <p className="muted" style={{ margin: 0 }}>
              {g.note} Implied shear modulus {formatNumber(g.impliedG)} MPa{" "}
              <StatusBadge tone={g.plausible ? "ok" : "fallback"}>
                {g.plausible ? "plausible for filled rubber" : `outside ${g.plausibleRange[0]} to ${g.plausibleRange[1]} MPa: check the geometry`}
              </StatusBadge>
              {g.generatedDefault ? " The workspace had no bushing, so the default one was generated." : ""}
            </p>
            {g.cardWarning ? (
              <div className="banner" role="alert">
                {g.cardWarning}
              </div>
            ) : null}
            <table className="table">
              <thead>
                <tr>
                  <th>Card</th>
                  <th>Frequency (Hz)</th>
                  <th>FEM against twin: stiffness</th>
                  <th>loss factor</th>
                </tr>
              </thead>
              <tbody>
                {g.femRows.map((row) => (
                  <tr key={`${row.card}-${row.frequencyHz}`}>
                    <td>{row.card}</td>
                    <td>{formatNumber(row.frequencyHz)}</td>
                    <td>{pct(row.stiffnessDiff)}</td>
                    <td>{pct(row.lossDiff)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted" style={{ margin: 0 }}>
              {g.heat.what} The temperature field is in the 3D viewer on the{" "}
              <Link to="/p/analysis">Analysis page</Link> as nodal_temperature_rise_k.
            </p>
          </div>
        ) : null}

        {r.conformal ? (
          <div className="stack" style={{ gap: 8 }}>
            <span className="eyebrow">Error bounds ({pct(r.conformal.level, 0)} split conformal)</span>
            <div className="grid grid-4">
              <Stat label="Stiffness bound" value={pct(r.conformal.stiffness)} hint={`held-out coverage ${pct(r.conformal.coverageStiffness, 0)}`} />
              <Stat label="Loss factor bound" value={pct(r.conformal.loss)} hint={`held-out coverage ${pct(r.conformal.coverageLoss, 0)}`} />
            </div>
            <p className="muted" style={{ margin: 0 }}>
              {r.conformal.caveat}
            </p>
          </div>
        ) : r.conformalUnavailable ? (
          <p className="muted" style={{ margin: 0 }}>
            No error bound: {r.conformalUnavailable}.
          </p>
        ) : null}

        <EpistemicBanner>
          <strong>What this cannot show.</strong> {r.claim.scope}
          <ul style={{ margin: "6px 0 0 0" }}>
            {r.claim.cannotTest.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
          {r.data.attribution ? <span className="muted">Data: {r.data.attribution}</span> : null}
        </EpistemicBanner>
      </div>
    </Card>
  );
}
