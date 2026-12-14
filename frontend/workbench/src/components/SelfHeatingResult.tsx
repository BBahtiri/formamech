import { Card, Stat, StatusBadge } from "../kit";
import type { Envelope } from "../api/types";
import { formatNumber } from "../lib/run";
import { SELF_HEATING_CAPABILITY, levelShares, parseSelfHeating } from "../lib/selfHeating";
import { CurveChart } from "./CurveChart";
import { MultiLineChart } from "./MultiLineChart";

const pct = (v: number) => `${(100 * v).toFixed(v < 0.01 ? 2 : 1)} %`;

/**
 * What a cyclic self-heating run tells the user: how hot the part gets, where the heat comes
 * from, and whether the energy accounts balance. Renders nothing for any other result.
 */
export function SelfHeatingResult({ env }: { env: Envelope }) {
  if (!env.ok || env.capability !== SELF_HEATING_CAPABILITY) return null;
  const r = parseSelfHeating(env.result);
  if (!r) return null;
  const { audit, heat } = r;
  const t0 = r.steps.meanT[0] ?? 0;
  const shares = levelShares(audit.levelTotals);
  const loopArea = r.cycles.length > 0 ? r.cycles[r.cycles.length - 1] : null;
  const thermalOk = heat.residualRel < 1e-6;
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Cyclic self-heating</h3>
          <div className="row">
            <StatusBadge tone={audit.passed ? "ok" : "refused"}>
              {audit.passed ? "energy balance closes" : "energy balance does not close"}
            </StatusBadge>
            <StatusBadge tone={thermalOk ? "ok" : "refused"}>
              {thermalOk ? "heat balance closes" : "heat balance off"}
            </StatusBadge>
          </div>
        </div>

        {r.warnings.map((w) => (
          <div className="banner" role="alert" key={w}>
            {w}
          </div>
        ))}

        <div className="grid grid-3">
          <Stat label="Peak temperature rise (K)" value={formatNumber(r.peakRiseK)} />
          <Stat
            label="Adiabatic rise per cycle (K)"
            value={formatNumber(r.adiabaticRiseK)}
            hint="if no heat left the part"
          />
          <Stat label="Dissipated energy (mJ)" value={formatNumber(r.totalDissipationMj)} />
        </div>

        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))" }}>
          <div className="stack" style={{ gap: 8 }}>
            <span className="eyebrow">Hysteresis loop: force against displacement</span>
            <CurveChart
              x={r.steps.displacement}
              y={r.steps.force}
              xLabel="Displacement of the driven face (mm)"
              yLabel="Force (N)"
              label="Force against displacement over the load cycles"
            />
            <p className="muted" style={{ margin: 0 }}>
              The area inside the loop is the energy dissipated as heat.
            </p>
          </div>
          <div className="stack" style={{ gap: 8 }}>
            <span className="eyebrow">Temperature over time</span>
            <MultiLineChart
              x={r.steps.time}
              series={[
                { label: "Hottest point", y: r.steps.maxT.map((v) => v - t0), color: "var(--chart-3)" },
                { label: "Part average", y: r.steps.meanT.map((v) => v - t0), color: "var(--chart-2)" },
              ]}
              xLabel="Time (s)"
              yLabel="Rise above start (K)"
              ariaLabel="Temperature rise of the part over time"
            />
            <p className="muted" style={{ margin: 0 }}>
              The temperature field on the part is in the results viewer below, as the field
              nodal_temperature_rise_k.
            </p>
          </div>
        </div>

        {r.cycles.length > 0 ? (
          <div className="stack" style={{ gap: 8 }}>
            <span className="eyebrow">Energy per load cycle (mJ)</span>
            <table className="table">
              <thead>
                <tr>
                  <th>Cycle</th>
                  <th>Work in</th>
                  <th>Stored</th>
                  <th>Dissipated</th>
                  {r.cycles.some((c) => c.levels) ? <th>By relaxation level</th> : null}
                  {r.cycles.some((c) => c.meanTemperatureK !== null) ? <th>Mean temperature (K)</th> : null}
                </tr>
              </thead>
              <tbody>
                {r.cycles.map((c) => {
                  const split = levelShares(c.levels);
                  return (
                    <tr key={c.cycle}>
                      <td>{c.cycle}</td>
                      <td>{formatNumber(c.externalWork)}</td>
                      <td>{formatNumber(c.storedChange)}</td>
                      <td>{formatNumber(c.dissipation)}</td>
                      {r.cycles.some((x) => x.levels) ? (
                        <td>{split ? split.map((s) => `${s.toFixed(0)} %`).join(" / ") : ""}</td>
                      ) : null}
                      {r.cycles.some((x) => x.meanTemperatureK !== null) ? (
                        <td>{c.meanTemperatureK === null ? "" : formatNumber(c.meanTemperatureK)}</td>
                      ) : null}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {loopArea && r.cycles.length > 1 ? (
              <p className="muted" style={{ margin: 0 }}>
                The last cycle dissipates {formatNumber(loopArea.dissipation)} mJ
                {shares ? `, split ${shares.map((s) => `${s.toFixed(0)} %`).join(" / ")} over the relaxation levels in the run` : ""}.
              </p>
            ) : null}
          </div>
        ) : null}

        <div className="stack" style={{ gap: 4 }}>
          <span className="eyebrow">Accounts</span>
          <ul className="muted" style={{ margin: 0, paddingLeft: 18 }}>
            <li>
              Mechanical: work in minus stored energy minus dissipation closes to {pct(audit.closureError)} of the
              dissipation (limit {pct(audit.closureTolerance)}). It closes in proportion to the time step.
            </li>
            <li>
              {audit.cycleClosed
                ? audit.cycleWorkOk
                  ? `Net work over the closed cycle is positive (${formatNumber(audit.cycleWork ?? 0)} mJ), as the second law requires.`
                  : "Net work over the closed cycle is negative, which the second law forbids."
                : "The load did not return to its start, so the closed-cycle work test does not apply."}
            </li>
            <li>
              Thermal: heat released {formatNumber(heat.releasedJ)} J = stored {formatNumber(heat.storedJ)} J + lost by
              convection {formatNumber(heat.lossJ)} J, to {formatNumber(heat.residualRel)} relative.
            </li>
            {r.activationK > 0 ? (
              <li>
                Relaxation times follow the part temperature (activation temperature {formatNumber(r.activationK)} K),
                so heating changes how much the next cycle dissipates.
              </li>
            ) : (
              <li>
                Relaxation times do not depend on temperature in this run, so heating does not feed back on the loop.
                Set an activation temperature to let it.
              </li>
            )}
          </ul>
        </div>
        {r.scope ? <p className="muted" style={{ margin: 0 }}>{r.scope}</p> : null}
      </div>
    </Card>
  );
}
