import { api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { JOINT_COLORS, VERDICT } from "../lib/jointDrives";
import {
  HEAT_STATE,
  type HeatRow,
  type MotorHeat,
  type MotorRow,
  type MotorThermalFit,
  type RepeatedRun,
  SOURCE_LABEL,
  THERMAL_VALUES,
  type ThermalFitRow,
  type WarmUpLog,
  duration,
  heatVerdict,
  hottestFirst,
  timeAxis,
} from "../lib/motorHeat";
import { formatNumber } from "../lib/run";
import { MultiLineChart } from "./MultiLineChart";

const UNIT: Record<string, string> = {
  winding_j_per_k: "J/K",
  housing_j_per_k: "J/K",
  winding_housing_k_per_w: "K/W",
  housing_ambient_k_per_w: "K/W",
};
const NAME: Record<string, string> = Object.fromEntries(THERMAL_VALUES);
const whole = (v: number) => formatNumber(Math.round(v));
const color = (k: number) => JOINT_COLORS[k % JOINT_COLORS.length] ?? "var(--ink-muted)";

function Download({ path, label }: { path: string; label: string }) {
  return (
    <Button variant="tertiary" onClick={() => void api.downloadArtifact(path)}>
      {label}
    </Button>
  );
}

function Notes({ items, label }: { items: string[]; label: string }) {
  if (!items.length) return null;
  return (
    <ul className="muted stack" style={{ margin: 0, paddingLeft: 18, gap: 4 }} aria-label={label}>
      {items.map((w) => (
        <li key={w}>{w}</li>
      ))}
    </ul>
  );
}

const RUN_NAME: Record<string, string> = {
  "control.robot_mpc_track": "the MPC run (step 10)",
  "control.humanoid_stand": "the stand (step 14)",
  "control.humanoid_walk": "the walk (step 15)",
};

function runName(run: RepeatedRun): string {
  if (run.source && RUN_NAME[run.source]) return RUN_NAME[run.source] as string;
  return run.simulated ? "a simulated log" : "a logged run";
}

function limitCell(j: HeatRow) {
  if (!j.judged || j.limit_c === undefined) return <span className="muted">-</span>;
  const band = j.peak_winding_band_c;
  return (
    <>
      <span className="mono">
        {j.peak_winding_c == null ? "never settles" : `${whole(j.peak_winding_c)} °C`} of {whole(j.limit_c)} °C
      </span>
      {band ? (
        <div className="muted mono">
          {band[0] == null ? "" : whole(band[0])} to {band[1] == null ? "never settles" : `${whole(band[1])} °C`} (90 %)
        </div>
      ) : null}
    </>
  );
}

/** robotics.motor_heat: how long the robot can keep repeating a run, and which motor gives up first. */
export function MotorHeatView({ result, onUseRest }: { result: MotorHeat; onUseRest?: (rest_s: number) => void }) {
  const v = heatVerdict(result);
  const { asked, run, cycle, series, first_over: first, rest_needed: rest } = result;
  const judged = result.joints.some((j) => j.judged);
  const madeUp = result.joints.some((j) => j.motor_source === "example" || j.motor_source === "fitted_simulated");
  const shown = series ? hottestFirst(series, asked.ambient_c, JOINT_COLORS.length) : [];
  const axis = series ? timeAxis(series.time_s) : null;
  const limits = series ? [...new Set(shown.map((k) => series.limit_c[k] ?? 0))] : [];
  const back = cycle.playback === "there_and_back";
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Motor heat</h3>
          <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
          {madeUp ? <StatusBadge tone="unverified">made-up motor values</StatusBadge> : null}
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <p className="muted" style={{ margin: 0 }}>
          Repeats {run.part} of {runName(run)}
          {back ? ", there and back," : ""} every <span className="mono">{formatNumber(cycle.cycle_s)} s</span>
          {asked.rest_s > 0 ? (
            <>
              {" "}
              with a rest of <span className="mono">{formatNumber(asked.rest_s)} s</span>
              {asked.rest_holds_pose ? " holding the pose" : ""}
            </>
          ) : null}
          , {asked.duration_s === null ? "without end" : `for ${duration(asked.duration_s)}`}, in air at{" "}
          <span className="mono">{formatNumber(asked.ambient_c)} °C</span>.
        </p>
        <Notes items={result.reasons} label="Why" />
        {judged ? (
          <div className="grid grid-3">
            <Card>
              <Stat
                label={first ? `until ${first.joint} is at its limit` : "First motor over its limit"}
                value={first ? duration(first.time_s) : "none"}
                hint={
                  first
                    ? `${formatNumber(Math.floor(first.cycles))} cycles from the start`
                    : asked.duration_s === null
                      ? "however long it goes on"
                      : `within ${duration(asked.duration_s)}`
                }
              />
            </Card>
            <Card>
              <Stat
                label="Rest that makes it sustainable"
                value={!rest ? "none needed" : rest.rest_s === null ? "no rest helps" : `${formatNumber(rest.rest_s)} s per cycle`}
                hint={rest?.note ?? "every motor settles below its limit"}
              />
            </Card>
            <Card>
              <Stat
                label="Closest to its limit"
                value={result.hottest_joint ?? "-"}
                hint={`limits are ${formatNumber(asked.margin_k)} K below each motor's highest winding temperature`}
              />
            </Card>
          </div>
        ) : null}
        {rest?.rest_s && onUseRest ? (
          <div className="row">
            <Button variant="tertiary" onClick={() => onUseRest(Math.ceil((rest.rest_s ?? 0) * 11) / 10)}>
              Put this rest into the form
            </Button>
          </div>
        ) : null}
        {series && axis ? (
          <>
            <MultiLineChart
              ariaLabel="Winding temperature of the motors while the run repeats, with their limit"
              x={axis.x}
              xLabel={axis.label}
              yLabel="Winding temperature (°C)"
              series={shown.map((k, i) => ({
                label: series.joints[k] ?? "",
                y: series.winding_c[k] ?? [],
                color: color(i),
                dashed: i >= JOINT_COLORS.length - 1,
              }))}
              refs={limits.map((c) => ({ y: c, label: `limit ${whole(c)} °C`, color: "var(--danger)" }))}
            />
            <p className="muted" style={{ margin: 0 }}>
              Shown is {series.what}.
              {series.joints.length > shown.length ? ` The ${shown.length} hottest of ${series.joints.length} joints are drawn.` : ""}
            </p>
          </>
        ) : null}
        <table className="table" aria-label="Heat per motor">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Hottest winding</th>
              <th>Limit reached after</th>
              <th>Torque needed (can hold for ever)</th>
              <th>Heat from copper, friction</th>
              <th>Motor values</th>
            </tr>
          </thead>
          <tbody>
            {result.joints.map((j) => {
              const s = HEAT_STATE[j.state ?? "none"];
              return (
                <tr key={j.joint}>
                  <td>
                    {j.joint}
                    <div>
                      <StatusBadge tone={s.tone}>{s.label}</StatusBadge>
                    </div>
                  </td>
                  <td>{limitCell(j)}</td>
                  <td className="mono">
                    {j.time_to_limit_s == null ? "-" : duration(j.time_to_limit_s)}
                    {j.time_to_limit_band_s?.[0] != null ? (
                      <div className="muted">from {duration(j.time_to_limit_band_s[0])}</div>
                    ) : null}
                  </td>
                  <td className="mono">
                    {formatNumber(j.rms_torque)}
                    {j.continuous_torque === undefined ? "" : ` (${formatNumber(j.continuous_torque)})`} {j.torque_unit}
                  </td>
                  <td>
                    {j.copper_w === undefined ? (
                      <span className="muted">-</span>
                    ) : (
                      <span className="mono">
                        {formatNumber(j.copper_w)}, {formatNumber(j.friction_w ?? 0)} W
                      </span>
                    )}
                    <div className="muted">friction: {j.friction_source}</div>
                  </td>
                  <td>{j.motor_source ? SOURCE_LABEL[j.motor_source] : <span className="muted">none given</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <Notes items={result.warnings} label="Warnings about the motor heat" />
        <div className="row">
          {result.motors_file ? <Download path={result.motors_file} label="Download the motors" /> : null}
          <Download path={run.file} label="Download the run" />
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

function MotorTable({ motors, hottest, label }: { motors: MotorRow[]; hottest: number[]; label: string }) {
  return (
    <table className="table" aria-label={label}>
      <thead>
        <tr>
          <th>Joint</th>
          {THERMAL_VALUES.map(([key, name]) => (
            <th key={key}>
              {name} ({UNIT[key]})
            </th>
          ))}
          <th>Hottest winding</th>
          <th>Values</th>
        </tr>
      </thead>
      <tbody>
        {motors.map((m, k) => (
          <tr key={m.joint}>
            <td>{m.joint}</td>
            {THERMAL_VALUES.map(([key]) => (
              <td key={key} className="mono">
                {m[key] === null ? "-" : formatNumber(m[key])}
              </td>
            ))}
            <td className="mono">{whole(hottest[k] ?? 0)} °C</td>
            <td>{SOURCE_LABEL[m.source]}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** A warm-up simulated with known motors, to try the fit before hardware time. */
export function WarmUpLogView({ result }: { result: WarmUpLog }) {
  const p = result.winding_preview;
  const axis = timeAxis(p.time_s);
  const top = result.joint_names
    .map((_, k) => k)
    .sort((a, b) => (result.hottest_winding_c[b] ?? 0) - (result.hottest_winding_c[a] ?? 0))
    .slice(0, JOINT_COLORS.length);
  const { plan } = result;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Simulated warm-up</h3>
          <StatusBadge tone="unverified">simulated, not measured</StatusBadge>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <div className="grid grid-3">
          <Stat
            label="Log"
            value={duration(result.duration_s)}
            hint={`${formatNumber(result.samples)} samples at ${formatNumber(plan.sample_rate_hz)} Hz`}
          />
          <Stat
            label="Work, then cool down"
            value={`${duration(plan.work_s)}, ${duration(plan.cool_s)}`}
            hint={`blocks of ${duration(plan.block_s)} with pauses of ${duration(plan.pause_s)}`}
          />
          <Stat
            label="Temperatures logged"
            value={plan.measured.join(" and ")}
            hint={`± ${formatNumber(plan.noise_k)} K noise, air at ${formatNumber(result.ambient_c)} °C`}
          />
        </div>
        <MultiLineChart
          ariaLabel="True winding temperatures over the simulated warm-up"
          x={axis.x}
          xLabel={axis.label}
          yLabel="Winding temperature (°C)"
          series={top.map((k, i) => ({
            label: result.joint_names[k] ?? "",
            y: p.values[k] ?? [],
            color: color(i),
            dashed: i >= JOINT_COLORS.length - 1,
          }))}
        />
        <MotorTable motors={result.motors} hottest={result.hottest_winding_c} label="The motors the log was simulated with" />
        <Notes items={result.warnings} label="Warnings about the simulated warm-up" />
        <div className="row">
          <span className="mono muted">{result.log_file}</span>
          <Download path={result.log_file} label="Download the log" />
        </div>
        <EpistemicBanner>{result.epistemic_scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

function FitCurve({ row }: { row: ThermalFitRow }) {
  const p = row.preview;
  if (!p) return null;
  const axis = timeAxis(p.time_s);
  return (
    <MultiLineChart
      ariaLabel={`Measured and fitted temperatures of ${row.joint}`}
      x={axis.x}
      xLabel={axis.label}
      yLabel="Temperature (°C)"
      series={[
        ...(p.winding_measured_c ? [{ label: "Winding, measured", y: p.winding_measured_c, color: "var(--chart-3)" }] : []),
        ...(p.housing_measured_c ? [{ label: "Housing, measured", y: p.housing_measured_c, color: "var(--chart-4)" }] : []),
        { label: "Winding, fitted model", y: p.winding_model_c, color: "var(--chart-1)" },
        { label: "Housing, fitted model", y: p.housing_model_c, color: "var(--chart-2)", dashed: true },
      ]}
    />
  );
}

/** The fitted thermal values per motor, how well they reproduce the log, and what it could not fix. */
export function MotorThermalFitView({ result }: { result: MotorThermalFit }) {
  const r = result.report;
  const v = VERDICT[r.verdict];
  const open = r.joints.filter((j) => j.reasons.length);
  const curves = r.joints.filter((j) => j.preview);
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Fitted motors</h3>
          <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
          {result.simulated_log ? <StatusBadge tone="unverified">simulated log</StatusBadge> : null}
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <div className="grid grid-3">
          <Stat label="Identified motors" value={`${r.identified_joints.length} of ${r.joints.length}`} />
          <Stat label="Log" value={duration(r.observation.duration_s)} hint={`${formatNumber(r.observation.sample_rate_hz)} Hz`} />
          <Stat label="Kept for the heat check" value={result.saved_joints.length ? result.saved_joints.join(", ") : "none"} hint={result.note} />
        </div>
        <table className="table" aria-label="Fitted thermal values per motor">
          <thead>
            <tr>
              <th>Joint</th>
              {THERMAL_VALUES.map(([key, name]) => (
                <th key={key}>
                  {name} ({UNIT[key]})
                </th>
              ))}
              <th>Misfit (on held-out parts)</th>
            </tr>
          </thead>
          <tbody>
            {r.joints.map((j) => (
              <tr key={j.joint}>
                <td>
                  {j.joint}
                  <div>
                    <StatusBadge tone={VERDICT[j.verdict].tone}>{VERDICT[j.verdict].label}</StatusBadge>
                  </div>
                </td>
                {THERMAL_VALUES.map(([key]) => {
                  const e = j.estimate?.[key];
                  return (
                    <td key={key} className="mono">
                      {!e ? "-" : `${formatNumber(e.value)}${!e.fitted ? "" : e.std === null ? " (not bounded)" : ` ± ${formatNumber(e.std)}`}`}
                      {e && !e.fitted ? <div className="muted">datasheet</div> : null}
                    </td>
                  );
                })}
                <td className="mono">
                  {j.fit_rms_k === undefined ? "-" : `${formatNumber(j.fit_rms_k)} K (${formatNumber(j.heldout_rms_k ?? 0)} K)`}
                  {j.validation?.rms_k != null ? <div className="muted">second log: {formatNumber(j.validation.rms_k)} K</div> : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {open.length ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">What the log could not fix</span>
            <ul className="muted" style={{ margin: 0 }}>
              {open.flatMap((j) =>
                j.reasons.map((m) => (
                  <li key={`${j.joint}-${m}`}>
                    <strong>{j.joint}</strong>: {m}
                  </li>
                )),
              )}
            </ul>
          </div>
        ) : null}
        {curves.map((j, i) => (
          <details key={j.joint} open={i === 0}>
            <summary>
              {j.joint}: measured against fitted, winding up to {whole(j.hottest_winding_c ?? 0)} °C
            </summary>
            <FitCurve row={j} />
          </details>
        ))}
        {result.known_answer?.joints.length ? (
          <details open>
            <summary>Against the true values of the simulated log</summary>
            <table className="table" aria-label="Fitted against true thermal values">
              <thead>
                <tr>
                  <th>Joint</th>
                  <th>Value</th>
                  <th>True</th>
                  <th>Fitted</th>
                  <th>Error</th>
                </tr>
              </thead>
              <tbody>
                {result.known_answer.joints.flatMap((j) =>
                  j.values.map((x) => (
                    <tr key={`${j.joint}-${x.name}`}>
                      <td>{j.joint}</td>
                      <td>
                        {NAME[x.name] ?? x.name} ({UNIT[x.name] ?? ""})
                      </td>
                      <td className="mono">{formatNumber(x.true)}</td>
                      <td className="mono">{formatNumber(x.fitted)}</td>
                      <td className="mono">{formatNumber(100 * x.relative_error)} %</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </details>
        ) : null}
        <Notes items={result.warnings} label="Warnings about the motor fit" />
        <div className="row">
          {result.motors_file ? <Download path={result.motors_file} label="Download the motors" /> : null}
          <Download path={result.report_file} label="Download the report" />
        </div>
        <EpistemicBanner>{r.epistemic_scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
