import { api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import {
  type DriveRow,
  type FittedValue,
  JOINT_COLORS,
  type JointDrivesFit,
  type JointExcitation,
  type JointFitRow,
  type SimulatedJointLog,
  VERDICT,
} from "../lib/jointDrives";
import { formatNumber } from "../lib/run";
import { MultiLineChart } from "./MultiLineChart";

const list = (v: number[]) => v.map((x) => formatNumber(x)).join(", ");

function Download({ path, label }: { path: string; label: string }) {
  return (
    <Button variant="tertiary" onClick={() => void api.downloadArtifact(path)}>
      {label}
    </Button>
  );
}

function plusMinus(v: FittedValue | undefined, unit?: string) {
  if (!v) return <span className="muted">-</span>;
  return (
    <span className="mono">
      {formatNumber(v.value)}
      {v.std === null ? " (not bounded)" : ` ± ${formatNumber(v.std)}`} {unit ?? v.unit}
    </span>
  );
}

/** The planned identification run: what each joint does, and what to log. */
export function JointExcitationView({ result }: { result: JointExcitation }) {
  const p = result.preview;
  const unit = result.joints[0]?.unit ?? "deg";
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Identification run</h3>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <div className="grid grid-3">
          <Stat label="Duration" value={`${formatNumber(result.duration_s)} s`} hint={`${result.settings.periods} periods of ${formatNumber(result.settings.period_s)} s, faded in and out`} />
          <Stat label="Sample rate" value={`${formatNumber(result.settings.sample_rate_hz)} Hz`} hint={`${formatNumber(result.samples)} samples`} />
          <Stat
            label="Unloaded joints"
            value={result.settings.unload_joints.length ? result.settings.unload_joints.join(", ") : "none"}
            hint="centred where gravity hardly loads them"
          />
        </div>
        <MultiLineChart
          ariaLabel="Planned joint positions over time"
          x={p.time_s}
          xLabel="Time (s)"
          yLabel={`Position (${unit})`}
          series={result.joint_names.map((j, k) => ({
            label: j,
            y: p.values[k] ?? [],
            color: JOINT_COLORS[k % JOINT_COLORS.length] ?? "var(--ink-muted)",
            dashed: k >= JOINT_COLORS.length - 1,
          }))}
        />
        <table className="table" aria-label="Planned motion per joint">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Centre</th>
              <th>Amplitude</th>
              <th>Peak speed (limit)</th>
              <th>Frequencies</th>
              <th>Gravity torque</th>
            </tr>
          </thead>
          <tbody>
            {result.joints.map((j) => (
              <tr key={j.joint}>
                <td>
                  {j.joint}
                  {j.unloaded ? <div className="muted">unloaded</div> : null}
                </td>
                <td className="mono">
                  {formatNumber(j.centre)} {j.unit}
                </td>
                <td className="mono">
                  ± {formatNumber(j.amplitude)} {j.unit}
                </td>
                <td className="mono">
                  {formatNumber(j.peak_speed)}
                  {j.speed_limit === null ? "" : ` (${formatNumber(j.speed_limit)})`} {j.unit}/s
                </td>
                <td className="mono">{list(j.frequencies_hz)} Hz</td>
                <td>
                  <span className="mono">
                    {list(j.gravity_torque_range)} {j.torque_unit}
                  </span>
                  <div className="muted">{j.gravity_crosses_zero ? "crosses zero" : "one sign only"}</div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="banner" role="note">
          <span className="eyebrow">What to log</span>
          <span>{result.how_to_record}</span>
        </div>
        <div className="row">
          <span className="mono muted">{result.excitation_file}</span>
          <Download path={result.excitation_file} label="Download the trajectory" />
        </div>
        <EpistemicBanner>Planned inside the joint and speed limits only; check the path is clear of the robot&apos;s surroundings before running it.</EpistemicBanner>
      </div>
    </Card>
  );
}

function DriveTable({ drives, label }: { drives: DriveRow[]; label: string }) {
  return (
    <table className="table" aria-label={label}>
      <thead>
        <tr>
          <th>Joint</th>
          <th>Rotor inertia</th>
          <th>Friction (Coulomb, static, viscous)</th>
          <th>Transmission</th>
        </tr>
      </thead>
      <tbody>
        {drives.map((d) => (
          <tr key={d.joint}>
            <td>{d.joint}</td>
            <td className="mono">{formatNumber(d.rotor_inertia_kgm2)} kg m²</td>
            <td className="mono">
              {formatNumber(d.coulomb_nm)}, {formatNumber(d.static_nm)} {d.torque_unit}; {formatNumber(d.viscous_nms)} {d.torque_unit} s/rad
            </td>
            <td>
              {d.compliance ? (
                <>
                  {d.compliance.kind.replace("_", " ")}
                  <div className="mono muted">
                    k {list(d.compliance.stiffness_nm_per_rad)} N m/rad
                    {d.compliance.knee_torques_nm.length ? `, knees ${list(d.compliance.knee_torques_nm)} N m` : ""}
                  </div>
                </>
              ) : (
                <span className="muted">rigid</span>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** A log simulated with known drives, to try the fit before hardware time. */
export function SimulatedJointLogView({ result }: { result: SimulatedJointLog }) {
  const p = result.torque_preview;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Simulated log</h3>
          <StatusBadge tone="unverified">simulated, not measured</StatusBadge>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <div className="grid grid-3">
          <Stat label="Run" value={`${formatNumber(result.duration_s)} s`} hint={`${formatNumber(result.samples)} samples`} />
          <Stat label="Drives" value={result.drives_source === "example" ? "made-up example" : "from a file"} hint={result.drives_file} />
          <Stat label="Compute time" value={`${formatNumber(result.wall_time_s)} s`} />
        </div>
        <MultiLineChart
          ariaLabel="Drive torque over the simulated run"
          x={p.time_s}
          xLabel="Time (s)"
          yLabel="Drive torque (N m or N)"
          series={result.joint_names.map((j, k) => ({
            label: j,
            y: p.values[k] ?? [],
            color: JOINT_COLORS[k % JOINT_COLORS.length] ?? "var(--ink-muted)",
            dashed: k >= JOINT_COLORS.length - 1,
          }))}
        />
        <DriveTable drives={result.drives} label="The drives the log was simulated with" />
        <p className="muted">
          Tracking error at most{" "}
          {result.tracking.map((t, i) => (
            <span key={t.joint}>
              {i ? ", " : ""}
              {t.joint} <span className="mono">{formatNumber(t.max_error)} {t.unit}</span>
            </span>
          ))}
          . Noise: link encoder <span className="mono">{formatNumber(result.noise.encoder_rad)} rad</span>, motor encoder{" "}
          <span className="mono">{formatNumber(result.noise.motor_encoder_rad)} rad</span>, torque{" "}
          <span className="mono">{formatNumber(result.noise.torque_nm)} N m</span>.
        </p>
        <div className="row">
          <span className="mono muted">{result.log_file}</span>
          <Download path={result.log_file} label="Download the log" />
        </div>
        <EpistemicBanner>{result.epistemic_scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

function transmission(row: JointFitRow) {
  const c = row.compliance;
  if (!c) return <span className="muted">{row.compliance === null ? "rigid (no motor encoder)" : "-"}</span>;
  const e = c.estimate;
  return (
    <>
      {c.selected}
      <div className="mono muted">
        k {e.stiffness_nm_per_rad.map((k) => `${formatNumber(k.value)}${k.std === null ? "" : ` ± ${formatNumber(k.std)}`}`).join(", ")} N m/rad
        {e.knee_torques_nm?.length ? `, knees ${list(e.knee_torques_nm)} N m` : ""}
        {e.backlash_rad > 0 ? `, free play ${formatNumber(e.backlash_rad)} rad` : ""}
      </div>
    </>
  );
}

/** The fitted drives per joint, with what the log could not fix and what was written back. */
export function JointDrivesFitView({ result }: { result: JointDrivesFit }) {
  const r = result.report;
  const v = VERDICT[r.verdict];
  const reasons = r.joints.filter((j) => j.reasons.length);
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Fitted drives</h3>
          <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <div className="grid grid-3">
          <Stat label="Identified joints" value={`${r.identified_joints.length} of ${r.joints.length}`} />
          <Stat label="Log" value={`${formatNumber(r.observation.duration_s)} s`} hint={`${formatNumber(r.observation.sample_rate_hz)} Hz`} />
          <Stat
            label="Robot updated"
            value={result.applied ? `${result.applied.joints.length} joints` : "no"}
            hint={result.applied ? "rotor inertia and friction written" : "nothing identified, or not asked"}
          />
        </div>
        <table className="table" aria-label="Fitted drive per joint">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Rotor inertia</th>
              <th>Viscous friction</th>
              <th>Coulomb friction</th>
              <th>Transmission</th>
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
                  {j.friction ? <div className="muted">{j.friction.selected}</div> : null}
                </td>
                <td>{plusMinus(j.friction?.estimate.rotor_inertia_kgm2, "kg m²")}</td>
                <td>{plusMinus(j.friction?.estimate.viscous_nms)}</td>
                <td>{plusMinus(j.friction?.estimate.coulomb_nm)}</td>
                <td>{transmission(j)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {reasons.length ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">What the log could not fix</span>
            <ul className="muted" style={{ margin: 0 }}>
              {reasons.flatMap((j) =>
                j.reasons.map((m) => (
                  <li key={`${j.joint}-${m}`}>
                    <strong>{j.joint}</strong>: {m}
                  </li>
                )),
              )}
            </ul>
          </div>
        ) : null}
        {result.known_answer ? (
          <details open>
            <summary>Against the true values of the simulated log</summary>
            <table className="table" aria-label="Fitted against true drive values">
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
                      <td>{x.name}</td>
                      <td className="mono">{formatNumber(x.true)}</td>
                      <td className="mono">{formatNumber(x.fitted)}</td>
                      <td className="mono">{x.relative_error === null ? "-" : `${formatNumber(100 * x.relative_error)} %`}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </details>
        ) : null}
        {result.applied ? (
          <div className="banner" role="status">
            <span className="eyebrow">Written into the robot</span>
            <span>
              {result.applied.joints.join(", ")}: {result.applied.what}
            </span>
          </div>
        ) : null}
        <div className="row">
          {result.drives_file ? <Download path={result.drives_file} label="Download the drives" /> : null}
          <Download path={result.report_file} label="Download the report" />
        </div>
        <EpistemicBanner>{r.epistemic_scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
