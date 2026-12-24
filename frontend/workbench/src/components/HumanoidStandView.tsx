import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import { type HumanoidStand, type HumanoidStandRun, downloadText, toCsv } from "../lib/robotics";
import { ControllerCodeLink } from "./ControllerCodeView";
import { PartHealthView } from "./PartHealthView";
import { MotorHeatLink } from "./MotorHeatLink";
import { MultiLineChart } from "./MultiLineChart";
import { RobotScene } from "./RobotScene";
import { RunSpeedStat } from "./RunSpeedStat";
import { soleLine } from "./SolePadView";

const pct = (v: number) => `${Math.round(v * 100)}%`;
const mm = (m: number) => formatNumber(m * 1000);

const RUN_TITLE: Record<string, string> = {
  balance: "Balance controller",
  stiff_hold: "Stiff hold",
  mujoco: "Balance controller in MuJoCo",
};

function outcome(run: HumanoidStandRun): string {
  return run.stood ? `stood for ${formatNumber(run.duration_s)} s` : `fell at ${formatNumber(run.fell?.time_s ?? 0)} s`;
}

function RunOutcome({ title, run }: { title: string; run: HumanoidStandRun }) {
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <strong>{title}</strong>
          <StatusBadge tone={run.stood ? "ok" : "refused"}>{run.stood ? "stood" : "fell"}</StatusBadge>
        </div>
        <Stat
          label="Outcome"
          value={outcome(run)}
          hint={run.fell ? run.fell.reason : `final lean ${formatNumber(run.final_tilt_deg)} deg, foot slip ${mm(run.peak_slip_m)} mm`}
        />
      </div>
    </Card>
  );
}

function marginText(m: number | null): string {
  if (m === null) return "both feet left the floor";
  return m >= 0 ? `${mm(m)} mm inside the feet` : `${mm(-m)} mm outside the feet`;
}

/** Numbers that are not null, or null when one is missing (a chart then is not drawn). */
function complete(values: (number | null)[]): number[] | null {
  return values.every((v) => v !== null) ? (values as number[]) : null;
}

/** control.humanoid_stand: did the humanoid keep its balance, how, and what the baseline did. */
export function HumanoidStandView({ stand }: { stand: HumanoidStand }) {
  const bal = stand.balance;
  const stiff = stand.stiff_hold;
  const mj = stand.mujoco;
  const t = bal.series.time_s;
  const margin = complete(bal.series.support_margin_m);
  const stiffMargin = stiff ? complete(stiff.series.support_margin_m) : null;
  const lastCom = bal.series.com_m[bal.series.com_m.length - 1];
  const push = stand.push;
  const runs: [string, HumanoidStandRun][] = [["balance", bal]];
  if (stiff) runs.push(["stiff_hold", stiff]);
  if (mj) runs.push(["mujoco", mj]);
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Standing balance of {stand.robot}</h3>
          <StatusBadge tone={bal.stood ? "ok" : "refused"}>{bal.stood ? "kept its balance" : "fell"}</StatusBadge>
          {stiff ? (
            <StatusBadge tone={stiff.stood ? "ok" : "fallback"}>{stiff.stood ? "stiff hold stood too" : "stiff hold fell"}</StatusBadge>
          ) : null}
          {mj?.comparison ? (
            <StatusBadge tone={mj.comparison.same_verdict ? "ok" : "fallback"}>
              {mj.comparison.same_verdict ? "MuJoCo agrees" : "MuJoCo differs"}
            </StatusBadge>
          ) : null}
        </div>
        <div className="grid grid-3">
          {runs.map(([key, run]) => (
            <RunOutcome key={key} title={RUN_TITLE[key] ?? key} run={run} />
          ))}
          <Card>
            <Stat
              label="Closest the centre of mass came to the edge of the feet"
              value={marginText(bal.min_support_margin_m)}
              hint={`${
                bal.min_support_margin_m !== null && bal.min_support_margin_m < 0
                  ? "outside the feet only its momentum carries it, as in a push; "
                  : ""
              }${stiff ? `stiff hold: ${marginText(stiff.min_support_margin_m)}` : "measured from the floor points the feet touch"}`}
            />
          </Card>
          <Card>
            <Stat
              label="Most loaded joint"
              value={`${pct(bal.peak_torque_utilisation)} of its effort limit`}
              hint={`peak over the run; ${formatNumber(bal.mass_kg)} kg robot on ${stand.feet.length} feet${stand.payload ? `, carrying ${formatNumber(stand.payload.mass_kg)} kg on ${stand.payload.link}` : ""}`}
            />
          </Card>
          {push ? (
            <Card>
              <Stat
                label="Push"
                value={<span className="mono">{`${formatNumber(Math.hypot(...push.force_n))} N for ${formatNumber(push.duration_s)} s`}</span>}
                hint={`on ${push.link} at ${formatNumber(push.start_s)} s; impulse ${formatNumber(push.impulse_n_s)} N s`}
              />
            </Card>
          ) : null}
          {bal.real_time ? <RunSpeedStat speed={bal.real_time} steps={bal.steps_run} /> : null}
          {bal.qp ? (
            <Card>
              <Stat
                label="Balance QP per step"
                value={<span className="mono">{`${formatNumber(bal.qp.mean_solve_ms)} ms`}</span>}
                hint={`slowest ${formatNumber(bal.qp.max_solve_ms)} ms; ${bal.qp.not_converged_steps} of ${bal.qp.steps} steps not converged to tolerance; step ${formatNumber(stand.dt_s * 1000)} ms`}
              />
            </Card>
          ) : null}
          {mj?.comparison ? (
            <Card>
              <Stat
                label="Gap to the MuJoCo run"
                value={<span className="mono">{`${formatNumber(mj.comparison.max_base_gap_mm)} mm`}</span>}
                hint={`largest distance between the two pelvis paths; lean differs by up to ${formatNumber(mj.comparison.max_tilt_gap_deg)} deg; MuJoCo ${mj.plant_info?.mujoco_version ?? ""}`}
              />
            </Card>
          ) : null}
        </div>
        <RobotScene
          drawing={bal.final_drawing}
          robotFile={stand.robot_file}
          modelSha={stand.robot_file_model_sha256 ?? stand.model_sha256}
          roles={Object.fromEntries(stand.feet.map((f) => [f, "contact" as const]))}
          markers={lastCom ? [lastCom.map((v) => v * 1000)] : []}
          label="the robot at the end of the balance run, with its centre of mass"
        />
        <MultiLineChart
          ariaLabel="Lean of the pelvis over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Lean of the pelvis (deg)"
          series={[
            { label: "Balance controller", y: bal.series.tilt_deg, color: "var(--chart-2)" },
            ...(stiff ? [{ label: "Stiff hold", y: stiff.series.tilt_deg, color: "var(--chart-3)", dashed: true }] : []),
            ...(mj ? [{ label: "Balance in MuJoCo", y: mj.series.tilt_deg, color: "var(--chart-5)", dashed: true }] : []),
          ]}
        />
        {margin ? (
          <MultiLineChart
            ariaLabel="Centre of mass inside the support polygon over time"
            x={t}
            xLabel="Time (s)"
            yLabel="CoM inside the feet (mm)"
            series={[
              { label: "Balance controller", y: margin.map((v) => v * 1000), color: "var(--chart-2)" },
              ...(stiffMargin ? [{ label: "Stiff hold", y: stiffMargin.map((v) => v * 1000), color: "var(--chart-3)", dashed: true }] : []),
            ]}
            refs={[{ y: 0, label: "edge of the feet", color: "var(--danger)" }]}
          />
        ) : (
          <p className="muted">Both feet left the floor for a moment, so there is no support polygon to chart.</p>
        )}
        <MultiLineChart
          ariaLabel="Floor force on each foot over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Floor force on the foot (N)"
          series={stand.feet.map((foot, k) => ({
            label: foot,
            y: bal.series.foot_normal_force_n.map((row) => row[k] ?? 0),
            color: k === 0 ? "var(--chart-1)" : "var(--chart-4)",
          }))}
          refs={[{ y: bal.mass_kg * 9.80665, label: "weight", color: "var(--ink-subtle)" }]}
        />
        <p className="muted">
          A run counts as a fall past {formatNumber(stand.fall_limits.max_tilt_deg)} deg of lean, a foot rolled past{" "}
          {formatNumber(stand.fall_limits.max_foot_tilt_deg)} deg, {formatNumber(stand.fall_limits.max_slip_mm)} mm of slip, or the
          pelvis below {Math.round(stand.fall_limits.min_height_fraction * 100)}% of its height.
          {stand.floor.sole ? ` ${soleLine(stand.floor.sole.pad, stand.floor.sole.standing_sink_mm, "standing")}` : null}
        </p>
        {push ? (
          <p className="muted">
            The push acts from {formatNumber(push.start_s)} s to {formatNumber(push.start_s + push.duration_s)} s. Floor contact
            at {stand.contact_points.length} points under the feet, friction coefficient {formatNumber(stand.floor.friction_mu)}.
          </p>
        ) : null}
        {stand.part_health ? <PartHealthView health={stand.part_health} /> : null}
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "humanoid_stand.csv",
                toCsv([
                  { header: "t_s", values: t },
                  { header: "tilt_deg", values: bal.series.tilt_deg },
                  { header: "support_margin_mm", values: bal.series.support_margin_m.map((v) => (v === null ? Number.NaN : v * 1000)) },
                  ...["x", "y", "z"].map((axis, k) => ({
                    header: `com_${axis}_mm`,
                    values: bal.series.com_m.map((row) => (row[k] ?? 0) * 1000),
                  })),
                  ...stand.feet.map((foot, k) => ({
                    header: `${foot}_force_n`,
                    values: bal.series.foot_normal_force_n.map((row) => row[k] ?? 0),
                  })),
                  { header: "slip_mm", values: bal.series.slip_m.map((v) => v * 1000) },
                  { header: "stiff_hold_tilt_deg", values: stiff?.series.tilt_deg ?? [] },
                  { header: "mujoco_tilt_deg", values: mj?.series.tilt_deg ?? [] },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={stand.receipt_sha256} />
        </div>
        <ControllerCodeLink controller={stand.controller} />
        <MotorHeatLink run={stand.joint_run} what="standing" />
        <EpistemicBanner>
          {stand.scope} Masses, inertias and limits come from the robot file, which FormaMech has not checked against the real
          robot.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
