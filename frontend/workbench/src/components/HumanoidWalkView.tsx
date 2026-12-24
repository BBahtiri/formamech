import { useState } from "react";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import { type HumanoidWalk, type HumanoidWalkRun, downloadText, toCsv } from "../lib/robotics";
import { ControllerCodeLink } from "./ControllerCodeView";
import { MotorHeatLink } from "./MotorHeatLink";
import { MultiLineChart } from "./MultiLineChart";
import { PartHealthView } from "./PartHealthView";
import { PushStat } from "./PushStat";
import { RobotScene } from "./RobotScene";
import { RunSpeedStat } from "./RunSpeedStat";
import { soleLine } from "./SolePadView";
import { StateEstimateView } from "./StateEstimateView";

const pct = (v: number) => `${Math.round(v * 100)}%`;
const mm = (m: number) => formatNumber(m * 1000);

type Tone = "ok" | "fallback" | "refused";

/** What happened to a walk, in a few words, with the badge tone that goes with it. */
export function walkVerdict(run: HumanoidWalkRun): { label: string; tone: Tone; detail: string } {
  if (run.fell) return { label: "fell", tone: "refused", detail: `at ${formatNumber(run.fell.time_s)} s: ${run.fell.reason}` };
  if (run.stopped)
    return {
      label: "stopped and stood",
      tone: "fallback",
      detail: `before step ${run.stopped.before_step} at ${formatNumber(run.stopped.time_s)} s: ${run.stopped.reason}`,
    };
  return { label: "walked", tone: "ok", detail: `all ${run.steps_planned} steps in ${formatNumber(run.duration_s)} s` };
}

function RunOutcome({ title, run }: { title: string; run: HumanoidWalkRun }) {
  const v = walkVerdict(run);
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <strong>{title}</strong>
          <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
        </div>
        <Stat
          label="Steps and distance"
          value={<span className="mono">{`${run.steps_completed} of ${run.steps_planned} steps, ${mm(run.distance_m)} mm`}</span>}
          hint={v.detail}
        />
      </div>
    </Card>
  );
}

/**
 * The walk from above: the planned footholds as sole outlines, the CoM path the robot took and the
 * ZMP reference the plan put under the soles. Forward is to the right.
 */
export function FootstepMap({ walk }: { walk: HumanoidWalk }) {
  const run = walk.walk;
  // Sole outline of each foot around its centre, from its contact points (mm, foot frame).
  const outline: Record<string, { dx: [number, number]; dy: [number, number] }> = {};
  for (const foot of walk.feet) {
    const pts = walk.contact_points.filter((c) => c.link === foot).map((c) => c.point_mm);
    const xs = pts.map((p) => p[0] ?? 0);
    const ys = pts.map((p) => p[1] ?? 0);
    const cx = xs.reduce((a, b) => a + b, 0) / Math.max(xs.length, 1);
    const cy = ys.reduce((a, b) => a + b, 0) / Math.max(ys.length, 1);
    outline[foot] = { dx: [Math.min(...xs) - cx, Math.max(...xs) - cx], dy: [Math.min(...ys) - cy, Math.max(...ys) - cy] };
  }
  const soles: { foot: string; x: number; y: number; label: string; start: boolean }[] = [];
  const firsts = new Set<string>();
  for (const s of walk.plan.footsteps) {
    if (!firsts.has(s.foot)) {
      firsts.add(s.foot);
      soles.push({ foot: s.foot, x: s.from_mm[0] ?? 0, y: s.from_mm[1] ?? 0, label: "start", start: true });
    }
    soles.push({ foot: s.foot, x: s.to_mm[0] ?? 0, y: s.to_mm[1] ?? 0, label: `step ${s.step}`, start: false });
  }
  const com = run.series.com_m.map((p) => [(p[0] ?? 0) * 1000, (p[1] ?? 0) * 1000]);
  const zmp = run.series.zmp_ref_m.map((p) => [(p[0] ?? 0) * 1000, (p[1] ?? 0) * 1000]);
  const xs = [...soles.flatMap((s) => [s.x + (outline[s.foot]?.dx[0] ?? 0), s.x + (outline[s.foot]?.dx[1] ?? 0)]), ...com.map((p) => p[0] ?? 0)];
  const ys = [...soles.flatMap((s) => [s.y + (outline[s.foot]?.dy[0] ?? 0), s.y + (outline[s.foot]?.dy[1] ?? 0)]), ...com.map((p) => p[1] ?? 0)];
  const pad = 20;
  const x0 = Math.min(...xs) - pad;
  const x1 = Math.max(...xs) + pad;
  const y0 = Math.min(...ys) - pad;
  const y1 = Math.max(...ys) + pad;
  // World y points left, so the SVG's y (down) is minus world y.
  const path = (pts: number[][]) => pts.map((p, i) => `${i ? "L" : "M"}${(p[0] ?? 0).toFixed(2)} ${(-(p[1] ?? 0)).toFixed(2)}`).join(" ");
  return (
    <figure className="stack" style={{ margin: 0 }}>
      <svg
        role="img"
        aria-label={`The walk from above: ${walk.plan.footsteps.length} footholds, the centre of mass path and the ZMP reference`}
        viewBox={`${x0} ${-y1} ${x1 - x0} ${y1 - y0}`}
        style={{ width: "100%", maxHeight: 280, background: "var(--surface-1)", border: "1px solid var(--hairline)", borderRadius: 6 }}
        preserveAspectRatio="xMidYMid meet"
      >
        {soles.map((s, i) => {
          const o = outline[s.foot];
          if (!o) return null;
          return (
            <rect
              key={`${s.foot}-${i}`}
              x={s.x + o.dx[0]}
              y={-(s.y + o.dy[1])}
              width={o.dx[1] - o.dx[0]}
              height={o.dy[1] - o.dy[0]}
              fill="none"
              stroke={s.foot === walk.feet[0] ? "var(--chart-1)" : "var(--chart-4)"}
              strokeDasharray={s.start ? "4 3" : undefined}
              strokeWidth={1.5}
              vectorEffect="non-scaling-stroke"
            >
              <title>{`${s.foot}, ${s.label}`}</title>
            </rect>
          );
        })}
        <path d={path(zmp)} fill="none" stroke="var(--ink-subtle)" strokeDasharray="5 4" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
        <path d={path(com)} fill="none" stroke="var(--chart-2)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <figcaption className="muted">
        From above, forward to the right. Sole outlines at the planned footholds ({walk.feet[0]} and {walk.feet[1]}; dashed
        where they start), the planned ZMP (dashed grey) and the centre of mass the robot actually took (solid).
      </figcaption>
    </figure>
  );
}

/** control.humanoid_walk: did the humanoid walk its steps, and how. */
export function HumanoidWalkView({ walk }: { walk: HumanoidWalk }) {
  const run = walk.walk;
  const mj = walk.mujoco;
  const t = run.series.time_s;
  const verdict = walkVerdict(run);
  const frames = run.frames;
  const [frame, setFrame] = useState(frames.length - 1);
  const shown = frames[Math.min(frame, frames.length - 1)];
  const worstLanding = run.landings.reduce((m, l) => Math.max(m, l.landing_error_mm), 0);
  const frameLabel = (i: number) => {
    if (i === 0) return "start";
    if (i === frames.length - 1) return "end";
    const landing = run.landings[i - 1];
    return landing ? `step ${landing.step} down` : `${formatNumber(frames[i]?.time_s ?? 0)} s`;
  };
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Walk of {walk.robot}</h3>
          <StatusBadge tone={verdict.tone}>{verdict.label}</StatusBadge>
          {mj?.comparison ? (
            <StatusBadge tone={mj.comparison.same_verdict && mj.comparison.same_steps ? "ok" : "fallback"}>
              {mj.comparison.same_verdict && mj.comparison.same_steps ? "MuJoCo agrees" : "MuJoCo differs"}
            </StatusBadge>
          ) : null}
        </div>
        <div className="grid grid-3">
          <RunOutcome title="Native floor" run={run} />
          {mj ? <RunOutcome title="MuJoCo" run={mj} /> : null}
          <Card>
            <Stat
              label="Walking speed"
              value={<span className="mono">{`${formatNumber(run.mean_speed_m_s)} m/s`}</span>}
              hint={`${formatNumber(walk.gait.step_length_mm)} mm steps, ${formatNumber(walk.gait.single_support_s)} s on one foot and ${formatNumber(walk.gait.double_support_s)} s on both`}
            />
          </Card>
          <Card>
            <Stat
              label="Worst landing"
              value={<span className="mono">{`${formatNumber(worstLanding)} mm`}</span>}
              hint={`from the planned foothold; stance feet slid at most ${mm(run.peak_slip_m)} mm`}
            />
          </Card>
          <Card>
            <Stat
              label="Centre of mass off its plan"
              value={<span className="mono">{`${mm(run.peak_com_error_m)} mm`}</span>}
              hint={`at most, sideways and forward; CoM ${formatNumber(walk.plan.com_height_m * 1000)} mm high after a ${formatNumber(walk.crouch_mm)} mm knee bend`}
            />
          </Card>
          <Card>
            <Stat
              label="Most loaded joint"
              value={`${pct(run.peak_torque_utilisation)} of its effort limit`}
              hint={`${formatNumber(run.mass_kg)} kg robot${walk.payload ? `, carrying ${formatNumber(walk.payload.mass_kg)} kg on ${walk.payload.link}` : ""}`}
            />
          </Card>
          {walk.push ? <PushStat push={walk.push} /> : null}
          {run.real_time ? <RunSpeedStat speed={run.real_time} steps={run.qp.steps} /> : null}
          <Card>
            <Stat
              label="Balance QP per step"
              value={<span className="mono">{`${formatNumber(run.qp.mean_solve_ms)} ms`}</span>}
              hint={`slowest ${formatNumber(run.qp.max_solve_ms)} ms; ${run.qp.not_converged_steps} of ${run.qp.steps} steps not converged to tolerance; step ${formatNumber(walk.dt_s * 1000)} ms`}
            />
          </Card>
          {mj?.comparison ? (
            <Card>
              <Stat
                label="Gap to the MuJoCo walk"
                value={<span className="mono">{`${formatNumber(mj.comparison.distance_gap_mm)} mm`}</span>}
                hint={`in distance walked; the pelvis paths are up to ${formatNumber(mj.comparison.max_base_gap_mm)} mm apart; MuJoCo ${mj.plant_info?.mujoco_version ?? ""}`}
              />
            </Card>
          ) : null}
        </div>
        <FootstepMap walk={walk} />
        {shown ? (
          <div className="stack">
            <label className="row" style={{ gap: 8 }}>
              <span>Pose</span>
              <select value={frame} onChange={(e) => setFrame(Number(e.target.value))} aria-label="Pose of the robot to show">
                {frames.map((f, i) => (
                  <option key={f.time_s} value={i}>
                    {`${frameLabel(i)} (${formatNumber(f.time_s)} s)`}
                  </option>
                ))}
              </select>
            </label>
            <RobotScene
              drawing={shown.drawing}
              robotFile={walk.robot_file}
              modelSha={walk.robot_file_model_sha256 ?? walk.model_sha256}
              roles={Object.fromEntries(walk.feet.map((f) => [f, "contact" as const]))}
              markers={walk.plan.footsteps.map((s) => [s.to_mm[0] ?? 0, s.to_mm[1] ?? 0, 0])}
              label={`the robot at ${frameLabel(frame)}, with the planned footholds`}
            />
          </div>
        ) : null}
        <MultiLineChart
          ariaLabel="Sideways sway: centre of mass, capture point and planned ZMP over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Sideways position (mm)"
          series={[
            { label: "Planned ZMP", y: run.series.zmp_ref_m.map((p) => (p[1] ?? 0) * 1000), color: "var(--ink-subtle)", dashed: true },
            { label: "Centre of mass", y: run.series.com_m.map((p) => (p[1] ?? 0) * 1000), color: "var(--chart-2)" },
            { label: "Capture point", y: run.series.capture_point_m.map((p) => (p[1] ?? 0) * 1000), color: "var(--chart-5)" },
          ]}
        />
        <MultiLineChart
          ariaLabel="Height of each sole above the floor over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Sole height (mm)"
          series={walk.feet.map((foot, k) => ({
            label: foot,
            y: run.series.foot_height_m.map((row) => (row[k] ?? 0) * 1000),
            color: k === 0 ? "var(--chart-1)" : "var(--chart-4)",
          }))}
        />
        <MultiLineChart
          ariaLabel="Floor force on each foot over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Floor force on the foot (N)"
          series={walk.feet.map((foot, k) => ({
            label: foot,
            y: run.series.foot_normal_force_n.map((row) => row[k] ?? 0),
            color: k === 0 ? "var(--chart-1)" : "var(--chart-4)",
          }))}
          refs={[{ y: run.mass_kg * 9.80665, label: "weight", color: "var(--ink-subtle)" }]}
        />
        {walk.state_estimate ? <StateEstimateView estimate={walk.state_estimate} feet={walk.feet} /> : null}
        {walk.part_health ? <PartHealthView health={walk.part_health} /> : null}
        <p className="muted">
          Before each lift-off the step gate checks that the stance sole alone can steer the capture point back onto the plan,
          allowing the ZMP {formatNumber(walk.safety.gate_mm)} mm past the sole&apos;s edge; if not, the robot keeps the foot
          down and stands ({walk.safety.backup}). A run counts as a fall past {formatNumber(walk.fall_limits.max_tilt_deg)} deg
          of lean, {formatNumber(walk.fall_limits.max_slip_mm)} mm of stance-foot slip or the pelvis below{" "}
          {Math.round(walk.fall_limits.min_height_fraction * 100)}% of its height. Floor friction coefficient{" "}
          {formatNumber(walk.floor.friction_mu)} at {walk.contact_points.length} sole points.
          {walk.sole
            ? ` ${soleLine(walk.sole.pad, Number(walk.floor.native.peak_depth_mm ?? 0), "at most during the walk")}`
            : null}
        </p>
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "humanoid_walk.csv",
                toCsv([
                  { header: "t_s", values: t },
                  ...["x", "y", "z"].map((axis, k) => ({
                    header: `com_${axis}_mm`,
                    values: run.series.com_m.map((row) => (row[k] ?? 0) * 1000),
                  })),
                  ...["x", "y"].map((axis, k) => ({
                    header: `zmp_ref_${axis}_mm`,
                    values: run.series.zmp_ref_m.map((row) => (row[k] ?? 0) * 1000),
                  })),
                  ...["x", "y"].map((axis, k) => ({
                    header: `capture_point_${axis}_mm`,
                    values: run.series.capture_point_m.map((row) => (row[k] ?? 0) * 1000),
                  })),
                  ...walk.feet.map((foot, k) => ({
                    header: `${foot}_force_n`,
                    values: run.series.foot_normal_force_n.map((row) => row[k] ?? 0),
                  })),
                  ...walk.feet.map((foot, k) => ({
                    header: `${foot}_height_mm`,
                    values: run.series.foot_height_m.map((row) => (row[k] ?? 0) * 1000),
                  })),
                  { header: "tilt_deg", values: run.series.tilt_deg },
                  { header: "torque_utilisation", values: run.series.torque_utilisation },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={walk.receipt_sha256} />
        </div>
        <ControllerCodeLink controller={walk.controller} />
        <MotorHeatLink run={walk.joint_run} what="walking" />
        <EpistemicBanner>
          {walk.scope} Masses, inertias and limits come from the robot file, which FormaMech has not checked against the real
          robot.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
