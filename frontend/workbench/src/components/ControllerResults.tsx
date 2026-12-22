import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import {
  type ArmRun,
  type CoupledRollout,
  type MpcResult,
  type SlipSweep,
  type WrenchTrace,
  downloadText,
  summarize,
  timeAxis,
  toCsv,
  viewBounds,
} from "../lib/robotics";
import { MultiLineChart } from "./MultiLineChart";
import { RobotStepLink } from "./RobotStepLink";
import { Outcome } from "./SafetyExplorer";

export const isMpcResult = (r: unknown): r is MpcResult =>
  typeof r === "object" && r !== null && "closed_loop" in r;
export const isArmRun = (r: unknown): r is ArmRun =>
  typeof r === "object" && r !== null && "tip_error_mm" in r;
export const isWrenchTrace = (r: unknown): r is WrenchTrace =>
  typeof r === "object" && r !== null && "force_magnitude_n" in r;
export const isSlipSweep = (r: unknown): r is SlipSweep =>
  typeof r === "object" && r !== null && "max_slip_ratio" in r;
export const isCoupledRollout = (r: unknown): r is CoupledRollout =>
  typeof r === "object" && r !== null && "object_backend" in r && "tool_z_two_way_mm" in r;

/** MPC closed loop: did it reach the target, was it fast enough, and what did the filter do. */
export function MpcView({ result }: { result: MpcResult }) {
  const loop = result.closed_loop;
  const bare = result.closed_loop_unfiltered;
  const t = timeAxis(loop);
  const filtered = bare !== undefined;
  const target = loop.target_position;
  const summary = summarize(loop);
  const refs = [
    ...(target !== undefined ? [{ y: target, label: "target", color: "var(--accent)" }] : []),
    { y: loop.limit, label: "safe limit", color: "var(--danger)" },
  ];
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>MPC closed loop</h3>
          <StatusBadge tone={loop.within_control_period ? "ok" : "fallback"}>
            {loop.within_control_period ? "fast enough for real time" : "slower than the control period"}
          </StatusBadge>
        </div>
        <div className="grid grid-3">
          {bare ? <Outcome title="Without the filter" loop={bare} /> : null}
          <Outcome title={filtered ? "With the filter" : "Result"} loop={loop} />
          <Stat
            label="Distance from target at the end"
            value={loop.final_error !== undefined ? formatNumber(loop.final_error) : "n/a"}
            hint={target !== undefined && target > loop.limit ? "the target is past the safe limit" : undefined}
          />
          <Stat
            label="Slowest solve"
            value={loop.max_solve_ms !== undefined ? `${formatNumber(loop.max_solve_ms)} ms` : "n/a"}
            hint={`control period ${formatNumber(loop.control_period_ms ?? loop.dt_s * 1000)} ms`}
          />
          <Stat
            label="Planner converged"
            value={`${Math.round((loop.qp_converged_fraction ?? 0) * 100)}%`}
            hint="of the steps, within its iteration limit"
          />
          {filtered ? (
            <Stat label="Filter changed the command" value={`${summary.modifiedSteps} of ${summary.steps} steps`} />
          ) : null}
        </div>
        <MultiLineChart
          ariaLabel="Position over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Position"
          series={[
            { label: filtered ? "With the filter" : "Controlled", y: loop.position, color: "var(--chart-2)" },
            ...(bare ? [{ label: "Without the filter", y: bare.position, color: "var(--chart-3)", dashed: true }] : []),
          ]}
          refs={refs}
        />
        <MultiLineChart
          ariaLabel="Command over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Command"
          series={[
            { label: "Requested by the MPC", y: loop.u_nominal, color: "var(--chart-3)", dashed: true },
            { label: "Applied", y: loop.u_applied, color: "var(--chart-2)" },
          ]}
        />
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "mpc_run.csv",
                toCsv([
                  { header: "t_s", values: t },
                  { header: "position", values: loop.position },
                  { header: "velocity", values: loop.velocity },
                  { header: "command_requested", values: loop.u_nominal },
                  { header: "command_applied", values: loop.u_applied },
                  { header: "solve_ms", values: loop.solve_time_ms ?? [] },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
        </div>
        <p className="muted">
          The controller plans with {loop.assumed_uncertainty !== undefined ? formatNumber(loop.assumed_uncertainty) : "a nominal"}{" "}
          for the unknown, while the plant has {loop.true_uncertainty !== undefined ? formatNumber(loop.true_uncertainty) : "another value"}.
          The gap is what the filter protects against, so it only protects inside the range you give it.
        </p>
        <EpistemicBanner>
          A one-dimensional demonstration on a built-in plant. The planner and the filter are the real
          implementations, but this is not a safety case for a robot of your own.
        </EpistemicBanner>
      </div>
    </Card>
  );
}

const PLANES = [
  { id: "side", label: "Side view (x–z)", a: 0, b: 2 },
  { id: "front", label: "Front view (y–z)", a: 1, b: 2 },
] as const;

function ArmShape({ run, plane }: { run: ArmRun; plane: (typeof PLANES)[number] }) {
  const pick = (p: number[]): [number, number] => [p[plane.a] ?? 0, p[plane.b] ?? 0];
  const start = run.initial_shape_mm.map(pick);
  const end = run.final_shape_mm.map(pick);
  const target = pick(run.target_tip_mm);
  const obs = run.obstacle;
  const obsC = obs ? pick(obs.center_mm) : null;
  const pts: [number, number][] = [...start, ...end, target];
  if (obsC && obs) {
    pts.push([obsC[0] - obs.radius_mm, obsC[1] - obs.radius_mm], [obsC[0] + obs.radius_mm, obsC[1] + obs.radius_mm]);
  }
  const b = viewBounds(pts);
  const S = 240;
  const sx = (v: number) => ((v - b.x0) / (b.x1 - b.x0)) * S;
  const sy = (v: number) => S - ((v - b.y0) / (b.y1 - b.y0)) * S;
  const scale = S / (b.x1 - b.x0);
  const line = (ps: [number, number][]) => ps.map(([x, y], i) => `${i === 0 ? "M" : "L"}${sx(x)},${sy(y)}`).join(" ");
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label={`${plane.label} of the arm before and after`} style={{ width: "100%", maxWidth: 280, height: "auto", background: "var(--canvas)", border: "1px solid var(--hairline)", borderRadius: 8 }}>
        {obs && obsC ? (
          <>
            <circle cx={sx(obsC[0])} cy={sy(obsC[1])} r={obs.radius_mm * scale} fill="var(--danger-tint)" stroke="var(--danger)" />
            <circle cx={sx(obsC[0])} cy={sy(obsC[1])} r={(obs.radius_mm + obs.body_clearance_mm) * scale} fill="none" stroke="var(--danger)" strokeDasharray="3 3" />
          </>
        ) : null}
        <path d={line(start)} fill="none" stroke="var(--chart-3)" strokeWidth={2} strokeDasharray="5 4" />
        <path d={line(end)} fill="none" stroke="var(--chart-2)" strokeWidth={2.5} />
        {end.map(([x, y], i) => (
          <circle key={i} cx={sx(x)} cy={sy(y)} r={2.5} fill="var(--chart-2)" />
        ))}
        <path
          d={`M${sx(target[0]) - 6},${sy(target[1]) - 6} L${sx(target[0]) + 6},${sy(target[1]) + 6} M${sx(target[0]) - 6},${sy(target[1]) + 6} L${sx(target[0]) + 6},${sy(target[1]) - 6}`}
          stroke="var(--accent)"
          strokeWidth={2}
        />
      </svg>
      <figcaption className="muted">{plane.label}</figcaption>
    </figure>
  );
}

const TENDON_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--ink-muted)"];

/** The arm run: error shrinking, the tensions it used, and the shape before and after. */
export function ArmView({ run }: { run: ArmRun }) {
  const steps = run.tip_error_mm.map((_, i) => i);
  const minClear = run.min_obstacle_clearance_mm.filter((c): c is number => c !== null);
  const worst = minClear.length ? Math.min(...minClear) : null;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Tendon arm control</h3>
            <StatusBadge tone={run.reached ? "ok" : "fallback"}>
              {run.reached ? "reached the target" : "did not reach the target"}
            </StatusBadge>
            {run.obstacle ? (
              <StatusBadge tone={run.collided ? "refused" : "ok"}>{run.collided ? "touched the obstacle" : "kept clear"}</StatusBadge>
            ) : null}
          </div>
          <span className="muted mono">{formatNumber(run.mean_step_ms)} ms per update</span>
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat
              label="Tip error"
              value={`${formatNumber(run.tip_error_mm[0] ?? 0)} → ${formatNumber(run.tip_error_mm.at(-1) ?? 0)} mm`}
              hint={`goal: within ${formatNumber(run.tolerance_mm)} mm`}
            />
          </Card>
          <Card>
            <Stat
              label="Target"
              value={run.target_tip_mm.map((v) => formatNumber(v)).join(", ")}
              hint={run.target_source === "reachable_pose" ? "the tip of a pose this arm can reach" : "a position you gave"}
            />
          </Card>
          {worst !== null ? (
            <Card>
              <Stat
                label="Closest to the obstacle"
                value={`${formatNumber(worst)} mm`}
                hint={run.safety_filter_active ? "safety filter on" : "safety filter off"}
              />
            </Card>
          ) : null}
        </div>
        <div className="row" style={{ alignItems: "flex-start" }}>
          {PLANES.map((p) => (
            <ArmShape key={p.id} run={run} plane={p} />
          ))}
        </div>
        <p className="muted">Dashed: where the arm started. Solid: where it ended. Cross: the target.</p>
        <MultiLineChart
          ariaLabel="Tip error per iteration"
          x={steps}
          xLabel="Iteration"
          yLabel="Tip error (mm)"
          series={[{ label: "Tip error", y: run.tip_error_mm, color: "var(--chart-2)" }]}
          refs={[{ y: run.tolerance_mm, label: "goal", color: "var(--success)" }]}
        />
        <MultiLineChart
          ariaLabel="Tendon tensions per iteration"
          x={steps}
          xLabel="Iteration"
          yLabel="Tension (N)"
          series={[0, 1, 2, 3].map((j) => ({
            label: `Tendon ${j + 1}`,
            y: run.tensions_n.map((row) => row[j] ?? 0),
            color: TENDON_COLORS[j] ?? "var(--ink-muted)",
            dashed: j === 3,
          }))}
          refs={[{ y: run.max_tension_n, label: "limit", color: "var(--danger)" }]}
        />
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "tendon_arm_run.csv",
                toCsv([
                  { header: "iteration", values: steps },
                  { header: "tip_error_mm", values: run.tip_error_mm },
                  ...[0, 1, 2, 3].map((j) => ({
                    header: `tension_${j + 1}_n`,
                    values: run.tensions_n.map((row) => row[j] ?? 0),
                  })),
                  ...[0, 1, 2].map((j) => ({
                    header: `tip_${"xyz"[j]}_mm`,
                    values: run.tip_mm.map((row) => row[j] ?? 0),
                  })),
                  { header: "obstacle_clearance_mm", values: run.min_obstacle_clearance_mm },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={run.receipt_sha256} />
        </div>
        <EpistemicBanner>
          A numerical simulation of the arm model. The tensions are the controller's output on that model,
          and no real arm has been driven with them.
        </EpistemicBanner>
      </div>
    </Card>
  );
}

/** Per-taxel slip ratio as a grid: dark is far from slipping, red is at the friction limit. */
function SlipMap({ sweep }: { sweep: SlipSweep }) {
  const [rows, cols] = sweep.taxel_grid;
  const cell = 22;
  return (
    <figure style={{ margin: 0 }}>
      <svg
        viewBox={`0 0 ${rows * cell} ${cols * cell}`}
        role="img"
        aria-label="Slip ratio of each taxel at the largest shear"
        style={{ width: "100%", maxWidth: 220, height: "auto", border: "1px solid var(--hairline)", borderRadius: 6 }}
      >
        {sweep.taxel_slip_ratio.flatMap((row, i) =>
          row.map((v, j) => (
            <rect
              key={`${i}-${j}`}
              x={i * cell}
              y={(cols - 1 - j) * cell}
              width={cell - 1}
              height={cell - 1}
              fill={v >= 1 ? "var(--danger)" : "var(--accent)"}
              fillOpacity={Math.max(0.05, Math.min(v, 1))}
            >
              <title>{`taxel ${i + 1},${j + 1}: ${v.toFixed(2)} of the friction limit`}</title>
            </rect>
          )),
        )}
      </svg>
      <figcaption className="muted">Taxels at the largest shear. Red: at the friction limit.</figcaption>
    </figure>
  );
}

/** Slip sweep: how far the contact can be sheared, and where it lets go first. */
export function SlipView({ sweep }: { sweep: SlipSweep }) {
  const onset = sweep.slip_onset_shear_mm;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Slip onset</h3>
            <StatusBadge tone={onset === null ? "ok" : "fallback"}>
              {onset === null ? "no slip in this range" : "slips within this range"}
            </StatusBadge>
          </div>
          <span className="muted mono">friction coefficient {formatNumber(sweep.friction_mu)}</span>
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat
              label="Slip starts at a shear of"
              value={onset === null ? "not reached" : `${formatNumber(onset)} mm`}
              hint="first taxel at the Coulomb limit"
            />
          </Card>
          <Card>
            <Stat
              label="Friction margin at the largest shear"
              value={`${Math.round(sweep.friction_margin_at_max_shear * 100)}%`}
              hint={sweep.friction_margin_at_max_shear < 0 ? "negative: past the limit" : "room left before slip"}
            />
          </Card>
          <Card>
            <Stat
              label="Normal force at the end"
              value={`${formatNumber(sweep.normal_force_n.at(-1) ?? 0)} N`}
              hint={`tangential ${formatNumber(sweep.tangential_force_n.at(-1) ?? 0)} N`}
            />
          </Card>
        </div>
        <div className="row" style={{ alignItems: "flex-start" }}>
          <div style={{ flex: "1 1 360px" }}>
            <MultiLineChart
              ariaLabel="Worst slip ratio against shear"
              x={sweep.shear_mm}
              xLabel="Shear (mm)"
              yLabel="Worst tangential / limit"
              series={[{ label: "Worst taxel", y: sweep.max_slip_ratio, color: "var(--chart-2)" }]}
              refs={[{ y: 1, label: "slip", color: "var(--danger)" }]}
            />
          </div>
          <SlipMap sweep={sweep} />
        </div>
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "tactile_slip_sweep.csv",
                toCsv([
                  { header: "shear_mm", values: sweep.shear_mm },
                  { header: "max_slip_ratio", values: sweep.max_slip_ratio },
                  { header: "normal_force_n", values: sweep.normal_force_n },
                  { header: "tangential_force_n", values: sweep.tangential_force_n },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={sweep.receipt_sha256} />
        </div>
        <EpistemicBanner>
          The limit is the Coulomb friction of the contact model. It is a simulation of the pad you described,
          not a measurement of a real gripper, and real friction varies with surface and wear.
        </EpistemicBanner>
      </div>
    </Card>
  );
}

/** An imported simulator log: how hard the contact pushed, and for how long. */
export function WrenchTraceView({ trace, onUse }: { trace: WrenchTrace; onUse?: () => void }) {
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Imported contact log</h3>
            <StatusBadge tone="neutral">{trace.source_simulator}</StatusBadge>
            <span className="muted mono">{trace.body_name}</span>
          </div>
          <ReceiptChip sha={trace.trace_sha256} />
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat label="Peak force" value={`${formatNumber(trace.peak_force_n)} N`} />
          </Card>
          <Card>
            <Stat label="Peak torque" value={`${formatNumber(trace.peak_torque_n_mm)} N mm`} />
          </Card>
          <Card>
            <Stat
              label="Log length"
              value={`${formatNumber(trace.duration_s)} s`}
              hint={`${trace.sample_count} samples${trace.points_shown < trace.sample_count ? `, ${trace.points_shown} drawn` : ""}`}
            />
          </Card>
        </div>
        <MultiLineChart
          ariaLabel="Force magnitude over time"
          x={trace.times_s}
          xLabel="Time (s)"
          yLabel="Force (N)"
          series={[{ label: "Force magnitude", y: trace.force_magnitude_n, color: "var(--chart-2)" }]}
        />
        <MultiLineChart
          ariaLabel="Torque magnitude over time"
          x={trace.times_s}
          xLabel="Time (s)"
          yLabel="Torque (N mm)"
          series={[{ label: "Torque magnitude", y: trace.torque_magnitude_n_mm, color: "var(--chart-3)" }]}
        />
        <p>
          Next:{" "}
          <RobotStepLink capability="robotics.contact_log_check" {...(onUse ? { onClick: onUse } : {})}>
            check this log for slip and jams
          </RobotStepLink>
          {trace.has_commanded_position ? "" : ". It has no commanded position (x_cmd, y_cmd, z_cmd), so only slip can be told for sure"}.
        </p>
        <p className="muted">
          The peak is the load the contact saw. Use it to check a design against the loads it will meet, for
          example the force limit you give the MuJoCo and ROS 2 exports on the Deliver page.
        </p>
      </div>
    </Card>
  );
}

/** A tool pressing a lattice with one-way and two-way coupling: how much does feeding the reaction back matter. */
export function RolloutView({ rollout }: { rollout: CoupledRollout }) {
  const newton = rollout.object_backend === "newton";
  const depths = rollout.scenario.push_depths_mm;
  const unstable = rollout.warnings.length > 0;
  const sc = rollout.scenario;
  const part = sc.scene === "project_part";
  const edge = sc.surface_edge_length_mm;
  const point = sc.contact_point_mm ?? [];
  const scene = part
    ? `This is your part from ${sc.workspace_dir ?? "the project"}: a sphere pressing its ${sc.n_contact_nodes ?? 0} upward-facing surface nodes ` +
      `${point.length >= 2 ? `at x = ${formatNumber(point[0] ?? 0)}, y = ${formatNumber(point[1] ?? 0)} mm ` : ""}with the lowest ${sc.n_fixed_nodes ?? 0} nodes clamped, ` +
      `on ${sc.n_tets} linear tetrahedra with E = ${formatNumber(sc.youngs_modulus_mpa ?? 0)} MPa and Poisson ratio ${formatNumber(sc.poisson_ratio ?? 0)}, ` +
      "the material you typed here, since the mesh does not store one. A coarse linear mesh is a crude model of a real part."
    : `This is a built-in test scene: a sphere pressing a clamped ${(sc.grid_nodes ?? []).join(" x ")} node lattice of ${sc.n_tets} tetrahedra, not your part.`;
  const newtonLimit = part
    ? `the run is only stable while the deepest push stays shallower than the surface element length${edge ? ` (${formatNumber(edge)} mm here)` : ""}.`
    : "the run is only stable while the deepest push stays shallower than the node spacing.";
  const csv = () =>
    downloadText(
      "coupled-rollout.csv",
      toCsv([
        { header: "time_s", values: rollout.times_s },
        { header: "tool_z_command_mm_deepest", values: rollout.tool_z_command_mm },
        { header: "tool_z_two_way_mm_deepest", values: rollout.tool_z_two_way_mm },
        { header: "tool_shortfall_mean_mm", values: rollout.tool_divergence_mean_mm },
        { header: "tool_shortfall_max_mm", values: rollout.tool_divergence_max_mm },
        { header: "object_difference_mean_mm", values: rollout.object_divergence_mean_mm },
        { header: "object_difference_max_mm", values: rollout.object_divergence_max_mm },
      ]),
    );
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Tool and object, coupled</h3>
            <StatusBadge tone={newton ? "ok" : "fallback"}>{newton ? "Newton solver" : "built-in stand-in"}</StatusBadge>
          </div>
          <ReceiptChip sha={rollout.receipt_sha256} />
        </div>
        {unstable ? (
          <div className="banner" role="alert">
            {rollout.warnings.map((w) => (
              <span key={w}>{w}</span>
            ))}
          </div>
        ) : null}
        <div className="grid grid-3">
          <Stat
            label="Largest tool shortfall"
            value={`${formatNumber(rollout.max_tool_divergence_mm)} mm`}
            hint="how far short of the command the tool stops once the object pushes back"
          />
          <Stat
            label="Object difference, one-way vs two-way"
            value={`${formatNumber(rollout.mean_object_divergence_mm)} mm`}
            hint="mean over nodes, environments and steps"
          />
          <Stat
            label="Throughput"
            value={`${formatNumber(rollout.env_steps_per_second)} steps/s`}
            hint={`${rollout.batch_size} environments x ${rollout.steps} steps on ${rollout.device} in ${formatNumber(rollout.total_wall_time_s)} s`}
          />
        </div>
        <MultiLineChart
          ariaLabel="Tool height, commanded and reached"
          x={rollout.times_s}
          xLabel="Time (s)"
          yLabel="Tool height (mm)"
          series={[
            { label: "Commanded", y: rollout.tool_z_command_mm, color: "var(--chart-1)", dashed: true },
            { label: "Reached with two-way coupling", y: rollout.tool_z_two_way_mm, color: "var(--chart-2)" },
          ]}
        />
        <MultiLineChart
          ariaLabel="Tool shortfall over time"
          x={rollout.times_s}
          xLabel="Time (s)"
          yLabel="Tool shortfall (mm)"
          series={[
            { label: "Mean over environments", y: rollout.tool_divergence_mean_mm, color: "var(--chart-2)" },
            { label: "Worst environment", y: rollout.tool_divergence_max_mm, color: "var(--chart-3)" },
          ]}
        />
        {depths.length > 1 && rollout.peak_reaction_force_n_per_env.length === depths.length ? (
          <MultiLineChart
            ariaLabel="Peak reaction force against push depth"
            x={depths}
            xLabel="Push depth (mm)"
            yLabel="Peak reaction force (N)"
            series={[{ label: "Peak reaction force", y: rollout.peak_reaction_force_n_per_env, color: "var(--chart-2)" }]}
          />
        ) : null}
        <div className="row">
          <Button variant="secondary" onClick={csv}>
            Download CSV
          </Button>
        </div>
        <EpistemicBanner>
          {scene}
          {" "}
          {rollout.object_model} moves the object, and the contact is a penalty force. It shows how much the coupling
          matters for a controller, in simulation only.
          {newton ? ` Newton ran on this machine; ${newtonLimit}` : " The stand-in is a spring-damper, so install the Newton plugin for an elastic solid."}
        </EpistemicBanner>
      </div>
    </Card>
  );
}
