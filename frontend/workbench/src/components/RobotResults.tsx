import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import {
  type RobotDrawing,
  type RobotImport,
  type RobotLoop,
  type RobotMount,
  type RobotMpc,
  type RobotPose,
  type RobotReach,
  type RobotSelfCollision,
  downloadText,
  projectSegments,
  toCsv,
  viewBounds,
} from "../lib/robotics";
import { MultiLineChart } from "./MultiLineChart";

const JOINT_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)", "var(--ink-muted)"];
const jointColor = (k: number) => JOINT_COLORS[k % JOINT_COLORS.length] ?? "var(--ink-muted)";
const mm3 = (v: number[]) => v.map((x) => formatNumber(x)).join(", ");

const PLANES = [
  { id: "side", label: "Side view (x–z)", a: 0, b: 2 },
  { id: "top", label: "Top view (x–y)", a: 0, b: 1 },
] as const;
type Plane = (typeof PLANES)[number];

export interface FigureLayer {
  drawing: RobotDrawing;
  /** "ghost" is the start pose (dashed), "pose" the pose that matters. */
  style: "ghost" | "pose";
}

/**
 * The robot as a stick figure in two views: joint segments between link origins, drawn to scale.
 * Optional target cross, keep-out sphere and floor line share the same scale, so a clearance can be
 * judged by eye.
 */
export function RobotFigure({
  layers,
  target,
  sphere,
  floorZ,
  label,
}: {
  layers: FigureLayer[];
  target?: number[] | null;
  sphere?: { center_mm: number[]; radius_mm: number; body_clearance_mm?: number } | null;
  floorZ?: number | null;
  label: string;
}) {
  return (
    <div className="row" style={{ alignItems: "flex-start" }}>
      {PLANES.map((p) => (
        <RobotPlane key={p.id} plane={p} layers={layers} target={target} sphere={sphere} floorZ={floorZ} label={label} />
      ))}
    </div>
  );
}

function RobotPlane({
  plane,
  layers,
  target,
  sphere,
  floorZ,
  label,
}: {
  plane: Plane;
  layers: FigureLayer[];
  target?: number[] | null | undefined;
  sphere?: { center_mm: number[]; radius_mm: number; body_clearance_mm?: number } | null | undefined;
  floorZ?: number | null | undefined;
  label: string;
}) {
  const projected = layers.map((l) => ({ style: l.style, segs: projectSegments(l.drawing, plane.a, plane.b) }));
  const pick = (p: number[]): [number, number] => [p[plane.a] ?? 0, p[plane.b] ?? 0];
  const pts: [number, number][] = projected.flatMap((l) => l.segs.flat());
  const t = target ? pick(target) : null;
  if (t) pts.push(t);
  const c = sphere ? pick(sphere.center_mm) : null;
  if (c && sphere) pts.push([c[0] - sphere.radius_mm, c[1] - sphere.radius_mm], [c[0] + sphere.radius_mm, c[1] + sphere.radius_mm]);
  const showFloor = floorZ !== null && floorZ !== undefined && plane.b === 2;
  if (showFloor) pts.push([pts[0]?.[0] ?? 0, floorZ]);
  if (pts.length === 0) return null;
  const b = viewBounds(pts);
  const S = 260;
  const sx = (v: number) => ((v - b.x0) / (b.x1 - b.x0)) * S;
  const sy = (v: number) => S - ((v - b.y0) / (b.y1 - b.y0)) * S;
  const scale = S / (b.x1 - b.x0);
  return (
    <figure style={{ margin: 0 }}>
      <svg
        viewBox={`0 0 ${S} ${S}`}
        role="img"
        aria-label={`${plane.label}: ${label}`}
        style={{ width: "100%", maxWidth: 300, height: "auto", background: "var(--canvas)", border: "1px solid var(--hairline)", borderRadius: 8 }}
      >
        {showFloor ? (
          <>
            <rect x={0} y={sy(floorZ)} width={S} height={Math.max(0, S - sy(floorZ))} fill="var(--danger-tint)" />
            <line x1={0} x2={S} y1={sy(floorZ)} y2={sy(floorZ)} stroke="var(--danger)" />
          </>
        ) : null}
        {c && sphere ? (
          <>
            <circle cx={sx(c[0])} cy={sy(c[1])} r={sphere.radius_mm * scale} fill="var(--danger-tint)" stroke="var(--danger)" />
            {sphere.body_clearance_mm ? (
              <circle
                cx={sx(c[0])}
                cy={sy(c[1])}
                r={(sphere.radius_mm + sphere.body_clearance_mm) * scale}
                fill="none"
                stroke="var(--danger)"
                strokeDasharray="3 3"
              />
            ) : null}
          </>
        ) : null}
        {projected.map((l, li) => (
          <g key={li}>
            {l.segs.map(([p, q], si) => (
              <line
                key={si}
                x1={sx(p?.[0] ?? 0)}
                y1={sy(p?.[1] ?? 0)}
                x2={sx(q?.[0] ?? 0)}
                y2={sy(q?.[1] ?? 0)}
                stroke={l.style === "ghost" ? "var(--chart-3)" : "var(--chart-2)"}
                strokeWidth={l.style === "ghost" ? 2 : 3}
                strokeDasharray={l.style === "ghost" ? "5 4" : undefined}
                strokeLinecap="round"
              />
            ))}
            {l.style === "pose"
              ? l.segs.map(([, q], si) => <circle key={si} cx={sx(q?.[0] ?? 0)} cy={sy(q?.[1] ?? 0)} r={2.5} fill="var(--chart-2)" />)
              : null}
          </g>
        ))}
        {t ? (
          <path
            d={`M${sx(t[0]) - 6},${sy(t[1]) - 6} L${sx(t[0]) + 6},${sy(t[1]) + 6} M${sx(t[0]) - 6},${sy(t[1]) + 6} L${sx(t[0]) + 6},${sy(t[1]) - 6}`}
            stroke="var(--accent)"
            strokeWidth={2}
          />
        ) : null}
      </svg>
      <figcaption className="muted">{plane.label}, mm</figcaption>
    </figure>
  );
}

/** What was imported: the tree, limits, masses, and what the import had to leave out. */
export function RobotImportView({ result }: { result: RobotImport }) {
  const s = result.summary;
  const massless = result.dynamics.massless_links;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>{s.name}</h3>
            <StatusBadge tone={result.dynamics.ready ? "ok" : "fallback"}>
              {result.dynamics.ready ? "ready for dynamics" : "kinematics only: links without mass"}
            </StatusBadge>
            {s.warnings.length ? <StatusBadge tone="fallback">{`${s.warnings.length} warning${s.warnings.length === 1 ? "" : "s"}`}</StatusBadge> : null}
          </div>
          <span className="muted mono">{result.robot_file}</span>
        </div>
        <div className="grid grid-3">
          <Stat label="Moving joints" value={s.dof} hint={`${s.n_links} links, ${s.n_joints} joints, from ${s.format.toUpperCase()}`} />
          <Stat label="Total mass" value={`${formatNumber(s.total_mass_kg)} kg`} hint={`base ${s.base_link}`} />
          <Stat label="Tool link" value={<span className="mono">{s.tool_link}</span>} hint="end of the longest chain" />
          {result.self_collision ? (
            <Stat
              label="Self-collision"
              value={result.self_collision.pairs_checked ? `${result.self_collision.pairs_checked} link pairs checked` : "not checked"}
              hint={
                result.self_collision.pairs_checked
                  ? `capsules around the collision shapes of ${result.self_collision.shape_sources.collision} links${result.self_collision.shape_sources.unread_mesh ? `; ${result.self_collision.shape_sources.unread_mesh} with a mesh that was not found` : ""}`
                  : "the robot file gives no collision shapes"
              }
            />
          ) : null}
        </div>
        <RobotFigure layers={[{ drawing: result.home_drawing, style: "pose" }]} label="the robot at its home pose" />
        <table className="table" aria-label="Joints of the robot">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Type</th>
              <th>Range</th>
              <th>Effort limit</th>
            </tr>
          </thead>
          <tbody>
            {s.joints.map((j) => (
              <tr key={j.name}>
                <td className="mono">{j.name}</td>
                <td>{j.kind}</td>
                <td className="mono">
                  {j.lower === null || j.upper === null ? "unlimited" : `${formatNumber(j.lower)} to ${formatNumber(j.upper)} ${j.unit}`}
                </td>
                <td className="mono">{j.effort_limit === null ? "not given" : `${formatNumber(j.effort_limit)} ${j.effort_unit}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {massless.length ? (
          <div className="banner" role="status">
            <span className="eyebrow">No mass</span>
            <span>
              These moving links carry no mass in the file, so torques, payload and MPC are not available:{" "}
              <span className="mono">{massless.join(", ")}</span>. Add inertial data to the file, or mount a part on them.
            </span>
          </div>
        ) : null}
        {s.warnings.length ? (
          <div className="banner" role="status">
            <span className="eyebrow">Left out</span>
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              {s.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </div>
        ) : null}
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
          <span className="chip mono" title={result.model_sha256}>
            model {result.model_sha256.slice(0, 12)}
          </span>
        </div>
      </div>
    </Card>
  );
}

/** One pose: where the tool is, whether the joints are in range, and what it takes to hold it there. */
/** Where the robot comes closest to itself: a badge and a stat, shared by the pose and reach views. */
function selfCollisionHint(sc: RobotSelfCollision): string {
  const pairs = `${sc.pairs_checked} link pair${sc.pairs_checked === 1 ? "" : "s"} checked as capsules`;
  const skipped = sc.pairs_touching_at_home.length + sc.pairs_touching_at_start.length;
  const between = sc.closest_links ? `${sc.closest_links.join(" and ")}; ` : "";
  return `${between}${pairs}${skipped ? `, ${skipped} touching by design left out` : ""}`;
}

function SelfCollisionBadge({ sc, when }: { sc: RobotSelfCollision | undefined; when?: string }) {
  if (!sc || sc.pairs_checked === 0) return null;
  return (
    <StatusBadge tone={sc.in_collision ? "refused" : "ok"}>
      {sc.in_collision ? `touches itself${when ?? ""}` : "clear of itself"}
    </StatusBadge>
  );
}

function SelfCollisionStat({ sc }: { sc: RobotSelfCollision | undefined }) {
  if (!sc || sc.pairs_checked === 0 || sc.min_clearance_mm === null) return null;
  return <Stat label="Closest between its own links" value={`${formatNumber(sc.min_clearance_mm)} mm`} hint={selfCollisionHint(sc)} />;
}

export function RobotPoseView({ result }: { result: RobotPose }) {
  const dyn = result.dynamics;
  const outside = result.limits.filter((l) => !l.inside_limits);
  const sv = result.position_jacobian_singular_values_mm_per_unit;
  const smallest = sv.length ? Math.min(...sv) : 0;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Pose check</h3>
          <StatusBadge tone={outside.length ? "refused" : "ok"}>
            {outside.length ? `${outside.length} joint${outside.length === 1 ? "" : "s"} outside the limits` : "inside the joint limits"}
          </StatusBadge>
          {dyn.available && dyn.within_effort_limits !== null ? (
            <StatusBadge tone={dyn.within_effort_limits ? "ok" : "refused"}>
              {dyn.within_effort_limits ? "holds the payload" : "a joint is over its effort limit"}
            </StatusBadge>
          ) : null}
          <SelfCollisionBadge sc={result.self_collision} />
        </div>
        <div className="grid grid-3">
          <Stat label={`Tool position (${result.tool_link})`} value={<span className="mono">{mm3(result.tool_position_mm)} mm</span>} hint={`roll, pitch, yaw ${mm3(result.tool_rpy_deg)} deg`} />
          {dyn.available ? (
            <>
              <Stat
                label="Heaviest payload it can hold here"
                value={dyn.max_static_payload_kg === null ? "no limit given" : `${formatNumber(dyn.max_static_payload_kg)} kg`}
                hint={`standing still; payload now ${formatNumber(result.payload_kg)} kg`}
              />
              <Stat
                label="Most loaded joint"
                value={dyn.worst_utilisation === null ? "n/a" : `${Math.round(dyn.worst_utilisation * 100)}% of its limit`}
              />
            </>
          ) : (
            <Stat label="Holding torques" value="not available" hint={dyn.reason} />
          )}
          <Stat
            label="Distance from a singular pose"
            value={result.position_rank < 3 ? "singular" : `${formatNumber(smallest)} mm per unit`}
            hint="smallest singular value of the position Jacobian"
          />
          <SelfCollisionStat sc={result.self_collision} />
        </div>
        <RobotFigure layers={[{ drawing: result.drawing, style: "pose" }]} label="the robot at this pose" />
        <table className="table" aria-label="Joints at this pose">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Position</th>
              <th>Range</th>
              {dyn.available ? <th>Holding torque</th> : null}
              {dyn.available ? <th>Share of limit</th> : null}
            </tr>
          </thead>
          <tbody>
            {result.limits.map((l, k) => (
              <tr key={l.joint}>
                <td className="mono">{l.joint}</td>
                <td className="mono">
                  {formatNumber(l.position)} {l.unit}
                  {l.inside_limits ? "" : " (outside)"}
                </td>
                <td className="mono">{l.lower === null || l.upper === null ? "unlimited" : `${formatNumber(l.lower)} to ${formatNumber(l.upper)}`}</td>
                {dyn.available ? (
                  <td className="mono">
                    {formatNumber(dyn.holding_torques[k] ?? 0)} {dyn.torque_units[k]}
                  </td>
                ) : null}
                {dyn.available ? (
                  <td className="mono">{dyn.utilisation[k] == null ? "no limit" : `${Math.round((dyn.utilisation[k] ?? 0) * 100)}%`}</td>
                ) : null}
              </tr>
            ))}
          </tbody>
        </table>
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <EpistemicBanner>
          {dyn.available ? dyn.scope : "Kinematics only."} Computed from the masses, inertias and limits in the robot file, which
          FormaMech has not checked against the real robot.
        </EpistemicBanner>
      </div>
    </Card>
  );
}

/** The part on the robot: its mass properties and the robot's new total. */
export function RobotMountView({ result }: { result: RobotMount }) {
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Part mounted on {result.parent_link}</h3>
          <StatusBadge tone="ok">saved in the robot file</StatusBadge>
        </div>
        <div className="grid grid-3">
          <Stat label="Part mass" value={`${formatNumber(result.mass_kg)} kg`} hint={`${formatNumber(result.density_kg_m3)} kg/m³`} />
          <Stat label="Part volume" value={`${formatNumber(result.volume_mm3)} mm³`} hint={`bounding box ${mm3(result.bounding_box_mm)} mm`} />
          <Stat label="Robot total mass" value={`${formatNumber(result.robot_total_mass_kg)} kg`} hint="with the part" />
        </div>
        <p className="muted">
          Centre of mass in the part&apos;s own frame: <span className="mono">{mm3(result.com_in_part_mm)} mm</span>. The pose check and the
          controllers below now carry the part.
        </p>
        {result.compliance ? (
          <p className="muted">
            <StatusBadge tone="ok">elastic mount</StatusBadge> Six springs at the elastic centre, softest{" "}
            <span className="mono">{formatNumber(Math.min(...result.compliance.translation_stiffness_n_per_m))} N/m</span> and{" "}
            <span className="mono">{formatNumber(Math.min(...result.compliance.rotation_stiffness_nm_per_rad))} N·m/rad</span>. The
            exports below carry them; the pose check and the controllers still treat the part as rigid.
          </p>
        ) : null}
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
          <span className="chip mono" title={result.mesh_sha256}>
            mesh {result.mesh_sha256.slice(0, 12)}
          </span>
          {result.compliance ? (
            <span className="chip mono" title={result.compliance.stiffness_sha256}>
              stiffness {result.compliance.stiffness_sha256.slice(0, 12)}
            </span>
          ) : null}
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

/** Reaching a target: the error shrinking, the joints that did it, and the arm before and after. */
export function RobotReachView({ run }: { run: RobotReach }) {
  const steps = run.tip_error_mm.map((_, i) => i);
  const clear = run.min_obstacle_clearance_mm.filter((c): c is number => c !== null);
  const worst = clear.length ? Math.min(...clear) : null;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>Reach a target</h3>
            <StatusBadge tone={run.reached ? "ok" : "fallback"}>{run.reached ? "reached the target" : "did not reach the target"}</StatusBadge>
            {run.obstacle ? (
              <StatusBadge tone={run.collided ? "refused" : "ok"}>{run.collided ? "touched the obstacle" : "kept clear"}</StatusBadge>
            ) : null}
            <SelfCollisionBadge
              sc={run.self_collision}
              when={run.self_collision?.first_contact_step != null ? ` at update ${run.self_collision.first_contact_step}` : undefined}
            />
          </div>
          <span className="muted mono">{formatNumber(run.mean_step_ms)} ms per update</span>
        </div>
        <div className="grid grid-3">
          <Stat
            label="Tool error"
            value={`${formatNumber(run.tip_error_mm[0] ?? 0)} → ${formatNumber(run.tip_error_mm.at(-1) ?? 0)} mm`}
            hint={`goal: within ${formatNumber(run.tolerance_mm)} mm, ${steps.length - 1} updates`}
          />
          <Stat
            label="Target"
            value={<span className="mono">{mm3(run.target_mm)} mm</span>}
            hint={run.target_source === "reachable_pose" ? "the tool position of a pose this robot can reach" : "a position you gave"}
          />
          {worst !== null ? (
            <Stat label="Closest to the obstacle" value={`${formatNumber(worst)} mm`} hint={run.safety_filter_active ? "safety filter on" : "safety filter off"} />
          ) : null}
          <SelfCollisionStat sc={run.self_collision} />
        </div>
        <RobotFigure
          layers={[
            { drawing: run.initial_drawing, style: "ghost" },
            { drawing: run.final_drawing, style: "pose" },
          ]}
          target={run.target_mm}
          sphere={run.obstacle}
          label="the robot before and after"
        />
        <p className="muted">Dashed: where the robot started. Solid: where it ended. Cross: the target.</p>
        <MultiLineChart
          ariaLabel="Tool error per update"
          x={steps}
          xLabel="Update"
          yLabel="Tool error (mm)"
          series={[{ label: "Tool error", y: run.tip_error_mm, color: "var(--chart-2)" }]}
          refs={[{ y: run.tolerance_mm, label: "goal", color: "var(--success)" }]}
        />
        <MultiLineChart
          ariaLabel="Joint positions per update"
          x={steps}
          xLabel="Update"
          yLabel="Joint position (deg, mm for sliders)"
          series={run.joint_names.map((name, k) => ({
            label: name,
            y: run.joint_positions.map((row) => row[k] ?? 0),
            color: jointColor(k),
            dashed: k >= JOINT_COLORS.length,
          }))}
        />
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "robot_reach_run.csv",
                toCsv([
                  { header: "update", values: steps },
                  { header: "tool_error_mm", values: run.tip_error_mm },
                  ...run.joint_names.map((name, k) => ({
                    header: `${name}_${run.joint_units[k] ?? ""}`,
                    values: run.joint_positions.map((row) => row[k] ?? 0),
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
        <EpistemicBanner>{run.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

function LoopOutcome({ title, loop, hasConstraint }: { title: string; loop: RobotLoop; hasConstraint: boolean }) {
  return (
    <Card>
      <Stat
        label={title}
        value={
          hasConstraint && loop.min_clearance_mm !== null
            ? `${formatNumber(loop.min_clearance_mm)} mm closest`
            : `${formatNumber(loop.max_joint_error_final)} off target`
        }
        hint={hasConstraint ? (loop.violated ? "went past the limit" : "stayed clear") : "largest final joint error, deg (mm for sliders)"}
      />
    </Card>
  );
}

/** Torque MPC on the robot: target reached or not, and how the filter kept the arm clear. */
export function RobotMpcView({ run }: { run: RobotMpc }) {
  const loop = run.closed_loop;
  const bare = run.unfiltered;
  const n = loop.joint_positions.length;
  const t = Array.from({ length: n }, (_, i) => i * run.dt_s);
  const hasConstraint = loop.clearance_mm !== null;
  const selfChecked = run.self_collision?.checked === true && loop.self_clearance_mm != null;
  const anyLimit = hasConstraint || selfChecked;
  const exceeded = loop.velocity_limit_exceeded.some(Boolean);
  const leftLimits = loop.left_joint_limits.some(Boolean);
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>MPC on {run.robot}</h3>
            {anyLimit ? (
              <StatusBadge tone={loop.violated ? "refused" : "ok"}>{loop.violated ? "crossed the safe limit" : "stayed clear"}</StatusBadge>
            ) : null}
            {selfChecked && loop.self_collided ? <StatusBadge tone="refused">touched itself</StatusBadge> : null}
            {run.mujoco_replay ? (
              <StatusBadge tone={run.mujoco_replay.agrees ? "ok" : "fallback"}>
                {run.mujoco_replay.agrees ? "MuJoCo agrees" : "MuJoCo differs"}
              </StatusBadge>
            ) : null}
            {exceeded ? <StatusBadge tone="fallback">faster than a joint&apos;s speed limit</StatusBadge> : null}
            {leftLimits ? <StatusBadge tone="fallback">left a joint&apos;s range</StatusBadge> : null}
          </div>
          <StatusBadge tone={loop.within_control_period ? "ok" : "fallback"}>
            {loop.within_control_period ? "fast enough for real time" : "slower than the control period"}
          </StatusBadge>
        </div>
        <div className="grid grid-3">
          {bare ? <LoopOutcome title="Without the filter" loop={bare} hasConstraint={hasConstraint} /> : null}
          <LoopOutcome title={bare ? "With the filter" : "Result"} loop={loop} hasConstraint={hasConstraint} />
          <Card>
            <Stat
              label="Payload"
              value={`${formatNumber(run.true_payload_kg)} kg actual`}
              hint={`planned for ${formatNumber(run.assumed_payload_kg)} kg; filter range ${formatNumber(run.payload_range_kg[0] ?? 0)} to ${formatNumber(run.payload_range_kg[1] ?? 0)} kg${run.true_payload_inside_range ? "" : " (actual is outside it: no guarantee)"}`}
            />
          </Card>
          <Card>
            <Stat
              label="Slowest step"
              value={`${formatNumber(loop.max_solve_ms + (loop.max_filter_ms ?? 0))} ms`}
              hint={`MPC ${formatNumber(loop.max_solve_ms)} ms${loop.max_filter_ms !== null ? `, filter ${formatNumber(loop.max_filter_ms)} ms` : ""}; period ${formatNumber(loop.control_period_ms)} ms`}
            />
          </Card>
          {bare ? (
            <Card>
              <Stat label="Filter changed the torque" value={`${Math.round(loop.filter_modified_fraction * 100)}% of the steps`} />
            </Card>
          ) : null}
          {selfChecked && run.self_collision?.checked ? (
            <Card>
              <Stat
                label="Closest between its own links"
                value={`${formatNumber(loop.min_self_clearance_mm ?? 0)} mm`}
                hint={`${bare?.min_self_clearance_mm != null ? `${formatNumber(bare.min_self_clearance_mm)} mm without the filter; ` : ""}${run.self_collision.pairs_checked} link pairs checked as capsules`}
              />
            </Card>
          ) : null}
          {run.mujoco_replay ? (
            <Card>
              <Stat
                label="Replayed in MuJoCo"
                value={<span className="mono">{`${formatNumber(run.mujoco_replay.max_tool_difference_mm)} mm`}</span>}
                hint={`largest gap between the two tool paths, same torques open loop; MuJoCo ${run.mujoco_replay.runs.closed_loop?.mujoco_version ?? ""}, ${run.mujoco_replay.runs.closed_loop?.steps ?? 0} steps; agreement means within ${formatNumber(run.mujoco_replay.agreement_tolerance_mm)} mm`}
              />
            </Card>
          ) : null}
          {run.backup_gain_scale !== undefined && run.backup_gain_scale < 1 ? (
            <Card>
              <Stat
                label="Filter's hold softened"
                value={`${Math.round(run.backup_gain_scale * 100)}% of the gains`}
                hint="the robot's joints push on each other, so the hold the filter falls back on was softened until it settles instead of ringing up"
              />
            </Card>
          ) : null}
        </div>
        <RobotFigure
          layers={[
            { drawing: run.initial_drawing, style: "ghost" },
            { drawing: loop.final_drawing, style: "pose" },
          ]}
          floorZ={run.floor_z_mm}
          sphere={run.keep_out}
          label="the robot at the start and the end"
        />
        <p className="muted">Dashed: start. Solid: end{bare ? ", with the filter" : ""}. Shaded: where the arm must not go.</p>
        {hasConstraint ? (
          <MultiLineChart
            ariaLabel="Clearance over time"
            x={t}
            xLabel="Time (s)"
            yLabel="Clearance of the moving links (mm)"
            series={[
              { label: bare ? "With the filter" : "Controlled", y: loop.clearance_mm ?? [], color: "var(--chart-2)" },
              ...(bare?.clearance_mm ? [{ label: "Without the filter", y: bare.clearance_mm, color: "var(--chart-3)", dashed: true }] : []),
            ]}
            refs={[{ y: 0, label: "limit", color: "var(--danger)" }]}
          />
        ) : null}
        {selfChecked ? (
          <MultiLineChart
            ariaLabel="Clearance between the robot's own links over time"
            x={t}
            xLabel="Time (s)"
            yLabel="Closest between its own links (mm)"
            series={[
              { label: bare ? "With the filter" : "Controlled", y: loop.self_clearance_mm ?? [], color: "var(--chart-5)" },
              ...(bare?.self_clearance_mm ? [{ label: "Without the filter", y: bare.self_clearance_mm, color: "var(--chart-4)", dashed: true }] : []),
            ]}
            refs={[{ y: 0, label: "touching", color: "var(--danger)" }]}
          />
        ) : null}
        <MultiLineChart
          ariaLabel="Joint positions over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Joint position (deg, mm for sliders)"
          series={run.joint_names.map((name, k) => ({
            label: name,
            y: loop.joint_positions.map((row) => row[k] ?? 0),
            color: jointColor(k),
            dashed: k >= JOINT_COLORS.length,
          }))}
        />
        <MultiLineChart
          ariaLabel="Applied torque over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Torque (N m, N for sliders)"
          series={run.joint_names.map((name, k) => ({
            label: name,
            y: loop.torque_applied.map((row) => row[k] ?? 0),
            color: jointColor(k),
            dashed: k >= JOINT_COLORS.length,
          }))}
        />
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "robot_mpc_run.csv",
                toCsv([
                  { header: "t_s", values: t },
                  ...run.joint_names.map((name, k) => ({
                    header: `${name}_${run.joint_units[k] ?? ""}`,
                    values: loop.joint_positions.map((row) => row[k] ?? 0),
                  })),
                  ...run.joint_names.map((name, k) => ({
                    header: `${name}_torque`,
                    values: loop.torque_applied.map((row) => row[k] ?? 0),
                  })),
                  { header: "clearance_mm", values: loop.clearance_mm ?? [] },
                  { header: "clearance_unfiltered_mm", values: bare?.clearance_mm ?? [] },
                  { header: "self_clearance_mm", values: loop.self_clearance_mm ?? [] },
                  { header: "self_clearance_unfiltered_mm", values: bare?.self_clearance_mm ?? [] },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={run.receipt_sha256} />
        </div>
        <EpistemicBanner>
          {run.scope}
          {run.mujoco_replay ? ` ${run.mujoco_replay.scope}` : ""}
        </EpistemicBanner>
      </div>
    </Card>
  );
}
