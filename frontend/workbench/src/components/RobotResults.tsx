import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import {
  type RobotDrawing,
  type RobotGrip,
  type RobotGripTwist,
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
import { PartHealthView, partHealthVerdict } from "./PartHealthView";
import { MotorHeatLink } from "./MotorHeatLink";
import { RobotStepLink } from "./RobotStepLink";
import { MultiLineChart } from "./MultiLineChart";
import { RobotLinkPicker, RobotScene } from "./RobotScene";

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
        <RobotLinkPicker result={result} />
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
  const starting = dyn.available && dyn.joint_friction?.some((f) => f > 0) ? dyn.starting_torques : undefined;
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
          {starting && dyn.available && dyn.within_effort_limits && dyn.can_start_moving === false ? (
            <StatusBadge tone="refused">too weak to start moving</StatusBadge>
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
              {starting ? (
                <Stat
                  label="Heaviest payload it can start to lift"
                  value={dyn.max_moving_payload_kg == null ? "no limit given" : `${formatNumber(dyn.max_moving_payload_kg)} kg`}
                  hint="from rest, against the joints' dry friction"
                />
              ) : null}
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
        <RobotScene
          drawing={result.drawing}
          robotFile={result.robot_file}
          modelSha={result.robot_file_model_sha256 ?? result.model_sha256}
          label="the robot at this pose"
        />
        <table className="table" aria-label="Joints at this pose">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Position</th>
              <th>Range</th>
              {dyn.available ? <th>Holding torque</th> : null}
              {starting ? <th>To start moving</th> : null}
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
                {starting && dyn.available ? (
                  <td className="mono">
                    {formatNumber(starting[k] ?? 0)} {dyn.torque_units[k]}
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
  const past = Math.max(0, ...(loop.overshoot ?? []));
  return (
    <Card>
      <Stat
        label={title}
        value={
          hasConstraint && loop.min_clearance_mm !== null
            ? `${formatNumber(loop.min_clearance_mm)} mm closest`
            : `${formatNumber(loop.max_joint_error_final)} off target`
        }
        hint={`${hasConstraint ? (loop.violated ? "went past the limit" : "stayed clear") : "largest final joint error, deg (mm for sliders)"}${past >= 1 ? `; swung ${formatNumber(past)} past its target (deg, mm for sliders)` : ""}`}
      />
    </Card>
  );
}

/** The filter a fast run tested: what it keeps, how it did with the other payloads, and the way to the robot. */
function TestedFilter({ run }: { run: RobotMpc }) {
  const guard = run.guard;
  if (!guard) return null;
  const loop = run.closed_loop;
  const rows = [
    { ...loop, payload_kg: run.true_payload_kg, following_error: loop.following_error ?? [] },
    ...(run.payload_checks ?? []),
  ].sort((a, b) => a.payload_kg - b.payload_kg);
  const closest = (r: (typeof rows)[number]) =>
    [r.min_clearance_mm, r.min_self_clearance_mm].filter((v): v is number => v != null);
  const withPart = rows.some((r) => r.part_peak_utilisation !== undefined);
  const overstressed = (guard.part_peak_utilisation ?? 0) > 1;
  const tooHeavy = (guard.part_rest_utilisation ?? 0) > 1;
  return (
    <div className="stack">
      <h4 style={{ margin: 0 }}>The filter this run tested</h4>
      <p className="muted" style={{ margin: 0 }}>
        It keeps {guard.keeps.join("; ")}, {formatNumber(guard.rate_hz)} times a second.{" "}
        {guard.acceleration_from === "default"
          ? "The robot file has no effort limits or masses, so each joint's acceleration limit is a cautious guess: give acceleration_limits."
          : null}
      </p>
      <table className="table" aria-label="The same move with other payloads">
        <thead>
          <tr>
            <th>Payload</th>
            <th>Closest</th>
            <th>Off target at the end</th>
            <th>Behind the filter&apos;s target, at most</th>
            {withPart ? <th>Your part, share of its stress limit</th> : null}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.payload_kg}>
              <td className="mono">{formatNumber(r.payload_kg)} kg</td>
              <td className="mono">
                {closest(r).length ? `${formatNumber(Math.min(...closest(r)))} mm` : "not checked"}
                {r.violated ? " (touched)" : ""}
              </td>
              <td className="mono">{formatNumber(r.max_joint_error_final)}</td>
              <td className="mono">{formatNumber(Math.max(0, ...r.following_error))}</td>
              {withPart ? <td className="mono">{pct(r.part_peak_utilisation)}</td> : null}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted" style={{ margin: 0 }}>
        Joint errors in degrees (mm for sliders).
      </p>
      {guard.acted || overstressed ? null : (
        <p style={{ margin: 0 }}>
          {withPart
            ? "The filter had nothing to do: the controller planned a move that your part survives, and it is clear by itself."
            : "The filter had nothing to do: this move is clear by itself. To see it work, put the floor or the keep-out sphere in the way."}
        </p>
      )}
      <p style={{ margin: 0 }}>
        {guard.file === null ? (
          "Joints were held still, so this filter does not know them and is not kept. Let every joint move and run it again to put it on the robot."
        ) : tooHeavy ? (
          `The weight alone takes your part to ${pct(guard.part_rest_utilisation)} of its stress limit at the start or the target, so no filter can keep it there and the ROS 2 node does not take this one. Carry less, stiffen the part or choose other poses, and run it again.`
        ) : overstressed ? (
          "Your part went over its stress limit behind this filter, so the ROS 2 node does not take it. Lower the acceleration limits or leave a larger filter margin, and run it again."
        ) : guard.clear ? (
          <>
            Saved as <span className="mono">{guard.file}</span>.{" "}
            <RobotStepLink capability="export.ros2_robot_safety_package">Put this filter in a ROS 2 node</RobotStepLink>
          </>
        ) : (
          "The robot touched something, so the ROS 2 node does not take this filter. Raise the safety margin or lower the speed limits and run it again."
        )}
      </p>
    </div>
  );
}

/** Torque MPC on the robot: target reached or not, and how the filter kept the arm clear. */
export function RobotMpcView({ run }: { run: RobotMpc }) {
  const loop = run.closed_loop;
  const bare = run.unfiltered;
  // A move that the filter eases takes longer than the one without it: both on one time axis.
  const n = Math.max(loop.joint_positions.length, bare?.joint_positions.length ?? 0);
  const time = Array.from({ length: n }, (_, i) => i * run.dt_s);
  const t = time.slice(0, loop.joint_positions.length);
  const overTime = (y: (number | null)[]) => [...y, ...Array<null>(n - y.length).fill(null)];
  const hasConstraint = loop.clearance_mm !== null;
  const selfChecked = run.self_collision?.checked === true && loop.self_clearance_mm != null;
  const anyLimit = hasConstraint || selfChecked;
  const exceeded = loop.velocity_limit_exceeded.some(Boolean);
  const leftLimits = loop.left_joint_limits.some(Boolean);
  const part = run.part_health ? partHealthVerdict(run.part_health) : null;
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
            {part ? <StatusBadge tone={part.tone}>your part: {part.label}</StatusBadge> : null}
            {loop.arrived === false ? <StatusBadge tone="fallback">did not get to its target</StatusBadge> : null}
            {exceeded ? <StatusBadge tone="fallback">faster than a joint&apos;s speed limit</StatusBadge> : null}
            {leftLimits ? <StatusBadge tone="fallback">left a joint&apos;s range</StatusBadge> : null}
            {loop.filter_covers_braking === false ? (
              <StatusBadge tone="fallback">too fast to stop within the filter&apos;s look-ahead</StatusBadge>
            ) : null}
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
              hint={`planned for ${formatNumber(run.assumed_payload_kg)} kg; ${run.guard ? "range" : "filter range"} ${formatNumber(run.payload_range_kg[0] ?? 0)} to ${formatNumber(run.payload_range_kg[1] ?? 0)} kg${run.true_payload_inside_range ? "" : " (actual is outside it: no guarantee)"}`}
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
              <Stat label={run.guard ? "Filter changed the move" : "Filter changed the torque"} value={`${Math.round(loop.filter_modified_fraction * 100)}% of the steps`} />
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
          {run.joint_friction?.applied ? (
            <Card>
              <Stat
                label="Joint friction"
                value={run.joint_friction.compensated ? "compensated" : "not compensated"}
                hint={`up to ${formatNumber(Math.max(...run.joint_friction.coulomb))} N m; ${formatNumber((loop.friction_loss_j ?? []).reduce((a, b) => a + b, 0))} J turned into heat; largest final joint error ${formatNumber(loop.max_joint_error_final)}${run.joint_friction.filter_range ? `; the filter covers ${Math.round((run.joint_friction.filter_range[0] ?? 0) * 100)}% to ${Math.round((run.joint_friction.filter_range[1] ?? 0) * 100)}% of it` : ""}`}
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
            x={time}
            xLabel="Time (s)"
            yLabel="Clearance of the moving links (mm)"
            series={[
              { label: bare ? "With the filter" : "Controlled", y: overTime(loop.clearance_mm ?? []), color: "var(--chart-2)" },
              ...(bare?.clearance_mm ? [{ label: "Without the filter", y: overTime(bare.clearance_mm), color: "var(--chart-3)", dashed: true }] : []),
            ]}
            refs={[{ y: 0, label: "limit", color: "var(--danger)" }]}
          />
        ) : null}
        {selfChecked ? (
          <MultiLineChart
            ariaLabel="Clearance between the robot's own links over time"
            x={time}
            xLabel="Time (s)"
            yLabel="Closest between its own links (mm)"
            series={[
              { label: bare ? "With the filter" : "Controlled", y: overTime(loop.self_clearance_mm ?? []), color: "var(--chart-5)" },
              ...(bare?.self_clearance_mm ? [{ label: "Without the filter", y: overTime(bare.self_clearance_mm), color: "var(--chart-4)", dashed: true }] : []),
            ]}
            refs={[{ y: 0, label: "touching", color: "var(--danger)" }]}
          />
        ) : null}
        {loop.part_utilisation ? (
          <MultiLineChart
            ariaLabel="Peak stress in your part over time, as a share of its limit"
            x={time}
            xLabel="Time (s)"
            yLabel="Your part's peak stress (% of its limit)"
            series={[
              { label: bare ? "With the filter" : "Controlled", y: overTime(loop.part_utilisation.map((v) => 100 * v)), color: "var(--chart-2)" },
              ...(bare?.part_utilisation
                ? [{ label: "Without the filter", y: overTime(bare.part_utilisation.map((v) => 100 * v)), color: "var(--chart-3)", dashed: true }]
                : []),
            ]}
            refs={[{ y: 100, label: "limit", color: "var(--danger)" }]}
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
                  { header: "t_s", values: time },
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
                  { header: "part_share_of_stress_limit", values: loop.part_utilisation ?? [] },
                  { header: "part_share_of_stress_limit_unfiltered", values: bare?.part_utilisation ?? [] },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={run.receipt_sha256} />
        </div>
        {run.part_health ? <PartHealthView health={run.part_health} jointsAlone={run.move_time_s} /> : null}
        <TestedFilter run={run} />
        <MotorHeatLink run={run.joint_run} what="repeating it" />
        <EpistemicBanner>
          {run.scope}
          {run.mujoco_replay ? ` ${run.mujoco_replay.scope}` : ""}
        </EpistemicBanner>
      </div>
    </Card>
  );
}

const pct = (v: number | null | undefined) => (v == null ? "n/a" : `${Math.round(v * 100)}%`);

/** The smallest squeeze the user's own fingertips hold at, next to what point contacts would need. */
function PadsHoldStat({ grip }: { grip: RobotGrip }) {
  const from = grip.tactile?.pads_hold_from;
  if (from === undefined) return null;
  const points = grip.min_grasp_force_n;
  const less = points === null ? "" : `; friction alone would say ${formatNumber(points)} N`;
  return (
    <Card>
      <Stat
        label="Your fingertips hold it from"
        value={from === null ? "no squeeze that was measured" : `${from.at_range_end ? "at most " : ""}${formatNumber(from.grasp_force_n)} N per contact`}
        hint={
          from === null
            ? "measure the fingertip at a larger squeeze, or try a softer or wider one"
            : from.at_range_end
              ? `the lightest squeeze that was measured already holds${less}`
              : `less than half of each contact slips and the twist is held${less}`
        }
      />
    </Card>
  );
}

/** The pad sheared at the worst contact: tangential force and the share of the contact slipping. */
function GripPadView({ grip }: { grip: RobotGrip }) {
  const pad = grip.tactile;
  if (!pad) return null;
  if (!pad.available) {
    return (
      <div className="grid grid-2">
        <Card>
          <Stat label={pad.own_fingertip ? "Your fingertip" : "Soft pad check"} value={pad.own_fingertip ? "not checked" : "not run"} hint={pad.reason} />
        </Card>
        <PadsHoldStat grip={grip} />
      </div>
    );
  }
  const own = pad.own_fingertip ?? false;
  const [low, high] = pad.measured_range_n ?? [];
  const refs = [
    { y: pad.required_tangential_force_n, label: "needed by the grip", color: "var(--warning)" },
    ...(pad.half_slip_tangential_force_n !== null
      ? [{ y: pad.half_slip_tangential_force_n, label: "half the pad slips", color: "var(--danger)" }]
      : []),
  ];
  return (
    <div className="stack">
      <h4 style={{ margin: 0 }}>{own ? "Your fingertip" : "Soft pad"} at {grip.contacts[pad.contact ?? grip.worst_contact]?.link ?? "the worst contact"}</h4>
      <div className="grid grid-3">
        <Stat
          label="Half the pad slips at"
          value={pad.half_slip_tangential_force_n === null ? "not within the sweep" : `${formatNumber(pad.half_slip_tangential_force_n)} N`}
          hint={`grip needs ${formatNumber(pad.required_tangential_force_n)} N; margin ${pct(pad.pad_margin)}`}
        />
        <Stat
          label="Contact already slipping at that load"
          value={pct(pad.slipping_share_at_required)}
          hint="share of the pad's normal force at the friction limit"
        />
        <Stat
          label="Pad pressed"
          value={`${formatNumber(pad.depth_mm)} mm`}
          hint={
            own
              ? `at ${formatNumber(pad.pressed_normal_force_n)} N, between the squeezes of ${formatNumber(low ?? 0)} to ${formatNumber(high ?? 0)} N your fingertip was measured at`
              : `${formatNumber(pad.pressed_normal_force_n)} N for ${formatNumber(pad.target_normal_force_n)} N; E ${formatNumber(pad.pad.youngs_modulus_mpa)} MPa from the ${pad.material_source ?? "arguments"}; ${pad.fem_solves} FEM solves`
          }
        />
        <PadsHoldStat grip={grip} />
      </div>
      <MultiLineChart
        x={pad.shear_mm}
        series={[{ label: "Tangential force", y: pad.tangential_force_n, color: "var(--chart-1)" }]}
        refs={refs}
        xLabel="Shear of the pad (mm)"
        yLabel="Tangential force (N)"
        ariaLabel="Tangential force on the pad as it is sheared, with the force the grip needs"
      />
      <MultiLineChart
        x={pad.shear_mm}
        series={[{ label: "Slipping share", y: pad.slipping_share.map((v) => v * 100), color: "var(--chart-2)" }]}
        xLabel="Shear of the pad (mm)"
        yLabel="Contact slipping (%)"
        ariaLabel="Share of the pad's contact at the friction limit as it is sheared"
      />
      <div className="row">
        <Button
          variant="tertiary"
          onClick={() =>
            downloadText(
              "grip_pad_shear.csv",
              toCsv([
                { header: "shear_mm", values: pad.shear_mm },
                { header: "tangential_force_n", values: pad.tangential_force_n },
                ...(pad.normal_force_n ? [{ header: "normal_force_n", values: pad.normal_force_n }] : []),
                { header: "slipping_share", values: pad.slipping_share },
              ]),
            )
          }
        >
          Download as CSV
        </Button>
      </div>
    </div>
  );
}

/** Will the robot hold the object: friction at every contact, the squeeze needed, joint torques. */
/** The twist an off-centre object puts on a two-contact pinch, against what the fingertip pads hold. */
function TwistStat({ twist }: { twist: Extract<RobotGripTwist, { checked: true }> }) {
  const pads = twist.pads;
  const value = pads
    ? `${formatNumber(twist.required_n_mm)} of ${formatNumber(pads.holds_n_mm)} N mm the pads hold`
    : `${formatNumber(twist.required_n_mm)} N mm, point contacts hold none`;
  const hint = pads
    ? `friction over a ${formatNumber(pads.patch_radius_mm)} mm patch on each fingertip (FEM)${
        !twist.holds && pads.normal_force_to_hold_n !== undefined
          ? `; about ${formatNumber(pads.normal_force_to_hold_n)} N per pad would hold it`
          : ""
      }`
    : (twist.note ?? "");
  return (
    <div className="stack" style={{ gap: 4 }}>
      <Stat label="Twist about the line between the fingers" value={<span className="mono">{value}</span>} hint={hint} />
      <StatusBadge tone={twist.holds ? "ok" : "refused"}>{twist.holds ? "the pinch holds the twist" : "the object swivels"}</StatusBadge>
    </div>
  );
}

export function RobotGripView({ grip }: { grip: RobotGrip }) {
  const jt = grip.joint_torques;
  const worst = grip.contacts[grip.worst_contact];
  const ranked = jt.joints
    .map((name, k) => ({ name, k, u: jt.utilisation[k] ?? null, contact: jt.contact_torques[k] ?? 0 }))
    .filter((row) => Math.abs(row.contact) > 1e-9)
    .sort((a, b) => (b.u ?? -1) - (a.u ?? -1))
    .slice(0, 8);
  const loadN = Math.hypot(...grip.object.load_n);
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Grip check on {grip.robot}</h3>
          <StatusBadge tone={grip.holds ? "ok" : "refused"}>{grip.holds ? "holds by friction" : "slips"}</StatusBadge>
          {jt.within_effort_limits !== null ? (
            <StatusBadge tone={jt.within_effort_limits ? "ok" : "refused"}>
              {jt.within_effort_limits ? "joints within their limits" : "a joint is over its effort limit"}
            </StatusBadge>
          ) : null}
          {grip.tactile?.available && grip.tactile.pad_holds !== null ? (
            <StatusBadge tone={grip.tactile.pad_holds ? "ok" : "refused"}>
              {grip.tactile.pad_holds ? "pad holds" : "pad slips"}
            </StatusBadge>
          ) : null}
        </div>
        <div className="grid grid-3">
          <Stat
            label="Closest contact to slipping"
            value={grip.worst_friction_ratio === null ? "lets go" : `${pct(grip.worst_friction_ratio)} of its friction limit`}
            hint={worst ? `${worst.link}: ${formatNumber(worst.tangential_force_n)} N along, ${formatNumber(worst.normal_force_n)} N pressing; mu ${formatNumber(grip.friction_mu)}` : undefined}
          />
          <Stat
            label="Smallest grip force that holds"
            value={grip.min_grasp_force_n === null ? "none: the contacts do not oppose" : `${formatNumber(grip.min_grasp_force_n)} N per contact`}
            hint={
              grip.recommended_grasp_force_n === null
                ? undefined
                : `recommended ${formatNumber(grip.recommended_grasp_force_n)} N with safety factor ${formatNumber(grip.safety_factor)}; now ${formatNumber(grip.grasp_force_n)} N`
            }
          />
          <Stat
            label="Most loaded joint"
            value={jt.worst_utilisation === null ? "no limits given" : `${pct(jt.worst_utilisation)} of its limit`}
            hint={`${jt.busiest_joint ?? ""}${jt.includes_gravity ? ", gravity included" : ", contact forces only (no masses in the file)"}`}
          />
          <Stat
            label="Object load"
            value={`${formatNumber(loadN)} N`}
            hint={`${formatNumber(grip.object.mass_kg)} kg, acceleration ${mm3(grip.object.acceleration_m_s2)} m/s²`}
          />
          {grip.squeeze_imbalance_n > 1e-6 ? (
            <Stat
              label="Squeeze that does not cancel"
              value={`${formatNumber(grip.squeeze_imbalance_n)} N`}
              hint="the contacts do not face each other exactly; the rest pushes the object"
            />
          ) : null}
          {grip.twist?.checked && grip.twist.required_n_mm > 1e-9 ? <TwistStat twist={grip.twist} /> : null}
        </div>
        <RobotScene
          drawing={grip.drawing}
          robotFile={grip.robot_file}
          modelSha={grip.robot_file_model_sha256 ?? grip.model_sha256}
          roles={Object.fromEntries(grip.contacts.map((c) => [c.link, "contact" as const]))}
          markers={grip.contacts.map((c) => c.position_mm)}
          sphere={{ center_mm: grip.object.center_mm, radius_mm: grip.object.radius_mm }}
          label="the robot and the object it holds"
        />
        <table className="table" aria-label="Forces at each contact">
          <thead>
            <tr>
              <th>Contact</th>
              <th>Pressing</th>
              <th>Along the surface</th>
              <th>Share of the friction limit</th>
            </tr>
          </thead>
          <tbody>
            {grip.contacts.map((c, k) => (
              <tr key={`${c.link}-${k}`}>
                <td className="mono">{c.link}</td>
                <td className="mono">{formatNumber(c.normal_force_n)} N</td>
                <td className="mono">{formatNumber(c.tangential_force_n)} N</td>
                <td className="mono">{c.lets_go ? "lets go" : pct(c.friction_ratio)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {ranked.length ? (
          <table className="table" aria-label="Joint torques for this grip">
            <thead>
              <tr>
                <th>Joint</th>
                <th>Torque</th>
                <th>From the grip</th>
                <th>Share of limit</th>
              </tr>
            </thead>
            <tbody>
              {ranked.map((row) => (
                <tr key={row.name}>
                  <td className="mono">{row.name}</td>
                  <td className="mono">
                    {formatNumber(jt.torques[row.k] ?? 0)} {jt.torque_units[row.k]}
                  </td>
                  <td className="mono">
                    {formatNumber(row.contact)} {jt.torque_units[row.k]}
                  </td>
                  <td className="mono">{row.u === null ? "no limit" : pct(row.u)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
        <GripPadView grip={grip} />
        <div className="row">
          <ReceiptChip sha={grip.receipt_sha256} />
        </div>
        <EpistemicBanner>
          {grip.scope} {grip.tactile?.available ? grip.tactile.scope : ""} Masses and limits come from the robot file, which
          FormaMech has not checked against the real robot.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
