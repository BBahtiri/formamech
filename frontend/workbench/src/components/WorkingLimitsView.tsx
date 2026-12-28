import { Link } from "react-router-dom";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import { downloadText } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import {
  LIMIT_LABELS,
  type LimitName,
  type MoveLimits,
  type WalkLimits,
  type WorkingLimits,
  curveOf,
  edgeInWords,
  limitsCsv,
  paceOf,
  restInWords,
  speedOf,
} from "../lib/workingLimits";
import { Notes } from "./Notes";
import { RobotStepLink } from "./RobotStepLink";
import { XYChart } from "./XYChart";

const pct = (share: number) => `${Math.round(100 * share)}%`;
const COLORS: Partial<Record<LimitName, string>> = {
  joint_speed: "var(--chart-1)",
  joint_torque: "var(--chart-3)",
  motor_heat: "var(--chart-4)",
  part: "var(--chart-2)",
  grasp: "var(--chart-5)",
};

function MoveChart({ result }: { result: MoveLimits }) {
  const pace = paceOf(result);
  const edge = result.limits.filter((e) => pace.of(e) !== null);
  const alone = (["joint_speed", "joint_torque", "motor_heat", "part", "grasp"] as const)
    .map((what) => ({ what, ...curveOf(result, what, pace) }))
    .filter((c) => c.x.length > 1);
  return (
    <XYChart
      ariaLabel="How fast the move can be for each payload, and how fast each limit alone would allow"
      xLabel="Payload (kg)"
      yLabel={pace.axis}
      series={[
        {
          label: "As fast as it can work",
          x: edge.map((e) => e.payload_kg),
          y: edge.map((e) => pace.of(e) ?? 0),
          color: "var(--ink)",
          dashed: false,
        },
        ...alone.map((c) => ({
          label: `${LIMIT_LABELS[c.what]} alone`,
          x: c.x,
          y: c.y,
          color: COLORS[c.what] ?? "var(--ink-muted)",
          dashed: true,
        })),
      ]}
    />
  );
}

function WalkChart({ result }: { result: WalkLimits }) {
  const edge = result.limits.filter((e) => e.speed_mm_s !== null);
  const dots = (label: string, holds: boolean, color: string) => {
    const walks = result.walks.filter((w) => w.holds === holds);
    return { label, x: walks.map((w) => w.payload_kg), y: walks.map((w) => w.speed_mm_s), color, markers: true };
  };
  return (
    <XYChart
      ariaLabel="How fast the robot walks with each payload, and every walk that was tried"
      xLabel="Payload (kg)"
      yLabel="Walking speed (mm/s)"
      series={[
        {
          label: "As fast as it can walk",
          x: edge.map((e) => e.payload_kg),
          y: edge.map((e) => e.speed_mm_s ?? 0),
          color: "var(--ink)",
          dashed: false,
        },
        dots("Walk within every limit", true, "var(--chart-2)"),
        dots("Walk that was too much", false, "var(--danger)"),
      ]}
    />
  );
}

function EdgeTable({ result }: { result: WorkingLimits }) {
  const walk = result.task === "walk";
  return (
    <table className="table" aria-label="The fastest for each payload and what stops it">
      <thead>
        <tr>
          <th>Payload</th>
          <th>{walk ? "Fastest walk" : "Fastest move"}</th>
          <th>What stops it</th>
          <th>Used of the other limits there</th>
        </tr>
      </thead>
      <tbody>
        {result.limits.map((e, k) => (
          <tr key={e.payload_kg}>
            <td className="mono">{formatNumber(e.payload_kg)} kg</td>
            <td className="mono">
              {edgeInWords(result, k)}
              {"step_length_mm" in e && e.step_length_mm !== null ? (
                <div className="muted">{formatNumber(e.step_length_mm)} mm steps</div>
              ) : null}
              {"tool_speed_mm_s" in e && e.tool_speed_mm_s !== null ? (
                <div className="muted">up to {formatNumber(Math.round(e.tool_speed_mm_s))} mm/s</div>
              ) : null}
            </td>
            <td>{e.stopped_by ? e.stopped_by.text : "nothing within what was tried"}</td>
            <td>{restInWords(e.uses, e.stopped_by) || "none"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** The edge driven in closed loop: a servo with torque limits, friction and the payload. */
function Trials({ result }: { result: MoveLimits }) {
  if (result.trials.length === 0) return null;
  return (
    <table className="table" aria-label="The edge driven in a simulation with the robot's own position control">
      <caption className="muted" style={{ textAlign: "left" }}>
        Driven at the edge, with position control, torque limits, friction and the payload
      </caption>
      <thead>
        <tr>
          <th>Payload</th>
          <th>Move</th>
          <th>Highest torque</th>
          <th>Off its way</th>
          <th>Your part</th>
          <th>Result</th>
        </tr>
      </thead>
      <tbody>
        {result.trials.map((t) => (
          <tr key={t.payload_kg}>
            <td className="mono">{formatNumber(t.payload_kg)} kg</td>
            <td className="mono">{formatNumber(t.move_time_s)} s</td>
            <td>
              <span className="mono">{pct(t.peak_torque_share)}</span> of {t.busiest_joint}
            </td>
            <td className="mono">{formatNumber(Number(t.tool_off_mm.toPrecision(2)))} mm</td>
            <td className="mono">{t.part_stress_share === undefined ? "not checked" : `${pct(t.part_stress_share)} of its limit`}</td>
            <td>
              <StatusBadge tone={t.holds ? "ok" : "refused"}>{t.holds ? "holds" : "does not hold"}</StatusBadge>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** What the edge was judged by, and what the project does not know yet. */
function JudgedBy({ result }: { result: WorkingLimits }) {
  return (
    <div className="grid grid-2">
      <Card>
        <h4 style={{ marginTop: 0 }}>Judged by</h4>
        <ul className="stack" style={{ margin: 0, paddingLeft: 18, gap: 4 }}>
          {result.checked.map((c) => (
            <li key={c.what}>
              {LIMIT_LABELS[c.what]}: <span className="muted">{c.with}</span>
            </li>
          ))}
        </ul>
      </Card>
      <Card>
        <h4 style={{ marginTop: 0 }}>Not judged</h4>
        {result.not_checked.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            Every limit that FormaMech knows for this task was judged.
          </p>
        ) : (
          <ul className="stack" style={{ margin: 0, paddingLeft: 18, gap: 4 }}>
            {result.not_checked.map((c) => (
              <li key={`${c.what}-${c.why}`}>
                {LIMIT_LABELS[c.what]}: <span className="muted">{c.why}.</span>{" "}
                {c.capability?.startsWith("robotics.") ? (
                  <RobotStepLink capability={c.capability} />
                ) : c.capability ? (
                  <Link to={capabilityHref(c.capability)}>{capabilityLabel(c.capability)}</Link>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}

/** robotics.working_limits: how heavy and how fast the robot can work, and what stops it. */
export function WorkingLimitsView({ result, onLookAt }: { result: WorkingLimits; onLookAt?: () => void }) {
  const { heaviest, limits } = result;
  const middle = Math.floor((limits.length - 1) / 2);
  const walk = result.task === "walk";
  const at = (k: number) => limits[k]?.stopped_by?.text ?? "nothing stops it within what was tried";
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Payload and speed limits</h3>
          <StatusBadge tone="unverified">computed, not a rating</StatusBadge>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <p className="muted" style={{ margin: 0 }}>
          {walk
            ? `${result.robot} walking ${result.gait.steps} steps on flat ground, ${formatNumber(result.gait.single_support_s)} s on one foot, with the payload on ${result.payload_link}. ${result.walks.length} walks were tried, in longer and longer steps${result.walked_in_mujoco ? ". The fastest with each payload got there in MuJoCo too" : ""}.`
            : `${result.robot} in a straight joint move from (${result.from_joint_positions.map((v) => formatNumber(Math.round(v))).join(", ")}) to (${result.to_joint_positions.map((v) => formatNumber(Math.round(v))).join(", ")})${result.as_in_the_last_run ? ", the last one driven with the safety filter" : ""}, with the payload on ${result.payload_link}.`}
        </p>
        <div className="grid grid-3">
          <Card>
            <Stat
              label={walk ? "Heaviest payload it walked with" : "Heaviest payload"}
              value={heaviest.payload_kg === null ? "none" : `${formatNumber(heaviest.payload_kg)} kg`}
              hint={
                heaviest.stopped_by
                  ? `more, and ${heaviest.stopped_by.text}`
                  : "the heaviest that was asked for, the robot may take more"
              }
            />
          </Card>
          <Card>
            <Stat label="Fastest with nothing on it" value={edgeInWords(result, 0)} hint={`faster, and ${at(0)}`} />
          </Card>
          {middle > 0 && speedOf(result, middle) !== null ? (
            <Card>
              <Stat
                label={`Fastest with ${formatNumber(limits[middle]?.payload_kg ?? 0)} kg`}
                value={edgeInWords(result, middle)}
                hint={`faster, and ${at(middle)}`}
              />
            </Card>
          ) : null}
        </div>
        {walk ? <WalkChart result={result} /> : <MoveChart result={result} />}
        <EdgeTable result={result} />
        <p className="muted" style={{ margin: 0 }}>
          This is the edge. Plan 10% slower than it: the controller needs some room for what a plan does not see.
        </p>
        {walk ? null : <Trials result={result} />}
        <Notes items={result.warnings} label="Warnings about the limits" />
        <JudgedBy result={result} />
        <div className="row">
          {result.look_at ? (
            <RobotStepLink capability={result.look_at.capability} onClick={onLookAt}>
              {walk ? "Look at the walk with the heaviest payload" : "Drive this move in the simulation"}
            </RobotStepLink>
          ) : null}
          <Button variant="tertiary" onClick={() => downloadText("working_limits.csv", limitsCsv(result))}>
            Download the limits as CSV
          </Button>
        </div>
        <EpistemicBanner>
          {result.scope} Claim: {result.claim_level}.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
