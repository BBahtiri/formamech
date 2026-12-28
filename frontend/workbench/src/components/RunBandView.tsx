import { useState } from "react";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { downloadText } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import {
  type LogAgainstBand,
  RUN_LIMIT_LABELS,
  type RunBand,
  type RunLimit,
  UNKNOWN_LABELS,
  bandCsv,
  casesOf,
  firstJoint,
} from "../lib/runBand";
import { MultiLineChart } from "./MultiLineChart";
import { Notes } from "./Notes";
import { RobotStepLink } from "./RobotStepLink";

const pct = (share: number) => `${formatNumber(Number((100 * share).toPrecision(2)))}%`;
const mm = (v: number) => `${formatNumber(Number(v.toPrecision(2)))} mm`;

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** What to do next, as a link where a step on this page does it. */
function ToDo({ step }: { step: { do: string; capability: string | null } }) {
  return step.capability ? <RobotStepLink capability={step.capability}>{sentence(step.do)}</RobotStepLink> : <>{sentence(step.do)}.</>;
}

/** What the log of the real robot says, and what to do about it. */
function LogVerdict({ log, onCount }: { log: LogAgainstBand; onCount?: () => void }) {
  const outside = log.joints.filter((j) => j.first_outside_s !== null).sort((a, b) => b.most_use - a.most_use);
  const { motion } = log;
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <h4 style={{ margin: 0 }}>{log.simulated ? "The simulated log" : "The log of the real robot"}</h4>
          <StatusBadge tone={log.fits ? "ok" : "refused"}>{log.fits ? "fits" : "does not fit"}</StatusBadge>
        </div>
        <p className="muted" style={{ margin: 0 }}>
          <span className="mono">{log.file}</span>, {log.samples} readings. The torque that robots like these need for the
          motion in the log is held against the torque that was logged: {pct(log.outside_share)} of it lies outside the band.
          {motion.most_off_mm !== null
            ? ` The tool was at most ${mm(motion.most_off_mm)} off the planned path.`
            : " The joints did not follow the planned run, so only the torque is compared."}
        </p>
        {log.explained_by.length > 0 ? (
          <ul className="stack" style={{ margin: 0, paddingLeft: 18, gap: 4 }} aria-label="What explains the log">
            {log.explained_by.map((c) => (
              <li key={c.text}>
                <strong>{sentence(c.text)}.</strong>{" "}
                <ToDo step={c} />
              </li>
            ))}
          </ul>
        ) : null}
        {!log.fits && (log.outside_share_left === null || log.outside_share_left > 0.01) ? (
          <p style={{ margin: 0 }}>
            {log.explained_by.length > 0
              ? `This does not explain all of it: ${pct(log.outside_share_left ?? 0)} still lies outside.`
              : "Neither the payload, nor friction or inertia of a joint explains it."}{" "}
            Look for a collision, a cable that pulls, or a joint whose torque is logged with another sign or unit.
          </p>
        ) : null}
        {outside.length > 0 && !log.fits ? (
          <table className="table" aria-label="Joints that leave the band">
            <thead>
              <tr>
                <th>Joint</th>
                <th>Outside for</th>
                <th>First at</th>
              </tr>
            </thead>
            <tbody>
              {outside.map((j) => (
                <tr key={j.joint}>
                  <td>{j.joint}</td>
                  <td className="mono">{pct(j.outside_share)} of the log</td>
                  <td className="mono">{formatNumber(j.first_outside_s ?? 0)} s</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
        {onCount ? (
          <div>
            <RobotStepLink capability="robotics.part_life_used" onClick={onCount}>
              Count this log in the life of your part
            </RobotStepLink>
          </div>
        ) : null}
      </div>
    </Card>
  );
}

function TorqueChart({ result }: { result: RunBand }) {
  const [joint, setJoint] = useState(() => firstJoint(result));
  const { log } = result;
  const planned = result.series.joints.find((j) => j.joint === joint);
  const logged = log?.series.joints.find((j) => j.joint === joint);
  if (!planned) return null;
  const cases = `${casesOf(result.level)} such robots`;
  const yLabel = `Torque of ${joint} (${planned.torque_unit})`;
  return (
    <div className="stack">
      <label className="row" style={{ gap: 8 }}>
        <span>Torque of</span>
        <select style={{ width: "auto" }} value={joint} onChange={(e) => setJoint(e.target.value)}>
          {result.series.joints.map((j) => (
            <option key={j.joint}>{j.joint}</option>
          ))}
        </select>
      </label>
      {log && logged ? (
        <MultiLineChart
          x={log.series.time_s}
          xLabel="Time in the log (s)"
          yLabel={yLabel}
          ariaLabel={`Logged torque of ${joint} against the band`}
          areas={[{ low: logged.low, high: logged.high, label: `${cases} need this for the logged motion`, color: "var(--chart-1)" }]}
          series={[{ label: "Logged", y: logged.torque, color: "var(--ink)", dashed: false }]}
        />
      ) : (
        <MultiLineChart
          x={result.series.time_s}
          xLabel="Time (s)"
          yLabel={yLabel}
          ariaLabel={`Torque of ${joint} over the run, with the band`}
          areas={[{ low: planned.torque.low, high: planned.torque.high, label: cases, color: "var(--chart-1)" }]}
          series={[{ label: "The robot as modelled", y: planned.torque.model, color: "var(--ink)", dashed: false }]}
        />
      )}
    </div>
  );
}

function LimitTable({ result }: { result: RunBand }) {
  const rows = Object.entries(result.limits) as [RunLimit, NonNullable<RunBand["limits"][RunLimit]>][];
  return (
    <table className="table" aria-label="How close the robots come to their limits">
      <thead>
        <tr>
          <th>Limit</th>
          <th>Half of the robots use</th>
          <th>{casesOf(result.level)} use at most</th>
          <th>Robots at the limit</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([what, c]) => (
          <tr key={what}>
            <td>
              {RUN_LIMIT_LABELS[what]} <span className="muted">({c.by})</span>
            </td>
            <td className="mono">{pct(c.expected)}</td>
            <td className="mono">{pct(c.most)}</td>
            <td>
              <StatusBadge tone={c.over === 0 ? "ok" : "refused"}>
                {c.over} of {c.robots}
              </StatusBadge>{" "}
              <span className="muted">at most {pct(c.over_at_most)} of all such robots</span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** What differs from robot to robot, and how much narrower the band gets once it is known. */
function UnknownsTable({ result }: { result: RunBand }) {
  return (
    <table className="table" aria-label="What is not known of the real robot, and what finding it out brings">
      <thead>
        <tr>
          <th>Not known</th>
          <th>What was tried</th>
          <th>Knowing it makes the band narrower by</th>
          <th>How to find out</th>
        </tr>
      </thead>
      <tbody>
        {result.makes_it_wide.map((row) => (
          <tr key={row.what}>
            <td>{UNKNOWN_LABELS[row.what]}</td>
            <td className="muted">{result.unknowns.find((u) => u.what === row.what)?.how}</td>
            <td className="mono">{row.narrower_share < 0.01 ? "under 1%" : pct(row.narrower_share)}</td>
            <td>
              {row.narrower_share < 0.01 ? (
                <span className="muted">not worth it for this run</span>
              ) : (
                <ToDo step={row} />
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** robotics.run_band: how far the real robot may be off a planned run, and whether its log fits. */
export function RunBandView({ result, onCount }: { result: RunBand; onCount?: () => void }) {
  const { tool, log, series } = result;
  const cases = casesOf(result.level);
  const [low, high] = result.payload.range_kg;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Real robot against the plan</h3>
          {log === null ? <StatusBadge tone="unverified">computed, no log of the robot yet</StatusBadge> : null}
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <p className="muted" style={{ margin: 0 }}>
          {result.robots} robots that could all be the real {result.robot} drove the same run of {formatNumber(result.duration_s)} s
          {high > 0 ? `, with ${formatNumber(low)} to ${formatNumber(high)} kg on ${result.payload.link}` : ""}. Each has its
          own friction, masses and position control, as listed below.
        </p>
        {log ? <LogVerdict log={log} {...(onCount && result.limits.part ? { onCount } : {})} /> : null}
        <div className="grid grid-3">
          <Card>
            <Stat
              label="The tool leaves its path by at most"
              value={mm(tool.most_off_mm)}
              hint={`in ${cases} cases; half stay within ${mm(tool.expected_off_mm)}`}
            />
          </Card>
          <Card>
            <Stat
              label="At any moment it is off its place by at most"
              value={mm(tool.most_off_in_time_mm)}
              hint="being early or late on the path counts here"
            />
          </Card>
          <Card>
            <Stat label="Where it stops, it is off by at most" value={mm(tool.at_the_end_mm)} hint={`in ${cases} cases`} />
          </Card>
        </div>
        <div className="grid grid-2" style={{ alignItems: "end" }}>
          <div className="stack">
            <span>Tool off its path</span>
            <MultiLineChart
              x={series.time_s}
              xLabel="Time (s)"
              yLabel="Tool off its path (mm)"
              ariaLabel="How far the tool is off the planned path over the run"
              areas={[
                {
                  low: series.time_s.map(() => 0),
                  high: series.tool_off_mm.most,
                  label: `${cases} such robots`,
                  color: "var(--chart-1)",
                },
              ]}
              series={[{ label: "The robot as modelled", y: series.tool_off_mm.model, color: "var(--ink)", dashed: false }]}
            />
          </div>
          <TorqueChart result={result} />
        </div>
        <LimitTable result={result} />
        <UnknownsTable result={result} />
        <Notes items={result.warnings} label="Warnings about the band" />
        <Notes
          items={result.not_checked.filter((c) => c.what === "part").map((c) => `Your part was not judged: ${c.why}.`)}
          label="What was not judged"
        />
        <div className="row">
          <Button variant="tertiary" onClick={() => downloadText("run_band.csv", bandCsv(result))}>
            Download the band as CSV
          </Button>
        </div>
        <EpistemicBanner>
          {result.scope} Claim: {result.claim_level}.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
