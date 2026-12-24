import { useState } from "react";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import {
  type PartLife,
  type WalkVariable,
  WALK_VARIABLES,
  againstOneWalk,
  hardestWalks,
  lifeVerdict,
  likelyRange,
  stepsInWords,
  walksCsv,
} from "../lib/partLife";
import { downloadText } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import { Notes } from "./Notes";
import { RobotStepLink } from "./RobotStepLink";
import { XYChart } from "./XYChart";

const pct = (v: number) => `${formatNumber(Number((100 * v).toPrecision(2)))}%`;

function Ranges({ result }: { result: PartLife }) {
  const { ranges } = result;
  const span = (v: number[], unit: string) => (
    <span className="mono">{v[0] === v[1] ? `${formatNumber(v[0] ?? 0)} ${unit}` : `${formatNumber(v[0] ?? 0)} to ${formatNumber(v[1] ?? 0)} ${unit}`}</span>
  );
  return (
    <p className="muted" style={{ margin: 0 }}>
      {result.walks_counted} walks of {result.robot} count, {formatNumber(result.steps_walked)} steps in all, each with its
      own payload of {span(ranges.payload_kg, "kg")} on {result.payload_link}, steps of {span(ranges.step_length_mm, "mm")},{" "}
      {span(ranges.single_support_s, "s")} on one foot per step
      {(ranges.push_n[1] ?? 0) > 0 ? (
        <>
          {" "}
          and one push of {span(ranges.push_n, "N")} on {ranges.push_link} from any side
        </>
      ) : null}
      .
    </p>
  );
}

/** What each walk did to the part, against one thing that differed between them. */
function WalksChart({ result }: { result: PartLife }) {
  const [chosen, setChosen] = useState<WalkVariable>(result.wear[0]?.what ?? "payload_kg");
  if (result.wear.length === 0) return null;
  const { label, axis, of } = WALK_VARIABLES[chosen];
  const there = result.walks.filter((w) => w.walked);
  const others = result.walks.filter((w) => !w.walked);
  const dots = (name: string, walks: typeof there, color: string) => ({
    label: name,
    x: walks.map(of),
    y: walks.map((w) => w.peak_von_mises_mpa),
    color,
    markers: true,
  });
  return (
    <div className="stack">
      <label className="row" style={{ gap: 8 }}>
        <span>Compare the walks by</span>
        <select style={{ maxWidth: 240 }} value={chosen} onChange={(e) => setChosen(e.target.value as WalkVariable)}>
          {result.wear.map((w) => (
            <option key={w.what} value={w.what}>
              {WALK_VARIABLES[w.what].label}
            </option>
          ))}
        </select>
      </label>
      <XYChart
        ariaLabel={`Highest stress in the part in each walk against its ${label.toLowerCase()}`}
        xLabel={axis}
        yLabel="Highest von Mises stress (MPa)"
        series={[
          dots("Walk that got there", there, "var(--chart-2)"),
          dots("Walk that stopped or fell", others, "var(--danger)"),
          dots("The middle walk", [result.one_walk], "var(--chart-3)"),
        ]}
      />
    </div>
  );
}

/** robotics.part_life: how long the user's part on a walking robot lasts when no two walks are the same. */
export function PartLifeView({ result, onLookAtWorst }: { result: PartLife; onLookAtWorst?: () => void }) {
  const v = lifeVerdict(result);
  const { life, one_walk: one, peak, part, wear, evidence } = result;
  const most = wear[0];
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Life of the part over varied walks</h3>
          <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <Ranges result={result} />
        <Notes items={result.reasons} label="Why" />
        <div className="grid grid-3">
          <Card>
            <Stat
              label="Steps until a crack starts"
              value={stepsInWords(life.steps_to_crack, life.most_counted)}
              hint={`${likelyRange(result)}${life.walking_hours === null ? "" : `. About ${formatNumber(life.walking_hours)} hours of walking`}`}
            />
          </Card>
          <Card>
            <Stat
              label="One walk repeated would say"
              value={stepsInWords(one.steps_to_crack, life.most_counted)}
              hint={againstOneWalk(result)}
            />
          </Card>
          <Card>
            <Stat
              label="What wears the part most"
              value={most?.clear ? WALK_VARIABLES[most.what].label : "nothing stands out"}
              hint={
                wear.length
                  ? `rank correlation with the damage of a step: ${wear.map((w) => `${WALK_VARIABLES[w.what].label.toLowerCase()} ${formatNumber(w.rank_correlation)}${w.clear ? "" : " (could be chance)"}`).join(", ")}`
                  : "every walk was given the same"
              }
            />
          </Card>
          <Card>
            <Stat
              label="Highest stress in any walk"
              value={`${pct(peak.utilisation)} of its limit`}
              hint={`${formatNumber(peak.von_mises_mpa)} MPa of ${formatNumber(peak.stress_limit_mpa)} MPa, at (${peak.xyz_mm.map((c) => formatNumber(c)).join(", ")}) mm`}
            />
          </Card>
          <Card>
            <Stat
              label="Damage over the service life"
              value={life.damage === null ? "beyond 1" : formatNumber(life.damage)}
              hint={`over ${formatNumber(life.service_steps)} steps, with a budget of ${formatNumber(life.max_damage)}; a crack starts at 1`}
            />
          </Card>
          <Card>
            <Stat
              label="Its own vibration"
              value={`${pct(Math.abs(evidence.softer_mount_changes))} ${evidence.softer_mount_changes < 0 ? "less" : "more"}`}
              hint={`stress on a slightly softer mount with half the damping, in the walk where that changes most. The vibration counts in the life; beyond ${pct(evidence.softer_mount_tolerance)} the life is not judged`}
            />
          </Card>
        </div>
        <WalksChart result={result} />
        <table className="table" aria-label="The walks that did the most to the part">
          <thead>
            <tr>
              <th>Walk</th>
              <th>Payload</th>
              <th>Step length</th>
              <th>On one foot</th>
              <th>Push</th>
              <th>Highest stress</th>
              <th>Share of the damage</th>
            </tr>
          </thead>
          <tbody>
            {hardestWalks(result).map(({ number, walk }) => (
              <tr key={number}>
                <td>
                  {number}
                  {walk.walked ? null : <div className="muted">{walk.end}</div>}
                </td>
                <td className="mono">{formatNumber(walk.payload_kg)} kg</td>
                <td className="mono">{formatNumber(walk.step_length_mm)} mm</td>
                <td className="mono">{formatNumber(walk.single_support_s)} s</td>
                <td className="mono">
                  {walk.push_n > 0 ? `${formatNumber(walk.push_n)} N` : "none"}
                  {walk.push_start_s === null ? null : <div className="muted">at {formatNumber(walk.push_start_s)} s</div>}
                </td>
                <td className="mono">{formatNumber(walk.peak_von_mises_mpa)} MPa</td>
                <td className="mono">{walk.damage_share === null ? "not counted" : pct(walk.damage_share)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="row">
          <RobotStepLink capability={result.look_at_worst.capability} onClick={onLookAtWorst}>
            {`Look at walk ${result.worst_walk}, the hardest on the part`}
          </RobotStepLink>
          <Button variant="tertiary" onClick={() => downloadText("part_life_walks.csv", walksCsv(result))}>
            Download every walk as CSV
          </Button>
          <RobotStepLink capability="robotics.part_life_used">Keep count while the robot works</RobotStepLink>
        </div>
        <Notes items={result.warnings} label="Warnings about the life of the part" />
        <p className="muted" style={{ margin: 0 }}>
          {part.material.name}, {formatNumber(part.mass_kg * 1000)} g, held at {part.mount_faces.join(", ")}. S-N law:{" "}
          {result.fatigue_material.source}
        </p>
        <EpistemicBanner>
          {result.scope} Claim: {result.claim_level}.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
