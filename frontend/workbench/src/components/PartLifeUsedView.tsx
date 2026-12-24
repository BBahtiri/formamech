import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Spinner, Stat, StatusBadge, WindowBar } from "../kit";
import {
  type CountedLog,
  LIFE_STATES,
  PART_LIFE_USED,
  type PartLifeUsed,
  RANGE_CAUSES,
  hoursInWords,
  isPartLifeUsed,
  shareInWords,
  usedInWords,
} from "../lib/partLifeUsed";
import { refreshProjectViews } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { Notes } from "./Notes";
import { RobotStepLink } from "./RobotStepLink";

const many = (n: number, one: string) => `${n.toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;

function LogsTable({
  result,
  busy,
  onForget,
  onCountAgain,
}: {
  result: PartLifeUsed;
  busy: boolean;
  onForget: (n: number) => void;
  onCountAgain?: ((entry: CountedLog) => void) | undefined;
}) {
  const { entries, life } = result;
  return (
    <table className="table" aria-label="The logs that were counted">
      <thead>
        <tr>
          <th>Log</th>
          <th>Done</th>
          <th>Carried</th>
          <th>Highest stress</th>
          <th>Share of the life used</th>
          <th>Read at</th>
          <th>Change</th>
        </tr>
      </thead>
      <tbody>
        {entries.map((e, k) => (
          <tr key={e.log.sha256}>
            <td>
              {k + 1}. {e.log.source === "simulated" ? "Simulated run" : "Log of the robot"}
              <div className="muted mono" style={{ overflowWrap: "anywhere" }}>
                {e.log.file}
              </div>
            </td>
            <td className="mono">
              {many(e.times, "time")}
              <div className="muted">{formatNumber(e.duration_s)} s each</div>
            </td>
            <td className="mono">{e.payload ? `${formatNumber(e.payload.mass_kg)} kg` : "nothing"}</td>
            <td className="mono">{formatNumber(e.peak_mpa)} MPa</td>
            <td className="mono">{shareInWords(life.shares[k] ?? 0)}</td>
            <td className="mono">
              {formatNumber(e.reading.sample_rate_hz)} Hz
              {e.range_from.some((c) => c.what === "slow_log") ? <div className="muted">needs {formatNumber(Math.ceil(e.reading.enough_hz))} Hz</div> : null}
            </td>
            <td>
              <div className="row" style={{ gap: 8 }}>
                {onCountAgain ? (
                  <Button variant="tertiary" disabled={busy} onClick={() => onCountAgain(e)} aria-label={`Change how log ${k + 1} is counted`}>
                    Change
                  </Button>
                ) : null}
                <Button variant="tertiary" disabled={busy} onClick={() => onForget(k + 1)} aria-label={`Forget log ${k + 1}`}>
                  Forget
                </Button>
              </div>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Starts the record again at zero, after a question: the list of the old part's logs is not kept. */
function NewPart({ busy, onStart }: { busy: boolean; onStart: () => void }) {
  const [asked, setAsked] = useState(false);
  if (!asked) {
    return (
      <Button variant="tertiary" disabled={busy} onClick={() => setAsked(true)}>
        The part was replaced
      </Button>
    );
  }
  return (
    <div className="row" role="group" aria-label="Start again with a new part">
      <span>Start at zero with the new part? The sum of the old one is kept, the list of its logs is not.</span>
      <Button disabled={busy} onClick={onStart}>
        Start at zero
      </Button>
      <Button variant="tertiary" onClick={() => setAsked(false)}>
        Cancel
      </Button>
    </div>
  );
}

/** Where the evidence puts the life used, against the crack at 100%. */
function UsedBar({ result }: { result: PartLifeUsed }) {
  const { used, used_range } = result.life;
  const [low = 0, high = 0] = used_range;
  const most = Math.min(Math.max(1, high), 2);
  return (
    <div className="stack" style={{ gap: 4 }}>
      <WindowBar
        label="Life used, where 100% is the start of a crack"
        domain={[0, most]}
        min={0}
        max={1}
        points={[Math.min(used, most)]}
        interval={[Math.min(low, most), Math.min(high, most)]}
        display={`${usedInWords(result)} used`}
      />
      <span className="muted">The outlined bar is the whole life, up to the start of a crack. Eight of ten parts like this one lie in the filled span.</span>
    </div>
  );
}

/** robotics.part_life_used: what the part on the robot has been through, and what is left of its life. */
export function PartLifeUsedView({ result, onCountAgain }: { result: PartLifeUsed; onCountAgain?: (entry: CountedLog) => void }) {
  const qc = useQueryClient();
  const [now, setNow] = useState(result);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const change = async (args: Record<string, unknown>) => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke(PART_LIFE_USED, { robot: now.robot_file, ...args }, false);
      if (env.ok && isPartLifeUsed(env.result)) {
        setNow(env.result);
        refreshProjectViews(qc);
      } else setError(env.error_message ?? "The record could not be changed.");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const { life, entries, part, earlier_parts: earlier } = now;
  const state = LIFE_STATES[life.state];
  const [least = 0, longest = 0] = life.hours_left_range;
  const words = (h: number) => hoursInWords(h, life.most_hours);
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Life your part has used</h3>
          {entries.length ? <StatusBadge tone={state.tone}>{state.label}</StatusBadge> : <StatusBadge>nothing counted yet</StatusBadge>}
          <ReceiptChip sha={now.receipt_sha256} />
          {busy ? <Spinner label="Changing the record" /> : null}
        </div>
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {entries.length ? (
          <>
            <p style={{ margin: 0 }}>{state.todo}</p>
            <UsedBar result={now} />
            <div className="grid grid-3">
              <Card>
                <Stat
                  label="Left at this work"
                  value={<span className="mono">{least >= life.most_hours ? words(least) : `at least ${words(least)}`}</span>}
                  hint={
                    least >= life.most_hours
                      ? "nine of ten parts like this one last longer than that, if the robot goes on like this"
                      : `nine of ten parts like this one last longer, if the robot goes on like this. The middle one lasts ${words(life.hours_left)}, one in ten ${longest >= life.most_hours ? "" : "over "}${words(longest)}`
                  }
                />
              </Card>
              <Card>
                <Stat label="Work counted" value={<span className="mono">{words(life.hours)}</span>} hint={`${many(entries.length, "log")}, each as often as the robot did it`} />
              </Card>
              <Card>
                <Stat
                  label="Highest stress in any log"
                  value={<span className="mono">{`${formatNumber(Number(life.peak_mpa.toPrecision(3)))} MPa`}</span>}
                  hint={`allowable ${formatNumber(life.allowable_mpa)} MPa; above it the part may bend, which no count of cycles shows`}
                />
              </Card>
            </div>
            <LogsTable result={now} busy={busy} onForget={(entry) => void change({ action: "forget", entry })} onCountAgain={onCountAgain} />
          </>
        ) : (
          <p style={{ margin: 0 }}>The new part starts at zero. Add the first log of the robot, or a simulated run.</p>
        )}
        {now.narrower.length ? (
          <section className="stack" style={{ gap: 6 }} aria-label="What would narrow the range">
            <h4 style={{ margin: 0 }}>What would narrow the range</h4>
            <ul className="stack" style={{ margin: 0, paddingLeft: 18, gap: 4 }}>
              {now.narrower.map((n) => (
                <li key={n.what}>
                  {RANGE_CAUSES[n.what] ?? n.what} <span className="mono muted">(up to {formatNumber(Number(n.times.toPrecision(2)))} times the damage)</span>: {n.do}.
                </li>
              ))}
            </ul>
          </section>
        ) : null}
        <Notes items={now.warnings} label="Warnings about the logs" />
        {earlier.length ? (
          <p className="muted" style={{ margin: 0 }}>
            Parts before this one:{" "}
            {earlier.map((p) => `${many(p.runs, "log")} over ${words(p.hours)}, at most ${shareInWords(p.used_range[1] ?? p.used)} used`).join("; ")}.
          </p>
        ) : null}
        <div className="row">
          <RobotStepLink capability="robotics.part_life">How long it should last, before the robot works</RobotStepLink>
          <NewPart busy={busy} onStart={() => void change({ action: "new_part" })} />
        </div>
        <p className="muted" style={{ margin: 0 }}>
          The part of <span className="mono">{part.workspace_dir}</span> on {part.mounted_on} of {part.robot}, {now.judged_by.material.name}. S-N law:{" "}
          {now.judged_by.fatigue_material.source}. {now.spread.basis} The record is <span className="mono">{now.record_file}</span>.
        </p>
        <EpistemicBanner>
          {now.scope} Claim: {now.claim_level}.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
