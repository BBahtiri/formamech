import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import type { ContactLogCheck, StopEvent } from "../lib/contactLog";
import { downloadText, toCsv } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import { type Band, MultiLineChart } from "./MultiLineChart";
import { RobotStepLink } from "./RobotStepLink";

const pct = (v: number) => `${Math.round(100 * v)}%`;
const times = (n: number, what: string) => `${what} ${n === 1 ? "once" : `${n} times`}`;

const ENDED: Record<StopEvent["ended"], string> = {
  log_end: "until the log ends",
  moved: "until the tool moved again",
  released: "until the force went away",
};

/** Slip, jam or neither, each as its own badge. */
function Verdict({ check }: { check: ContactLogCheck }) {
  const { slip, jam } = check;
  return (
    <>
      {!slip.one_surface ? (
        <StatusBadge tone="fallback">slip cannot be told</StatusBadge>
      ) : slip.event_count > 0 ? (
        <StatusBadge tone="refused">{times(slip.event_count, "slipped")}</StatusBadge>
      ) : (
        <StatusBadge tone="ok">no slip</StatusBadge>
      )}
      {!jam.checked ? (
        <StatusBadge tone="neutral">jam not checked</StatusBadge>
      ) : jam.jam_count > 0 ? (
        <StatusBadge tone="refused">{times(jam.jam_count, "jammed")}</StatusBadge>
      ) : (
        <StatusBadge tone="ok">no jam</StatusBadge>
      )}
    </>
  );
}

function PressStat({ check }: { check: ContactLogCheck }) {
  const { slip, settings } = check;
  const high = slip.measured_range_n?.[1];
  return (
    <Stat
      label="Press with at least"
      value={slip.press_with_at_least_n === null ? `more than ${formatNumber(high ?? 0)} N` : `${formatNumber(slip.press_with_at_least_n)} N`}
      hint={
        slip.suggested_press_n === null
          ? `${formatNumber(slip.largest_sideways_force_n)} N sideways is more than your fingertip held at any squeeze it was measured at`
          : `to carry the ${formatNumber(slip.largest_sideways_force_n)} N sideways; ${formatNumber(slip.suggested_press_n)} N with safety factor ${formatNumber(settings.safety_factor)}`
      }
    />
  );
}

function JamStat({ check }: { check: ContactLogCheck }) {
  const { jam, settings } = check;
  if (!jam.checked) return <Stat label="Jam" value="not checked" hint={jam.reason ?? undefined} />;
  const behind = Math.max(0, ...jam.events.map((e) => e.behind_mm ?? 0));
  return (
    <Stat
      label="Stopped behind its command by"
      value={jam.events.length ? `${formatNumber(behind)} mm` : "never stopped"}
      hint={`more than ${formatNumber(settings.jam_behind_mm)} mm under load counts as a jam`}
    />
  );
}

/** robotics.contact_log_check: the log's forces against the slip limit, the stretches found, and what to do. */
export function ContactLogView({ check }: { check: ContactLogCheck }) {
  const { slip, jam, contact, series, log } = check;
  const own = slip.limit === "own_fingertip";
  const bands: Band[] = [
    ...(slip.one_surface ? slip.events : []).map((e) => ({ from: e.start_s, to: e.end_s, label: "slip", color: "var(--warning)" })),
    ...jam.events
      .filter((e) => e.kind === "jam")
      .map((e) => ({ from: e.start_s, to: e.end_s, label: "jam", color: "var(--danger)" })),
  ];
  const outside = slip.share_outside_measured_squeezes ?? 0;
  const events = [...(slip.one_surface ? slip.events : []), ...jam.events].sort((a, b) => a.start_s - b.start_s);
  const found = (slip.one_surface ? slip.event_count : 0) + jam.event_count;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Contact log{check.robot ? ` of ${check.robot}` : ""}</h3>
          <Verdict check={check} />
        </div>
        <div className="grid grid-3">
          <Stat
            label={own ? "Closest to slipping off your fingertip" : "Closest to slipping"}
            value={`${pct(slip.highest_use_of_limit)} of its limit`}
            hint={`friction ${formatNumber(slip.friction_mu)}${slip.friction_from === "default" ? " (the default; give your own)" : ""}, held for ${formatNumber(1000 * check.settings.min_slip_s)} ms`}
          />
          <PressStat check={check} />
          <JamStat check={check} />
          <Stat
            label="Friction the log shows"
            value={formatNumber(slip.friction_shown)}
            hint="the most it carried sideways, as a share of the press; the real friction is at least this on one surface"
          />
          <Stat
            label="In contact for"
            value={`${formatNumber(contact.contact_s)} s`}
            hint={`of ${formatNumber(log.duration_s)} s; pressed along ${contact.normal_axis}${contact.chosen_by === "log" ? " (most of the force)" : ""} with up to ${formatNumber(contact.largest_pressing_force_n)} N`}
          />
        </div>
        {!slip.one_surface ? (
          <p>
            The contact carried {formatNumber(slip.friction_shown)} times its press sideways, more than friction{" "}
            {formatNumber(slip.friction_mu)} can on one surface facing {contact.normal_axis}. Either the friction is higher, the
            press points along another axis, or the tool also leans on a second surface, such as the wall of a hole. Slips
            are not counted until that is settled.
          </p>
        ) : null}
        {outside > 0 ? (
          <p className="muted">
            {pct(outside)} of the contact pressed outside the squeezes your fingertip was measured at; plain friction was used
            there.
          </p>
        ) : null}
        <MultiLineChart
          ariaLabel="Force along the surface against the limit at which the contact slips, over time"
          x={series.times_s}
          xLabel="Time (s)"
          yLabel="Force (N)"
          series={[
            { label: "Sideways force", y: series.sideways_force_n, color: "var(--chart-2)" },
            { label: own ? "Your fingertip slips from here" : "It slips from here", y: series.slip_limit_n, color: "var(--chart-1)" },
          ]}
          bands={bands}
        />
        {series.speed_mm_s ? (
          <MultiLineChart
            ariaLabel="Speed of the tool against the speed of its command, over time"
            x={series.times_s}
            xLabel="Time (s)"
            yLabel="Speed (mm/s)"
            series={[
              { label: "Tool", y: series.speed_mm_s, color: "var(--chart-2)" },
              ...(series.commanded_speed_mm_s
                ? [{ label: "Command", y: series.commanded_speed_mm_s, color: "var(--chart-1)" }]
                : []),
            ]}
            bands={bands.filter((b) => b.label === "jam")}
          />
        ) : null}
        {events.length ? (
          <table className="table" aria-label="What happened in the log">
            <thead>
              <tr>
                <th>From</th>
                <th>For</th>
                <th>What</th>
                <th>Force</th>
              </tr>
            </thead>
            <tbody>
              {events.map((e) => (
                <tr key={`${e.kind}${e.start_s}`}>
                  <td className="mono">{formatNumber(e.start_s)} s</td>
                  <td className="mono">{formatNumber(e.duration_s)} s</td>
                  <td>
                    {e.kind === "slip"
                      ? "slips"
                      : `${e.kind === "jam" ? "jams" : "pushes without moving"}${e.behind_mm === null ? "" : `, ${formatNumber(e.behind_mm)} mm behind its command`}, ${ENDED[e.ended]}`}
                  </td>
                  <td className="mono">
                    {e.kind === "slip"
                      ? `${formatNumber(e.sideways_force_n)} N sideways, ${formatNumber(e.pressing_force_n)} N pressing`
                      : `up to ${formatNumber(e.peak_force_n)} N`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
        {found > events.length ? (
          <p className="muted">
            {found} stretches were found; the {events.length} longest are listed and marked.
          </p>
        ) : null}
        {slip.one_surface && slip.event_count > 0 ? (
          <p>
            Next: <RobotStepLink capability="robotics.robot_grasp_check">check the grip</RobotStepLink> with
            {slip.suggested_press_n === null ? " a harder squeeze" : ` ${formatNumber(slip.suggested_press_n)} N`}
            {own ? "" : ", or "}
            {own ? null : (
              <RobotStepLink capability="robotics.fingertip_pad">put your own soft fingertip on the robot</RobotStepLink>
            )}
            .
          </p>
        ) : null}
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "contact_events.csv",
                [
                  "kind,start_s,end_s,sideways_n,pressing_n,peak_n,behind_mm",
                  ...events.map((e) =>
                    e.kind === "slip"
                      ? [e.kind, e.start_s, e.end_s, e.sideways_force_n, e.pressing_force_n, "", ""].join(",")
                      : [e.kind, e.start_s, e.end_s, "", "", e.peak_force_n, e.behind_mm ?? ""].join(","),
                  ),
                ].join("\n"),
              )
            }
          >
            Download the events as CSV
          </Button>
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "contact_forces.csv",
                toCsv([
                  { header: "t_s", values: series.times_s },
                  { header: "pressing_n", values: series.pressing_force_n },
                  { header: "sideways_n", values: series.sideways_force_n },
                  { header: "slip_limit_n", values: series.slip_limit_n },
                ]),
              )
            }
          >
            Download the forces as CSV
          </Button>
          <ReceiptChip sha={check.receipt_sha256} />
        </div>
        <EpistemicBanner>{check.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
