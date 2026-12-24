import type { BandCheckSummary, Envelope } from "../api/types";
import { Card, Stat, StatusBadge } from "../kit";
import { BAND_NAMES, HOLDS, RECHECK_BANDS, checksText, type BandRecheckDoc, type BandsOf } from "../lib/bandChecks";
import { percent } from "../lib/partLoads";
import { useLedgerVerification } from "../lib/queries";
import { CapabilityTool } from "./CapabilityTool";
import { Limits, Warnings } from "./PartAnswers";
import { duration } from "./TaughtSolver";

/** One line: do the bands hold, and how often that was looked at. */
export function BandCheckLine({ of, prefix }: { of: BandCheckSummary; prefix?: string }) {
  const says = HOLDS[of.status];
  return (
    <div className="row" style={{ gap: 8 }}>
      <StatusBadge tone={says.tone}>{says.label}</StatusBadge>
      <span style={{ flex: 1, minWidth: 240 }}>
        {prefix}
        {checksText(of)}
      </span>
    </div>
  );
}

/** What new solves say about the error bands, band by band. */
export function BandRecheckResult({ result }: { result: unknown }) {
  const r = result as Partial<BandRecheckDoc> | null;
  if (!r?.checks || !r.bands) return null;
  const says = HOLDS[r.checks.status];
  const { checked } = r.checks;
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <StatusBadge tone={says.tone}>{says.label}</StatusBadge>
        </div>
        <p>{r.meaning}</p>
        <Warnings of={r.warnings ?? []} />
        <table className="table" aria-label="Later checks of each error band">
          <thead>
            <tr>
              <th>Error band of</th>
              <th>Promised within</th>
              <th>Largest error since</th>
              <th>Outside, loads you asked</th>
              <th>Outside, loads from the range</th>
            </tr>
          </thead>
          <tbody>
            {r.bands.map((b) => (
              <tr key={b.band}>
                <td>
                  {BAND_NAMES[b.band] ?? b.band} {b.broken ? <StatusBadge tone="refused">no longer holds</StatusBadge> : null}
                </td>
                <td className="mono">± {percent(b.half_width)}</td>
                <td className="mono">{b.largest_gap === null ? "no solution" : percent(b.largest_gap)}</td>
                <td className="mono">
                  {b.outside.asked} of {checked.asked}
                </td>
                <td className="mono">
                  {b.outside.range} of {checked.range}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <Limits of={r.limits ?? []} />
      </div>
    </Card>
  );
}

/** Before a re-check: which loads it solves, and how long that takes. */
export function BandRecheckPlan({ env }: { env: Envelope }) {
  const details = (env.result as { details?: Record<string, unknown> } | null)?.details;
  if (!env.dry_run || env.capability !== RECHECK_BANDS || !details) return null;
  const d = details as { from_asked: number; from_range: number; solves: number; estimated_seconds: number | null };
  return (
    <div className="grid grid-3">
      <Stat
        label="Loads to solve"
        value={d.from_asked + d.from_range}
        hint={`${d.from_asked} that you asked before, ${d.from_range} from the whole range`}
      />
      <Stat label="FEM solves" value={d.solves} />
      <Stat label="Time it takes (estimate)" value={d.estimated_seconds === null ? "–" : duration(d.estimated_seconds)} />
    </div>
  );
}

/** Whether the bands on this page still hold, as the ledger has it, and new solves to find out. */
export function BandChecks({ part, of, bandsSha }: { part: string; of: BandsOf; bandsSha: string }) {
  const verify = useLedgerVerification();
  const last = verify.data?.band_checks?.find((b) => b.bands_sha256 === bandsSha);
  return (
    <div className="stack" style={{ gap: 6 }}>
      {last ? (
        <BandCheckLine of={last} />
      ) : verify.data ? (
        <div className="row" style={{ gap: 8 }}>
          <StatusBadge tone={HOLDS.NOT_CHECKED.tone}>{HOLDS.NOT_CHECKED.label}</StatusBadge>
          <span className="muted">No load was solved to check the bands after they were measured.</span>
        </div>
      ) : null}
      <details>
        <summary>Check the error bands with new solves</summary>
        <CapabilityTool
          capability={RECHECK_BANDS}
          title="Do the error bands still hold?"
          intro={
            <p>
              Solves loads that the bands were not measured on, half of them picked from what you asked before, and
              counts the answers outside. The counts of every check add up. When too many are outside, quick answers stop
              until the bands are measured again.
            </p>
          }
          initial={{ ...(part === "." ? {} : { workspace_dir: part }), bands_of: of }}
          runLabel="Solve and compare"
          view={(result) => <BandRecheckResult result={result} />}
        />
      </details>
    </div>
  );
}
