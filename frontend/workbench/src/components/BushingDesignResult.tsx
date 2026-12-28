import { useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Spinner, Stat, StatusBadge, Tabs, type Tone } from "../kit";
import { pct } from "../lib/bushing";
import {
  BUSHING_ADOPT_CAPABILITY,
  CASE_LABEL,
  RANK_LABEL,
  VERDICT_LABEL,
  type DesignCandidate,
  type DesignResult,
  type DesignVerdict,
  geometryText,
  parseAdopted,
  parseDesign,
} from "../lib/bushingDesign";
import { refreshProjectViews } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { XYChart, type XYSeries } from "./XYChart";

const TONE: Record<DesignVerdict, Tone> = { PASS: "ok", NEAR_MISS: "fallback", FAIL: "refused" };
const fmtPct = (v: number | null, digits = 1) => (v === null || !Number.isFinite(v) ? "–" : pct(v, digits));

/** Measured or typed targets as markers, the designed part as lines: frequency on x. */
function Characteristics({ r }: { r: DesignResult }) {
  const best = r.best;
  if (!best || !r.curves) return null;
  const main = best.achieved.filter((a) => a.case === r.curves?.case);
  const kSeries: XYSeries[] = [
    { label: "designed part", x: r.curves.frequency, y: r.curves.designK, color: "var(--chart-1)" },
    { label: "targets", x: main.map((a) => a.frequencyHz), y: main.map((a) => a.targetK), color: "var(--chart-3)", markers: true },
  ];
  const eSeries: XYSeries[] = [
    { label: "designed part", x: r.curves.frequency, y: r.curves.designEta, color: "var(--chart-1)" },
  ];
  const etaTargets = main.filter((a) => a.targetEta !== null);
  if (etaTargets.length)
    eSeries.push({
      label: "targets",
      x: etaTargets.map((a) => a.frequencyHz),
      y: etaTargets.map((a) => a.targetEta as number),
      color: "var(--chart-3)",
      markers: true,
    });
  if (r.curves.targetK && r.curves.targetEta) {
    const who = r.sourceBushing ? `measured ${r.sourceBushing} (twin)` : "measured bushing (twin)";
    kSeries.push({ label: who, x: r.curves.frequency, y: r.curves.targetK, color: "var(--chart-2)", dashed: true });
    eSeries.push({ label: who, x: r.curves.frequency, y: r.curves.targetEta, color: "var(--chart-2)", dashed: true });
  }
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(420px, 1fr))" }}>
        <div className="stack" style={{ gap: 8 }}>
          <span className="eyebrow">Dynamic stiffness against frequency ({CASE_LABEL[r.curves.case] ?? r.curves.case})</span>
          <XYChart series={kSeries} xLabel="Frequency (Hz)" yLabel="Dynamic stiffness (N/mm)" ariaLabel="Target and designed dynamic stiffness" />
        </div>
        <div className="stack" style={{ gap: 8 }}>
          <span className="eyebrow">Loss factor against frequency</span>
          <XYChart series={eSeries} xLabel="Frequency (Hz)" yLabel="Loss factor tan δ" ariaLabel="Target and designed loss factor" />
        </div>
      </div>
      {r.curves.targetOutside ? (
        <p className="muted" style={{ margin: 0 }}>
          Outside its calibrated band the target curve comes from the target twin's physics part alone, without its data correction.
        </p>
      ) : null}
    </div>
  );
}

function Loops({ r }: { r: DesignResult }) {
  const [idx, setIdx] = useState(0);
  if (r.loops.length === 0) return null;
  const tabs = r.loops.map((l, i) => ({
    id: String(i),
    label: `${CASE_LABEL[l.case] ?? l.case}, ${formatNumber(l.frequencyHz)} Hz`,
  }));
  const loop = r.loops[Math.min(idx, r.loops.length - 1)];
  if (!loop) return null;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <span className="eyebrow">Hysteresis loops at {formatNumber(r.amplitudeMm)} mm: force against displacement</span>
      <Tabs label="Loop" tabs={tabs} value={String(idx)} onChange={(v) => setIdx(Number(v))}>
        <XYChart
          series={[
            { label: "target", x: loop.target.x, y: loop.target.y, color: "var(--chart-3)", dashed: true },
            { label: "designed part", x: loop.design.x, y: loop.design.y, color: "var(--chart-1)", dashed: false },
          ]}
          xLabel="Displacement (mm)"
          yLabel="Force (N)"
          ariaLabel="Target and designed hysteresis loop"
        />
      </Tabs>
      <p className="muted" style={{ margin: 0 }}>
        Energy lost per cycle: target {loop.energyTarget === null ? "–" : `${formatNumber(loop.energyTarget)} mJ`}, designed part{" "}
        {loop.energyDesign === null ? "–" : `${formatNumber(loop.energyDesign)} mJ`}.
        {loop.targetEtaGiven ? "" : " No loss factor was asked for here, so the target loop borrows the part's own."}
      </p>
    </div>
  );
}

function OffDesign({ r }: { r: DesignResult }) {
  if (r.offDesign.length === 0) return null;
  const hasTarget = r.offDesign.some((e) => e.targetK !== null);
  return (
    <details>
      <summary className="muted">Away from the design amplitude (rubber softens and damps more with strain)</summary>
      <table className="table">
        <thead>
          <tr>
            <th>Amplitude (mm)</th>
            <th>Designed: stiffness (N/mm)</th>
            <th>loss factor</th>
            {hasTarget ? <th>Target twin: stiffness (N/mm)</th> : null}
            {hasTarget ? <th>loss factor</th> : null}
            <th />
          </tr>
        </thead>
        <tbody>
          {r.offDesign.map((e) => (
            <tr key={e.amplitudeMm}>
              <td className="mono">{formatNumber(e.amplitudeMm)}</td>
              <td className="mono">{formatNumber(e.designK)}</td>
              <td className="mono">{e.designEta.toFixed(3)}</td>
              {hasTarget ? <td className="mono">{e.targetK === null ? "–" : formatNumber(e.targetK)}</td> : null}
              {hasTarget ? <td className="mono">{e.targetEta === null ? "–" : e.targetEta.toFixed(3)}</td> : null}
              <td>{e.inRange ? null : <StatusBadge tone="unverified">outside calibrated range</StatusBadge>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted" style={{ margin: 0 }}>
        The design is matched at one amplitude. A thinner wall reaches the same rubber strain at a smaller displacement, so
        the designed part follows its own amplitude dependence, not the target's.
      </p>
    </details>
  );
}

function AdoptSummary({ result }: { result: unknown }) {
  const a = parseAdopted(result);
  if (!a) return null;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row">
        <StatusBadge tone={a.cardOk ? "ok" : "fallback"}>
          {a.cardOk ? "material card reproduces the targets" : "material card only close to the targets"}
        </StatusBadge>
        {a.step.written ? <StatusBadge tone="neutral">STEP written</StatusBadge> : null}
      </div>
      <p style={{ margin: 0 }}>{a.statement}</p>
      <table className="table">
        <thead>
          <tr>
            <th>Exported card on the 3D mesh</th>
            <th>Stiffness (N/mm)</th>
            <th>error</th>
            <th>Loss factor</th>
            <th>error</th>
          </tr>
        </thead>
        <tbody>
          {a.cardRows.map((c) => (
            <tr key={`${c.case}-${c.frequencyHz}`}>
              <td>
                {CASE_LABEL[c.case] ?? c.case}, {formatNumber(c.frequencyHz)} Hz
              </td>
              <td className="mono">{formatNumber(c.cardK)}</td>
              <td className="mono">{fmtPct(c.stiffnessError)}</td>
              <td className="mono">{c.cardEta.toFixed(3)}</td>
              <td className="mono">{fmtPct(c.lossError)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {a.cardWarning ? (
        <div className="banner" role="note">
          {a.cardWarning}
        </div>
      ) : null}
      <p className="muted" style={{ margin: 0 }}>
        {a.step.written ? (
          <>
            Rubber body as STEP: <span className="mono">{a.step.path}</span>
            {a.step.volumeDiff !== null ? ` (true cylinders; ${pct(a.step.volumeDiff)} more volume than the 24-sided mesh)` : ""}.{" "}
          </>
        ) : (
          <>No STEP: {a.step.reason}. </>
        )}
        Steady temperature rise at the first target: {a.heat.peakK === null ? "–" : `${a.heat.peakK.toFixed(2)} K`} peak for{" "}
        {a.heat.powerW === null ? "–" : `${a.heat.powerW.toFixed(2)} W`}. See it as the field Temperature rise on the{" "}
        <Link to="/p/analysis">Analysis page</Link>; export the card in the next step.
      </p>
    </div>
  );
}

function CandidateRow({
  c,
  rank,
  designPath,
  receipt,
  onAdopted,
  adopted,
}: {
  c: DesignCandidate;
  rank: number;
  designPath: string | null;
  /** The search's receipt: the server refuses to take a candidate from a design file that holds another search. */
  receipt: string | null;
  onAdopted: (id: string, result: unknown) => void;
  adopted: unknown;
}) {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const adopt = async () => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke(
        BUSHING_ADOPT_CAPABILITY,
        {
          candidate_id: c.id,
          ...(designPath ? { design_path: designPath } : {}),
          ...(receipt && /^[0-9a-f]{64}$/.test(receipt) ? { design_receipt_sha256: receipt } : {}),
        },
        false,
      );
      if (!env.ok || !env.result) {
        setError(`${env.error_message ?? "The design could not be taken over."}${env.recovery_hint ? ` ${env.recovery_hint}` : ""}`);
      } else {
        onAdopted(c.id, env.result);
        refreshProjectViews(qc);
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Fragment>
      <tr>
        <td>{rank}</td>
        <td>
          <div className="stack" style={{ gap: 0 }}>
            <span className="mono">{c.id}</span>
            <span className="muted" style={{ fontSize: "0.85em", whiteSpace: "nowrap" }}>
              {geometryText(c.geometry)}
            </span>
          </div>
        </td>
        <td>
          <StatusBadge tone={TONE[c.verdict]}>{VERDICT_LABEL[c.verdict]}</StatusBadge>
        </td>
        <td className="mono">
          {c.compound} × {c.scale.toFixed(2)}
        </td>
        <td className="mono">{fmtPct(c.stiffnessErrorMax)}</td>
        <td className="mono">{fmtPct(c.lossErrorMax)}</td>
        <td className="mono">{c.strainRms === null ? fmtPct(c.nominalStrain, 2) : fmtPct(c.strainRms, 2)}</td>
        <td className="mono">{formatNumber(c.volume / 1000)}</td>
        <td>
          <div className="row" style={{ gap: 6 }}>
            <Button variant="tertiary" aria-expanded={open} onClick={() => setOpen(!open)}>
              {open ? "Hide" : "Details"}
            </Button>
            <Button variant="secondary" onClick={() => void adopt()} disabled={busy}>
              {adopted ? "Taken over" : "Make it the project's part"}
            </Button>
            {busy ? <Spinner label="Meshing, card and STEP" /> : null}
          </div>
        </td>
      </tr>
      {open || error || adopted ? (
        <tr>
          <td colSpan={9}>
            <div className="stack" style={{ gap: 8, position: "sticky", left: 0, maxWidth: "calc(100cqw - 24px)" }}>
              {error ? (
                <div className="banner banner-danger" role="alert">
                  {error}
                </div>
              ) : null}
              {open ? (
                <>
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Target</th>
                        <th>Asked (N/mm)</th>
                        <th>Achieved</th>
                        <th>Asked tan δ</th>
                        <th>Achieved</th>
                      </tr>
                    </thead>
                    <tbody>
                      {c.achieved.map((a) => (
                        <tr key={`${a.case}-${a.frequencyHz}`}>
                          <td>
                            {CASE_LABEL[a.case] ?? a.case}, {formatNumber(a.frequencyHz)} Hz
                          </td>
                          <td className="mono">{formatNumber(a.targetK)}</td>
                          <td className="mono">
                            {formatNumber(a.achievedK)} ({fmtPct(a.stiffnessError)})
                          </td>
                          <td className="mono">{a.targetEta === null ? "–" : a.targetEta.toFixed(3)}</td>
                          <td className="mono">
                            {a.achievedEta.toFixed(3)}
                            {a.lossError === null ? "" : ` (${fmtPct(a.lossError)})`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="muted" style={{ margin: 0 }}>
                    Wall {formatNumber(c.wall)} mm, nominal shear strain {fmtPct(c.nominalStrain, 2)}
                    {c.strainPeak !== null ? `, FEM peak ${fmtPct(c.strainPeak, 1)} (at a sleeve edge, mesh dependent)` : ""}.
                    Shear modulus {c.storageModulus === null ? "–" : `${c.storageModulus.toFixed(2)} MPa`} at the first target
                    {Math.abs(c.scale - c.scaleNeeded) > 1e-6 ? `; the stiffness needed ×${c.scaleNeeded.toFixed(2)}, outside the allowed range` : ""}.
                    {c.screeningAgreement !== null ? ` Screening and design mesh differ by ${pct(c.screeningAgreement, 2)}.` : ""}
                  </p>
                  {c.reasons.length ? (
                    <ul style={{ margin: 0 }}>
                      {c.reasons.map((x) => (
                        <li key={x}>{x}</li>
                      ))}
                    </ul>
                  ) : null}
                </>
              ) : null}
              {adopted ? <AdoptSummary result={adopted} /> : null}
            </div>
          </td>
        </tr>
      ) : null}
    </Fragment>
  );
}

/**
 * The outcome of a hysteresis-to-part search: whether a part meets the targets, how its stiffness, loss factor and loops
 * compare with them, which compounds were tried and why, and a way to make a verified candidate the project's part.
 */
export function BushingDesignResult({ result, adoptedLatest }: { result: unknown; adoptedLatest?: unknown }) {
  const r = parseDesign(result);
  const [adopted, setAdopted] = useState<Record<string, unknown>>({});
  if (!r) return null;
  const best = r.best;
  const latest = parseAdopted(adoptedLatest);
  // Candidate ids repeat between searches: the part taken over belongs to this search only if its receipt says so.
  const sameSearch = !latest?.designReceipt || !r.receipt || latest.designReceipt === r.receipt;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Bushings with the target behaviour</h3>
          <div className="row">
            <StatusBadge tone="unverified">{r.claim.level}</StatusBadge>
            <StatusBadge tone={r.claim.found ? "ok" : "fallback"}>
              {r.claim.found ? "a verified part meets every target" : "no verified part meets every target"}
            </StatusBadge>
            <ReceiptChip sha={r.receipt} />
          </div>
        </div>
        <p style={{ margin: 0 }}>{r.claim.statement}</p>
        {best ? (
          <div className="grid grid-4">
            <Stat label="Best part (mm)" value={geometryText(best.geometry)} hint={`ranked by ${RANK_LABEL[r.rankBy] ?? r.rankBy}`} />
            <Stat
              label="Rubber"
              value={`${best.compound} × ${best.scale.toFixed(2)}`}
              hint={best.storageModulus === null ? undefined : `G′ ${best.storageModulus.toFixed(2)} MPa at the first target`}
            />
            <Stat
              label="Largest error: stiffness / loss factor"
              value={`${fmtPct(best.stiffnessErrorMax)} / ${fmtPct(best.lossErrorMax)}`}
              hint={`windows ${pct(r.tolerances.stiffness, 0)} / ${pct(r.tolerances.loss, 0)}`}
            />
            <Stat
              label="Rubber strain (RMS)"
              value={fmtPct(best.strainRms ?? best.nominalStrain, 2)}
              hint={`at ${formatNumber(r.amplitudeMm)} mm, ${formatNumber(best.volume / 1000)} cm³ of rubber`}
            />
          </div>
        ) : null}

        <Characteristics r={r} />
        <Loops r={r} />

        {/* A size container, so the expanded rows can be capped at the visible width while the wide table scrolls on a narrow screen. */}
        <div className="stack" style={{ gap: 8, containerType: "inline-size" }}>
          <span className="eyebrow">Verified candidates (design mesh)</span>
          <table className="table">
            <thead>
              <tr>
                <th>#</th>
                <th>Part: inner / outer radius, length</th>
                <th>Verdict</th>
                <th>Rubber × hardness</th>
                <th>Stiffness error</th>
                <th>Loss factor error</th>
                <th>Strain</th>
                <th>Rubber (cm³)</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {r.verified.map((c, i) => (
                <CandidateRow
                  key={c.id}
                  c={c}
                  rank={i + 1}
                  designPath={r.designPath}
                  receipt={r.receipt}
                  adopted={adopted[c.id] ?? (latest && latest.candidateId === c.id && sameSearch ? adoptedLatest : undefined)}
                  onAdopted={(id, res) => setAdopted((a) => ({ ...a, [id]: res }))}
                />
              ))}
            </tbody>
          </table>
          <p className="muted" style={{ margin: 0 }}>
            {r.search.evaluated} parts evaluated, {r.search.verified} verified on the design mesh
            {r.search.skipped ? `, ${r.search.skipped} skipped for time` : ""}
            {r.search.wallTime !== null ? ` in ${r.search.wallTime.toFixed(0)} s` : ""}.
            {r.solverCheck !== null ? ` Fast solver against the direct factorisation on the best part: ${r.solverCheck.toExponential(1)}.` : ""}
          </p>
        </div>

        <OffDesign r={r} />

        <details>
          <summary className="muted">Rubber compounds tried, and why</summary>
          <table className="table">
            <thead>
              <tr>
                <th>Compound</th>
                <th>From</th>
                <th>G′ mid band (MPa)</th>
                <th>tan δ mid band</th>
                <th>Loss factor error on the centre part</th>
                <th>Searched</th>
              </tr>
            </thead>
            <tbody>
              {r.shortlist.map((s) => {
                const c = r.compounds.find((x) => x.name === s.compound);
                return (
                  <tr key={s.compound}>
                    <td className="mono">{s.compound}</td>
                    <td>
                      {c?.bushing ? `${c.bushing} ${c.specimen ?? ""}` : "–"}
                      {c?.assumedGeometry ? " (assumed geometry)" : ""}
                    </td>
                    <td className="mono">{c?.storageModulus === null || !c ? "–" : c.storageModulus.toFixed(2)}</td>
                    <td className="mono">{c?.lossFactor === null || !c ? "–" : c.lossFactor.toFixed(3)}</td>
                    <td className="mono">{fmtPct(s.lossError)}</td>
                    <td>
                      <StatusBadge tone={s.kept ? "ok" : "neutral"}>{s.kept ? "yes" : "no"}</StatusBadge>{" "}
                      <span className="muted">{s.reason}</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </details>

        <details>
          <summary className="muted">All {r.candidates.length} parts of the search</summary>
          <table className="table">
            <thead>
              <tr>
                <th>Part</th>
                <th>Stage</th>
                <th>Verdict</th>
                <th>Rubber × hardness</th>
                <th>Worst error / window</th>
              </tr>
            </thead>
            <tbody>
              {r.candidates.map((c) => (
                <tr key={c.id}>
                  <td>
                    <span className="mono">{c.id}</span> <span className="muted">{geometryText(c.geometry)}</span>
                  </td>
                  <td>{c.stage}</td>
                  <td>
                    <StatusBadge tone={TONE[c.verdict]}>{VERDICT_LABEL[c.verdict]}</StatusBadge>
                  </td>
                  <td className="mono">
                    {c.compound} × {c.scale.toFixed(2)}
                  </td>
                  <td className="mono">{c.worst.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>

        <EpistemicBanner>
          {r.claim.scope}
          <ul style={{ margin: "4px 0 0" }}>
            {r.claim.cannotTest.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </EpistemicBanner>
      </div>
    </Card>
  );
}
