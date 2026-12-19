import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { downloadText, toCsv } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import {
  EVENT_LABELS,
  type Requalification,
  type SelfCheckArm,
  type SelfCheckRun,
  type SelfModel,
  driftSentence,
  secantStiffness,
  stateBadge,
} from "../lib/selfCheck";
import { MultiLineChart } from "./MultiLineChart";

const pct = (x: number) => `${x > 0 ? "+" : ""}${Math.round(x * 100)} %`;
const pm = (v: number, sd: number | null) => (sd === null ? `${formatNumber(v)}` : `${formatNumber(v)} ± ${formatNumber(sd)}`);
const sec = (x: number | null | undefined) => (x === null || x === undefined ? "n/a" : `${formatNumber(x)} s`);

function ModelRow({ label, model, q }: { label: string; model: SelfModel; q: number }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td className="mono">{formatNumber(secantStiffness(model, q))} N/mm</td>
      <td className="mono">{pm(model.k1_n_per_mm, model.k1_std)}</td>
      <td className="mono">{pm(model.damping_n_s_per_mm, model.damping_std)}</td>
      <td className="mono">{model.heldout_r2 === null ? "n/a" : formatNumber(model.heldout_r2)}</td>
    </tr>
  );
}

function Refits({ run, arm }: { run: SelfCheckRun; arm: SelfCheckArm }) {
  const q = run.config.grasp_deflection_mm;
  const rows: { label: string; rq: Requalification }[] = [
    { label: "Commissioning", rq: run.commissioning },
    ...arm.requalifications.map((rq, i) => ({ label: `Re-fit ${i + 1} at ${formatNumber(rq.t_s ?? 0)} s`, rq })),
  ];
  return (
    <div className="stack" style={{ gap: 8 }}>
      <h4 style={{ margin: 0 }}>What the finger measured about itself</h4>
      <table className="table" aria-label="Self-model fits">
        <thead>
          <tr>
            <th>Fit</th>
            <th>Stiffness at the grasp ({formatNumber(q)} mm)</th>
            <th>k1 (N/mm)</th>
            <th>Damping (N s/mm)</th>
            <th>Held-out R²</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <ModelRow key={r.label} label={r.label} model={r.rq.self_model} q={q} />
          ))}
        </tbody>
      </table>
      <table className="table" aria-label="Safety filter qualifications">
        <thead>
          <tr>
            <th>Fit</th>
            <th>Result</th>
            <th>Conformal margin</th>
            <th>Calibration points</th>
            <th>Usable deflection</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label}>
              <th scope="row">{r.label}</th>
              <td>
                {r.rq.passed ? (
                  <StatusBadge tone="unverified">qualified, not verified</StatusBadge>
                ) : (
                  <StatusBadge tone="refused">not qualified</StatusBadge>
                )}
                {r.rq.reasons.length ? <div className="muted">{r.rq.reasons.join("; ")}</div> : null}
              </td>
              <td className="mono">
                {r.rq.conformal_margin_mm === null ? "n/a" : `${formatNumber(r.rq.conformal_margin_mm)} mm`}
              </td>
              <td className="mono">{r.rq.calibration_points}</td>
              <td className="mono">{formatNumber(r.rq.reachable_deflection_mm)} mm</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Timeline({ events }: { events: SelfCheckArm["events"] }) {
  return (
    <div className="stack" style={{ gap: 8 }}>
      <h4 style={{ margin: 0 }}>What the finger did</h4>
      <ol aria-label="Self-check events" className="stack" style={{ gap: 6, margin: 0, paddingLeft: 20 }}>
        {events.map((e, i) => (
          <li key={`${e.t_s}-${i}`}>
            <span className="mono">{formatNumber(e.t_s)} s</span> <strong>{EVENT_LABELS[e.kind] ?? e.kind}</strong>{" "}
            <span className="muted">{e.detail}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** One self-check run: did it notice, what did it find, and was it safer and better than not noticing. */
export function SelfCheckView({ result }: { result: SelfCheckRun }) {
  const aware = result.aware;
  if (!aware) {
    return (
      <Card featured>
        <div className="stack">
          <div className="row spread">
            <h3 style={{ margin: 0 }}>Soft finger self-check</h3>
            <StatusBadge tone="refused">out of service</StatusBadge>
          </div>
          <p>{result.refusal ?? "Commissioning did not qualify."}</p>
          <p className="muted">
            Lower the held-out fit you ask for, lengthen the excitation, or give the finger a lower noise level, then
            run it again.
          </p>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
      </Card>
    );
  }
  const unaware = result.unaware;
  const t = aware.trace.t_s;
  const limit = result.config.deflection_limit_mm;
  const grasp = result.config.grasp_deflection_mm;
  const h = result.config.watch.cusum_h;
  const badge = stateBadge(aware.final_state);
  const last = aware.requalifications.filter((r) => r.passed).at(-1);
  const m = aware.metrics;
  const u = unaware?.metrics;
  const drift = result.drift;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Soft finger self-check</h3>
          <div className="row" style={{ gap: 8 }}>
            <StatusBadge tone={badge.tone}>{badge.text}</StatusBadge>
            <StatusBadge tone="unverified">Not verified</StatusBadge>
          </div>
        </div>
        <p className="muted">{driftSentence(drift)}</p>
        <div className="grid grid-3">
          <Stat
            label="Noticed after"
            value={drift.kind === "none" ? `${m.false_alarms} false alarms` : sec(m.detection_delay_s)}
            hint={
              drift.kind === "none"
                ? `highest watch value ${formatNumber(m.peak_cusum_before_drift)} of ${formatNumber(h)}`
                : `highest watch value before the drift ${formatNumber(m.peak_cusum_before_drift)} of ${formatNumber(h)}`
            }
          />
          <Stat
            label="Stiffness change it measured"
            value={last?.stiffness_change_at_grasp !== undefined ? pct(last.stiffness_change_at_grasp) : "none"}
            hint={`at the ${formatNumber(grasp)} mm grasp, damping ${last?.damping_change !== undefined && last.damping_change !== null ? pct(last.damping_change) : "not compared"}`}
          />
          <Stat
            label="Time over the limit"
            value={`${formatNumber(m.limit_exceeded_s)} s`}
            hint={u ? `without self-awareness ${formatNumber(u.limit_exceeded_s)} s` : undefined}
          />
          <Stat
            label="Grasp tracking error (RMS)"
            value={`${formatNumber(m.tracking_rms_mm)} mm`}
            hint={u ? `without self-awareness ${formatNumber(u.tracking_rms_mm)} mm` : undefined}
          />
          <Stat
            label="Filter let go of the grasp"
            value={`${formatNumber(m.filter_released_s)} s`}
            hint={u ? `without self-awareness ${formatNumber(u.filter_released_s)} s` : undefined}
          />
          <Stat
            label="Out of work to measure itself"
            value={`${formatNumber(m.out_of_work_s)} s`}
            hint={`${aware.requalifications.length} measurement${aware.requalifications.length === 1 ? "" : "s"} of ${formatNumber(result.config.excitation_s)} s`}
          />
        </div>
        <MultiLineChart
          ariaLabel="Finger deflection over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Deflection (mm)"
          series={[
            { label: "Self-aware", y: aware.trace.deflection_mm, color: "var(--chart-2)" },
            ...(unaware
              ? [{ label: "Without self-awareness", y: unaware.trace.deflection_mm, color: "var(--chart-3)", dashed: true }]
              : []),
          ]}
          refs={[
            { y: limit, label: "deflection limit", color: "var(--danger)" },
            { y: grasp, label: "grasp", color: "var(--accent)" },
          ]}
        />
        <MultiLineChart
          ariaLabel="Finger stiffness, actual and as the robot believes it"
          x={t}
          xLabel="Time (s)"
          yLabel="Stiffness at the grasp (N/mm)"
          series={[
            { label: "Actual finger", y: aware.trace.true_stiffness_n_per_mm, color: "var(--ink-muted)" },
            { label: "Self-aware model", y: aware.trace.model_stiffness_n_per_mm, color: "var(--chart-2)" },
            ...(unaware
              ? [
                  {
                    label: "Model without self-awareness",
                    y: unaware.trace.model_stiffness_n_per_mm,
                    color: "var(--chart-3)",
                    dashed: true,
                  },
                ]
              : []),
          ]}
        />
        <MultiLineChart
          ariaLabel="Energy-balance watch over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Drift evidence (CUSUM)"
          series={[{ label: "Energy-balance CUSUM", y: aware.trace.cusum, color: "var(--chart-2)" }]}
          refs={[{ y: h, label: "alarm threshold", color: "var(--danger)" }]}
        />
        <MultiLineChart
          ariaLabel="Safety margin over time"
          x={t}
          xLabel="Time (s)"
          yLabel="Safety margin (mm)"
          series={[
            { label: "Self-aware", y: aware.trace.margin_mm, color: "var(--chart-2)" },
            ...(unaware
              ? [{ label: "Without self-awareness", y: unaware.trace.margin_mm, color: "var(--chart-3)", dashed: true }]
              : []),
          ]}
        />
        <p className="muted">The margin reads 0 while the finger is released or measuring itself: no grasp, no filter.</p>
        <Timeline events={aware.events} />
        <Refits run={result} arm={aware} />
        <div className="row" style={{ gap: 12 }}>
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "soft_finger_self_check.csv",
                toCsv([
                  { header: "t_s", values: t },
                  { header: "deflection_mm", values: aware.trace.deflection_mm },
                  { header: "reference_mm", values: aware.trace.reference_mm },
                  { header: "force_applied_n", values: aware.trace.force_applied_n },
                  { header: "margin_mm", values: aware.trace.margin_mm },
                  { header: "cusum", values: aware.trace.cusum },
                  { header: "true_stiffness_n_per_mm", values: aware.trace.true_stiffness_n_per_mm },
                  { header: "model_stiffness_n_per_mm", values: aware.trace.model_stiffness_n_per_mm },
                  ...(unaware
                    ? [
                        { header: "unaware_deflection_mm", values: unaware.trace.deflection_mm },
                        { header: "unaware_margin_mm", values: unaware.trace.margin_mm },
                      ]
                    : []),
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={result.receipt_sha256} />
          {result.self_model_file ? <span className="muted mono">{result.self_model_file}</span> : null}
        </div>
        <p className="muted">
          The robot&apos;s self-model is a passive port-Hamiltonian spring and damper fitted from its own sensors. The
          watch compares the energy that model says the finger stored and lost with the energy the actuator put in, every{" "}
          {formatNumber(result.config.watch.window_s * 1000)} ms. A softer finger breaks that balance in a way that flips
          with the direction of motion, a change in damping in a way that does not, so the alarm says which one moved.
        </p>
        <EpistemicBanner>
          {result.scope} A re-measured finger is not verified: its safety margin is re-calibrated from{" "}
          {last ? last.calibration_points : "its"} held-out predictions at {Math.round((1 - result.config.alpha) * 100)} %
          coverage.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
