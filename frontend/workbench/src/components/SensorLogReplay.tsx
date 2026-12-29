import { useState, type ReactNode } from "react";
import { ApiError, api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
import { extent, linearScale, niceTicks } from "../lib/chartMath";
import { formatNumber } from "../lib/run";
import { CapabilityTool } from "./CapabilityTool";
import { ChartData, Swatch } from "./ChartData";

export type ReplayVerdict = "IDENTIFIED" | "AMBIGUOUS" | "REFUSED" | "GAP";

export interface ReplayLoad {
  face_tag: string;
  kind: string;
  force_n: number[];
  magnitude_n: number;
  magnitude_90_n: number[];
}

export interface ReplayFrame {
  row: number;
  t_s: number;
  verdict: ReplayVerdict;
  reason: string | null;
  loads: ReplayLoad[];
  peak_von_mises_mpa: { mean: number; p05: number; p95: number } | null;
  safety_factor: number | null;
}

export interface ReplayReference {
  face_tag: string;
  column: string;
  component: string;
  moments_compared: number;
  moments_face_not_loaded: number;
  rms_error_n: number | null;
  max_abs_error_n: number | null;
  inside_90_band: number;
  series: { t_s: number; measured_n: number | null; identified_n: number | null }[];
}

export type TrackVerdict = "TRACKED" | "TRACKED_WITHOUT" | "REFUSED" | "NO_READING";

export interface TrackFrame {
  row: number;
  t_s: number;
  verdict: TrackVerdict;
  reason: string | null;
  left_out: string[];
  loads: ReplayLoad[];
  filtered_magnitude_n: Record<string, number>;
  peak_von_mises_mpa: number | null;
}

export interface ChannelFault {
  sensor_id: string;
  moments_left_out: number;
  first_t_s: number;
  last_t_s: number;
  persistent: boolean;
}

export interface TrackingDoc {
  schema: "formamech.sensor-load-tracking-v1";
  status: "TRACKED" | "INCONSISTENT" | "REFUSED" | "STOPPED";
  reason: string | null;
  epistemic_scope: string;
  explanation?: { hypothesis_id: string; label: string; moments_choosing_it: number; moments_identified: number };
  rows_tracked?: number;
  rows_in_window?: number;
  summary?: {
    moments: number;
    verdicts: Partial<Record<TrackVerdict, number>>;
    rate_share_per_step: number;
    consistency: {
      moments_tested: number;
      share_above_97_5: number;
      share_below_2_5: number;
      consistent: boolean;
      conservative: boolean;
      biased_channels: { sensor_id?: string; mean_standardized_innovation: number }[];
    };
    channel_faults: ChannelFault[];
    highest_peak_von_mises?: { t_s: number; mean: number; p05: number; p95: number };
  };
  references?: ReplayReference[];
  frames?: TrackFrame[];
  csv_path?: string;
}

export interface ReplayDoc {
  schema: "formamech.sensor-log-replay-v1";
  frames: ReplayFrame[];
  summary: {
    moments: number;
    verdicts: Partial<Record<ReplayVerdict, number>>;
    highest_peak_von_mises: { t_s: number; mean: number; p95: number; safety_factor: number | null } | null;
    largest_load_n: Record<string, number>;
  };
  window: { rows_in_window: number; moments_selected: number; moments_replayed: number; stopped_at_time_limit: boolean };
  channels: { sensor_id: string; column: string; sigma: number | null; sigma_source: string }[];
  references: ReplayReference[];
  /** What every moment's answer rests on and should be read with, such as a short calibration. */
  warnings?: string[];
  log: { file?: string; rows: number; time_column: string | null };
  calibration: { cases: number } | null;
  allowable_von_mises_mpa: number;
  csv_path: string;
  peak_readings_path: string | null;
  epistemic_scope: string;
  receipt_sha256: string;
  note: string;
  /** Present when the replay was asked to track the loads across the log. */
  tracking?: TrackingDoc;
}

export function isReplay(r: unknown): r is ReplayDoc {
  return typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === "formamech.sensor-log-replay-v1";
}

const fmt = (v: number, digits = 4) => formatNumber(+v.toPrecision(digits));
const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

/** Verdict colours pair with the legend text and the data table; colour alone never carries the meaning. */
export interface StripStyle {
  label: string;
  color: string;
  opacity?: number;
}

export const VERDICT_STRIP: Record<ReplayVerdict, StripStyle> = {
  IDENTIFIED: { label: "identified", color: "var(--success)", opacity: 0.55 },
  AMBIGUOUS: { label: "ambiguous", color: "var(--warning)" },
  REFUSED: { label: "refused", color: "var(--danger)" },
  GAP: { label: "gap in the log", color: "var(--ink-subtle)" },
};

/** Verdicts of the tracked log on the same strip; colour pairs with the legend and the table. */
export const TRACK_STRIP: Record<TrackVerdict, StripStyle> = {
  TRACKED: { label: "tracked", color: "var(--success)", opacity: 0.55 },
  TRACKED_WITHOUT: { label: "tracked, a gauge left out", color: "var(--warning)" },
  REFUSED: { label: "refused", color: "var(--danger)" },
  NO_READING: { label: "no reading", color: "var(--ink-subtle)" },
};

/** Badge for the whole log: every moment identified, some, or none. */
export function replayTone(doc: ReplayDoc): { tone: Tone; label: string } {
  const n = doc.summary.moments;
  const ok = doc.summary.verdicts.IDENTIFIED ?? 0;
  if (n > 0 && ok === n) return { tone: "heldout", label: "every moment identified" };
  if (ok === 0) return { tone: "refused", label: "no moment identified" };
  return { tone: "fallback", label: `${ok} of ${n} moments identified` };
}

/** Index runs of consecutive non-null values, so a band or line breaks at refused moments and gaps. */
export function runs(values: (number | null)[]): [number, number][] {
  const out: [number, number][] = [];
  let start = -1;
  values.forEach((v, i) => {
    if (v !== null && start < 0) start = i;
    if (v === null && start >= 0) {
      out.push([start, i - 1]);
      start = -1;
    }
  });
  if (start >= 0) out.push([start, values.length - 1]);
  return out;
}

interface BandSeries {
  label: string;
  color: string;
  y: (number | null)[];
  lo?: (number | null)[];
  hi?: (number | null)[];
  dash?: string;
}

const W = 640;
const H = 260;
const STRIP = 14;
const M = { l: 64, r: 16, t: 14, b: 40 + STRIP + 8 };

/** Values over time with shaded 90% bands, broken where a moment has no value, over a strip of verdicts. */
function TimeChart({
  t,
  series,
  verdicts,
  strip = VERDICT_STRIP,
  xLabel,
  yLabel,
  ariaLabel,
}: {
  t: number[];
  series: BandSeries[];
  verdicts: string[];
  strip?: Record<string, StripStyle>;
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
}) {
  const styleOf = (v: string | undefined): StripStyle => strip[v ?? ""] ?? { label: v ?? "", color: "var(--ink-subtle)" };
  const ys = series.flatMap((s) => [...s.y, ...(s.lo ?? []), ...(s.hi ?? [])]).filter((v): v is number => v !== null);
  if (t.length < 2 || ys.length === 0) return null;
  const [lo, hi] = extent([0, ...ys]);
  const pad = (hi - lo) * 0.08 || 1;
  const t0 = t[0] ?? 0;
  const t1 = t[t.length - 1] ?? 1;
  const sx = linearScale([t0, t1], [M.l, W - M.r]);
  const sy = linearScale([lo - (lo < 0 ? pad : 0), hi + pad], [H - M.b, M.t]);
  const xt = niceTicks(t0, t1, 6);
  const yt = niceTicks(sy.domain[0], sy.domain[1], 5);
  const stripY = H - M.b + 8;
  const half = (W - M.l - M.r) / Math.max(t.length - 1, 1) / 2;
  const path = (y: (number | null)[], [a, b]: [number, number]) =>
    t
      .slice(a, b + 1)
      .map((tv, k) => `${k === 0 ? "M" : "L"}${sx(tv).toFixed(1)},${sy(y[a + k] as number).toFixed(1)}`)
      .join(" ");
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel} style={{ width: "100%", maxWidth: 720, height: "auto" }}>
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
            <text x={M.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="12" fill="var(--ink-subtle)">
              {formatNumber(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={`x${v}`} x={sx(v)} y={stripY + STRIP + 16} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
            {formatNumber(v)}
          </text>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
          {xLabel}
        </text>
        <text
          x={14}
          y={(M.t + H - M.b) / 2}
          textAnchor="middle"
          fontSize="12"
          fill="var(--ink-subtle)"
          transform={`rotate(-90 14 ${(M.t + H - M.b) / 2})`}
        >
          {yLabel}
        </text>
        {series.map((s) =>
          s.lo && s.hi
            ? runs(s.lo.map((v, i) => (v === null || s.hi?.[i] === null ? null : v))).map(([a, b]) => {
                const upper = t.slice(a, b + 1).map((tv, k) => `${sx(tv).toFixed(1)},${sy(s.hi?.[a + k] as number).toFixed(1)}`);
                const lower = t
                  .slice(a, b + 1)
                  .map((tv, k) => `${sx(tv).toFixed(1)},${sy(s.lo?.[a + k] as number).toFixed(1)}`)
                  .reverse();
                return <polygon key={`${s.label}-band-${a}`} points={[...upper, ...lower].join(" ")} fill={s.color} fillOpacity={0.18} stroke="none" />;
              })
            : null,
        )}
        {series.map((s) =>
          runs(s.y).map((r) =>
            r[0] === r[1] ? (
              <circle key={`${s.label}-${r[0]}`} cx={sx(t[r[0]] ?? 0)} cy={sy(s.y[r[0]] as number)} r={2.5} fill={s.color} />
            ) : (
              <path key={`${s.label}-${r[0]}`} d={path(s.y, r)} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} />
            ),
          ),
        )}
        {verdicts.map((v, i) => (
          <rect
            key={i}
            x={sx(t[i] ?? 0) - half}
            y={stripY}
            width={Math.max(2 * half, 1)}
            height={STRIP}
            fill={styleOf(v).color}
            fillOpacity={styleOf(v).opacity ?? 1}
          />
        ))}
      </svg>
      <figcaption className="row" style={{ gap: 16, flexWrap: "wrap" }}>
        {series.map((s) => (
          <span key={s.label} className="row" style={{ gap: 6 }}>
            <Swatch color={s.color} dash={s.dash} />
            <span className="muted">
              {s.label}
              {s.lo ? ", shaded: 90% band" : ""}
            </span>
          </span>
        ))}
      </figcaption>
      <ChartData
        caption={ariaLabel}
        columns={[xLabel, "verdict", ...series.map((s) => s.label)]}
        rows={t.map((tv, i) => [tv, styleOf(verdicts[i]).label, ...series.map((s) => s.y[i] ?? "")])}
      />
    </figure>
  );
}

function VerdictLegend({ doc }: { doc: ReplayDoc }) {
  return (
    <div className="row" style={{ gap: 16, flexWrap: "wrap" }} aria-label="Verdicts of the moments">
      {(Object.keys(VERDICT_STRIP) as ReplayVerdict[]).map((v) => {
        const n = doc.summary.verdicts[v] ?? 0;
        if (n === 0 && v !== "IDENTIFIED") return null;
        return (
          <span key={v} className="row" style={{ gap: 6 }}>
            <svg width="12" height="12" aria-hidden>
              <rect width="12" height="12" fill={VERDICT_STRIP[v].color} fillOpacity={VERDICT_STRIP[v].opacity ?? 1} />
            </svg>
            <span className="muted">
              {VERDICT_STRIP[v].label}: <span className="mono">{n}</span>
            </span>
          </span>
        );
      })}
    </div>
  );
}

const FACE_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-5)"];

/** Badge for the tracked log. */
export function trackingTone(tr: TrackingDoc): { tone: Tone; label: string } {
  if (tr.status === "TRACKED") return { tone: "heldout", label: "tracked, noise model consistent" };
  if (tr.status === "INCONSISTENT") return { tone: "fallback", label: "tracked, readings move more than the noise allows" };
  return { tone: "refused", label: tr.status === "STOPPED" ? "stopped at the time limit" : "not tracked" };
}

/** The loads tracked across the whole log: smoothed with bands, gauges the fault test left out, and the noise check. */
export function TrackingResult({ tr, xLabel, faces }: { tr: TrackingDoc; xLabel: string; faces: string[] }) {
  const [error, setError] = useState<string | null>(null);
  const tone = trackingTone(tr);
  const head = (
    <div className="row spread">
      <h3 style={{ margin: 0 }}>The loads tracked across the log</h3>
      <StatusBadge tone={tone.tone}>{tone.label}</StatusBadge>
    </div>
  );
  if (!tr.summary || !tr.frames) {
    return (
      <div className="stack" style={{ gap: 8 }}>
        {head}
        <p className="muted" style={{ margin: 0 }}>
          {tr.reason}
        </p>
      </div>
    );
  }
  const frames = tr.frames;
  const s = tr.summary;
  const t = frames.map((f) => f.t_s);
  const shown = faces.length > 0 ? faces : [...new Set(frames.flatMap((f) => f.loads.map((l) => l.face_tag)))].slice(0, 3);
  const series: BandSeries[] = shown.flatMap((face, k) => {
    const of = (f: TrackFrame) => f.loads.find((l) => l.face_tag === face) ?? null;
    const color = FACE_COLORS[k] ?? "var(--chart-1)";
    const out: BandSeries[] = [
      {
        label: `${face}, tracked (smoothed)`,
        color,
        y: frames.map((f) => (f.verdict === "NO_READING" ? null : (of(f)?.magnitude_n ?? null))),
        lo: frames.map((f) => of(f)?.magnitude_90_n[0] ?? null),
        hi: frames.map((f) => of(f)?.magnitude_90_n[1] ?? null),
      },
    ];
    for (const ref of (tr.references ?? []).filter((r) => r.face_tag === face)) {
      out.push({ label: `${ref.column}, measured`, color, dash: "6 4", y: ref.series.map((p) => p.measured_n) });
    }
    return out;
  });
  const tracked = (s.verdicts.TRACKED ?? 0) + (s.verdicts.TRACKED_WITHOUT ?? 0);
  const c = s.consistency;
  const download = async () => {
    setError(null);
    try {
      if (tr.csv_path) await api.downloadArtifact(tr.csv_path);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };
  return (
    <div className="stack" style={{ gap: 10 }}>
      {head}
      <p className="muted" style={{ margin: 0 }}>
        Every row of the window ({tr.rows_tracked} rows), read together: a Kalman filter and smoother with the explanation
        the twin chose most ({tr.explanation?.label}), the load-change rate fitted to the log, and a gauge that
        disagrees with the others left out for that moment.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
        <Stat label="Rows tracked" value={`${tracked} of ${s.moments}`} hint={`${s.verdicts.REFUSED ?? 0} refused`} />
        <Stat
          label="Gauges left out"
          value={`${s.channel_faults.length}`}
          hint={`${s.verdicts.TRACKED_WITHOUT ?? 0} rows tracked without one`}
        />
        <Stat
          label="Innovations above their 97.5% range"
          value={pct(c.share_above_97_5)}
          hint={c.conservative ? "expected 2.5%; many below too: the bands are wider than needed" : "expected 2.5%"}
        />
        {(tr.references ?? []).map((r) =>
          r.rms_error_n === null ? null : (
            <Stat
              key={r.column}
              label={`Tracked against ${r.column}`}
              value={`${fmt(r.rms_error_n, 3)} N RMS`}
              hint={`${r.inside_90_band} of ${r.moments_compared} inside the 90% band`}
            />
          ),
        )}
      </div>
      <div className="row" style={{ gap: 16, flexWrap: "wrap" }} aria-label="Verdicts of the tracked rows">
        {(Object.keys(TRACK_STRIP) as TrackVerdict[]).map((v) =>
          (s.verdicts[v] ?? 0) === 0 && v !== "TRACKED" ? null : (
            <span key={v} className="row" style={{ gap: 6 }}>
              <svg width="12" height="12" aria-hidden>
                <rect width="12" height="12" fill={TRACK_STRIP[v].color} fillOpacity={TRACK_STRIP[v].opacity ?? 1} />
              </svg>
              <span className="muted">
                {TRACK_STRIP[v].label}: <span className="mono">{s.verdicts[v] ?? 0}</span>
              </span>
            </span>
          ),
        )}
      </div>
      {series.length > 0 ? (
        <TimeChart
          t={t}
          series={series}
          verdicts={frames.map((f) => f.verdict)}
          strip={TRACK_STRIP}
          xLabel={xLabel}
          yLabel="load (N)"
          ariaLabel="Tracked load over time"
        />
      ) : null}
      {s.channel_faults.length > 0 ? (
        <table className="table" aria-label="Gauges left out by the fault test">
          <thead>
            <tr>
              <th>Gauge</th>
              <th>Rows left out</th>
              <th>First</th>
              <th>Last</th>
              <th>Pattern</th>
            </tr>
          </thead>
          <tbody>
            {s.channel_faults.map((f) => (
              <tr key={f.sensor_id}>
                <td className="mono">{f.sensor_id}</td>
                <td className="mono">{f.moments_left_out}</td>
                <td className="mono">{fmt(f.first_t_s)}</td>
                <td className="mono">{fmt(f.last_t_s)}</td>
                <td>{f.persistent ? "stays off from then on: check its bond and wiring" : "now and then"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {c.biased_channels.length > 0 ? (
        <p className="muted" style={{ margin: 0 }}>
          Systematic offset against the model on{" "}
          {c.biased_channels.map((b) => b.sensor_id ?? "?").join(", ")}: a calibration with known loads would measure it.
        </p>
      ) : null}
      {tr.reason ? <p className="muted" style={{ margin: 0 }}>{tr.reason}</p> : null}
      <div className="row">
        {tr.csv_path ? (
          <Button variant="secondary" onClick={() => void download()}>
            Download the tracked loads (CSV)
          </Button>
        ) : null}
        {error ? (
          <span role="alert" style={{ color: "var(--danger)" }}>
            {error}
          </span>
        ) : null}
      </div>
      <EpistemicBanner>{tr.epistemic_scope}</EpistemicBanner>
    </div>
  );
}

/** The log moment by moment: loads with their bands against the load cells, peak stress, and every refusal. */
export function ReplayResult({ doc, onUsePeak }: { doc: ReplayDoc; onUsePeak?: (path: string) => void }) {
  const [error, setError] = useState<string | null>(null);
  const t = doc.frames.map((f) => f.t_s);
  // Without a time column the twin numbers the moments by their row, so the axis says so.
  const xLabel = doc.log.time_column ? "time (s)" : "row of the log";
  const verdicts = doc.frames.map((f) => f.verdict);
  const faces = Object.entries(doc.summary.largest_load_n)
    .sort((a, b) => b[1] - a[1])
    .slice(0, FACE_COLORS.length)
    .map(([f]) => f);
  const loadSeries: BandSeries[] = faces.flatMap((face, k) => {
    const of = (f: ReplayFrame) => f.loads.find((l) => l.face_tag === face) ?? null;
    const color = FACE_COLORS[k] ?? "var(--chart-1)";
    const out: BandSeries[] = [
      {
        label: `${face}, identified`,
        color,
        y: doc.frames.map((f) => of(f)?.magnitude_n ?? null),
        lo: doc.frames.map((f) => of(f)?.magnitude_90_n[0] ?? null),
        hi: doc.frames.map((f) => of(f)?.magnitude_90_n[1] ?? null),
      },
    ];
    for (const ref of doc.references.filter((r) => r.face_tag === face)) {
      // Same colour as the face it measures, dashed: solid is the twin, dashed the load cell.
      out.push({ label: `${ref.column}, measured`, color, dash: "6 4", y: ref.series.map((p) => p.measured_n) });
    }
    return out;
  });
  const peak = doc.summary.highest_peak_von_mises;
  const tone = replayTone(doc);
  const notIdentified = doc.frames.filter((f) => f.verdict !== "IDENTIFIED");
  const download = async () => {
    setError(null);
    try {
      await api.downloadArtifact(doc.csv_path);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };
  return (
    <Card>
      <div className="stack" style={{ gap: 10 }}>
        <div className="row spread">
          <h3 style={{ margin: 0 }}>The log, moment by moment</h3>
          <span className="row">
            <StatusBadge tone={tone.tone}>{tone.label}</StatusBadge>
            <ReceiptChip sha={doc.receipt_sha256} />
          </span>
        </div>
        {(doc.warnings ?? []).map((w) => (
          <div key={w} className="banner" role="note">
            {w}
          </div>
        ))}
        {doc.window.stopped_at_time_limit ? (
          <div className="banner" role="alert" style={{ borderLeftColor: "var(--warning)" }}>
            Stopped at the time limit after {doc.window.moments_replayed} of {doc.window.moments_selected} moments. Narrow
            the window or lower the number of moments to replay the rest.
          </div>
        ) : null}
        <p className="muted" style={{ margin: 0 }}>
          {doc.window.moments_replayed} moments of <span className="mono">{doc.log.file ?? "the log"}</span> ({doc.log.rows}{" "}
          rows{doc.log.time_column ? "" : ", no time column: the row number is the time"}), each read by the twin on its
          own.{" "}
          {doc.calibration ? `The twin uses the calibration of this part (${doc.calibration.cases} known-load reading sets).` : "The twin is not calibrated on this part."}
        </p>
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
          <Stat label="Moments identified" value={`${doc.summary.verdicts.IDENTIFIED ?? 0} of ${doc.summary.moments}`} />
          {peak ? (
            <Stat
              label="Highest peak von Mises"
              value={`${fmt(peak.mean, 3)} MPa`}
              hint={`at ${doc.log.time_column ? `${fmt(peak.t_s, 4)} s` : `row ${peak.t_s}`}; 95%: ${fmt(peak.p95, 3)} MPa${peak.safety_factor === null ? "" : `; safety factor ${fmt(peak.safety_factor, 3)}`}`}
            />
          ) : null}
          {doc.references.map((r) =>
            r.rms_error_n === null ? null : (
              <Stat
                key={r.column}
                label={`Against ${r.column}`}
                value={`${fmt(r.rms_error_n, 3)} N RMS`}
                hint={`${r.inside_90_band} of ${r.moments_compared} inside the 90% band`}
              />
            ),
          )}
        </div>
        <VerdictLegend doc={doc} />
        {faces.length > 0 ? (
          <TimeChart t={t} series={loadSeries} verdicts={verdicts} xLabel={xLabel} yLabel="load (N)" ariaLabel="Identified load over time" />
        ) : null}
        <TimeChart
          t={t}
          series={[
            {
              label: "peak von Mises",
              color: "var(--chart-4)",
              y: doc.frames.map((f) => f.peak_von_mises_mpa?.mean ?? null),
              lo: doc.frames.map((f) => f.peak_von_mises_mpa?.p05 ?? null),
              hi: doc.frames.map((f) => f.peak_von_mises_mpa?.p95 ?? null),
            },
          ]}
          verdicts={verdicts}
          xLabel={xLabel}
          yLabel="stress (MPa)"
          ariaLabel="Peak von Mises stress over time"
        />
        <div className="row">
          {doc.peak_readings_path && onUsePeak ? (
            <Button variant="secondary" onClick={() => onUsePeak(doc.peak_readings_path as string)}>
              Reconstruct the highest-stress moment
            </Button>
          ) : null}
          <Button variant="secondary" onClick={() => void download()}>
            Download the loads over time (CSV)
          </Button>
          <span className="muted">
            That moment's readings go into the reconstruction above, for its full field, a design brief and the part check.
          </span>
          {error ? (
            <span role="alert" style={{ color: "var(--danger)" }}>
              {error}
            </span>
          ) : null}
        </div>
        {notIdentified.length > 0 ? (
          <details>
            <summary className="muted" style={{ cursor: "pointer" }}>
              Moments not identified ({notIdentified.length}) and why
            </summary>
            <table className="table" aria-label="Moments not identified">
              <thead>
                <tr>
                  <th>{doc.log.time_column ? "Time (s)" : "Row"}</th>
                  <th>Verdict</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {notIdentified.slice(0, 50).map((f) => (
                  <tr key={f.row}>
                    <td className="mono">{fmt(f.t_s)}</td>
                    <td>{VERDICT_STRIP[f.verdict].label}</td>
                    <td>{f.reason ?? ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        ) : null}
        <details>
          <summary className="muted" style={{ cursor: "pointer" }}>
            Channels and their noise
          </summary>
          <table className="table" aria-label="Channels">
            <thead>
              <tr>
                <th>Sensor</th>
                <th>Log column</th>
                <th>Noise (σ)</th>
                <th>From</th>
              </tr>
            </thead>
            <tbody>
              {doc.channels.map((c) => (
                <tr key={c.sensor_id}>
                  <td className="mono">{c.sensor_id}</td>
                  <td className="mono">{c.column}</td>
                  <td className="mono">{c.sigma === null ? "" : fmt(c.sigma, 3)}</td>
                  <td className="muted">{c.sigma_source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <EpistemicBanner>{doc.epistemic_scope}</EpistemicBanner>
        {doc.tracking ? <TrackingResult tr={doc.tracking} xLabel={xLabel} faces={faces} /> : null}
      </div>
    </Card>
  );
}

/** Validate → Sensor readings → "Replay a sensor log": the same twin, run over every moment of a log. */
export function SensorLogReplay({
  workspace,
  layoutPath,
  upload,
  onUsePeak,
}: {
  workspace: string;
  layoutPath: string | null;
  upload: (onDone: (path: string) => void) => ReactNode;
  onUsePeak: (path: string) => void;
}) {
  // The layout is fixed when the log is uploaded, so reconstructing one moment above keeps this result on screen.
  const [run, setRun] = useState<{ log: string; layout: string } | null>(null);
  return (
    <details>
      <summary className="muted" style={{ cursor: "pointer" }}>
        Have a log over time? Replay it through the twin
      </summary>
      <div className="stack" style={{ gap: 8 }}>
        <p className="muted" style={{ margin: 0 }}>
          A CSV from the logger: a time column (t_s, time_s, time or t) and one column per sensor, named by the sensor
          ids of the readings above, in microstrain unless you say otherwise. The readings above say where each sensor
          sits; their values are not used. Load-cell columns can be compared with the identified loads afterwards. The
          part is factorized once, so a long log costs one FEM solve.
        </p>
        {layoutPath ? (
          <div className="row">
            {upload((log) => setRun({ log, layout: layoutPath }))}
            <span className="muted">
              Sensor positions from <span className="mono">{layoutPath}</span>
            </span>
          </div>
        ) : (
          <p className="muted" style={{ margin: 0 }}>
            Upload or simulate readings first: they give the position, direction and gage length of each sensor in the
            log.
          </p>
        )}
        {run ? (
          <CapabilityTool
            key={`${workspace}|${run.layout}|${run.log}`}
            capability="identify.replay_sensor_log_3d"
            title="Replay the log"
            intro={
              <>
                Every moment is read on its own, like one set of readings: the loads with their 90% bands, the peak
                stress, and a verdict. Refused moments say why. Name load-cell columns under reference loads to compare.
                Switch on track loads to also read the whole log together: neighbouring moments inform each other and
                a gauge that comes loose is left out and named.
              </>
            }
            initial={{ workspace_dir: workspace, layout_path: run.layout, log_path: run.log }}
            runLabel="Replay"
            view={(r) => (isReplay(r) ? <ReplayResult doc={r} onUsePeak={onUsePeak} /> : null)}
          />
        ) : null}
      </div>
    </details>
  );
}
