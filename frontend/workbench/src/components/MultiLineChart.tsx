import { decadeTicks, extent, linePath, linearScale, logScale, niceTicks } from "../lib/chartMath";
import { ChartData, Swatch, dashFor } from "./ChartData";
import { formatNumber } from "../lib/run";

const W = 640;
const H = 280;
const M = { l: 64, r: 16, t: 14, b: 40 };

export interface Series {
  label: string;
  /** `null` where there is no value: the line breaks there. */
  y: (number | null)[];
  color: string;
  dashed?: boolean;
}

export interface RefLine {
  y: number;
  label: string;
  color: string;
}

/** A stretch of the x axis that stands out, such as when a contact slips. */
export interface Band {
  from: number;
  to: number;
  label: string;
  color: string;
}

/** What lies between two curves, such as where a value stays in nine of ten cases. */
export interface Area {
  low: number[];
  high: number[];
  label: string;
  color: string;
}

const AREA_OPACITY = 0.22;

/** Several curves on shared axes, with labelled horizontal reference lines (limits), shaded stretches and areas. */
export function MultiLineChart({
  x,
  series,
  refs = [],
  bands = [],
  areas = [],
  logX = false,
  xLabel,
  yLabel,
  ariaLabel,
}: {
  x: number[];
  series: Series[];
  refs?: RefLine[];
  bands?: Band[];
  areas?: Area[];
  /** A logarithmic x axis, for values above 0 over several powers of ten. */
  logX?: boolean;
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
}) {
  const drawn = series.filter((s) => s.y.length === x.length && x.length > 1);
  if (drawn.length === 0) return null;
  const ys = [...drawn.flatMap((s) => s.y.filter((v) => v !== null)), ...refs.map((r) => r.y), ...areas.flatMap((a) => [...a.low, ...a.high])];
  const [yMin, yMax] = extent(ys);
  const pad = (yMax - yMin) * 0.08 || 1;
  const xMax = x[x.length - 1] ?? 1;
  const sx = (logX ? logScale : linearScale)([x[0] ?? 0, xMax], [M.l, W - M.r]);
  const sy = linearScale([yMin - pad, yMax + pad], [H - M.b, M.t]);
  const xt = logX ? decadeTicks(x[0] ?? 0, xMax) : niceTicks(x[0] ?? 0, xMax, 5);
  const yt = niceTicks(sy.domain[0], sy.domain[1], 5);
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel} style={{ width: "100%", maxWidth: 720, height: "auto" }}>
        {bands.map((b) => (
          <g key={`${b.label}${b.from}`}>
            <rect
              x={sx(b.from)}
              y={M.t}
              width={Math.max(2, sx(b.to) - sx(b.from))}
              height={H - M.b - M.t}
              fill={b.color}
              fillOpacity={0.18}
            />
            <text x={sx(b.from) + 4} y={M.t + 12} fontSize="12" fill={b.color}>
              {b.label}
            </text>
          </g>
        ))}
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
            <text x={M.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="12" fill="var(--ink-subtle)">
              {formatNumber(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={M.t} y2={H - M.b} stroke="var(--hairline)" />
            <text x={sx(v)} y={H - M.b + 16} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
              {formatNumber(v)}
            </text>
          </g>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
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
        {areas.map((a) => (
          <path
            key={a.label}
            d={`${linePath(x, a.high, sx, sy)} ${linePath([...x].reverse(), [...a.low].reverse(), sx, sy).replace("M", "L")} Z`}
            fill={a.color}
            fillOpacity={AREA_OPACITY}
          />
        ))}
        {refs.map((r) => (
          <g key={r.label}>
            <line x1={M.l} x2={W - M.r} y1={sy(r.y)} y2={sy(r.y)} stroke={r.color} strokeDasharray="6 4" strokeWidth={1.5} />
            <text x={W - M.r - 4} y={sy(r.y) - 5} textAnchor="end" fontSize="12" fill={r.color}>
              {r.label}
            </text>
          </g>
        ))}
        {drawn.map((s, i) => (
          <path
            key={s.label}
            d={linePath(x, s.y, sx, sy)}
            fill="none"
            stroke={s.color}
            strokeWidth={2}
            strokeLinecap="round"
            strokeDasharray={dashFor(i, s.dashed)}
          />
        ))}
      </svg>
      <figcaption className="row" style={{ gap: 16 }}>
        {areas.map((a) => (
          <span key={a.label} className="row" style={{ gap: 6 }}>
            <svg width="22" height="10" aria-hidden style={{ flex: "none" }}>
              <rect width="22" height="10" fill={a.color} fillOpacity={AREA_OPACITY} />
            </svg>
            <span className="muted">{a.label}</span>
          </span>
        ))}
        {drawn.map((s, i) => (
          <span key={s.label} className="row" style={{ gap: 6 }}>
            <Swatch color={s.color} dash={dashFor(i, s.dashed)} />
            <span className="muted">{s.label}</span>
          </span>
        ))}
      </figcaption>
      <ChartData
        caption={ariaLabel}
        columns={[xLabel, ...drawn.map((s) => s.label), ...areas.flatMap((a) => [`${a.label}, from`, `${a.label}, to`])]}
        rows={x.map((xv, i) => [
          xv,
          ...drawn.map((s) => s.y[i] ?? "–"),
          ...areas.flatMap((a) => [a.low[i] ?? "–", a.high[i] ?? "–"]),
        ])}
      />
    </figure>
  );
}
