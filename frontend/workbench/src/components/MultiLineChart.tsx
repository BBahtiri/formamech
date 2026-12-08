import { linePath, linearScale, niceTicks } from "../lib/chartMath";
import { formatNumber } from "../lib/run";

const W = 640;
const H = 280;
const M = { l: 64, r: 16, t: 14, b: 40 };

export interface Series {
  label: string;
  y: number[];
  color: string;
  dashed?: boolean;
}

export interface RefLine {
  y: number;
  label: string;
  color: string;
}

/** Several curves on shared linear axes, with labelled horizontal reference lines (limits). */
export function MultiLineChart({
  x,
  series,
  refs = [],
  xLabel,
  yLabel,
  ariaLabel,
}: {
  x: number[];
  series: Series[];
  refs?: RefLine[];
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
}) {
  const drawn = series.filter((s) => s.y.length === x.length && x.length > 1);
  if (drawn.length === 0) return null;
  const ys = [...drawn.flatMap((s) => s.y), ...refs.map((r) => r.y)];
  const yMin = Math.min(...ys);
  const yMax = Math.max(...ys);
  const pad = (yMax - yMin) * 0.08 || 1;
  const xMax = x[x.length - 1] ?? 1;
  const sx = linearScale([x[0] ?? 0, xMax], [M.l, W - M.r]);
  const sy = linearScale([yMin - pad, yMax + pad], [H - M.b, M.t]);
  const xt = niceTicks(x[0] ?? 0, xMax, 5);
  const yt = niceTicks(sy.domain[0], sy.domain[1], 5);
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel} style={{ width: "100%", maxWidth: 720, height: "auto" }}>
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
            <text x={M.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="11" fill="var(--ink-subtle)">
              {formatNumber(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={M.t} y2={H - M.b} stroke="var(--hairline)" />
            <text x={sx(v)} y={H - M.b + 16} textAnchor="middle" fontSize="11" fill="var(--ink-subtle)">
              {formatNumber(v)}
            </text>
          </g>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize="11" fill="var(--ink-subtle)">
          {xLabel}
        </text>
        <text
          x={14}
          y={(M.t + H - M.b) / 2}
          textAnchor="middle"
          fontSize="11"
          fill="var(--ink-subtle)"
          transform={`rotate(-90 14 ${(M.t + H - M.b) / 2})`}
        >
          {yLabel}
        </text>
        {refs.map((r) => (
          <g key={r.label}>
            <line x1={M.l} x2={W - M.r} y1={sy(r.y)} y2={sy(r.y)} stroke={r.color} strokeDasharray="6 4" strokeWidth={1.5} />
            <text x={W - M.r - 4} y={sy(r.y) - 5} textAnchor="end" fontSize="11" fill={r.color}>
              {r.label}
            </text>
          </g>
        ))}
        {drawn.map((s) => (
          <path
            key={s.label}
            d={linePath(x, s.y, sx, sy)}
            fill="none"
            stroke={s.color}
            strokeWidth={2}
            strokeDasharray={s.dashed ? "5 4" : undefined}
          />
        ))}
      </svg>
      <figcaption className="row" style={{ gap: 16 }}>
        {drawn.map((s) => (
          <span key={s.label} className="row" style={{ gap: 6 }}>
            <span
              aria-hidden
              style={{ width: 14, height: 3, background: s.color, display: "inline-block", borderRadius: 2 }}
            />
            <span className="muted">{s.label}</span>
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
