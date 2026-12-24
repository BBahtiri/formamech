import { extent, linePath, linearScale, niceTicks } from "../lib/chartMath";
import { formatNumber } from "../lib/run";
import { ChartData, Swatch, dashFor } from "./ChartData";

const W = 560;
const H = 300;
const M = { l: 64, r: 16, t: 14, b: 40 };

export interface XYSeries {
  label: string;
  x: number[];
  y: number[];
  color: string;
  dashed?: boolean;
  /** Draw markers only (measurements), no line. */
  markers?: boolean;
}

/** Several curves with their own x values on shared linear axes: hysteresis loops, measured dots against model lines. */
export function XYChart({
  series,
  xLabel,
  yLabel,
  ariaLabel,
}: {
  series: XYSeries[];
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
}) {
  const drawn = series.filter((s) => s.x.length === s.y.length && s.x.length > (s.markers ? 0 : 1));
  if (drawn.length === 0) return null;
  const [xMin, xMax] = extent(drawn.flatMap((s) => s.x));
  const [yMin, yMax] = extent(drawn.flatMap((s) => s.y));
  const px = (xMax - xMin) * 0.04 || 1;
  const py = (yMax - yMin) * 0.08 || 1;
  const sx = linearScale([xMin - px, xMax + px], [M.l, W - M.r]);
  const sy = linearScale([yMin - py, yMax + py], [H - M.b, M.t]);
  const xt = niceTicks(xMin - px, xMax + px, 5);
  const yt = niceTicks(yMin - py, yMax + py, 5);
  const longest = drawn.reduce((a, s) => (s.x.length > a.x.length ? s : a), drawn[0] as XYSeries);
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel} style={{ width: "100%", maxWidth: 640, height: "auto" }}>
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
        {drawn.map((s, i) =>
          s.markers ? (
            <g key={s.label} fill={s.color}>
              {s.x.map((xv, j) => (
                <circle key={j} cx={sx(xv)} cy={sy(s.y[j] as number)} r={3} />
              ))}
            </g>
          ) : (
            <path
              key={s.label}
              d={linePath(s.x, s.y, sx, sy)}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={dashFor(i, s.dashed)}
            />
          ),
        )}
      </svg>
      <figcaption className="row" style={{ gap: 16 }}>
        {drawn.map((s, i) => (
          <span key={s.label} className="row" style={{ gap: 6 }}>
            {s.markers ? (
              <svg width="22" height="8" aria-hidden style={{ flex: "none" }}>
                <circle cx="11" cy="4" r="3" fill={s.color} />
              </svg>
            ) : (
              <Swatch color={s.color} dash={dashFor(i, s.dashed)} />
            )}
            <span className="muted">{s.label}</span>
          </span>
        ))}
      </figcaption>
      <ChartData
        caption={ariaLabel}
        columns={[xLabel, ...drawn.map((s) => s.label)]}
        rows={longest.x.map((xv, i) => [xv, ...drawn.map((s) => (s.x.length === longest.x.length ? (s.y[i] as number) : ""))])}
      />
    </figure>
  );
}
