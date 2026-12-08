import { linePath, linearScale, niceTicks } from "../lib/chartMath";
import { formatNumber } from "../lib/run";

const W = 560;
const H = 260;
const M = { l: 64, r: 16, t: 14, b: 40 };

/** One curve on linear axes, e.g. a uniaxial stress-stretch response. */
export function CurveChart({
  x,
  y,
  xLabel,
  yLabel,
  label,
}: {
  x: number[];
  y: number[];
  xLabel: string;
  yLabel: string;
  label: string;
}) {
  if (x.length < 2 || x.length !== y.length) return null;
  const xMin = Math.min(...x);
  const xMax = Math.max(...x);
  const yMin = Math.min(0, ...y);
  const yMax = Math.max(0, ...y);
  const pad = (yMax - yMin) * 0.08 || 1;
  const sx = linearScale([xMin, xMax], [M.l, W - M.r]);
  const sy = linearScale([yMin - (yMin < 0 ? pad : 0), yMax + pad], [H - M.b, M.t]);
  const xt = niceTicks(xMin, xMax, 5);
  const yt = niceTicks(sy.domain[0], sy.domain[1], 5);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} style={{ width: "100%", maxWidth: 640, height: "auto" }}>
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
      <path d={linePath(x, y, sx, sy)} fill="none" stroke="var(--chart-1, #7170ff)" strokeWidth={2} />
    </svg>
  );
}
