import { decadeTicks, linePath, linearScale, logScale, niceTicks } from "../lib/chartMath";
import type { Increment } from "../lib/convergence";
import { formatNumber } from "../lib/run";
import { ChartData, Swatch } from "./ChartData";

const W = 640;
const H = 260;
const M = { l: 64, r: 16, t: 14, b: 40 };
const FLOOR = 1e-12;
const MAX_DECADES_LABELLED = 6;
// More boundaries than this between load steps would hide the curve.
const MAX_BOUNDARIES = 25;

const percent = (load: number | null) => (load === null ? "" : `${formatNumber(100 * load)} %`);

/**
 * Residual over its tolerance against the iteration, one line per load step. The dashed line at 1 is
 * where the equations count as solved; a load step that never got there is grey and dashed.
 */
export function ConvergenceChart({ history }: { history: Increment[] }) {
  const points: { x: number; y: number | null; inc: Increment }[] = [];
  for (const inc of history) for (const y of inc.residuals) points.push({ x: points.length + 1, y, inc });
  if (points.length < 2) return null;

  const finite = points.flatMap((p) => (p.y === null ? [] : [p.y]));
  const positive = finite.filter((v) => v > 0);
  const lo = Math.max(FLOOR, Math.min(1, ...positive) / 3);
  const hi = Math.max(1, ...positive) * 3;
  const sx = linearScale([1, points.length], [M.l, W - M.r]);
  const sy = logScale([lo, hi], [H - M.b, M.t]);
  // A residual that is no longer a number belongs at the top: the iteration has blown up there.
  const drawn = (y: number | null) => y ?? hi;
  const decades = decadeTicks(lo, hi);
  const skip = Math.max(1, Math.ceil(decades.length / MAX_DECADES_LABELLED));
  const groups = history
    .map((inc) => ({ inc, pts: points.filter((p) => p.inc === inc) }))
    .filter((g) => g.pts.length > 0);
  const label = "Residual over its tolerance against the solver iteration";
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} style={{ width: "100%", maxWidth: 720, height: "auto" }}>
        {decades
          .filter((_, i) => i % skip === 0)
          .map((v) => (
            <g key={`y${v}`}>
              <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
              <text x={M.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="12" fill="var(--ink-subtle)">
                {v.toExponential(0).replace("e+", "e")}
              </text>
            </g>
          ))}
        {niceTicks(1, points.length, 6)
          .filter((v) => Number.isInteger(v))
          .map((v) => (
            <text key={`x${v}`} x={sx(v)} y={H - M.b + 16} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
              {v}
            </text>
          ))}
        {groups.length <= MAX_BOUNDARIES
          ? groups.slice(1).map((g) => {
              const x = sx((g.pts[0]?.x ?? 1) - 0.5);
              return <line key={`b${g.inc.number}`} x1={x} x2={x} y1={M.t} y2={H - M.b} stroke="var(--hairline-strong)" />;
            })
          : null}
        <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
          Iteration
        </text>
        <text
          x={14}
          y={(M.t + H - M.b) / 2}
          textAnchor="middle"
          fontSize="12"
          fill="var(--ink-subtle)"
          transform={`rotate(-90 14 ${(M.t + H - M.b) / 2})`}
        >
          Residual / tolerance
        </text>
        <line x1={M.l} x2={W - M.r} y1={sy(1)} y2={sy(1)} stroke="var(--ink-muted)" strokeDasharray="2 3" strokeWidth={1.5} />
        {groups.map(({ inc, pts }) => {
          const color = inc.solved ? "var(--chart-1)" : "var(--ink-subtle)";
          const last = pts[pts.length - 1]!;
          return (
            <g key={inc.number}>
              <path
                d={linePath(pts.map((p) => p.x), pts.map((p) => drawn(p.y)), sx, sy)}
                fill="none"
                stroke={color}
                strokeWidth={2}
                strokeDasharray={inc.solved ? undefined : "6 4"}
              />
              <circle cx={sx(last.x)} cy={sy(drawn(last.y))} r={3} fill={color} />
            </g>
          );
        })}
      </svg>
      <figcaption className="row" style={{ gap: 16 }}>
        {groups.some((g) => g.inc.solved) ? (
          <span className="row" style={{ gap: 6 }}>
            <Swatch color="var(--chart-1)" />
            <span className="muted">Load step solved</span>
          </span>
        ) : null}
        {groups.some((g) => !g.inc.solved) ? (
          <span className="row" style={{ gap: 6 }}>
            <Swatch color="var(--ink-subtle)" dash="6 4" />
            <span className="muted">Load step not solved</span>
          </span>
        ) : null}
        <span className="row" style={{ gap: 6 }}>
          <Swatch color="var(--ink-muted)" dash="2 3" />
          <span className="muted">Solved below this line</span>
        </span>
      </figcaption>
      <ChartData
        caption={label}
        columns={["Iteration", "Load step", "Load", "Residual / tolerance", "Load step solved"]}
        rows={points.map((p) => [p.x, p.inc.number, percent(p.inc.load), p.y ?? "not finite", p.inc.solved ? "yes" : "no"])}
      />
    </figure>
  );
}
