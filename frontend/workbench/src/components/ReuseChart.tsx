import type { ReuseCurves } from "../api/types";
import {
  OPTION_LABEL,
  countLabel,
  decadeTicks,
  durationLabel,
  extent,
  linePath,
  logScale,
  timeTicks,
  winnerRuns,
} from "../lib/chartMath";
import { ChartData, Swatch, dashFor } from "./ChartData";

const ORDER = ["fem_only", "retrain", "test_time_lora"];
const dashOf = (name: string) => dashFor(Math.max(ORDER.indexOf(name), 0));

// Three options, three hues that stay distinguishable in both themes.
const COLORS: Record<string, string> = {
  fem_only: "var(--chart-1, #7170ff)",
  retrain: "var(--chart-2, #5fb878)",
  test_time_lora: "var(--chart-3, #e0a458)",
};

const W = 720;
const H = 320;
const M = { l: 64, r: 16, t: 16, b: 40 };

/** Total cost per option against the number of queries, with the winner shaded. */
export function ReuseChart({ curves, expectedQueries }: { curves: ReuseCurves; expectedQueries: number }) {
  const { queries, series, winner } = curves;
  if (queries.length < 2) return null;
  const all = Object.values(series).flat().filter((v) => v > 0);
  const [yMin, yMax] = extent(all);
  const sx = logScale([queries[0] as number, queries[queries.length - 1] as number], [M.l, W - M.r]);
  const sy = logScale([yMin * 0.8, yMax * 1.2], [H - M.b, M.t]);
  const xt = decadeTicks(sx.domain[0], sx.domain[1]);
  const yt = timeTicks(sy.domain[0], sy.domain[1]);
  const runs = winnerRuns(winner);
  const marker = sx(Math.min(Math.max(expectedQueries, sx.domain[0]), sx.domain[1]));

  const names = Object.keys(series);
  return (
    <figure style={{ margin: 0 }}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Total cost of each option against the number of queries"
        style={{ width: "100%", maxWidth: 900, height: "auto", display: "block" }}
      >
        {runs.map((r) => {
          const x0 = sx(queries[r.from] as number);
          const x1 = sx(queries[Math.min(r.to + 1, queries.length - 1)] as number);
          return (
            <rect
              key={`${r.option}-${r.from}`}
              x={x0}
              y={M.t}
              width={Math.max(x1 - x0, 1)}
              height={H - M.t - M.b}
              fill={COLORS[r.option] ?? "var(--accent)"}
              opacity={0.07}
            />
          );
        })}
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
            <text x={M.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="12" fill="var(--ink-subtle)">
              {durationLabel(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={M.t} y2={H - M.b} stroke="var(--hairline)" />
            <text x={sx(v)} y={H - M.b + 16} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
              {countLabel(v)}
            </text>
          </g>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
          Expected queries
        </text>
        {Object.entries(series).map(([name, ys]) => (
          <path
            key={name}
            d={linePath(queries, ys, sx, sy)}
            fill="none"
            stroke={COLORS[name] ?? "var(--accent)"}
            strokeWidth={2}
            strokeDasharray={dashOf(name)}
          >
            <title>{OPTION_LABEL[name] ?? name}</title>
          </path>
        ))}
        <line
          x1={marker}
          x2={marker}
          y1={M.t}
          y2={H - M.b}
          stroke="var(--ink)"
          strokeDasharray="4 3"
          data-testid="expected-marker"
        />
      </svg>
      <ChartData
        caption="Total cost of each option (seconds) against the number of queries"
        columns={["Queries", ...names.map((n) => `${OPTION_LABEL[n] ?? n} (s)`)]}
        rows={queries.map((q, i) => [q, ...names.map((n) => series[n]?.[i] ?? NaN)])}
      />
    </figure>
  );
}

export function ChartLegend({ names }: { names: string[] }) {
  return (
    <div className="row">
      {names.map((n) => (
        <span key={n} className="row" style={{ gap: 6 }}>
          <Swatch color={COLORS[n] ?? "var(--accent)"} dash={dashOf(n)} />
          <span className="muted">{OPTION_LABEL[n] ?? n}</span>
        </span>
      ))}
    </div>
  );
}
