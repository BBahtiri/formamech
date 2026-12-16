import type { RedTeamProbe } from "../api/types";

/**
 * Each FEM probe as a bar: its worst error divided by the tolerance, so 1 is the
 * line a counterexample crosses. Bars are in probe order, which is the order the
 * search spent its budget.
 */
export function ProbeChart({ probes }: { probes: RedTeamProbe[] }) {
  const scored = probes.filter((p) => p.score != null);
  if (scored.length === 0) return null;
  const width = 560;
  const height = 140;
  const pad = { l: 36, r: 8, t: 8, b: 22 };
  const top = Math.max(1.25, ...scored.map((p) => p.score as number)) * 1.1;
  const slot = (width - pad.l - pad.r) / probes.length;
  const y = (v: number) => pad.t + (1 - v / top) * (height - pad.t - pad.b);
  const crossed = scored.filter((p) => (p.score as number) > 1).length;
  return (
    <figure className="stack" style={{ margin: 0, gap: 4 }}>
      <svg
        role="img"
        aria-label={`${probes.length} FEM probes; ${crossed} crossed the tolerance line`}
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", maxWidth: width, height: "auto" }}
      >
        <line x1={pad.l} x2={width - pad.r} y1={y(1)} y2={y(1)} stroke="var(--ink-subtle)" strokeDasharray="4 3" />
        <text x={pad.l - 4} y={y(1) + 4} textAnchor="end" fontSize={11} fill="var(--ink-subtle)">
          1×
        </text>
        <text x={pad.l - 4} y={y(0) + 4} textAnchor="end" fontSize={11} fill="var(--ink-subtle)">
          0
        </text>
        {probes.map((p, i) => {
          const x = pad.l + i * slot + slot * 0.15;
          const w = slot * 0.7;
          if (p.score == null) {
            return (
              <text key={p.index} x={x + w / 2} y={y(0) - 4} textAnchor="middle" fontSize={11} fill="var(--ink-tertiary)">
                ×
              </text>
            );
          }
          const over = p.score > 1;
          return (
            <g key={p.index}>
              <title>{`Probe ${p.index + 1} (${p.why}): ${p.score.toFixed(2)}× the tolerance`}</title>
              <rect
                x={x}
                y={y(p.score)}
                width={w}
                height={Math.max(1, y(0) - y(p.score))}
                rx={2}
                fill={over ? "var(--danger)" : "var(--ink-tertiary)"}
              />
            </g>
          );
        })}
        <text x={pad.l} y={height - 6} fontSize={11} fill="var(--ink-subtle)">
          probe 1
        </text>
        <text x={width - pad.r} y={height - 6} textAnchor="end" fontSize={11} fill="var(--ink-subtle)">
          probe {probes.length}
        </text>
      </svg>
      <figcaption className="muted" style={{ fontSize: 12 }}>
        Worst error of each FEM probe divided by its tolerance. Above the dashed line is a counterexample; × marks a probe whose
        reference solve failed or gave no error that could be compared.
      </figcaption>
    </figure>
  );
}
