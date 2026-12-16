import { formatNumber } from "../lib/run";

/** Dash patterns so series differ by line style as well as colour (colour-blind and greyscale safe). */
export const DASHES: (string | undefined)[] = [undefined, "6 4", "2 3", "10 3 2 3"];

export function dashFor(index: number, dashed?: boolean): string | undefined {
  if (dashed === true) return DASHES[index % DASHES.length] ?? "6 4";
  if (dashed === false) return undefined;
  return DASHES[index % DASHES.length];
}

/** Legend swatch drawn with the same stroke and dash as the series. */
export function Swatch({ color, dash }: { color: string; dash?: string }) {
  return (
    <svg width="22" height="8" aria-hidden style={{ flex: "none" }}>
      <line x1="1" x2="21" y1="4" y2="4" stroke={color} strokeWidth="2" strokeDasharray={dash} />
    </svg>
  );
}

// Long series are thinned for the table; the chart itself still draws every point.
const MAX_ROWS = 200;

/** The numbers behind a chart, as a table for screen readers and for copying values. */
export function ChartData({
  columns,
  rows,
  caption,
}: {
  columns: string[];
  rows: (number | string)[][];
  caption: string;
}) {
  if (rows.length === 0) return null;
  const step = Math.max(1, Math.ceil(rows.length / MAX_ROWS));
  const shown = step === 1 ? rows : rows.filter((_, i) => i % step === 0 || i === rows.length - 1);
  return (
    <details className="chart-data">
      <summary>Show data</summary>
      <div className="chart-data-scroll">
        <table className="table">
          <caption className="muted">
            {caption}
            {step > 1 ? ` (every ${step}th of ${rows.length} points)` : ""}
          </caption>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c} scope="col">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i}>
                {r.map((v, k) => (
                  <td key={k} className="mono">
                    {typeof v === "number" ? formatNumber(v) : v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
