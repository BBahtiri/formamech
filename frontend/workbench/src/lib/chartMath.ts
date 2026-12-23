/** Pure helpers for the log-log reuse chart (no DOM, unit tested). */

export interface Scale {
  (v: number): number;
  domain: [number, number];
}

/** Maps a value on a log axis to a pixel range. Non-positive values clamp to the floor. */
export function logScale(domain: [number, number], range: [number, number]): Scale {
  const lo = Math.log10(Math.max(domain[0], 1e-12));
  const hi = Math.log10(Math.max(domain[1], domain[0] * 1.0001));
  const fn = ((v: number) => {
    const x = Math.log10(Math.max(v, 10 ** lo));
    return range[0] + ((x - lo) / (hi - lo || 1)) * (range[1] - range[0]);
  }) as Scale;
  fn.domain = domain;
  return fn;
}

const TIME_TICKS = [
  0.001, 0.01, 0.1, 1, 10, 60, 600, 3600, 36000, 86400, 864000, 8640000, 86400000,
];

/** Ticks at round durations (1 s, 10 s, 1 min, 10 min, 1 h, ...) inside the domain. */
export function timeTicks(min: number, max: number): number[] {
  return TIME_TICKS.filter((t) => t >= min * (1 - 1e-9) && t <= max * (1 + 1e-9));
}

/** One tick per decade inside the domain. */
export function decadeTicks(min: number, max: number): number[] {
  if (!(min > 0) || !(max > min)) return [];
  const out: number[] = [];
  for (let e = Math.ceil(Math.log10(min) - 1e-9); 10 ** e <= max * (1 + 1e-9); e++) out.push(10 ** e);
  return out;
}

/** A line through the points. It breaks where a value is `null`, and a point between two breaks is a dot. */
export function linePath(xs: number[], ys: (number | null)[], sx: Scale, sy: Scale): string {
  const out: string[] = [];
  xs.forEach((x, i) => {
    const y = ys[i];
    if (y === null) return;
    const starts = i === 0 || ys[i - 1] === null;
    out.push(`${starts ? "M" : "L"}${sx(x).toFixed(1)},${sy(y ?? 0).toFixed(1)}`);
    if (starts && ys[i + 1] === null) out.push("h0");
  });
  return out.join(" ");
}

/** "1 s", "2 min", "3 h", "4 d" for axis ticks and labels. */
export function durationLabel(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 120) return `${Number(seconds.toPrecision(3))} s`;
  if (seconds < 7200) return `${Number((seconds / 60).toPrecision(3))} min`;
  if (seconds < 172800) return `${Number((seconds / 3600).toPrecision(3))} h`;
  return `${Number((seconds / 86400).toPrecision(3))} d`;
}

export function countLabel(n: number): string {
  if (n >= 1e6) return `${n / 1e6}M`;
  if (n >= 1e3) return `${n / 1e3}k`;
  return String(n);
}

/** Index ranges of consecutive equal winners, to shade the winning option. */
export function winnerRuns(winners: string[]): { option: string; from: number; to: number }[] {
  const runs: { option: string; from: number; to: number }[] = [];
  winners.forEach((w, i) => {
    const last = runs[runs.length - 1];
    if (last && last.option === w) last.to = i;
    else runs.push({ option: w, from: i, to: i });
  });
  return runs;
}

export const OPTION_LABEL: Record<string, string> = {
  fem_only: "Solve with FEM",
  retrain: "Retrain surrogate",
  test_time_lora: "LoRA adapt",
};

/** Linear map from a data domain to a pixel range. */
export function linearScale(domain: [number, number], range: [number, number]): Scale {
  const span = domain[1] - domain[0] || 1;
  const fn = ((v: number) => range[0] + ((v - domain[0]) / span) * (range[1] - range[0])) as Scale;
  fn.domain = domain;
  return fn;
}

/** Round tick values (1, 2, 5 times a power of ten) covering [min, max]. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min];
  const raw = (max - min) / Math.max(count, 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) {
    out.push(Number(v.toPrecision(12)));
  }
  return out;
}

/** Min and max without spreading into Math.min/Math.max, which overflows on long series. */
export function extent(values: Iterable<number>): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}
