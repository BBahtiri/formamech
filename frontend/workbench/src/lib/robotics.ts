/** Shapes returned by control.filter_rollout_cbf, and the numbers the page reports from them. */

export interface ClosedLoop {
  scenario: string;
  dt_s: number;
  wall: number;
  limit: number;
  position: number[];
  velocity: number[];
  u_applied: number[];
  u_nominal: number[];
  modified: boolean[];
  rollout_margin: (number | null)[];
  violated: boolean;
  max_position: number;
}

export interface SafetyDecision {
  state: string;
  u_nominal: number[];
  u_safe: number[];
  min_barrier: number;
  modified: boolean;
  reason: string;
  receipt_sha256?: string;
  filter_time_ms?: number;
}

export interface SafetyResult {
  decision: SafetyDecision;
  closed_loop?: ClosedLoop;
  closed_loop_unfiltered?: ClosedLoop;
}

export const SCENARIOS = [
  {
    id: "block_wall",
    label: "Block against a wall",
    uncertain: "mass",
    hint: "A block is pushed toward a wall. Its mass is not known exactly.",
  },
  {
    id: "stick_slip_wall",
    label: "Stick-slip against a wall",
    uncertain: "friction coefficient",
    hint: "The same push, with friction that sticks and slips. The friction is not known exactly.",
  },
] as const;

export const timeAxis = (loop: Pick<ClosedLoop, "dt_s" | "position">): number[] =>
  loop.position.map((_, i) => i * loop.dt_s);

export interface LoopSummary {
  steps: number;
  /** Steps in which the filter replaced the nominal command. */
  modifiedSteps: number;
  /** How far the worst position went past the limit; 0 when it stayed inside. */
  exceededBy: number;
  /** Smallest worst-case margin the filter saw, when it computed one. */
  minMargin: number | null;
}

export function summarize(loop: ClosedLoop): LoopSummary {
  const margins = loop.rollout_margin.filter((m): m is number => typeof m === "number" && Number.isFinite(m));
  return {
    steps: loop.position.length,
    modifiedSteps: loop.modified.filter(Boolean).length,
    exceededBy: Math.max(0, loop.max_position - loop.limit),
    minMargin: margins.length ? Math.min(...margins) : null,
  };
}

/** A number from a text field; null when blank or not a finite number. */
export function parseNumber(text: string): number | null {
  if (text.trim() === "") return null;
  const n = Number(text);
  return Number.isFinite(n) ? n : null;
}
