import type { FormPatch } from "./robotSelection";
import { hasSchema, toCsv } from "./robotics";
import { formatNumber } from "./run";

/** What can stop the robot, by the name the report gives it. */
export type LimitName = "joint_speed" | "joint_torque" | "motor_heat" | "part" | "grasp" | "balance" | "reach";

export const LIMIT_LABELS: Record<LimitName, string> = {
  joint_speed: "Joint speed",
  joint_torque: "Joint torque",
  motor_heat: "Motor heat",
  part: "Your part",
  grasp: "Grip",
  balance: "Balance",
  reach: "Reach of the legs",
};

export interface Stop {
  what: LimitName;
  by: string;
  text: string;
}

/** The share of each limit that is used; null: beyond counting. */
export type Shares = Partial<Record<LimitName, { share: number | null; by: string }>>;

/** One payload of a move: the shortest time it takes, and what stops anything faster. */
export interface MoveEdge {
  payload_kg: number;
  /** null: not even the slowest move that was looked at. */
  move_time_s: number | null;
  tool_speed_mm_s: number | null;
  stopped_by: Stop | null;
  uses: Shares;
  /** How fast each limit alone would let it go; not reached: faster than was looked at. */
  each: { what: LimitName; by: string; reached: boolean; move_time_s: number | null; tool_speed_mm_s: number | null }[];
}

/** One payload of a walk: the fastest walk that was simulated within every limit. */
export interface WalkEdge {
  payload_kg: number;
  step_length_mm: number | null;
  speed_mm_s: number | null;
  stopped_by: Stop | null;
  stopped_at_mm_s: number | null;
  uses: Shares;
}

interface Common {
  schema: "formamech.working-limits-v1";
  robot: string;
  robot_file?: string;
  payload_link: string;
  payload_offset_mm: number[];
  heaviest: { payload_kg: number | null; stopped_by: Stop | null; asked_kg?: number | null };
  checked: { what: LimitName; with: string }[];
  not_checked: { what: LimitName; why: string; capability: string | null }[];
  warnings: string[];
  look_at?: { capability: string; arguments: Record<string, unknown> };
  claim_level: string;
  scope: string;
  receipt_sha256: string;
}

export interface MoveLimits extends Common {
  task: "move";
  joint_names: string[];
  from_joint_positions: number[];
  to_joint_positions: number[];
  limits: MoveEdge[];
  trials: {
    payload_kg: number;
    move_time_s: number;
    peak_torque_share: number;
    busiest_joint: string;
    tool_off_mm: number;
    part_stress_share?: number;
    holds: boolean;
  }[];
  as_in_the_last_run: boolean;
}

export interface WalkLimits extends Common {
  task: "walk";
  gait: { steps: number; single_support_s: number; double_support_s: number; step_length_mm: number[] };
  limits: WalkEdge[];
  /** The fastest with each payload got there on MuJoCo's softer floor too. */
  walked_in_mujoco: boolean;
  walks: { payload_kg: number; step_length_mm: number; speed_mm_s: number; holds: boolean; stopped_by: Stop | null; uses: Shares }[];
}

/** robotics.working_limits: how heavy and how fast a robot can work, and what stops it. */
export type WorkingLimits = MoveLimits | WalkLimits;

export const isWorkingLimits = (r: unknown): r is WorkingLimits => hasSchema(r, "formamech.working-limits-v1");

/** Below this top speed a move turns the tool on the spot, and moves a minute say more than its speed. */
const TURNS_ON_THE_SPOT = 1;

export interface Pace {
  axis: string;
  /** Of a move that takes this long, with this top speed of the tool. */
  of: (e: { move_time_s: number | null; tool_speed_mm_s: number | null }) => number | null;
}

export function paceOf(r: MoveLimits): Pace {
  const fastest = Math.max(0, ...r.limits.map((e) => e.tool_speed_mm_s ?? 0));
  if (fastest > TURNS_ON_THE_SPOT) return { axis: "Top speed of the payload (mm/s)", of: (e) => e.tool_speed_mm_s };
  return { axis: "Moves a minute", of: (e) => (e.move_time_s ? 60 / e.move_time_s : null) };
}

/** The curve of one limit alone: the payloads at which it was reached within the speeds looked at. */
export function curveOf(r: MoveLimits, what: LimitName, pace: Pace): { x: number[]; y: number[] } {
  const x: number[] = [];
  const y: number[] = [];
  for (const row of r.limits) {
    const one = row.each.find((e) => e.what === what);
    const at = one ? pace.of(one) : null;
    if (one?.reached && at !== null) {
      x.push(row.payload_kg);
      y.push(at);
    }
  }
  return { x, y };
}

export const speedOf = (r: WorkingLimits, k: number): number | null =>
  r.task === "walk" ? (r.limits[k]?.speed_mm_s ?? null) : (r.limits[k]?.move_time_s ?? null);

/** The fastest with one payload, in words. */
export function edgeInWords(r: WorkingLimits, k: number): string {
  const at = speedOf(r, k);
  if (at === null) return "not at all";
  return r.task === "walk" ? `${formatNumber(at)} mm/s` : `${formatNumber(at)} s a move`;
}

/** The limits a row uses most of, after the one that stops it: "Joint torque 80%, Your part 45%". */
export function restInWords(uses: Shares, stop: Stop | null): string {
  return (Object.entries(uses) as [LimitName, { share: number | null }][])
    .filter(([name, u]) => name !== stop?.what && name !== "balance" && u.share !== null)
    .sort(([, a], [, b]) => (b.share ?? 0) - (a.share ?? 0))
    .map(([name, u]) => `${LIMIT_LABELS[name]} ${Math.round(100 * (u.share ?? 0))}%`)
    .join(", ");
}

/** Puts the arguments of the run at the edge into the form of the move or the walk. */
export function lookAtEdge(r: WorkingLimits, last: FormPatch | null): FormPatch {
  const args = r.look_at?.arguments ?? {};
  return {
    version: (last?.version ?? 0) + 1,
    apply: (form) => {
      const kept = { ...form };
      // Of the run before: what it carried, and what stood in its way.
      for (const k of ["payload", "push", "floor_z_mm", "keep_out_center_mm", "keep_out_radius_mm", "steps"]) delete kept[k];
      return { ...kept, ...args };
    },
  };
}

/** Every payload, one row each, for a spreadsheet. */
export function limitsCsv(r: WorkingLimits): string {
  const names = [...new Set(r.limits.flatMap((e) => Object.keys(e.uses)))] as LimitName[];
  const shares = names
    .filter((n) => n !== "balance")
    .map((n) => ({ header: `${n}_share`, values: r.limits.map((e) => e.uses[n]?.share ?? null) }));
  const own =
    r.task === "walk"
      ? [
          { header: "step_length_mm", values: r.limits.map((e) => e.step_length_mm) },
          { header: "speed_mm_s", values: r.limits.map((e) => e.speed_mm_s) },
        ]
      : [
          { header: "move_time_s", values: r.limits.map((e) => e.move_time_s) },
          { header: "tool_speed_mm_s", values: r.limits.map((e) => e.tool_speed_mm_s) },
        ];
  return toCsv([{ header: "payload_kg", values: r.limits.map((e) => e.payload_kg) }, ...own, ...shares]);
}
