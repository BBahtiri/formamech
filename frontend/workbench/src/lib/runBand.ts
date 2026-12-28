import type { FormPatch } from "./robotSelection";
import { hasSchema, toCsv } from "./robotics";

/** What is not known of the real robot. */
export type Unknown = "friction" | "rotor_inertia" | "masses" | "payload" | "servo";

export const UNKNOWN_LABELS: Record<Unknown, string> = {
  friction: "Joint friction",
  rotor_inertia: "Rotor inertia",
  masses: "Masses of the links",
  payload: "Payload",
  servo: "The robot's position control",
};

export type RunLimit = "joint_torque" | "joint_speed" | "part";

export const RUN_LIMIT_LABELS: Record<RunLimit, string> = {
  joint_torque: "Joint torque",
  joint_speed: "Joint speed",
  part: "Stress in your part",
};

/** How much of a limit the robots use, and how many go over it. */
export interface LimitCount {
  robots: number;
  over: number;
  /** The most the share of robots over the limit can be, with 95% confidence. */
  over_at_most: number;
  expected: number;
  most: number;
  by: string;
}

/** A cause that a log which does not fit is put down to, and what to do about it. */
export interface LogCause {
  what: Unknown;
  joint: string | null;
  text: string;
  do: string;
  capability: string | null;
}

export interface LogAgainstBand {
  file: string;
  simulated: boolean;
  samples: number;
  fits: boolean;
  outside_share: number;
  most_use: number;
  joints: { joint: string; outside_share: number; first_outside_s: number | null; most_use: number; noise_nm: number }[];
  explained_by: LogCause[];
  /** What is still outside when the causes are taken into account; null: none was needed or found. */
  outside_share_left: number | null;
  motion: { follows_the_plan: boolean; starts_at_s: number | null; most_off_mm: number | null };
  series: { time_s: number[]; joints: { joint: string; torque: number[]; low: number[]; high: number[] }[] };
}

/** robotics.run_band: how far the real robot may be off a planned run, and whether its log fits. */
export interface RunBand {
  schema: "formamech.run-band-v1";
  robot: string;
  robot_file: string;
  level: number;
  robots: number;
  duration_s: number;
  run_file: string;
  payload: { link: string; expected_kg: number; range_kg: [number, number] };
  tool: {
    most_off_mm: number;
    expected_off_mm: number;
    most_off_in_time_mm: number;
    apart_mm: number;
    at_the_end_mm: number;
  };
  limits: Partial<Record<RunLimit, LimitCount>>;
  makes_it_wide: { what: Unknown; apart_if_known_mm: number; narrower_share: number; do: string; capability: string | null }[];
  unknowns: { what: Unknown; how: string; fitted: boolean }[];
  series: {
    time_s: number[];
    tool_off_mm: { model: number[]; most: number[] };
    joints: {
      joint: string;
      unit: string;
      torque_unit: string;
      off: { low: number[]; high: number[] };
      torque: { model: number[]; low: number[]; high: number[] };
    }[];
  };
  log: LogAgainstBand | null;
  warnings: string[];
  not_checked: { what: string; why: string; capability: string | null }[];
  claim_level: string;
  scope: string;
  receipt_sha256: string;
}

export const isRunBand = (r: unknown): r is RunBand => hasSchema(r, "formamech.run-band-v1");

/** "9 of 10", "19 of 20", "99 of 100": a share as people say it. */
export function casesOf(level: number): string {
  for (const n of [10, 20, 100]) {
    const k = level * n;
    if (Math.abs(k - Math.round(k)) < 1e-9) return `${Math.round(k)} of ${n}`;
  }
  return `${Number((100 * level).toPrecision(3))} of 100`;
}

/** The joint to show first: the one that leaves the band the most, else the one with the highest torque. */
export function firstJoint(r: RunBand): string {
  const worst = r.log?.joints.reduce((a, b) => (b.most_use > a.most_use ? b : a));
  return worst?.joint ?? r.limits.joint_torque?.by ?? r.series.joints[0]?.joint ?? "";
}

/** Counts a log of the real robot in the life of the part that is mounted on it. */
export function countLog(r: RunBand, last: FormPatch | null): FormPatch {
  return {
    version: (last?.version ?? 0) + 1,
    apply: (form) => {
      const kept = { ...form };
      for (const key of ["entry", "times", "imu_link"]) delete kept[key];
      return { ...kept, robot: r.robot_file, action: "add", log_path: r.log?.file, base_is_fixed: true };
    },
  };
}

/** The band over the run, for a spreadsheet. */
export function bandCsv(r: RunBand): string {
  const { time_s, tool_off_mm, joints } = r.series;
  return toCsv([
    { header: "t_s", values: time_s },
    { header: "tool_off_model_mm", values: tool_off_mm.model },
    { header: "tool_off_most_mm", values: tool_off_mm.most },
    ...joints.flatMap((j) => {
      const unit = j.torque_unit.replace(" ", "_");
      return [
        { header: `${j.joint}_torque_model_${unit}`, values: j.torque.model },
        { header: `${j.joint}_torque_low_${unit}`, values: j.torque.low },
        { header: `${j.joint}_torque_high_${unit}`, values: j.torque.high },
        { header: `${j.joint}_off_low_${j.unit}`, values: j.off.low },
        { header: `${j.joint}_off_high_${j.unit}`, values: j.off.high },
      ];
    }),
  ]);
}
