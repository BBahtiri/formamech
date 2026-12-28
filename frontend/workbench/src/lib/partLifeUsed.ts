import type { Tone } from "../kit";
import { hasSchema } from "./robotics";
import type { FormPatch } from "./robotSelection";
import { formatNumber } from "./run";

/** What to do about the part, as robotics.part_life_used says it. */
export type LifeState = "fine" | "unsure" | "plan" | "replace" | "inspect";

/** One counted joint log. */
export interface CountedLog {
  log: { file: string; sha256: string; source: "simulated" | "measured"; run: string | null };
  /** How often the robot did this run. */
  times: number;
  payload: { mass_kg: number; offset_mm: number[] } | null;
  how: { place: { robot: string; link: string }; stepped: boolean; held_joints: Record<string, number>; imu_link?: string };
  duration_s: number;
  /** Miner damage of one such run, and what the reading of the log leaves open. */
  damage: number;
  damage_range: number[];
  range_from: { what: string; times: number }[];
  peak_mpa: number;
  xyz_mm: number[];
  reading: {
    sample_rate_hz: number;
    enough_hz: number;
    imu: "none" | "base" | "part";
    longest_window_s: number;
    noisy: string[];
    not_logged: string[];
  };
}

/** robotics.part_life_used: how much of its life the part on the robot has used, and what is left. */
export interface PartLifeUsed {
  schema: "formamech.part-life-used-v1";
  action: "add" | "show" | "forget" | "new_part";
  robot_file: string;
  part: { workspace_dir: string; mesh_sha256: string; mounted_on: string; robot: string };
  judged_by: { material: { name: string }; allowable_von_mises_mpa: number; fatigue_material: { source: string } };
  spread: { eight_of_ten_within: number[]; basis: string };
  life: {
    state: LifeState;
    /** 1 is a crack. */
    used: number;
    used_range: number[];
    hours: number;
    hours_left: number;
    hours_left_range: number[];
    /** The most hours that are told; at this the part lasts that long or longer. */
    most_hours: number;
    peak_mpa: number;
    allowable_mpa: number;
    /** Each log's share of the life used. */
    shares: number[];
  };
  entries: CountedLog[];
  /** The number of the log that was added, counted from 1. */
  counted_entry: number | null;
  earlier_parts: { mesh_sha256: string; runs: number; hours: number; used: number; used_range: number[]; record_sha256: string }[];
  warnings: string[];
  narrower: { what: string; times: number; do: string }[];
  record_file: string;
  record_sha256: string;
  passport_file: string | null;
  claim_level: string;
  scope: string;
  receipt_sha256: string;
}

export const PART_LIFE_USED = "robotics.part_life_used";
export const isPartLifeUsed = (r: unknown): r is PartLifeUsed => hasSchema(r, "formamech.part-life-used-v1");

export const LIFE_STATES: Record<LifeState, { label: string; tone: Tone; todo: string }> = {
  fine: { label: "fine", tone: "ok", todo: "Go on. Add the logs of the next runs as the robot works." },
  unsure: {
    label: "the logs do not tell",
    tone: "unverified",
    todo: "The part may be fine, but these logs leave too much open to say so. A better log settles it, a new part does not.",
  },
  plan: { label: "plan to replace it", tone: "fallback", todo: "Replace the part at the next service." },
  replace: { label: "replace it", tone: "refused", todo: "Replace the part before the robot works on. One in ten parts like it would have a crack by now." },
  inspect: {
    label: "inspect it",
    tone: "refused",
    todo: "A run took the part over its allowable stress, so it may be bent. Look at it before the robot works on, and replace it if it is.",
  },
};

/** What takes the range of the life apart, in words. */
export const RANGE_CAUSES: Record<string, string> = {
  slow_log: "Shocks between two samples of the log",
  noisy_log: "Noise in the log",
  softer_mount: "A mount that is softer than the model's",
  unknown_surface: "How rough the part's surface is",
  strength_scatter: "Parts that look alike and do not last alike",
};

/** Hours as people say them: years from two years of work around the clock. */
export function hoursInWords(hours: number, most: number): string {
  const count = (n: number) => Number(n.toPrecision(n >= 10 ? 2 : 1)).toLocaleString("en-US");
  const said = hours >= 17_520 ? `${count(hours / 8_760)} years` : `${hours >= 10 ? Math.round(hours).toLocaleString("en-US") : formatNumber(Number(hours.toPrecision(2)))} h`;
  return hours >= most ? `more than ${said}` : said;
}

/** A share of a life. The digits of a millionth of a percent would only look exact. */
export function shareInWords(share: number): string {
  if (share === 0) return "none";
  if (share < 0.001) return "under 0.1%";
  if (share >= 10) return "over 1,000%";
  return `${formatNumber(Number((100 * share).toPrecision(2)))}%`;
}

export function usedInWords(r: PartLifeUsed): string {
  const [low = 0, high = 0] = r.life.used_range;
  if (high < 0.001) return shareInWords(high);
  return `${shareInWords(r.life.used)} (${shareInWords(low)} to ${shareInWords(high)})`;
}

/** Puts a counted log back into the form, so it can be counted with another number of runs or another payload. */
export function countAgain(entry: CountedLog, last: FormPatch | null): FormPatch {
  return {
    version: (last?.version ?? 0) + 1,
    apply: (form) => {
      const kept = { ...form };
      for (const key of ["entry", "payload", "imu_link", "base_is_fixed"]) delete kept[key];
      return {
        ...kept,
        action: "add",
        log_path: entry.log.file,
        times: entry.times,
        ...(entry.payload ? { payload: entry.payload } : {}),
        ...(entry.how.imu_link ? { imu_link: entry.how.imu_link } : {}),
        ...(entry.reading.imu === "none" ? { base_is_fixed: true } : {}),
      };
    },
  };
}
