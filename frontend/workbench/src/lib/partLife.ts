import type { Tone } from "../kit";
import { type PartHealth, hasSchema, toCsv } from "./robotics";
import type { FormPatch } from "./robotSelection";
import { formatNumber } from "./run";

/** What differs between the walks, by the name the damage is compared with. */
export type WalkVariable = "payload_kg" | "step_length_m" | "single_support_s" | "push_n";

/** One walk of robotics.part_life: what it was given and what it did to the part. */
export interface LifeWalk {
  payload_kg: number;
  step_length_mm: number;
  single_support_s: number;
  push_n: number;
  push_direction_deg: number | null;
  push_force_n: number[] | null;
  push_start_s: number | null;
  steps: number;
  walked: boolean;
  end: string;
  peak_von_mises_mpa: number;
  utilisation: number;
  /** Its share of the damage of all walks; null when the walk does not count. */
  damage_share: number | null;
}

/** robotics.part_life: how many steps the part on a walking robot lasts, over walks that all differ. */
export interface PartLife {
  schema: "formamech.part-life-v1";
  robot: string;
  robot_file?: string;
  verdict: "PASS" | "FAIL" | "REFUSED";
  reasons: string[];
  warnings: string[];
  life: {
    /** null: a crack in the first cycle. At most_counted it is that long or longer. */
    steps_to_crack: number | null;
    likely_from: number | null;
    likely_to: number | null;
    likely_share: number;
    walking_hours: number | null;
    most_counted: number;
    service_steps: number;
    max_damage: number;
    damage: number | null;
    likely_damage: (number | null)[];
    node: number;
    xyz_mm: number[];
    plane_normal: number[];
  };
  one_walk: LifeWalk & { steps_to_crack: number | null; times_the_damage: number | null };
  wear: { what: WalkVariable; rank_correlation: number; clear: boolean }[];
  peak: { von_mises_mpa: number; utilisation: number; xyz_mm: number[]; stress_limit_mpa: number };
  walks: LifeWalk[];
  /** The number of the walk that did the most, counted from 1. */
  worst_walk: number;
  walks_asked: number;
  walks_counted: number;
  walks_that_got_there: number;
  walks_that_fell: number;
  steps_walked: number;
  seed: number;
  ranges: {
    payload_kg: number[];
    step_length_mm: number[];
    single_support_s: number[];
    push_n: number[];
    push_link: string;
    push_duration_s: number;
  };
  part: PartHealth["part"];
  fatigue_material: { source: string };
  evidence: {
    stress_jump_rel: number;
    stress_jump_tolerance: number;
    /** Largest change of a walk's peak stress on a softer mount with less damping, as a share. */
    softer_mount_changes: number;
    softer_mount_tolerance: number;
  };
  provenance: { mounted_on?: string };
  payload_link: string;
  look_at_worst: { capability: string; arguments: Record<string, unknown> };
  claim_level: string;
  scope: string;
  receipt_sha256: string;
}

export const isPartLife = (r: unknown): r is PartLife => hasSchema(r, "formamech.part-life-v1");

export const WALK_VARIABLES: Record<WalkVariable, { label: string; axis: string; of: (w: LifeWalk) => number }> = {
  payload_kg: { label: "Payload", axis: "Payload (kg)", of: (w) => w.payload_kg },
  step_length_m: { label: "Step length", axis: "Step length (mm)", of: (w) => w.step_length_mm },
  single_support_s: { label: "Time on one foot", axis: "Time on one foot per step (s)", of: (w) => w.single_support_s },
  push_n: { label: "Push", axis: "Push (N)", of: (w) => w.push_n },
};

export function lifeVerdict(r: PartLife): { label: string; tone: Tone } {
  if (r.verdict === "FAIL") return { label: "does not last", tone: "refused" };
  if (r.verdict === "REFUSED") return { label: "not judged", tone: "unverified" };
  return { label: "lasts its service life", tone: "ok" };
}

/** Steps until a crack, in words: the count stops at the most the check counts. */
export function stepsInWords(steps: number | null, most: number): string {
  if (steps === null) return "less than one step";
  return steps >= most ? `over ${formatNumber(most)} steps` : `${formatNumber(steps)} steps`;
}

/** The likely range of the life, for other walks like these. */
export function likelyRange(r: PartLife): string {
  const { likely_from: from, likely_to: to, most_counted: most, likely_share: share } = r.life;
  const pct = `${Math.round(share * 100)}% range`;
  if (from !== null && from >= most) return `the ${pct} for other walks like these is beyond that too`;
  return `${pct} for other walks like these: ${stepsInWords(from, most)} to ${stepsInWords(to, most)}`;
}

/** What one walk repeated would have said against the walks that differ. */
export function againstOneWalk(r: PartLife): string {
  const { times_the_damage: times, steps_to_crack: alone } = r.one_walk;
  const what = "the middle of every range, without a push";
  const { steps_to_crack: varied, most_counted: most } = r.life;
  if (times === null) return what;
  if (alone !== null && varied !== null && Math.min(alone, varied) >= most) return `${what}; both last longer than is counted`;
  const more = times >= 1;
  return `${what}; a step of the varied walks does ${formatNumber(more ? times : 1 / times)} times ${more ? "the" : "less"} damage`;
}

/** Puts the walk that did the most into the form of the walk, with nothing left of the last payload or push. */
export function lookAtWorst(r: PartLife, last: FormPatch | null): FormPatch {
  const args = r.look_at_worst.arguments;
  return {
    version: (last?.version ?? 0) + 1,
    apply: (form) => {
      const kept = { ...form };
      delete kept["payload"];
      delete kept["push"];
      return { ...kept, ...args };
    },
  };
}

/** Every walk, one row each, for a spreadsheet. */
export function walksCsv(r: PartLife): string {
  const column = (header: string, of: (w: LifeWalk) => number | null) => ({ header, values: r.walks.map(of) });
  return toCsv([
    { header: "walk", values: r.walks.map((_, i) => i + 1) },
    column("payload_kg", (w) => w.payload_kg),
    column("step_length_mm", (w) => w.step_length_mm),
    column("single_support_s", (w) => w.single_support_s),
    column("push_n", (w) => w.push_n),
    column("push_direction_deg", (w) => w.push_direction_deg),
    column("push_start_s", (w) => w.push_start_s),
    column("steps", (w) => w.steps),
    column("got_there", (w) => (w.walked ? 1 : 0)),
    column("peak_von_mises_mpa", (w) => w.peak_von_mises_mpa),
    column("damage_share", (w) => w.damage_share),
  ]);
}

/** The walks that did the most to the part, hardest first, with their numbers from 1. */
export function hardestWalks(r: PartLife, count = 5): { number: number; walk: LifeWalk }[] {
  return r.walks
    .map((walk, i) => ({ number: i + 1, walk }))
    .sort((a, b) => (b.walk.damage_share ?? -1) - (a.walk.damage_share ?? -1) || b.walk.utilisation - a.walk.utilisation)
    .slice(0, count);
}
