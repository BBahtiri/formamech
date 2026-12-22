/** Results of the motor heat capabilities: the heat of a repeated run, a simulated warm-up and the fit. */
import type { Tone } from "../kit";
import type { DriveVerdict, FittedValue, Preview } from "./jointDrives";
import { formatNumber } from "./run";

export type HeatVerdict = "PASS" | "FAIL" | "REFUSED";
export type MotorSource = "example" | "datasheet" | "fitted" | "fitted_simulated";

/** Where a simulation kept its joint torques, for the motor heat check. */
export interface JointRun {
  file: string;
  sha256: string;
  samples: number;
  next_step: string;
}

export interface RepeatedRun {
  file: string;
  source: string | null;
  simulated: boolean;
  duration_s: number;
  from_s: number;
  to_s: number;
  part: string;
  playback: "repeat" | "there_and_back";
  friction_in_torque: string;
}

export interface HeatRow {
  joint: string;
  torque_unit: string;
  rms_torque: number;
  friction_source: string;
  motor_source: MotorSource | null;
  judged: boolean;
  // Present once the joint is judged.
  state?: "within" | "over" | "too_close";
  limit_c?: number;
  max_winding_c?: number;
  start_winding_c?: number;
  peak_winding_c?: number | null;
  peak_winding_band_c?: (number | null)[] | null;
  steady_winding_c?: number | null;
  time_to_limit_s?: number | null;
  time_to_limit_band_s?: (number | null)[] | null;
  continuous_torque?: number;
  thermal_load?: number | null;
  copper_w?: number;
  friction_w?: number;
}

export interface MotorHeat {
  schema: "formamech.motor-heat-v1";
  verdict: HeatVerdict;
  reasons: string[];
  warnings: string[];
  joint_names: string[];
  asked: { duration_s: number | null; ambient_c: number; margin_k: number; rest_s: number; rest_holds_pose: boolean };
  cycle: { run_s: number; cycle_s: number; playback: string };
  joints: HeatRow[];
  hottest_joint?: string;
  first_over: { joint: string; time_s: number; cycles: number } | null;
  rest_needed: { rest_s: number | null; holds_pose: boolean; note: string } | null;
  series: {
    time_s: number[];
    joints: string[];
    winding_c: number[][];
    housing_c: number[][];
    limit_c: number[];
    what: string;
  } | null;
  run: RepeatedRun;
  robot_file: string;
  joints_not_in_run: string[];
  motors_file: string | null;
  drives_file: string | null;
  scope: string;
  receipt_sha256: string;
}

export interface MotorRow {
  joint: string;
  source: MotorSource;
  copper_loss_w_per_nm2: number;
  winding_j_per_k: number | null;
  winding_housing_k_per_w: number | null;
  housing_j_per_k: number | null;
  housing_ambient_k_per_w: number | null;
  max_winding_c: number;
}

export interface WarmUpLog {
  schema: "formamech.simulated-warm-up-log-v1";
  robot_file: string;
  run: RepeatedRun;
  joint_names: string[];
  log_file: string;
  motors_file: string;
  motors: MotorRow[];
  plan: { work_s: number; cool_s: number; block_s: number; pause_s: number; sample_rate_hz: number; noise_k: number; measured: string[] };
  ambient_c: number;
  duration_s: number;
  samples: number;
  hottest_winding_c: number[];
  winding_preview: Preview;
  warnings: string[];
  epistemic_scope: string;
  receipt_sha256: string;
}

export const THERMAL_VALUES = [
  ["winding_j_per_k", "Winding heat capacity"],
  ["winding_housing_k_per_w", "Winding to housing"],
  ["housing_j_per_k", "Housing heat capacity"],
  ["housing_ambient_k_per_w", "Housing to air"],
] as const;
export type ThermalName = (typeof THERMAL_VALUES)[number][0];

export interface ThermalFitRow {
  joint: string;
  verdict: DriveVerdict;
  reasons: string[];
  measured: string[];
  log?: { rise_k: number; hottest_c: number; rms_torque: number; mean_copper_w: number; mean_friction_w: number };
  estimate?: Record<ThermalName, FittedValue & { fitted: boolean }>;
  fit_rms_k?: number;
  heldout_rms_k?: number;
  hottest_winding_c?: number;
  preview?: {
    time_s: number[];
    winding_measured_c: number[] | null;
    housing_measured_c: number[] | null;
    winding_model_c: number[];
    housing_model_c: number[];
  };
  validation?: { rms_k: number | null; max_error_k?: number; samples?: number; note: string } | null;
}

export interface MotorThermalFit {
  schema: "formamech.motor-thermal-fit-v1";
  report: {
    verdict: DriveVerdict;
    joints: ThermalFitRow[];
    identified_joints: string[];
    epistemic_scope: string;
    observation: { samples: number; sample_rate_hz: number; duration_s: number };
  };
  report_file: string;
  motors_file: string | null;
  saved_joints: string[];
  simulated_log: boolean;
  note: string;
  known_answer: {
    motors_file: string;
    joints: { joint: string; values: { name: string; true: number; fitted: number; relative_error: number }[] }[];
  } | null;
  warnings: string[];
  receipt_sha256: string;
}

const hasSchema = (r: unknown, schema: string): boolean =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === schema;

export const isMotorHeat = (r: unknown): r is MotorHeat => hasSchema(r, "formamech.motor-heat-v1");
export const isWarmUpLog = (r: unknown): r is WarmUpLog => hasSchema(r, "formamech.simulated-warm-up-log-v1");
export const isMotorThermalFit = (r: unknown): r is MotorThermalFit => hasSchema(r, "formamech.motor-thermal-fit-v1");

export const SOURCE_LABEL: Record<MotorSource, string> = {
  example: "made-up example",
  datasheet: "datasheet",
  fitted: "fitted to a log",
  fitted_simulated: "fitted to a simulated log",
};

export const HEAT_STATE: Record<"within" | "over" | "too_close" | "none", { label: string; tone: Tone }> = {
  within: { label: "stays below its limit", tone: "ok" },
  over: { label: "over its limit", tone: "refused" },
  too_close: { label: "too close to call", tone: "unverified" },
  none: { label: "not judged", tone: "neutral" },
};

/** 45 -> "45 s", 550 -> "9.2 min", 20000 -> "5.6 h". */
export function duration(s: number): string {
  if (s < 120) return `${formatNumber(Number(s.toPrecision(2)))} s`;
  if (s < 7200) return `${formatNumber(Number((s / 60).toPrecision(2)))} min`;
  return `${formatNumber(Number((s / 3600).toPrecision(2)))} h`;
}

/** The answer in a few words, with the badge tone that goes with it. */
export function heatVerdict(r: MotorHeat): { label: string; tone: Tone } {
  if (r.verdict === "FAIL") return { label: "a motor overheats", tone: "refused" };
  if (r.verdict === "REFUSED") return { label: "not judged", tone: "unverified" };
  return r.asked.duration_s === null
    ? { label: "can keep going", tone: "ok" }
    : { label: `lasts ${duration(r.asked.duration_s)}`, tone: "ok" };
}

/** A time axis in the unit a person would read it in. */
export function timeAxis(time_s: number[]): { x: number[]; label: string } {
  const end = time_s[time_s.length - 1] ?? 0;
  const [per, unit] = end > 5 * 3600 ? [3600, "h"] : end > 180 ? [60, "min"] : [1, "s"];
  return { x: time_s.map((v) => v / per), label: `Time (${unit})` };
}

/** Up to ``n`` joints, hottest against their own limit first: more lines than that cannot be told apart. */
export function hottestFirst(series: NonNullable<MotorHeat["series"]>, ambient: number, n: number): number[] {
  const load = (k: number) =>
    (Math.max(...(series.winding_c[k] ?? [ambient])) - ambient) / Math.max((series.limit_c[k] ?? 1) - ambient, 1e-9);
  return series.joints
    .map((_, k) => k)
    .sort((a, b) => load(b) - load(a))
    .slice(0, n);
}
