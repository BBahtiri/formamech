/** Results of the joint-drive capabilities: the excitation plan, a simulated log and the fit. */

export type DriveVerdict = "IDENTIFIED" | "AMBIGUOUS" | "REFUSED";

export interface FittedValue {
  value: number;
  std: number | null;
  interval_90: number[] | null;
  unit: string;
}

export interface ExcitationJoint {
  joint: string;
  unit: string;
  centre: number;
  amplitude: number;
  peak_speed: number;
  speed_limit: number | null;
  frequencies_hz: number[];
  gravity_torque_range: number[];
  torque_unit: string;
  gravity_crosses_zero: boolean;
  unloaded: boolean;
}

export interface Preview {
  time_s: number[];
  values: number[][];
}

export interface JointExcitation {
  schema: "formamech.joint-excitation-v1";
  robot_file: string;
  joint_names: string[];
  settings: { period_s: number; periods: number; sample_rate_hz: number; unload_joints: string[] };
  duration_s: number;
  samples: number;
  excitation_file: string;
  settings_file: string;
  joints: ExcitationJoint[];
  preview: Preview;
  how_to_record: string;
  receipt_sha256: string;
}

export interface DriveRow {
  joint: string;
  rotor_inertia_kgm2: number;
  coulomb_nm: number;
  static_nm: number;
  viscous_nms: number;
  stribeck_rad_s: number;
  torque_unit: string;
  compliance: {
    kind: string;
    stiffness_nm_per_rad: number[];
    knee_torques_nm: number[];
    damping_nms: number;
    backlash_rad: number;
    hysteresis_nm: number;
  } | null;
}

export interface SimulatedJointLog {
  schema: "formamech.simulated-joint-log-v1";
  robot_file: string;
  joint_names: string[];
  log_file: string;
  drives_file: string;
  drives_source: "example" | "file";
  drives: DriveRow[];
  noise: { encoder_rad: number; motor_encoder_rad: number; torque_nm: number; seed: number };
  duration_s: number;
  samples: number;
  tracking: { joint: string; unit: string; max_error: number }[];
  torque_preview: Preview;
  wall_time_s: number;
  epistemic_scope: string;
  receipt_sha256: string;
}

export interface CompliancePart {
  selected: string;
  estimate: {
    model: string;
    stiffness_nm_per_rad: FittedValue[];
    knee_torques_nm?: number[];
    damping_nms: FittedValue;
    backlash_rad: number;
    hysteresis_nm?: FittedValue;
  };
  fit_rms_nm: number;
  heldout_rms_nm: number;
  torque_range_nm: number[];
}

export interface JointFitRow {
  joint: string;
  verdict: DriveVerdict;
  reasons: string[];
  warnings?: string[];
  excitation: { max_speed_rad_s: number; reversals: number };
  friction?: {
    selected: string;
    estimate: {
      rotor_inertia_kgm2: FittedValue;
      viscous_nms: FittedValue;
      coulomb_nm: FittedValue;
      static_nm: FittedValue;
      stribeck_rad_s: number | null;
    };
    fit_rms_nm: number;
    heldout_rms_nm: number;
  };
  compliance?: CompliancePart | null;
  validation?: { rms_nm: number; torque_rms_nm: number; transmission_rms_nm: number | null };
}

export interface KnownAnswer {
  drives_file: string;
  joints: { joint: string; values: { name: string; true: number; fitted: number; relative_error: number | null }[] }[];
}

export interface JointDrivesFit {
  schema: "formamech.joint-drives-fit-v1";
  report: {
    verdict: DriveVerdict;
    reasons: string[];
    joints: JointFitRow[];
    identified_joints: string[];
    epistemic_scope: string;
    observation: { samples: number; sample_rate_hz: number; duration_s: number; motor_encoders: string[] };
    receipt_sha256: string;
  };
  report_file: string;
  robot_file: string;
  drives_file: string | null;
  applied: { joints: string[]; previous_model_sha256: string; model_sha256: string; what: string } | null;
  known_answer: KnownAnswer | null;
  receipt_sha256: string;
}

const hasSchema = (r: unknown, schema: string): boolean =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === schema;

export const isJointExcitation = (r: unknown): r is JointExcitation => hasSchema(r, "formamech.joint-excitation-v1");
export const isSimulatedJointLog = (r: unknown): r is SimulatedJointLog =>
  hasSchema(r, "formamech.simulated-joint-log-v1");
export const isJointDrivesFit = (r: unknown): r is JointDrivesFit => hasSchema(r, "formamech.joint-drives-fit-v1");

/** Series colours for up to six joints; the sixth is told apart by its dash. */
export const JOINT_COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "var(--ink-muted)",
];

export const VERDICT: Record<DriveVerdict, { label: string; tone: "heldout" | "fallback" | "refused" }> = {
  IDENTIFIED: { label: "identified", tone: "heldout" },
  AMBIGUOUS: { label: "ambiguous", tone: "fallback" },
  REFUSED: { label: "refused", tone: "refused" },
};
