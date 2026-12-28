/** Results of the part stiffness, the robot export and the ROS 2 safety package. */

import type { RobotGuard } from "./robotics";

export interface PartStiffness {
  schema: "formamech.interface-stiffness-6x6-v1";
  dof_labels: string[];
  reference_point_mm: number[];
  stiffness_6x6: number[][];
  elastic_center_mm: number[];
  stiffness_6x6_at_elastic_center: number[][];
  spring_model: {
    translation_axes: number[][];
    translation_stiffness_n_per_mm: number[];
    rotation_axes: number[][];
    rotation_stiffness_n_mm_per_rad: number[];
    relative_error: number;
    length_scale_mm: number;
  };
  symmetry_error_rel: number;
  material: { youngs_modulus_mpa: number; poisson_ratio: number };
  held_faces: Record<string, string[]>;
  interface_faces: string[];
  n_dofs: number;
  mesh_sha256: string;
  receipt_sha256: string;
  scope: string;
}

export interface FlexiblePart {
  schema: "formamech.reduced-flexible-body-v1";
  verdict: "REDUCED" | "ESCALATED";
  coordinates: string[];
  mount_origin_m: number[];
  tool_origin_m: number[];
  fixed_interface_frequencies_hz: number[];
  clamped_modes: { frequency_hz: number; full_frequency_hz: number; relative_error: number }[];
  cutoff_hz: number;
  tolerance: number;
  full_model_frequencies_hz: number[];
  lumped_frequencies_hz: number[];
  mass_kg: number;
  rigid_body_mass_error_rel: number;
  rigid_body_strain_rel: number;
  n_dofs: number;
  n_modes: number;
  size: number;
  mount_faces: string[];
  tool_faces: string[];
  material: { youngs_modulus_mpa: number; poisson_ratio: number; density_kg_m3: number };
  notes: string[];
  mesh_sha256: string;
  receipt_sha256: string;
  scope: string;
}

export interface RoundTrip {
  ok: boolean;
  reason?: string;
  samples?: number;
  mass_matrix_max_rel_diff?: number;
  gravity_torque_max_rel_diff?: number;
  mass_properties_max_rel_diff?: number;
  read_back?: boolean;
  bodies?: number;
  joints?: number;
}

export interface RobotExport {
  schema: "formamech.robot-export-v1";
  robot: string;
  model_sha256: string;
  dof: number;
  total_mass_kg: number;
  files: { format: string; path: string; sha256: string }[];
  checks: Record<string, RoundTrip>;
  notes: Record<string, string[]>;
  compliance: {
    part_link: string;
    translation_stiffness_n_per_m: number[];
    rotation_stiffness_nm_per_rad: number[];
    damping_ratio: number;
    highest_frequency_hz: number;
    mjcf_timestep_s: number;
    spring_model_error_rel: number;
  } | null;
  /** Present when exported with flexible (robotics.reduce_flexible_part). */
  flexible_part?: {
    part_link: string;
    mount_link: string;
    n_modes: number;
    first_frequencies_hz: number[];
    lumped_frequencies_hz: number[];
    cutoff_hz: number;
    damping_ratio: number;
    note: string;
  };
  output_dir: string;
  part_surface_exported: boolean;
  manifest_sha256: string;
  scope: string;
}

export interface Ros2Package {
  schema: "formamech.ros2-safety-package-v2";
  package: string;
  node_name: string;
  robot: string;
  control_rate_hz: number;
  /** What the node's filter keeps, in words. */
  keeps: string[];
  /** The simulated run that tested this filter; null when none did. */
  tested_in: Pick<RobotGuard, "capability" | "payload_range_kg" | "run_s" | "acted" | "clear" | "closest_mm"> | null;
  /** SI units: rad, rad/s, rad/s^2 (m for a slide). */
  joints: {
    name: string;
    kind: "hinge" | "slide";
    lower: number | null;
    upper: number | null;
    max_velocity: number;
    max_acceleration: number;
    margin: number;
  }[];
  topics: Record<string, string>;
  files: { path: string; sha256: string }[];
  output_dir: string;
  manifest_sha256: string;
  scope: string;
}

/** What a stand or walk came to; `passed` when the robot got there. */
interface ControllerOutcome {
  passed: boolean;
  text: string;
  /** Of a walk. */
  steps_completed?: number;
  distance_mm?: number;
}

/** A run with the C controller in charge of the simulated robot. */
interface ControllerDrive extends ControllerOutcome {
  /** Why the C controller switched itself off, or null. */
  fault: string | null;
  max_torque_difference_nm: number;
  most_solver_steps: number;
  not_converged_steps: number;
  /** With a mounted part: the most stress the C code planned for in it, as a share of its limit. */
  peak_part_share?: number;
  /** How far the robot was at most from the run it is compared with. */
  path_gap_mm: number;
}

/** export.humanoid_controller_c99: the controller of a tested stand or walk as C code. */
export interface ControllerCode {
  schema: "formamech.humanoid-controller-c99-v1";
  package: string;
  motion: "walk" | "stand";
  robot: string;
  robot_file: string;
  model_sha256: string;
  control_period_s: number;
  joints: { index: number; name: string; start: number; unit: string; effort_limit: number; effort_unit: string }[];
  /** Joints the tested run held still: the robot has to hold them too. */
  held_joints: { joint: string; position: number; unit: string }[];
  feet: string[];
  /** The mounted part that the controller keeps below its stress limit, if the tested run gave it one. */
  part: {
    link: string;
    material: string;
    limit_mpa: number;
    held_mpa: number;
    margin_share: number;
    peak_share: number;
    carried_kg: number;
    nodes: number;
    mesh_sha256: string;
    provenance: Record<string, string>;
  } | null;
  /** Paths below `output_dir`. */
  files: { path: string; sha256: string }[];
  not_tested: string[];
  /** The tested run again, with the Python controller. */
  python: ControllerOutcome;
  checks:
    | { compiled: false; reason: string }
    | {
        compiled: true;
        compiler: string;
        machine: string;
        replay: string;
        native: ControllerDrive;
        mujoco: ControllerDrive | null;
        memory_bytes: number;
        step_time_ms: { mean: number; p99: number; max: number; available: number };
      };
  tested_in: { capability: string; text: string; part_checked: boolean; part_peak_utilisation: number | null };
  output_dir: string;
  manifest_sha256: string;
}

const hasSchema = (r: unknown, schema: string): boolean =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === schema;

export const isPartStiffness = (r: unknown): r is PartStiffness => hasSchema(r, "formamech.interface-stiffness-6x6-v1");
export const isFlexiblePart = (r: unknown): r is FlexiblePart => hasSchema(r, "formamech.reduced-flexible-body-v1");
export const isRobotExport = (r: unknown): r is RobotExport => hasSchema(r, "formamech.robot-export-v1");
export const isRos2Package = (r: unknown): r is Ros2Package => hasSchema(r, "formamech.ros2-safety-package-v2");
export const isControllerCode = (r: unknown): r is ControllerCode => hasSchema(r, "formamech.humanoid-controller-c99-v1");

/** Unit of entry (row i, column j) of the 6x6 interface stiffness (translations mm, rotations rad). */
export function stiffnessUnit(i: number, j: number): string {
  const rowRot = i >= 3;
  const colRot = j >= 3;
  if (!rowRot && !colRot) return "N/mm";
  if (rowRot && colRot) return "N mm/rad";
  return rowRot ? "N" : "N/rad";
}

export const FORMAT_LABEL: Record<string, string> = {
  urdf: "URDF (ROS 2, MoveIt)",
  mjcf: "MJCF (MuJoCo)",
  usd: "OpenUSD (Isaac Sim, Newton)",
  stl: "Part surface (STL)",
  csv: "Flexible body matrix (CSV)",
  matlab: "Flexible body for Simscape (MATLAB)",
  json: "Flexible body with its check (JSON)",
};
