/** Results of the part stiffness, the robot export and the ROS 2 safety package. */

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
  output_dir: string;
  part_surface_exported: boolean;
  manifest_sha256: string;
  scope: string;
}

export interface Ros2Package {
  schema: "formamech.ros2-safety-package-v1";
  package: string;
  node_name: string;
  robot: string;
  control_rate_hz: number;
  joints: { name: string; kind: string; lower: number | null; upper: number | null; max_velocity: number; margin: number }[];
  topics: Record<string, string>;
  files: { path: string; sha256: string }[];
  output_dir: string;
  manifest_sha256: string;
  scope: string;
}

const hasSchema = (r: unknown, schema: string): boolean =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === schema;

export const isPartStiffness = (r: unknown): r is PartStiffness => hasSchema(r, "formamech.interface-stiffness-6x6-v1");
export const isRobotExport = (r: unknown): r is RobotExport => hasSchema(r, "formamech.robot-export-v1");
export const isRos2Package = (r: unknown): r is Ros2Package => hasSchema(r, "formamech.ros2-safety-package-v1");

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
};
