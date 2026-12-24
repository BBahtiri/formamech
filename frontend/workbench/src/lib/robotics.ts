/** Shapes returned by control.filter_rollout_cbf, and the numbers the page reports from them. */
import type { JointRun } from "./motorHeat";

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
  /** Present when the command came from the MPC rather than a constant. */
  target_position?: number;
  final_error?: number;
  solve_time_ms?: number[];
  max_solve_ms?: number;
  mean_solve_ms?: number;
  control_period_ms?: number;
  within_control_period?: boolean;
  qp_converged_fraction?: number;
  filter_modified_fraction?: number;
  assumed_uncertainty?: number;
  true_uncertainty?: number;
}

export interface MpcResult {
  closed_loop: ClosedLoop;
  closed_loop_unfiltered?: ClosedLoop;
}

export interface ArmRun {
  target_tip_mm: number[];
  target_source: "position" | "reachable_pose";
  tip_error_mm: number[];
  tensions_n: number[][];
  tip_mm: number[][];
  min_obstacle_clearance_mm: (number | null)[];
  safety_state: string[];
  initial_shape_mm: number[][];
  final_shape_mm: number[][];
  obstacle: { center_mm: number[]; radius_mm: number; body_clearance_mm: number } | null;
  safety_filter_active: boolean;
  max_tension_n: number;
  tolerance_mm: number;
  reached: boolean;
  collided: boolean;
  mean_step_ms: number;
  receipt_sha256: string;
}

export interface SlipSweep {
  friction_mu: number;
  shear_mm: number[];
  max_slip_ratio: number[];
  normal_force_n: number[];
  tangential_force_n: number[];
  slip_onset_shear_mm: number | null;
  slipping_at_max_shear: boolean;
  friction_margin_at_max_shear: number;
  taxel_grid: [number, number];
  taxel_normal_force_n: number[][];
  taxel_slip_ratio: number[][];
  probe_xy_mm: number[];
  pad_mm: number[];
  receipt_sha256: string;
}

/** Result of robotics.rollout_newton: the tool pressing a lattice or the project's part, one-way against two-way coupling. */
export interface CoupledRollout {
  batch_size: number;
  steps: number;
  device: string;
  total_wall_time_s: number;
  env_steps_per_second: number;
  mean_tool_divergence_mm: number;
  max_tool_divergence_mm: number;
  mean_object_divergence_mm: number;
  used_warp: boolean;
  receipt_sha256: string;
  warnings: string[];
  object_backend: "builtin" | "newton";
  object_model: string;
  newton_installed: boolean;
  warp_installed: boolean;
  scenario: {
    kind: string;
    /** Absent in results written before the part scene existed, which were all lattice runs. */
    scene?: "lattice" | "project_part";
    n_nodes: number;
    n_tets: number;
    contact_radius_mm: number;
    dt_s: number;
    push_depths_mm: number[];
    /** Lattice scene. */
    grid_nodes?: number[];
    spacing_mm?: number;
    /** Part scene: the mesh that was pressed and what the run assumed about it. */
    workspace_dir?: string;
    mesh_sha256?: string;
    mesh_unit?: string;
    n_fixed_nodes?: number;
    n_contact_nodes?: number;
    surface_edge_length_mm?: number;
    contact_point_mm?: number[];
    support_z_mm?: number;
    youngs_modulus_mpa?: number;
    poisson_ratio?: number;
    contact_stiffness_n_per_mm?: number;
  };
  times_s: number[];
  tool_divergence_mean_mm: number[];
  tool_divergence_max_mm: number[];
  object_divergence_mean_mm: number[];
  object_divergence_max_mm: number[];
  /** Height of the tool for the deepest push: what was commanded and what the two-way coupling reached. */
  tool_z_command_mm: number[];
  tool_z_two_way_mm: number[];
  peak_reaction_force_n_per_env: number[];
}

/** Axis-aligned bounds of 2D points with an equal-aspect margin, for drawing a side view. */
export function viewBounds(points: [number, number][], margin = 0.08): { x0: number; x1: number; y0: number; y1: number } {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  let x0 = Math.min(...xs);
  let x1 = Math.max(...xs);
  let y0 = Math.min(...ys);
  let y1 = Math.max(...ys);
  const span = Math.max(x1 - x0, y1 - y0, 1e-9);
  const padded = span * (1 + 2 * margin);
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  x0 = cx - padded / 2;
  x1 = cx + padded / 2;
  y0 = cy - padded / 2;
  y1 = cy + padded / 2;
  return { x0, x1, y0, y1 };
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

export interface WrenchTrace {
  source_simulator: string;
  body_name: string;
  sample_count: number;
  duration_s: number;
  peak_force_n: number;
  peak_torque_n_mm: number;
  trace_sha256: string;
  times_s: number[];
  force_magnitude_n: number[];
  torque_magnitude_n_mm: number[];
  points_shown: number;
  /** Where the log is in the project, for the slip and jam check (not in older results). */
  input_path?: string;
  has_position?: boolean;
  has_commanded_position?: boolean;
}

/** Columns as CSV text: a header row, then one row per index; shorter columns leave blanks. */
export function toCsv(columns: { header: string; values: (number | null)[] }[]): string {
  const rows = Math.max(0, ...columns.map((c) => c.values.length));
  const lines = [columns.map((c) => c.header).join(",")];
  for (let i = 0; i < rows; i++) {
    lines.push(
      columns
        .map((c) => {
          const v = c.values[i];
          return v === undefined || v === null || !Number.isFinite(v) ? "" : String(v);
        })
        .join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

/** Saves text as a file in the browser, for hand-off to other tools. */
export function downloadText(filename: string, text: string, type = "text/csv"): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** Shapes returned by the bring-your-own-robot capabilities (robotics.import_robot and the runs on it). */

export interface RobotSegment {
  from: string;
  to: string;
  joint: string;
  kind: "revolute" | "continuous" | "prismatic" | "fixed";
  a_mm: number[];
  b_mm: number[];
}

export interface RobotDrawing {
  links: Record<string, number[]>;
  /** World rotation of each link frame, row-major 3x3 (absent in results saved before the 3D view). */
  link_rotations?: Record<string, number[]>;
  segments: RobotSegment[];
  mounted_parts: string[];
}

/** One shape of a link in the 3D view file (robots/<name>.visual.json), in the link frame, mm. */
export type RobotVisualShape =
  | {
      kind: "box" | "sphere" | "cylinder" | "capsule" | "ellipsoid";
      source: string;
      rotation: number[];
      position_mm: number[];
      /** sphere: radius; cylinder, capsule: radius and length; box: full sizes; ellipsoid: semi-axes. */
      size_mm: number[];
    }
  | {
      kind: "mesh";
      source: string;
      mesh_file: string;
      source_triangles: number;
      vertices_mm: number[];
      triangles: number[];
    };

export interface RobotVisual {
  schema: "formamech.robot-visual-v1";
  robot: string;
  links: Record<string, RobotVisualShape[]>;
  source_triangles: number;
  triangles: number;
  missing_meshes: string[];
  unreadable_meshes: string[];
  sha256: string;
}

export interface RobotVisualSummary {
  visual_file: string;
  links_drawn: number;
  triangles: number;
  source_triangles: number;
  missing_meshes: string[];
  unreadable_meshes: string[];
  sha256: string;
}

/** The 3D view file saved next to a robot file. */
export const visualFileFor = (robotFile: string): string =>
  `${robotFile.endsWith(".robot.json") ? robotFile.slice(0, -".robot.json".length) : robotFile}.visual.json`;

export const isRobotVisual = (r: unknown): r is RobotVisual =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === "formamech.robot-visual-v1";

export interface RobotJointSummary {
  name: string;
  kind: string;
  parent: string;
  child: string;
  /** Degrees for hinges, mm for sliders. */
  lower: number | null;
  upper: number | null;
  unit: string;
  effort_limit: number | null;
  effort_unit: string;
  velocity_limit: number | null;
  damping: number;
}

export interface RobotImport {
  schema: "formamech.robot-import-v1";
  robot_file: string;
  model_sha256: string;
  receipt_sha256: string;
  summary: {
    name: string;
    format: string;
    base_link: string;
    tool_link: string;
    n_links: number;
    n_joints: number;
    dof: number;
    total_mass_kg: number;
    inertia_sources: Record<string, number>;
    joints: RobotJointSummary[];
    warnings: string[];
  };
  home_drawing: RobotDrawing;
  /** Which link pairs the pose check, reach and MPC check for self-collision. */
  self_collision?: RobotSelfCollisionChecks;
  /** Whether torques and MPC can run: every moving joint has to carry some mass. */
  dynamics: { ready: boolean; massless_links: string[] };
  /** The shapes the 3D view draws, saved next to the robot file. */
  visual?: RobotVisualSummary;
}

export interface RobotLimitRow {
  joint: string;
  position: number;
  unit: string;
  lower: number | null;
  upper: number | null;
  inside_limits: boolean;
}

/** Which of the robot's own links were checked against each other, and what was found. */
export interface RobotSelfCollisionChecks {
  pairs_checked: number;
  /** Pairs whose capsules overlap with every joint at home: touching by design, not checked. */
  pairs_touching_at_home: string[];
  /** Pairs whose capsules overlap where the run starts: capsule overshoot, not checked. */
  pairs_touching_at_start: string[];
  /** Links with collision shapes, and links with a collision mesh that was not read. */
  shape_sources: { collision: number; unread_mesh: number };
}

export interface RobotSelfCollision extends RobotSelfCollisionChecks {
  min_clearance_mm: number | null;
  closest_links: string[] | null;
  at_step?: number;
  first_contact_step: number | null;
  in_collision: boolean;
}

export interface RobotPose {
  schema: "formamech.robot-pose-v1";
  /** The saved robot the check ran on (set by the harness). */
  robot_file?: string;
  robot_file_model_sha256?: string;
  robot: string;
  model_sha256: string;
  receipt_sha256: string;
  tool_link: string;
  joint_positions: number[];
  limits: RobotLimitRow[];
  tool_position_mm: number[];
  tool_rpy_deg: number[];
  position_jacobian_singular_values_mm_per_unit: number[];
  position_rank: number;
  drawing: RobotDrawing;
  payload_kg: number;
  self_collision?: RobotSelfCollision;
  dynamics:
    | { available: false; reason: string }
    | {
        available: true;
        holding_torques: number[];
        torque_units: string[];
        effort_limits: (number | null)[];
        utilisation: (number | null)[];
        worst_utilisation: number | null;
        within_effort_limits: boolean | null;
        max_static_payload_kg: number | null;
        /** Dry friction per joint, and what the arm needs to start moving from rest against it. */
        joint_friction?: number[];
        starting_torques?: number[];
        can_start_moving?: boolean | null;
        max_moving_payload_kg?: number | null;
        scope: string;
      };
}

export interface RobotMount {
  schema: "formamech.robot-mounted-part-v1";
  link: string;
  parent_link: string;
  /** The 3D view file, now with the part's surface (set by the harness). */
  visual_file?: string;
  mesh_sha256: string;
  density_kg_m3: number;
  volume_mm3: number;
  mass_kg: number;
  com_in_part_mm: number[];
  bounding_box_mm: number[];
  robot_total_mass_kg: number;
  robot_file: string;
  model_sha256: string;
  receipt_sha256: string;
  scope: string;
  /** Present when the part was mounted with its FEM springs (robotics.part_interface_stiffness). */
  compliance?: RobotMountCompliance;
}

export interface RobotMountCompliance {
  elastic_center_m: number[];
  translation_axes: number[][];
  translation_stiffness_n_per_m: number[];
  rotation_axes: number[][];
  rotation_stiffness_nm_per_rad: number[];
  spring_model_error_rel: number;
  stiffness_sha256: string;
}

export interface RobotObstacle {
  center_mm: number[];
  radius_mm: number;
  body_clearance_mm: number;
}

export interface RobotReach {
  schema: "formamech.robot-reach-run-v1";
  robot: string;
  model_sha256: string;
  receipt_sha256: string;
  tool_link: string;
  joint_names: string[];
  joint_units: string[];
  target_mm: number[];
  target_source: "position" | "reachable_pose";
  tip_error_mm: number[];
  tip_mm: number[][];
  joint_positions: number[][];
  min_obstacle_clearance_mm: (number | null)[];
  safety_state: string[];
  initial_drawing: RobotDrawing;
  final_drawing: RobotDrawing;
  obstacle: RobotObstacle | null;
  safety_filter_active: boolean;
  tolerance_mm: number;
  reached: boolean;
  collided: boolean;
  /** Reported along the path; reaching does not steer around the robot's own links. */
  self_collision?: RobotSelfCollision;
  at_joint_limit: boolean[];
  mean_step_ms: number;
  scope: string;
}

/** The dry (Coulomb) and viscous friction of the robot's joints that acted in a run. */
export interface RobotJointFriction {
  applied: boolean;
  /** Per moving joint, N m (N for sliders). */
  coulomb: number[];
  /** Per moving joint, N m s/rad (N s/m for sliders). */
  viscous: number[];
}

export interface RobotLoop {
  joint_positions: number[][];
  torque_applied: number[][];
  torque_requested: number[][];
  tool_mm: number[][];
  modified: boolean[];
  rollout_margin_mm: (number | null)[];
  safety_state: string[];
  clearance_mm: number[] | null;
  violated: boolean;
  min_clearance_mm: number | null;
  /** Capsule clearance between the robot's own links, when they are checked. */
  self_clearance_mm?: number[] | null;
  min_self_clearance_mm?: number | null;
  self_collided?: boolean;
  final_joint_error: number[];
  max_joint_error_final: number;
  max_solve_ms: number;
  max_filter_ms: number | null;
  control_period_ms: number;
  within_control_period: boolean;
  /** False when a joint moved too fast to stop within the filter's longest rollout; null without the filter. */
  filter_covers_braking?: boolean | null;
  /** Fast filter: share of the control ticks in each state (ok, limited, filtered, braking, ...). */
  guard_status_share?: Record<string, number>;
  /** Fast filter: how far each joint was behind the target it was sent, at most (deg, mm for sliders). */
  following_error?: number[];
  filter_modified_fraction: number;
  /** How far each joint went past its target on the way (deg, mm for sliders). */
  overshoot?: number[];
  /** With part_health: the mounted part's peak stress over its limit, and whether the robot got to its target. */
  part_utilisation?: number[];
  part_peak_utilisation?: number;
  arrived?: boolean;
  max_joint_speed: number[];
  /** Energy each joint's friction turned into heat over the run (J). */
  friction_loss_j?: number[];
  left_joint_limits: boolean[];
  velocity_limit_exceeded: boolean[];
  final_drawing: RobotDrawing;
}

/** One MPC run replayed open loop in MuJoCo (robotics.mujoco_replay). */
export interface RobotMujocoRun {
  steps: number;
  max_joint_difference: number[];
  worst_joint: string | null;
  max_joint_difference_any: number;
  tool_difference_mm: number[];
  max_tool_difference_mm: number;
  mujoco_joint_positions: number[][];
  mjcf_sha256: string;
  mujoco_version: string;
}

export interface RobotMujocoReplay {
  schema: "formamech.robot-mujoco-replay-v1";
  runs: { closed_loop?: RobotMujocoRun; unfiltered?: RobotMujocoRun };
  max_tool_difference_mm: number;
  agrees: boolean;
  agreement_tolerance_mm: number;
  joint_units: string[];
  scope: string;
}

/** The filter a run with filter_type "fast" tested: what the generated ROS 2 node runs. */
export interface RobotGuard {
  /** Where it was saved for the node; null when joints were held still. */
  file: string | null;
  keeps: string[];
  rate_hz: number;
  acceleration_from: "effort_limits" | "given" | "default";
  pairs_left_out: string[];
  capability: string;
  payload_range_kg: number[];
  run_s: number;
  /** False when the move was clear by itself, so the filter had nothing to do. */
  acted: boolean;
  clear: boolean;
  closest_mm: number | null;
  /** Largest stress in the carried part over its limit, when the filter holds that part. */
  part_peak_utilisation?: number | null;
  /** The same from the weight alone, standing still at the start or the target. */
  part_rest_utilisation?: number | null;
}

/** The same move with another payload of the range, behind the same filter. */
export interface RobotPayloadCheck {
  payload_kg: number;
  min_clearance_mm: number | null;
  min_self_clearance_mm: number | null;
  violated: boolean;
  self_collided: boolean;
  max_joint_error_final: number;
  following_error: number[];
  part_peak_utilisation?: number;
  arrived?: boolean;
}

export interface RobotMpc {
  schema: "formamech.robot-mpc-run-v1";
  robot: string;
  model_sha256: string;
  receipt_sha256: string;
  joint_run?: JointRun;
  joint_names: string[];
  joint_units: string[];
  torque_units: string[];
  effort_limits: number[];
  dt_s: number;
  target_joint_positions: number[];
  start_joint_positions: number[];
  payload_range_kg: number[];
  true_payload_kg: number;
  true_payload_inside_range: boolean;
  assumed_payload_kg: number;
  payload_offset_mm?: number[];
  floor_z_mm: number | null;
  keep_out: { center_mm: number[]; radius_mm: number } | null;
  monitored_links: string[];
  self_collision?: { checked: false } | ({ checked: true } & RobotSelfCollisionChecks);
  safety_margin_mm: number;
  /** Null without a filter. */
  filter_type?: "rollout" | "fast" | null;
  /** Fast filter only. */
  guard?: RobotGuard;
  move_time_s?: number;
  payload_checks?: RobotPayloadCheck[];
  /** The stress and fatigue of the mounted part over the move (part_health), if asked. */
  part_health?: PartHealth;
  joint_friction?: RobotJointFriction & { compensated: boolean; filter_range: number[] | null };
  initial_drawing: RobotDrawing;
  closed_loop: RobotLoop;
  unfiltered?: RobotLoop;
  /** Present when the run was asked to replay itself in MuJoCo (mujoco_check). */
  mujoco_replay?: RobotMujocoReplay;
  wall_time_s: number;
  scope: string;
}

/** One contact of a grip (robotics.robot_grasp_check). Forces in N, positions in mm. */
export interface RobotGripContact {
  link: string;
  point_mm: number[];
  position_mm: number[];
  inward_normal: number[];
  force_on_object_n: number[];
  normal_force_n: number;
  tangential_force_n: number;
  /** |Ft| / (mu Fn); null when the contact lets go (pulls instead of pushes). */
  friction_ratio: number | null;
  lets_go: boolean;
}

/** Smallest squeeze per contact at which the measured fingertips hold; at the range's end, less may do too. */
export interface PadsHoldFrom {
  grasp_force_n: number;
  at_range_end: boolean;
}

/** The tactile pad pressed to the worst contact's normal force and sheared until half of it slips. */
export type RobotGripTactile =
  | {
      available: false;
      reason: string;
      fem_solves: number;
      material_source?: string;
      own_fingertip?: boolean;
      contact?: number;
      pads_hold_from?: PadsHoldFrom | null;
    }
  | {
      available: true;
      material_source?: string;
      /** The pad is the robot's own fingertip, read off the law robotics.fingertip_pad saved. */
      own_fingertip?: boolean;
      /** The contact shown, when it is not the one friction alone names. */
      contact?: number;
      measured_range_n?: number[];
      fingertip_receipt_sha256?: string;
      pads_hold_from?: PadsHoldFrom | null;
      pad: { youngs_modulus_mpa: number; poisson_ratio: number; friction_mu: number; thickness_z_mm: number };
      object_radius_mm: number;
      target_normal_force_n: number;
      depth_mm: number;
      pressed_normal_force_n: number;
      press_force_error: number;
      shear_mm: number[];
      tangential_force_n: number[];
      /** Not given for a law read off a file. */
      normal_force_n?: number[];
      slipping_share: number[];
      half_slips_within_sweep: boolean;
      half_slip_tangential_force_n: number | null;
      required_tangential_force_n: number;
      slipping_share_at_required: number | null;
      pad_margin: number | null;
      pad_holds: boolean | null;
      /** Twist about its normal the pressed pad holds by friction over its patch (optional in older results). */
      twist?: { patch_radius_mm: number; twist_capacity_n_mm: number; pressed_force_n: number };
      fem_solves: number;
      scope: string;
    };

/** Twist about the line through a two-contact pinch: what the load needs and the pads hold. */
export type RobotGripTwist =
  | { checked: false; reason: string }
  | {
      checked: true;
      axis: number[];
      required_n_mm: number;
      point_contacts_hold_n_mm: number;
      holds_with_point_contacts: boolean;
      pads: {
        capacity_n_mm: number[];
        holds_n_mm: number;
        patch_radius_mm: number;
        method: string;
        normal_force_to_hold_n?: number;
      } | null;
      holds: boolean;
      margin?: number | null;
      note?: string;
    };

export interface RobotGrip {
  schema: "formamech.robot-grasp-check-v1";
  robot_file?: string;
  robot_file_model_sha256?: string;
  robot: string;
  model_sha256: string;
  receipt_sha256: string;
  joint_positions: number[] | null;
  object: {
    mass_kg: number;
    acceleration_m_s2: number[];
    center_mm: number[];
    center_given: boolean;
    radius_mm: number;
    load_n: number[];
    com_offset_mm?: number[];
  };
  grasp_force_n: number;
  friction_mu: number;
  contacts: RobotGripContact[];
  worst_contact: number;
  worst_friction_ratio: number | null;
  friction_margin: number | null;
  holds: boolean;
  squeeze_imbalance_n: number;
  min_grasp_force_n: number | null;
  safety_factor: number;
  recommended_grasp_force_n: number | null;
  joint_torques: {
    includes_gravity: boolean;
    gravity_unavailable_reason?: string;
    joints: string[];
    torques: number[];
    contact_torques: number[];
    torque_units: string[];
    effort_limits: (number | null)[];
    utilisation: (number | null)[];
    worst_utilisation: number | null;
    busiest_joint: string | null;
    within_effort_limits: boolean | null;
  };
  drawing: RobotDrawing;
  tactile?: RobotGripTactile;
  /** Absent in results from before the twist check. */
  twist?: RobotGripTwist;
  locked_joints?: { joint: string; position: number; unit: string }[];
  scope: string;
}

/** How long a run's steps took to compute, against the time they simulate (one step: its budget). */
export interface RunSpeed {
  /** Simulated time over computing time; 1 is real time, more is faster. */
  factor: number;
  step_budget_ms: number;
  mean_step_ms: number;
  p99_step_ms: number;
  max_step_ms: number;
  /** Steps that took longer than they simulate. */
  late_steps: number;
  /** Those of them that the computer paused: their own computing fitted. Null where it cannot tell. */
  paused_steps?: number | null;
  /** Whether the step ran compiled (the `realtime` extra). This and the next: absent in older results. */
  compiled?: boolean;
  /** Time before the first step: about half a minute when a computer compiles the step first. */
  warm_up_s?: number;
}

/** One controller run of control.humanoid_stand, on the native floor or MuJoCo's. */
export interface HumanoidStandRun {
  controller: "balance" | "stiff_hold";
  plant: "native" | "mujoco";
  stood: boolean;
  fell: { time_s: number; reason: string } | null;
  duration_s: number;
  steps_run: number;
  dt_s: number;
  mass_kg: number;
  base_height_start_m: number;
  final_base_position_m: number[];
  final_tilt_deg: number;
  /** Lowest signed distance of the CoM inside the feet's support polygon (m); null when no foot touched. */
  min_support_margin_m: number | null;
  peak_slip_m: number;
  peak_foot_tilt_deg: number;
  peak_torque_utilisation: number;
  qp: { mean_solve_ms: number; max_solve_ms: number; not_converged_steps: number; steps: number } | null;
  /** Absent in results from before runs reported their speed. */
  real_time?: RunSpeed;
  wall_time_s: number;
  series: {
    time_s: number[];
    base_position_m: number[][];
    tilt_deg: number[];
    com_m: number[][];
    support_margin_m: (number | null)[];
    foot_normal_force_n: number[][];
    slip_m: number[];
    foot_tilt_deg: number[];
    torque_utilisation: (number | null)[];
    pushing: boolean[];
  };
  final_drawing: RobotDrawing;
  final_joint_positions: number[];
  plant_info?: { mujoco_version: string; integrator: string; cone: string; contact_sphere_radius_mm: number; mjcf_sha256: string };
  comparison?: {
    same_verdict: boolean;
    max_base_gap_mm: number;
    final_base_gap_mm: number;
    max_tilt_gap_deg: number;
    compared_samples: number;
  };
}

/** A short horizontal push on a link of a standing or walking robot. */
export interface PushDoc {
  link: string;
  force_n: number[];
  point_mm: number[];
  start_s: number;
  duration_s: number;
  impulse_n_s: number;
}

/** control.humanoid_stand: the humanoid on its own feet, balanced by the whole-body QP. */
export interface HumanoidStand {
  schema: "formamech.humanoid-stand-v1";
  joint_run?: JointRun;
  /** Where the controller is kept for its export as C code, when the robot got there. */
  controller?: { file: string; next_step: string };
  robot_file?: string;
  robot_file_model_sha256?: string;
  robot: string;
  model_sha256: string;
  receipt_sha256: string;
  feet: string[];
  contact_points: { link: string; point_mm: number[] }[];
  joint_names: string[];
  joint_units: string[];
  effort_limits: number[];
  start_joint_positions: number[];
  payload: { link: string; mass_kg: number; offset_mm: number[] } | null;
  duration_s: number;
  dt_s: number;
  push: PushDoc | null;
  floor: {
    stiffness_n_per_m: number;
    damping_n_s_per_m: number;
    friction_mu: number;
    smoothing_m_per_s: number;
    /** The soft soles the robot stood on (soft_soles), or null on bare feet. */
    sole: {
      pad: SolePadSpec;
      patch_mm: number[];
      law: SoleLawDoc;
      standing_load_n: number;
      standing_sink_mm: number;
      linearised: string;
      receipt_sha256: string;
    } | null;
  };
  fall_limits: { min_height_fraction: number; max_tilt_deg: number; max_slip_mm: number; max_foot_tilt_deg: number };
  initial_drawing: RobotDrawing;
  balance: HumanoidStandRun;
  stiff_hold?: HumanoidStandRun;
  stiff_hold_gains?: { kp_n_m_per_rad: number; kd_n_m_s_per_rad: number };
  mujoco?: HumanoidStandRun;
  /** The stress and fatigue of the mounted part over the run (part_health), if asked. */
  part_health?: PartHealth;
  locked_joints?: { joint: string; position: number; unit: string }[];
  wall_time_s: number;
  scope: string;
}

/** One walk of control.humanoid_walk, on the native floor or MuJoCo's. */
export interface HumanoidWalkRun {
  controller: "walk";
  plant: "native" | "mujoco";
  walked: boolean;
  fell: { time_s: number; reason: string } | null;
  /** The step gate held the foot down and the robot stood instead (the backup). */
  stopped: { time_s: number; before_step: number; reason: string } | null;
  steps_planned: number;
  steps_completed: number;
  landings: { step: number; foot: string; time_s: number; early_by_s: number; landing_error_mm: number; sole_height_mm: number }[];
  distance_m: number;
  mean_speed_m_s: number;
  duration_s: number;
  dt_s: number;
  mass_kg: number;
  final_tilt_deg: number;
  peak_com_error_m: number;
  peak_slip_m: number;
  peak_foot_tilt_deg: number;
  peak_torque_utilisation: number;
  qp: { mean_solve_ms: number; max_solve_ms: number; not_converged_steps: number; steps: number };
  /** Absent in results from before runs reported their speed. */
  real_time?: RunSpeed;
  wall_time_s: number;
  series: {
    time_s: number[];
    base_position_m: number[][];
    tilt_deg: number[];
    com_m: number[][];
    com_ref_m: number[][];
    zmp_ref_m: number[][];
    zmp_command_m: (number[] | null)[];
    capture_point_m: number[][];
    support_margin_m: (number | null)[];
    foot_normal_force_n: number[][];
    foot_height_m: number[][];
    swing_foot: (string | null)[];
    slip_m: number[];
    torque_utilisation: number[];
  };
  final_drawing: RobotDrawing;
  final_joint_positions: number[];
  /** The pose at the start, at each landing and at the end. */
  frames: { time_s: number; drawing: RobotDrawing }[];
  plant_info?: { mujoco_version: string; integrator: string; cone: string; contact_sphere_radius_mm: number; mjcf_sha256: string };
  comparison?: {
    same_verdict: boolean;
    same_steps: boolean;
    distance_gap_mm: number;
    max_base_gap_mm: number;
    final_base_gap_mm: number;
    compared_samples: number;
  };
}

/** control.humanoid_walk: footsteps, a CoM path from the ZMP, and the walk the balance QP made of them. */
export interface HumanoidWalk {
  schema: "formamech.humanoid-walk-v1";
  joint_run?: JointRun;
  /** Where the controller is kept for its export as C code, when the robot got there. */
  controller?: { file: string; next_step: string };
  robot_file?: string;
  robot_file_model_sha256?: string;
  robot: string;
  model_sha256: string;
  receipt_sha256: string;
  feet: string[];
  contact_points: { link: string; point_mm: number[] }[];
  joint_names: string[];
  joint_units: string[];
  effort_limits: number[];
  crouch_mm: number;
  start_joint_positions: number[];
  gait: {
    steps: number;
    step_length_mm: number;
    single_support_s: number;
    double_support_s: number;
    swing_height_mm: number;
    settle_s: number;
    hold_s: number;
    first_foot: string;
  };
  plan: {
    footsteps: { step: number; foot: string; liftoff_s: number; touchdown_s: number; from_mm: number[]; to_mm: number[] }[];
    com_height_m: number;
    duration_s: number;
    distance_mm: number;
    preview_horizon_s: number;
    zmp_plan_max_error_mm: number;
  };
  payload: { link: string; mass_kg: number; offset_mm: number[] } | null;
  /** The push on the way, or null; not in reports from before a walk could be pushed. */
  push?: PushDoc | null;
  dt_s: number;
  floor: { friction_mu: number; native: Record<string, string | number> };
  /** The soft soles the walk stood on (soft_soles), or null on bare feet. */
  sole: {
    pad: SolePadSpec;
    patch_mm: number[];
    law: SoleLawDoc;
    damping_n_s_per_m: number;
    one_foot_sink_mm: number;
    receipt_sha256: string;
  } | null;
  safety: { gate_mm: number; dcm_gain: number; support_margin_mm: number; backup: string };
  fall_limits: { min_height_fraction: number; max_tilt_deg: number; max_slip_mm: number; max_foot_tilt_deg: number };
  initial_drawing: RobotDrawing;
  walk: HumanoidWalkRun;
  mujoco?: HumanoidWalkRun;
  /** What the robot's sensors read and how far its state estimate drifted (sensors), if asked. */
  state_estimate?: StateEstimate;
  /** The stress and fatigue of the mounted part over the walk (part_health), if asked. */
  part_health?: PartHealth;
  locked_joints?: { joint: string; position: number; unit: string }[];
  wall_time_s: number;
  scope: string;
}

/** What the balance controller of a stand or a walk did for the part; utilisations are shares of its limit. */
export interface PartInController {
  limit_mpa: number;
  held_mpa: number;
  held_utilisation: number;
  margin_share: number;
  nodes_in_controller: number;
  planned_peak_utilisation: number;
  largest_allowed_utilisation: number;
  /** Share of the control steps in which the limit changed the motion, or had to give way to the balance. */
  held_back_share: number;
  gave_way_share: number;
  largest_excess: number;
  /** The same run by a controller that does not know the part, made when the limit acted. */
  without: { peak_utilisation: number; completed: boolean; steps_completed?: number } | null;
}

/** The part on a humanoid: in a walk it also stops the robot before the next lift-off when it went over its limit. */
/** Walks with steps that take longer, until the part survives one: `times_longer` is that one's, or null. */
export interface PartPace {
  times_longer: number | null;
  tried: {
    times_longer: number;
    single_support_s: number;
    double_support_s: number;
    /** Of the walk as planned, from the first lift-off to the last landing. */
    speed_mm_s: number;
    peak_utilisation: number;
    completed: boolean;
  }[];
}

export interface HumanoidPartGate {
  kind: "stand" | "walk";
  /** Null when the controller does not know the part and it was only checked. */
  controller: PartInController | null;
  stop_when_overstressed: boolean;
  stopped_the_walk: boolean;
  stopped_at: { time_s: number; utilisation: number; reason: string } | null;
  peak_utilisation: number;
  /** What shook the robot when the part saw its peak: "the landing of step 3", "the push". */
  peak_during: string | null;
  /** The slower walks that were tried because the part went over its limit in the one asked for. */
  pace: PartPace | null;
  nodes_watched: number;
  steps_observed: number;
}

/** What the filter in front of an arm did for the part: held it below its limit, or only watched it. */
export interface ArmPartGate {
  kind: "filter" | "none";
  peak_utilisation: number;
  unfiltered_peak_utilisation: number | null;
  held_mpa: number | null;
  eased_share: number;
  /**
   * With the filter: how long the fastest straight move takes that the part survives. Null when the part is over
   * the held stress somewhere on the way even at rest.
   */
  move_time_for_part_s?: number | null;
  nodes_watched: number;
  steps_observed: number;
}

/** The stress and fatigue of the user's part mounted on the robot over a run (part_health). */
export interface PartHealth {
  schema: "formamech.part-health-v1";
  /** FAIL: over the stress limit or the damage budget; REFUSED: the evidence for the stress is too weak. */
  verdict: "PASS" | "FAIL" | "REFUSED";
  reasons: string[];
  warnings: string[];
  limits: { allowable_von_mises_mpa: number; safety_factor: number; stress_limit_mpa: number };
  part: {
    material: { name: string; youngs_modulus_mpa: number; poisson_ratio: number; density_kg_m3: number };
    mesh_cell_type: string;
    analysis_cell_type: string;
    dofs: number;
    mass_kg: number;
    mount_faces: string[];
    tool_faces: string[];
    interface_band_mm: number;
    nodes_judged: number;
    nodes: number;
    peak_near_interfaces_mpa: number;
    carried_mass_kg: number;
    carried_mass_point_mm: number[] | null;
    first_frequency_hz: number | null;
  };
  peak: {
    von_mises_mpa: number;
    utilisation: number;
    time_s: number;
    node: number;
    xyz_mm: number[];
    series_time_s: number[];
    series_von_mises_mpa: number[];
  };
  evidence: {
    stress_jump_rel: number;
    stress_jump_tolerance: number;
    cells_at_hotspot: number;
    /** Assumed damping ratio of the part's own vibration, which the stress counts. */
    vibration_damping: number;
    /** The peak on a mount that gives a little, with half that damping, and how much it changes. */
    on_a_softer_mount_mpa: number;
    softer_mount_changes: number;
    softer_mount_tolerance: number;
    load_energy_fraction: number;
    certificate: string;
  };
  fatigue: {
    material: {
      ultimate_tensile_mpa: number;
      fatigue_strength_coeff_mpa: number;
      fatigue_strength_exp: number;
      endurance_limit_mpa: number;
      source: string;
    };
    /** On an arm: what one cycle is (the run there and back). A walk counts its steps, a stand runs like it. */
    cycle?: string;
    service_steps?: number;
    service_cycles?: number;
    service_runs?: number;
    max_damage?: number;
    damage?: number | null;
    damage_per_step?: number | null;
    damage_per_cycle?: number | null;
    damage_per_run?: number | null;
    steps_to_crack?: number | null;
    cycles_to_crack?: number | null;
    runs_to_crack?: number | null;
    below_endurance?: boolean;
    largest_range_mpa?: number;
    cycles_in_run?: number;
    xyz_mm?: number[];
    method?: string;
    skipped?: string;
  };
  loads: {
    peak_specific_force_g: number;
    peak_angular_acceleration_rad_s2: number;
    load_band_hz: number;
    frames: number;
  };
  gate: HumanoidPartGate | ArmPartGate | null;
  /** The part's peak in runs that differ as their names say, as a share of its limit. */
  other_runs?: Record<string, number>;
  /** The part's stress at rest at the start and, on an arm, at the target, as a share of its limit. */
  standing?: Record<string, number>;
  provenance: { mesh_sha256?: string; brief_sha256?: string; workspace_dir?: string; mounted_on?: string };
  claim_level: string;
  scope: string;
  receipt_sha256: string;
}

/** The ROS 2 bag a walk saved its sensor readings, estimate and truth in. */
export interface SensorBag {
  format: string;
  path?: string;
  directory: string;
  files: string[];
  robot: string;
  messages: number;
  duration_s: number;
  topics: { name: string; type: string; messages: number }[];
  frames: { world: string; imu: string; feet: string[] };
}

/** A run's simulated IMU, encoders and ankle force/torque sensors, and the state estimate from them. */
export interface StateEstimate {
  scope: string;
  sensors: {
    gyro_noise_deg_s: number;
    gyro_bias_deg_s: number;
    accel_noise_m_s2: number;
    accel_bias_m_s2: number;
    encoder_bits: number;
    encoder_linear_resolution_um: number;
    velocity_filter_hz: number;
    ft_force_noise_n: number;
    ft_torque_noise_nm: number;
    contact_threshold_fraction: number;
    attitude_gain_1_s: number;
    bias_gain_1_s2: number;
    accel_process_noise_m_s2: number;
    leg_odometry_noise_mm: number;
    seed: number;
    rate_hz: number;
  };
  imu_link: string;
  ft_links: string[];
  drawn_bias: { gyro_deg_s: number[]; accel_m_s2: number[] };
  orientation: {
    peak_tilt_error_deg: number;
    rms_tilt_error_deg: number;
    final_yaw_error_deg: number;
    learnt_gyro_bias_deg_s: number[];
  };
  position: {
    peak_error_mm: number;
    final_error_mm: number;
    final_error_xy_mm: number;
    final_error_z_mm: number;
    true_travel_mm: number;
    estimated_travel_mm: number;
  };
  velocity: { rms_error_mm_s: number; peak_error_mm_s: number };
  contact: { threshold_n: number; agreement: number; per_foot_agreement: number[] };
  accelerometer_gated_steps: number;
  steps: number;
  series: {
    time_s: number[];
    true_base_mm: number[][];
    estimated_base_mm: number[][];
    tilt_error_deg: number[];
    position_error_mm: number[];
    foot_force_n: number[][];
    foot_down: boolean[][];
  };
  ros2_bag: SensorBag | null;
}

/** The sole pad law robotics.sole_pad measured with the contact FEM, as stand and walk report it. */
export interface SoleLawDoc {
  form: string;
  a_n_per_mm: number;
  b_n_per_mm2: number;
  fit_max_error: number;
  valid_to_depth_mm: number;
  damping_n_s_per_m: number;
}

export interface SolePadSpec {
  thickness_mm: number;
  youngs_modulus_mpa: number;
  poisson_ratio: number;
  damping_ratio: number;
}

/** robotics.sole_pad: how hard a sole pad under the feet pushes back, from FEM. */
export interface SolePad {
  schema: "formamech.sole-pad-v1";
  robot: string;
  robot_file?: string;
  model_sha256: string;
  receipt_sha256: string;
  sole_file: string;
  material_source: string;
  pad: SolePadSpec;
  patch_mm: number[];
  feet: string[];
  points_per_foot: number;
  mass_kg: number;
  fem: {
    capability: string;
    element: string;
    floor: string;
    cases: { depth_mm: number; force_n: number; peak_von_mises_mpa: number; fem_wall_time_s: number }[];
    fem_solves: number;
    wall_time_s: number;
  };
  law: SoleLawDoc;
  one_foot_load_n: number;
  one_foot_sink_mm: number;
  stiffness_at_load_n_per_mm: number;
  confinement_factor: number;
  scope: string;
}

/** One squeeze of the fingertip: what it holds there and the drag that found it. */
export interface FingertipLevel {
  normal_force_n: number;
  depth_mm: number;
  patch_radius_mm: number;
  twist_capacity_n_mm: number;
  half_slip_tangential_force_n: number;
  loaded_nodes: number;
  shear_mm: number[];
  tangential_force_n: number[];
  slipping_share: number[];
  normal_force_while_sheared_n: number[];
}

/** robotics.fingertip_pad: how much the part, as the robot's fingertip, holds before it slips. */
export interface FingertipPad {
  schema: "formamech.fingertip-pad-v1";
  robot: string;
  robot_file?: string;
  model_sha256: string;
  mesh_sha256: string;
  brief_sha256: string | null;
  workspace_dir: string;
  fingertip_file: string;
  receipt_sha256: string;
  contact_faces: string[];
  bonded_faces: string[];
  material: { youngs_modulus_mpa: number; poisson_ratio: number; source: string };
  friction_mu: number;
  object_radius_mm: number;
  squeeze_force_n: number;
  range_n: [number, number];
  geometry: {
    thickness_mm: number;
    contact_area_mm2: number;
    size_mm: number[];
    touch_mm: number[];
    normal: number[];
    shear_axis: string;
  };
  levels: FingertipLevel[];
  press: { depth_mm: number; force_n: number }[];
  sticking_share_of_friction: number;
  fem: {
    element: string;
    nodes: number;
    cells: number;
    fem_solves: number;
    load_steps: number;
    newton_iterations: number;
    node_spacing_mm: number;
    wall_time_s: number;
  };
  scope: string;
}

export const hasSchema = (r: unknown, schema: string): boolean =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === schema;

export const isRobotImport = (r: unknown): r is RobotImport => hasSchema(r, "formamech.robot-import-v1");
export const isRobotPose = (r: unknown): r is RobotPose => hasSchema(r, "formamech.robot-pose-v1");
export const isRobotMount = (r: unknown): r is RobotMount => hasSchema(r, "formamech.robot-mounted-part-v1");
export const isRobotReach = (r: unknown): r is RobotReach => hasSchema(r, "formamech.robot-reach-run-v1");
export const isRobotMpc = (r: unknown): r is RobotMpc => hasSchema(r, "formamech.robot-mpc-run-v1");
export const isRobotGrip = (r: unknown): r is RobotGrip => hasSchema(r, "formamech.robot-grasp-check-v1");
export const isHumanoidStand = (r: unknown): r is HumanoidStand => hasSchema(r, "formamech.humanoid-stand-v1");
export const isHumanoidWalk = (r: unknown): r is HumanoidWalk => hasSchema(r, "formamech.humanoid-walk-v1");
export const isFingertipPad = (r: unknown): r is FingertipPad => hasSchema(r, "formamech.fingertip-pad-v1");
export const isSolePad = (r: unknown): r is SolePad => hasSchema(r, "formamech.sole-pad-v1");

/** The robot's joint segments projected onto one plane: pairs of 2D points per segment. */
export function projectSegments(drawing: RobotDrawing, a: number, b: number): [number, number][][] {
  return drawing.segments.map((s) => [
    [s.a_mm[a] ?? 0, s.a_mm[b] ?? 0],
    [s.b_mm[a] ?? 0, s.b_mm[b] ?? 0],
  ]);
}
