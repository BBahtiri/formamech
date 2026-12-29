export type CostClass = "ZERO_SOLVE" | "SURROGATE" | "SOLVER_ORACLE" | "TRAINING_JOB";

export interface PageInfo {
  id: string;
  title: string;
  group: string;
}

export interface CapabilitySummary {
  name: string;
  domain: string;
  summary: string;
  cost_class: CostClass;
  default_fem_solves: number;
  tags: string[];
  page: string | null;
}

export interface CapabilityDoc extends CapabilitySummary {
  description: string;
  epistemic_scope: string;
  idempotent: boolean;
  version: string;
  input_schema: Record<string, unknown>;
  /** Unit of each numeric argument by dotted path, from the harness's unit registry. */
  units?: Record<string, ArgumentUnit>;
}

export interface ArgumentUnit {
  unit: string;
  dimension: string;
  /** QUDT unit IRI, or null where QUDT has no entry for the unit. */
  qudt: string | null;
}

export interface Envelope {
  ok: boolean;
  capability: string;
  dry_run: boolean;
  result: Record<string, unknown> | null;
  error_code: string | null;
  error_message: string | null;
  recovery_hint: string | null;
  allowed_next_actions: string[];
  artifact_paths: string[];
  receipt_sha256: string | null;
  wall_time_s: number;
  budget: Record<string, unknown>;
  /** Arguments to change in the next call, when a solve did not converge and another try can help. */
  suggested_arguments?: Record<string, unknown>;
}

/** One input of a planned step (``discover.check_plan``, a dry run's ``inputs``). */
export interface PlanNeed {
  kind: string;
  label: string;
  status: "present" | "planned" | "stale" | "missing";
  path: string | null;
  made_by: string[];
  reason?: string;
  from_step?: number;
}

export type RobotStepState = "done" | "check" | "out_of_date" | "to_do";

/** One step from the robot file to hardware, as `robotics.robot_status` reports it. */
export interface RobotStep {
  capability: string;
  label: string;
  /** The question the step answers. */
  asks: string;
  optional: boolean;
  state: RobotStepState;
  /** The answer of the last run, or what changed since. */
  detail: string | null;
  /** Files an open step still needs, with the capabilities that make them. */
  missing?: PlanNeed[];
  run?: { entry_sha256: string; timestamp_utc: string; receipt_sha256: string | null };
}

export interface RobotStatus {
  schema: string;
  robot: { file: string; name: string; model_sha256: string | null; joints: number; stands: boolean } | null;
  /** Every robot saved in the project. */
  robots: string[];
  steps: RobotStep[];
  next_steps: { capability: string; why: string }[];
}

export interface PlanOutput {
  kind: string;
  label: string;
  /** null when only the run itself can tell (the name inside a robot file that is not there yet). */
  path: string | null;
}

export interface PlanStepReport {
  step: number;
  capability: string | null;
  status: "ready" | "blocked" | "undeclared" | "unknown_capability" | "invalid_arguments";
  workspace_dir?: string;
  argument_error?: string;
  needs?: PlanNeed[];
  /** Files the step also reads because they are there; they never block it. */
  also_reads?: PlanNeed[];
  produces?: PlanOutput[];
  estimated_fem_solves?: number;
  estimate_basis?: string;
  cumulative_fem_solves?: number;
  budget_ok?: boolean;
}

export interface PlanCheck {
  schema: "formamech.plan-check-v1";
  verdict: "READY" | "BLOCKED" | "UNCHECKED";
  steps: PlanStepReport[];
  problems: string[];
  fem_solves_planned: number;
  fem_solves_left: number;
  budget_ok: boolean;
  scope: string;
}

/** The ``inputs`` block of a dry run: what the run reads and whether it is there. */
export interface StepInputs {
  ready: boolean;
  workspace_dir: string | null;
  needs: PlanNeed[];
  also_reads?: PlanNeed[];
  produces: PlanOutput[];
  problems: string[];
}

export type JobState = "PENDING" | "RUNNING" | "SUCCEEDED" | "REFUSED" | "FAILED" | "CANCELLED";

export interface Job {
  id: string;
  capability: string;
  dry_run: boolean;
  state: JobState;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  error: string | null;
  ok: boolean | null;
  /** Set on a refusal, and on a solve that ran but did not converge. Absent on older jobs. */
  error_code?: string | null;
  result?: Envelope | null;
  /** What the job was submitted with; only on a single job. */
  arguments?: Record<string, unknown> | null;
}

export interface NextAction {
  page: string;
  title: string;
  detail: string;
}

export interface TimedFile {
  path: string;
  mtime: number;
}

export interface Project {
  name: string;
  root: string;
  created_at: string | null;
  geometry: { path: string; kind: string; bytes: number }[];
  previews: TimedFile[];
  results: TimedFile[];
  /** Absent on servers that predate design briefs. */
  briefs?: BriefRow[];
  part_checks?: PartCheckRow[];
  rankings?: RankingRow[];
  /** Requirement contracts, one per workspace. Absent on servers that predate them. */
  contracts?: ContractRow[];
  /** Files of the robots saved in the project. Absent on servers that predate them. */
  robots?: string[];
  stale_results: string[];
  bundles: string[];
  receipts: string[];
  ledger: { serving: boolean; harness: boolean };
  legacy: { two_d: boolean; three_d: boolean };
  job_count: number;
  next_action: NextAction;
}

export interface DoctorCheck {
  id: string;
  label: string;
  ok: boolean;
  fix: string | null;
  /** Why an installed package does not load, for example a missing system library. */
  detail?: string | null;
  license: string;
}

/** Which GPU runtime the installed PyTorch drives. `rocm` is AMD, `cuda` is NVIDIA. */
export interface AcceleratorInfo {
  backend: "cuda" | "rocm" | "none";
  torch_build: "cuda" | "rocm" | "cpu";
  device_available: boolean;
  device_name: string | null;
  hip_version: string | null;
  cuda_version: string | null;
}

export interface Doctor {
  checks: DoctorCheck[];
  all_ok: boolean;
  cuda_available: boolean | null;
  /** Absent on servers that predate device reporting, null when PyTorch is not installed. */
  accelerator?: AcceleratorInfo | null;
}

export interface Measurement {
  value: number;
  runs: number;
  capability: string;
}

export type MeasurementRole =
  | "fem_seconds"
  | "retrain_seconds"
  | "lora_adapt_seconds"
  | "inference_seconds";

export type Measurements = Record<MeasurementRole, Measurement | null>;

export interface ReuseCosts {
  fem_seconds: number;
  inference_seconds: number;
  lora_adapt_seconds: number;
  retrain_seconds: number;
  recalibration_cases: number;
  lora_rollback_probability: number;
  /** Fraction of served predictions their check sends back to FEM (0 to 1). */
  fem_fallback_rate: number;
}

export interface ReuseDecision {
  option: string;
  reason: string;
  expected_queries: number;
  option_seconds: Record<string, number>;
  break_even_queries: Record<string, number | null>;
}

export interface ReuseCurves {
  queries: number[];
  series: Record<string, number[]>;
  winner: string[];
  decision: ReuseDecision;
}

export interface FaceGroup {
  face_tag: string;
  area_mm2: number;
  triangle_indices: number[];
  /** Newer previews also carry these; older ones are labelled from the bounding box sides. */
  centroid_mm?: number[];
  normal_mm?: number[];
  kind?: string;
  /** What a face found on a skin is, such as "hole 10.15 mm". */
  label?: string;
}

export interface PreviewMesh {
  nodes_mm: number[][];
  triangles: number[][];
  face_groups: FaceGroup[];
  /** Face tags by the side of the bounding box they lie on (x_min, x_max, ...). */
  bbox_classification?: Record<string, string[]>;
  geometry_id?: string;
  node_count: number;
  cell_count: number;
  /** What to know about how the file was read, such as that it held only a skin. */
  notes?: string[];
}

/** A surface inside a part, such as the one around its crack. */
export interface InnerSurface {
  nodes_mm: number[][];
  triangles: number[][];
  /** How far each of its points moves with the part. */
  displacement_mm?: number[][];
}

export interface BriefRow {
  path: string;
  workspace: string;
  /** `drifted`: the supports or loads were changed elsewhere after the brief was saved. */
  status: "present" | "drifted" | "stale";
  face_count: number;
  material: string | null;
  safety_factor_target: number | null;
  mtime: number;
}

export interface PartCheckRow {
  path: string;
  workspace: string;
  verdict: PartVerdict | null;
  receipt_sha256: string | null;
  mtime: number;
}

export interface ContractRow {
  path: string;
  workspace: string;
  title: string;
  revision: number;
  requirement_count: number;
  contract_sha256: string | null;
  /** The saved closure names this very contract. */
  closed: boolean;
  mtime: number;
}

export interface RankingRow {
  path: string;
  workspace: string;
  n_candidates: number | null;
  certified_parts: number | null;
  best_candidate_id: string | null;
  receipt_sha256: string | null;
  mtime: number;
}

/** A candidate that was checked takes a part verdict; the other two say why it was not. */
export type CandidateVerdict = PartVerdict | "UNMATCHED" | "SKIPPED";
export type CandidateSource = "current" | "family" | "step";
export type CandidateRankBy = "lightest" | "safety_factor" | "sf_per_volume";

export interface CandidateRow {
  rank: number | null;
  candidate_id: string;
  label: string;
  source: CandidateSource;
  verdict: CandidateVerdict;
  reasons: string[];
  parameters: Record<string, number>;
  step_file: string | null;
  n_faces: number;
  face_kind_counts: Record<string, number>;
  analytic_face_ratio: number | null;
  volume_mm3: number | null;
  mass_g: number | null;
  n_dofs: number;
  clamped_faces: string[];
  loaded_faces: string[];
  mesh_id: string;
  safety_factor: number | null;
  held_out_min_sf: number | null;
  peak_von_mises_mpa: number | null;
  /** Absent in rankings made before the peak was followed. */
  peak_status?: PeakStatus;
  /** Only when the brief says how often the load comes. Null beside `never_cracks`: no limit. */
  cycles_until_crack?: number | null;
  never_cracks?: boolean;
  /** Whether the supports and loads were found where they are on your part, or by the side they are on. */
  matched_by?: "place" | "side";
  sf_per_cm3: number | null;
  hotspot_face: string | null;
  hotspot_on_support: boolean;
  certificate_passed: boolean | null;
  verification_tier: string | null;
  receipt_sha256: string | null;
  fem_solves: number;
  warnings: string[];
}

export interface RankingSummary {
  n_candidates: number;
  verdict_counts: Partial<Record<CandidateVerdict, number>>;
  fem_solves: number;
  certified_parts: number;
  certified_parts_per_solve: number | null;
  solves_per_certified_part: number | null;
  best_candidate_id: string | null;
  held_out_run: boolean;
  time_limited: boolean;
}

/** One side of a pocket, or one of its round corners, up to where it ends. */
export interface PocketEdge {
  to: [number, number];
  arc: boolean;
}

/** What design.lighten_part_3d cut into the part, in the plane across each wall. */
export interface LightenDoc {
  min_wall_mm: number;
  cutter_radius_mm: number;
  removable_pct: number;
  search_solves: number;
  notes: string[];
  walls: { axis: Axis; faces: [string, string]; thickness_mm: number; outline_mm: [number, number][][] }[];
  versions: {
    candidate_id: string;
    asked_pct: number;
    removed_pct: number;
    /** From the exact solves of this version and of the part. Absent when one was not solved. */
    times_softer?: number;
    pockets: { wall: number; depth_mm: number; area_mm2: number; outline_mm: PocketEdge[] }[];
  }[];
}

/** How design.reshape_part_3d moved the flat faces of the part. Inwards is negative. */
export interface ReshapeDoc {
  workspace_dir: string;
  geometry_id: string;
  safety_factor_target: number;
  safety_factor_found_now: number;
  search_solves: number;
  notes: string[];
  faces: { face: string; normal: number[]; behind_mm: number; inwards_mm: number; outwards_mm: number }[];
  /** Faces that could not move, each with the reason. */
  left_out: Record<string, string>;
  versions: {
    candidate_id: string;
    aim: number;
    expected_safety_factor: number;
    volume_change_pct: number;
    moves: { face: string; by_mm: number }[];
  }[];
}

export interface RankingDoc {
  schema: string;
  rank_by: CandidateRankBy;
  held_out: boolean;
  requirement: PartCheckDoc["requirement"];
  material: { name: string; youngs_modulus_mpa: number; poisson_ratio: number; density_g_per_cm3: number };
  selectors: {
    clamped_sides: string[];
    loads: { side: string; force_n: number[] | null; pressure_mpa: number | null }[];
  } | null;
  mesh_size_mm: number;
  candidates: CandidateRow[];
  summary: RankingSummary;
  warnings: string[];
  receipt_sha256: string;
  lighten?: LightenDoc;
  reshape?: ReshapeDoc;
  ranking_path?: string;
  csv_path?: string;
  workspace_dir?: string;
}

/** UNPROVEN: the model cannot tell, most often because an inner corner is drawn without a radius. */
export type PartVerdict = "PASS" | "NEAR_MISS" | "UNPROVEN" | "FAIL" | "REFUSED";
export type FaceRoleName = "clamped" | "supported" | "loaded";

export interface MaterialPreset {
  name: string;
  youngs_modulus_mpa: number;
  poisson_ratio: number;
  density_g_per_cm3: number;
  allowable_von_mises_mpa: number;
}

export interface BriefFaceDoc {
  face_tag: string;
  role: FaceRoleName;
  force_n: number[] | null;
  pressure_mpa: number | null;
  /** Directions a supported face holds (a pin or a roller); absent for other roles. */
  fixed?: Axis[];
  /** A pin or bolt in this hole gives the force; absent otherwise. */
  pin?: boolean;
}

export type Axis = "x" | "y" | "z";

/** How often the load of a brief comes, and what the material takes that often. */
export interface LoadCyclesDoc {
  planned_cycles: number;
  /** Lowest load of a cycle over the highest. */
  load_ratio: number;
  /** The peak stress with which a crack starts after the planned cycles. */
  bearable_mpa: number;
  sn_curve: { ultimate_tensile_mpa: number; source: string };
  /** What was stated about the material. The rest of the curve follows from it. */
  given: {
    alloy_family?: "steel" | "aluminium" | "titanium";
    ultimate_tensile_mpa?: number;
    fatigue_strength_coeff_mpa?: number;
    fatigue_strength_exp?: number;
    endurance_limit_mpa?: number;
  };
}

export interface DesignBriefDoc {
  schema: string;
  geometry_id: string;
  faces: BriefFaceDoc[];
  material: MaterialPreset;
  safety_factor_target: number;
  /** Absent when the load comes a few times only. */
  load_cycles?: LoadCyclesDoc;
  derived_tractions_mpa?: Record<string, number[]>;
  brief_sha256: string;
}

/** Where a static solve started, and what became of the starts it did not use. */
export interface SolveStart {
  from: "trained_model" | "earlier_solution" | "undeformed_part";
  not_used: string[];
  repeated_from_undeformed_part: boolean;
  iterations_lost?: number;
  model_sha256?: string;
  median_cold_iterations?: number | null;
  outside_training?: string[];
  model_does_not_fit?: string;
}

export interface PartCheckScenario {
  name: "nominal" | "overload" | "direction_shift";
  load_factor: number;
  shift_deg: number;
  converged: boolean;
  reason: string;
  peak_von_mises_mpa: number | null;
  stress_for_sf_mpa: number | null;
  safety_factor: number | null;
  min_det_f: number | null;
  max_displacement_mm: number | null;
  /** Only when the solver had been taught the part. */
  start?: SolveStart | null;
  /** Only when the brief says how often the load comes. Null beside `never_cracks`: no limit. */
  cycles_until_crack?: number | null;
  never_cracks?: boolean;
  /** Only when a pin loads a hole and the load comes again. */
  pin_hole?: PinHoleDoc;
}

/** The crack that grows at a hole that a pin rubs. */
export interface PinHoleDoc {
  face_tag: string;
  /** Load cycles from growth alone; null when the crack does not grow. */
  cycles_lower_bound: number | null;
  /** Whether `cycles_until_crack` is that number and not the one of the S-N curve. */
  sets_the_count: boolean;
  load_factor_for_planned: number;
}

/** Edges of the part where the stress of the model rises without end, left out of the peak. */
export interface PeakAside {
  kind: "sharp_corner" | "support_edge" | "load_edge";
  faces: string[];
  within_mm: number;
  angle_deg: number | null;
  xyz_mm: number[] | null;
  /** The highest stress there on each mesh. */
  stress_mpa: number[];
}

export type PeakStatus = "HOLDS" | "STILL_CHANGES" | "NOT_CHECKED";

/** An inner corner that is drawn without a radius, and the one it needs to carry the loads. */
export interface SharpCornerDoc {
  faces: string[];
  angle_deg: number;
  xyz_mm: number[];
  element_size_mm: number;
  stress_mpa: Record<string, number>;
  radius_mm: number;
}

/** What became of the design brief when a part was replaced by a changed version of it. */
export type ImportedBrief =
  | { status: "none" }
  | { status: "carried"; faces: Record<string, string[]>; warnings?: string[] }
  | { status: "lost"; reason: string };

/** The peak stress followed onto finer meshes. */
export interface PeakStressDoc {
  status: PeakStatus;
  stopped: string | null;
  change: number | null;
  may_still_rise_by: number;
  meshed_from: "cad_file" | "cut_elements" | "none";
  on_meshes: { nodes: number; element_size_mm: number; stress_mpa: number; xyz_mm: number[] }[];
  set_aside: PeakAside[];
}

export interface FaceSensitivityRow {
  face_tag: string;
  area_mm2: number;
  d_peak_vm_mpa_per_mm: number;
  d_mass_g_per_mm: number;
  recommended_action: string;
  priority_rank: number;
}

export type EvidenceStatus = "SHOWN" | "PARTLY" | "AGAINST" | "NONE";

/** The evidence of a project by the credibility factors of ASME V&V 40, for each statement that rests on it. */
export interface CredibilityTableDoc {
  standard: string;
  claims: { id: string; text: string; result: string; found: string | null }[];
  factors: {
    id: string;
    name: string;
    group: string;
    asks: string;
    status: Record<string, EvidenceStatus>;
    evidence: { claims: string[]; status: EvidenceStatus; text: string; source: string | null }[];
    next: { text: string; capability: string | null } | null;
  }[];
  reading: string;
  /** Each file with the hash it states about itself; a part check with its receipt. */
  files: { path: string; sha256: string }[];
  scope: string;
}

export interface PartCheckDoc {
  schema: string;
  verdict: PartVerdict;
  reasons: string[];
  warnings: string[];
  requirement: {
    allowable_von_mises_mpa: number;
    safety_factor_target: number;
    overload_factor: number;
    direction_shift_deg: number;
    held_out_margin: number;
    near_miss_floor: number;
    /** Smallest radius the real part has where the file draws a sharp inner corner. Absent in older reports. */
    corner_radius_mm?: number;
    /** The peak stress at which the safety factor is 1, when the load comes again and again. */
    limit_mpa?: number;
    load_cycles?: LoadCyclesDoc;
  };
  material: { youngs_modulus_mpa: number; poisson_ratio: number; model: string; stress_basis: string };
  part: {
    n_cells: number;
    cell_type: string;
    dof_count: number;
    volume_mm3: number;
    mass_g: number;
    clamped_faces: string[];
    loaded_faces: string[];
  };
  tier0: Record<string, { ok?: boolean; passed?: boolean; reason?: string }>;
  tier1_25: {
    passed_tolerance: boolean;
    bound: { relative_half_width: number | null; reason: string };
    /** Measured equilibrium of the stress behind the upper side; absent in reports made before it was measured. */
    static_admissibility?: { admissible: boolean; relative_neumann_violation: number; relative_equilibrium_violation: number } | null;
    /**
     * How the stress behind the upper side was obtained: built in exact balance with the loads
     * ("equilibrated"), a nodal recovery ("recovered") or supplied ("external"), and why a balanced one
     * was not built. Absent in reports made before it was built.
     */
    dual_stress?: { method: "equilibrated" | "recovered" | "external"; note: string | null } | null;
  } | null;
  scenarios: PartCheckScenario[];
  /** Absent in reports made before the peak was followed. */
  peak_stress?: PeakStressDoc;
  /** The one that needs the largest radius first. Absent in older reports. */
  sharp_corners?: SharpCornerDoc[];
  hotspot: { face_tag: string; on_clamped_face: boolean; on_loaded_face: boolean } | null;
  sensitivities:
    | { skipped: string }
    | { candidate_faces: string[]; face_sensitivities: FaceSensitivityRow[]; note: string }
    | null;
  claim: { verification_tier: string; experimental_validation_tier: string; scope: string };
  fem_solves_executed: number;
  receipt_sha256: string;
  passport_sha256: string;
  credibility_passport?: Record<string, unknown>;
  workspace_dir?: string;
  report_path?: string;
  passport_path?: string;
  fields_npz?: string;
}

export interface FieldArray {
  shape: number[];
  min: number;
  max: number;
  data: number[];
}

export interface FieldSet {
  path: string;
  fields: Record<string, FieldArray>;
}

export interface ProjectFile {
  path: string;
  bytes: number;
  mtime: number;
}

export interface SessionInfo {
  session_id: string;
  snapshot: { metadata: SessionMetadata };
  budget: Record<string, unknown>;
  busy_job: string | null;
}

export interface SessionMetadata {
  active_material_artifact: string | null;
  active_material_model: string | null;
  active_material_admitted: boolean | null;
  active_parametric_bundle_3d: string | null;
  fem_solves_used: number;
  fem_solves_remaining: number;
  max_fem_solves: number;
  training_epochs_used: number;
  training_epochs_remaining: number;
  max_training_epochs: number;
  [key: string]: unknown;
}

export interface ParametricBundle {
  schema: string;
  bundle_hash: string;
  claim_level: string;
  train_count: number;
  training_mode: string;
  spec: {
    name: string;
    template_name: string;
    unit: string;
    parameters: { name: string; lower: number; upper: number; initial: number; unit: string }[];
    fixed_constants: Record<string, number>;
  };
  physics: { youngs_modulus_mpa: number; poisson_ratio: number; material_model?: string };
  ood_detector: { threshold: number };
  /** Designs added on purpose when it was trained (for example red-team counterexamples); absent when none. */
  extra_designs?: Record<string, number>[];
  /** The settings it was trained with; absent in bundles saved before they were recorded. */
  training?: { epochs: number; use_fem_supervision: boolean; seed: number; [key: string]: unknown };
  /** The bundle it was retrained from (base_bundle_dir); absent for a first training. */
  retrained_from?: { bundle_dir: string; bundle_hash: string };
}

/** qualification.json: what a parametric 3D bundle earned against held-out FEM solves. */
export interface ParametricQualification {
  schema: string;
  bundle_hash: string;
  passed: boolean;
  granted_claim_level: string;
  holdout_count: number;
  ood_probe_count: number;
  ood_refusal_rate: number;
  /** null when a held-out design could not be evaluated at all. */
  mean_displacement_rel_l2: number | null;
  max_displacement_rel_l2: number | null;
  mean_error_limit?: number;
  /** The solver the surrogate was compared with. Absent in reports written before it was recorded. */
  reference_solver?: ReferenceSolverRecord;
  /** Errors of scalar results in their own units, on the same held-out designs. */
  physical_unit_errors?: Record<string, PhysicalUnitError>;
  /** Limit on the worst peak-stress error when it was gated too; absent when only measured. */
  peak_stress_error_limit?: number;
  reason: string;
}

/** Mean, p90 and worst error of one scalar result (for example the peak stress) over held-out designs. */
export interface PhysicalUnitError {
  qoi_name: string;
  unit: string;
  sample_count: number;
  mean_abs_error: number;
  p90_abs_error: number;
  max_abs_error: number;
  mean_rel_error: number;
  max_rel_error: number;
}

/** discretization_check.json: how a 3D bundle and its FEM reference behave when the same designs are remeshed. */
export interface DiscretizationMesh {
  scale: number;
  mesh_size_mm: number;
  node_count: number;
  fem: { converged: boolean; error: string | null };
  surrogate: { accepted: boolean | null; reason: string };
  field_relative_l2: {
    surrogate_vs_same_mesh_fem: number | null;
    surrogate_vs_finest_fem: number | null;
    fem_vs_finest_fem: number | null;
  };
}

export type DiscretizationVerdict = "MESH_STABLE" | "MESH_SENSITIVE" | "REFERENCE_NOT_CONVERGED" | "INCOMPLETE";

export interface ParametricDiscretization {
  schema: string;
  bundle_hash: string;
  spec_mesh_size_mm: number;
  verdict: DiscretizationVerdict;
  passed: boolean;
  findings: string[];
  summary: {
    design_count: number;
    tested_mesh_sizes_mm: number[];
    worst_surrogate_error: number | null;
    worst_surrogate_spread: number | null;
    worst_reference_drift_at_spec_mesh: number | null;
    designs_where_reference_noise_exceeds_surrogate_error: number;
  };
  designs: { instance_id: string; meshes: DiscretizationMesh[] }[];
  /** The solver that produced the reference solutions. Absent only in reports written before it was recorded. */
  reference_solver?: ReferenceSolverRecord;
  scope: string;
}

/** red_team.json: a budgeted search for designs where a 3D surrogate disagrees with exact FEM. */
export type RedTeamVerdict = "COUNTEREXAMPLES_FOUND" | "NONE_FOUND" | "INCOMPLETE";

export interface RedTeamErrors {
  displacement_field_rel_l2: number | null;
  peak_von_mises_rel: number | null;
  max_displacement_rel: number | null;
}

export interface RedTeamProbe {
  index: number;
  origin: "corner" | "screen" | "local" | "proposed" | "lineage";
  why: string;
  /** The bundle this one was retrained from refused this design. */
  base_refused?: boolean;
  parameters: Record<string, number>;
  normalized: number[];
  surrogate: {
    max_displacement_mm: number | null;
    peak_von_mises_mpa: number | null;
    ood_distance: number;
    ood_threshold: number;
  };
  fem: { solved: boolean; max_displacement_mm?: number | null; peak_von_mises_mpa?: number | null; reason: string | null };
  errors: RedTeamErrors | null;
  score: number | null;
  worst_quantity?: keyof RedTeamErrors | null;
  status: "COUNTEREXAMPLE" | "WITHIN_TOLERANCE" | "REFERENCE_FAILED" | "NOT_COMPARED";
  counterexample_id?: string;
  /** Kept from an earlier search of the same bundle; not solved again by this one. */
  carried?: boolean;
}

export interface RedTeamCounterexample {
  id: string;
  sha256: string;
  parameters: Record<string, number>;
  errors: RedTeamErrors;
  score: number;
  worst_quantity: keyof RedTeamErrors | null;
}

export interface RedTeamFence {
  counterexample_id: string;
  counterexample_sha256: string;
  lower: Record<string, number>;
  upper: Record<string, number>;
  score: number;
  claim_level: "NOT_VERIFIED";
}

export interface ParametricRedTeam {
  schema: string;
  bundle_hash: string;
  verdict: RedTeamVerdict;
  config: {
    fem_budget: number;
    screen_count: number;
    seed: number;
    tolerances: Record<keyof RedTeamErrors, number>;
    fence_half_width: number;
    proposed_designs: Record<string, number>[];
  };
  envelope: { name: string; lower: number; upper: number; unit: string }[];
  screen: { screened: number; accepted: number; refused: number; unbuildable: number };
  probes: RedTeamProbe[];
  counterexamples: RedTeamCounterexample[];
  fences: RedTeamFence[];
  summary: {
    probes: number;
    probes_solved: number;
    reference_failures?: number;
    not_compared?: number;
    fem_budget?: number;
    counterexamples: number;
    new_counterexamples?: number;
    /** Counterexamples kept from an earlier search of the same bundle. */
    carried_counterexamples?: number;
    /** Probes kept from an earlier search of the same bundle (not solved again). */
    carried_probes?: number;
    /** The search stopped before the call's time limit; running it again continues. */
    stopped_at_time_limit?: boolean;
    seconds_per_solve?: number | null;
    worst_field_error: number | null;
    worst_peak_stress_error: number | null;
    worst_displacement_error: number | null;
    qualification_mean_field_error?: number;
    qualification_holdout_count?: number;
    /** For a retrained surrogate: what the search re-checked from the bundle it came from. */
    lineage?: RedTeamLineage;
  };
  findings: string[];
  claim_effect: string;
  reference_solver?: ReferenceSolverRecord;
  scope: string;
  /** SHA-256 of the report without this field; the server refuses a file that does not match. */
  report_sha256?: string;
}

/** A retrained surrogate's search: the base bundle's counterexamples checked again, and the OOD limit change. */
export interface RedTeamLineage {
  base_bundle_hash: string;
  base_available: boolean;
  base_report_available: boolean;
  /** Why the base or its report could not be used; null when both were. */
  note: string | null;
  base_ood_threshold: number | null;
  ood_threshold: number;
  base_counterexamples_rechecked: {
    base_counterexample_id: string;
    status: string;
    score: number | null;
    probe_index: number | null;
  }[];
  base_counterexamples_not_answered: { id: string; reason: string }[];
  /** Screened designs the base refused and this surrogate answers; null when the base was not available. */
  newly_answered_screened: number | null;
  newly_answered_probed: number;
  newly_answered_wrong: number;
}

/** Which solver produced the reference solutions behind a claim, as the qualification report records it. */
export interface ReferenceSolverRecord {
  id: string;
  label: string;
  kind: "in-house" | "external";
  version: string | null;
  /** True when a different program than the one that shaped the surrogate produced the reference. */
  independent_of_training_solver: boolean;
  warm_start: boolean;
}

/** One reference solver as this machine sees it: usable, missing, or without an adapter that can be trusted. */
export interface ReferenceSolver {
  id: string;
  label: string;
  kind: "in-house" | "external";
  status: "ready" | "not_installed" | "not_supported";
  selectable: boolean;
  installed: boolean;
  version: string | null;
  executable_path: string | null;
  independent_of_training_solver: boolean;
  license: string;
  summary: string;
  reason: string | null;
  how_to_enable: string;
}

export interface ReferenceSolverList {
  selected: string;
  default: string;
  solvers: ReferenceSolver[];
}

export interface OodReport {
  status: string;
  accepted: boolean;
  mahalanobis_distance: number;
  threshold: number;
  reason: string;
}

export interface ParametricPrediction {
  parameters: Record<string, number>;
  mode: "fast" | "certified" | "exact";
  accepted: boolean;
  ood_report: OodReport;
  volume_mm3: number | null;
  max_displacement_mm: number | null;
  /** Largest von Mises stress at the mesh nodes (recovered from the elements). */
  peak_von_mises_mpa: number | null;
  /**
   * Largest von Mises stress at the Gauss points, where the elements compute it.
   * Qualification and the red team compare this one with FEM.
   */
  quadrature_peak_von_mises_mpa?: number | null;
  compliance_n_mm: number | null;
  min_det_f: number | null;
  displacement_rel_l2_error: number | null;
  wall_time_s: number;
  claim_level: string;
  serving_path: string;
  escalated: boolean;
  reason: string;
  trust_receipt_sha256: string | null;
  trust_receipt?: Record<string, unknown> | null;
  /** Present when an external program ran the FEM solve (the built-in solver leaves it out). */
  reference_solver?: ReferenceSolverRecord;
  /** The claim this design may carry: the qualification claim, lowered inside a red-team fence. */
  earned_claim_level?: string;
  /** The red-team fence that holds this design, when one does. */
  red_team_fence?: RedTeamFence | null;
  /** Certified mode: the answer's own linearised error estimates (one DWR adjoint per quantity). */
  dwr_3d?: DwrCheck3D;
  /** Certified mode: the relative error an estimate may reach before the answer falls back to FEM. */
  error_tolerance?: number;
  /** Where the tolerance came from: set for this call, the bundle's red team, or the shared default. */
  error_tolerance_source?: "argument" | "red_team" | "default";
  /** Why the checked answer needed FEM (present even when the fallback was switched off). */
  escalation_reason?: string;
  /** Calibrated error bands of the surrogate's answer, or why there are none. */
  error_bands?: PredictionErrorBands;
}

/** One quantity's split-conformal interval around the surrogate's answer. */
export interface QuantityBand {
  unit: string;
  predicted: number;
  lower: number;
  upper: number;
  /** One-sided: the value the true one stays below at the same coverage. */
  conservative_upper: number;
}

/** One half-width for a whole field: every node of the part at once. */
export interface FieldBandAtAnswer {
  unit: string;
  predicted_peak: number;
  half_width: number;
  fraction_of_peak: number;
  nominal_coverage: number;
  sample_count: number;
}

export type PredictionErrorBands =
  | { available: false; reason: string }
  | {
      available: true;
      nominal_coverage: number;
      design_count: number;
      bands_sha256: string;
      reference_solver?: ReferenceSolverRecord;
      quantities: Record<string, QuantityBand>;
      fields: Record<string, FieldBandAtAnswer>;
      scope: string;
    };

/** error_bands.json beside a parametric bundle (surrogate.calibrate_bands_3d). */
export interface ParametricErrorBands {
  schema: string;
  bundle_hash: string;
  alpha: number;
  nominal_coverage: number;
  design_count: number;
  refused_design_count: number;
  reference_solver?: ReferenceSolverRecord;
  field_bands: Record<string, { unit: string; fraction_of_peak: number; sample_count: number; nominal_coverage: number }>;
  worst_field_errors: Record<string, number>;
  bands_sha256: string;
  scope: string;
}

export interface DwrEstimate3D {
  qoi_name: string;
  unit: string;
  verdict: string;
  qoi_value: number | null;
  relative_dwr_estimate: number | null;
  corrected_qoi_value: number | null;
}

export interface DwrCheck3D {
  verdict: string;
  one_step_disp_rel_l2: number | null;
  estimates: DwrEstimate3D[];
  should_escalate: boolean;
  escalation_tolerance: number | null;
  worst_relative_estimate?: number | null;
  worst_quantity?: string | null;
  reason: string;
}

export interface MaterialIdentification {
  claim_level: string;
  inference_ms: number;
  theta_size: number;
  theta_sha256: string;
  checks: {
    stress_free_reference_max_abs_mpa: number;
    objectivity_rel_error: number;
    all_finite: boolean;
  };
  uniaxial_response: { stretch: number[]; nominal_stress_mpa: number[] };
  material_state_path?: string;
  epistemic_note: string;
}

export type UmatTarget = "abaqus" | "calculix";

export interface UmatParity {
  status: "verified" | "failed" | "not_run";
  reason?: string;
  target?: UmatTarget;
  n_points?: number;
  max_relative_stress_error?: number;
  max_relative_tangent_error?: number;
  max_relative_tangent_asymmetry?: number;
  /** calculix target only: the corotational stress and tangent must not change when the body is rotated. */
  max_relative_objectivity_error?: number;
  objectivity_tolerance?: number;
  stress_tolerance?: number;
  tangent_tolerance?: number;
  cutback_at_inadmissible_deformation?: boolean;
  compiler?: string;
  scope: string;
}

export interface UmatExportResult {
  name: string;
  target?: UmatTarget;
  model_name: string;
  material_content_hash: string;
  invariant_basis: string;
  hidden_dims: number[];
  source_sha256: string;
  output_dir: string;
  files: string[];
  conventions: Record<string, string | number>;
  parity: UmatParity;
  scope: string;
}

export interface LedgerEntry {
  index: number;
  capability: string;
  ok: boolean;
  dry_run: boolean;
  error_code: string | null;
  timestamp_utc: string;
  wall_time_s: number;
  receipt_sha256: string | null;
  entry_sha256: string;
  arguments: Record<string, unknown>;
  /** Arguments the capability filled in from project state, such as the reference solver. */
  resolved_arguments?: Record<string, unknown>;
  artifact_paths: string[];
  /** Who made the call (the Workbench, an agent over MCP, the CLI). Absent on older entries. */
  client?: RunClient;
  /** SHA-256 of the result the harness kept for this call. Absent when none was kept. */
  result_sha256?: string;
  /** Files the call read, hashed before it ran. Absent on entries from before file hashes. */
  used_files?: HashedFile[];
  /** False when the capability does not declare what it reads, so an empty `used_files` proves nothing. */
  inputs_declared?: boolean;
  /** Files the call wrote, hashed after it ran. Absent on entries from before file hashes. */
  generated_files?: HashedFile[];
}

export interface HashedFile {
  path: string;
  /** Null when the file was too large or could not be read; `not_hashed` says why. */
  sha256: string | null;
  bytes: number;
  kind?: string;
  /** A folder hashed as the sorted list of its files with their hashes. */
  tree?: boolean;
  not_hashed?: string;
}

export interface LineageRun {
  entry_sha256: string;
  index: number;
  capability: string;
  timestamp_utc: string;
  ok: boolean;
  client: string;
  receipt_sha256: string | null;
}

export interface LineageSignoff {
  verdict: string;
  reviewer_id: string;
  reviewer_role: string;
  artifact_id: string;
  timestamp_utc: string;
  signature_sha256: string | null;
}

export interface LineageVersion {
  sha256: string;
  bytes: number;
  tree: boolean;
  made_by: LineageRun | null;
  inputs: { path: string; sha256: string; kind: string | null }[];
  used_by: LineageRun[];
  used_by_count: number;
  signoffs: LineageSignoff[];
}

export type LineageStatus =
  | "current"
  | "older_version"
  | "changed_outside_a_run"
  | "missing"
  | "unhashed"
  | "not_hashed"
  | "unreadable";

export interface LineageFile {
  path: string;
  kind: string | null;
  status: LineageStatus;
  disk_sha256: string | null;
  disk_bytes: number | null;
  not_hashed: string | null;
  /** Newest first. */
  versions: LineageVersion[];
  unhashed_runs: LineageRun[];
}

export interface LineageLedger {
  kind: "harness" | "audit";
  path: string;
  entries: number;
  chain_intact: boolean;
  errors: string[];
}

/** One node of the PROV-O graph: a file version (`prov:Entity`), a run or sign-off (`prov:Activity`) or an agent. */
export interface ProvNode {
  "@id": string;
  "@type": string | string[];
  label?: string;
  atLocation?: string[];
  used?: string[];
  wasGeneratedBy?: string;
  /** Later runs that wrote the same bytes again, oldest first. Absent when there are none. */
  writtenAgainBy?: string[];
  wasRevisionOf?: string;
  wasAssociatedWith?: string;
  endedAtTime?: string;
  "fm:sha256"?: string;
  "fm:bytes"?: number;
  "fm:kind"?: string;
  "fm:tree"?: boolean;
  "fm:capability"?: string;
  "fm:ledgerIndex"?: number;
  "fm:ok"?: boolean;
  "fm:errorCode"?: string;
  "fm:receiptSha256"?: string;
  /** False when the capability does not declare which files it reads; absent on older entries. */
  "fm:inputsDeclared"?: boolean;
  "fm:verdict"?: string;
  /** What a sign-off names: the project path it was given for, or any other name. */
  "fm:subject"?: string;
  /** The ledger a sign-off is recorded in. */
  "fm:ledger"?: string;
  "fm:role"?: string;
  "fm:trustReceiptSha256"?: string;
}

export interface Lineage {
  schema: string;
  summary: {
    runs: number;
    runs_with_file_hashes: number;
    file_versions: number;
    files: number;
    files_listed: number;
    audit_events: number;
    signoffs: number;
    changed_outside_a_run: number;
  };
  ledgers: LineageLedger[];
  files: LineageFile[];
  /** The W3C PROV-O graph (JSON-LD) of the same facts. */
  jsonld: { "@context": Record<string, unknown>; "@graph": ProvNode[]; [key: string]: unknown };
  scope: string;
}

export interface RunClient {
  /** "workbench", "mcp" or "cli". */
  kind: string;
  /** The MCP client's own name and version, from its initialize request. */
  name?: string;
  version?: string;
}

/** Who ran a call, as a person reads it. Entries from before clients were recorded are "unrecorded". */
export type RunOrigin = "workbench" | "agent" | "cli" | "unrecorded";

/** One successful run of the project, from any client. */
export interface RunSummary {
  entry_sha256: string;
  index: number;
  timestamp_utc: string;
  capability: string;
  session_id: string;
  origin: RunOrigin;
  client: RunClient | null;
  arguments: Record<string, unknown>;
  receipt_sha256: string | null;
  artifact_paths: string[];
  wall_time_s: number;
  /** Whether the harness kept this run's result, so it can be shown. */
  result_available: boolean;
}

export interface RunList {
  schema: string;
  runs: RunSummary[];
}

export interface RunDetail extends RunSummary {
  /** verified: the stored result hashes to what the ledger recorded; changed: it does not and is withheld. */
  result_status: "verified" | "changed" | "missing" | "not_kept";
  result: Record<string, unknown> | null;
}

export interface LedgerPage {
  total: number;
  offset: number;
  entries: LedgerEntry[];
}

export interface LedgerVerify {
  ok: boolean;
  errors: string[];
  /** Lines where an older FormaMech started a new chain for a new session. */
  restarts?: number[];
  /** The last counts of the later checks of each set of error bands, oldest bands first. */
  band_checks?: (BandCheckSummary & { bands_of: "other_loads" | "self_heating"; entry: number; timestamp_utc: string })[];
}

/** What solves after a set of error bands was measured say about it. */
export interface BandCheckSummary {
  bands_sha256: string;
  status: "NOT_CHECKED" | "NOTHING_AGAINST" | "CONFIRMED" | "BROKEN";
  coverage: number;
  checked: { range: number; asked: number };
  outside: { range: number; asked: number };
  more_to_confirm: number;
}

export interface ReceiptVerification {
  verified: boolean;
  errors: string[];
}
