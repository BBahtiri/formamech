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
  result?: Envelope | null;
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

export interface PreviewMesh {
  nodes_mm: number[][];
  triangles: number[][];
  face_groups: { face_tag: string; area_mm2: number; triangle_indices: number[] }[];
  node_count: number;
  cell_count: number;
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
  physics: { youngs_modulus_mpa: number; poisson_ratio: number };
  ood_detector: { threshold: number };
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
  reason: string;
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
  peak_von_mises_mpa: number | null;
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

export interface UmatParity {
  status: "verified" | "failed" | "not_run";
  reason?: string;
  n_points?: number;
  max_relative_stress_error?: number;
  max_relative_tangent_error?: number;
  max_relative_tangent_asymmetry?: number;
  stress_tolerance?: number;
  tangent_tolerance?: number;
  cutback_at_inadmissible_deformation?: boolean;
  compiler?: string;
  scope: string;
}

export interface UmatExportResult {
  name: string;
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
}

export interface LedgerPage {
  total: number;
  offset: number;
  entries: LedgerEntry[];
}

export interface LedgerVerify {
  ok: boolean;
  errors: string[];
}

export interface ReceiptVerification {
  verified: boolean;
  errors: string[];
}
