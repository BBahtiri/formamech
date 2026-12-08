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

export interface Doctor {
  checks: DoctorCheck[];
  all_ok: boolean;
  cuda_available: boolean | null;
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
