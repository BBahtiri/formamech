export interface FmbFileEntry {
  sha256: string;
  bytes: number;
  media_type?: string;
}

export interface FmbManifestV2 {
  format: string;
  name: string;
  version: string;
  artifact_kind: string;
  created_utc: string;
  claim_level: string;
  experimental_validation_tier: string;
  identities?: Record<string, string>;
  files: Record<string, FmbFileEntry>;
  manifest_sha256: string;
}

export interface CredibilityPassportDoc {
  schema?: string;
  passport_id: string;
  artifact_name: string;
  artifact_version: string;
  passport_sha256: string;
  context_of_use: {
    intended_use: string;
    question_of_interest: string;
    operational_envelope: string;
    model_influence?: string;
    decision_consequence?: string;
    risk_tier?: string;
  };
  epistemic_posture: {
    numerical_claim_level: string;
    verification_tier: string;
    experimental_validation_tier: string;
    numerical_equals_experimental?: boolean;
    physical_validation_established?: boolean;
  };
  limitations?: string[];
  provenance_digests?: Record<string, string>;
  conformal?: {
    method: string;
    alpha: number;
    target_coverage?: number;
    empirical_coverage: number;
    mean_interval_width: number;
    unit: string;
    simultaneous_field_coverage?: boolean;
    beta_binomial_passed?: boolean;
  } | null;
  deterministic_cre?: {
    bound_regime: string;
    arithmetic_mode: string;
    qoi_name: string;
    unit: string;
    hypercircle_eta_upper: number;
    qoi_lower: number;
    qoi_upper: number;
    passed_tolerance: boolean;
    kantorovich_h_upper?: number | null;
  } | null;
  experimental_vv10?: {
    dataset_name: string;
    u_num: number;
    u_input: number;
    u_exp: number;
    u_val: number;
    comparison_error_e: number;
    blind_holdout_count: number;
    is_synthetic_only: boolean;
    passed: boolean;
  } | null;
}

export interface WebGpuParameterAxis {
  name: string;
  label: string;
  unit: string;
  min_value: number;
  max_value: number;
  default_value: number;
  step: number;
}

export interface WebGpuSensorOverlay {
  sensor_id: string;
  label: string;
  position_mm: [number, number, number];
  measured_value: number;
  unit: string;
  quantity?: string;
  uncertainty_plus_minus?: number;
}

export interface SurfaceFaceGroup {
  face_tag: string;
  triangle_indices: number[];
  area_mm2: number;
  centroid_mm: [number, number, number];
}

export interface WebGpuSceneDoc {
  schema: string;
  scene_id: string;
  title: string;
  subtitle: string;
  dataset_citation: string;
  nodes_mm: [number, number, number][];
  triangles: [number, number, number][];
  face_groups: SurfaceFaceGroup[];
  parameter_axes: WebGpuParameterAxis[];
  base_displacement_mm: [number, number, number][];
  mode_displacements_mm: [number, number, number][][];
  base_von_mises_mpa: number[];
  mode_von_mises_mpa: number[][];
  nfcp_radius_mpa: number;
  nfcp_sigma_scale: number[];
  nfcp_alpha: number;
  allowable_von_mises_mpa: number;
  sensor_overlays: WebGpuSensorOverlay[];
  cre_summary?: Record<string, unknown> | null;
  onnx_model_relpath?: string | null;
}

export interface WebGpuParityDoc {
  schema: string;
  evaluator_mode: string;
  fp32_max_rel_diff: number;
  fp16_max_rel_diff: number;
  fp32_passed: boolean;
  fp16_passed: boolean;
  passed: boolean;
  onnx_exported: boolean;
  report_sha256: string;
}

export type OverlayMode =
  | "von_mises"
  | "nfcp_upper"
  | "nfcp_width"
  | "displacement";

export type GpuBackendKind = "webgpu" | "webgl2" | "cpu-wasm";

export interface LoadedFmbBundle {
  sourceLabel: string;
  rawFiles: Record<string, Uint8Array>;
  manifest: FmbManifestV2;
  passport: CredibilityPassportDoc | null;
  scene: WebGpuSceneDoc;
  parity: WebGpuParityDoc | null;
  onnxBytes: Uint8Array | null;
}

export interface FileAuditEntry {
  relpath: string;
  expectedSha256: string;
  actualSha256: string;
  bytes: number;
  ok: boolean;
}

export interface ClientVerificationReport {
  verified: boolean;
  manifestDigestOk: boolean;
  passportDigestOk: boolean;
  epistemicOrthogonalityOk: boolean;
  allFilesOk: boolean;
  expectedManifestSha256: string;
  computedManifestSha256: string;
  expectedPassportSha256: string | null;
  computedPassportSha256: string | null;
  errors: string[];
  fileAudits: FileAuditEntry[];
}

export interface SensorEvaluation {
  sensor: WebGpuSensorOverlay;
  nearestNodeIndex: number;
  predictedNominal: number;
  certifiedLower: number;
  certifiedUpper: number;
  insideCertifiedBand: boolean;
  residualAbs: number;
}

export interface EvaluatedFieldState {
  displacementsMm: Float32Array;
  vonMisesMpa: Float32Array;
  nfcpLowerMpa: Float32Array;
  nfcpUpperMpa: Float32Array;
  nfcpHalfWidthMpa: Float32Array;
  dispMagMm: Float32Array;
  peakVonMisesMpa: number;
  peakNfcpUpperMpa: number;
  maxDispMm: number;
  meanHalfWidthMpa: number;
  safetyFactorNominal: number;
  safetyFactorCertified: number;
  structuralPassCertified: boolean;
  sensorEvaluations: SensorEvaluation[];
  latencyMs: number;
  backendLabel: string;
}

export interface ProbeReading {
  nodeIndex: number;
  positionMm: [number, number, number];
  vonMisesMpa: number;
  nfcpLowerMpa: number;
  nfcpUpperMpa: number;
  dispMagMm: number;
}
