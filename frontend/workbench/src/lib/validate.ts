/** Result shapes of the Validate capabilities, and the small calculations the page does on them. */

export interface GroundingDossier {
  sensor_kind: string;
  unit: string;
  experimental_validation_tier: string;
  numerical_claim_level: string;
  fitted_prior_scale_rho: number;
  calibration_specimen_ids: string[];
  holdout_specimen_ids: string[];
  raw_sim_holdout_rmse: number;
  grounded_holdout_rmse: number;
  raw_sim_holdout_r2: number;
  grounded_holdout_r2: number;
  bias_reduction_fraction: number;
  u_num: number;
  u_input: number;
  u_discrepancy: number;
  u_exp: number;
  u_val: number;
  validation_ratio: number;
  passed: boolean;
  reason: string;
}

export interface TestRecommendation {
  candidate_id: string;
  rank: number;
  utility_score: number;
  expected_info_gain: number;
  normalized_sim_eta: number;
  test_cost: number;
}

export interface TestPlan {
  backend_name: string;
  observed_count: number;
  eligible_candidate_count: number;
  refused_inadmissible_count: number;
  recommendations: TestRecommendation[];
  plan_hash?: string;
}

/** `validate.ground_surrogate_with_tests` returns the plan too when the file lists candidates. */
export interface GroundingResult {
  grounding_dossier: GroundingDossier;
  receipt_sha256: string;
  physical_test_plan?: TestPlan;
}

export interface CalibratedParameter {
  name: string;
  value: number;
  std_error: number;
  unit: string;
}

export interface Vv10Dossier {
  model_family: string;
  experimental_validation_tier: string;
  numerical_claim_level: string;
  calibrated_parameters: CalibratedParameter[];
  calibration_rmse_mpa: number;
  holdout_comparison_error_e_mpa: number;
  u_num_mpa: number;
  u_input_mpa: number;
  u_exp_mpa: number;
  u_val_mpa: number;
  validation_ratio: number;
  passed: boolean;
  calibration_specimen_ids: string[];
  holdout_specimen_ids: string[];
  reason: string;
}

export interface ScreeningFlag {
  sample_id: string;
  reason_code: string;
  metric_name: string;
  detail: string;
}

export interface ScreenedSample {
  sample_id: string;
  source_format: string;
  node_count: number;
  cell_count: number;
  field_names: string[];
  min_det_f: number | null;
  admissible: boolean;
  partition_role: string;
}

export interface ScreeningReport {
  state: string;
  total_samples: number;
  accepted_count: number;
  quarantined_count: number;
  flags: ScreeningFlag[];
  samples: ScreenedSample[];
}

export interface PicpCheck {
  check_id: string;
  status: string;
  detail: string;
}

export interface PicpEvaluation {
  total_count: number;
  covered_count: number;
  empirical_coverage: number;
  nominal_coverage: number;
  mean_half_width: number;
  baseline_split_cp_half_width: number;
  fallback_rate: number;
  unit: string;
}

export interface PicpResult {
  verdict: string;
  qualified: boolean;
  granted_claim_level: string;
  dossier_sha256: string;
  picp_holdout: PicpEvaluation;
  checks: PicpCheck[];
  epistemic_assurance: {
    "2_experimental_validation": { experimental_validation_tier: string; note: string };
  };
  amortization: {
    break_even_queries: number | null;
    /** Absent on servers that predate the fallback-aware break-even. */
    fem_fallback_rate?: number;
    breaks_even?: boolean;
  } | null;
}

/** Plain-language reading of an experimental validation tier. */
export function tierLabel(tier: string): { label: string; validated: boolean } {
  if (tier === "HOLDOUT_EXPERIMENTALLY_VALIDATED") return { label: "validated on blind physical holdouts", validated: true };
  if (tier === "UNVALIDATED") return { label: "not experimentally validated", validated: false };
  return { label: tier.toLowerCase().replace(/_/g, " "), validated: false };
}

/**
 * Small-strain Young's modulus implied by a calibrated incompressible hyperelastic model, E = 3 mu0.
 * It is a linear stand-in for the hyperelastic response near rest, so it is only offered for the
 * families whose initial shear modulus is known in closed form.
 */
export function linearEquivalentModulusMpa(d: Pick<Vv10Dossier, "model_family" | "calibrated_parameters">): number | null {
  const p = (name: string) => d.calibrated_parameters.find((x) => x.name === name)?.value;
  let mu0: number | undefined;
  if (d.model_family === "incompressible_neo_hookean") mu0 = p("mu");
  else if (d.model_family === "incompressible_mooney_rivlin") {
    const c10 = p("c10");
    const c01 = p("c01");
    mu0 = c10 === undefined || c01 === undefined ? undefined : 2 * (c10 + c01);
  } else if (d.model_family === "incompressible_yeoh") {
    const c10 = p("c10");
    mu0 = c10 === undefined ? undefined : 2 * c10;
  }
  return mu0 === undefined || !Number.isFinite(mu0) || mu0 <= 0 ? null : 3 * mu0;
}
