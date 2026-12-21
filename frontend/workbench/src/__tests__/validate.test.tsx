import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import {
  GroundingView,
  PicpView,
  ScreeningView,
  TestPlanView,
  Vv10View,
  isGroundingResult,
  isScreeningReport,
} from "../components/ValidateResults";
import {
  linearEquivalentModulusMpa,
  tierLabel,
  type GroundingResult,
  type PicpResult,
  type ScreeningReport,
  type TestPlan,
  type Vv10Dossier,
} from "../lib/validate";

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

const grounding = (over: Partial<GroundingResult["grounding_dossier"]> = {}): GroundingResult => ({
  receipt_sha256: "ab".repeat(32),
  grounding_dossier: {
    sensor_kind: "load_cell_reaction",
    unit: "kN",
    experimental_validation_tier: "HOLDOUT_EXPERIMENTALLY_VALIDATED",
    numerical_claim_level: "NOT_VERIFIED",
    fitted_prior_scale_rho: 1.29,
    calibration_specimen_ids: ["a", "b", "c"],
    holdout_specimen_ids: ["d"],
    raw_sim_holdout_rmse: 1.3,
    grounded_holdout_rmse: 0.045,
    raw_sim_holdout_r2: 0.27,
    grounded_holdout_r2: 0.999,
    bias_reduction_fraction: 0.965,
    u_num: 0.01,
    u_input: 0,
    u_discrepancy: 0.037,
    u_exp: 0.05,
    u_val: 0.063,
    validation_ratio: 0.36,
    passed: true,
    reason: "ASME V&V 10 hybrid grounding passed",
    ...over,
  },
});

const dossier = (over: Partial<Vv10Dossier> = {}): Vv10Dossier => ({
  model_family: "incompressible_mooney_rivlin",
  experimental_validation_tier: "HOLDOUT_EXPERIMENTALLY_VALIDATED",
  numerical_claim_level: "NOT_VERIFIED",
  calibrated_parameters: [
    { name: "c10", value: 1.4, std_error: 0.008, unit: "MPa" },
    { name: "c01", value: 0.45, std_error: 0.006, unit: "MPa" },
  ],
  calibration_rmse_mpa: 0.014,
  holdout_comparison_error_e_mpa: 0.016,
  u_num_mpa: 0.05,
  u_input_mpa: 0.01,
  u_exp_mpa: 0.04,
  u_val_mpa: 0.065,
  validation_ratio: 0.125,
  passed: true,
  calibration_specimen_ids: ["a"],
  holdout_specimen_ids: ["b"],
  reason: "ASME V&V 10 passed",
  ...over,
});

describe("tier wording", () => {
  it("never calls an unvalidated tier validated", () => {
    expect(tierLabel("UNVALIDATED")).toEqual({ label: "not experimentally validated", validated: false });
    expect(tierLabel("HOLDOUT_EXPERIMENTALLY_VALIDATED").validated).toBe(true);
  });
});

describe("linearEquivalentModulusMpa", () => {
  it("is three times the initial shear modulus of Mooney-Rivlin", () => {
    const e = linearEquivalentModulusMpa(dossier());
    expect(e).toBeCloseTo(3 * 2 * (1.4 + 0.45), 9);
  });
  it("handles neo-Hookean and Yeoh", () => {
    expect(
      linearEquivalentModulusMpa({
        model_family: "incompressible_neo_hookean",
        calibrated_parameters: [{ name: "mu", value: 1.5, std_error: 0, unit: "MPa" }],
      }),
    ).toBeCloseTo(4.5);
    expect(
      linearEquivalentModulusMpa({
        model_family: "incompressible_yeoh",
        calibrated_parameters: [{ name: "c10", value: 0.5, std_error: 0, unit: "MPa" }],
      }),
    ).toBeCloseTo(3);
  });
  it("offers nothing for a plasticity model or non-physical values", () => {
    expect(linearEquivalentModulusMpa(dossier({ model_family: "j2_voce_1d" }))).toBeNull();
    expect(
      linearEquivalentModulusMpa({
        model_family: "incompressible_neo_hookean",
        calibrated_parameters: [{ name: "mu", value: -1, std_error: 0, unit: "MPa" }],
      }),
    ).toBeNull();
  });
});

describe("result views", () => {
  it("recognises a grounding result and shows how much error the tests removed", () => {
    const r = grounding();
    expect(isGroundingResult(r)).toBe(true);
    wrap(<GroundingView result={r} />);
    expect(screen.getByText("96.5%")).toBeInTheDocument();
    expect(screen.getByText("validated on blind physical holdouts")).toBeInTheDocument();
    expect(screen.getByText("passed")).toBeInTheDocument();
  });

  it("shows a failed grounding as not passed", () => {
    wrap(<GroundingView result={grounding({ passed: false, grounded_holdout_rmse: 0.4 })} />);
    expect(screen.getByText("not passed")).toBeInTheDocument();
  });

  it("states the acceptance limit on the error bar", () => {
    wrap(<GroundingView result={grounding()} />);
    expect(screen.getByRole("img", { name: /limit 2·u_val/ })).toBeInTheDocument();
  });

  it("ranks the recommended tests", () => {
    const plan: TestPlan = {
      backend_name: "rbf-gp-mi",
      observed_count: 6,
      eligible_candidate_count: 4,
      refused_inadmissible_count: 1,
      recommendations: [
        { candidate_id: "load-9", rank: 1, utility_score: 1.5, expected_info_gain: 1.2, normalized_sim_eta: 1, test_cost: 1 },
        { candidate_id: "load-8", rank: 2, utility_score: 0.3, expected_info_gain: 0.26, normalized_sim_eta: 0.7, test_cost: 1.5 },
      ],
    };
    wrap(<TestPlanView plan={plan} />);
    expect(screen.getByText(/1\. load-9/)).toBeInTheDocument();
    expect(screen.getByText(/2\. load-8/)).toBeInTheDocument();
    expect(screen.getByText(/1 refused as unsafe/)).toBeInTheDocument();
  });

  it("offers the linear stand-in only with its caveat, as a link that prefills the analysis", () => {
    wrap(<Vv10View dossier={dossier()} />);
    const link = screen.getByRole("link", { name: "Use it in a 3D analysis" });
    expect(link).toHaveAttribute("href", expect.stringContaining("youngs_modulus_mpa=11.1"));
    expect(screen.getByText(/Large strains need the full hyperelastic response/)).toBeInTheDocument();
  });

  it("does not offer a modulus for a plasticity calibration", () => {
    wrap(<Vv10View dossier={dossier({ model_family: "j2_voce_1d" })} />);
    expect(screen.queryByRole("link", { name: "Use it in a 3D analysis" })).toBeNull();
  });

  it("explains why archive samples were set aside and links to the economics gate", () => {
    const report: ScreeningReport = {
      state: "PARTITIONED",
      total_samples: 3,
      accepted_count: 2,
      quarantined_count: 1,
      flags: [{ sample_id: "s7", reason_code: "STATISTICAL_ZSCORE", metric_name: "max_displacement", detail: "robust Z-score 220 > 3" }],
      samples: [
        { sample_id: "s1", source_format: "vtu", node_count: 5, cell_count: 2, field_names: ["displacement"], min_det_f: 1, admissible: true, partition_role: "TRAIN" },
        { sample_id: "s2", source_format: "vtu", node_count: 5, cell_count: 2, field_names: ["displacement"], min_det_f: 1, admissible: true, partition_role: "HOLDOUT" },
        { sample_id: "s7", source_format: "vtu", node_count: 5, cell_count: 2, field_names: ["displacement"], min_det_f: 1, admissible: false, partition_role: "TRAIN" },
      ],
    };
    expect(isScreeningReport(report)).toBe(true);
    wrap(<ScreeningView report={report} />);
    expect(screen.getByText("1 set aside")).toBeInTheDocument();
    expect(screen.getByText(/robust Z-score 220/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /pay off/ })).toHaveAttribute(
      "href",
      "/c/surrogate.estimate_archive_breakeven",
    );
  });

  it("keeps the epistemic limit visible on an external qualification", () => {
    const result: PicpResult = {
      verdict: "QUALIFIED",
      qualified: true,
      granted_claim_level: "HOLDOUT_VERIFIED",
      dossier_sha256: "cd".repeat(32),
      picp_holdout: {
        total_count: 100,
        covered_count: 91,
        empirical_coverage: 0.91,
        nominal_coverage: 0.9,
        mean_half_width: 1.47,
        baseline_split_cp_half_width: 1.93,
        fallback_rate: 0,
        unit: "MPa",
      },
      checks: [{ check_id: "picp.beta_binomial_coverage", status: "PASS", detail: "covered 91/100" }],
      epistemic_assurance: {
        "2_experimental_validation": { experimental_validation_tier: "UNVALIDATED", note: "Numerical agreement never establishes physical validation." },
      },
      amortization: { break_even_queries: 42 },
    };
    wrap(<PicpView result={result} />);
    expect(screen.getByText("91.0%")).toBeInTheDocument();
    expect(screen.getByText(/not experimentally validated/)).toBeInTheDocument();
    expect(screen.getByText(/pays off after about 42/)).toBeInTheDocument();
  });

  it("says a surrogate never pays off when its fallback rate eats the saving", () => {
    const result: PicpResult = {
      verdict: "QUALIFIED",
      qualified: true,
      granted_claim_level: "HOLDOUT_VERIFIED",
      dossier_sha256: "cd".repeat(32),
      picp_holdout: {
        total_count: 100,
        covered_count: 91,
        empirical_coverage: 0.91,
        nominal_coverage: 0.9,
        mean_half_width: 1.47,
        baseline_split_cp_half_width: 1.93,
        fallback_rate: 0.99,
        unit: "MPa",
      },
      checks: [],
      epistemic_assurance: {
        "2_experimental_validation": { experimental_validation_tier: "UNVALIDATED", note: "Numerical only." },
      },
      amortization: { break_even_queries: null, fem_fallback_rate: 0.99, breaks_even: false },
    };
    wrap(<PicpView result={result} />);
    expect(screen.getByText(/never pays off/)).toBeInTheDocument();
    expect(screen.queryByText(/pays off after about/)).not.toBeInTheDocument();
  });
});
