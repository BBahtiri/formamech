import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { MaterialResult, materialChecks } from "../components/MaterialResult";
import { OodGauge, PredictionResult, servingLabel, servingTone } from "../components/PredictionResult";
import { hintFor, pathUiSchema } from "../components/ProjectFileWidget";
import type { Envelope, MaterialIdentification } from "../api/types";
import { linearScale, niceTicks } from "../lib/chartMath";

const base: Envelope = {
  ok: true,
  capability: "x",
  dry_run: false,
  result: null,
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: null,
  wall_time_s: 0.1,
  budget: {},
};

const IDENT: MaterialIdentification = {
  claim_level: "UNVALIDATED",
  inference_ms: 3.2,
  theta_size: 120,
  theta_sha256: "ab",
  checks: { stress_free_reference_max_abs_mpa: 1e-12, objectivity_rel_error: 1e-11, all_finite: true },
  uniaxial_response: { stretch: [1, 1.25, 1.5], nominal_stress_mpa: [0, 0.4, 1.1] },
  material_state_path: "materials/identified.pt",
  epistemic_note: "Not experimentally validated.",
};

describe("path fields", () => {
  it("gives known path fields suffix hints and unknown ones none", () => {
    expect(hintFor("operator_path")?.suffixes).toEqual([".safetensors"]);
    expect(hintFor("some_other_path")?.suffixes).toEqual([]);
    expect(hintFor("workspace_dir")).toBeNull();
  });

  it("only path-like free-text properties get the picker", () => {
    const ui = pathUiSchema({
      properties: {
        operator_path: { type: "string" },
        mode: { type: "string", enum: ["a", "b"] },
        step_path: { type: "string", enum: ["x"] },
        count: { type: "integer" },
        workspace_dir: { type: "string" },
      },
    });
    expect(Object.keys(ui)).toEqual(["operator_path"]);
  });
});

describe("MaterialResult", () => {
  it("flags a material that fails an admissibility check", () => {
    const bad = { ...IDENT, checks: { ...IDENT.checks, objectivity_rel_error: 0.2 } };
    expect(materialChecks(bad).map((c) => c.ok)).toEqual([true, false, true]);
  });

  it("shows the checks, the curve and the unvalidated claim", () => {
    render(
      <MemoryRouter>
        <MaterialResult env={{ ...base, result: IDENT as unknown as Record<string, unknown> }} />
      </MemoryRouter>,
    );
    expect(screen.getByText("admissible")).toBeInTheDocument();
    expect(screen.getByText("unvalidated")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Uniaxial nominal stress/ })).toBeInTheDocument();
    expect(screen.getByText("materials/identified.pt")).toBeInTheDocument();
    expect(screen.getAllByText("pass")).toHaveLength(3);
  });

  it("renders nothing for a dry run", () => {
    const { container } = render(
      <MemoryRouter>
        <MaterialResult env={{ ...base, dry_run: true, result: {} }} />
      </MemoryRouter>,
    );
    expect(container).toBeEmptyDOMElement();
  });
});

describe("PredictionResult", () => {
  const refused = {
    accepted: false,
    mode: "fast",
    serving_path: "refused",
    escalated: false,
    claim_level: "NOT_VERIFIED",
    reason: "OOD refused: Mahalanobis distance 1.690 > threshold 1.250",
    ood_report: { status: "OUT_OF_DISTRIBUTION", accepted: false, mahalanobis_distance: 1.69, threshold: 1.25, reason: "" },
    volume_mm3: 1566.2,
    max_displacement_mm: null,
    wall_time_s: 0.1,
    trust_receipt_sha256: "cd".repeat(32),
  };

  it("maps the serving path to a trust tone", () => {
    const p = (mode: "fast" | "certified" | "exact", serving_path: string, accepted = true, escalated = false) => ({
      mode,
      serving_path,
      accepted,
      escalated,
    });
    expect(servingTone(p("fast", "refused", false))).toBe("refused");
    expect(servingTone(p("fast", "operator"))).toBe("unverified");
    expect(servingTone(p("certified", "operator+dwr_3d"))).toBe("certified");
    expect(servingTone(p("exact", "snap_newton_3d"))).toBe("ok");
    expect(servingTone(p("certified", "operator+dwr_3d", true, true))).toBe("fallback");
    expect(servingLabel(p("exact", "snap_newton_3d"))).toBe("exact FEM solve");
    expect(servingLabel(p("certified", "warm_newton_3d", true, true))).toBe("fell back to a FEM solve");
    // A fallback that did not converge serves the surrogate unchecked, and says so.
    expect(servingTone(p("certified", "solve_failed", true, true))).toBe("unverified");
    expect(servingLabel(p("certified", "solve_failed", true, true))).toMatch(/did not converge/);
  });

  const checked = (over: Record<string, unknown>) => ({
    ...refused,
    accepted: true,
    mode: "certified",
    serving_path: "operator+dwr_3d",
    reason: "accepted",
    ood_report: { ...refused.ood_report, accepted: true, mahalanobis_distance: 0.2 },
    max_displacement_mm: 0.61,
    displacement_rel_l2_error: 0.0325,
    error_tolerance: 0.25,
    error_tolerance_source: "default",
    dwr_3d: {
      verdict: "OK",
      one_step_disp_rel_l2: 0.0325,
      should_escalate: false,
      escalation_tolerance: 0.25,
      reason: "3D linear DWR certified",
      estimates: [
        { qoi_name: "compliance", unit: "mJ", verdict: "OK", qoi_value: 17.1, relative_dwr_estimate: 0.0024, corrected_qoi_value: 17.13 },
        { qoi_name: "smoothed_peak_von_mises_3d", unit: "MPa", verdict: "OK", qoi_value: 0.53, relative_dwr_estimate: 0.052, corrected_qoi_value: 0.505 },
      ],
    },
    ...over,
  });

  const renderResult = (result: Record<string, unknown>) =>
    render(
      <QueryClientProvider client={new QueryClient()}>
        <PredictionResult env={{ ...base, result }} claim="HOLDOUT_VERIFIED" />
      </QueryClientProvider>,
    );

  it("shows a checked answer's estimates against its tolerance", () => {
    renderResult(checked({}));
    expect(screen.getByText("Error check")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Peak von Mises \(smoothed\): 5.2 %, tolerance 25 %/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Displacement field: 3.25 %/ })).toBeInTheDocument();
    expect(screen.getByText(/surrogate answer stands/)).toBeInTheDocument();
    expect(screen.getByText(/default that qualification and the red team also use/)).toBeInTheDocument();
    expect(screen.getByText("estimated from one linearised FEM step")).toBeInTheDocument();
    expect(screen.queryByText("Why FEM")).not.toBeInTheDocument();
  });

  it("says why a checked answer fell back to FEM", () => {
    const reason = "the peak von Mises stress (smoothed) error estimate is 31.0%, above the 25.0% tolerance";
    renderResult(
      checked({
        escalated: true,
        serving_path: "warm_newton_3d",
        escalation_reason: reason,
        red_team_fence: { counterexample_id: "cx-02", score: 1.2 },
      }),
    );
    expect(screen.getByText("fell back to a FEM solve")).toBeInTheDocument();
    expect(screen.getByText("Why FEM")).toBeInTheDocument();
    expect(screen.getByText(reason)).toBeInTheDocument();
    expect(screen.getByText(/numbers above are FEM's/)).toBeInTheDocument();
    // The answer is FEM's now, so the red-team advice to use Exact is not repeated.
    expect(screen.queryByTestId("red-team-fence")).not.toBeInTheDocument();
  });

  it("shows no error check on a fast answer", () => {
    renderResult(checked({ mode: "fast", serving_path: "operator", dwr_3d: undefined, error_tolerance: undefined }));
    expect(screen.queryByTestId("error-check")).not.toBeInTheDocument();
  });

  it("explains a refusal and shows only the quantities that exist", () => {
    const client = new QueryClient();
    render(
      <QueryClientProvider client={client}>
        <PredictionResult env={{ ...base, result: refused as unknown as Record<string, unknown> }} />
      </QueryClientProvider>,
    );
    expect(screen.getByText(/refused, outside the training range/)).toBeInTheDocument();
    expect(screen.getByText(/further from the training designs/)).toBeInTheDocument();
    expect(screen.getByText("Volume (mm³)")).toBeInTheDocument();
    expect(screen.queryByText(/Peak von Mises/)).not.toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Distance 1.69 against limit 1.25/ })).toBeInTheDocument();
  });

  it("never shows the bundle's claim on a refused prediction", () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <PredictionResult env={{ ...base, result: refused as unknown as Record<string, unknown> }} claim="HOLDOUT_VERIFIED" />
      </QueryClientProvider>,
    );
    expect(screen.getByText("claim: not verified")).toBeInTheDocument();
    expect(screen.queryByText(/holdout verified/)).not.toBeInTheDocument();
  });

  it("names both peak stresses, Gauss points first", () => {
    const answered = {
      ...refused,
      accepted: true,
      serving_path: "operator",
      reason: "accepted",
      ood_report: { ...refused.ood_report, accepted: true, mahalanobis_distance: 0.9 },
      max_displacement_mm: 0.4,
      peak_von_mises_mpa: 0.7648,
      quadrature_peak_von_mises_mpa: 0.784,
    };
    render(
      <QueryClientProvider client={new QueryClient()}>
        <PredictionResult env={{ ...base, result: answered as unknown as Record<string, unknown> }} claim="HOLDOUT_VERIFIED" />
      </QueryClientProvider>,
    );
    expect(screen.getByText("claim: holdout verified")).toBeInTheDocument();
    const labels = screen.getAllByText(/^Peak von Mises/).map((e) => e.textContent);
    expect(labels).toEqual(["Peak von Mises, Gauss points (MPa)", "Peak von Mises, nodes (MPa)"]);
    expect(screen.getByText(/compared with FEM by qualification and the red team/)).toBeInTheDocument();
  });

  it("OodGauge handles a distance of zero", () => {
    render(<OodGauge distance={0} threshold={0} />);
    expect(screen.getByRole("img")).toBeInTheDocument();
  });
});

describe("linear chart math", () => {
  it("maps linearly", () => {
    const s = linearScale([0, 10], [0, 100]);
    expect(s(5)).toBe(50);
  });
  it("picks round ticks", () => {
    expect(niceTicks(0, 1.2, 6)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1, 1.2]);
    expect(niceTicks(0, 100, 5)).toEqual([0, 20, 40, 60, 80, 100]);
    expect(niceTicks(1, 1, 5)).toEqual([1]);
  });
});
