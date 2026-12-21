import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { BandsSummary, minimumDesigns } from "../components/BundleErrorBands";
import { ErrorBands } from "../components/PredictionResult";
import type { ParametricErrorBands, ParametricPrediction } from "../api/types";

const answer = (over: Partial<ParametricPrediction>): ParametricPrediction =>
  ({
    accepted: true,
    mode: "fast",
    serving_path: "operator",
    escalated: false,
    claim_level: "NOT_VERIFIED",
    reason: "accepted",
    wall_time_s: 0.1,
    ...over,
  }) as ParametricPrediction;

const wrap = (node: React.ReactNode) => render(<QueryClientProvider client={new QueryClient()}>{node}</QueryClientProvider>);

describe("ErrorBands", () => {
  it("shows the whole-field half-width and each quantity's band", () => {
    wrap(
      <ErrorBands
        p={answer({
          error_bands: {
            available: true,
            nominal_coverage: 0.9,
            design_count: 19,
            bands_sha256: "ab".repeat(32),
            quantities: {
              quadrature_peak_von_mises_mpa: { unit: "MPa", predicted: 1.2, lower: 0.9, upper: 1.5, conservative_upper: 1.4 },
            },
            fields: {
              von_mises_mpa: {
                unit: "MPa",
                predicted_peak: 1.1,
                half_width: 0.22,
                fraction_of_peak: 0.2,
                nominal_coverage: 0.9,
                sample_count: 19,
              },
            },
            scope: "not experimental validation",
          },
        })}
      />,
    );
    expect(screen.getByRole("heading", { name: "Error bands (90 %)" })).toBeInTheDocument();
    expect(screen.getByText(/Whole von Mises field: every node within/)).toHaveTextContent("±0.22 MPa");
    const table = screen.getByRole("table", { name: "Error bands by quantity" });
    expect(table).toHaveTextContent("Peak von Mises, Gauss points (MPa)");
    expect(table).toHaveTextContent("0.9 to 1.5");
    expect(screen.getByText(/Calibrated on 19 designs/)).toHaveTextContent("not experimental validation");
  });

  it("says how to get bands for a surrogate answer that has none, and nothing for an FEM answer", () => {
    const missing = { available: false as const, reason: "no error bands calibrated" };
    const { unmount } = wrap(<ErrorBands p={answer({ error_bands: missing })} />);
    expect(screen.getByTestId("error-bands-missing")).toHaveTextContent("Calibrate them under Error bands");
    unmount();
    wrap(
      <ErrorBands
        p={answer({
          mode: "exact",
          error_bands: { available: false, reason: "the answer is an exact FEM solve, so the surrogate bands do not apply" },
        })}
      />,
    );
    expect(screen.queryByTestId("error-bands-missing")).not.toBeInTheDocument();
    expect(screen.queryByTestId("error-bands")).not.toBeInTheDocument();
  });
});

describe("BundleErrorBands", () => {
  it("needs enough designs for a finite band", () => {
    expect(minimumDesigns(0.8)).toBe(4);
    expect(minimumDesigns(0.9)).toBe(9);
    expect(minimumDesigns(0.95)).toBe(19);
  });

  it("summarises a calibration in the units of the predicted peak", () => {
    const b: ParametricErrorBands = {
      schema: "formamech.parametric-3d-error-bands-v1",
      bundle_hash: "cd".repeat(32),
      alpha: 0.1,
      nominal_coverage: 0.9,
      design_count: 19,
      refused_design_count: 2,
      field_bands: {
        von_mises_mpa: { unit: "MPa", fraction_of_peak: 0.18, sample_count: 19, nominal_coverage: 0.9 },
        displacement_mm: { unit: "mm", fraction_of_peak: 0.07, sample_count: 19, nominal_coverage: 0.9 },
      },
      worst_field_errors: { von_mises_mpa: 0.3, displacement_mm: 0.1 },
      bands_sha256: "ef".repeat(32),
      scope: "",
    };
    wrap(<BandsSummary b={b} />);
    const s = screen.getByTestId("error-bands-summary");
    expect(s).toHaveTextContent("90% of answers within the bands, from 19 designs solved with FEM");
    expect(s).toHaveTextContent("every node within ±18% of the predicted peak stress");
    expect(s).toHaveTextContent("2 drawn designs were refused by the surrogate and replaced");
    expect(s).toHaveTextContent("not experimental validation");
  });
});
