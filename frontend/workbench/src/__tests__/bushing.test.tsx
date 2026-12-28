import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { BushingResult } from "../components/BushingResult";
import { parseBushing, plottedAmplitudes, seriesAt, sharedAmplitude } from "../lib/bushing";

const metrics = (k: number, l: number, meets = true) => ({
  n: 4,
  stiffness_error_max_rel: k,
  stiffness_error_mean_rel: k / 3,
  loss_factor_error_max_rel: l,
  loss_factor_error_mean_rel: l / 3,
  share_within_stiffness_target: 1,
  share_within_loss_factor_target: meets ? 1 : 0.75,
  meets_stiffness_target_everywhere: true,
  meets_loss_factor_target_everywhere: meets,
});

const point = (set: string, a: number, f: number, specimen = "DYN1") => ({
  specimen,
  set,
  amplitude_nominal_mm: a,
  frequency_nominal_hz: f,
  measured_dynamic_stiffness_n_per_mm: 24000 + 40 * f,
  measured_loss_factor: 0.1,
  predicted_dynamic_stiffness_n_per_mm: 24100 + 40 * f,
  predicted_loss_factor: 0.105,
  physics_dynamic_stiffness_n_per_mm: 24500,
  physics_loss_factor: 0.11,
  in_calibrated_range: true,
});

const result = (over: Record<string, unknown> = {}) => ({
  schema: "formamech.bushing-flagship-v1",
  claim: {
    level: "calibrated-and-held-out",
    statement: "Calibrated on 4 runs and checked on 4 runs it did not see.",
    meets_targets_everywhere: false,
    cannot_test: ["Mullins softening: every run starts from a conditioned specimen."],
    scope: "A component twin calibrated on part of a test matrix.",
  },
  data: {
    source: "Paderborn rubber-metal bushing dataset",
    bushing: "bush1",
    direction: "radial",
    specimens: ["DYN1"],
    n_runs: 8,
    n_calibration: 4,
    n_held_out: 4,
    attribution: "Schütte and Wohlleben (2025), CC BY 4.0",
  },
  split: { name: "amplitude-interleaved", held_out_amplitudes_mm: [0.08] },
  targets: { stiffness_rel: 0.05, loss_factor_rel: 0.1 },
  held_out: {
    hybrid: metrics(0.027, 0.155, false),
    physics_only: metrics(0.056, 0.171, false),
    calibration_fit: metrics(0.01, 0.05),
    n_extrapolated: 0,
  },
  conformal: {
    available: true,
    level: 0.9,
    stiffness_bound_rel: 0.017,
    loss_factor_bound_rel: 0.122,
    held_out_coverage_stiffness: 0.92,
    held_out_coverage_loss_factor: 0.98,
    caveat: "The level is a guide.",
  },
  points: [
    point("calibration", 0.04, 2),
    point("calibration", 0.04, 50),
    point("held-out", 0.08, 2),
    point("held-out", 0.08, 50),
    point("calibration", 0.3, 2),
    point("calibration", 0.3, 50),
  ],
  loops: [
    {
      kind: "quasi-static",
      amplitude_mm: 1.0,
      frequency_hz: 0.05,
      in_calibrated_range: false,
      measured: { displacement_mm: [-1, 0, 1, 0, -1], force_n: [-18000, 2000, 18000, -2000, -18000] },
      physics_loop: { displacement_mm: [-1, 1, -1], force_n: [-13000, 13000, -13000] },
      first_harmonic_loop: { displacement_mm: [-1, 1, -1], force_n: [-13000, 13000, -13000] },
      measured_dynamic_stiffness_n_per_mm: 18200,
      predicted_dynamic_stiffness_n_per_mm: 13300,
      measured_loss_angle_deg: 6,
      predicted_loss_angle_deg: 14,
    },
  ],
  operating_point: {
    amplitude_mm: 0.1,
    frequency_hz: 20,
    in_calibrated_range: true,
    dynamic_stiffness_n_per_mm: 24006,
    loss_factor: 0.12,
    heat_power_w: 1.45,
  },
  geometry: null,
  ...over,
});

describe("bushing result", () => {
  it("parses the flagship document and rejects anything else", () => {
    expect(parseBushing({ schema: "other" })).toBeNull();
    const r = parseBushing(result());
    expect(r?.hybrid.stiffnessMax).toBeCloseTo(0.027);
    expect(r?.split.heldOutAmplitudes).toEqual([0.08]);
    expect(r?.loops[0]?.inRange).toBe(false);
  });

  it("plots every held-out amplitude and the calibration extremes", () => {
    const r = parseBushing(result());
    const amps = plottedAmplitudes(r?.points ?? []);
    expect(amps.map((a) => a.amplitude)).toEqual([0.04, 0.08, 0.3]);
    expect(amps.find((a) => a.amplitude === 0.08)?.set).toBe("held-out");
    expect(seriesAt(r?.points ?? [], 0.08).frequency).toEqual([2, 50]);
  });

  it("states the claim level, the misses, and what the data cannot show", () => {
    render(
      <MemoryRouter>
        <BushingResult result={result()} />
      </MemoryRouter>,
    );
    expect(screen.getByText("calibrated-and-held-out")).toBeInTheDocument();
    expect(screen.getByText(/misses a target on some held-out runs/)).toBeInTheDocument();
    expect(screen.getByText(/Mullins softening/)).toBeInTheDocument();
    // An out-of-range loop is labelled as an extrapolation, not a prediction.
    expect(screen.getByText(/Outside the calibrated range/)).toBeInTheDocument();
    expect(screen.getByText("12.2 %")).toBeInTheDocument();
  });

  it("keeps the specimens of a specimen split apart", () => {
    const doc = result({
      split: { name: "specimen", calibration_specimen: "DYN2", held_out_specimens: ["DYN1"] },
      conformal: { available: false, reason: "one specimen cannot bound the spread between specimens" },
      points: [
        point("calibration", 0.1, 2, "DYN2"),
        point("calibration", 0.1, 50, "DYN2"),
        point("calibration", 0.3, 2, "DYN2"),
        point("held-out", 0.1, 2, "DYN1"),
        point("held-out", 0.1, 50, "DYN1"),
      ],
    });
    const r = parseBushing(doc);
    expect(r?.split.calibrationSpecimen).toBe("DYN2");
    expect(r?.split.heldOutSpecimens).toEqual(["DYN1"]);
    expect(sharedAmplitude(r?.points ?? [])).toBe(0.1);
    expect(seriesAt(r?.points ?? [], 0.1, "DYN1").frequency).toEqual([2, 50]);
    expect(seriesAt(r?.points ?? [], 0.1).frequency).toEqual([2, 2, 50, 50]);
    render(
      <MemoryRouter>
        <BushingResult result={doc} />
      </MemoryRouter>,
    );
    expect(screen.getByText(/calibrated on DYN2, checked on DYN1/)).toBeInTheDocument();
    expect(screen.queryByText(/split conformal/)).not.toBeInTheDocument();
    expect(screen.getByText(/No error bound: one specimen/)).toBeInTheDocument();
  });
});


describe("bushing baseline and range", () => {
  const show = (doc: unknown) =>
    render(
      <MemoryRouter>
        <BushingResult result={doc} />
      </MemoryRouter>,
    );
  const compared = (twin: number, interpolation: Record<string, unknown>) =>
    result({
      held_out: {
        hybrid: { ...metrics(0.027, 0.155, false), n_within_both_targets: twin },
        physics_only: { ...metrics(0.056, 0.171, false), n_within_both_targets: 1 },
        n_extrapolated: 0,
        interpolation,
      },
    });
  const interpolation = { available: true, n_unanswered: 0, ...metrics(0.046, 0.262, false), n_within_both_targets: 4 };

  it("compares the twin with plain interpolation and says when interpolation wins", () => {
    show(compared(3, interpolation));
    const row = screen.getByRole("row", { name: /Interpolation of the calibration runs/ });
    expect(row).toHaveTextContent("4 of 4");
    expect(screen.getByRole("row", { name: /^Twin/ })).toHaveTextContent("3 of 4");
    expect(screen.getByText(/meets both targets on more held-out runs than the twin/)).toBeInTheDocument();
  });

  it("does not claim a win for interpolation when the twin does as well", () => {
    show(compared(4, interpolation));
    expect(screen.queryByText(/more held-out runs than the twin/)).not.toBeInTheDocument();
  });

  it("says how many runs interpolation could not answer", () => {
    show(compared(3, { ...interpolation, n: 3, n_unanswered: 1, n_within_both_targets: 3 }));
    expect(screen.getByRole("row", { name: /Interpolation of the calibration runs/ })).toHaveTextContent("3 of 4 (1 with no answer)");
  });

  it("says why there is no baseline", () => {
    show(compared(3, { available: false, reason: "nothing to interpolate" }));
    expect(screen.getByText(/No interpolation baseline: nothing to interpolate/)).toBeInTheDocument();
  });

  it("says an operating point outside the range is the physics part alone", () => {
    show(
      result({
        operating_point: {
          amplitude_mm: 0.5,
          frequency_hz: 20,
          in_calibrated_range: false,
          dynamic_stiffness_n_per_mm: 17647,
          loss_factor: 0.25,
          heat_power_w: 67,
        },
      }),
    );
    expect(screen.getByRole("alert")).toHaveTextContent("physics part alone, without the data correction");
  });
});
