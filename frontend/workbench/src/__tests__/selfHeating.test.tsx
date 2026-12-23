import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SelfHeatingResult } from "../components/SelfHeatingResult";
import { levelShares, parseSelfHeating, SELF_HEATING_CAPABILITY } from "../lib/selfHeating";
import type { Envelope } from "../api/types";

const result = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
  schema: "formamech.cyclic-self-heating-3d-v1",
  converged: true,
  peak_temperature_rise_k: 0.0174,
  adiabatic_rise_per_cycle_k_max: 0.007,
  total_dissipation_mj: 18.2,
  activation_temperature_k: 6000,
  initial_temperature_k: 293.15,
  warnings: [],
  scope: "Numerical agreement with the discrete model. Not an experimental validation.",
  heat_balance: { heat_released_j: 0.0182, stored_thermal_j: 0.0182, convective_loss_j: 0, residual_rel: 2.5e-11 },
  energy_audit: {
    passed: true,
    closure_ok: true,
    closure_error: 0.087,
    closure_tolerance: 0.1,
    second_law_ok: true,
    cycle_closed: true,
    cycle_work_ok: true,
    cycle_work: 19.4,
    level_dissipation_totals: [15.8, 2.4],
    cycles: [
      {
        external_work: 12,
        dissipation: 10,
        stored_energy_change: 1.5,
        level_dissipation: [8.5, 1.5],
        mean_temperature_k_at_end: 293.16,
      },
      {
        external_work: 8,
        dissipation: 8.2,
        stored_energy_change: 0,
        level_dissipation: [7.3, 0.9],
        mean_temperature_k_at_end: 293.17,
      },
    ],
  },
  steps: {
    time_s: [0.1, 0.2, 0.3, 0.4],
    displacement_mm: [0.2, 0.4, 0.2, 0],
    force_n: [0.5, 0.9, 0.6, 0],
    mean_temperature_k: [293.15, 293.16, 293.17, 293.18],
    max_temperature_k: [293.15, 293.17, 293.18, 293.19],
  },
  ...over,
});

const envelope = (res: Record<string, unknown> | null, over: Partial<Envelope> = {}): Envelope => ({
  ok: true,
  capability: SELF_HEATING_CAPABILITY,
  dry_run: false,
  result: res,
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: "ab".repeat(32),
  wall_time_s: 0.6,
  budget: {},
  ...over,
});

describe("parseSelfHeating", () => {
  it("reads the run into what the page draws", () => {
    const r = parseSelfHeating(result());
    expect(r).not.toBeNull();
    expect(r?.cycles).toHaveLength(2);
    expect(r?.cycles[1]?.dissipation).toBe(8.2);
    expect(r?.audit.passed).toBe(true);
    expect(r?.audit.levelTotals).toEqual([15.8, 2.4]);
    expect(r?.heat.residualRel).toBeCloseTo(2.5e-11);
    expect(r?.steps.force).toHaveLength(4);
    expect(r?.initialK).toBe(293.15);
  });

  it("returns null for another result or a result with a missing part", () => {
    expect(parseSelfHeating(null)).toBeNull();
    expect(parseSelfHeating({ schema: "something-else" })).toBeNull();
    expect(parseSelfHeating(result({ steps: undefined }))).toBeNull();
    expect(parseSelfHeating(result({ steps: { time_s: [1], displacement_mm: ["x"] } }))).toBeNull();
    expect(parseSelfHeating(result({ heat_balance: { heat_released_j: 1 } }))).toBeNull();
  });

  it("falls back to the first mean temperature for a result without the initial temperature", () => {
    const { initial_temperature_k: _dropped, ...rest } = result();
    expect(parseSelfHeating(rest)?.initialK).toBe(293.15);
  });

  it("skips cycles with a missing number and keeps a run without cycle rows", () => {
    const base = result();
    const audit = { ...(base.energy_audit as object), cycles: [{ external_work: 1 }] };
    expect(parseSelfHeating({ ...base, energy_audit: audit })?.cycles).toEqual([]);
  });
});

describe("levelShares", () => {
  it("gives percentages that add up to 100", () => {
    const s = levelShares([15.8, 2.4]);
    expect(s?.reduce((a, b) => a + b, 0)).toBeCloseTo(100);
    expect(s?.[0]).toBeGreaterThan(80);
  });

  it("has nothing to say without dissipation", () => {
    expect(levelShares(null)).toBeNull();
    expect(levelShares([])).toBeNull();
    expect(levelShares([0, 0])).toBeNull();
  });
});

describe("SelfHeatingResult", () => {
  it("shows the heating, the loop, the temperature history and both energy accounts", () => {
    render(<SelfHeatingResult env={envelope(result())} />);
    expect(screen.getByText("Cyclic self-heating")).toBeInTheDocument();
    expect(screen.getByText("energy balance closes")).toBeInTheDocument();
    expect(screen.getByText("heat balance closes")).toBeInTheDocument();
    expect(screen.getByText("Peak temperature rise (K)")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Force against displacement/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Temperature rise of the part over time/ })).toBeInTheDocument();
    expect(screen.getByText("85 % / 15 %")).toBeInTheDocument(); // the first cycle's split over the two levels
    expect(screen.getByText(/Net work over the closed cycle is positive/)).toBeInTheDocument();
    expect(screen.getByText(/activation temperature 6000 K/)).toBeInTheDocument();
    expect(screen.getByText(/Not an experimental validation/)).toBeInTheDocument();
    expect(screen.getByText(/as the field Temperature rise/)).toBeInTheDocument();
  });

  it("says plainly when the energy balance does not close and shows the warning", () => {
    const base = result();
    const audit = { ...(base.energy_audit as object), passed: false, closure_ok: false, closure_error: 0.22 };
    render(
      <SelfHeatingResult
        env={envelope(result({ energy_audit: audit, warnings: ["The time step is too coarse."] }))}
      />,
    );
    expect(screen.getByText("energy balance does not close")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("The time step is too coarse.");
  });

  it("says when the temperature does not feed back on the loop", () => {
    render(<SelfHeatingResult env={envelope(result({ activation_temperature_k: 0 }))} />);
    expect(screen.getByText(/do not depend on temperature in this run/)).toBeInTheDocument();
  });

  it("does not claim a closed-cycle verdict for an open load", () => {
    const base = result();
    const audit = { ...(base.energy_audit as object), cycle_closed: false, cycle_work_ok: null, cycle_work: null };
    render(<SelfHeatingResult env={envelope(result({ energy_audit: audit }))} />);
    expect(screen.getByText(/did not return to its start/)).toBeInTheDocument();
  });

  it("renders nothing for another capability, a failed run or an unreadable result", () => {
    const { container, rerender } = render(<SelfHeatingResult env={envelope(result(), { capability: "fem.solve_3d_solid" })} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<SelfHeatingResult env={envelope(result(), { ok: false })} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<SelfHeatingResult env={envelope({ schema: "other" })} />);
    expect(container).toBeEmptyDOMElement();
  });
});
