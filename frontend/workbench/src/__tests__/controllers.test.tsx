import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import {
  ArmView,
  MpcView,
  SlipView,
  WrenchTraceView,
  isArmRun,
  isMpcResult,
  isSlipSweep,
} from "../components/ControllerResults";
import { type ArmRun, type ClosedLoop, type SlipSweep, type WrenchTrace, toCsv, viewBounds } from "../lib/robotics";

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

const loop = (over: Partial<ClosedLoop> = {}): ClosedLoop => ({
  scenario: "block_wall",
  dt_s: 0.05,
  wall: 1,
  limit: 1,
  position: [0.2, 0.6, 0.99],
  velocity: [0, 0.4, 0],
  u_applied: [3, 3, 0.2],
  u_nominal: [3, 3, 3],
  modified: [false, false, true],
  rollout_margin: [0.7, 0.3, 0.01],
  violated: false,
  max_position: 0.99,
  target_position: 1.2,
  final_error: 0.21,
  max_solve_ms: 3.2,
  control_period_ms: 50,
  within_control_period: true,
  qp_converged_fraction: 0.9,
  assumed_uncertainty: 1,
  true_uncertainty: 1.1,
  ...over,
});

const arm = (over: Partial<ArmRun> = {}): ArmRun => ({
  target_tip_mm: [44, 17, 171],
  target_source: "reachable_pose",
  tip_error_mm: [42.8, 15, 5, 0.4],
  tensions_n: [
    [0.5, 0.5, 0, 0],
    [3, 1, 0, 0],
    [4.5, 1.8, 0, 0],
    [5, 2, 0, 0],
  ],
  tip_mm: [[0, 0, 180], [10, 4, 175], [30, 12, 172], [44, 17, 171]],
  min_obstacle_clearance_mm: [16, 12, 10, 8.9],
  safety_state: ["initial", "NOMINAL", "NOMINAL", "NOMINAL"],
  initial_shape_mm: [[0, 0, 0], [0, 0, 60], [0, 0, 120], [0, 0, 180]],
  final_shape_mm: [[0, 0, 0], [3, 1, 45], [11, 4, 89], [44, 17, 171]],
  obstacle: { center_mm: [23, 6, 105], radius_mm: 9, body_clearance_mm: 2 },
  safety_filter_active: true,
  max_tension_n: 15,
  tolerance_mm: 1,
  reached: true,
  collided: false,
  mean_step_ms: 1500,
  receipt_sha256: "ab".repeat(32),
  ...over,
});

const sweep = (over: Partial<SlipSweep> = {}): SlipSweep => ({
  friction_mu: 0.65,
  shear_mm: [0, 0.4, 0.8, 1.2],
  max_slip_ratio: [0.12, 0.66, 1.06, 1.53],
  normal_force_n: [1.35, 1.6, 1.7, 1.7],
  tangential_force_n: [0.1, 0.5, 0.9, 1.3],
  slip_onset_shear_mm: 0.74,
  slipping_at_max_shear: true,
  friction_margin_at_max_shear: -0.53,
  taxel_grid: [2, 2],
  taxel_normal_force_n: [[0, 0.5], [0.4, 0]],
  taxel_slip_ratio: [[0, 0.5], [1.2, 0]],
  probe_xy_mm: [9, 12],
  pad_mm: [18, 24],
  receipt_sha256: "cd".repeat(32),
  ...over,
});

describe("controller results", () => {
  it("tells an MPC run that stayed inside the limit apart from one that did not", () => {
    const bare = loop({ violated: true, max_position: 1.22 });
    wrap(<MpcView result={{ closed_loop: loop(), closed_loop_unfiltered: bare }} />);
    expect(screen.getByText(/exceeds the limit by/)).toBeInTheDocument();
    expect(screen.getByText("stays inside the limit")).toBeInTheDocument();
    expect(screen.getByText("fast enough for real time")).toBeInTheDocument();
    expect(screen.getByText(/the target is past the safe limit/)).toBeInTheDocument();
  });

  it("flags a controller that is slower than its control period", () => {
    wrap(<MpcView result={{ closed_loop: loop({ within_control_period: false, max_solve_ms: 80 }) }} />);
    expect(screen.getByText("slower than the control period")).toBeInTheDocument();
  });

  it("recognises each result by its own fields", () => {
    expect(isMpcResult({ closed_loop: loop() })).toBe(true);
    expect(isArmRun(arm())).toBe(true);
    expect(isSlipSweep(sweep())).toBe(true);
    expect(isArmRun({ closed_loop: loop() })).toBe(false);
    expect(isSlipSweep(null)).toBe(false);
  });

  it("reports an arm that reached its target and kept clear", () => {
    wrap(<ArmView run={arm()} />);
    expect(screen.getByText("reached the target")).toBeInTheDocument();
    expect(screen.getByText("kept clear")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Side view \(x–z\)/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Front view \(y–z\)/ })).toBeInTheDocument();
  });

  it("does not say an unreached or colliding arm succeeded", () => {
    wrap(<ArmView run={arm({ reached: false, collided: true })} />);
    expect(screen.getByText("did not reach the target")).toBeInTheDocument();
    expect(screen.getByText("touched the obstacle")).toBeInTheDocument();
  });

  it("omits obstacle wording when there is no obstacle", () => {
    wrap(<ArmView run={arm({ obstacle: null, min_obstacle_clearance_mm: [null, null, null, null] })} />);
    expect(screen.queryByText("kept clear")).toBeNull();
    expect(screen.queryByText("Closest to the obstacle")).toBeNull();
  });

  it("shows where the contact slips and a map of the taxels", () => {
    wrap(<SlipView sweep={sweep()} />);
    expect(screen.getByText("slips within this range")).toBeInTheDocument();
    expect(screen.getByText("0.74 mm")).toBeInTheDocument();
    expect(screen.getByText("-53%")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Slip ratio of each taxel/ })).toBeInTheDocument();
  });

  it("says plainly when no slip happens in the range", () => {
    wrap(<SlipView sweep={sweep({ slip_onset_shear_mm: null, slipping_at_max_shear: false, friction_margin_at_max_shear: 0.4 })} />);
    expect(screen.getByText("no slip in this range")).toBeInTheDocument();
    expect(screen.getByText("not reached")).toBeInTheDocument();
  });
});

describe("viewBounds", () => {
  it("makes a square window around the points so shapes keep their proportions", () => {
    const b = viewBounds([[0, 0], [10, 100]], 0);
    expect(b.x1 - b.x0).toBeCloseTo(b.y1 - b.y0);
    expect(b.y1 - b.y0).toBeCloseTo(100);
    expect((b.x0 + b.x1) / 2).toBeCloseTo(5);
  });
});

describe("simulator log and CSV hand-off", () => {
  it("shows the peaks and says how many points are drawn of a long log", () => {
    const trace: WrenchTrace = {
      source_simulator: "mujoco",
      body_name: "end_effector",
      sample_count: 6000,
      duration_s: 12,
      peak_force_n: 4.5,
      peak_torque_n_mm: 800,
      trace_sha256: "ef".repeat(32),
      times_s: [0, 1, 2],
      force_magnitude_n: [0, 4.5, 1],
      torque_magnitude_n_mm: [0, 800, 100],
      points_shown: 3,
    };
    wrap(<WrenchTraceView trace={trace} />);
    expect(screen.getByText("4.5 N")).toBeInTheDocument();
    expect(screen.getByText("6000 samples, 3 drawn")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Force magnitude over time" })).toBeInTheDocument();
  });

  it("writes columns as CSV, leaving gaps for missing or non-finite values", () => {
    const csv = toCsv([
      { header: "a", values: [1, 2, 3] },
      { header: "b", values: [null, Number.NaN] },
    ]);
    expect(csv).toBe("a,b\n1,\n2,\n3,\n");
  });
});
