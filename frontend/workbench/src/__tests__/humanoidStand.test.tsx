import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { HumanoidStandView } from "../components/HumanoidStandView";
import { capabilityLabel } from "../lib/labels";
import { type HumanoidStand, type RobotDrawing, type RunSpeed, isHumanoidStand } from "../lib/robotics";
import { runsAsJob } from "../lib/run";
// A real control.humanoid_stand output on the demo biped (tests/robotics/test_humanoid_stand.py keeps it current).
import fixture from "./humanoidStand.fixture.json";

// WebGL is not available in jsdom: the viewer is replaced by its links, with their roles.
vi.mock("../components/RobotViewer3D", () => ({
  default: ({ drawing, label, roles = {} }: { drawing: RobotDrawing; label: string; roles?: Record<string, string> }) => (
    <div role="img" aria-label={label}>
      {Object.keys(drawing.links).map((l) => (
        <span key={l}>{`3d ${l}${roles[l] ? ` (${roles[l]})` : ""}`}</span>
      ))}
    </div>
  ),
}));

beforeEach(() => {
  vi.spyOn(api, "artifactJson").mockResolvedValue({ schema: "none" });
});

const stand = fixture as unknown as HumanoidStand;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("humanoid stand", () => {
  it("is a background job with a plain label", () => {
    expect(runsAsJob({ name: "control.humanoid_stand", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(capabilityLabel("control.humanoid_stand")).toBe("Stand your humanoid on its feet");
    expect(isHumanoidStand(stand)).toBe(true);
    expect(isHumanoidStand({ schema: "formamech.robot-mpc-run-v1" })).toBe(false);
  });

  it("says whether each controller kept the robot up, with the push, the MuJoCo gap and the charts", async () => {
    wrap(<HumanoidStandView stand={stand} />);
    expect(screen.getByText("kept its balance")).toBeInTheDocument();
    // Each run has its outcome card (the chart legends repeat the names).
    expect(screen.getAllByText("Balance controller").length).toBeGreaterThan(1);
    expect(screen.getAllByText("Stiff hold").length).toBeGreaterThan(1);
    expect(screen.getByText("Balance controller in MuJoCo")).toBeInTheDocument();
    expect(screen.getAllByText(/^stood for 0.3 s$/).length).toBe(3);
    expect(screen.getByText("MuJoCo agrees")).toBeInTheDocument();
    expect(screen.getByText("Gap to the MuJoCo run")).toBeInTheDocument();
    expect(screen.getByText("150 N for 0.1 s")).toBeInTheDocument();
    expect(screen.getByLabelText("Lean of the pelvis over time")).toBeInTheDocument();
    expect(screen.getByLabelText("Floor force on each foot over time")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download as CSV" })).toBeInTheDocument();
    expect(screen.getByText(/not a validation of the real robot/)).toBeInTheDocument();
    // The feet are drawn as contacts, and the virtual base links are not drawn at all.
    expect(await screen.findByText("3d left_ankle_roll_link (contact)")).toBeInTheDocument();
    expect(screen.queryByText(/3d ground/)).not.toBeInTheDocument();
  });

  it("says how fast the run was computed, and leaves that out for results without it", () => {
    const real_time = { factor: 1.94, step_budget_ms: 2, mean_step_ms: 1.031, p99_step_ms: 1.8, max_step_ms: 2.5, late_steps: 3 };
    const { unmount } = wrap(<HumanoidStandView stand={{ ...stand, balance: { ...stand.balance, real_time } }} />);
    expect(screen.getByText("1.9x real time")).toBeInTheDocument();
    expect(screen.getByText(/a 2 ms step took 1.031 ms on average .* slowest 2.5 ms, 3 of 150 steps over 2 ms/)).toBeInTheDocument();
    unmount();
    wrap(<HumanoidStandView stand={{ ...stand, balance: { ...stand.balance, real_time: undefined } }} />);
    expect(screen.queryByText("Speed of the run")).not.toBeInTheDocument();
  });

  it("says whether late steps were pauses of the computer, and how to keep steps on time", () => {
    const run = { factor: 2.1, step_budget_ms: 2, mean_step_ms: 0.95, p99_step_ms: 1.4, max_step_ms: 3.2 };
    const speeds: [Partial<RunSpeed>, RegExp, boolean][] = [
      [{ late_steps: 0, paused_steps: 0, compiled: true }, /slowest 3.2 ms, none of 150 steps over 2 ms$/, false],
      [{ late_steps: 3, paused_steps: 3, compiled: true }, /3 of 150 steps over 2 ms, because the computer paused the run$/, false],
      [{ late_steps: 5, paused_steps: 4, compiled: true }, /5 of 150 steps over 2 ms, 4 of them because the computer paused the run$/, false],
      [{ late_steps: 5, paused_steps: 0, compiled: false }, /5 of 150 steps over 2 ms\. For steps that stay on time, compile them:/, true],
      [{ paused_steps: 0, compiled: true, warm_up_s: 58.4 }, /over 2 ms\. Before it, compiling the step took 58 s, once on a computer$/, false],
      // Windows cannot tell a pause from the step's own work.
      [{ late_steps: 5, paused_steps: null, compiled: true }, /5 of 150 steps over 2 ms$/, false],
    ];
    for (const [speed, says, offersInstall] of speeds) {
      const real_time = { ...run, late_steps: 0, ...speed };
      const { unmount } = wrap(<HumanoidStandView stand={{ ...stand, balance: { ...stand.balance, real_time } }} />);
      expect(screen.getByText(says)).toBeInTheDocument();
      expect(screen.queryAllByText("pip install 'formamech[realtime]'").length).toBe(offersInstall ? 1 : 0);
      unmount();
    }
  });

  it("says when and why a run fell, and that no polygon exists while both feet are off the floor", () => {
    const fell: HumanoidStand = {
      ...stand,
      balance: {
        ...stand.balance,
        stood: false,
        fell: { time_s: 0.42, reason: "the base tilted past 45 degrees" },
        min_support_margin_m: null,
        series: { ...stand.balance.series, support_margin_m: stand.balance.series.support_margin_m.map(() => null) },
      },
    };
    wrap(<HumanoidStandView stand={fell} />);
    expect(screen.getAllByText("fell").length).toBeGreaterThan(0);
    expect(screen.getByText("fell at 0.42 s")).toBeInTheDocument();
    expect(screen.getByText("the base tilted past 45 degrees")).toBeInTheDocument();
    expect(screen.getByText("both feet left the floor")).toBeInTheDocument();
    expect(screen.getByText(/no support polygon to chart/)).toBeInTheDocument();
  });

  it("leads to the controller as C code when the robot stood", () => {
    const controller = { file: "robots/r.controller.json", next_step: "export.humanoid_controller_c99" };
    wrap(<HumanoidStandView stand={{ ...stand, controller }} />);
    expect(screen.getByRole("link", { name: "Get it as C code for the robot" })).toBeInTheDocument();
    expect(screen.getByText("robots/r.controller.json")).toBeInTheDocument();
  });
});
