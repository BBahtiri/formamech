import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { HumanoidWalkView, walkVerdict } from "../components/HumanoidWalkView";
import { capabilityLabel } from "../lib/labels";
import { type HumanoidWalk, type RobotDrawing, type SolePad, isHumanoidWalk } from "../lib/robotics";
import { formatNumber, runsAsJob } from "../lib/run";
// A real control.humanoid_walk output on the demo biped (tests/robotics/test_humanoid_walk.py keeps it current).
import fixture from "./humanoidWalk.fixture.json";
import soleFixture from "./solePad.fixture.json";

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

const walk = fixture as unknown as HumanoidWalk;
const sole = soleFixture as unknown as SolePad;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("humanoid walk", () => {
  it("is a background job with a plain label", () => {
    expect(runsAsJob({ name: "control.humanoid_walk", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(capabilityLabel("control.humanoid_walk")).toBe("Walk your humanoid");
    expect(isHumanoidWalk(walk)).toBe(true);
    expect(isHumanoidWalk({ schema: "formamech.humanoid-stand-v1" })).toBe(false);
  });

  it("says the robot walked its steps on both floors, with the footsteps, poses and charts", async () => {
    wrap(<HumanoidWalkView walk={walk} />);
    expect(screen.getAllByText("walked").length).toBe(3);
    expect(screen.getByText("MuJoCo agrees")).toBeInTheDocument();
    expect(screen.getByText("Native floor")).toBeInTheDocument();
    expect(screen.getAllByText(/^2 of 2 steps, \d+(\.\d+)? mm$/).length).toBe(2);
    expect(screen.getByText("Gap to the MuJoCo walk")).toBeInTheDocument();
    expect(screen.getByText(`${walk.walk.real_time?.factor.toFixed(1)}x real time`)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /The walk from above: 2 footholds/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Sideways sway: centre of mass, capture point and planned ZMP over time")).toBeInTheDocument();
    expect(screen.getByLabelText("Height of each sole above the floor over time")).toBeInTheDocument();
    expect(screen.getByLabelText("Floor force on each foot over time")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download as CSV" })).toBeInTheDocument();
    expect(screen.getByText(/not a validation of the real robot/)).toBeInTheDocument();
    // The feet are drawn as contacts; the pose list has the start, each landing and the end.
    expect(await screen.findByText("3d left_ankle_roll_link (contact)")).toBeInTheDocument();
    const pose = screen.getByRole("combobox", { name: "Pose of the robot to show" });
    expect(Array.from((pose as HTMLSelectElement).options).map((o) => o.text.split(" (")[0])).toEqual([
      "start",
      "step 1 down",
      "step 2 down",
      "end",
    ]);
    fireEvent.change(pose, { target: { value: "0" } });
    expect(screen.getByRole("img", { name: /the robot at start, with the planned footholds in 3D/ })).toBeInTheDocument();
  });

  it("says where the step gate stopped the walk and that the robot stood, or that it fell", () => {
    const stopped: HumanoidWalk = {
      ...walk,
      mujoco: {
        ...walk.walk,
        plant: "mujoco",
        walked: false,
        steps_completed: 1,
        stopped: { time_s: 2.3, before_step: 2, reason: "the stance foot was not flat on the floor" },
        comparison: { ...walk.mujoco!.comparison!, same_verdict: false, same_steps: false },
      },
    };
    wrap(<HumanoidWalkView walk={stopped} />);
    expect(screen.getByText("stopped and stood")).toBeInTheDocument();
    expect(screen.getByText("MuJoCo differs")).toBeInTheDocument();
    expect(screen.getByText("before step 2 at 2.3 s: the stance foot was not flat on the floor")).toBeInTheDocument();

    expect(walkVerdict({ ...walk.walk, walked: false, fell: { time_s: 1.9, reason: "the base tilted past 45 degrees" } })).toEqual({
      label: "fell",
      tone: "refused",
      detail: "at 1.9 s: the base tilted past 45 degrees",
    });
  });

  it("a walk on soft soles says how far the pad was pressed", () => {
    const base = walk;
    const onSoles: HumanoidWalk = {
      ...base,
      floor: { ...base.floor, native: { ...base.floor.native, peak_depth_mm: 0.2812 } },
      sole: {
        pad: sole.pad,
        patch_mm: sole.patch_mm,
        law: sole.law,
        damping_n_s_per_m: sole.law.damping_n_s_per_m,
        one_foot_sink_mm: sole.one_foot_sink_mm,
        receipt_sha256: sole.receipt_sha256,
      },
    };
    wrap(<HumanoidWalkView walk={onSoles} />);
    expect(screen.getByText(/On soft soles: 8 mm of pad at 0.5 MPa, sinking 0.2812 mm at most during the walk\./)).toBeInTheDocument();
  });

  it("says how far the robot's own sensors put it off the truth, and where the ROS 2 bag is", () => {
    const est = walk.state_estimate;
    expect(est).toBeDefined();
    if (!est) return;
    wrap(<HumanoidWalkView walk={walk} />);
    const section = screen.getByRole("region", { name: "What the robot's own sensors tell it" });
    expect(section).toHaveTextContent(`An IMU in ${est.imu_link}, 14-bit joint encoders`);
    expect(section).toHaveTextContent(`${formatNumber(est.orientation.peak_tilt_error_deg)} deg`);
    expect(section).toHaveTextContent(`${formatNumber(est.position.peak_error_mm)} mm`);
    expect(screen.getByRole("img", { name: "How far the estimated pelvis position is from the true one over time" })).toBeInTheDocument();
    expect(section).toHaveTextContent("ros2 bag play robots/formamech_demo_biped.walk_bag");
    expect(section).toHaveTextContent("/imu/data");
    expect(screen.getByRole("button", { name: "Download the estimate as CSV" })).toBeInTheDocument();
  });

  it("leaves the sensor section out of a walk run without sensors", () => {
    const { state_estimate: _dropped, ...bare } = walk;
    wrap(<HumanoidWalkView walk={bare} />);
    expect(screen.queryByRole("region", { name: "What the robot's own sensors tell it" })).toBeNull();
  });

  it("leads to the controller as C code from a walk that got there, and only from one", () => {
    const next_step = "export.humanoid_controller_c99";
    const { unmount } = wrap(<HumanoidWalkView walk={{ ...walk, controller: { file: "robots/r.controller.json", next_step } }} />);
    expect(screen.getByRole("link", { name: "Get it as C code for the robot" })).toHaveAttribute(
      "href",
      `/p/robotics?controller=robot#vt-${next_step}`,
    );
    unmount();
    wrap(<HumanoidWalkView walk={walk} />);
    expect(screen.queryByRole("link", { name: "Get it as C code for the robot" })).toBeNull();
  });
});
