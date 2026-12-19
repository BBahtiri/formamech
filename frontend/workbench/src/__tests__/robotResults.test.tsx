import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import {
  RobotFigure,
  RobotImportView,
  RobotMountView,
  RobotMpcView,
  RobotPoseView,
  RobotReachView,
} from "../components/RobotResults";
import { hintFor } from "../components/ProjectFileWidget";
import { capabilityLabel } from "../lib/labels";
import {
  type RobotImport,
  type RobotMount,
  type RobotMpc,
  type RobotPose,
  type RobotReach,
  isRobotImport,
  isRobotMpc,
  isRobotPose,
  isRobotReach,
  projectSegments,
} from "../lib/robotics";
import { runsAsJob } from "../lib/run";
// Real outputs of the Python runs on the demo arm (tests/robotics/test_robot_fixture.py keeps them current).
import fixture from "./robotResults.fixture.json";

const imp = fixture.imp as unknown as RobotImport;
const pose = fixture.pose as unknown as RobotPose;
const reach = fixture.reach as unknown as RobotReach;
const mpc = fixture.mpc as unknown as RobotMpc;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("bring your own robot", () => {
  it("tells each result apart by its schema, not by a field another run also has", () => {
    expect(isRobotImport(imp)).toBe(true);
    expect(isRobotPose(pose)).toBe(true);
    expect(isRobotReach(reach)).toBe(true);
    expect(isRobotMpc(mpc)).toBe(true);
    expect(isRobotPose(reach)).toBe(false);
    expect(isRobotReach({ tip_error_mm: [1] })).toBe(false);
  });

  it("shows the imported robot's joints, mass and tool link", () => {
    wrap(<RobotImportView result={imp} />);
    expect(screen.getByRole("heading", { name: "formamech_demo_arm" })).toBeInTheDocument();
    expect(screen.getByText("ready for dynamics")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Joints of the robot" });
    expect(table.querySelectorAll("tbody tr")).toHaveLength(6);
    expect(screen.getAllByText("-180 to 180 deg").length).toBeGreaterThan(0);
    expect(screen.getByText("-100 to 100 deg")).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: /the robot at its home pose/ })).toHaveLength(2);
  });

  it("says when an imported robot can only do kinematics, and which links lack mass", () => {
    const light: RobotImport = { ...imp, dynamics: { ready: false, massless_links: ["wrist_3_link"] } };
    wrap(<RobotImportView result={light} />);
    expect(screen.getByText("kinematics only: links without mass")).toBeInTheDocument();
    expect(screen.getByText("wrist_3_link")).toBeInTheDocument();
  });

  it("reports the pose, the holding torques and the heaviest payload", () => {
    wrap(<RobotPoseView result={pose} />);
    expect(screen.getByText("inside the joint limits")).toBeInTheDocument();
    expect(screen.getByText("holds the payload")).toBeInTheDocument();
    expect(screen.getByText("Heaviest payload it can hold here")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Joints at this pose" }).querySelectorAll("tbody tr")).toHaveLength(6);
  });

  it("says when dynamics are unavailable instead of showing zero torques", () => {
    const noMass: RobotPose = { ...pose, dynamics: { available: false, reason: "these moving links carry no mass" } };
    wrap(<RobotPoseView result={noMass} />);
    expect(screen.getByText("not available")).toBeInTheDocument();
    expect(screen.getByText("these moving links carry no mass")).toBeInTheDocument();
    expect(screen.queryByText("Holding torque")).not.toBeInTheDocument();
  });

  it("draws the reach before and after, with the obstacle", () => {
    const { container } = wrap(<RobotReachView run={reach} />);
    expect(screen.getByText("Reach a target")).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: /before and after/ })).toHaveLength(2);
    expect(container.querySelectorAll("circle[stroke='var(--danger)']").length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: "Tool error per update" })).toBeInTheDocument();
  });

  it("compares the MPC with and without the filter and shows the table it must stay above", () => {
    const { container } = wrap(<RobotMpcView run={mpc} />);
    expect(screen.getAllByText("Without the filter").length).toBeGreaterThan(0);
    expect(screen.getAllByText("With the filter").length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: "Clearance over time" })).toBeInTheDocument();
    // The floor is drawn in the side view only.
    expect(container.querySelectorAll("rect[fill='var(--danger-tint)']")).toHaveLength(1);
  });

  it("says when the filter's hold had to be softened, and stays quiet when it did not", () => {
    wrap(<RobotMpcView run={mpc} />);
    expect(screen.queryByText("Filter's hold softened")).not.toBeInTheDocument();
    wrap(<RobotMpcView run={{ ...mpc, backup_gain_scale: 0.64 }} />);
    expect(screen.getByText("Filter's hold softened")).toBeInTheDocument();
    expect(screen.getByText("64% of the gains")).toBeInTheDocument();
  });

  it("shows the mounted part's mass", () => {
    const mount: RobotMount = {
      schema: "formamech.robot-mounted-part-v1",
      link: "formamech_part",
      parent_link: "tool_tip",
      mesh_sha256: "cd".repeat(32),
      density_kg_m3: 2700,
      volume_mm3: 200000,
      mass_kg: 0.54,
      com_in_part_mm: [0, 0, 20],
      bounding_box_mm: [100, 50, 40],
      robot_total_mass_kg: 18.24,
      robot_file: "robots/formamech_demo_arm.robot.json",
      model_sha256: "ef".repeat(32),
      receipt_sha256: "01".repeat(32),
      scope: "Rigid mass properties.",
    };
    wrap(<RobotMountView result={mount} />);
    expect(screen.getByText("0.54 kg")).toBeInTheDocument();
    expect(screen.getByText("Part mounted on tool_tip")).toBeInTheDocument();
  });

  it("projects each joint segment and skips the floor in the top view", () => {
    const segs = projectSegments(imp.home_drawing, 0, 1);
    expect(segs).toHaveLength(imp.home_drawing.segments.length);
    const { container } = render(
      <RobotFigure layers={[{ drawing: imp.home_drawing, style: "pose" }]} floorZ={0} label="test" />,
    );
    expect(container.querySelectorAll("svg")).toHaveLength(2);
    expect(container.querySelectorAll("rect")).toHaveLength(1);
  });

  it("wires the robot capabilities into the rest of the Workbench", () => {
    expect(hintFor("robot_path")?.suffixes).toEqual([".urdf", ".xml"]);
    expect(runsAsJob({ name: "control.robot_mpc_track", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(runsAsJob({ name: "control.robot_reach_clik", cost_class: "ZERO_SOLVE" })).toBe(false);
    expect(capabilityLabel("robotics.import_robot")).toBe("Import your robot (URDF, MJCF)");
  });
});
