import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { PartStiffnessView, RobotExportView, Ros2PackageView } from "../components/RobotExportResults";
import { RobotMountView } from "../components/RobotResults";
import { capabilityLabel } from "../lib/labels";
import {
  type PartStiffness,
  type Ros2Package,
  type RobotExport,
  isPartStiffness,
  isRobotExport,
  isRos2Package,
  stiffnessUnit,
} from "../lib/robotExports";
import type { RobotMount } from "../lib/robotics";
import { runsAsJob } from "../lib/run";
// Real outputs of the harness on a TPU finger and the demo arm (tests/harness/test_robot_export_capabilities.py keeps them current).
import fixture from "./robotExports.fixture.json";

const stiffness = fixture.stiffness as unknown as PartStiffness;
const mount = fixture.mount as unknown as RobotMount;
const exported = fixture.export as unknown as RobotExport;
const ros2 = fixture.ros2 as unknown as Ros2Package;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("robot exports", () => {
  it("tells each result apart by its schema", () => {
    expect(isPartStiffness(stiffness)).toBe(true);
    expect(isRobotExport(exported)).toBe(true);
    expect(isRos2Package(ros2)).toBe(true);
    expect(isRobotExport(ros2)).toBe(false);
    expect(isPartStiffness({ stiffness_6x6: [] })).toBe(false);
  });

  it("names the capabilities in plain words and runs the FEM step as a job", () => {
    expect(capabilityLabel("robotics.part_interface_stiffness")).toBe("Measure your part's stiffness");
    expect(capabilityLabel("export.robot_model")).toBe("Export your robot to URDF, MJCF and USD");
    expect(capabilityLabel("export.ros2_robot_safety_package")).toBe("Generate a ROS 2 safety node");
    expect(runsAsJob({ name: "robotics.part_interface_stiffness", cost_class: "SOLVER_ORACLE" })).toBe(true);
  });

  it("gives each 6x6 entry its unit", () => {
    expect(stiffnessUnit(0, 0)).toBe("N/mm");
    expect(stiffnessUnit(0, 4)).toBe("N/rad");
    expect(stiffnessUnit(4, 0)).toBe("N");
    expect(stiffnessUnit(5, 5)).toBe("N mm/rad");
  });

  it("shows the part's springs and full stiffness, labelled as numerical", () => {
    wrap(<PartStiffnessView result={stiffness} />);
    expect(screen.getByRole("heading", { name: "Interface stiffness of the part" })).toBeInTheDocument();
    expect(screen.getByText("numerical, not tested on a rig")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Springs of the part at its elastic centre" }).querySelectorAll("tbody tr")).toHaveLength(6);
    expect(screen.getByRole("table", { name: "6 by 6 interface stiffness" }).querySelectorAll("tbody tr")).toHaveLength(6);
    expect(screen.getByText(/30, 6, 4 mm/)).toBeInTheDocument();
  });

  it("marks a mount that carries the part's springs", () => {
    wrap(<RobotMountView result={mount} />);
    expect(screen.getByText("elastic mount")).toBeInTheDocument();
    expect(screen.getByText(/^stiffness /)).toHaveAttribute("title", mount.compliance?.stiffness_sha256);
  });

  it("lists each exported file with its check, and the compliant time step", () => {
    wrap(<RobotExportView result={exported} />);
    const rows = within(screen.getByRole("table", { name: "Exported files" })).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(4);
    const [, urdf, , usd] = rows as [HTMLElement, HTMLElement, HTMLElement, HTMLElement];
    expect(within(urdf).getByText("read back")).toBeInTheDocument();
    expect(within(urdf).getByText(/^mass matrix within/)).toBeInTheDocument();
    expect(within(usd).getByText("written")).toBeInTheDocument();
    expect(within(usd).getByText("not read back here")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Download" })).toHaveLength(4);
    expect(screen.getByText("Compliant part")).toBeInTheDocument();
    expect(screen.getByText(/URDF has no joint springs/)).toBeInTheDocument();
  });

  it("shows the limits the ROS 2 node enforces in degrees", () => {
    wrap(<Ros2PackageView result={ros2} />);
    expect(screen.getByText("guard logic tested, not run on ROS here")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Limits the node enforces" }).querySelectorAll("tbody tr")).toHaveLength(6);
    expect(screen.getAllByText(/-180 to 180 deg/).length).toBeGreaterThan(0);
  });
});
