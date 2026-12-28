import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { FlexiblePartView, PartStiffnessView, RobotExportView, Ros2PackageView } from "../components/RobotExportResults";
import { RobotMountView, RobotMpcView } from "../components/RobotResults";
import { capabilityLabel } from "../lib/labels";
import {
  type FlexiblePart,
  type PartStiffness,
  type Ros2Package,
  type RobotExport,
  isFlexiblePart,
  isPartStiffness,
  isRobotExport,
  isRos2Package,
  stiffnessUnit,
} from "../lib/robotExports";
import type { PartHealth, RobotMount, RobotMpc } from "../lib/robotics";
import { runsAsJob } from "../lib/run";
// Real outputs of the harness on a TPU finger and the demo arm (tests/harness/test_robot_export_capabilities.py keeps them current).
import fixture from "./robotExports.fixture.json";
import partHealthArm from "./partHealthArm.fixture.json";

const stiffness = fixture.stiffness as unknown as PartStiffness;
const mount = fixture.mount as unknown as RobotMount;
const exported = fixture.export as unknown as RobotExport;
const ros2 = fixture.ros2 as unknown as Ros2Package;
const fastRun = fixture.mpc as unknown as RobotMpc;
const flexible = fixture.flexible as unknown as FlexiblePart;
const flexiblePart = fixture.flexible_part as unknown as NonNullable<RobotExport["flexible_part"]>;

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

  it("carries the filter a fast run tested on to the ROS 2 node", () => {
    const { unmount } = wrap(<RobotMpcView run={fastRun} />);
    expect(screen.getByText("Filter changed the move")).toBeInTheDocument();
    const rows = screen.getByRole("table", { name: "The same move with other payloads" }).querySelectorAll("tbody tr");
    expect([...rows].map((r) => r.querySelector("td")?.textContent)).toEqual(["0 kg", "4 kg"]);
    expect(screen.getByText(/It keeps .*clear of a floor at 150 mm/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Put this filter in a ROS 2 node" })).toHaveAttribute(
      "href",
      "/p/robotics?controller=robot#vt-export.ros2_robot_safety_package",
    );
    expect(screen.queryByText(/The filter had nothing to do/)).toBeNull();
    unmount();
    const guard = fastRun.guard!;
    const idle = wrap(<RobotMpcView run={{ ...fastRun, guard: { ...guard, acted: false } }} />);
    expect(screen.getByText(/The filter had nothing to do/)).toBeInTheDocument();
    idle.unmount();
    const held = wrap(<RobotMpcView run={{ ...fastRun, guard: { ...guard, file: null } }} />);
    expect(screen.getByText(/Joints were held still, so this filter/)).toBeInTheDocument();
    held.unmount();
    wrap(<RobotMpcView run={{ ...fastRun, guard: { ...guard, clear: false } }} />);
    expect(screen.getByText(/the ROS 2 node does not take this filter/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Put this filter in a ROS 2 node" })).toBeNull();
  });

  it("shows the part behind the filter and keeps an overstressed one off the robot", () => {
    const guard = fastRun.guard!;
    const run = {
      ...fastRun,
      part_health: partHealthArm as unknown as PartHealth,
      // The filtered move takes longer than the one without the filter: both are drawn.
      closed_loop: { ...fastRun.closed_loop, part_peak_utilisation: 0.88, arrived: true, part_utilisation: fastRun.closed_loop.joint_positions.map(() => 0.8) },
      unfiltered: {
        ...fastRun.unfiltered!,
        joint_positions: fastRun.unfiltered!.joint_positions.slice(0, -3),
        clearance_mm: fastRun.unfiltered!.clearance_mm!.slice(0, -3),
        part_utilisation: fastRun.unfiltered!.joint_positions.slice(0, -3).map(() => 1.04),
      },
      payload_checks: (fastRun.payload_checks ?? []).map((c) => ({ ...c, part_peak_utilisation: 0.01 })),
      guard: { ...guard, part_peak_utilisation: 0.88 },
    };
    const { unmount } = wrap(<RobotMpcView run={run} />);
    expect(screen.getByText("your part: within its limits")).toBeInTheDocument();
    for (const name of ["Peak stress in your part over time, as a share of its limit", "Clearance over time"]) {
      const chart = screen.getByRole("img", { name }).closest("figure")!;
      expect(within(chart).getAllByText("Without the filter").length).toBeGreaterThan(0);
    }
    expect(screen.getByRole("columnheader", { name: "Your part, share of its stress limit" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Put this filter in a ROS 2 node" })).toBeInTheDocument();
    unmount();
    const idle = wrap(<RobotMpcView run={{ ...run, guard: { ...run.guard, acted: false } }} />);
    expect(screen.getByText(/the controller planned a move that your part survives/)).toBeInTheDocument();
    idle.unmount();
    const heavy = wrap(
      <RobotMpcView run={{ ...run, guard: { ...run.guard, acted: false, part_peak_utilisation: 1.38, part_rest_utilisation: 1.31 } }} />,
    );
    expect(screen.getByText(/The weight alone takes your part to 131% of its stress limit/)).toBeInTheDocument();
    expect(screen.queryByText(/The filter had nothing to do/)).toBeNull();
    heavy.unmount();
    wrap(
      <RobotMpcView
        run={{ ...run, closed_loop: { ...run.closed_loop, arrived: false }, guard: { ...run.guard, part_peak_utilisation: 1.04 } }}
      />,
    );
    expect(screen.getByText("did not get to its target")).toBeInTheDocument();
    expect(screen.getByText(/Your part went over its stress limit behind this filter/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Put this filter in a ROS 2 node" })).toBeNull();
  });

  it("says when no run tested the node's filter and how to test one", () => {
    wrap(<Ros2PackageView result={{ ...ros2, tested_in: null, keeps: ros2.keeps.slice(0, 1) }} />);
    expect(screen.getByText("filter not tested in a run")).toBeInTheDocument();
    expect(screen.getByText("Joints guarded")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "drive the robot with the fast filter" })).toHaveAttribute(
      "href",
      "/p/robotics?controller=robot#vt-control.robot_mpc_track",
    );
  });

  it("shows what the ROS 2 node keeps, with its limits in degrees", () => {
    wrap(<Ros2PackageView result={ros2} />);
    expect(screen.getByText("the filter you tested in simulation")).toBeInTheDocument();
    expect(screen.getByText("not run on ROS here")).toBeInTheDocument();
    expect(screen.getByText("Closest in the test")).toBeInTheDocument();
    expect(screen.getByText("with 0 to 4 kg at the tool; the filter changed the move")).toBeInTheDocument();
    expect(screen.getByText("clear of a floor at 150 mm")).toBeInTheDocument();
    expect(screen.getByText(/108.9 deg\/s/, { selector: "tr:first-child td" })).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Limits the node enforces" }).querySelectorAll("tbody tr")).toHaveLength(6);
    expect(screen.getAllByText(/-180 to 180 deg/).length).toBeGreaterThan(0);
  });

  it("shows the flexible body's modes against the full mesh and the six-spring model", () => {
    expect(isFlexiblePart(flexible)).toBe(true);
    expect(isFlexiblePart(stiffness)).toBe(false);
    expect(capabilityLabel("robotics.reduce_flexible_part")).toBe("Make your part a flexible body");
    expect(runsAsJob({ name: "robotics.reduce_flexible_part", cost_class: "SOLVER_ORACLE" })).toBe(true);
    wrap(<FlexiblePartView result={flexible} />);
    expect(screen.getByRole("heading", { name: "Flexible body of the part" })).toBeInTheDocument();
    expect(screen.getByText("reduced, checked against the full mesh")).toBeInTheDocument();
    const rows = screen.getByRole("table", { name: "Natural frequencies with the mount held" }).querySelectorAll("tbody tr");
    expect(rows).toHaveLength(flexible.clamped_modes.length);
    expect(screen.getByText(/The six-spring model of step 6/)).toBeInTheDocument();
    expect(screen.queryByText("Escalated to the full mesh")).toBeNull();
  });

  it("says when the modes were not enough and gives the full mesh's frequencies", () => {
    wrap(<FlexiblePartView result={{ ...flexible, verdict: "ESCALATED" }} />);
    expect(screen.getByText("escalated: not enough modes")).toBeInTheDocument();
    expect(screen.getByText("Escalated to the full mesh")).toBeInTheDocument();
  });

  it("points an export with the flexible body to Simscape", () => {
    const files = [
      ...exported.files,
      { format: "matlab", path: "formamech_demo_arm.flexible_part.m", sha256: "0".repeat(64) },
    ];
    wrap(<RobotExportView result={{ ...exported, files, flexible_part: flexiblePart }} />);
    expect(screen.getByText("Flexible part")).toBeInTheDocument();
    expect(screen.getByText("Flexible body for Simscape (MATLAB)")).toBeInTheDocument();
    expect(screen.getByText("for Simscape Multibody")).toBeInTheDocument();
  });
});
