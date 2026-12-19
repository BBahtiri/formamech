import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { JointDrivesFitView, JointExcitationView, SimulatedJointLogView } from "../components/JointDriveResults";
import { hintFor } from "../components/ProjectFileWidget";
import {
  type JointDrivesFit,
  type JointExcitation,
  type SimulatedJointLog,
  isJointDrivesFit,
  isJointExcitation,
  isSimulatedJointLog,
} from "../lib/jointDrives";
import { capabilityLabel } from "../lib/labels";
import { runsAsJob } from "../lib/run";
// Real outputs of the harness on the demo arm (tests/harness/test_joint_drive_capabilities.py keeps them current).
import fixture from "./jointDrives.fixture.json";

const excitation = fixture.excitation as unknown as JointExcitation;
const simulated = fixture.simulated as unknown as SimulatedJointLog;
const fit = fixture.fit as unknown as JointDrivesFit;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("joint drives", () => {
  it("tells each result apart by its schema", () => {
    expect(isJointExcitation(excitation)).toBe(true);
    expect(isSimulatedJointLog(simulated)).toBe(true);
    expect(isJointDrivesFit(fit)).toBe(true);
    expect(isJointDrivesFit(excitation)).toBe(false);
    expect(isSimulatedJointLog({ log_file: "x" })).toBe(false);
  });

  it("names the capabilities and runs the long ones as jobs", () => {
    expect(capabilityLabel("robotics.identify_joint_drives")).toBe("Fit your robot's drives to a logged run");
    expect(runsAsJob({ name: "robotics.simulate_joint_log", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(runsAsJob({ name: "robotics.identify_joint_drives", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(runsAsJob({ name: "robotics.design_joint_excitation", cost_class: "ZERO_SOLVE" })).toBe(false);
    expect(hintFor("log_path")?.suffixes).toEqual([".csv"]);
    expect(hintFor("drives_path")?.suffixes).toEqual([".json"]);
  });

  it("shows the planned motion per joint and what to log", () => {
    wrap(<JointExcitationView result={excitation} />);
    const table = screen.getByRole("table", { name: "Planned motion per joint" });
    const lift = within(table).getByText("shoulder_lift").closest("tr") as HTMLElement;
    expect(within(lift).getByText("unloaded")).toBeInTheDocument();
    expect(within(lift).getByText("crosses zero")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Planned joint positions over time" })).toBeInTheDocument();
    expect(screen.getByText(/motor_<joint>_<unit>/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download the trajectory" })).toBeInTheDocument();
  });

  it("marks a simulated log as simulated and lists the true drives", () => {
    wrap(<SimulatedJointLogView result={simulated} />);
    expect(screen.getByText("simulated, not measured")).toBeInTheDocument();
    expect(screen.getByText("made-up example")).toBeInTheDocument();
    const drives = screen.getByRole("table", { name: "The drives the log was simulated with" });
    const lift = within(drives).getByText("shoulder_lift").closest("tr") as HTMLElement;
    expect(within(lift).getByText("harmonic drive")).toBeInTheDocument();
    expect(screen.getByText(/says nothing about the real robot/)).toBeInTheDocument();
  });

  it("shows each joint's verdict, the reasons and the known answer", () => {
    wrap(<JointDrivesFitView result={fit} />);
    const table = screen.getByRole("table", { name: "Fitted drive per joint" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(fit.report.joints.length);
    const ambiguous = fit.report.joints.filter((j) => j.verdict !== "IDENTIFIED");
    for (const j of ambiguous) {
      const reason = j.reasons[0] as string;
      const item = screen.getByText((_, el) => el?.tagName === "LI" && (el.textContent ?? "").includes(reason));
      expect(within(item).getByText(j.joint)).toBeInTheDocument();
    }
    expect(screen.getByRole("table", { name: "Fitted against true drive values" })).toBeInTheDocument();
    expect(screen.getByText("Written into the robot")).toBeInTheDocument();
    expect(screen.getByText(/calibration on measured data, not a validation/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download the drives" })).toBeInTheDocument();
  });
});
