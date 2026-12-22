import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { FingertipPadView } from "../components/FingertipPadView";
import { RobotGripView } from "../components/RobotResults";
import { capabilityLabel } from "../lib/labels";
import { type FingertipPad, type RobotGrip, isFingertipPad, isRobotGrip } from "../lib/robotics";
import { runsAsJob } from "../lib/run";
// Real outputs of robotics.fingertip_pad and of a grip check that reads it
// (tests/harness/test_robot_capabilities.py keeps their fields in step).
import fixture from "./fingertipPad.fixture.json";

const tip = fixture.pad as unknown as FingertipPad;
const grip = fixture.grasp as unknown as RobotGrip;
const show = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("your own fingertip", () => {
  it("is a background job that spends FEM solves, with a plain label", () => {
    expect(runsAsJob({ name: "robotics.fingertip_pad", cost_class: "SOLVER_ORACLE" })).toBe(true);
    expect(capabilityLabel("robotics.fingertip_pad")).toBe("Put your own soft fingertip on the robot");
    expect(isFingertipPad(tip)).toBe(true);
    expect(isRobotGrip(grip)).toBe(true);
    expect(isFingertipPad(grip)).toBe(false);
  });

  it("shows what the fingertip holds at each squeeze, where it applies and its scope", () => {
    show(<FingertipPadView tip={tip} />);
    expect(screen.getByText("Your fingertip on formamech_demo_arm")).toBeInTheDocument();
    expect(screen.getByText("Starts to lose the object at")).toBeInTheDocument();
    expect(screen.getByText(/half the contact slips there, before the 12 N that friction times squeeze promises/)).toBeInTheDocument();
    expect(screen.getByText(/z_max touches the object, z_min sits on the finger/)).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "What the fingertip holds at each squeeze" });
    expect(within(table).getAllByRole("row")).toHaveLength(tip.levels.length + 1);
    expect(screen.getByRole("img", { name: /Share of the contact that slips/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Squeeze against how far/ })).toBeInTheDocument();
    expect(screen.getByText("robots/formamech_demo_arm.fingertip.json")).toBeInTheDocument();
    expect(screen.getByText(/not a test of the real fingertip/)).toBeInTheDocument();
  });

  it("hands the fingertip to the grip step", () => {
    const onUse = vi.fn();
    show(<FingertipPadView tip={tip} onUse={onUse} />);
    const link = screen.getByRole("link", { name: "check a grip with this fingertip" });
    expect(link).toHaveAttribute("href", expect.stringContaining("controller=robot#vt-robotics.robot_grasp_check"));
    fireEvent.click(link);
    expect(onUse).toHaveBeenCalledOnce();
  });

  it("the grip check names the smallest squeeze the pads hold at, not only the one friction allows", () => {
    show(<RobotGripView grip={grip} />);
    expect(screen.getByText("Your fingertip at tool_tip")).toBeInTheDocument();
    expect(screen.getByText("Your fingertips hold it from")).toBeInTheDocument();
    expect(screen.getByText("5.166 N per contact")).toBeInTheDocument();
    expect(screen.getByText(/friction alone would say 4.086 N/)).toBeInTheDocument();
    expect(screen.getByText("pad holds")).toBeInTheDocument();
  });

  it("says why a squeeze outside the measured range is not checked", () => {
    const far: RobotGrip = {
      ...grip,
      tactile: {
        available: false,
        own_fingertip: true,
        reason: "this contact pushes with 60 N, outside the 4.8 to 20 N your fingertip was measured at",
        fem_solves: 0,
        pads_hold_from: null,
      },
    };
    show(<RobotGripView grip={far} />);
    expect(screen.getByText(/outside the 4.8 to 20 N/)).toBeInTheDocument();
    expect(screen.getByText("no squeeze that was measured")).toBeInTheDocument();
  });
});
