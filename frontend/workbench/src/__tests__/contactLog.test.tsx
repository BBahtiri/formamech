import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ContactLogView } from "../components/ContactLogView";
import { WrenchTraceView } from "../components/ControllerResults";
import { RobotStepLink } from "../components/RobotStepLink";
import { type ContactLogCheck, isContactLogCheck } from "../lib/contactLog";
import { capabilityLabel } from "../lib/labels";
// A real output of robotics.contact_log_check on the example log
// (tests/harness/test_contact_log_capability.py keeps its fields in step).
import fixture from "./contactLog.fixture.json";

const check = fixture as unknown as ContactLogCheck;
const show = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
const vary = (slip: Partial<ContactLogCheck["slip"]>, jam: Partial<ContactLogCheck["jam"]> = {}): ContactLogCheck => ({
  ...check,
  slip: { ...check.slip, ...slip },
  jam: { ...check.jam, ...jam },
});

describe("slip and jams in a contact log", () => {
  it("says what happened, when, and how hard to press", () => {
    show(<ContactLogView check={check} />);
    expect(isContactLogCheck(check)).toBe(true);
    expect(screen.getByText("slipped once")).toBeInTheDocument();
    expect(screen.getByText("jammed once")).toBeInTheDocument();
    expect(screen.getByText("5.001 N")).toBeInTheDocument();
    expect(screen.getByText(/7.501 N with safety factor 1.5/)).toBeInTheDocument();
    expect(screen.getByText(/the default; give your own/)).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "What happened in the log" });
    expect(within(table).getAllByRole("row")).toHaveLength(3);
    expect(within(table).getByText(/jams, 14 mm behind its command, until the log ends/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /limit at which the contact slips/ })).toHaveTextContent("jam");
    expect(screen.getByRole("link", { name: "check the grip" })).toHaveAttribute(
      "href",
      expect.stringContaining("controller=robot#vt-robotics.robot_grasp_check"),
    );
    expect(screen.getByText(/not a trained detector/)).toBeInTheDocument();
  });

  it("says when it lists only the longest stretches", () => {
    show(<ContactLogView check={vary({ event_count: 80 })} />);
    expect(screen.getByText(/81 stretches were found; the 2 longest are listed/)).toBeInTheDocument();
  });

  it("does not count slips when friction cannot explain the sideways force", () => {
    show(<ContactLogView check={vary({ one_surface: false, friction_shown: 2.2 })} />);
    expect(screen.getByText("slip cannot be told")).toBeInTheDocument();
    expect(screen.queryByText("slipped once")).toBeNull();
    expect(screen.getByText(/carried 2.2 times its press sideways/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "check the grip" })).toBeNull();
  });

  it("says why a jam was not checked, and when the fingertip was never measured that hard", () => {
    show(
      <ContactLogView
        check={vary(
          { limit: "own_fingertip", press_with_at_least_n: null, suggested_press_n: null, measured_range_n: [5, 20], share_outside_measured_squeezes: 0.25 },
          { checked: false, reason: "the log has no tool position", events: [], jam_count: 0, event_count: 0 },
        )}
      />,
    );
    expect(screen.getByText("jam not checked")).toBeInTheDocument();
    expect(screen.getByText("the log has no tool position")).toBeInTheDocument();
    expect(screen.getByText("more than 20 N")).toBeInTheDocument();
    expect(screen.getByText(/25% of the contact pressed outside/)).toBeInTheDocument();
  });

  it("is where an imported log leads, on its own tab", () => {
    expect(capabilityLabel("robotics.contact_log_check")).toBe("Check a contact log for slip and jams");
    const onUse = vi.fn();
    show(
      <WrenchTraceView
        onUse={onUse}
        trace={{
          source_simulator: "mujoco",
          body_name: "tool",
          sample_count: 2,
          duration_s: 1,
          peak_force_n: 1,
          peak_torque_n_mm: 0,
          trace_sha256: "a".repeat(64),
          times_s: [0, 1],
          force_magnitude_n: [0, 1],
          torque_magnitude_n_mm: [0, 0],
          points_shown: 2,
          input_path: "log.csv",
          has_position: false,
          has_commanded_position: false,
        }}
      />,
    );
    expect(screen.getByText(/no commanded position/)).toBeInTheDocument();
    const link = screen.getByRole("link", { name: "check this log for slip and jams" });
    expect(link).toHaveAttribute("href", expect.stringContaining("controller=import#vt-robotics.contact_log_check"));
    fireEvent.click(link);
    expect(onUse).toHaveBeenCalledOnce();
  });

  it("the robot's other steps keep their tab", () => {
    show(<RobotStepLink capability="robotics.robot_pose" />);
    expect(screen.getByRole("link")).toHaveAttribute("href", expect.stringContaining("controller=robot#"));
  });
});
