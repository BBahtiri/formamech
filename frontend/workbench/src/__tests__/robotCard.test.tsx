import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { Envelope, RobotStatus } from "../api/types";
import { RobotCard } from "../components/RobotCard";
import fixture from "./robotStatus.fixture.json";

// Written by the harness: a robot whose friction changed after its safety node was made, then a pose with too much
// payload and a run that records its torques.
const status = fixture as unknown as RobotStatus;

function wrap() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <RobotCard />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const row = (capability: string) => within(screen.getByTestId(`robot-step-${capability}`));

afterEach(() => vi.restoreAllMocks());

describe("robot card", () => {
  it("shows each step's state with its answer, and links to the step", async () => {
    vi.spyOn(api, "robotStatus").mockResolvedValue(status);
    wrap();
    expect(await screen.findByRole("heading", { name: "formamech_demo_arm" })).toBeInTheDocument();
    expect(row("control.robot_mpc_track").getByText("done")).toBeInTheDocument();
    expect(row("robotics.robot_pose").getByText("not good yet")).toBeInTheDocument();
    expect(row("robotics.robot_pose").getByText(/cannot hold 60 kg/)).toBeInTheDocument();
    expect(row("export.ros2_robot_safety_package").getByText("out of date")).toBeInTheDocument();
    expect(row("export.ros2_robot_safety_package").getByText("the robot changed since")).toBeInTheDocument();
    expect(row("robotics.motor_heat").getByRole("link", { name: "Motor heat" })).toHaveAttribute(
      "href",
      "/p/robotics?controller=robot#vt-robotics.motor_heat",
    );
  });

  it("says what to do next and why, and folds away optional steps that were not run", async () => {
    vi.spyOn(api, "robotStatus").mockResolvedValue(status);
    wrap();
    const next = (await screen.findByText("Next")).parentElement as HTMLElement;
    expect(within(next).getByRole("link", { name: "Check a robot pose and payload" })).toBeInTheDocument();
    expect(next).toHaveTextContent("Pose and payload is not good yet: cannot hold 60 kg");
    const fold = screen.getByText(/^Optional steps/).closest("details") as HTMLElement;
    expect(within(fold).getByText("Grasp")).toBeInTheDocument();
    expect(screen.getByText("2 of 6 steps done")).toBeInTheDocument();
  });

  it("names what an open step waits for", async () => {
    const waiting: RobotStatus = {
      ...status,
      steps: [
        {
          capability: "robotics.motor_heat",
          label: "Motor heat",
          asks: "How long can it go on?",
          optional: false,
          state: "to_do",
          detail: null,
          missing: [
            { kind: "robot_run", label: "recorded robot run", status: "stale", path: "robots/a.run.csv", made_by: ["control.robot_mpc_track"] },
          ],
        },
      ],
    };
    vi.spyOn(api, "robotStatus").mockResolvedValue(waiting);
    wrap();
    expect(await screen.findByText(/Needs a recorded robot run made for the robot as it is now/)).toBeInTheDocument();
  });

  it("switches the robot the steps work on", async () => {
    const read = vi.spyOn(api, "robotStatus").mockResolvedValue(status);
    const invoke = vi.spyOn(api, "invoke").mockResolvedValue({ ok: true } as Envelope);
    wrap();
    const choice = await screen.findByLabelText("Work on");
    fireEvent.change(choice, { target: { value: "robots/formamech_demo_biped.robot.json" } });
    await waitFor(() =>
      expect(invoke).toHaveBeenCalledWith(
        "robotics.robot_status",
        { robot: "robots/formamech_demo_biped.robot.json", make_current: true },
        false,
      ),
    );
    await waitFor(() => expect(read).toHaveBeenCalledTimes(2));
  });

  it("stays out of the way until there is a robot, and says when it cannot be read", async () => {
    vi.spyOn(api, "robotStatus").mockResolvedValue({ ...status, robot: null, robots: [] });
    const { container, unmount } = wrap();
    await waitFor(() => expect(api.robotStatus).toHaveBeenCalled());
    expect(container).toBeEmptyDOMElement();
    unmount();
    vi.spyOn(api, "robotStatus").mockRejectedValue(new Error("no robot here"));
    wrap();
    expect(await screen.findByRole("alert")).toHaveTextContent("no robot here");
  });
});
