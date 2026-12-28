import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render as renderAlone, screen, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { WorkingLimitsView } from "../components/WorkingLimitsView";
import { capabilityLabel } from "../lib/labels";
import {
  type MoveLimits,
  type WalkLimits,
  curveOf,
  edgeInWords,
  isWorkingLimits,
  limitsCsv,
  lookAtEdge,
  paceOf,
  restInWords,
} from "../lib/workingLimits";
// Real reports: the demo arm with a thin bracket after its last move, and the demo biped with motors and a part.
import moveFixture from "./workingLimitsMove.fixture.json";
import walkFixture from "./workingLimitsWalk.fixture.json";

const move = moveFixture as unknown as MoveLimits;
const walk = walkFixture as unknown as WalkLimits;
const render = (ui: ReactElement) =>
  renderAlone(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("payload and speed limits", () => {
  it("says how heavy and how fast an arm can work and what stops it", () => {
    render(<WorkingLimitsView result={move} />);
    expect(isWorkingLimits(move)).toBe(true);
    expect(capabilityLabel("robotics.working_limits")).toBe("How heavy and how fast your robot can work");
    expect(screen.getByText("computed, not a rating")).toBeInTheDocument();
    expect(screen.getByText("12.84 kg", { selector: ".stat-value, .stat-value *" })).toBeInTheDocument();
    expect(screen.getByText("more, and shoulder_lift runs out of torque")).toBeInTheDocument();
    expect(screen.getByText("faster, and shoulder_pan is at its top speed")).toBeInTheDocument();
    const edge = within(screen.getByRole("table", { name: /fastest for each payload/ })).getAllByRole("row");
    expect(edge).toHaveLength(1 + move.limits.length);
    expect(edge[5]).toHaveTextContent(/9.076 kg.*1.322 s a move.*the part reaches its stress limit at \(7, 14, 0\) mm.*Joint speed 99%, Joint torque 77%/);
    const driven = within(screen.getByRole("table", { name: /own position control/ })).getAllByRole("row");
    expect(driven.at(-1)).toHaveTextContent(/90% of shoulder_lift.*100% of its limit.*holds/);
    expect(screen.getByText(/Not a rating of the robot and not a safety certificate/)).toBeInTheDocument();
  });

  it("shows which limits were not judged and where to give what is missing", () => {
    render(<WorkingLimitsView result={move} />);
    expect(screen.getByText(/no thermal values of the motors yet/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: capabilityLabel("robotics.motor_heat") })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: capabilityLabel("robotics.robot_grasp_check") })).toBeInTheDocument();
  });

  it("draws the edge and each limit alone, and only where that limit was reached", () => {
    render(<WorkingLimitsView result={move} />);
    expect(screen.getByRole("img", { name: /how fast each limit alone would allow/ })).toBeInTheDocument();
    const pace = paceOf(move);
    expect(pace.axis).toBe("Top speed of the payload (mm/s)");
    const part = curveOf(move, "part", pace);
    const reached = move.limits.filter((e) => e.each.some((c) => c.what === "part" && c.reached));
    expect(part.x).toEqual(reached.map((e) => e.payload_kg));
    expect(part.x.length).toBeLessThan(move.limits.length);
    expect(curveOf(move, "motor_heat", pace)).toEqual({ x: [], y: [] });
  });

  it("counts moves a minute when the tool only turns on the spot", () => {
    const turns: MoveLimits = {
      ...move,
      limits: move.limits.map((e) => ({ ...e, move_time_s: 1.5, tool_speed_mm_s: 0 })),
    };
    const pace = paceOf(turns);
    expect(pace.axis).toBe("Moves a minute");
    expect(turns.limits.map(pace.of)).toEqual(turns.limits.map(() => 40));
  });

  it("shows every walk that was tried and the fastest that kept every limit", () => {
    const go = vi.fn();
    render(<WorkingLimitsView result={walk} onLookAt={go} />);
    expect(screen.getByText(new RegExp(`${walk.walks.length} walks were tried.*got there in MuJoCo too`))).toBeInTheDocument();
    expect(screen.getByText("the heaviest that was asked for, the robot may take more")).toBeInTheDocument();
    expect(screen.getByText("Every limit that FormaMech knows for this task was judged.")).toBeInTheDocument();
    expect(edgeInWords(walk, 0)).toBe("359.8 mm/s");
    fireEvent.click(screen.getByText("Look at the walk with the heaviest payload"));
    expect(go).toHaveBeenCalledOnce();
  });

  it("says so when the robot cannot carry a payload at all", () => {
    const [first] = move.limits;
    const stuck: MoveLimits = {
      ...move,
      limits: [{ ...first!, move_time_s: null, tool_speed_mm_s: null }],
      trials: [],
      warnings: ["Refine the mesh there"],
    };
    render(<WorkingLimitsView result={stuck} />);
    expect(screen.getAllByText("not at all").length).toBeGreaterThan(0);
    expect(screen.queryByRole("table", { name: /own position control/ })).toBeNull();
    expect(screen.getByText("Refine the mesh there")).toBeInTheDocument();
  });

  it("lists the other limits by how much of them is used", () => {
    const stop = { what: "part", by: "x", text: "x" } as const;
    expect(
      restInWords({ part: { share: 1, by: "" }, balance: { share: 0, by: "" }, grasp: { share: null, by: "" }, joint_speed: { share: 0.5, by: "" }, joint_torque: { share: 0.8, by: "" } }, stop),
    ).toBe("Joint torque 80%, Joint speed 50%");
  });

  it("puts the run at the edge into the form and drops what belonged to the run before", () => {
    const patch = lookAtEdge(move, { version: 3, apply: (f) => f });
    expect(patch.version).toBe(4);
    const form = patch.apply({ robot: "a.json", push: { force_n: 1 }, steps: 80, mujoco_check: true });
    expect(form).toMatchObject({ ...move.look_at!.arguments, mujoco_check: true });
    expect(form).not.toHaveProperty("push");
    expect(form).not.toHaveProperty("steps");
  });

  it("writes one CSV row for each payload", () => {
    const rows = limitsCsv(move).trim().split(/\r?\n/);
    expect(rows[0]?.split(",")).toEqual(expect.arrayContaining(["payload_kg", "move_time_s", "tool_speed_mm_s", "part_share"]));
    expect(rows).toHaveLength(1 + move.limits.length);
    expect(limitsCsv(walk).split(/\r?\n/)[0]).toMatch(/^payload_kg,step_length_mm,speed_mm_s,/);
    expect(limitsCsv(walk)).not.toContain("balance_share");
  });
});
