import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render as renderAlone, screen, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { MultiLineChart } from "../components/MultiLineChart";
import { RunBandView } from "../components/RunBandView";
import { capabilityLabel } from "../lib/labels";
import { type LogAgainstBand, type RunBand, bandCsv, casesOf, countLog, firstJoint, isRunBand } from "../lib/runBand";
// A real report: the demo arm with a bracket, and the log of an arm in MuJoCo that carried 1.2 kg too much.
import fixture from "./runBand.fixture.json";

const heavy = fixture as unknown as RunBand;
const plan: RunBand = { ...heavy, log: null };
const withLog = (change: Partial<LogAgainstBand>): RunBand => ({ ...heavy, log: { ...heavy.log!, ...change } });
const render = (ui: ReactElement) =>
  renderAlone(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("real robot against the plan", () => {
  it("says how far the robot may be off, what limits it, and what is worth finding out", () => {
    render(<RunBandView result={plan} />);
    expect(isRunBand(plan)).toBe(true);
    expect(capabilityLabel("robotics.run_band")).toBe("How far the real robot may be off");
    expect(screen.getByText("computed, no log of the robot yet")).toBeInTheDocument();
    expect(screen.getByText("1.7 mm", { selector: ".stat-value, .stat-value *" })).toBeInTheDocument();
    expect(screen.getByText("in 9 of 10 cases; half stay within 0.88 mm")).toBeInTheDocument();
    const limits = within(screen.getByRole("table", { name: /close the robots come/ })).getAllByRole("row");
    expect(limits).toHaveLength(4);
    expect(limits[3]).toHaveTextContent(/Stress in your part.*184 MPa.*0 of 200.*at most 1.5% of all such robots/);
    const unknowns = within(screen.getByRole("table", { name: /not known of the real robot/ })).getAllByRole("row");
    expect(unknowns[1]).toHaveTextContent(/Joint friction.*no dry friction.*51%/);
    expect(within(unknowns[1]!).getByRole("link", { name: "Fit the drives to a log of the real robot" })).toBeInTheDocument();
    expect(unknowns.at(-1)).toHaveTextContent(/under 1%.*not worth it for this run/);
    expect(screen.getByText(/no rotor inertia for shoulder_pan/)).toBeInTheDocument();
    expect(screen.getByText(/nothing here is a measurement unless a log/)).toBeInTheDocument();
  });

  it("says that a log does not fit, what explains it and what to do", () => {
    const count = vi.fn();
    render(<RunBandView result={heavy} onCount={count} />);
    expect(screen.getByText("does not fit")).toBeInTheDocument();
    const causes = screen.getByRole("list", { name: "What explains the log" });
    expect(causes).toHaveTextContent(
      "The payload is about 1.3 kg heavier than the robot expects. Weigh the payload and run this again with it.",
    );
    expect(screen.getByRole("table", { name: "Joints that leave the band" })).toHaveTextContent(/elbow.*10% of the log.*1.21 s/);
    expect(screen.queryByText(/does not explain all of it/)).toBeNull();
    fireEvent.click(screen.getByText("Count this log in the life of your part"));
    expect(count).toHaveBeenCalledOnce();
  });

  it("shows the joint that left the band first and any other on request", () => {
    render(<RunBandView result={heavy} />);
    const joint = screen.getByLabelText("Torque of");
    expect(joint).toHaveValue("elbow");
    expect(screen.getByRole("img", { name: "Logged torque of elbow against the band" })).toBeInTheDocument();
    fireEvent.change(joint, { target: { value: "shoulder_lift" } });
    expect(screen.getByRole("img", { name: "Logged torque of shoulder_lift against the band" })).toBeInTheDocument();
    expect(firstJoint(plan)).toBe("elbow");
  });

  it("does not hide what no cause explains", () => {
    const { unmount } = render(<RunBandView result={withLog({ outside_share_left: 0.2 })} />);
    expect(screen.getByText(/does not explain all of it: 20% still lies outside.*collision/)).toBeInTheDocument();
    unmount();
    render(<RunBandView result={withLog({ explained_by: [], outside_share_left: null })} />);
    expect(screen.getByText(/Neither the payload, nor friction or inertia of a joint explains it.*collision/)).toBeInTheDocument();
  });

  it("does not call a simulated log the real robot, or a log of another motion off its path", () => {
    const other = { follows_the_plan: false, starts_at_s: null, most_off_mm: null };
    render(<RunBandView result={withLog({ simulated: true, fits: true, explained_by: [], motion: other })} onCount={vi.fn()} />);
    expect(screen.getByText("The simulated log")).toBeInTheDocument();
    expect(screen.queryByText("The log of the real robot")).toBeNull();
    expect(screen.getByText("fits")).toBeInTheDocument();
    expect(screen.getByText(/did not follow the planned run, so only the torque is compared/)).toBeInTheDocument();
    expect(screen.queryByRole("table", { name: "Joints that leave the band" })).toBeNull();
  });

  it("offers to count the log only when a part is on the robot", () => {
    const { part: _, ...rest } = heavy.limits;
    const without: RunBand = { ...heavy, limits: rest, not_checked: [{ what: "part", why: "no part is mounted", capability: null }] };
    render(<RunBandView result={without} onCount={vi.fn()} />);
    expect(screen.queryByText("Count this log in the life of your part")).toBeNull();
    expect(screen.getByText("Your part was not judged: no part is mounted.")).toBeInTheDocument();
  });

  it("puts the log into the form of the life step and drops what belonged to another entry", () => {
    const patch = countLog(heavy, { version: 2, apply: (f) => f });
    expect(patch.version).toBe(3);
    const form = patch.apply({ action: "remove", entry: "x", times: 3, imu_link: "base", load_factor: 1.2 });
    expect(form).toEqual({
      action: "add",
      robot: heavy.robot_file,
      log_path: "real_heavy.csv",
      base_is_fixed: true,
      load_factor: 1.2,
    });
  });

  it("says a share as people do and writes the band with units", () => {
    expect([0.9, 0.95, 0.8, 0.99, 0.925].map(casesOf)).toEqual(["9 of 10", "19 of 20", "8 of 10", "99 of 100", "92.5 of 100"]);
    const rows = bandCsv(heavy).trim().split(/\r?\n/);
    expect(rows[0]).toMatch(/^t_s,tool_off_model_mm,tool_off_most_mm,shoulder_pan_torque_model_N_m,/);
    expect(rows[0]).toContain("elbow_off_high_deg");
    expect(rows).toHaveLength(1 + heavy.series.time_s.length);
  });
});

describe("areas in a chart", () => {
  it("scales the axis to them, names them in the legend and lists them in the data", () => {
    const { container } = renderAlone(
      <MultiLineChart
        x={[0, 1, 2]}
        xLabel="Time (s)"
        yLabel="Torque (N m)"
        ariaLabel="Torque with a band"
        series={[{ label: "Model", y: [1, 2, 1], color: "var(--ink)" }]}
        areas={[{ low: [0, 0, 0], high: [40, 50, 40], label: "9 of 10", color: "var(--chart-1)" }]}
      />,
    );
    const chart = screen.getByRole("img", { name: "Torque with a band" });
    expect(within(chart).getByText("40")).toBeInTheDocument();
    expect(screen.getAllByText(/9 of 10/).length).toBeGreaterThan(0);
    expect(container.querySelector("table")).toHaveTextContent("50");
  });
});
