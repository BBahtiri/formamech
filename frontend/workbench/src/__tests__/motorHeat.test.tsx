import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { MotorHeatLink } from "../components/MotorHeatLink";
import { MotorHeatView, MotorThermalFitView, WarmUpLogView } from "../components/MotorHeatResults";
import { capabilityLabel } from "../lib/labels";
import {
  type MotorHeat,
  type MotorThermalFit,
  type WarmUpLog,
  duration,
  heatVerdict,
  hottestFirst,
  isMotorHeat,
  isMotorThermalFit,
  isWarmUpLog,
  timeAxis,
} from "../lib/motorHeat";
import { runsAsJob } from "../lib/run";
import { fieldLabel } from "../lib/schemaLabels";
// Real outputs of the harness on the demo arm (tests/harness/test_motor_heat_capabilities.py keeps them current).
import fixture from "./motorHeat.fixture.json";

const example = fixture.example as unknown as MotorHeat;
const over = fixture.over as unknown as MotorHeat;
const simulated = fixture.simulated as unknown as WarmUpLog;
const fit = fixture.fit as unknown as MotorThermalFit;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("motor heat", () => {
  it("tells each result apart by its schema and names the capabilities", () => {
    expect(isMotorHeat(example) && isMotorHeat(over)).toBe(true);
    expect(isWarmUpLog(simulated)).toBe(true);
    expect(isMotorThermalFit(fit)).toBe(true);
    expect(isMotorHeat(fit)).toBe(false);
    expect(capabilityLabel("robotics.motor_heat")).toBe("How long until a motor overheats");
    expect(runsAsJob({ name: "robotics.identify_motor_thermal", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(runsAsJob({ name: "robotics.motor_heat", cost_class: "ZERO_SOLVE" })).toBe(false);
  });

  it("labels the motor's datasheet values with their units", () => {
    expect(fieldLabel("winding_housing_k_per_w")).toBe("Winding housing (K/W)");
    expect(fieldLabel("torque_constant_nm_per_a", "Torque constant")).toBe("Torque constant (N·m/A)");
    expect(fieldLabel("winding_resistance_ohm")).toBe("Winding resistance (Ω)");
    expect(fieldLabel("copper_loss_w_per_nm2")).toBe("Copper loss (W/(N·m)²)");
  });

  it("reads times and picks the hottest joints", () => {
    expect(duration(45.3)).toBe("45 s");
    expect(duration(550.5)).toBe("9.2 min");
    expect(duration(20000)).toBe("5.6 h");
    expect(timeAxis([0, 60, 600])).toEqual({ x: [0, 1, 10], label: "Time (min)" });
    expect(timeAxis([0, 10]).label).toBe("Time (s)");
    expect(timeAxis([0, 36000]).label).toBe("Time (h)");
    const series = over.series as NonNullable<MotorHeat["series"]>;
    const [first] = hottestFirst(series, 25, 2);
    expect(series.joints[first as number]).toBe("shoulder_lift");
    expect(hottestFirst(series, 25, 2)).toHaveLength(2);
  });

  it("says which motor overheats, after how long, and offers the rest that prevents it", () => {
    const use = vi.fn();
    wrap(<MotorHeatView result={over} onUseRest={use} />);
    expect(screen.getByText("a motor overheats")).toBeInTheDocument();
    expect(screen.getByText("until shoulder_lift is at its limit")).toBeInTheDocument();
    expect(screen.getByText(/the MPC run \(step 10\), there and back,/)).toBeInTheDocument();
    const lift = within(screen.getByRole("table", { name: "Heat per motor" }))
      .getByText("shoulder_lift")
      .closest("tr") as HTMLElement;
    expect(within(lift).getByText("over its limit")).toBeInTheDocument();
    expect(within(lift).getByText("datasheet")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Winding temperature of the motors/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Put this rest into the form" }));
    const rest = over.rest_needed?.rest_s as number;
    const used = use.mock.calls[0]?.[0] as number;
    expect(used).toBeGreaterThan(rest);
    expect(used).toBeLessThan(1.3 * rest);
    expect(screen.getByText(/not a substitute for the drive's own over-temperature protection/)).toBeInTheDocument();
  });

  it("never shows a pass for made-up motors", () => {
    wrap(<MotorHeatView result={example} />);
    expect(heatVerdict(example).label).toBe("not judged");
    expect(screen.getByText("made-up motor values")).toBeInTheDocument();
    expect(screen.queryByText("can keep going")).toBeNull();
    expect(screen.getAllByText("made-up example")).toHaveLength(example.joints.length);
    expect(screen.queryByRole("button", { name: "Put this rest into the form" })).toBeNull();
  });

  it("shows a run without motor values as not judged", () => {
    const bare: MotorHeat = {
      ...example,
      series: null,
      reasons: ["no thermal values for elbow"],
      joints: [{ joint: "elbow", torque_unit: "N m", rms_torque: 12, friction_source: "robot file", motor_source: null, judged: false }],
    };
    wrap(<MotorHeatView result={bare} />);
    expect(screen.getByText("none given")).toBeInTheDocument();
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryByText("First motor over its limit")).toBeNull();
  });

  it("words a pass for the time asked and for ever", () => {
    const pass: MotorHeat = { ...over, verdict: "PASS" };
    expect(heatVerdict(pass).label).toBe("can keep going");
    expect(heatVerdict({ ...pass, asked: { ...pass.asked, duration_s: 1800 } }).label).toBe("lasts 30 min");
  });

  it("marks a simulated warm-up as simulated and lists its motors", () => {
    wrap(<WarmUpLogView result={simulated} />);
    expect(screen.getByText("simulated, not measured")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "The motors the log was simulated with" });
    expect(within(table).getAllByRole("row")).toHaveLength(simulated.motors.length + 1);
    expect(screen.getByRole("button", { name: "Download the log" })).toBeInTheDocument();
    expect(screen.getByText(/says nothing about the real robot/)).toBeInTheDocument();
  });

  it("shows each motor's verdict, the reasons, the curves and the known answer", () => {
    wrap(<MotorThermalFitView result={fit} />);
    expect(screen.getByText("simulated log")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Fitted thermal values per motor" });
    expect(within(table).getAllByText("identified")).toHaveLength(fit.report.identified_joints.length);
    const wrist = fit.report.joints.find((j) => j.joint === "wrist_3");
    expect(screen.getByText((_, el) => el?.tagName === "LI" && (el.textContent ?? "").includes(wrist?.reasons[0] as string))).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Measured and fitted temperatures of shoulder_lift", hidden: true })).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Fitted against true thermal values" })).toBeInTheDocument();
    expect(screen.getByText("a fit to a simulated log is not kept as your robot's motors")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Download the motors" })).toBeNull();
  });

  it("links a run that kept its torques to the check, and nothing otherwise", () => {
    const run = { file: "robots/arm.run.csv", sha256: "0", samples: 100, next_step: "robotics.motor_heat" };
    wrap(<MotorHeatLink run={run} what="walking" />);
    expect(screen.getByRole("link", { name: "Check how long the motors can keep walking" })).toHaveAttribute(
      "href",
      "/p/robotics?controller=robot#motor-heat",
    );
    const { container } = wrap(<MotorHeatLink run={undefined} what="walking" />);
    expect(container).toBeEmptyDOMElement();
  });
});
