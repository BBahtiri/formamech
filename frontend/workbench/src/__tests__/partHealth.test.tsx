import { render as renderAlone, screen } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { PartHealthView, lifeLine, partHealthVerdict } from "../components/PartHealthView";
import type { ArmPartGate, HumanoidPartGate, PartHealth, PartInController } from "../lib/robotics";
// A real part_health report of a bracket on a bouncing link (tests/robotics/test_part_health.py checks its fields).
import fixture from "./partHealth.fixture.json";
// The same for an arm behind the fast filter (tests/harness/test_robot_export_capabilities.py checks its fields).
import armFixture from "./partHealthArm.fixture.json";

const passed = fixture as unknown as PartHealth;
const held = armFixture as unknown as PartHealth;
const heldGate = held.gate as ArmPartGate;
const walkGate = passed.gate as HumanoidPartGate;
const inController = walkGate.controller as PartInController;
const render = (ui: ReactElement) => renderAlone(<MemoryRouter>{ui}</MemoryRouter>);

describe("part health on a robot run", () => {
  it("shows a part within its limits with its stress, life, evidence and scope", () => {
    render(<PartHealthView health={passed} />);
    expect(screen.getByText("within its limits")).toBeInTheDocument();
    expect(screen.getByText("The part on pelvis")).toBeInTheDocument();
    expect(screen.getByText("4% of its limit")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Peak von Mises: 7.541 MPa, limit 184 MPa/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Von Mises stress at the hotspot of the part over the walk, with its limit")).toBeInTheDocument();
    expect(screen.getByText("Its own vibration")).toBeInTheDocument();
    expect(screen.getByText("60.85 Hz")).toBeInTheDocument();
    expect(screen.getByText("watched every step")).toBeInTheDocument();
    // No energy bound is claimed for an inertial load, and the banner says so.
    expect(screen.getByText(/no energy bound is claimed/)).toBeInTheDocument();
    expect(screen.getByText(/Not a validation against a physical test/)).toBeInTheDocument();
    expect(screen.getByText(/receipt/)).toBeInTheDocument();
    expect(screen.queryByText("stopped the walk")).toBeNull();
  });

  it("says when the part stopped the walk and why it fails", () => {
    const failed: PartHealth = {
      ...passed,
      verdict: "FAIL",
      reasons: ["the peak von Mises 12 MPa is above the limit 6.667 MPa"],
      gate: {
        ...walkGate,
        stopped_the_walk: true,
        stopped_at: { time_s: 2.07, utilisation: 1.01, reason: "the mounted part reached 101% of its stress limit at 2.07 s" },
      },
    };
    render(<PartHealthView health={failed} />);
    expect(screen.getByText("over its limit")).toBeInTheDocument();
    expect(screen.getByText("stopped the walk")).toBeInTheDocument();
    expect(screen.getByText("stopped at 2.07 s")).toBeInTheDocument();
    expect(screen.getByText("the mounted part reached 101% of its stress limit at 2.07 s")).toBeInTheDocument();
    expect(screen.getByText(/above the limit 6.667 MPa/)).toBeInTheDocument();
  });

  it("does not judge a part whose evidence is too weak, and says what it would need", () => {
    const refused: PartHealth = {
      ...passed,
      verdict: "REFUSED",
      reasons: ["the part rings at 9 Hz with its load"],
      part: { ...passed.part, first_frequency_hz: 9 },
      evidence: { ...passed.evidence, on_a_softer_mount_mpa: 9.31, softer_mount_changes: 0.31 },
      fatigue: { material: passed.fatigue.material, skipped: "no completed step" },
    };
    expect(partHealthVerdict(refused)).toEqual({ label: "not judged", tone: "unverified" });
    expect(lifeLine(refused).value).toBe("not estimated");
    render(<PartHealthView health={refused} />);
    expect(screen.getByText("not judged")).toBeInTheDocument();
    expect(screen.getByText("9 Hz")).toBeInTheDocument();
    expect(screen.getByText(/the peak would be 9.31 MPa/)).toBeInTheDocument();
    expect(screen.getByText(/the part rings at 9 Hz/)).toBeInTheDocument();
  });

  it("words a fatigue life that never ends and one that ends in one cycle", () => {
    expect(lifeLine({ ...passed, fatigue: { ...passed.fatigue, steps_to_crack: null, below_endurance: true } }).value).toBe("no damage");
    expect(lifeLine({ ...passed, fatigue: { ...passed.fatigue, steps_to_crack: null, damage: null } }).value).toBe("fails in one cycle");
    expect(lifeLine(passed).value).toBe("more than 1.00e+12 steps");
    expect(lifeLine({ ...passed, fatigue: { ...passed.fatigue, steps_to_crack: 3.2e8 } }).value).toBe("3.20e+8 steps");
    expect(lifeLine(held).value).toMatch(/ moves$/);
    expect(lifeLine(held).hint).toMatch(/moves there and back/);
  });

  it("shows what the controller of a walk did for the part and how it went without", () => {
    const acted: HumanoidPartGate = {
      ...walkGate,
      peak_utilisation: 0.987,
      controller: { ...inController, held_back_share: 0.4228, gave_way_share: 0.002, without: { peak_utilisation: 1.058, completed: false, steps_completed: 1 } },
    };
    const { unmount } = render(<PartHealthView health={{ ...passed, gate: acted }} />);
    expect(screen.getByText("99% with it, 106% without")).toBeInTheDocument();
    expect(screen.getByText(/the walk ended after 1 step\. It keeps what it plans below 155\.8 MPa and changed the motion in 42\.28% of the control steps; in 0\.2% it gave way to the balance/)).toBeInTheDocument();
    expect(screen.getByText("3% of its limit")).toBeInTheDocument();
    unmount();
    const idle = render(<PartHealthView health={passed} />);
    expect(screen.getByText("4% with it")).toBeInTheDocument();
    expect(screen.getByText(/never had to change the motion/)).toBeInTheDocument();
    idle.unmount();
    render(<PartHealthView health={{ ...passed, gate: { ...walkGate, controller: null } }} />);
    expect(screen.getByText("only watched")).toBeInTheDocument();
  });

  it("says at which pace the part survives, or that slower steps do not help", () => {
    const tried = [
      { times_longer: 1, single_support_s: 0.4, double_support_s: 0.1, speed_mm_s: 180, peak_utilisation: 1.09, completed: false },
      { times_longer: 1.25, single_support_s: 0.5, double_support_s: 0.125, speed_mm_s: 144, peak_utilisation: 0.98, completed: true },
    ];
    const { unmount } = render(<PartHealthView health={{ ...passed, gate: { ...walkGate, pace: { times_longer: 1.25, tried } } }} />);
    expect(screen.getByText("144 mm/s")).toBeInTheDocument();
    expect(screen.getByText(/last 1.25 times as long as you asked for. At 180 mm\/s a landing took the part to 109% of its limit/)).toBeInTheDocument();
    unmount();
    const no = { times_longer: null, tried: tried.map((t) => ({ ...t, peak_utilisation: 1.05 })) };
    const none = render(<PartHealthView health={{ ...passed, gate: { ...walkGate, pace: no } }} />);
    expect(screen.getByText("none tried")).toBeInTheDocument();
    none.unmount();
    render(<PartHealthView health={passed} />);
    expect(screen.queryByText("Pace the part survives")).toBeNull();
  });

  it("counts runs for a stand, which has no step gate", () => {
    const { service_steps: _, steps_to_crack: __, ...fatigue } = passed.fatigue;
    const stood: PartHealth = {
      ...passed,
      gate: { ...walkGate, kind: "stand", controller: { ...inController, held_back_share: 0.1, without: { peak_utilisation: 1.2, completed: false } } },
      fatigue: { ...fatigue, service_runs: 1e6, runs_to_crack: 5e7 },
    };
    expect(lifeLine(stood).value).toBe("5.00e+7 runs like this");
    render(<PartHealthView health={stood} />);
    expect(screen.queryByText("Step gate")).toBeNull();
    expect(screen.getByText(/peak stress over the limit and the robot fell/)).toBeInTheDocument();
    expect(screen.getByLabelText("Von Mises stress at the hotspot of the part over the stand, with its limit")).toBeInTheDocument();
  });

  it("shows what the filter did for the part on an arm and how long the move takes for it", () => {
    const { unmount } = render(<PartHealthView health={held} jointsAlone={0.843} />);
    expect(screen.getByText("85% with it, 104% without")).toBeInTheDocument();
    expect(screen.getByText("70% of its limit")).toBeInTheDocument();
    expect(screen.getByLabelText("Von Mises stress at the hotspot of the part over the move, with its limit")).toBeInTheDocument();
    expect(screen.queryByText("Step gate")).toBeNull();
    expect(screen.getByText("Fastest move the part survives")).toBeInTheDocument();
    expect(screen.getByText(/0.843 s if only the joints counted/)).toBeInTheDocument();
    unmount();
    const never = render(<PartHealthView health={{ ...held, gate: { ...heldGate, move_time_for_part_s: null } }} />);
    expect(screen.getByText("none this way")).toBeInTheDocument();
    expect(screen.getByText(/over what the filter keeps even at rest/)).toBeInTheDocument();
    never.unmount();
    render(<PartHealthView health={{ ...held, gate: { ...heldGate, kind: "none", held_mpa: null } }} />);
    expect(screen.getByText("only watched")).toBeInTheDocument();
    expect(screen.queryByText("Fastest move the part survives")).toBeNull();
  });
});
