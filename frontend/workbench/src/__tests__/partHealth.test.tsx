import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PartHealthView, lifeLine, partHealthVerdict } from "../components/PartHealthView";
import type { ArmPartGate, PartHealth, WalkPartGate } from "../lib/robotics";
// A real part_health report of a bracket on a bouncing link (tests/robotics/test_part_health.py checks its fields).
import fixture from "./partHealth.fixture.json";
// The same for an arm behind the fast filter (tests/harness/test_robot_export_capabilities.py checks its fields).
import armFixture from "./partHealthArm.fixture.json";

const passed = fixture as unknown as PartHealth;
const held = armFixture as unknown as PartHealth;
const heldGate = held.gate as ArmPartGate;

describe("part health on a robot run", () => {
  it("shows a part within its limits with its stress, life, evidence and scope", () => {
    render(<PartHealthView health={passed} />);
    expect(screen.getByText("within its limits")).toBeInTheDocument();
    expect(screen.getByText("The part on pelvis")).toBeInTheDocument();
    expect(screen.getByText("4% of its limit")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Peak von Mises: 7.541 MPa, limit 184 MPa/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Von Mises stress at the hotspot of the part over the walk, with its limit")).toBeInTheDocument();
    expect(screen.getByText("Its own vibration")).toBeInTheDocument();
    expect(screen.getByText("adds 0%")).toBeInTheDocument();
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
        ...(passed.gate as WalkPartGate),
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
      reasons: ["the part rings at 9 Hz, only 2.3 times the 4 Hz below which 95% of its load varies"],
      evidence: { ...passed.evidence, quasi_static_ratio: 2.3, vibration_adds: 0.31 },
      fatigue: { material: passed.fatigue.material, skipped: "no completed step" },
    };
    expect(partHealthVerdict(refused)).toEqual({ label: "not judged", tone: "unverified" });
    expect(lifeLine(refused).value).toBe("not estimated");
    render(<PartHealthView health={refused} />);
    expect(screen.getByText("not judged")).toBeInTheDocument();
    expect(screen.getByText("adds 31%")).toBeInTheDocument();
    expect(screen.getByText(/2.3× the load band/)).toBeInTheDocument();
    expect(screen.getByText(/the part rings at 9 Hz/)).toBeInTheDocument();
  });

  it("words a fatigue life that never ends and one that ends in one cycle", () => {
    expect(lifeLine({ ...passed, fatigue: { ...passed.fatigue, steps_to_crack: null, below_endurance: true } }).value).toBe("no damage");
    expect(lifeLine({ ...passed, fatigue: { ...passed.fatigue, steps_to_crack: null, damage: null } }).value).toBe("fails in one cycle");
    expect(lifeLine(passed).value).toMatch(/e\+25 steps$/);
    expect(lifeLine(held).value).toMatch(/ moves$/);
    expect(lifeLine(held).hint).toMatch(/moves there and back/);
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
