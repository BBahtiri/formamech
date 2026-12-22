import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { SolePadView, soleForce } from "../components/SolePadView";
import { capabilityLabel } from "../lib/labels";
import { type SolePad, isSolePad } from "../lib/robotics";
import { runsAsJob } from "../lib/run";
// A real robotics.sole_pad output for the demo biped (tests/robotics/test_soft_sole.py checks the law it carries).
import fixture from "./solePad.fixture.json";

const sole = fixture as unknown as SolePad;

describe("soft soles", () => {
  it("is a background job that spends FEM solves, with a plain label", () => {
    expect(runsAsJob({ name: "robotics.sole_pad", cost_class: "SOLVER_ORACLE" })).toBe(true);
    expect(capabilityLabel("robotics.sole_pad")).toBe("Give your humanoid soft soles");
    expect(isSolePad(sole)).toBe(true);
    expect(isSolePad({ schema: "formamech.humanoid-walk-v1" })).toBe(false);
  });

  it("the law passes through the FEM cases it was fitted to", () => {
    for (const c of sole.fem.cases) {
      expect(Math.abs(soleForce(sole.law, c.depth_mm) - c.force_n) / c.force_n).toBeLessThanOrEqual(sole.law.fit_max_error + 1e-6);
    }
    expect(soleForce(sole.law, -1)).toBe(0);
  });

  it("shows the sink, the stiffness, the confinement and the FEM curve with its scope", () => {
    render(
      <MemoryRouter>
        <SolePadView sole={sole} />
      </MemoryRouter>,
    );
    expect(screen.getByText("Soft soles for formamech_demo_biped")).toBeInTheDocument();
    expect(screen.getByText("Sink with the whole weight on one foot")).toBeInTheDocument();
    expect(screen.getByText("0.1095 mm")).toBeInTheDocument();
    expect(screen.getByText("Stiffer than E A / h by")).toBeInTheDocument();
    expect(screen.getByText("2.072 x")).toBeInTheDocument();
    expect(screen.getByText(/^4 solves, [0-9.]+ s$/)).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: /Force on one sole point against how far the floor presses into the pad/ }),
    ).toBeInTheDocument();
    expect(screen.getByText("robots/formamech_demo_biped.sole.json")).toBeInTheDocument();
    expect(screen.getByText(/not a test of the real sole/)).toBeInTheDocument();
  });

});
