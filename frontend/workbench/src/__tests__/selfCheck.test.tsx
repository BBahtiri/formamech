import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SelfCheckView } from "../components/SelfCheckResults";
import { capabilityLabel } from "../lib/labels";
import { type SelfCheckRun, driftSentence, isSelfCheck, stateBadge } from "../lib/selfCheck";
// A real run of control.soft_finger_self_check (a 30 % cut at 9 s); tests/robotics/test_material_awareness.py
// keeps its fields in step with the Python output.
import fixture from "./selfCheck.fixture.json";

const run = fixture as unknown as SelfCheckRun;

describe("soft finger material self-check", () => {
  it("recognises the run by its schema", () => {
    expect(isSelfCheck(run)).toBe(true);
    expect(isSelfCheck({ aware: {} })).toBe(false);
    expect(capabilityLabel("control.soft_finger_self_check")).toBe("Soft finger material self-check");
  });

  it("says what happened, what the finger measured and that the result is not verified", () => {
    render(<SelfCheckView result={run} />);
    expect(screen.getByText(driftSentence(run.drift))).toBeInTheDocument();
    expect(screen.getByText("at work")).toBeInTheDocument();
    expect(screen.getByText("Not verified")).toBeInTheDocument();
    const change = run.aware?.requalifications.at(-1)?.stiffness_change_at_grasp ?? 0;
    expect(screen.getByText(`${Math.round(change * 100)} %`)).toBeInTheDocument();
    const events = screen.getByRole("list", { name: "Self-check events" });
    expect(within(events).getByText("Drift noticed")).toBeInTheDocument();
    expect(within(events).getByText("Re-qualified")).toBeInTheDocument();
    const fits = screen.getByRole("table", { name: "Self-model fits" });
    expect(fits.querySelectorAll("tbody tr")).toHaveLength(1 + (run.aware?.requalifications.length ?? 0));
    expect(screen.getByRole("img", { name: "Finger deflection over time" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Energy-balance watch over time" })).toBeInTheDocument();
  });

  it("shows a commissioning that did not qualify as out of service, with what to change", () => {
    const refused: SelfCheckRun = {
      ...run,
      aware: undefined,
      unaware: undefined,
      final_state: "OUT_OF_SERVICE",
      refusal: "commissioning did not qualify: held-out fit R^2 0.950 is below 0.99",
    };
    render(<SelfCheckView result={refused} />);
    expect(screen.getByText("out of service")).toBeInTheDocument();
    expect(screen.getByText(/held-out fit R\^2 0.950/)).toBeInTheDocument();
    expect(stateBadge("OUT_OF_SERVICE").tone).toBe("refused");
  });
});
