import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { ContactCheckView, EffectiveMassView, PadDesignView } from "../components/ContactSafetyResults";
import {
  type ContactCheck,
  type EffectiveMass,
  type PadDesign,
  changeText,
  isContactCheck,
  isEffectiveMass,
  isPadDesign,
  rowVerdict,
  zoneVerdicts,
} from "../lib/contactSafety";
import { capabilityLabel } from "../lib/labels";
import { runsAsJob } from "../lib/run";
// Real outputs of the harness on a 4 x 3 mm face and the demo arm
// (tests/harness/test_contact_safety_capabilities.py keeps them current).
import fixture from "./contactSafety.fixture.json";

const mass = fixture.mass as unknown as EffectiveMass;
const check = fixture.check as unknown as ContactCheck;
const pad = fixture.pad as unknown as PadDesign;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("contact with a person", () => {
  it("tells each result apart by its schema", () => {
    expect(isEffectiveMass(mass)).toBe(true);
    expect(isContactCheck(check)).toBe(true);
    expect(isPadDesign(pad)).toBe(true);
    expect(isContactCheck(pad)).toBe(false);
  });

  it("names the capabilities in plain words and runs the FEM steps as jobs", () => {
    expect(capabilityLabel("robotics.contact_pressure_check")).toBe("Pre-check contact force and pressure on a person");
    expect(capabilityLabel("robotics.contact_pad_redesign")).toBe("Find the least change that passes the contact check");
    expect(runsAsJob({ name: "robotics.contact_pressure_check", cost_class: "SOLVER_ORACLE" })).toBe(true);
    expect(runsAsJob({ name: "robotics.robot_effective_mass", cost_class: "ZERO_SOLVE" })).toBe(false);
  });

  it("takes the worst verdict of a zone over its cases and regions", () => {
    const verdicts = zoneVerdicts(check.rows, check.zones);
    expect(Object.keys(verdicts).sort()).toEqual(["corners", "edges_a", "edges_b", "face"]);
    expect(verdicts.corners).toBe("fail");
    const row = check.rows[0]!;
    expect(rowVerdict({ ...row, quasi_static: undefined, transient: { ...row.transient, verdict: "pass" } })).toBe("pass");
    expect(changeText({ edge_radius_mm: 2, pad: null })).toBe("Edges rounded to 2 mm");
  });

  it("shows the effective mass with its direction, as a model value", () => {
    wrap(<EffectiveMassView result={mass} />);
    expect(screen.getByText("rigid-body model, joints free")).toBeInTheDocument();
    expect(screen.getByText(/0, 0, -1/)).toBeInTheDocument();
  });

  it("says where the face fails, against whose limits, and what is left to measure", () => {
    wrap(<ContactCheckView result={check} />);
    expect(screen.getByText("numerical pre-check, not a measurement")).toBeInTheDocument();
    expect(screen.getAllByText("over your limits").length).toBeGreaterThan(0);
    const map = screen.getByRole("img", { name: /^Face z_max: / });
    expect(map.getAttribute("aria-label")).toMatch(/corners over your limits/);
    const table = screen.getByRole("table", { name: "Force and pressure per zone of the face and body region" });
    expect(within(table).getAllByRole("row").slice(1)).toHaveLength(4);
    expect(screen.getByText(/Limits from: test values, not from a standard/)).toBeInTheDocument();
    expect(screen.getByText("Still to measure on the real cell")).toBeInTheDocument();
    expect(screen.getByText(/Over the limits at the .*corners/)).toBeInTheDocument();
  });

  it("shows the change that passes and offers the pad as STEP", () => {
    wrap(<PadDesignView result={pad} />);
    const tried = screen.getByRole("table", { name: "Changes tried, least change first" });
    expect(within(tried).getAllByRole("row").slice(1)).toHaveLength(pad.candidates_tried.length);
    if (pad.found && pad.step?.written) {
      expect(screen.getByRole("button", { name: "Download the pad as STEP" })).toBeInTheDocument();
    } else if (pad.found) {
      expect(screen.getByText("No STEP file")).toBeInTheDocument();
    } else {
      expect(screen.getByRole("heading", { name: "No change passed" })).toBeInTheDocument();
    }
  });

  it("says a search stopped at the time limit, what is left, and that running it again goes on", () => {
    const left = { edge_radius_mm: 0.6, pad: { youngs_modulus_mpa: 2, thickness_mm: 3, poisson_ratio: 0.45 } };
    const stopped: PadDesign = {
      ...pad,
      found: false,
      design: null,
      change: null,
      out_of_time: true,
      not_tried: [left],
      candidates_tried: pad.candidates_tried.map((c) => ({ ...c, passes: false, from_earlier_run: true })),
    };
    delete stopped.step;
    wrap(<PadDesignView result={stopped} />);
    expect(screen.getByRole("heading", { name: "Search stopped at the time limit" })).toBeInTheDocument();
    expect(screen.getByText("not settled")).toBeInTheDocument();
    expect(screen.getByText(/Run this step again with the same settings and it goes on from here/)).toBeInTheDocument();
    const tried = screen.getByRole("table", { name: "Changes tried, least change first" });
    expect(within(tried).getAllByRole("row").slice(1)).toHaveLength(pad.candidates_tried.length + 1);
    expect(within(tried).getByText("not tried yet")).toBeInTheDocument();
    expect(within(tried).getAllByText("(from the earlier run)").length).toBe(pad.candidates_tried.length);
  });

  it("names the regions a check had no time for and how to settle them", () => {
    const late: ContactCheck = {
      ...check,
      verdict: "unresolved",
      out_of_time: true,
      unsolved: [{ region: "forearm", failed_depth_mm: 0.3, reason: "not solved: the time for one call ran out first", out_of_time: true }],
    };
    wrap(<ContactCheckView result={late} />);
    expect(screen.getByRole("alert")).toHaveTextContent("run this check again with only forearm");
  });
});
