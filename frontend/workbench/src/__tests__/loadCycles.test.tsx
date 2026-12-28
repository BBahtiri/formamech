import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { DesignBriefDoc, LoadCyclesDoc } from "../api/types";
import { LoadCyclesFields } from "../components/LoadCyclesFields";
import { StatementResultView, type StatementResult } from "../components/StatementProposal";
import { valueText } from "../lib/contract";
import { cyclesArguments, cyclesFromBrief, cyclesText, limitOf, newCycles, presetsWithCurve, untilCrackText, type CyclesDraft } from "../lib/loadCycles";

afterEach(() => vi.unstubAllGlobals());

const SAVED: LoadCyclesDoc = {
  planned_cycles: 2e6,
  load_ratio: -1,
  bearable_mpa: 188.4,
  sn_curve: { ultimate_tensile_mpa: 470, source: "estimate" },
  given: {},
};
const BRIEF: DesignBriefDoc = {
  schema: "formamech.design-brief-3d-v1",
  geometry_id: "geo-1",
  faces: [],
  material: { name: "Structural steel S355", youngs_modulus_mpa: 210000, poisson_ratio: 0.3, density_g_per_cm3: 7.85, allowable_von_mises_mpa: 355 },
  safety_factor_target: 1.5,
  brief_sha256: "ab",
};

describe("load cycle helpers", () => {
  it("reads a saved brief back into the same arguments", () => {
    const back = (c: LoadCyclesDoc) => cyclesArguments(cyclesFromBrief({ ...BRIEF, load_cycles: c }) as CyclesDraft);
    expect(cyclesFromBrief(BRIEF)).toBeNull();
    expect(back(SAVED)).toEqual({ ok: true, args: { planned_cycles: 2e6, load_ratio: -1 } });
    const estimated = { ultimate_tensile_mpa: 520, alloy_family: "steel" as const };
    expect(back({ ...SAVED, given: estimated })).toEqual({ ok: true, args: { planned_cycles: 2e6, load_ratio: -1, ...estimated } });
    const measured = { ultimate_tensile_mpa: 65, fatigue_strength_coeff_mpa: 100, fatigue_strength_exp: -0.1, endurance_limit_mpa: 12 };
    expect(back({ ...SAVED, given: measured })).toEqual({ ok: true, args: { planned_cycles: 2e6, load_ratio: -1, ...measured } });
  });

  it("says what is still missing", () => {
    const why = (patch: Partial<CyclesDraft>) => {
      const built = cyclesArguments({ ...newCycles("typical"), ...patch });
      return built.ok ? null : built.error;
    };
    expect(why({})).toBeNull();
    expect(why({ planned: Number.NaN })).toMatch(/how many load cycles/);
    expect(why({ planned: 1e13 })).toMatch(/up to 1,000 billion/);
    expect(why({ ratio: 1 })).toMatch(/below 1/);
    expect(why({ curve: "tensile" })).toMatch(/tensile strength/);
    expect(why({ curve: "datasheet", tensile: 65 })).toMatch(/coefficient/);
    expect(why({ curve: "datasheet", tensile: 65, coefficient: 100, exponent: 0.1 })).toMatch(/between -1 and 0/);
  });

  it("takes the lower of the two stresses, and says cycles as people do", () => {
    expect(limitOf(BRIEF)).toBe(355);
    expect(limitOf({ ...BRIEF, load_cycles: SAVED })).toBe(188.4);
    expect([0.4, 18_640, 4_099_067, 1.25e6, 4e22].map((n) => cyclesText(n))).toEqual([
      "Less than 1",
      "19,000",
      "4.1 million",
      "1.3 million",
      "More than 1,000 billion",
    ]);
    expect(cyclesText(1.25e6, 4)).toBe("1.25 million");
    expect([untilCrackText({}), untilCrackText({ cycles_until_crack: null, never_cracks: true }), untilCrackText({ cycles_until_crack: 5e5 })]).toEqual([
      null,
      "No limit found",
      "500,000",
    ]);
    expect([valueText(null, "load cycles"), valueText(2e6, "load cycles"), valueText(3.5, "times the load")]).toEqual([
      "No limit found",
      "2 million load cycles",
      "3.5 times the load",
    ]);
  });

  it("knows from the capability which materials bring a curve", () => {
    expect(presetsWithCurve({ properties: { load_cycles: { "x-presets-with-curve": ["steel-s355"] } } })).toEqual(["steel-s355"]);
    expect(presetsWithCurve(undefined)).toEqual([]);
  });
});

describe("LoadCyclesFields", () => {
  function Host({ typical = true, start = null, saved }: { typical?: boolean; start?: CyclesDraft | null; saved?: LoadCyclesDoc }) {
    const [value, setValue] = useState<CyclesDraft | null>(start);
    return (
      <>
        <LoadCyclesFields value={value} onChange={setValue} typical={typical} saved={saved} />
        <output>{JSON.stringify(value && cyclesArguments(value))}</output>
      </>
    );
  }
  const args = () => JSON.parse(screen.getByRole("status").textContent ?? "null") as { ok: boolean; args: Record<string, unknown> } | null;

  it("asks for nothing while the load comes a few times", async () => {
    render(<Host />);
    expect(screen.queryByLabelText("Load cycles it has to take")).toBeNull();
    await userEvent.selectOptions(screen.getByLabelText("The load comes"), "again");
    expect(args()).toEqual({ ok: true, args: { planned_cycles: 1e6, load_ratio: 0 } });
    expect(screen.getByText("1 million")).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Between two of them"), "-1");
    expect(args()?.args.load_ratio).toBe(-1);
    await userEvent.selectOptions(screen.getByLabelText("Between two of them"), "own");
    expect(screen.getByLabelText("Lowest load over the highest")).toHaveValue(0.1);
    await userEvent.selectOptions(screen.getByLabelText("The load comes"), "once");
    expect(args()).toBeNull();
  });

  it("asks for the S-N curve of a material that brings none", async () => {
    render(<Host typical={false} />);
    await userEvent.selectOptions(screen.getByLabelText("The load comes"), "again");
    expect(screen.queryByRole("option", { name: "Typical for this material" })).toBeNull();
    await userEvent.type(screen.getByLabelText("Tensile strength (MPa)"), "520");
    expect(args()?.args).toEqual({ planned_cycles: 1e6, load_ratio: 0, ultimate_tensile_mpa: 520, alloy_family: "steel" });
    await userEvent.selectOptions(screen.getByLabelText("S-N curve of the material"), "datasheet");
    await userEvent.type(screen.getByLabelText("Coefficient of the S-N curve (MPa)"), "800");
    await userEvent.type(screen.getByLabelText("Exponent of the S-N curve"), "-0.1");
    expect(args()?.args).toEqual({ planned_cycles: 1e6, load_ratio: 0, ultimate_tensile_mpa: 520, fatigue_strength_coeff_mpa: 800, fatigue_strength_exp: -0.1 });
  });

  it("says what the saved cycles do to the stress the part may have", () => {
    render(<Host start={newCycles("typical")} saved={SAVED} />);
    expect(screen.getByText(/takes 188.4 MPa for 2 million load cycles/)).toBeInTheDocument();
  });
});

describe("load cycles in words", () => {
  it("shows the cycles it read, in the brief and in the contract", () => {
    const text = "has to take 1.5 million cycles, fully reversed";
    const result: StatementResult = {
      status: "COMPLETE",
      findings: [
        { field: "load_cycles.planned_cycles", value: 1.5e6, span: [12, 30], text: "1.5 million cycles", how: "read" },
        { field: "load_cycles.load_ratio", value: -1, span: [32, 46], text: "fully reversed", how: "read" },
      ],
      assumptions: [],
      questions: [],
      missing: [],
      unused_quantities: [],
      conventions: "x",
      proposed_brief: {},
      draft_brief: {},
      proposed_contract: { requirements: [{ qoi: "cycles_until_crack", min: 1.5e6 }] },
    };
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <StatementResultView text={text} result={result} />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(screen.getByRole("cell", { name: "1.5 million" })).toBeInTheDocument();
    expect(screen.getByText(/Life until a crack starts at least 1.5 million load cycles/)).toBeInTheDocument();
  });
});
