import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { CapabilityDoc, Envelope, Job } from "../api/types";
import { JudgeDesigns, JudgedDesignsResult, TaughtJudgeResult } from "../components/JudgedDesigns";
import { ADOPT_JUDGED_DESIGN, JUDGE_DESIGNS, TEACH_JUDGE, force, judgedDesigns } from "../lib/judgedDesigns";
import { capabilityHref, capabilityLabel } from "../lib/labels";
// The harness's own answer for three links it knows and one with other holes.
import ranking from "./judgedDesigns.fixture.json";

const BREAK = "multiphysics.solve_phase_field_fracture_3d";

vi.mock("../components/Viewer3D", () => ({ default: (props: unknown) => <div data-testid="viewer-3d">{JSON.stringify(props)}</div> }));

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

const envelope = (capability: string, result: unknown): Envelope =>
  ({
    ok: true,
    capability,
    dry_run: false,
    result,
    allowed_next_actions: [],
    artifact_paths: [],
    receipt_sha256: "ab".repeat(32),
    wall_time_s: 1,
    budget: {},
  }) as unknown as Envelope;

const finished = (id: string, capability: string, result: unknown): Job =>
  ({ id, capability, state: "SUCCEEDED", result: envelope(capability, result) }) as unknown as Job;

afterEach(() => {
  vi.restoreAllMocks();
});

describe("a ranking of judged designs", () => {
  it("puts the strongest first, with its band and whether it carries the load", () => {
    wrap(<JudgedDesignsResult result={ranking} />);
    const table = screen.getByRole("table", { name: /ranked by the load/i });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows.map((r) => within(r).getAllByRole("cell")[1]?.textContent)).toEqual(["stout", "even", "slim"]);
    expect(rows[0]).toHaveTextContent("20.5 kN");
    expect(rows[0]).toHaveTextContent("17.3 kN to 24.4 kN");
    expect(rows[0]).toHaveTextContent("carries it");
    expect(rows[1]).toHaveTextContent("too close to tell");
    expect(rows[2]).toHaveTextContent("breaks before");
    expect(rows[0]).toHaveTextContent("27, -5, 7");
  });

  it("says how good the judge is, and draws every design against the load", () => {
    wrap(<JudgedDesignsResult result={ranking} />);
    expect(screen.getByText("−16 % to +19 %")).toBeInTheDocument();
    expect(screen.getByText(/for 90 % of designs, from 32 that the solver broke/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /3 designs with its error band, against the 16 kN/ })).toBeInTheDocument();
    expect(screen.getByText(/This is a learned estimate and no solve/)).toBeInTheDocument();
  });

  it("gives a stranger the reason and no number", () => {
    wrap(<JudgedDesignsResult result={ranking} />);
    expect(screen.getByText("1 not judged")).toBeInTheDocument();
    expect(screen.getByText(/other: it has no hole of 8 mm diameter/)).toBeInTheDocument();
  });

  it("does not claim an answer when it knows none of the designs", () => {
    const strangers = ranking.designs.filter((d) => d.breaks_at_n === null);
    wrap(<JudgedDesignsResult result={{ ...ranking, designs: strangers, counts: { ...ranking.counts, judged: 0 } }} />);
    expect(screen.getByText("not answered")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("shows ten designs first, and all on demand", async () => {
    const first = ranking.designs[0]!;
    const many = Array.from({ length: 14 }, (_, i) => ({ ...first, name: `design-${i}` }));
    wrap(<JudgedDesignsResult result={{ ...ranking, designs: many }} />);
    const rows = () => within(screen.getByRole("table")).getAllByRole("row").length - 1;
    expect(rows()).toBe(10);
    await userEvent.click(screen.getByRole("button", { name: "Show all 14" }));
    expect(rows()).toBe(14);
  });

  it("makes a design a part, and hands the solver the call that breaks it", async () => {
    const call = { workspace_dir: "study_3d_stout", intact_faces: ["hole-1"], intact_within_mm: 4.5 };
    const submit = vi.spyOn(api, "submitJob").mockImplementation(async (capability) => ({ id: capability }) as Job);
    vi.spyOn(api, "job").mockImplementation(async (id) =>
      id === ADOPT_JUDGED_DESIGN
        ? finished(id, id, { workspace_dir: "study_3d_stout", note: "stout is a part of its own now.", break_with: { capability: BREAK, arguments: call } })
        : ({ id, capability: id, state: "RUNNING", result: null } as unknown as Job),
    );
    wrap(<JudgedDesignsResult result={ranking} />);
    await userEvent.click(screen.getByRole("button", { name: "Look closer at stout" }));
    await userEvent.click(screen.getByRole("button", { name: "Make it a part" }));
    expect(submit).toHaveBeenLastCalledWith(ADOPT_JUDGED_DESIGN, { workspace_dir: "links", design: "stout" }, false);
    await userEvent.click(await screen.findByRole("button", { name: "Break it with the solver" }));
    expect(submit).toHaveBeenLastCalledWith(BREAK, call, false);
  });

  it("shows a design with the places where the crack may start", async () => {
    const field = (shape: number[], data: number[]) => ({ shape, data, min: Math.min(...data), max: Math.max(...data) });
    const read = vi.spyOn(api, "fields").mockResolvedValue({
      path: "stout.npz",
      fields: {
        nodes_mm: field([3, 3], [0, 0, 0, 1, 0, 0, 0, 1, 0]),
        triangles: field([1, 3], [0, 1, 2]),
        nodal_opening_stress_mpa: field([3], [0, 120, 310]),
      },
    });
    const designs = ranking.designs.map((d) => (d.name === "stout" ? { ...d, view: "links/results_3d/judged_designs/stout.npz" } : d));
    wrap(<JudgedDesignsResult result={{ ...ranking, designs }} />);
    await userEvent.click(screen.getByRole("button", { name: "Look closer at stout" }));
    const drawn = JSON.parse((await screen.findByTestId("viewer-3d")).textContent ?? "{}");
    expect(read).toHaveBeenCalledWith("links/results_3d/judged_designs/stout.npz");
    expect(drawn.mesh.nodes_mm).toEqual([[0, 0, 0], [1, 0, 0], [0, 1, 0]]);
    expect(drawn.mesh.triangles).toEqual([[0, 1, 2]]);
    expect(Object.keys(drawn.fieldSet.fields)).toEqual(["nodal_opening_stress_mpa"]);
    expect(drawn.marks).toEqual(ranking.designs.find((d) => d.name === "stout")?.starts_near_mm);
    expect(screen.getByText(/The crack should start at 1/)).toBeInTheDocument();
  });

  it("reads only its own document", () => {
    expect(judgedDesigns(ranking)?.designs).toHaveLength(4);
    expect(judgedDesigns({ ...ranking, schema: "other" })).toBeNull();
    expect(judgedDesigns(null)).toBeNull();
  });
});

describe("a judge that was taught", () => {
  const taught = {
    schema: "formamech.taught-design-judge-3d-v1",
    meaning: "The judge learned from 180 designs.",
    judge: {
      family: "links",
      sha256: "ab",
      band: { lower: -0.12, upper: 0.136, coverage: 0.9, confidence: 0.9, designs: 22, median_error: 0.034, one_place_right: 0.955 },
    },
    tested: [
      { name: "b", solver_n: 21000, judge_n: 20100, off_mm: 2 },
      { name: "a", solver_n: 12000, judge_n: 12700, off_mm: 3 },
      { name: "c", solver_n: 17000, judge_n: 17200, off_mm: 1 },
    ],
    left_out: [{ name: "stranger", because: "it has no hole of 8 mm diameter" }],
    warnings: [],
    limits: ["Its error is measured against the phase-field solver, not against tests of real parts."],
  };

  it("says how it did on designs that it had not seen", () => {
    wrap(<TaughtJudgeResult result={taught} />);
    expect(screen.getByText("3.4 %")).toBeInTheDocument();
    expect(screen.getByText("−12 % to +14 %")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /by the judge against that of the solver/ })).toBeInTheDocument();
    expect(screen.getByText(/stranger: it has no hole/)).toBeInTheDocument();
    expect(screen.getByText(/not against tests of real parts/)).toBeInTheDocument();
  });

  it("shows nothing for another document", () => {
    const { container } = wrap(<TaughtJudgeResult result={{ ...taught, schema: "other" }} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("the form", () => {
  it("adds uploaded STL files to the designs", async () => {
    vi.spyOn(api, "capability").mockImplementation(async (name) => ({
      name,
      summary: "",
      cost_class: "SURROGATE",
      input_schema: {
        type: "object",
        properties: { designs: { type: "array", title: "Design files (STL), or folders of them", items: { type: "string" } } },
      },
    }) as unknown as CapabilityDoc);
    vi.spyOn(api, "upload").mockImplementation(async (file) => ({ path: `uploads/${file.name}`, bytes: 1, sha256: "" }));
    const invoke = vi.spyOn(api, "invoke").mockResolvedValue(envelope(JUDGE_DESIGNS, ranking));
    wrap(<JudgeDesigns />);
    await screen.findByRole("button", { name: "Rank the designs" });
    await userEvent.upload(screen.getAllByLabelText("STL files of the designs")[0]!, [new File(["a"], "a.stl"), new File(["b"], "b.stl")]);
    await waitFor(() => expect(screen.getByDisplayValue("uploads/b.stl")).toBeInTheDocument());
    await userEvent.click(screen.getByRole("button", { name: "Rank the designs" }));
    await waitFor(() => expect(invoke).toHaveBeenCalled());
    expect(invoke.mock.calls[0]?.[1]).toMatchObject({ designs: ["uploads/a.stl", "uploads/b.stl"] });
    expect(await screen.findByRole("table", { name: /ranked by the load/i })).toBeInTheDocument();
  });
});

it("writes forces the way engineers read them", () => {
  expect(force(35586)).toBe("35.6 kN");
  expect(force(940)).toBe("940 N");
});

it("has a name and a place in the Workbench", () => {
  expect(capabilityLabel(JUDGE_DESIGNS)).toMatch(/rank your designs/i);
  expect(capabilityHref(JUDGE_DESIGNS)).toBe("/p/surrogate#judge-designs");
  expect(capabilityHref(TEACH_JUDGE)).toBe("/p/surrogate#judge-designs");
});
