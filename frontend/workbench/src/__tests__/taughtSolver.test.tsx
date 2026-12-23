import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { Envelope, SolveStart } from "../api/types";
import { AnalysisResult } from "../components/AnalysisResult";
import { LessonPlan, SolveStartNote, TEACH_SOLVER, TaughtSolverResult, duration } from "../components/TaughtSolver";
import { capabilityHref, capabilityLabel } from "../lib/labels";

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

const start = (over: Partial<SolveStart> = {}): SolveStart => ({
  from: "trained_model",
  not_used: [],
  repeated_from_undeformed_part: false,
  model_sha256: "ab".repeat(32),
  median_cold_iterations: 17,
  outside_training: [],
  ...over,
});

const lesson = (over: Record<string, unknown> = {}, training: Record<string, unknown> = {}) => ({
  schema: "formamech.taught-solver-3d-v1",
  kept: true,
  meaning: "A static solve of this part now takes about 4 iterations instead of 20, and gives the same result.",
  warnings: [],
  limits: ["The prediction is only where a solve starts."],
  training: {
    solves: 16,
    nodes: 2089,
    seconds: 67,
    largest_difference: 2e-10,
    pays_off_after_solves: 5,
    held_out: [
      { cold_iterations: 15, trained_iterations: 5, max_displacement_mm: 7.31, prediction_error: 0.0132 },
      { cold_iterations: 25, trained_iterations: 12, max_displacement_mm: null, prediction_error: null },
    ],
    on_part_mesh: {
      nodes: 4577,
      cold_iterations: 20,
      trained_iterations: 4,
      cold_seconds: 17.2,
      trained_seconds: 3.1,
      measured: true,
    },
    ...training,
  },
  ...over,
});

const dryRun = (details: Record<string, unknown>, over: Partial<Envelope> = {}): Envelope =>
  ({ ok: true, capability: TEACH_SOLVER, dry_run: true, result: { planned: true, details }, ...over }) as unknown as Envelope;

const plan = {
  training_solves: 16,
  held_out_solves: 8,
  part_mesh_solves: 2,
  training_mesh_nodes: 1500,
  part_mesh_nodes: 4577,
  estimated_seconds: 44,
  estimated_pays_off_after_solves: 4,
  estimate_basis: "The last static solve took 16 s and 20 iterations.",
};

describe("what a lesson brought", () => {
  it("shows a solve before and after, measured on the part's own mesh", () => {
    wrap(<TaughtSolverResult result={lesson()} />);
    expect(screen.getByText("in use")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "From the undeformed part: 20 iterations · 17 s" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "From the prediction: 4 iterations · 3 s" })).toBeInTheDocument();
    expect(screen.getByText(/Measured on your part's own mesh, 4577 nodes/)).toBeInTheDocument();
    expect(screen.getByText(/results at most 2e-10 apart/)).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Test loads" });
    expect(table).toHaveTextContent("7.31 mm");
    expect(table).toHaveTextContent("1.32 %");
    expect(table).toHaveTextContent("no solution");
    expect(screen.getByText(/never a result/)).toBeInTheDocument();
  });

  it("says when the numbers on the part's mesh are scaled, not measured", () => {
    const own = { ...lesson().training.on_part_mesh, measured: false };
    wrap(<TaughtSolverResult result={lesson({}, { on_part_mesh: own })} />);
    expect(screen.getByText(/times are scaled to your mesh of 4577 nodes/)).toBeInTheDocument();
  });

  it("does not call a lesson that was thrown away in use", () => {
    wrap(<TaughtSolverResult result={lesson({ kept: false, warnings: ["Teach the solver smaller loads."] })} />);
    expect(screen.getByText("not kept")).toBeInTheDocument();
    expect(screen.queryByText("in use")).toBeNull();
    expect(screen.getByText("Teach the solver smaller loads.")).toBeInTheDocument();
  });

  it("draws nothing for a result of something else", () => {
    const { container } = wrap(<TaughtSolverResult result={{ converged: true }} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("what a lesson will cost", () => {
  it("counts every solve and says when it has paid off", () => {
    wrap(<LessonPlan env={dryRun(plan)} />);
    expect(screen.getByText("26")).toBeInTheDocument();
    expect(screen.getByText(/16 to learn from and 8 to test it, on about 1500 nodes, then 2 on your part's own 4577/)).toBeInTheDocument();
    expect(screen.getByText("44 s")).toBeInTheDocument();
    expect(screen.getByText("4 solves")).toBeInTheDocument();
  });

  it("gives no time before the part has been solved once", () => {
    wrap(
      <LessonPlan
        env={dryRun({
          ...plan,
          part_mesh_solves: 0,
          estimated_seconds: null,
          estimated_pays_off_after_solves: null,
          estimate_basis: "Run the static stress analysis of the part once.",
        })}
      />,
    );
    expect(screen.getByText("24")).toBeInTheDocument();
    expect(screen.queryByText(/estimate\)/)).toBeNull();
    expect(screen.getByText(/Run the static stress analysis/)).toBeInTheDocument();
  });

  it("is only for the dry run of a lesson", () => {
    const { container } = wrap(<LessonPlan env={dryRun(plan, { dry_run: false })} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("where a solve started", () => {
  it("is said under the numbers of a static solve", () => {
    const env = {
      ok: true,
      capability: "fem.solve_3d_solid",
      dry_run: false,
      artifact_paths: [],
      result: { converged: true, max_displacement_mm: 20.4, total_newton_iterations: 4, start: start() },
    } as unknown as Envelope;
    wrap(<AnalysisResult env={env} />);
    expect(screen.getByText(/started from what the solver was taught/)).toHaveTextContent(
      "took 4 iterations. From the undeformed part, loads like these took about 17.",
    );
  });

  it.each<[string, Partial<SolveStart>, RegExp]>([
    ["the last solution", { from: "earlier_solution" }, /last solution of the part and took 6 iterations/],
    [
      "again from rest",
      { from: "undeformed_part", repeated_from_undeformed_part: true, iterations_lost: 12 },
      /solved again from its undeformed shape. That cost 12 iterations/,
    ],
    [
      "from rest, for another part",
      { from: "undeformed_part", model_does_not_fit: "it was trained with loads in other places" },
      /does not fit this part: it was trained with loads in other places/,
    ],
    [
      "from rest, outside the lesson",
      { from: "undeformed_part", outside_training: ["the direction of the loads"] },
      /was not taught the direction of the loads/,
    ],
    ["from rest, unsure", { from: "undeformed_part" }, /too uncertain here/],
  ])("%s", (_name, over, said) => {
    wrap(<SolveStartNote start={start(over)} count={6} />);
    expect(screen.getByText(said)).toBeInTheDocument();
  });

  it("is not mentioned when the solver was never taught the part", () => {
    const { container } = wrap(<SolveStartNote start={undefined} count={6} />);
    expect(container).toBeEmptyDOMElement();
  });
});

it("is reached from the next steps of a static solve", () => {
  expect(capabilityLabel(TEACH_SOLVER)).toBe("Teach the solver your part");
  expect(capabilityHref(TEACH_SOLVER)).toBe("/p/surrogate#teach-solver");
});

it("writes durations a person can read", () => {
  expect([duration(0.31), duration(17.2), duration(300)]).toEqual(["0.31 s", "17 s", "5 min"]);
});
