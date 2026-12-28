import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { ApiError, api } from "../api/client";
import type { Envelope, Project } from "../api/types";
import { ChooseMethod } from "../components/MethodChoice";
import { MethodChoiceResult } from "../components/MethodChoiceResult";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import { CHOOSE_METHOD, type MethodChoiceDoc, type MethodRow } from "../lib/methodChoice";
import { ResultView } from "../pages/ResultView";

afterEach(() => vi.restoreAllMocks());

const row = (method: string, over: Partial<MethodRow> = {}): MethodRow => ({
  method,
  admissible: true,
  why_not: "",
  chosen: false,
  band: null,
  seconds_per_load: 0.05,
  total_seconds: 50,
  solves_for_all_loads: 1000,
  ...over,
});

const CHOICE: MethodChoiceDoc = {
  question: "other_loads",
  expected_loads: 1000,
  tolerance: 0.05,
  coverage: 0.9,
  confidence: 0.95,
  chosen: "interpolation",
  methods: [
    row("fem"),
    row("interpolation", {
      chosen: true,
      band: 0.021,
      seconds_per_load: 0.003,
      total_seconds: 3,
      solves_for_all_loads: 34,
    }),
    row("reduced_order_model", {
      admissible: false,
      why_not: "its error band of ±8 % is wider than the ±5 % asked for",
      band: 0.08,
      seconds_per_load: 0.02,
      total_seconds: 20,
      solves_for_all_loads: 34,
    }),
    row("neural_operator", {
      admissible: false,
      why_not: "it learns shapes, not loads",
      seconds_per_load: null,
      total_seconds: null,
      solves_for_all_loads: null,
    }),
  ],
  solves: 44,
  meaning: "For 1000 loads, interpolate between solved loads.",
  warnings: ["What the solver was taught is not used."],
  limits: ["Says nothing about a test in the lab."],
};

const envelope = (over: Partial<Envelope>): Envelope =>
  ({
    ok: true,
    capability: CHOOSE_METHOD,
    dry_run: false,
    result: null,
    error_code: null,
    allowed_next_actions: [],
    artifact_paths: [],
    receipt_sha256: "cd",
    wall_time_s: 1,
    budget: {},
    ...over,
  }) as unknown as Envelope;

function show(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

function inProject(files: Record<string, unknown>) {
  vi.spyOn(api, "project").mockResolvedValue({
    previews: [{ path: "study_3d/geometry_3d/preview_3d.json", mtime: 2 }],
  } as unknown as Project);
  vi.spyOn(api, "capabilities").mockResolvedValue([]);
  vi.spyOn(api, "artifactJson").mockImplementation((path: string) => {
    if (path in files) return Promise.resolve(files[path] as never);
    return Promise.reject(new ApiError(404, "NOT_FOUND", "no such file"));
  });
}

const table = () => screen.getByRole("table", { name: "Ways of answering the loads" });
const rowOf = (name: string) => within(table()).getByRole("row", { name: new RegExp(name) });

test("the choice says what was picked, what each way costs and why the others were not", () => {
  show(<MethodChoiceResult doc={CHOICE} />);
  expect(screen.getByText("For 1000 loads, interpolate between solved loads.")).toBeInTheDocument();
  expect(rowOf("Interpolation between solved loads")).toHaveTextContent("chosen");
  expect(rowOf("Interpolation between solved loads")).toHaveTextContent("± 2.1 %");
  expect(rowOf("Interpolation between solved loads")).toHaveTextContent("3 ms");
  expect(rowOf("Solve every load with FEM")).toHaveTextContent("accurate enough");
  expect(rowOf("Solve every load with FEM")).toHaveTextContent("solver");
  expect(rowOf("Reduced-order model")).toHaveTextContent("wider than the ±5 % asked for");
  expect(rowOf("Neural operator")).toHaveTextContent("it learns shapes, not loads");
  expect(screen.getByText("What the solver was taught is not used.")).toBeInTheDocument();
  expect(screen.getByText("Says nothing about a test in the lab.")).toBeInTheDocument();
  expect(screen.getByText("An error band holds for at least 90 % of loads, with 95 % confidence.")).toBeInTheDocument();
});

test("a run of the capability shows its choice wherever its result is shown", () => {
  show(<ResultView env={envelope({ result: CHOICE as never })} />);
  expect(rowOf("Interpolation between solved loads")).toHaveTextContent("chosen");
});

test("a dry run says how many solves measuring takes, or that none are needed", () => {
  const plan = (details: Record<string, unknown>) =>
    envelope({ dry_run: true, result: { planned: true, details } });
  const { unmount } = show(
    <ResultView
      env={plan({
        question: "other_loads",
        measures: true,
        solves: 44,
        train_loads: 8,
        test_loads: 36,
        model_already_measured: false,
        estimated_seconds: 90,
      })}
    />,
  );
  expect(screen.getByText("44")).toBeInTheDocument();
  expect(screen.getByText("8 to learn from and 36 to test")).toBeInTheDocument();
  expect(screen.getByText("90 s")).toBeInTheDocument();
  unmount();
  show(
    <ResultView
      env={plan({ question: "other_loads", measures: false, solves: 0, model_already_measured: false })}
    />,
  );
  expect(screen.getByText("measuring a model would not pay off for these loads")).toBeInTheDocument();
});

test("the surrogate page shows the choice that the project keeps for its part", async () => {
  inProject({ "study_3d/part_answers_3d/method_choice.json": CHOICE });
  show(<ChooseMethod />);
  expect(await screen.findByRole("table", { name: "Ways of answering the loads" })).toBeInTheDocument();
  expect(screen.getByText("Choose again")).toBeInTheDocument();
});

test("a part without a choice is offered one", async () => {
  inProject({});
  show(<ChooseMethod />);
  expect(await screen.findByRole("heading", { name: "Choose how to answer many loads" })).toBeInTheDocument();
  expect(screen.queryByRole("table")).not.toBeInTheDocument();
});

test("the step has a name and leads to its section", () => {
  expect(capabilityLabel(CHOOSE_METHOD)).toBe("Choose how to answer many loads");
  expect(capabilityHref(CHOOSE_METHOD)).toBe("/p/surrogate#choose-method");
});
