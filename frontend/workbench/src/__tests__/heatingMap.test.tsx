import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { ApiError, api } from "../api/client";
import type { Envelope, Project } from "../api/types";
import { HeatLoads } from "../components/HeatLoads";
import { HeatingAnswersResult, HeatingMapResult, HeatingPlan } from "../components/HeatingMap";
import { MoreSolves } from "../components/MoreSolves";
import {
  MAP_HEATING,
  PREDICT_HEATING,
  askedHeating,
  type HeatingAnswer,
  type HeatingAnswers,
  type HeatingMapDoc,
} from "../lib/heatingMap";
import { capabilityHref } from "../lib/labels";

vi.mock("../components/PartFields", () => ({ PartFields: ({ file }: { file: string }) => <div>fields of {file}</div> }));

afterEach(() => vi.restoreAllMocks());

const MAP: HeatingMapDoc = {
  coverage: 0.9,
  confidence: 0.95,
  test_runs: 29,
  learned_runs: 16,
  quantities: { peak_temperature_rise_k: 0.019, total_dissipation_mj: 0.02, adiabatic_rise_per_cycle_k_max: 0.021 },
  within: { strain_from: 0.01, strain_to: 0.1, frequency_from_hz: 0.1, frequency_to_hz: 10 },
  setup: { cycles: 2, axis: "x" },
  map_sha256: "ab",
};

const est = (value: number, share: number, unit: string) => ({
  value,
  lower: value * (1 - share),
  upper: value * (1 + share),
  unit,
});

const answer = (frequency: number, over: Partial<HeatingAnswer> = {}): HeatingAnswer => ({
  name: `${frequency} Hz`,
  peak_strain: 0.05,
  frequency_hz: frequency,
  answered_by: "model",
  doubts: [],
  quantities: {
    peak_temperature_rise_k: est(2 * frequency, 0.019, "K"),
    total_dissipation_mj: est(30, 0.02, "mJ"),
    adiabatic_rise_per_cycle_k_max: est(0.5, 0.021, "K"),
  },
  stays_cool_enough: null,
  ...over,
});

const answers = (loads: HeatingAnswer[], over: Partial<HeatingAnswers> = {}): HeatingAnswers => ({
  workspace_dir: "study_3d",
  allowed_rise_k: null,
  loads,
  counts: { from_model: loads.length, solved: 0, unanswered: 0 },
  fields_npz: "study_3d/results_3d/answered_self_heating.npz",
  meaning: "",
  limits: ["not a test in the lab"],
  ...over,
});

const envelope = (over: Partial<Envelope>): Envelope =>
  ({
    ok: true,
    capability: PREDICT_HEATING,
    dry_run: false,
    artifact_paths: [],
    allowed_next_actions: [],
    wall_time_s: 0.1,
    invocation_index: 1,
    ...over,
  }) as Envelope;

const show = (ui: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );

function inProject(map: HeatingMapDoc | null, runs: unknown[] = []) {
  vi.spyOn(api, "project").mockResolvedValue({
    previews: [{ path: "study_3d/geometry_3d/preview_3d.json", mtime: 1 }],
  } as unknown as Project);
  vi.spyOn(api, "runs").mockResolvedValue({ schema: "", runs } as never);
  vi.spyOn(api, "artifactJson").mockImplementation(async () => {
    if (map) return map as never;
    throw new ApiError(404, "not_found", "none");
  });
}

test("both steps are run on the Surrogate page", () => {
  expect(capabilityHref(MAP_HEATING)).toBe("/p/surrogate#part-heating");
  expect(capabilityHref(PREDICT_HEATING)).toBe("/p/surrogate#part-heating");
});

test("the other frequencies stay within the map", () => {
  const asked = askedHeating(0.05, 1, { ...MAP.within, frequency_from_hz: 0.123456789, frequency_to_hz: 9.87654321 });
  expect(asked[0]).toMatchObject({ peak_strain: 0.05, frequency_hz: 1 });
  expect(asked[1]?.frequency_hz).toBe(0.123456789);
  expect(asked[asked.length - 1]?.frequency_hz).toBe(9.87654321);
});

test("a map shows its bands, a curve for each peak strain and the runs behind them", () => {
  show(
    <HeatingMapResult
      result={{
        meaning: "On 29 runs that the map had not seen it was close.",
        warnings: ["wide"],
        limits: [],
        map: MAP,
        grid: {
          peak_strain: [0.01, 0.1],
          frequency_hz: [0.1, 1, 10],
          peak_temperature_rise_k: [
            [0.1, 0.2, 0.1],
            [10, 20, 10],
          ],
        },
        report: {
          learned_runs: 16,
          test_runs: 29,
          seconds: 125,
          gaps: [{ peak_strain: 0.03, frequency_hz: 2, peak_temperature_rise_k: 0.012, total_dissipation_mj: 0.01 }],
        },
      }}
    />,
  );
  expect(screen.getByText("± 1.9 %")).toBeInTheDocument();
  expect(screen.getByText(/45 runs through the load cycles/)).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /for several peak strains/ })).toBeInTheDocument();
  expect(screen.getAllByText("10 % peak strain").length).toBeGreaterThan(0);
  expect(screen.getByText("1.2 %")).toBeInTheDocument();
  expect(screen.getByText("wide")).toBeInTheDocument();
});

test("an answer says how warm, whether that is allowed, and how far the part can go", () => {
  const cool = { passed: false, largest_strain: 0.031, at_least: false };
  show(
    <HeatingAnswersResult
      result={answers([answer(1, { stays_cool_enough: cool }), answer(0.1), answer(3), answer(10)], { allowed_rise_k: 1 })}
    />,
  );
  expect(screen.getByText("within the error band")).toBeInTheDocument();
  expect(screen.getByText("2 ± 0.038 K")).toBeInTheDocument();
  expect(screen.getByText("more than 1 K")).toBeInTheDocument();
  expect(screen.getByText("3.1 %").parentElement).toHaveTextContent("At 1 Hz the part stays below that up to 3.1 % peak strain.");
  expect(screen.getByRole("img", { name: /at this peak strain/ })).toHaveTextContent("allowed");
  expect(screen.getByText("The error band is at most ± 0.38 K.")).toBeInTheDocument();
  expect(screen.getByText("fields of study_3d/results_3d/answered_self_heating.npz")).toBeInTheDocument();
});

test("a load without an answer says why, and one that was solved too", () => {
  const doubts = ["the frequency is outside of what the map was made for"];
  const { unmount } = show(
    <HeatingAnswersResult result={answers([answer(30, { answered_by: "nobody", quantities: null, doubts })])} />,
  );
  expect(screen.getByText(/The map does not answer this load: the frequency is outside/)).toBeInTheDocument();
  expect(screen.queryByText(/fields of/)).not.toBeInTheDocument();
  unmount();
  show(<HeatingAnswersResult result={answers([answer(30, { answered_by: "solver", doubts })])} />);
  expect(screen.getByText(/It was solved because the frequency is outside/)).toBeInTheDocument();
});

test("a dry run says how many runs, and how long when it knows", () => {
  const plan = (estimated_seconds: number | null, runs_kept: number) =>
    envelope({
      capability: MAP_HEATING,
      dry_run: true,
      result: {
        estimated_fem_solves: 2 * (45 - runs_kept),
        details: { learned_runs: 16, test_runs: 29, runs_kept, cycles_per_run: 2, estimated_seconds },
      } as never,
    });
  const { unmount } = show(<HeatingPlan env={plan(null, 0)} />);
  expect(screen.getByText("90")).toBeInTheDocument();
  expect(screen.getByText(/as long as one Cyclic self-heating analysis/)).toBeInTheDocument();
  unmount();
  show(<HeatingPlan env={plan(600, 10)} />);
  expect(screen.getByText(/10 of them done already/)).toBeInTheDocument();
  expect(screen.getByText("10 min")).toBeInTheDocument();
});

test("asking shows the answer without a solve, and the solver is one click away", async () => {
  inProject(MAP);
  const invoke = vi.spyOn(api, "invoke").mockResolvedValue(envelope({ result: answers([answer(1)]) as never }));
  const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ id: "j1", state: "QUEUED", capability: PREDICT_HEATING } as never);
  vi.spyOn(api, "job").mockResolvedValue({ id: "j1", state: "QUEUED", capability: PREDICT_HEATING } as never);
  show(<HeatLoads />);
  expect(await screen.findByText(/Peak temperature rise within ± 1.9 %/)).toHaveTextContent("29 runs of 2 load cycles along x");
  fireEvent.change(screen.getByRole("slider", { name: "Frequency" }), { target: { value: "0.5" } });
  await userEvent.type(screen.getByLabelText("Allowed temperature rise (K), optional"), "5");
  await userEvent.click(screen.getByRole("button", { name: "Show how warm it gets" }));
  await waitFor(() => expect(invoke).toHaveBeenCalledOnce());
  const [name, args] = invoke.mock.calls[0] as unknown as [string, Record<string, unknown> & { loads: Record<string, number>[] }];
  expect(name).toBe(PREDICT_HEATING);
  expect(args).toMatchObject({ workspace_dir: "study_3d", mode: "fast", allowed_rise_k: 5 });
  expect(args.loads[0]?.frequency_hz).toBeCloseTo(3.16, 1);
  await userEvent.click(screen.getByRole("button", { name: "Solve this load with FEM" }));
  expect(submit.mock.calls[0]?.[1]).toMatchObject({ mode: "exact", allowed_rise_k: 5 });
  expect((submit.mock.calls[0]?.[1] as { loads: unknown[] }).loads).toHaveLength(1);
});

test("the map form starts from the last cyclic run of the part", async () => {
  inProject(null, [
    { capability: "multiphysics.solve_cyclic_self_heating_3d", arguments: { workspace_dir: "other", cycles: 9 } },
    {
      capability: "multiphysics.solve_cyclic_self_heating_3d",
      arguments: { workspace_dir: "study_3d", cycles: 3, peak_strain: 0.05, frequency_hz: 1 },
    },
  ]);
  vi.spyOn(api, "capability").mockResolvedValue({
    name: MAP_HEATING,
    cost_class: "TRAINING_JOB",
    input_schema: { type: "object", properties: { workspace_dir: { type: "string" }, cycles: { type: "integer", title: "Cycles" } } },
  } as never);
  vi.spyOn(api, "jobs").mockResolvedValue([]);
  show(<HeatLoads />);
  expect(await screen.findByText(/those of your last run/)).toBeInTheDocument();
  expect(await screen.findByLabelText(/Cycles/)).toHaveValue(3);
});

test("a run that needs more solves than are left can be given them", async () => {
  const allow = vi.spyOn(api, "allowSolves").mockRejectedValueOnce(new ApiError(409, "SESSION_BUSY", "A run is using this project."));
  allow.mockResolvedValueOnce({ granted: true });
  show(
    <MoreSolves
      env={envelope({
        dry_run: true,
        result: { estimated_fem_solves: 90, fem_solves_left: 32, budget_ok: false, details: { estimated_seconds: 2400 } } as never,
      })}
    />,
  );
  expect(screen.getByText("This needs 90 FEM solves, and 32 are left in this project.")).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Allow 90 FEM solves" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("A run is using this project.");
  await userEvent.click(screen.getByRole("button", { name: "Allow 90 FEM solves" }));
  expect(await screen.findByRole("status")).toHaveTextContent("90 FEM solves are allowed now.");
  expect(allow).toHaveBeenLastCalledWith(90, 4800);
});

test("nothing is offered while there is room, and a refused run is offered some", () => {
  const { container, unmount } = show(
    <MoreSolves env={envelope({ dry_run: true, result: { estimated_fem_solves: 5, fem_solves_left: 32, budget_ok: true } as never })} />,
  );
  expect(container).toBeEmptyDOMElement();
  unmount();
  show(<MoreSolves env={envelope({ ok: false, error_code: "BUDGET_OR_RESOURCE_LIMIT", result: null })} />);
  expect(screen.getByRole("button", { name: "Allow 100 FEM solves" })).toBeInTheDocument();
});

test("a curve says that points are missing from it", () => {
  const none = { answered_by: "nobody" as const, quantities: null, doubts: ["the heat does not add up"] };
  show(<HeatingAnswersResult result={answers([answer(1), answer(0.1, none), answer(3), answer(10)])} />);
  expect(screen.getByRole("img", { name: /over frequency at this peak strain/ })).toBeInTheDocument();
  expect(screen.getByText(/^1 of 4 points are left out/)).toBeInTheDocument();
});
