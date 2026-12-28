import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { ApiError, api } from "../api/client";
import type { Envelope, Project } from "../api/types";
import { AnswersPlan, CalibrationResult, PartAnswersResult } from "../components/PartAnswers";
import { PartLoads } from "../components/PartLoads";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import {
  CALIBRATE_PART,
  PREDICT_PART,
  askedLoads,
  direction,
  percent,
  totalForce,
  type AnsweredLoad,
  type AnsweredLoads,
  type LoadRange,
} from "../lib/partLoads";

vi.mock("../components/PartFields", () => ({ PartFields: ({ file }: { file: string }) => <div>fields of {file}</div> }));

afterEach(() => vi.restoreAllMocks());

const RANGE: LoadRange = {
  scale: [0.2, 1.5],
  tilts: [
    { towards: [0, 0, 1], up_to_deg: 15 },
    { towards: [1, 0, 0], up_to_deg: 15 },
  ],
  share: 0.25,
  forces_n: { "face-0006": [0, -2.5, 0] },
};

const BANDS = {
  coverage: 0.9,
  confidence: 0.95,
  share_of_part: 0.95,
  test_loads: 29,
  quantities: { peak_von_mises_mpa: 0.013, quadrature_peak_von_mises_mpa: 0.0076, max_displacement_mm: 0.0056 },
  fields: { von_mises_mpa: 0.021, displacement_mm: 0.0047 },
  bands_sha256: "ab",
};

const est = (value: number, share: number, unit = "") => ({ value, lower: value * (1 - share), upper: value * (1 + share), unit });

function load(scale: number, over: Partial<AnsweredLoad> = {}): AnsweredLoad {
  return {
    name: `${scale} times`,
    asked: { scale },
    forces_n: { "face-0006": [0, -2.5 * scale, 0] },
    answered_by: "model",
    doubts: [],
    quantities: {
      peak_von_mises_mpa: est(0.35 * scale, 0.013, "MPa"),
      quadrature_peak_von_mises_mpa: est(0.45 * scale, 0.0076, "MPa"),
      max_displacement_mm: est(20 * scale, 0.0056, "mm"),
    },
    safety_factor: est(3.3 / scale, 0.013),
    ...over,
  };
}

const REFUSED: Partial<AnsweredLoad> = {
  answered_by: "nobody",
  doubts: ["the size of the loads is outside of what was learned"],
  quantities: null,
  safety_factor: null,
};

function answers(loads: AnsweredLoad[], over: Partial<AnsweredLoads> = {}): AnsweredLoads {
  return {
    workspace_dir: "study_3d",
    mode: "fast",
    requirement: { allowable_von_mises_mpa: 1.5, safety_factor: 1.5 },
    range: RANGE,
    bands: BANDS,
    why_no_bands: null,
    loads,
    counts: {
      from_model: loads.filter((l) => l.answered_by === "model").length,
      solved: loads.filter((l) => l.answered_by === "solver").length,
      unanswered: loads.filter((l) => l.answered_by === "nobody").length,
    },
    largest_load: null,
    fields_npz: "study_3d/results_3d/answered_load.npz",
    meaning: "",
    warnings: [],
    limits: ["Says nothing about a test in the lab."],
    ...over,
  };
}

const envelope = (over: Partial<Envelope>): Envelope =>
  ({
    ok: true,
    capability: PREDICT_PART,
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
    previews: [
      { path: "old/geometry_3d/preview_3d.json", mtime: 1 },
      { path: "study_3d/geometry_3d/preview_3d.json", mtime: 2 },
    ],
  } as unknown as Project);
  vi.spyOn(api, "capabilities").mockResolvedValue([]);
  vi.spyOn(api, "artifactJson").mockImplementation((path: string) => {
    if (path in files) return Promise.resolve(files[path] as never);
    return Promise.reject(new ApiError(404, "NOT_FOUND", "no such file"));
  });
}

const READY = {
  "study_3d/part_answers_3d/answer_bands.json": BANDS,
  "study_3d/part_answers_3d/report.json": { training: { range: RANGE } },
};

test("an answer shows its band, what it means for the brief and where it holds", () => {
  show(<PartAnswersResult result={answers([load(1)])} />);
  expect(screen.getByText("within the error band")).toBeInTheDocument();
  expect(screen.getByText("0.35 ± 0.0045 MPa")).toBeInTheDocument();
  expect(screen.getByText("above the 1.5 of the brief")).toBeInTheDocument();
  expect(screen.getByText("Says nothing about a test in the lab.")).toBeInTheDocument();
  expect(screen.getByText("fields of study_3d/results_3d/answered_load.npz")).toBeInTheDocument();
});

test("a safety factor whose band includes the required one asks for a solve", () => {
  show(<PartAnswersResult result={answers([load(1, { safety_factor: est(1.505, 0.013) })])} />);
  expect(screen.getByText(/the band includes the 1.5 of the brief, solve it to be sure/)).toBeInTheDocument();
});

test("a load below the brief says so", () => {
  show(<PartAnswersResult result={answers([load(1, { safety_factor: est(1.2, 0.013) })])} />);
  expect(screen.getByText("below the 1.5 of the brief")).toBeInTheDocument();
});

test("a load the model does not answer says why and shows no numbers", () => {
  show(<PartAnswersResult result={answers([load(2, REFUSED)], { fields_npz: null })} />);
  expect(screen.getByText("not answered")).toBeInTheDocument();
  expect(
    screen.getByText("The model does not answer this load: the size of the loads is outside of what was learned."),
  ).toBeInTheDocument();
  expect(screen.queryByText("Safety factor")).not.toBeInTheDocument();
});

test("a load that was solved has no band and says why it was solved", () => {
  const exact = { value: 0.7, lower: 0.7, upper: 0.7, unit: "MPa" };
  const solved = load(2, { answered_by: "solver", doubts: ["it is too large"], quantities: { peak_von_mises_mpa: exact } });
  show(<PartAnswersResult result={answers([solved])} />);
  expect(screen.getByText("solved with FEM")).toBeInTheDocument();
  expect(screen.getByText("0.7 MPa")).toBeInTheDocument();
  expect(screen.getByText("It was solved because it is too large.")).toBeInTheDocument();
});

test("loads of several sizes give a curve with the required safety factor and a table of all of them", () => {
  const loads = [load(1), load(0.2), load(0.8), load(1.4), load(1.5, REFUSED)];
  show(<PartAnswersResult result={answers(loads)} />);
  const chart = screen.getByRole("img", { name: "Safety factor over the size of the load" });
  expect(within(chart).getByText("required")).toBeInTheDocument();
  expect(screen.getByText(/The error band, at most ± 0.21, is thinner than the line/)).toBeInTheDocument();
  expect(screen.getByText("All 5 loads: 4 from the model, 0 solved, 1 not answered")).toBeInTheDocument();
  expect(within(screen.getByRole("table", { name: "Answers for every load" })).getAllByRole("row")).toHaveLength(6);
});

test("without a brief the curve is the peak stress, and a wide band is drawn", () => {
  const wide = (s: number) =>
    load(s, { safety_factor: null, quantities: { quadrature_peak_von_mises_mpa: est(0.45 * s, 0.1, "MPa") } });
  show(<PartAnswersResult result={answers([wide(1), wide(0.5), wide(1.5)], { requirement: null })} />);
  expect(screen.getByRole("img", { name: "Peak von Mises (MPa) over the size of the load" })).toBeInTheDocument();
  // In the legend and in the table behind the chart.
  expect(screen.getAllByText("Lower end of the band").length).toBeGreaterThan(0);
});

test("the largest load says whether a solve confirmed it, and why there is none", () => {
  const found = { found: true as const, scale: 1.5, at_least: true, confirmed: true, load: load(1.5) };
  const { unmount } = show(<PartAnswersResult result={answers([load(1)], { largest_load: found })} />);
  expect(screen.getByText("confirmed with FEM")).toBeInTheDocument();
  expect(screen.getByText(/up to at least/)).toHaveTextContent("up to at least 3.75 N, 1.5 times its load. That is the largest load");
  unmount();
  const none = { found: false as const, reason: "the smallest load misses the safety factor" };
  show(<PartAnswersResult result={answers([load(1)], { largest_load: none })} />);
  expect(screen.getByText("No largest load was found: the smallest load misses the safety factor.")).toBeInTheDocument();
});

test("a calibration shows the bands and every load it was tested on", () => {
  const gap = { peak_von_mises_mpa: 0.013, quadrature_peak_von_mises_mpa: 0.0076, max_displacement_mm: 0.0056 };
  const doc = {
    meaning: "Its peak stress was within 1.3 %.",
    warnings: ["The widest band is wider than what is accepted."],
    limits: [],
    bands: BANDS,
    report: { closer_solves: 8, test_solves: 29, seconds: 108, gaps: [gap, gap] },
  };
  show(<CalibrationResult result={doc} />);
  expect(screen.getByText("Its peak stress was within 1.3 %.")).toBeInTheDocument();
  expect(screen.getByText("± 1.3 %")).toBeInTheDocument();
  expect(screen.getByText(/37 solves on your part's own mesh, 108 s/)).toBeInTheDocument();
  expect(screen.getByRole("note")).toHaveTextContent("wider than what is accepted");
  expect(screen.getByText("2 loads it was tested on")).toBeInTheDocument();
});

test("results of another kind are left to the general view", () => {
  const { container } = show(
    <>
      <PartAnswersResult result={{}} />
      <CalibrationResult result={null} />
    </>,
  );
  expect(container).toBeEmptyDOMElement();
});

test("a dry run tells the solves and why loads need them", () => {
  const plan = (capability: string, details: Record<string, unknown>) =>
    envelope({ capability, dry_run: true, result: { planned: true, details } });
  const { unmount } = show(
    <AnswersPlan
      env={plan(CALIBRATE_PART, { closer_solves: 8, test_solves: 29, solves_kept: 5, part_mesh_nodes: 4577, estimated_seconds: 60 })}
    />,
  );
  expect(screen.getByText("32")).toBeInTheDocument();
  expect(screen.getByText(/5 of them done already/)).toBeInTheDocument();
  unmount();
  show(
    <AnswersPlan
      env={plan(PREDICT_PART, { from_model: 3, solves: 1, loads: [{ name: "gust", doubts: ["it is too large"] }, { name: "a", doubts: [] }] })}
    />,
  );
  expect(screen.getByText("gust: it is too large.")).toBeInTheDocument();
});

test("a part without bands is told how to get ready", async () => {
  inProject({});
  show(<PartLoads />);
  expect(await screen.findByText("Get the part ready")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Show the answer" })).not.toBeInTheDocument();
});

test("a project without a part leads to Geometry", async () => {
  vi.spyOn(api, "project").mockResolvedValue({ previews: [] } as unknown as Project);
  show(<PartLoads />);
  expect(await screen.findByRole("link", { name: "Go to Geometry" })).toHaveAttribute("href", "/p/geometry");
});

test("bands that cannot be read are an error, not a part without bands", async () => {
  inProject(READY);
  vi.spyOn(api, "artifactJson").mockRejectedValue(new ApiError(500, "BROKEN", "unreadable"));
  show(<PartLoads />);
  expect(await screen.findByRole("alert")).toHaveTextContent("could not be read");
});

test("asking shows the answer without a solve, and offers one for a load it has no answer for", async () => {
  inProject(READY);
  const invoke = vi.spyOn(api, "invoke").mockResolvedValue(envelope({ result: answers([load(1, REFUSED)], { fields_npz: null }) as never }));
  const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ id: "j1", state: "QUEUED", capability: PREDICT_PART } as never);
  vi.spyOn(api, "job").mockResolvedValue({ id: "j1", state: "QUEUED", capability: PREDICT_PART } as never);
  show(<PartLoads />);
  expect(await screen.findByText(/Peak stress within ± 1.3 %/)).toHaveTextContent("for 90 % of loads with 95 % confidence");
  expect(screen.getByText("1 × (2.5 N)")).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Show the answer" }));
  await waitFor(() => expect(invoke).toHaveBeenCalledOnce());
  const [name, args] = invoke.mock.calls[0] as unknown as [string, { mode: string; workspace_dir: string; loads: unknown[] }];
  expect(name).toBe(PREDICT_PART);
  expect(args.mode).toBe("fast");
  expect(args.workspace_dir).toBe("study_3d");
  expect(args.loads).toHaveLength(14);
  await userEvent.click(await screen.findByRole("button", { name: "Solve this load with FEM" }));
  expect(submit).toHaveBeenCalledWith(
    PREDICT_PART,
    { workspace_dir: "study_3d", loads: [{ name: "this load", scale: 1 }], mode: "exact" },
    false,
  );
});

test("the sliders say which way the loads are answered", async () => {
  inProject({
    ...READY,
    "study_3d/part_answers_3d/report.json": { training: { range: RANGE, method: "interpolation" } },
  });
  show(<PartLoads />);
  expect(await screen.findByText(/Peak stress within ± 1.3 %/)).toHaveTextContent(
    "Answered by interpolation between solved loads.",
  );
});

test("the largest safe load is a job, and an error of the server is shown", async () => {
  inProject(READY);
  const submit = vi.spyOn(api, "submitJob").mockRejectedValue(new ApiError(409, "BUDGET", "no solves left"));
  show(<PartLoads />);
  await userEvent.click(await screen.findByRole("button", { name: "Find the largest safe load" }));
  expect(submit.mock.calls[0]?.[1]).toMatchObject({ find_largest_load: true });
  expect(await screen.findByRole("alert")).toHaveTextContent("BUDGET: no solves left");
});

test("loads that changed beyond what was learned hide the sliders", async () => {
  inProject({ ...READY, "study_3d/part_answers_3d/report.json": { training: { range: { ...RANGE, scale: null } } } });
  show(<PartLoads />);
  expect(await screen.findByText(/have changed in a way that was not learned/)).toBeInTheDocument();
  expect(screen.queryByRole("slider")).not.toBeInTheDocument();
});

test("small helpers: percent, directions, forces and the loads of the curve", () => {
  expect(percent(0.0131)).toBe("1.3 %");
  expect(direction([0, 0, 1])).toBe("+z");
  expect(direction([0, -1, 0])).toBe("−y");
  expect(direction([0.6, 0.8, 0])).toBe("(0.60, 0.80, 0.00)");
  expect(totalForce({ a: [3, 0, 0], b: [0, 4, 0] })).toBe(5);
  const asked = askedLoads(0.7, [5, 0], RANGE);
  expect(asked[0]).toEqual({ name: "this load", scale: 0.7, tilt_deg: [5, 0] });
  expect(asked[1]?.scale).toBe(0.2);
  expect(asked.at(-1)?.scale).toBe(1.5);
  expect(askedLoads(1, [0, 0], { ...RANGE, scale: null })).toEqual([{ name: "this load", scale: 1 }]);
});

test("both steps have a name and lead to the section", () => {
  expect(capabilityLabel(PREDICT_PART)).toBe("Try other loads on your part");
  expect(capabilityHref(PREDICT_PART)).toBe("/p/surrogate#part-loads");
  expect(capabilityHref(CALIBRATE_PART)).toBe("/p/surrogate#part-loads");
});
