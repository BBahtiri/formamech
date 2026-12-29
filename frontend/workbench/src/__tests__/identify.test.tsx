import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Project } from "../api/types";
import {
  CalibrationResult,
  SensorTwinResult,
  SensorTwinTool,
  isCalibration,
  isSensorTwinResult,
  modelErrorLine,
  type SensorTwinResultDoc,
} from "../components/SensorTwin";
import { StatementProposal } from "../components/StatementProposal";

vi.mock("../components/Viewer3D", () => ({ default: () => <div data-testid="viewer-3d" /> }));

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const envelope = (result: unknown, ok = true, extra: object = {}) => ({
  ok,
  capability: "x",
  dry_run: false,
  result,
  error_code: ok ? null : "INVALID_ARGUMENTS",
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: null,
  wall_time_s: 0.01,
  budget: {},
  ...extra,
});

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

const TEXT = "Steel bracket bolted at the left end, 2 kN down at the free end.";
const PROPOSED = {
  workspace_dir: "study_3d",
  faces: [
    { face_tag: "face-0001", role: "clamped" },
    { face_tag: "face-0002", role: "loaded", force_n: [0, 0, -2000] },
  ],
  material: { preset: "steel-s355" },
};

const READ = {
  status: "NEEDS_CONFIRMATION",
  findings: [
    { field: "material", value: "steel-s355", span: [0, 5], text: "Steel", how: "assumed", assumption: "'steel' was read as S355" },
    { field: "clamped", value: ["face-0001"], span: [15, 35], text: "bolted at the left end", how: "read" },
    { field: "load", value: { face_tag: "face-0002", force_n: [0, 0, -2000] }, span: [37, 63], text: "2 kN down at the free end", how: "read" },
  ],
  assumptions: ["'steel' was read as S355"],
  questions: [],
  missing: [],
  unused_quantities: [],
  conventions: "left/right are the x_min/x_max sides",
  proposed_brief: PROPOSED,
  draft_brief: PROPOSED,
};

describe("StatementProposal", () => {
  it("shows which words became which value and saves the brief only when asked", async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("cad.propose_brief_from_text/invoke")) return json(envelope(READ));
      if (url.includes("cad.set_design_brief_3d/invoke")) return json(envelope({ clamped_faces: ["face-0001"], loaded_faces: ["face-0002"] }));
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    wrap(<StatementProposal workspace="study_3d" />);

    await userEvent.type(screen.getByLabelText("Load case in words"), TEXT);
    await userEvent.click(screen.getByRole("button", { name: "Read it" }));
    expect(await screen.findByText("check the assumptions")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "What was read" });
    expect(within(table).getByText("face-0002: force (0, 0, -2000) N")).toBeInTheDocument();
    expect(within(table).getByText(/bolted at the left end/)).toBeInTheDocument();
    expect(screen.getAllByText("'steel' was read as S355").length).toBeGreaterThan(0);
    // Reading changed nothing.
    const calls = () => (fetchMock.mock.calls as unknown as [string, RequestInit][]);
    expect(calls().some(([u]) => u.includes("cad.set_design_brief_3d"))).toBe(false);

    await userEvent.click(screen.getByRole("button", { name: "Use it, assumptions checked" }));
    expect(await screen.findByText(/Saved as the design brief/)).toBeInTheDocument();
    const call = calls().find(([u]) => u.includes("cad.set_design_brief_3d/invoke"));
    expect(JSON.parse(String(call?.[1].body))).toEqual({ arguments: PROPOSED, dry_run: false });
  });

  it("asks its questions and offers nothing to save when something is missing", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        json(
          envelope({
            ...READ,
            status: "INSUFFICIENT",
            findings: [],
            assumptions: [],
            questions: ["Which face of the part is held (clamped, bolted, welded)?"],
            missing: ["clamped faces"],
            proposed_brief: null,
          }),
        ),
      ),
    );
    wrap(<StatementProposal workspace="study_3d" />);
    await userEvent.type(screen.getByLabelText("Load case in words"), "2 kN down");
    await userEvent.click(screen.getByRole("button", { name: "Read it" }));
    expect(await screen.findByText("something is missing")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Which face of the part is held");
    expect(screen.queryByRole("button", { name: /Use/ })).not.toBeInTheDocument();
  });
});

const TWIN: SensorTwinResultDoc = {
  verdict: "IDENTIFIED",
  reasons: [],
  warnings: [],
  workspace_dir: "study_3d",
  observation: { count: 10, kinds: { strain: 10 }, noise: { strain: { source: "stated in the sensor file", median_sigma: 2e-6 } } },
  candidates: [
    {
      hypothesis_id: "H02",
      label: "a force on face-0002; held at face-0001",
      n_params: 3,
      heldout_misfit_ratio: 0.98,
      heldout_calibrated_misfit: 0.75,
      worst_relative_spread: 0.02,
      within_tolerance_of_best: true,
      selected: true,
    },
    {
      hypothesis_id: "H09",
      label: "a pressure on face-0006; held at face-0001",
      n_params: 1,
      heldout_misfit_ratio: 33.9,
      heldout_calibrated_misfit: 32.4,
      worst_relative_spread: 0.003,
      within_tolerance_of_best: false,
      selected: false,
    },
  ],
  selected: "H02",
  estimate: {
    loads: [
      {
        face_tag: "face-0002",
        kind: "force",
        force_n: [-9.6, -0.6, -498.4],
        force_90_n: [
          [-26.6, 7.4],
          [-3.3, 2.1],
          [-500.6, -496.3],
        ],
        magnitude_n: 498.5,
      },
    ],
    peak_von_mises_mpa: { mean: 96.2, p05: 95.6, p95: 96.9 },
    max_displacement_mm: 0.01,
    safety: { allowable_von_mises_mpa: 355, safety_factor: 3.69, safety_factor_90: [3.66, 3.7] },
    informed_fraction_of_nodes: 1,
    unloaded_candidate_faces: [{ face_tag: "face-0003", upper_90_n: 41.5, tested: true }],
  },
  sensors: [{ sensor_id: "SG01", kind: "strain", measured: 3.86e-4, predicted: 3.85e-4, sigma: 2e-6, z: -0.5, heldout_z: 0.4 }],
  heldout: { misfit_ratio: 0.98, calibrated_misfit: 0.75 },
  epistemic_scope: "Numerical inference under a linear-elastic FEM model. Not an experimental validation.",
  receipt_sha256: "ab".repeat(32),
  fields_npz: "study_3d/results_3d/sensor_twin_fields.npz",
  latest_fields_npz: "study_3d/results_3d/latest_fem_3d.npz",
  proposed_brief: PROPOSED,
};

describe("SensorTwinResult", () => {
  it("shows the verdict, the loads with their bands and saves them as the brief", async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("cad.set_design_brief_3d/invoke")) return json(envelope({ clamped_faces: ["face-0001"], loaded_faces: ["face-0002"] }));
      if (url.includes("preview_3d.json")) return json({ nodes_mm: [], triangles: [], face_groups: [], geometry_id: "g", node_count: 0, cell_count: 0 });
      if (url.includes("/project/fields")) return json({ path: "x", fields: {} });
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    expect(isSensorTwinResult(TWIN)).toBe(true);
    wrap(<SensorTwinResult doc={TWIN} />);
    expect(screen.getByText("loads identified")).toBeInTheDocument();
    const loads = screen.getByRole("table", { name: "Identified loads" });
    expect(within(loads).getByText(/498.5 N in total/)).toBeInTheDocument();
    expect(within(loads).getByText("no load needed; up to 41.5 N still fits the readings (90%)")).toBeInTheDocument();
    expect(screen.getByText("90%: 3.66 to 3.7")).toBeInTheDocument();
    expect(screen.getByText(/Not an experimental validation/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Use these loads as the design brief" }));
    expect(await screen.findByRole("link", { name: "Check the part against them" })).toHaveAttribute("href", "/p/certify");
    const call = (fetchMock.mock.calls as unknown as [string, RequestInit][]).find(([u]) => u.includes("cad.set_design_brief_3d/invoke"));
    expect(JSON.parse(String(call?.[1].body))).toEqual({ arguments: PROPOSED, dry_run: false });
  });

  it("shows each warning of the answer on its own, such as a short calibration", () => {
    wrap(<SensorTwinResult doc={{ ...TWIN, warnings: ["The calibration is short: 20 sets of readings.", "Second warning."] }} />);
    const notes = screen.getAllByRole("note").map((n) => n.textContent);
    expect(notes).toContain("The calibration is short: 20 sets of readings.");
    expect(notes).toContain("Second warning.");
  });

  it("puts the reasons of a refusal first and offers no brief", () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ path: "x", fields: {} })));
    wrap(
      <SensorTwinResult
        doc={{
          ...TWIN,
          verdict: "REFUSED",
          reasons: ["the readings do not fix the y component of the force on face-0002"],
          proposed_brief: null,
          fields_npz: undefined,
        }}
      />,
    );
    expect(screen.getByText("refused")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("do not fix the y component");
    expect(screen.queryByRole("button", { name: /design brief/ })).not.toBeInTheDocument();
  });
});

describe("model error", () => {
  it("says whether the bands rest on a measured or an assumed model error", () => {
    expect(modelErrorLine({ ...TWIN, settings: { model_error_fraction: 0.02 } })).toMatch(/Not calibrated: the bands assume the model is within 2%/);
    const calibrated = {
      ...TWIN,
      settings: { model_error_fraction: 0.069, response_scale: 0.964 },
      calibration: { response_scale: 0.964, model_error_fraction: 0.069, cases: 120, receipt_sha256: "cd".repeat(32) },
    };
    expect(modelErrorLine(calibrated)).toMatch(/Calibrated on 120 known-load reading set\(s\): the part reads 0.964 times the model/);
    expect(modelErrorLine(calibrated)).toMatch(/6.9% of each reading/);
    const learned = {
      ...calibrated,
      observation: { ...TWIN.observation, count: 4, readings_on_learned_response: 4 },
      calibration: { ...calibrated.calibration, between_test_scale: 0.069, between_test_scale_source: "assumed, not measured" },
    };
    expect(modelErrorLine(learned)).toMatch(/4 of 4 readings follow how the test showed these loads reach the sensors/);
    expect(modelErrorLine(learned)).toMatch(/6.9% for the part responding differently from one test to the next \(assumed until a second known-load test measures it\)/);
    expect(isCalibration({ response_scale: 1, per_sensor: [] })).toBe(true);
    expect(isCalibration(TWIN)).toBe(false);
  });
});

describe("CalibrationResult", () => {
  it("says above its numbers that a calibration from few readings is short", () => {
    render(
      <CalibrationResult
        doc={{
          response_scale: 0.96,
          model_error_fraction: 0.07,
          model_error_fraction_without_scale: 0.08,
          cases: 1,
          readings: 4,
          per_sensor: [],
          calibration_path: "box/identification/sensor_twin_calibration.json",
          receipt_sha256: "a".repeat(64),
          note: "",
          warnings: ["The calibration is short: 1 set of readings."],
        }}
      />,
    );
    expect(screen.getByRole("note")).toHaveTextContent("The calibration is short");
  });
});

describe("SensorTwinTool", () => {
  it("asks for the brief first, since the readings are explained with the part's own model", async () => {
    const project: Partial<Project> = {
      name: "p",
      root: "/p",
      created_at: null,
      geometry: [],
      previews: [],
      results: [],
      stale_results: [],
      bundles: [],
      receipts: [],
      ledger: { serving: false, harness: true },
      legacy: { two_d: false, three_d: true },
      job_count: 0,
      next_action: { page: "geometry", title: "", detail: "" },
      briefs: [],
      part_checks: [],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/project")) return json(project);
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<SensorTwinTool />);
    expect(await screen.findByText("State how the part is held first")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Geometry" })).toHaveAttribute("href", "/p/geometry");
  });
});
