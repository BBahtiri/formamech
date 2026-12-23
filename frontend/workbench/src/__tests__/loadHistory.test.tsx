import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { Envelope, FieldSet, PreviewMesh } from "../api/types";
import { LoadHistoryResult } from "../components/LoadHistoryResult";

vi.mock("../components/Viewer3D", () => ({
  default: ({ mesh, fieldSet, opensWith }: { mesh: PreviewMesh; fieldSet: FieldSet; opensWith?: string }) => (
    <div data-testid="viewer-3d" data-opens-with={opensWith} data-triangles={JSON.stringify(mesh.triangles)}>
      {fieldSet.path}
    </div>
  ),
}));

const YIELDED = "multiphysics.solve_stateful_j2_3d";
const PRESSURE = "fem.solve_follower_pressure_3d";
const CYCLED = "fem.solve_visco_hysteresis_3d";
const PRESSED = "fem.solve_sdf_contact_3d";
const HIT = "multiphysics.solve_transient_dynamics_3d";

const document = (over: Record<string, unknown> = {}) => ({
  schema: "formamech.part-load-history-3d-v1",
  workspace_dir: "bracket",
  meaning: "The part bends and stays bent.",
  findings: {},
  settings: {},
  warnings: [],
  limits: ["The part does not touch itself."],
  allowable_von_mises_mpa: null,
  total_load_n: 300,
  history: {},
  states: [{ id: "loaded", label: "Under the load", step: 3, fields_npz: "bracket/results_3d/loaded.npz" }],
  receipt_sha256: "ab".repeat(32),
  ...over,
});

const envelope = (capability: string, result: Record<string, unknown>, over: Partial<Envelope> = {}): Envelope => ({
  ok: true,
  capability,
  dry_run: false,
  result,
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: "ab".repeat(32),
  wall_time_s: 2,
  budget: {},
  ...over,
});

const show = (env: Envelope) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <LoadHistoryResult env={env} />
    </QueryClientProvider>,
  );

// The axis of the curve can carry the same words, as text of the drawing.
const stat = (label: string) => screen.getByText(label, { selector: "span" }).previousSibling;

beforeEach(() => {
  vi.spyOn(api, "artifactJson").mockResolvedValue({ nodes_mm: [], triangles: [] } as unknown as PreviewMesh);
  vi.spyOn(api, "fields").mockImplementation((path) => Promise.resolve({ path, fields: {} }));
});
afterEach(() => vi.restoreAllMocks());

describe("LoadHistoryResult", () => {
  it("says when a part yields, how far it stays bent, and shows both moments", async () => {
    show(
      envelope(
        YIELDED,
        document({
          findings: {
            yield_load_factor: 0.8,
            permanent_displacement_mm: 0.4,
            displacement_under_load_mm: 1.5,
            largest_plastic_strain: 0.021,
          },
          settings: { yield_stress_mpa: 250, yield_stress_source: "from your brief" },
          history: { load_displacement_mm: [0, 1, 1.5, 0.4], load_n: [0, 200, 300, 0] },
          states: [
            { id: "loaded", label: "Under the load", step: 2, fields_npz: "bracket/results_3d/loaded.npz" },
            { id: "unloaded", label: "Load taken off", step: 3, fields_npz: "bracket/results_3d/unloaded.npz" },
          ],
        }),
      ),
    );
    expect(screen.getByText("The part bends and stays bent.")).toBeInTheDocument();
    expect(stat("Begins to yield at (times your load)")).toHaveTextContent("0.8");
    expect(screen.getByText("yield stress 250 MPa, from your brief")).toBeInTheDocument();
    expect(stat("Stays bent by (mm)")).toHaveTextContent("0.4");
    expect(stat("Largest plastic strain")).toHaveTextContent("2.1 %");
    expect(screen.getByRole("img", { name: /loading and unloading/ })).toHaveTextContent("your load");
    const viewer = await screen.findByTestId("viewer-3d");
    expect(viewer).toHaveTextContent("loaded.npz");
    expect(viewer).toHaveAttribute("data-opens-with", "nodal_plastic_strain");
    await userEvent.click(screen.getByRole("tab", { name: "Load taken off" }));
    expect(await screen.findByText("bracket/results_3d/unloaded.npz")).toBeInTheDocument();
  });

  it("compares pressure that turns with the surface with pressure that does not", () => {
    show(
      envelope(
        PRESSURE,
        document({
          findings: { max_displacement_mm: 9, fixed_direction_displacement_mm: 6.5, peak_von_mises_mpa: 0.7 },
          allowable_von_mises_mpa: 1.2,
          history: { max_displacement_mm: [0, 4, 9], load_factor: [0, 0.5, 1] },
        }),
      ),
    );
    expect(stat("Largest movement (mm)")).toHaveTextContent("9");
    expect(stat("If the pressure kept its direction (mm)")).toHaveTextContent("6.5");
    expect(screen.getByText("your brief allows 1.2 MPa")).toBeInTheDocument();
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
  });

  it("shows how much work rubber loses on the first and the last load", () => {
    const cycle = (n: number, share: number) => ({
      cycle: n,
      peak_displacement_mm: 5,
      set_mm: 0.2 * n,
      energy_lost_n_mm: 100 * share,
      energy_lost_share: share,
    });
    show(
      envelope(
        CYCLED,
        document({
          findings: { cycles: [cycle(1, 0.3), cycle(2, 0.12), cycle(3, 0.1)] },
          history: { load_displacement_mm: [0, 5, 0], load_n: [0, 300, 0] },
        }),
      ),
    );
    expect(stat("Work lost on the first load")).toHaveTextContent("30 %");
    expect(stat("Work lost on load 3")).toHaveTextContent("10 %");
    expect(stat("Still out of shape at the end (mm)")).toHaveTextContent("0.6");
  });

  it("shows the contact on the close-up the solve refined", async () => {
    show(
      envelope(
        PRESSED,
        document({
          findings: {
            tool_force_n: 500,
            tool_travel_mm: 0.1,
            mean_contact_pressure_mpa: 90,
            contact_area_mm2: 5.5,
            dent_mm: 0.03,
          },
          settings: { with_yielding: true },
          close_up: {
            mesh: "bracket/results_3d/close_ups/tool.json",
            fields: { loaded: "bracket/results_3d/close_ups/loaded.npz" },
          },
          history: { tool_travel_mm: [0, 0.1], tool_force_n: [0, 500] },
        }),
      ),
    );
    expect(stat("Force of the tool (N)")).toHaveTextContent("500");
    expect(stat("Mean contact pressure (MPa)")).toHaveTextContent("90");
    expect(screen.getByText("on 5.5 mm²")).toBeInTheDocument();
    expect(stat("Dent that stays (mm)")).toHaveTextContent("0.03");
    expect(await screen.findByTestId("viewer-3d")).toHaveTextContent("close_ups/loaded.npz");
    expect(api.artifactJson).toHaveBeenCalledWith("bracket/results_3d/close_ups/tool.json");
  });

  it("says what another part does to yours, and what becomes of it", () => {
    const pair = (findings: Record<string, unknown>) =>
      envelope(
        PRESSED,
        document({
          findings: { tool_force_n: 40, tool_travel_mm: 0.4, peak_von_mises_mpa: 12, other_part_peak_von_mises_mpa: 0.3, ...findings },
          settings: { tool_shape: "part", with_yielding: false, tool_part_allowable_von_mises_mpa: 0.5 },
          allowable_von_mises_mpa: 355,
          history: { tool_travel_mm: [0, 0.4], tool_force_n: [0, 40] },
        }),
      );
    const { unmount } = show(pair({ dent_mm: null, other_part_dent_mm: null }));
    expect(stat("Force between the parts (N)")).toHaveTextContent("40");
    expect(stat("Largest stress in your part (MPa)")).toHaveTextContent("12");
    expect(screen.getByText("your brief allows 355 MPa; 0.3 MPa in the other part, its brief allows 0.5 MPa")).toBeInTheDocument();
    unmount();
    show(pair({ dent_mm: 0.02, other_part_dent_mm: 0.01 }));
    expect(stat("Dent that stays in your part (mm)")).toHaveTextContent("0.02");
    expect(screen.getByText("0.01 mm in the other part")).toBeInTheDocument();
  });

  it("shows one of two parts at a time, because each hides the pressure on the other", async () => {
    vi.mocked(api.artifactJson).mockResolvedValue({
      nodes_mm: [],
      triangles: [
        [0, 1, 2],
        [3, 4, 5],
      ],
      face_groups: [
        { face_tag: "part:top", triangle_indices: [0] },
        { face_tag: "pressed:nose", triangle_indices: [1] },
      ],
    } as unknown as PreviewMesh);
    show(
      envelope(
        PRESSED,
        document({
          findings: { tool_force_n: 40, tool_travel_mm: 0.4 },
          settings: { tool_shape: "part" },
          close_up: { mesh: "bracket/results_3d/close_ups/both.json", fields: { loaded: "bracket/results_3d/close_ups/both.npz" } },
        }),
      ),
    );
    const viewer = await screen.findByTestId("viewer-3d");
    expect(viewer).toHaveAttribute("data-triangles", "[[0,1,2]]");
    await userEvent.selectOptions(screen.getByLabelText("Show"), "The other part");
    expect(viewer).toHaveAttribute("data-triangles", "[[3,4,5]]");
    await userEvent.selectOptions(screen.getByLabelText("Show"), "Both parts");
    expect(viewer).toHaveAttribute("data-triangles", "[[0,1,2],[3,4,5]]");
  });

  it("does not show a pressure the mesh could not resolve as if it had been computed", () => {
    show(
      envelope(
        PRESSED,
        document({
          findings: {
            tool_force_n: 500,
            tool_travel_mm: 0.1,
            mean_contact_pressure_mpa: null,
            contact_area_mm2: null,
            estimated_contact_pressure_mpa: 1100,
            peak_von_mises_mpa: 200,
          },
          warnings: ["The contact is narrower than the elements under it."],
        }),
      ),
    );
    expect(screen.queryByText("Mean contact pressure (MPa)")).not.toBeInTheDocument();
    expect(stat("Mean contact pressure, estimated (MPa)")).toHaveTextContent(/1,?100/);
    expect(screen.getByText(/by formula/)).toBeInTheDocument();
    expect(screen.getByText(/narrower than the elements/)).toHaveAttribute("role", "status");
    expect(stat("Largest stress (MPa)")).toHaveTextContent("200");
  });

  it("sets a blow against the same load put on slowly", () => {
    show(
      envelope(
        HIT,
        document({
          findings: {
            max_displacement_mm: 1.9,
            time_of_max_displacement_s: 0.004,
            slow_load_displacement_mm: 1,
            amplification: 1.9,
            first_frequency_hz: 125,
          },
          history: { time_s: [0, 0.002, 0.004], max_displacement_mm: [0, 1, 1.9] },
        }),
      ),
    );
    expect(screen.getByText("after 4 ms")).toBeInTheDocument();
    expect(stat("Counts as much as (times the slow load)")).toHaveTextContent("1.9");
    expect(screen.getByText("slowest natural frequency 125 Hz")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /over time/ })).toHaveTextContent("same load, slowly");
  });

  it("draws nothing to look at when not even the first step was solved", () => {
    show(envelope(YIELDED, document({ meaning: "Not even the first step was solved.", states: [] }), { error_code: "NONCONVERGED" }));
    expect(screen.getByText("Not even the first step was solved.")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    expect(screen.queryByTestId("viewer-3d")).not.toBeInTheDocument();
  });

  it("stays away from dry runs, refusals and the test pieces' own results", () => {
    for (const env of [
      envelope(YIELDED, document(), { dry_run: true }),
      envelope(YIELDED, document(), { ok: false }),
      envelope("fem.solve_3d_solid", document()),
      envelope(PRESSURE, document({ schema: "formamech.follower-pressure-3d-v1" })),
    ]) {
      const { container, unmount } = show(env);
      expect(container).toBeEmptyDOMElement();
      unmount();
    }
  });
});
