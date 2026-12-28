import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { Envelope, FieldSet, InnerSurface, PreviewMesh } from "../api/types";
import { LoadHistoryResult } from "../components/LoadHistoryResult";

vi.mock("../components/Viewer3D", () => ({
  default: ({ mesh, fieldSet, opensWith, crack }: { mesh: PreviewMesh; fieldSet: FieldSet; opensWith?: string; crack?: InnerSurface }) => (
    <div
      data-testid="viewer-3d"
      data-opens-with={opensWith}
      data-triangles={JSON.stringify(mesh.triangles)}
      data-crack={crack ? JSON.stringify(crack.triangles) : undefined}
    >
      {fieldSet.path}
    </div>
  ),
}));

const YIELDED = "multiphysics.solve_stateful_j2_3d";
const PRESSURE = "fem.solve_follower_pressure_3d";
const CYCLED = "fem.solve_visco_hysteresis_3d";
const PRESSED = "fem.solve_sdf_contact_3d";
const HIT = "multiphysics.solve_transient_dynamics_3d";
const WORN = "multiphysics.solve_fatigue_life_3d";
const BROKEN = "multiphysics.solve_phase_field_fracture_3d";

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

  it("says at which load a part breaks and how, and shows the crack inside it", async () => {
    const crack = "bracket/results_3d/close_ups/broken_crack.json";
    vi.mocked(api.artifactJson).mockImplementation((path) =>
      Promise.resolve({ nodes_mm: [], triangles: path === crack ? [[7, 8, 9]] : [[0, 1, 2]] } as never),
    );
    show(
      envelope(
        BROKEN,
        document({
          findings: {
            highest_load_known: true,
            highest_load_factor: 0.8,
            highest_load_n: 240,
            breaks_suddenly: true,
            crack_area_mm2: 31,
            energy_taken_n_mm: 58,
          },
          history: { load_displacement_mm: [0, 0.2, 0.3, 0.25], load_n: [0, 200, 240, 110] },
          states: [
            { id: "highest_load", label: "At its highest load", step: 2, fields_npz: "bracket/results_3d/highest.npz" },
            { id: "broken", label: "Broken", step: 3, fields_npz: "bracket/results_3d/broken.npz" },
          ],
          close_up: {
            mesh: "bracket/results_3d/close_ups/mesh.json",
            fields: { highest_load: "close_ups/highest.npz", broken: "close_ups/broken.npz" },
            cracks: { broken: crack },
          },
        }),
      ),
    );
    expect(stat("Breaks at (times your load)")).toHaveTextContent("0.8");
    expect(screen.getByText("240 N")).toBeInTheDocument();
    expect(stat("How it breaks")).toHaveTextContent("At once");
    expect(stat("Cracked area (mm²)")).toHaveTextContent("31");
    const chart = screen.getByRole("img", { name: /until the part breaks/ });
    expect(chart).toHaveTextContent("breaks");
    expect(chart).toHaveTextContent("your load");
    const viewer = await screen.findByTestId("viewer-3d");
    expect(viewer).toHaveAttribute("data-opens-with", "nodal_damage");
    // Nothing is broken at the highest load yet.
    expect(viewer).not.toHaveAttribute("data-crack");
    await userEvent.click(screen.getByRole("tab", { name: "Broken" }));
    await waitFor(() => expect(screen.getByTestId("viewer-3d")).toHaveAttribute("data-crack", "[[7,8,9]]"));
  });

  it("sets what the judge of designs expected beside what the solver found", () => {
    const judged = { load_factor: 0.76, low: 0.64, high: 0.9, within_band: true, started_mm_from_nearest_place: 1.8 };
    const broken = (over: Record<string, unknown>) =>
      envelope(BROKEN, document({ findings: { highest_load_known: true, highest_load_factor: 0.8, highest_load_n: 240, judged: { ...judged, ...over } } }));
    const { unmount } = show(broken({}));
    expect(stat("The judge of designs expected (times your load)")).toHaveTextContent("0.76");
    expect(screen.getByText("0.64 to 0.9; the solver confirms it; starts 1.8 mm from a place it named")).toBeInTheDocument();
    unmount();
    show(broken({ within_band: false }));
    expect(screen.getByText(/the solver disagrees/)).toBeInTheDocument();
  });

  it("says at which load and movement a cut in rubber tears on", () => {
    show(
      envelope(
        BROKEN,
        document({
          findings: {
            highest_load_known: true,
            highest_load_factor: 1.7,
            highest_load_n: 102,
            movement_at_highest_load_mm: 23.2,
            softer_at_highest_load: null,
            breaks_suddenly: true,
            crack_area_mm2: 12.5,
            energy_taken_n_mm: 62,
          },
          settings: { crack_model: "rubber" },
          history: { load_displacement_mm: [0, 10, 23.2, 20], load_n: [0, 60, 102, 91] },
        }),
      ),
    );
    expect(stat("The cut tears on at (times your load)")).toHaveTextContent("1.7");
    expect(stat("Movement at that load (mm)")).toHaveTextContent("23.2");
    expect(stat("How it tears")).toHaveTextContent("At once");
    expect(screen.getByRole("img", { name: /until the part breaks/ })).toHaveTextContent("tears on");
  });

  it("says how much metal that yields carries, and when it tears", async () => {
    const findings = {
      highest_load_known: true,
      highest_load_factor: 3.67,
      highest_load_n: 73_300,
      movement_at_highest_load_mm: 1.24,
      yield_load_factor: 1.25,
      tears: true,
      tear_starts_load_factor: 3.59,
      tear_starts_movement_mm: 1.76,
      breaks_suddenly: null,
      crack_area_mm2: 0.4,
    };
    const settings = { crack_model: "ductile", yield_stress_mpa: 355, yield_stress_source: "typical for Structural steel S355" };
    const history = { load_displacement_mm: [0, 0.6, 1.24, 1.76, 1.78], load_n: [0, 69_000, 73_300, 71_800, 71_700] };
    const { unmount } = show(envelope(BROKEN, document({ findings, settings, history })));
    expect(stat("Carries at most (times your load)")).toHaveTextContent("3.67");
    expect(stat("Begins to yield at (times your load)")).toHaveTextContent("1.25");
    expect(screen.getByText("yield stress 355 MPa, typical for Structural steel S355")).toBeInTheDocument();
    expect(stat("Movement at the highest load (mm)")).toHaveTextContent("1.24");
    expect(stat("Tears after a movement of (mm)")).toHaveTextContent("1.76");
    expect(screen.getByText("at 3.59 times your load")).toBeInTheDocument();
    expect(screen.queryByText("How it breaks")).not.toBeInTheDocument();
    const chart = screen.getByRole("img", { name: /until the part tears/ });
    expect(chart).toHaveTextContent("most");
    expect(chart).toHaveTextContent("tears");
    expect(await screen.findByTestId("viewer-3d")).toHaveAttribute("data-opens-with", "nodal_ductility_used");
    unmount();

    show(
      envelope(
        BROKEN,
        document({
          findings: { ...findings, highest_load_known: false, tears: false, tear_starts_load_factor: null, tear_starts_movement_mm: null },
          settings,
          history,
        }),
        { error_code: "LOAD_PATH_INCOMPLETE" },
      ),
    );
    expect(stat("Carries at least (times your load)")).toHaveTextContent("3.67");
    expect(stat("Tears after a movement of (mm)")).toHaveTextContent("Not torn so far");
    expect(screen.getByRole("img", { name: /until the part tears/ })).not.toHaveTextContent("most");
  });

  it("does not call a load the part still held the load at which it breaks", () => {
    show(
      envelope(
        BROKEN,
        document({
          findings: { highest_load_known: false, highest_load_factor: 0.1, highest_load_n: 30, breaks_suddenly: null, crack_area_mm2: 0 },
          history: { load_displacement_mm: [0, 0.1, 0.2], load_n: [0, 15, 30] },
        }),
        { error_code: "LOAD_PATH_INCOMPLETE" },
      ),
    );
    expect(stat("Holds at least (times your load)")).toHaveTextContent("0.1");
    expect(screen.queryByText("How it breaks")).not.toBeInTheDocument();
    expect(screen.queryByText("Cracked area (mm²)")).not.toBeInTheDocument();
    const chart = screen.getByRole("img", { name: /until the part breaks/ });
    expect(chart).not.toHaveTextContent("breaks");
    // Ten times above the curve: it would press the curve flat.
    expect(chart).not.toHaveTextContent("your load");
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

  it("counts the load cycles until a crack starts and until the part breaks", () => {
    const worn = (findings: Record<string, unknown>, settings: Record<string, unknown> = {}) =>
      envelope(
        WORN,
        document({
          findings: {
            never_breaks: false,
            cycles_to_break: null,
            cycles_until_through_wall: null,
            cycles_solved: null,
            cycles_until_crack: 3_287_773,
            stress_at_start_mpa: 271.7,
            crack_area_mm2: 22.1,
            crack_area_before_breaking_mm2: null,
            ...findings,
          },
          settings: { planned_cycles: null, ...settings },
          history: { peak_cycles: [0, 3_287_773, 4_099_067], peak_crack_area_mm2: [0, 0, 22.1] },
        }),
      );
    const { unmount } = show(
      worn({ cycles_to_break: 4_099_067, cycles_solved: 4_099_067, crack_area_before_breaking_mm2: 19.2, takes_planned_cycles: true }, { planned_cycles: 2_000_000 }),
    );
    expect(stat("Until a crack starts (load cycles)")).toHaveTextContent("3.3 million");
    expect(screen.getByText("271.7 MPa where it starts")).toBeInTheDocument();
    expect(stat("Until it breaks (load cycles)")).toHaveTextContent("4.1 million");
    expect(screen.getByText("enough for the 2 million planned")).toBeInTheDocument();
    expect(stat("Cracked area when it breaks (mm²)")).toHaveTextContent("19.2");
    expect(screen.getByRole("img", { name: /Growth of the crack/ })).toBeInTheDocument();
    unmount();

    const wall = show(worn({ cycles_until_through_wall: 18_640, cycles_solved: 18_640, takes_planned_cycles: false }, { planned_cycles: 50_000 }));
    expect(stat("Until the crack is through (load cycles)")).toHaveTextContent("19,000");
    expect(screen.getByText("not enough for the 50,000 planned")).toBeInTheDocument();
    wall.unmount();

    const stopped = show(worn({ cycles_solved: 3_500_000, takes_planned_cycles: null }, { planned_cycles: 1e10 }));
    expect(stat("Takes at least (load cycles)")).toHaveTextContent("3.5 million");
    expect(screen.getByText("planned: 10 billion, not decided")).toBeInTheDocument();
    stopped.unmount();

    show(worn({ never_breaks: true, cycles_until_crack: 0.2 }));
    expect(stat("Until a crack starts (load cycles)")).toHaveTextContent("Less than 1");
    expect(stat("Until it breaks (load cycles)")).toHaveTextContent("No limit found");
  });
});
