import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { PartCheckDoc, PeakStressDoc, PreviewMesh, Project, SharpCornerDoc } from "../api/types";
import { BriefEditor } from "../components/BriefEditor";
import { BriefNotice } from "../components/BriefNotice";
import { PartCheckResult, verdictTone } from "../components/PartCheckResult";
import { PartCheckSection } from "../components/PartCheckSection";

// WebGL is not available here, so the picture is replaced by buttons that pick a face the same way a click does.
vi.mock("../components/FacePicker", () => ({
  default: ({ mesh, onPick, roles }: { mesh: PreviewMesh; onPick: (t: string | null) => void; roles: Record<string, string> }) => (
    <div data-testid="face-picker">
      {mesh.face_groups.map((g) => (
        <button key={g.face_tag} type="button" onClick={() => onPick(g.face_tag)}>
          pick {g.face_tag} ({roles[g.face_tag] ?? "free"})
        </button>
      ))}
    </div>
  ),
}));
vi.mock("../components/Viewer3D", () => ({ default: () => <div data-testid="viewer-3d" /> }));

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const PREVIEW: PreviewMesh = {
  nodes_mm: [],
  triangles: [],
  geometry_id: "geo-1",
  face_groups: [
    { face_tag: "face-0001", area_mm2: 64, triangle_indices: [], centroid_mm: [0, 4, 4], normal_mm: [-1, 0, 0], kind: "planar" },
    { face_tag: "face-0002", area_mm2: 64, triangle_indices: [], centroid_mm: [20, 4, 4], normal_mm: [1, 0, 0], kind: "planar" },
  ],
  bbox_classification: { x_min: ["face-0001"], x_max: ["face-0002"] },
  node_count: 0,
  cell_count: 0,
};

const STEEL = { name: "Structural steel S355", youngs_modulus_mpa: 210000, poisson_ratio: 0.3, density_g_per_cm3: 7.85, allowable_von_mises_mpa: 355 };
const ALU = { name: "Aluminium 6061-T6", youngs_modulus_mpa: 68900, poisson_ratio: 0.33, density_g_per_cm3: 2.7, allowable_von_mises_mpa: 276 };

const PEAK = (patch: Partial<PeakStressDoc>): PeakStressDoc => ({
  status: "HOLDS",
  stopped: null,
  change: 0.015,
  may_still_rise_by: 0.015,
  meshed_from: "cad_file",
  on_meshes: [
    { nodes: 900, element_size_mm: 2.57, stress_mpa: 31.3, xyz_mm: [5, 0, 30] },
    { nodes: 1400, element_size_mm: 1.1, stress_mpa: 33.6, xyz_mm: [5, 0, 30] },
    { nodes: 2900, element_size_mm: 0.51, stress_mpa: 34.1, xyz_mm: [5, 0, 30] },
  ],
  set_aside: [],
  ...patch,
});

const CAP = {
  name: "cad.set_design_brief_3d",
  domain: "CAD",
  summary: "",
  cost_class: "ZERO_SOLVE",
  default_fem_solves: 0,
  tags: [],
  page: "geometry",
  description: "",
  epistemic_scope: "",
  idempotent: true,
  version: "1",
  input_schema: {
    type: "object",
    properties: {
      material: { type: "object", properties: { preset: { type: "string", "x-presets": { "aluminium-6061-t6": ALU, "steel-s355": STEEL } } } },
      load_cycles: { type: "object", "x-presets-with-curve": ["aluminium-6061-t6", "steel-s355"] },
    },
  },
};

const project = (patch: Partial<Project> = {}): Project => ({
  name: "p",
  root: "/p",
  created_at: null,
  geometry: [],
  previews: [{ path: "study_3d/geometry_3d/preview_3d.json", mtime: 1 }],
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
  ...patch,
});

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

describe("BriefEditor", () => {
  const server = (opts: { saved?: unknown; invoke?: (body: unknown) => Response } = {}) =>
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("/capabilities/cad.set_design_brief_3d/invoke")) {
        return (opts.invoke ?? (() => json(envelope({ clamped_faces: ["face-0001"], loaded_faces: ["face-0002"] }))))(JSON.parse(String(init?.body)));
      }
      if (url.includes("/capabilities/cad.set_design_brief_3d")) return json(CAP);
      if (url.includes("design_brief_3d.json")) {
        return opts.saved ? json(opts.saved) : json({ detail: { error: "not_found", message: "x" } }, 404);
      }
      if (url.includes("preview_3d.json")) return json(PREVIEW);
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });

  it("turns picked faces and numbers into the brief arguments", async () => {
    const fetchMock = server();
    vi.stubGlobal("fetch", fetchMock);
    wrap(<BriefEditor project={project()} />);
    await screen.findByText("No face selected.");

    await userEvent.click(await screen.findByRole("button", { name: /pick face-0001/ }));
    expect(screen.getByText(/Selected/)).toHaveTextContent("face-0001");
    await userEvent.click(screen.getByRole("button", { name: "Clamp it" }));
    expect(screen.getByRole("button", { name: /pick face-0001 \(clamped\)/ })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /pick face-0002/ }));
    await userEvent.click(screen.getByRole("button", { name: "Load it" }));
    const z = screen.getByLabelText("Force z (N)");
    await userEvent.clear(z);
    await userEvent.type(z, "-500");

    await userEvent.selectOptions(screen.getByLabelText("Material"), "steel-s355");
    expect(screen.getByLabelText("Allowable von Mises stress (MPa)")).toHaveValue(355);
    await userEvent.click(screen.getByRole("button", { name: "Save brief" }));

    expect(await screen.findByText(/Saved: 1 clamped, 1 loaded/)).toBeInTheDocument();
    const call = (fetchMock.mock.calls as unknown as [string, RequestInit][]).find(([u]) => u.includes("cad.set_design_brief_3d/invoke"));
    expect(JSON.parse(String(call?.[1].body))).toEqual({
      arguments: {
        workspace_dir: "study_3d",
        faces: [
          { face_tag: "face-0001", role: "clamped" },
          { face_tag: "face-0002", role: "loaded", force_n: [0, 0, -500] },
        ],
        material: { preset: "steel-s355", allowable_von_mises_mpa: 355 },
        safety_factor_target: 1.5,
      },
      dry_run: false,
    });
    expect(screen.getByRole("link", { name: "Check the part against it" })).toHaveAttribute("href", "/p/certify");
  });

  it("says what is missing instead of sending an incomplete brief", async () => {
    const fetchMock = server();
    vi.stubGlobal("fetch", fetchMock);
    wrap(<BriefEditor project={project()} />);
    await screen.findByText("No face selected.");
    await userEvent.click(await screen.findByRole("button", { name: "Save brief" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Clamp or support at least one face");
    expect((fetchMock.mock.calls as unknown as [string][]).some(([u]) => u.includes("/invoke"))).toBe(false);
  });

  it("shows the refusal of the server with its reason", async () => {
    vi.stubGlobal(
      "fetch",
      server({ invoke: () => json(envelope(null, false, { error_message: "face 'face-0009' is not a face of this part", recovery_hint: "Call cad.list_faces_3d." })) }),
    );
    wrap(<BriefEditor project={project()} />);
    await screen.findByText("No face selected.");
    await userEvent.selectOptions(await screen.findByLabelText("Role of face-0001"), "clamped");
    await userEvent.selectOptions(screen.getByLabelText("Role of face-0002"), "loaded");
    await userEvent.type(screen.getByLabelText("Force x (N)"), "100");
    await userEvent.click(screen.getByRole("button", { name: "Save brief" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("not a face of this part");
  });

  const briefRow = (status: "present" | "stale") => ({
    path: "study_3d/design_brief_3d.json",
    workspace: "study_3d",
    status,
    face_count: 2,
    material: "Structural steel S355",
    safety_factor_target: 2.5,
    mtime: 5,
  });

  it("opens a saved brief with its faces, material and safety factor", async () => {
    vi.stubGlobal(
      "fetch",
      server({
        saved: {
          schema: "formamech.design-brief-3d-v1",
          geometry_id: "geo-1",
          faces: [
            { face_tag: "face-0001", role: "clamped", force_n: null, pressure_mpa: null },
            { face_tag: "face-0002", role: "loaded", force_n: null, pressure_mpa: 4 },
          ],
          material: STEEL,
          safety_factor_target: 2.5,
          brief_sha256: "ab",
        },
      }),
    );
    wrap(<BriefEditor project={project({ briefs: [briefRow("present")] })} />);
    expect(await screen.findByText("brief saved")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByLabelText("Role of face-0002")).toHaveValue("loaded"));
    expect(screen.getByLabelText("Pressure on face-0002 (MPa)")).toHaveValue(4);
    expect(screen.getByLabelText("Material")).toHaveValue("steel-s355");
    expect(screen.getByLabelText("Safety factor to reach")).toHaveValue(2.5);
  });

  it("keeps how often the load comes, and asks for the curve of a material that has none", async () => {
    const fetchMock = server({
      saved: {
        schema: "s",
        geometry_id: "geo-1",
        faces: [
          { face_tag: "face-0001", role: "clamped", force_n: null, pressure_mpa: null },
          { face_tag: "face-0002", role: "loaded", force_n: null, pressure_mpa: 4 },
        ],
        material: STEEL,
        safety_factor_target: 2,
        load_cycles: { planned_cycles: 2e6, load_ratio: -1, bearable_mpa: 188.4, sn_curve: { ultimate_tensile_mpa: 470, source: "estimate" }, given: {} },
        brief_sha256: "ab",
      },
    });
    vi.stubGlobal("fetch", fetchMock);
    wrap(<BriefEditor project={project({ briefs: [briefRow("present")] })} />);
    await waitFor(() => expect(screen.getByLabelText("Load cycles it has to take")).toHaveValue(2e6));
    expect(screen.getByText(/takes 188.4 MPa for 2 million load cycles/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Save brief" }));
    await screen.findByText(/Saved: 1 clamped/);
    const call = (fetchMock.mock.calls as unknown as [string, RequestInit][]).find(([u]) => u.includes("cad.set_design_brief_3d/invoke"));
    expect(JSON.parse(String(call?.[1].body)).arguments.load_cycles).toEqual({ planned_cycles: 2e6, load_ratio: -1 });

    // The curve of steel says nothing about another material.
    await userEvent.selectOptions(screen.getByLabelText("Material"), "custom");
    expect(screen.getByLabelText("S-N curve of the material")).toHaveValue("tensile");
    expect(screen.queryByText(/takes 188.4 MPa/)).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Save brief" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("needs the tensile strength");
  });

  it("does not reuse a brief written for another geometry", async () => {
    vi.stubGlobal(
      "fetch",
      server({ saved: { schema: "s", geometry_id: "older", faces: [{ face_tag: "face-0001", role: "clamped", force_n: null, pressure_mpa: null }], material: STEEL, safety_factor_target: 2, brief_sha256: "ab" } }),
    );
    wrap(<BriefEditor project={project({ briefs: [briefRow("stale")] })} />);
    expect(await screen.findByText("saved for an earlier geometry")).toBeInTheDocument();
    expect(await screen.findByLabelText("Role of face-0001")).toHaveValue("free");
  });

  it("asks for a part first when the project has none", () => {
    wrap(<BriefEditor project={project({ previews: [] })} />);
    expect(screen.getByText("No part to describe yet")).toBeInTheDocument();
  });
});

const DOC = (patch: Partial<PartCheckDoc> = {}): PartCheckDoc => ({
  schema: "formamech.part-check-3d-v1",
  verdict: "PASS",
  reasons: ["nominal safety factor 3.21 meets the target 1.50", "both held-out loads keep the margin"],
  warnings: ["The peak stress sits on the clamped face 'face-0001'."],
  requirement: { allowable_von_mises_mpa: 355, safety_factor_target: 1.5, overload_factor: 1.1, direction_shift_deg: 10, held_out_margin: 0.95, near_miss_floor: 0.85 },
  material: { youngs_modulus_mpa: 210000, poisson_ratio: 0.3, model: "yeoh", stress_basis: "conservative" },
  part: { n_cells: 513, cell_type: "tet10", dof_count: 3084, volume_mm3: 1280, mass_g: 10.05, clamped_faces: ["face-0001"], loaded_faces: ["face-0002"] },
  tier0: {
    mesh_health: { passed: true, reason: "ok" },
    converged: { ok: true, reason: "converged" },
    clamp_compliance: { ok: false, reason: "a clamped face moved" },
  },
  tier1_25: { passed_tolerance: true, bound: { relative_half_width: 0.1656, reason: "CERTIFIED" } },
  scenarios: [
    { name: "nominal", load_factor: 1, shift_deg: 0, converged: true, reason: "converged", peak_von_mises_mpa: 96, stress_for_sf_mpa: 110.5, safety_factor: 3.21, min_det_f: 1, max_displacement_mm: 0.02 },
    { name: "overload", load_factor: 1.1, shift_deg: 0, converged: true, reason: "converged", peak_von_mises_mpa: 106, stress_for_sf_mpa: 121.6, safety_factor: 2.92, min_det_f: 1, max_displacement_mm: 0.02 },
    { name: "direction_shift", load_factor: 1, shift_deg: 10, converged: true, reason: "converged", peak_von_mises_mpa: 96, stress_for_sf_mpa: 110.4, safety_factor: 3.22, min_det_f: 1, max_displacement_mm: 0.02 },
  ],
  hotspot: { face_tag: "face-0001", on_clamped_face: true, on_loaded_face: false },
  sensitivities: null,
  claim: { verification_tier: "HYPERCIRCLE_CERTIFIED", experimental_validation_tier: "UNVALIDATED", scope: "Numerical agreement with the discrete FEM model. Not an experimental validation." },
  fem_solves_executed: 3,
  receipt_sha256: "ab".repeat(32),
  passport_sha256: "cd".repeat(32),
  ...patch,
});

describe("PartCheckResult", () => {
  it("leads with the verdict, the reasons and the safety factor of every load", () => {
    wrap(<PartCheckResult doc={DOC()} />);
    expect(screen.getByText("passes")).toBeInTheDocument();
    expect(screen.getByText("hypercircle certified")).toBeInTheDocument();
    expect(screen.getByLabelText("Why")).toHaveTextContent("meets the target 1.50");
    expect(screen.getByText("Your load")).toBeInTheDocument();
    expect(screen.getByText("Load +10%")).toBeInTheDocument();
    expect(screen.getByText("Load direction turned 10°")).toBeInTheDocument();
    expect(screen.getByText(/SF 2.92/)).toBeInTheDocument();
    expect(screen.getByText("3 exact solves")).toBeInTheDocument();
  });

  it("counts load cycles when the load comes again, and leads on to the breaking part", () => {
    const load_cycles = { planned_cycles: 2e6, load_ratio: 0, bearable_mpa: 268.4, sn_curve: { ultimate_tensile_mpa: 470, source: "estimate" }, given: {} };
    const doc = DOC();
    const { container, unmount } = wrap(<PartCheckResult doc={doc} />);
    expect(container).not.toHaveTextContent("load cycles");
    unmount();
    wrap(
      <PartCheckResult
        doc={{
          ...doc,
          requirement: { ...doc.requirement, limit_mpa: 268.4, load_cycles },
          scenarios: doc.scenarios.map((s) => ({ ...s, cycles_until_crack: 4.1e6, never_cracks: false })),
        }}
      />,
    );
    expect(screen.getByText("4.1 million")).toBeInTheDocument();
    expect(screen.getByText("2 million planned")).toBeInTheDocument();
    expect(screen.getByText("allowable 268.4 for 2 million load cycles")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Follow the crack until the part breaks" })).toHaveAttribute(
      "href",
      "/p/analysis?physics=multiphysics.solve_fatigue_life_3d",
    );
  });

  it("calls the life of a hole that a pin rubs a lower bound", () => {
    const doc = DOC();
    const pin_hole = { face_tag: "face-0007", cycles_lower_bound: 6700, sets_the_count: true, load_factor_for_planned: 0.45 };
    wrap(<PartCheckResult doc={{ ...doc, scenarios: doc.scenarios.map((s) => ({ ...s, cycles_until_crack: 6700, pin_hole })) }} />);
    expect(screen.getByText("Load cycles, at least")).toBeInTheDocument();
    expect(screen.getByText(/came out 8 to 14 times short/)).toHaveTextContent("face-0007");
    expect(screen.queryByRole("link", { name: "Follow the crack until the part breaks" })).not.toBeInTheDocument();
  });

  it("offers to change a part that is too weak, or far stronger than asked for", () => {
    const at = (nominal: number, overload: number) =>
      DOC().scenarios.map((x) => ({ ...x, safety_factor: x.name === "overload" ? overload : nominal }));
    const { unmount } = wrap(<PartCheckResult doc={DOC({ workspace_dir: "study_3d" })} />);
    expect(screen.getByLabelText("Change the part")).toHaveTextContent("It is 105% stronger than your brief asks for");
    expect(screen.getByRole("link", { name: "Lighten a part" })).toHaveAttribute("href", "/p/design?goal=design.lighten_part_3d&part=study_3d");
    unmount();
    const weak = wrap(<PartCheckResult doc={DOC({ workspace_dir: "study_3d", verdict: "NEAR_MISS", scenarios: at(1.35, 1.14) })} />);
    expect(screen.getByLabelText("Change the part")).toHaveTextContent("It carries 80% of what your brief asks for");
    expect(screen.queryByRole("link", { name: "Lighten a part" })).toBeNull();
    expect(screen.getByRole("link", { name: "Reshape a part" })).toHaveAttribute("href", "/p/design?goal=design.reshape_part_3d&part=study_3d");
    weak.unmount();
    wrap(<PartCheckResult doc={DOC({ workspace_dir: "study_3d", scenarios: at(1.6, 1.5) })} />);
    expect(screen.queryByLabelText("Change the part")).toBeNull();
  });

  it("states the scope and never shows a validated status", () => {
    wrap(<PartCheckResult doc={DOC()} />);
    expect(screen.getByText(/Not an experimental validation/)).toBeInTheDocument();
    expect(screen.queryByText(/^(experimentally )?validated$/i)).toBeNull();
  });

  it("lists the Tier 0 checks and marks the one that failed", () => {
    wrap(<PartCheckResult doc={DOC({ verdict: "REFUSED", reasons: ["a clamped face moved: the support is not exact"] })} />);
    const list = screen.getByLabelText("Tier 0 checks");
    expect(within(list).getByText("Mesh is healthy")).toBeInTheDocument();
    expect(within(list).getByText("Clamped faces did not move").closest("li")).toHaveTextContent("failed");
    expect(screen.getByText("refused")).toBeInTheDocument();
  });

  it("ranks the faces to change when the part does not pass", () => {
    wrap(
      <PartCheckResult
        doc={DOC({
          verdict: "FAIL",
          sensitivities: {
            candidate_faces: ["face-0005"],
            note: "",
            face_sensitivities: [
              { face_tag: "face-0005", area_mm2: 160, d_peak_vm_mpa_per_mm: -18.6, d_mass_g_per_mm: 1.16, recommended_action: "Offset face 'face-0005' OUTWARD", priority_rank: 1 },
            ],
          },
        })}
      />,
    );
    const table = screen.getByRole("table", { name: "Face sensitivities" });
    expect(within(table).getByText("face-0005")).toBeInTheDocument();
    expect(within(table).getByText(/OUTWARD/)).toBeInTheDocument();
  });

  it("says when the sensitivities were skipped", () => {
    wrap(<PartCheckResult doc={DOC({ verdict: "NEAR_MISS", sensitivities: { skipped: "solve budget: out of solves" } })} />);
    expect(screen.getByText(/skipped: solve budget/)).toBeInTheDocument();
  });

  it("is certified only when the Tier 1.25 certificate held", () => {
    expect(verdictTone("PASS", "HYPERCIRCLE_CERTIFIED")).toBe("certified");
    expect(verdictTone("PASS", "DISCRETE_FEM_VERIFIED")).toBe("ok");
    expect(verdictTone("NEAR_MISS", "HYPERCIRCLE_CERTIFIED")).toBe("fallback");
    expect(verdictTone("FAIL", "HYPERCIRCLE_CERTIFIED")).toBe("refused");
    expect(verdictTone("REFUSED", "x")).toBe("refused");
    expect(verdictTone("UNPROVEN", "HYPERCIRCLE_CERTIFIED")).toBe("unverified");
  });

  it("shows how the peak stress settled on finer meshes", () => {
    wrap(<PartCheckResult doc={DOC({ peak_stress: PEAK({}) })} />);
    expect(screen.getByText("holds")).toBeInTheDocument();
    expect(screen.getByText(/changed the peak by 1.5%, so it may still rise by 1.5%/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Your mesh, 2.57 mm: 31.3 MPa/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Finer mesh 2, 0.51 mm: 34.1 MPa/ })).toBeInTheDocument();
    expect(screen.getByText(/made from your CAD file/)).toBeInTheDocument();
  });

  const corner = (faces: string[], radius_mm: number): SharpCornerDoc => ({ faces, angle_deg: 270, xyz_mm: [6, 3, 6], element_size_mm: 0.6, stress_mpa: { nominal: 292 }, radius_mm });
  const assuming = (corner_radius_mm: number) => ({ ...DOC({}).requirement, corner_radius_mm });

  it("says which radius a sharp inner corner needs", () => {
    wrap(
      <PartCheckResult
        doc={DOC({
          verdict: "UNPROVEN",
          requirement: assuming(0.05),
          peak_stress: PEAK({}),
          sharp_corners: [corner(["face-0008", "face-0009"], 0.9), corner(["face-0001", "face-0002"], 0.004)],
        })}
      />,
    );
    expect(screen.getByText("unproven")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Inner corners without a radius" });
    expect(within(table).getByText("face-0008 and face-0009")).toBeInTheDocument();
    expect(within(table).getByText("about 0.9 mm")).toBeInTheDocument();
    expect(within(table).getByText("too sharp")).toBeInTheDocument();
    expect(within(table).queryByText("face-0001 and face-0002")).not.toBeInTheDocument();
    expect(screen.getByText(/Draw the radius of the real part/)).toBeInTheDocument();
  });

  it("shows only the worst corner when every one has enough", () => {
    wrap(
      <PartCheckResult
        doc={DOC({ requirement: assuming(1), sharp_corners: [corner(["face-0008", "face-0009"], 0.9), corner(["face-0001", "face-0002"], 0.004)] })}
      />,
    );
    expect(screen.getByText("enough")).toBeInTheDocument();
    expect(screen.getByText("The other one needs less.")).toBeInTheDocument();
  });

  it("says why the study ended when the peak still changes", () => {
    wrap(<PartCheckResult doc={DOC({ peak_stress: PEAK({ status: "STILL_CHANGES", stopped: "the time of the call was over", may_still_rise_by: 0.08 }) })} />);
    expect(screen.getByText(/ended there: the time of the call was over. By the last change, it may still rise by 8%/)).toBeInTheDocument();
  });

  it("shows no study for a check that kept to its mesh, or an older report", () => {
    const { unmount } = wrap(<PartCheckResult doc={DOC({})} />);
    expect(screen.queryByText("Peak stress on finer meshes")).not.toBeInTheDocument();
    unmount();
    wrap(<PartCheckResult doc={DOC({ peak_stress: PEAK({ status: "NOT_CHECKED", on_meshes: [] }) })} />);
    expect(screen.queryByText("Peak stress on finer meshes")).not.toBeInTheDocument();
  });

  it("calls an unbalanced energy interval an estimate, not a bound", () => {
    wrap(
      <PartCheckResult
        doc={DOC({
          tier1_25: {
            passed_tolerance: false,
            bound: { relative_half_width: 0.016, reason: "SPECIFICATION_CHECK_FAILED: neumann_violation=4e-01 > tol=1e-06" },
            static_admissibility: { admissible: false, relative_neumann_violation: 0.4, relative_equilibrium_violation: 1.1 },
          },
          claim: { verification_tier: "DISCRETE_FEM_VERIFIED", experimental_validation_tier: "UNVALIDATED", scope: "Not an experimental validation." },
        })}
      />,
    );
    const row = screen.getByText("Energy interval, not a bound").closest("li");
    expect(row).toHaveTextContent("estimate");
    expect(row).toHaveTextContent("not in equilibrium");
    expect(row).not.toHaveTextContent("certified");
    expect(screen.queryByText("not reached")).toBeNull();
  });

  it("says a passed energy bound rests on a balanced stress", () => {
    wrap(
      <PartCheckResult
        doc={DOC({
          tier1_25: {
            passed_tolerance: true,
            bound: { relative_half_width: 0.004, reason: "CERTIFIED" },
            static_admissibility: { admissible: true, relative_neumann_violation: 1e-14, relative_equilibrium_violation: 1e-14 },
            dual_stress: { method: "equilibrated", note: null },
          },
        })}
      />,
    );
    const row = screen.getByText("Prager–Synge bound on the energy").closest("li");
    expect(row).toHaveTextContent("certified");
    expect(row).toHaveTextContent("exact balance with the loads");
  });

  it("gives the reason when no balanced stress could be built", () => {
    wrap(
      <PartCheckResult
        doc={DOC({
          tier1_25: {
            passed_tolerance: false,
            bound: { relative_half_width: 0.02, reason: "SPECIFICATION_CHECK_FAILED: neumann_violation=3e-01 > tol=1e-06" },
            static_admissibility: { admissible: false, relative_neumann_violation: 0.3, relative_equilibrium_violation: 0.9 },
            dual_stress: { method: "recovered", note: "the TET10 mesh has curved cells" },
          },
          claim: { verification_tier: "DISCRETE_FEM_VERIFIED", experimental_validation_tier: "UNVALIDATED", scope: "Not an experimental validation." },
        })}
      />,
    );
    const row = screen.getByText("Energy interval, not a bound").closest("li");
    expect(row).toHaveTextContent("could not be built: the TET10 mesh has curved cells.");
    expect(row).not.toHaveTextContent("certified");
  });

  it("links a saved report to what it was made from", () => {
    wrap(<PartCheckResult doc={DOC({ report_path: "study_3d/certification_3d/part_check.json" })} />);
    expect(screen.getByRole("link", { name: "See what it was made from" })).toHaveAttribute(
      "href",
      "/p/certify?ledger=graph&trace=study_3d%2Fcertification_3d%2Fpart_check.json#audit-trail",
    );
  });

  it("verifies the passport through the existing capability", async () => {
    const fetchMock = vi.fn(async () => json(envelope({ verified: true, errors: [] })));
    vi.stubGlobal("fetch", fetchMock);
    wrap(<PartCheckResult doc={DOC({ passport_path: "study_3d/certification_3d/credibility_passport.json" })} />);
    await userEvent.click(screen.getByRole("button", { name: "Verify passport" }));
    expect(await screen.findByText("passport verified")).toBeInTheDocument();
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    const call = calls.find(([url]) => url.includes("governance.verify_credibility_passport/invoke"));
    expect(JSON.parse(String(call?.[1].body)).arguments).toEqual({ target_path: "study_3d/certification_3d/credibility_passport.json" });
  });
});

describe("PartCheckSection and BriefNotice", () => {
  const withProject = (p: Project) =>
    vi.fn(async (url: string) => {
      if (url.endsWith("/project")) return json(p);
      if (url.includes("/capabilities/certify.check_part_3d")) return json({ ...CAP, name: "certify.check_part_3d", input_schema: { type: "object", properties: {} } });
      throw new Error(`unexpected ${url}`);
    });

  it("sends the person to Geometry when there is no brief", async () => {
    vi.stubGlobal("fetch", withProject(project()));
    wrap(<PartCheckSection />);
    expect(await screen.findByText("State the supports and loads first")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Geometry" })).toHaveAttribute("href", "/p/geometry");
  });

  it("does not offer a check against a brief of an earlier geometry", async () => {
    vi.stubGlobal(
      "fetch",
      withProject(project({ briefs: [{ path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "stale", face_count: 2, material: "x", safety_factor_target: 1.5, mtime: 1 }] })),
    );
    wrap(<PartCheckSection />);
    expect(await screen.findByText("The brief belongs to an earlier geometry")).toBeInTheDocument();
  });

  it("offers the check for the workspace of a current brief and lists earlier checks", async () => {
    vi.stubGlobal(
      "fetch",
      withProject(
        project({
          briefs: [{ path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "present", face_count: 2, material: "Structural steel S355", safety_factor_target: 1.5, mtime: 2 }],
          part_checks: [{ path: "study_3d/certification_3d/part_check.json", workspace: "study_3d", verdict: "NEAR_MISS", receipt_sha256: "ab", mtime: 3 }],
        }),
      ),
    );
    wrap(<PartCheckSection />);
    expect(await screen.findByText("Does the part meet its brief?")).toBeInTheDocument();
    expect(await screen.findAllByRole("button", { name: "Check the part" })).not.toHaveLength(0);
    expect(screen.getByRole("button", { name: "study_3d · near miss" })).toBeInTheDocument();
  });

  it("starts the check as a job for the chosen part, with the held-out solves unless switched off", async () => {
    const row = { path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "present" as const, face_count: 2, material: "Structural steel S355", safety_factor_target: 1.5, mtime: 2 };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/project")) return json(project({ briefs: [row] }));
      if (url.endsWith("/jobs") && init?.method === "POST") return json({ id: "j1", capability: "certify.check_part_3d", state: "PENDING" });
      if (url.includes("/jobs/j1")) return json({ id: "j1", capability: "certify.check_part_3d", state: "RUNNING", dry_run: false, created_at: "", started_at: null, finished_at: null, exit_code: null, error: null, ok: null });
      if (url.includes("/jobs")) return json([]);
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    wrap(<PartCheckSection />);
    await userEvent.click((await screen.findAllByRole("button", { name: "Check the part" }))[0] as HTMLElement);
    await userEvent.click(screen.getByLabelText(/Also try the load turned up/));
    await userEvent.click(screen.getAllByRole("button", { name: "Check the part" })[0] as HTMLElement);
    await waitFor(() => {
      const posts = (fetchMock.mock.calls as unknown as [string, RequestInit][]).filter(([u, i]) => u.endsWith("/jobs") && i?.method === "POST");
      expect(posts.map(([, i]) => JSON.parse(String(i.body)).arguments)).toEqual([
        { workspace_dir: "study_3d", held_out: true },
        { workspace_dir: "study_3d", held_out: false },
      ]);
    });
  });

  it("rounds the corner of an earlier check and checks the changed part again", async () => {
    const brief = { path: "b/design_brief_3d.json", workspace: "b", status: "present" as const, face_count: 2, material: "x", safety_factor_target: 1.5, mtime: 2 };
    const row = { path: "b/certification_3d/part_check.json", workspace: "b", verdict: "UNPROVEN" as const, receipt_sha256: "ab", mtime: 3 };
    const sharp = { faces: ["face-0008", "face-0009"], angle_deg: 270, xyz_mm: [6, 3, 6], element_size_mm: 0.6, stress_mpa: { nominal: 292 }, radius_mm: 0.9 };
    const started: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (url.endsWith("/project")) return json(project({ briefs: [{ ...brief, path: "a/design_brief_3d.json", workspace: "a" }, brief], part_checks: [row] }));
        if (url.includes("design.round_corners_3d/invoke")) {
          return json(envelope({ step_file: "b/geometry_3d/x-rounded.step", corners: [{ faces: sharp.faces, radius_mm: 1 }], brief: { status: "carried", faces: {} } }));
        }
        if (url.endsWith("/jobs") && init?.method === "POST") {
          started.push(JSON.parse(String(init.body)).arguments);
          return json({ id: "j1", capability: "certify.check_part_3d", state: "PENDING" });
        }
        if (url.includes("/jobs/j1")) return json({ id: "j1", capability: "certify.check_part_3d", state: "RUNNING", dry_run: false, created_at: "", started_at: null, finished_at: null, exit_code: null, error: null, ok: null });
        if (url.includes("/jobs")) return json([]);
        if (url.includes("part_check.json")) return json(DOC({ verdict: "UNPROVEN", requirement: { ...DOC({}).requirement, corner_radius_mm: 0.05 }, sharp_corners: [sharp] as SharpCornerDoc[] }));
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<PartCheckSection />);
    await userEvent.click(await screen.findByRole("button", { name: "b · unproven" }));
    await userEvent.click(await screen.findByRole("button", { name: "Round it in the CAD file" }));
    await userEvent.click(await screen.findByRole("button", { name: "Check it again" }));
    await waitFor(() => expect(started).toEqual([{ workspace_dir: "b", held_out: true }]));
    expect(screen.queryByText("Inner corners without a radius")).not.toBeInTheDocument();
  });

  it("asks for the brief to be saved again when the faces were changed elsewhere", async () => {
    const drifted = { path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "drifted" as const, face_count: 2, material: "x", safety_factor_target: 1.5, mtime: 2 };
    vi.stubGlobal("fetch", withProject(project({ briefs: [drifted] })));
    const first = wrap(<PartCheckSection />);
    expect(await screen.findByText("The supports or loads changed after the brief was saved")).toBeInTheDocument();
    first.unmount();
    vi.stubGlobal("fetch", withProject(project({ briefs: [drifted] })));
    wrap(<BriefNotice />);
    expect(await screen.findByText("brief out of date")).toBeInTheDocument();
  });

  it("tells an analysis which supports and loads it solves", async () => {
    vi.stubGlobal("fetch", withProject(project()));
    const first = wrap(<BriefNotice />);
    expect(await screen.findByText("default loads")).toBeInTheDocument();
    first.unmount();
    vi.stubGlobal(
      "fetch",
      withProject(project({ briefs: [{ path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "present", face_count: 2, material: "Structural steel S355", safety_factor_target: 1.5, mtime: 2 }] })),
    );
    wrap(<BriefNotice />);
    expect(await screen.findByText("design brief")).toBeInTheDocument();
    expect(screen.getByText(/solves your supports and loads/)).toBeInTheDocument();
  });
});
