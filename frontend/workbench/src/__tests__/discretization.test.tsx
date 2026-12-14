import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BundleDiscretization, meshRows } from "../components/BundleDiscretization";
import type { DiscretizationMesh, ParametricDiscretization } from "../api/types";

const HASH = "ab".repeat(32);

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const mesh = (size: number, error: number, drift: number | null, accepted = true): DiscretizationMesh => ({
  scale: size / 10,
  mesh_size_mm: size,
  node_count: 1000,
  fem: { converged: true, error: null },
  surrogate: { accepted, reason: accepted ? "accepted" : "OOD refused" },
  field_relative_l2: { surrogate_vs_same_mesh_fem: error, surrogate_vs_finest_fem: error, fem_vs_finest_fem: drift },
});

const STABLE: ParametricDiscretization = {
  schema: "formamech.parametric-3d-discretization-check-v1",
  bundle_hash: HASH,
  spec_mesh_size_mm: 10,
  verdict: "MESH_STABLE",
  passed: true,
  findings: [],
  summary: {
    design_count: 2,
    tested_mesh_sizes_mm: [7, 10, 15],
    worst_surrogate_error: 0.058,
    worst_surrogate_spread: 0.003,
    worst_reference_drift_at_spec_mesh: 0.007,
    designs_where_reference_noise_exceeds_surrogate_error: 0,
  },
  designs: [
    { instance_id: "d0", meshes: [mesh(15, 0.057, 0.014), mesh(10, 0.058, 0.004), mesh(7, 0.058, null)] },
    { instance_id: "d1", meshes: [mesh(15, 0.056, 0.0136), mesh(10, 0.056, 0.0068), mesh(7, 0.057, null)] },
  ],
  scope: "x",
};

const CAP = {
  name: "surrogate.check_discretization_3d",
  domain: "surrogate",
  summary: "Check",
  description: "",
  cost_class: "SOLVER_ORACLE",
  default_fem_solves: 6,
  tags: [],
  page: "surrogate",
  epistemic_scope: "",
  idempotent: false,
  version: "1",
  input_schema: { type: "object", properties: {} },
};

const SOLVERS = {
  selected: "formamech-fem-3d",
  default: "formamech-fem-3d",
  solvers: [
    {
      id: "formamech-fem-3d",
      label: "FormaMech finite-strain FEM",
      kind: "in-house",
      status: "ready",
      selectable: true,
      installed: true,
      version: null,
      executable_path: null,
      independent_of_training_solver: false,
      license: "MIT",
      summary: "",
      reason: null,
      how_to_enable: "",
    },
  ],
};

const CALCULIX = {
  id: "calculix-ccx",
  label: "CalculiX",
  kind: "external" as const,
  version: "2.21",
  independent_of_training_solver: true,
  warm_start: false,
};

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

const route = (report: unknown | null, jobs: { body?: unknown } = {}) =>
  vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/bundle/discretization_check.json")) {
      return report ? json(report) : json({ detail: "nf" }, 404);
    }
    if (url.endsWith("/capabilities/surrogate.check_discretization_3d")) return json(CAP);
    if (url.endsWith("/api/v1/reference-solvers")) return json(SOLVERS);
    if (url.endsWith("/api/v1/jobs") && init?.method === "POST") {
      jobs.body = JSON.parse(String(init.body));
      return json({ id: "job1", capability: CAP.name, state: "PENDING", dry_run: false });
    }
    if (url.endsWith("/api/v1/jobs")) return json([]);
    if (url.includes("/api/v1/jobs/job1")) {
      return json({ id: "job1", capability: CAP.name, state: "RUNNING", dry_run: false, result: null });
    }
    throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
  });

describe("meshRows", () => {
  it("takes the worst case over the designs, coarse to fine", () => {
    const rows = meshRows(STABLE);
    expect(rows.map((r) => r.size)).toEqual([15, 10, 7]);
    expect(rows[1]).toMatchObject({ error: 0.058, drift: 0.0068, refused: 0 });
    expect(rows[2]?.drift).toBeNull();
  });

  it("counts refusals per mesh size", () => {
    const refused: ParametricDiscretization = {
      ...STABLE,
      designs: [{ instance_id: "d0", meshes: [mesh(10, 0.9, 0.1, false), mesh(7, 0.9, null)] }],
    };
    expect(meshRows(refused).map((r) => r.refused)).toEqual([1, 0]);
  });
});

describe("BundleDiscretization", () => {
  it("shows the verdict, the figures by mesh size and the scope", async () => {
    vi.stubGlobal("fetch", route(STABLE));
    wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText("mesh stable")).toBeInTheDocument();
    expect(screen.getByText(/Same answer on every mesh tested/)).toBeInTheDocument();
    expect(screen.getByText(/at most 5\.8%/)).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Mesh sensitivity by mesh size" });
    expect(within(table).getByText("finest")).toBeInTheDocument();
    expect(within(table).getByText("1.4%")).toBeInTheDocument();
    expect(screen.getByText(/not experimental validation/i)).toBeInTheDocument();
  });

  it("names the solver that produced the reference solves, and says when a report predates that", async () => {
    vi.stubGlobal("fetch", route({ ...STABLE, reference_solver: CALCULIX }));
    const first = wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    const line = await screen.findByTestId("discretization-solver");
    expect(line).toHaveTextContent("Reference solves by CalculiX 2.21.");
    expect(line).toHaveTextContent("An independent program, not the solver that shaped the surrogate.");
    first.unmount();

    vi.stubGlobal("fetch", route(STABLE));
    wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByTestId("discretization-solver")).toHaveTextContent(/built-in FEM.*before the solver was recorded/);
  });

  it("says in the run form which solver the project compares with", async () => {
    vi.stubGlobal("fetch", route(null));
    wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    await userEvent.click(await screen.findByText("Check mesh sensitivity"));
    expect(await screen.findByTestId("reference-solver-note")).toHaveTextContent(
      "This project compares with FormaMech finite-strain FEM",
    );
  });

  it("says when the reference or the surrogate is the problem, with the findings", async () => {
    vi.stubGlobal(
      "fetch",
      route({
        ...STABLE,
        verdict: "MESH_SENSITIVE",
        passed: false,
        findings: ["d0 at 7 mm: surrogate refused (OOD refused: Mahalanobis distance 4.5)"],
      }),
    );
    wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText("mesh sensitive")).toBeInTheDocument();
    expect(screen.getByText(/d0 at 7 mm: surrogate refused/)).toBeInTheDocument();
  });

  it("does not lend a result to a bundle the report does not name", async () => {
    vi.stubGlobal("fetch", route({ ...STABLE, bundle_hash: "cd".repeat(32) }));
    wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText(/Not checked yet/)).toBeInTheDocument();
    expect(screen.queryByText("mesh stable")).not.toBeInTheDocument();
  });

  it("starts the check as a job with the chosen designs and mesh sizes", async () => {
    const jobs: { body?: unknown } = {};
    vi.stubGlobal("fetch", route(null, jobs));
    wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} />);
    await userEvent.click(await screen.findByText("Check mesh sensitivity"));
    const designs = screen.getByLabelText("Designs to remesh");
    await userEvent.clear(designs);
    await userEvent.type(designs, "3");
    await userEvent.selectOptions(screen.getByLabelText("Mesh sizes"), "wide");
    expect(screen.getByText(/spends 15 FEM solves/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Start mesh check" }));
    await waitFor(() =>
      expect(jobs.body).toEqual({
        capability: "surrogate.check_discretization_3d",
        arguments: { bundle_dir: "bundle", holdout_count: 3, mesh_scales: [0.5, 0.7, 1, 1.5, 2] },
        dry_run: false,
      }),
    );
  });

  it("read-only views show a result when there is one and stay silent otherwise", async () => {
    vi.stubGlobal("fetch", route(STABLE));
    const first = wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} allowRun={false} />);
    expect(await screen.findByText("mesh stable")).toBeInTheDocument();
    expect(screen.queryByText("Check mesh sensitivity")).not.toBeInTheDocument();
    first.unmount();

    vi.stubGlobal("fetch", route(null));
    const second = wrap(<BundleDiscretization dir="bundle" bundleHash={HASH} allowRun={false} />);
    await waitFor(() => expect(second.container).toBeEmptyDOMElement());
  });
});
