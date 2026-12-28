import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Envelope, Job, LedgerEntry } from "../api/types";
import { ConvergencePanel, retryLabel } from "../components/ConvergencePanel";
import { FractureResult } from "../components/FractureResult";
import { JobCard } from "../components/JobCard";
import { LedgerPanel } from "../components/LedgerPanel";
import { noSolution, parseConvergence, unsolvedLabel } from "../lib/convergence";
import JobDetail from "../pages/JobDetail";
import { JobBadge } from "../pages/Jobs";
import { ResultView } from "../pages/ResultView";

const report = (over: Record<string, unknown> = {}) => ({
  schema: "piginot.convergence-report-v1",
  solver: "follower_pressure_3d",
  status: "partial_load_path",
  converged: false,
  error_code: "LOAD_PATH_INCOMPLETE",
  stopped_by: "max_iterations",
  reason: "Newton did not converge at step 2 of 2",
  last_converged_load_factor: 0.5,
  total_iterations: 5,
  cutbacks: 0,
  irreversibility_violations: null,
  energy_balance_error_rel: null,
  increments: { first: 1, load_factor: [0.5, 1], converged: [true, false], iterations: [3, 2], final_residual: [0.1, null], cutbacks: [0, 0] },
  residual_history: [
    { increment: 1, load_factor: 0.5, converged: true, residuals: [1000, 10, 0.1], changes: [] },
    { increment: 2, load_factor: 1, converged: false, residuals: [500, null], changes: [] },
  ],
  ...over,
});

const envelope = (over: Partial<Envelope> = {}): Envelope => ({
  ok: true,
  capability: "multiphysics.solve_follower_pressure_3d",
  dry_run: false,
  result: { converged: false, reason: "Newton did not converge at step 2 of 2", convergence: report() },
  error_code: "LOAD_PATH_INCOMPLETE",
  error_message: "The solve stopped at 50 % of the load",
  recovery_hint: "Use more load steps.",
  allowed_next_actions: ["multiphysics.solve_follower_pressure_3d"],
  suggested_arguments: { load_steps: 4 },
  artifact_paths: [],
  receipt_sha256: "ab".repeat(32),
  wall_time_s: 0.2,
  budget: {},
  ...over,
});

const solved = () =>
  envelope({
    result: { converged: true, convergence: report({ converged: true, status: "converged", error_code: null }) },
    error_code: null,
    error_message: null,
    recovery_hint: null,
    suggested_arguments: undefined,
  });

const job = (over: Partial<Job> = {}): Job => ({
  id: "j1",
  capability: "multiphysics.solve_follower_pressure_3d",
  dry_run: false,
  state: "SUCCEEDED",
  created_at: "2026-01-01T00:00:00Z",
  started_at: null,
  finished_at: null,
  exit_code: 3,
  error: null,
  ok: true,
  error_code: "LOAD_PATH_INCOMPLETE",
  ...over,
});

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe("reading a convergence report", () => {
  it("counts solved load steps, also those a long report left out", () => {
    expect(parseConvergence({ convergence: report() })).toMatchObject({ reached: 0.5, incrementsSolved: 1, iterations: 5 });
    const long = report({ increments: { first: 101, converged: [true, false] } });
    expect(parseConvergence({ convergence: long })?.incrementsSolved).toBe(101);
  });

  it("keeps a residual that is not a number as such and ignores other documents", () => {
    expect(parseConvergence({ convergence: report() })?.history[1]?.residuals).toEqual([500, null]);
    expect(parseConvergence({ convergence: { schema: "something else" } })).toBeNull();
    expect(parseConvergence(null)).toBeNull();
  });

  it("knows a run without a solution, also from before error codes were kept", () => {
    expect(noSolution(envelope())).toBe(true);
    expect(noSolution(envelope({ error_code: null }))).toBe(true);
    expect(noSolution(solved())).toBe(false);
    expect(noSolution(envelope({ ok: false, error_code: "INVALID_ARGUMENTS", result: null }))).toBe(false);
  });
});

describe("ConvergencePanel", () => {
  it("says what stopped the solve, how far it came and what to do", () => {
    wrap(<ConvergencePanel env={envelope()} />);
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("The solve stopped at 50 % of the load");
    expect(alert).toHaveTextContent("Use more load steps.");
    expect(screen.getByText("Load solved").previousSibling).toHaveTextContent("50 %");
    expect(screen.getByText("Load step not solved")).toBeInTheDocument();
    // Nothing can be started from here without the arguments of the run.
    expect(screen.queryByRole("button", { name: /Run again/ })).not.toBeInTheDocument();
  });

  it("lists every residual in a table, with a blown-up one in words", () => {
    wrap(<ConvergencePanel env={envelope()} />);
    const rows = within(screen.getByRole("table", { hidden: true })).getAllByRole("row", { hidden: true });
    expect(rows).toHaveLength(6);
    expect(rows[5]).toHaveTextContent("not finite");
    expect(rows[5]).toHaveTextContent("no");
  });

  it("names a limit that breaks on a finer mesh and offers the run that can keep it", async () => {
    const onRetry = vi.fn().mockResolvedValue(undefined);
    const env = envelope({
      capability: "optimize.ffd_shape_3d",
      result: {},
      error_code: "LIMIT_EXCEEDED_ON_FINER_MESH",
      error_message: "The design breaks its limit: on a mesh of 420 nodes the part moves 0.91 mm",
      recovery_hint: "Do not report this design as meeting the limit.",
      suggested_arguments: { design_mesh_limit_mm: 0.0178 },
    });
    wrap(<ConvergencePanel env={env} onRetry={onRetry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("checks the same limit");
    await userEvent.click(screen.getByRole("button", { name: "Run again with design mesh limit 0.0178 mm" }));
    expect(onRetry).toHaveBeenCalledWith({ design_mesh_limit_mm: 0.0178 });
    expect(unsolvedLabel(env.error_code)).toBe("over the limit on a finer mesh");
  });

  it("starts the run again with the suggested change and keeps a failure on the page", async () => {
    const onRetry = vi.fn().mockRejectedValueOnce(new Error("the job queue is full"));
    wrap(<ConvergencePanel env={envelope()} onRetry={onRetry} />);
    await userEvent.click(screen.getByRole("button", { name: "Run again with 4 load steps" }));
    expect(onRetry).toHaveBeenCalledWith({ load_steps: 4 });
    // The button is the advice; the hint written for agents would only say it twice.
    expect(screen.queryByText("Use more load steps.")).not.toBeInTheDocument();
    expect(await screen.findByText("the job queue is full")).toBeInTheDocument();
  });

  it("calls the numbers usable up to a load only where the solver went back to a solved step", () => {
    wrap(<ConvergencePanel env={envelope()} onRetry={vi.fn()} />);
    expect(screen.getByRole("alert")).toHaveTextContent("solved up to 50 % of the load");
    wrap(<ConvergencePanel env={envelope({ error_code: "NONLINEAR_MAX_ITER" })} onRetry={vi.fn()} />);
    expect(screen.getAllByRole("alert")[1]).toHaveTextContent("The numbers are not a solution.");
  });

  it("gives no share of the load for a crack, which was followed without a load to reach", () => {
    const crack = report({ solver: "crack-path", last_converged_load_factor: 2.4 });
    expect(parseConvergence({ convergence: crack })?.reached).toBeNull();
    const hint = "The result is solved up to 2.4 times the stated load. Lower max_nodes.";
    render(<ConvergencePanel env={envelope({ result: { converged: false, convergence: crack }, recovery_hint: hint, suggested_arguments: undefined })} />);
    expect(screen.queryByText("Load solved")).not.toBeInTheDocument();
    expect(screen.getByText("Load steps solved")).toBeInTheDocument();
    expect(screen.getByText(hint)).toBeInTheDocument();
  });

  it("falls back to the plain reason for a result kept by an older version", () => {
    wrap(
      <ConvergencePanel
        env={envelope({
          result: { converged: false, reason: "Newton did not converge at step 1" },
          error_code: null,
          error_message: null,
          recovery_hint: null,
          suggested_arguments: undefined,
        })}
      />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("did not converge: Newton did not converge at step 1");
  });

  it("stays folded away for a solution and silent for anything else", () => {
    wrap(<ConvergencePanel env={solved()} />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText(/How the solver got there: 1 load step, 5 iterations/)).toBeInTheDocument();
    const { container } = wrap(<ConvergencePanel env={envelope({ result: { mass_kg: 1 }, error_code: null })} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("names a resumed run by what it does", () => {
    expect(retryLabel({ resume_from: "fracture/state.npz", staggered_iters: 80 })).toBe("Continue from the last solved step with 80 staggered iterations");
    expect(retryLabel({ resume_from: "fracture/state.npz" })).toBe("Continue from the last solved step");
  });
});

describe("ResultView of a solve without a solution", () => {
  it("does not call it completed and offers no next step", () => {
    wrap(<ResultView env={envelope()} />);
    expect(screen.getByText("solved in part")).toBeInTheDocument();
    expect(screen.queryByText("completed")).not.toBeInTheDocument();
    expect(screen.queryByText(/Next step/i)).not.toBeInTheDocument();
  });
});

describe("FractureResult", () => {
  const fracture = (converged: boolean) =>
    envelope({
      capability: "multiphysics.solve_phase_field_fracture_3d",
      result: {
        converged,
        convergence: report({ converged }),
        curve: { displacement_mm: [0.01, 0.02, 0.03], reaction_force_n: [100, 180, 40], max_damage: [0.1, 0.4, 0.99] },
      },
    });

  it("shows the peak force and the final damage", () => {
    wrap(<FractureResult env={fracture(true)} />);
    expect(screen.getByText("Peak force (N)").previousSibling).toHaveTextContent("180");
    expect(screen.getByText("Largest damage", { selector: ".stat-label" }).previousSibling).toHaveTextContent("0.99");
  });

  it("does not call the largest force of a partial curve the peak", () => {
    wrap(<FractureResult env={fracture(false)} />);
    expect(screen.queryByText("Peak force (N)")).not.toBeInTheDocument();
    expect(screen.getByText("Largest force so far (N)")).toBeInTheDocument();
  });
});

describe("a job whose solve did not converge", () => {
  it("is not shown as succeeded", () => {
    wrap(<JobBadge job={job()} />);
    wrap(<JobBadge job={job({ error_code: "NONLINEAR_DIVERGED" })} />);
    wrap(<JobBadge job={job({ error_code: null })} />);
    expect(screen.getByText("solved in part")).toHaveClass("badge-fallback");
    expect(screen.getByText("did not converge")).toHaveClass("badge-fallback");
    expect(screen.getByText("succeeded")).toHaveClass("badge-ok");
  });

  it("runs again with its own arguments and the suggested change", async () => {
    const posted: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        if (init?.method === "POST") {
          posted.push(JSON.parse(String(init.body)));
          return new Response(JSON.stringify(job({ id: "j2", state: "PENDING" })), { status: 202 });
        }
        return new Response(JSON.stringify(job({ result: envelope(), arguments: { pressure_mpa: 0.02, load_steps: 2 } })), { status: 200 });
      }),
    );
    const onRetry = vi.fn();
    wrap(<JobCard jobId="j1" onRetry={onRetry} />);
    await userEvent.click(await screen.findByRole("button", { name: "Run again with 4 load steps" }));
    await waitFor(() => expect(onRetry).toHaveBeenCalledWith(expect.objectContaining({ id: "j2" }), { load_steps: 4 }));
    expect(posted).toEqual([
      {
        capability: "multiphysics.solve_follower_pressure_3d",
        arguments: { pressure_mpa: 0.02, load_steps: 4 },
        dry_run: false,
      },
    ]);
  });
});

describe("the page of a finished optimiser job", () => {
  it("shows the design result with its finer-mesh verdict", async () => {
    const result = envelope({
      capability: "optimize.ffd_shape_3d",
      error_code: "STILL_CHANGES_ON_FINER_MESH",
      error_message: "The numbers have not settled",
      suggested_arguments: undefined,
      result: {
        schema: "formamech.ffd-shape-opt-3d-v1",
        min_det_j: 0.4,
        mesh_check: {
          status: "STILL_CHANGES",
          reason: "the numbers still changed",
          design_mesh: { nodes: 45, max_displacement_mm: 0.3, compliance_mj: 2 },
          meshes: [{ nodes: 200, max_displacement_mm: 0.9, compliance_mj: 6, change: null }],
        },
      },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        String(url).includes("/events")
          ? new Response(null, { status: 404 })
          : new Response(JSON.stringify(job({ capability: "optimize.ffd_shape_3d", result })), { status: 200 }),
      ),
    );
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={["/jobs/j1"]}>
          <Routes>
            <Route path="jobs/:jobId" element={<JobDetail />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(await screen.findByText("not verified, still changes on a finer mesh")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Solves on finer meshes" })).toBeInTheDocument();
  });
});

describe("the ledger", () => {
  it("does not list an unsolved run as ok, and keeps it when only problems are shown", async () => {
    const entry = (index: number, error_code: string | null): LedgerEntry => ({
      index,
      capability: index === 1 ? "fem.solve_3d_solid" : "fem.solve_snap_3d",
      ok: true,
      dry_run: false,
      error_code,
      timestamp_utc: "2026-12-14T10:00:00Z",
      wall_time_s: 2.1,
      receipt_sha256: null,
      entry_sha256: String(index).repeat(64),
      arguments: {},
      artifact_paths: [],
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.includes("/ledger/verify")
          ? new Response(JSON.stringify({ ok: true, errors: [] }))
          : new Response(JSON.stringify({ total: 2, offset: 0, entries: [entry(1, null), entry(2, "NONLINEAR_MAX_ITER")] })),
      ),
    );
    wrap(<LedgerPanel />);
    expect(await screen.findByText("nonlinear_max_iter")).toHaveClass("badge-fallback");
    await userEvent.click(screen.getByRole("checkbox", { name: /unsolved runs/ }));
    expect(screen.getByText("nonlinear_max_iter")).toBeInTheDocument();
    expect(screen.queryByText("ok")).not.toBeInTheDocument();
  });
});
