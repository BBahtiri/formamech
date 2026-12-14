import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { LedgerEntry, ParametricQualification, ReferenceSolver, ReferenceSolverList } from "../api/types";
import { BundleQualification } from "../components/BundleQualification";
import { LedgerPanel } from "../components/LedgerPanel";
import { PredictionResult } from "../components/PredictionResult";
import { ReferenceSolverCard } from "../components/ReferenceSolverCard";
import { ReferenceSolverNote } from "../components/ReferenceSolverNote";
import { independenceNote, selectedSolver, solverName } from "../lib/referenceSolver";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const solver = (over: Partial<ReferenceSolver> & Pick<ReferenceSolver, "id" | "label">): ReferenceSolver => ({
  kind: "external",
  status: "ready",
  selectable: true,
  installed: true,
  version: null,
  executable_path: null,
  independent_of_training_solver: true,
  license: "",
  summary: `${over.label} summary`,
  reason: null,
  how_to_enable: "",
  ...over,
});

const LIST = (selected = "formamech-fem-3d"): ReferenceSolverList => ({
  selected,
  default: "formamech-fem-3d",
  solvers: [
    solver({
      id: "formamech-fem-3d",
      label: "FormaMech finite-strain FEM",
      kind: "in-house",
      independent_of_training_solver: false,
    }),
    solver({ id: "calculix-ccx", label: "CalculiX", version: "2.21", executable_path: "/usr/bin/ccx" }),
    solver({
      id: "abaqus-cli",
      label: "Abaqus",
      status: "not_supported",
      selectable: false,
      installed: false,
      reason: "It has not been run against a licensed Abaqus install.",
    }),
    solver({
      id: "dolfinx-subprocess",
      label: "DOLFINx",
      status: "not_installed",
      selectable: false,
      installed: false,
      reason: "Install the plugin.",
    }),
  ],
});

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("reference solver helpers", () => {
  it("names a solver with its version when it reports one", () => {
    expect(solverName({ label: "CalculiX", version: "2.21" })).toBe("CalculiX 2.21");
    expect(solverName({ label: "CalculiX", version: null })).toBe("CalculiX");
  });

  it("says whether the reference is independent of the solver that shaped the surrogate", () => {
    expect(independenceNote({ independent_of_training_solver: true })).toMatch(/independent program/);
    expect(independenceNote({ independent_of_training_solver: false })).toMatch(/also shaped the surrogate/);
  });

  it("finds the chosen solver in the list", () => {
    expect(selectedSolver(LIST("calculix-ccx"))?.label).toBe("CalculiX");
    expect(selectedSolver(undefined)).toBeUndefined();
  });
});

describe("ReferenceSolverCard", () => {
  const route = (state: { selected: string }, invokes: unknown[] = [], refuse = false) =>
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/api/v1/reference-solvers")) return json(LIST(state.selected));
      if (url.endsWith("/capabilities/validate.select_reference_solver/invoke")) {
        const body = JSON.parse(String(init?.body)) as { arguments: { solver: string } };
        invokes.push(body);
        if (refuse) {
          return json(
            {
              ok: false,
              error_code: "BACKEND_UNAVAILABLE",
              error_message: "reference solver 'calculix-ccx' is not available: ccx is gone",
            },
            422,
          );
        }
        state.selected = body.arguments.solver;
        return json({ ok: true, result: { earlier_claims: "Qualify again to earn the claim against CalculiX." } });
      }
      // Views refreshed after a choice (ledger, session, project, ...) are not under test.
      return json({}, 404);
    });

  it("lists every solver, marks the one in use, and explains the ones that can not be chosen", async () => {
    vi.stubGlobal("fetch", route({ selected: "formamech-fem-3d" }));
    wrap(<ReferenceSolverCard />);
    expect(await screen.findByText("CalculiX 2.21")).toBeInTheDocument();
    expect(screen.getByLabelText(/FormaMech finite-strain FEM/)).toBeChecked();
    expect(screen.getByText("in use")).toBeInTheDocument();
    const abaqus = screen.getByLabelText(/Abaqus/);
    expect(abaqus).toBeDisabled();
    expect(screen.getByTestId("reason-abaqus-cli")).toHaveTextContent(/licensed Abaqus install/);
    expect(screen.getByLabelText(/DOLFINx/)).toBeDisabled();
    expect(screen.getByTestId("reason-dolfinx-subprocess")).toHaveTextContent("Install the plugin.");
    expect(screen.getByLabelText(/CalculiX/)).toBeEnabled();
    expect(screen.getByText(/not experimental validation/i)).toBeInTheDocument();
  });

  it("selects a solver through the audited capability and says what happens to earlier claims", async () => {
    const invokes: unknown[] = [];
    vi.stubGlobal("fetch", route({ selected: "formamech-fem-3d" }, invokes));
    wrap(<ReferenceSolverCard />);
    await userEvent.click(await screen.findByLabelText(/CalculiX/));
    await waitFor(() => expect(invokes).toEqual([{ arguments: { solver: "calculix-ccx" }, dry_run: false }]));
    expect(await screen.findByRole("status")).toHaveTextContent("Qualify again to earn the claim against CalculiX.");
    await waitFor(() => expect(screen.getByLabelText(/CalculiX/)).toBeChecked());
  });

  it("shows why a choice was refused and keeps the previous solver", async () => {
    vi.stubGlobal("fetch", route({ selected: "formamech-fem-3d" }, [], true));
    wrap(<ReferenceSolverCard />);
    await userEvent.click(await screen.findByLabelText(/CalculiX/));
    expect(await screen.findByRole("alert")).toHaveTextContent("ccx is gone");
    expect(screen.getByLabelText(/FormaMech finite-strain FEM/)).toBeChecked();
  });
});

describe("where the solver shows up elsewhere", () => {
  const HASH = "ab".repeat(32);
  const QUALIFIED: ParametricQualification = {
    schema: "formamech.parametric-3d-qualification-v1",
    bundle_hash: HASH,
    passed: true,
    granted_claim_level: "HOLDOUT_VERIFIED",
    holdout_count: 3,
    ood_probe_count: 2,
    ood_refusal_rate: 1,
    mean_displacement_rel_l2: 0.181,
    max_displacement_rel_l2: 0.23,
    mean_error_limit: 0.25,
    reason: "passed",
  };
  const qualRoute = (report: ParametricQualification) =>
    vi.fn(async (url: string) => {
      if (url.endsWith("/bundle/qualification.json")) return json(report);
      if (url.endsWith("/api/v1/reference-solvers")) return json(LIST("calculix-ccx"));
      if (url.endsWith("/capabilities/surrogate.qualify_parametric_3d")) {
        return json({ name: "surrogate.qualify_parametric_3d", input_schema: { type: "object", properties: {} } });
      }
      return json({}, 404);
    });

  it("names the solver a claim was earned against", async () => {
    vi.stubGlobal(
      "fetch",
      qualRoute({
        ...QUALIFIED,
        reference_solver: {
          id: "calculix-ccx",
          label: "CalculiX",
          kind: "external",
          version: "2.21",
          independent_of_training_solver: true,
          warm_start: false,
        },
      }),
    );
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByTestId("claim-solver")).toHaveTextContent(/Checked against CalculiX 2\.21\. An independent program/);
  });

  it("is honest about a report written before the solver was recorded", async () => {
    vi.stubGlobal("fetch", qualRoute(QUALIFIED));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByTestId("claim-solver")).toHaveTextContent(/written before the solver was recorded/);
  });

  it("tells the qualify form which solver a new run will use", async () => {
    vi.stubGlobal("fetch", qualRoute(QUALIFIED));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    await userEvent.click(await screen.findByText("Qualify again"));
    expect(await screen.findByTestId("reference-solver-note")).toHaveTextContent(/compares with CalculiX 2\.21/);
    expect(screen.getByRole("link", { name: "Change it on Validate" })).toHaveAttribute("href", "/p/validate");
  });

  it("warns when the chosen solver can not run on this machine any more", async () => {
    const gone = LIST("calculix-ccx");
    gone.solvers = gone.solvers.map((s) =>
      s.id === "calculix-ccx" ? { ...s, status: "not_installed", selectable: false, installed: false } : s,
    );
    vi.stubGlobal("fetch", vi.fn(async () => json(gone)));
    wrap(<ReferenceSolverNote />);
    expect(await screen.findByTestId("reference-solver-note")).toHaveTextContent(/not available on this machine now/);
  });

  it("tags ledger entries with the solver they used", async () => {
    const entries: LedgerEntry[] = [
      {
        index: 1,
        capability: "surrogate.qualify_parametric_3d",
        ok: true,
        dry_run: false,
        error_code: null,
        timestamp_utc: "2026-12-14T10:00:00Z",
        wall_time_s: 2.1,
        receipt_sha256: "ab".repeat(32),
        entry_sha256: "cd".repeat(32),
        arguments: { bundle_dir: "bundle" },
        resolved_arguments: { reference_solver: "calculix-ccx" },
        artifact_paths: [],
      },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/ledger/verify")) return json({ ok: true, errors: [] });
        if (url.includes("/ledger")) return json({ total: 1, offset: 0, entries });
        return json({}, 404);
      }),
    );
    wrap(<LedgerPanel />);
    expect(await screen.findByText(/· calculix-ccx/)).toBeInTheDocument();
  });

  it("says which program ran an exact solve", () => {
    const env = {
      ok: true,
      dry_run: false,
      result: {
        mode: "exact",
        accepted: true,
        escalated: false,
        serving_path: "warm_newton_3d",
        claim_level: "NOT_VERIFIED",
        wall_time_s: 1.2,
        trust_receipt_sha256: null,
        reference_solver: {
          id: "calculix-ccx",
          label: "CalculiX",
          kind: "external",
          version: "2.21",
          independent_of_training_solver: true,
          warm_start: false,
        },
      },
    };
    wrap(<PredictionResult env={env as never} />);
    expect(screen.getByTestId("prediction-solver")).toHaveTextContent("The FEM solve was run by CalculiX 2.21.");
  });
});
