import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Envelope, PlanCheck } from "../api/types";
import { PlanPreview, StepInputsView } from "../components/PlanCheck";
import { ResultView, outcomeLabel } from "../pages/ResultView";

const PLAN: PlanCheck = {
  schema: "formamech.plan-check-v1",
  verdict: "BLOCKED",
  steps: [
    {
      step: 1,
      capability: "certify.check_part_3d",
      status: "blocked",
      workspace_dir: "study_3d",
      needs: [
        { kind: "part_mesh", label: "meshed part", status: "present", path: "study_3d/geometry_3d/preview_3d.json", made_by: [] },
        {
          kind: "design_brief",
          label: "design brief",
          status: "missing",
          path: "study_3d/design_brief_3d.json",
          made_by: ["cad.set_design_brief_3d"],
          reason: "no design brief at study_3d/design_brief_3d.json",
        },
      ],
      produces: [{ kind: "part_check", label: "part check", path: "study_3d/certification_3d/part_check.json" }],
      estimated_fem_solves: 3,
      estimate_basis: "default",
      cumulative_fem_solves: 3,
      budget_ok: true,
    },
    { step: 2, capability: "governance.verify_session_ledger", status: "undeclared", needs: [], produces: [], estimated_fem_solves: 0, cumulative_fem_solves: 3, budget_ok: true },
  ],
  problems: ["step 1 needs a design brief"],
  fem_solves_planned: 3,
  fem_solves_left: 16,
  budget_ok: true,
  scope: "Checks inputs, arguments and budget; it runs nothing.",
};

function wrap(ui: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.restoreAllMocks());

describe("plan check", () => {
  it("posts the steps and shows what blocks each one, with the capability that makes it", async () => {
    const calls: { url: string; body?: string }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push({ url, body: init?.body as string | undefined });
        return new Response(JSON.stringify(PLAN), { status: 200 });
      }),
    );
    wrap(
      <PlanPreview
        title="Check and close"
        intro="Checked without solving."
        steps={[{ capability: "certify.check_part_3d", arguments: { workspace_dir: "study_3d" } }]}
      />,
    );
    expect(await screen.findByText("a step would fail")).toBeTruthy();
    expect(calls[0]?.url).toContain("/api/v1/plan/check");
    expect(JSON.parse(calls[0]?.body ?? "{}").steps[0].capability).toBe("certify.check_part_3d");
    const step = screen.getByTestId("plan-step-1");
    expect(within(step).getByText("missing")).toBeTruthy();
    expect(within(step).getByText("3 FEM solves (3 of 16 by here)")).toBeTruthy();
    // The missing input links to the capability that makes it.
    const fix = within(step).getByRole("link", { name: "State supports, loads and material" });
    expect(fix.getAttribute("href")).toBe("/c/cad.set_design_brief_3d");
    // An undeclared step is shown as unchecked, never as ready.
    expect(within(screen.getByTestId("plan-step-2")).getByText("inputs not declared")).toBeTruthy();
    expect(screen.getByText("3 of 16 FEM solves left")).toBeTruthy();
  });

  it("says a dry run is missing inputs instead of passing", () => {
    const env: Envelope = {
      ok: true,
      capability: "certify.check_part_3d",
      dry_run: true,
      result: {
        planned: true,
        inputs: {
          ready: false,
          workspace_dir: "study_3d",
          needs: PLAN.steps[0]!.needs,
          produces: PLAN.steps[0]!.produces,
          problems: [],
        },
      },
      error_code: null,
      error_message: null,
      recovery_hint: null,
      allowed_next_actions: [],
      artifact_paths: [],
      receipt_sha256: null,
      wall_time_s: 0.01,
      budget: {},
    };
    expect(outcomeLabel(env)).toBe("dry run: inputs missing");
    wrap(<ResultView env={env} />);
    const block = screen.getByRole("region", { name: "What this run needs" });
    expect(within(block).getByText("in the project")).toBeTruthy();
    expect(within(block).getByText("missing")).toBeTruthy();
    expect(within(block).getByText(/Writes: part check/)).toBeTruthy();
    expect(within(block).queryByText(/Also reads/)).toBeNull();
  });

  it("names the files a run also reads without calling them missing", () => {
    const also = { status: "present" as const, path: "p", made_by: [] };
    const inputs = {
      ready: true,
      workspace_dir: null,
      needs: [],
      also_reads: [
        { ...also, kind: "loads_and_supports", label: "set of loads and supports" },
        { ...also, kind: "design_brief", label: "design brief", status: "stale" as const },
      ],
      produces: [],
      problems: [],
    };
    const { rerender } = render(<StepInputsView inputs={inputs} />);
    expect(screen.getByText("Nothing it cannot run without.")).toBeTruthy();
    expect(screen.getByText("Also reads: set of loads and supports, design brief (out of date).")).toBeTruthy();
    rerender(<StepInputsView inputs={{ ...inputs, also_reads: [] }} />);
    expect(screen.getByText("Nothing from the project.")).toBeTruthy();
  });

  it("keeps a dry run without an inputs block as passed", () => {
    const env = { ok: true, dry_run: true, result: { planned: true } } as unknown as Envelope;
    expect(outcomeLabel(env)).toBe("dry run passed");
  });
});
