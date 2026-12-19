import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BundleRedTeam, ProbeChart } from "../components/BundleRedTeam";
import { LineageNote, Result } from "../components/RedTeamResult";
import { ParametricExplorer } from "../components/ParametricExplorer";
import { PredictionResult } from "../components/PredictionResult";
import type { Envelope, ParametricBundle, ParametricRedTeam, Project, RedTeamProbe } from "../api/types";
import {
  claimAtDesign,
  fenceContaining,
  retrainArgs,
  retrainDesigns,
  retrainDir,
  retrainSolves,
} from "../lib/redTeam";
import { readiness } from "../lib/readiness";

const HASH = "cd".repeat(32);

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const probe = (index: number, score: number | null, cx?: string): RedTeamProbe => ({
  index,
  origin: "screen",
  why: "spread across the envelope",
  parameters: { lx: 16 + index, ly: 10, hole_radius: 3.4 },
  normalized: [index / 10, 0, 1],
  surrogate: { max_displacement_mm: 0.4, peak_von_mises_mpa: 0.3, ood_distance: 0.5, ood_threshold: 1.25 },
  fem: { solved: score != null, reason: score == null ? "did not converge" : null },
  errors:
    score == null ? null : { displacement_field_rel_l2: score * 0.25, peak_von_mises_rel: score * 0.2, max_displacement_rel: 0.01 },
  score,
  status: score == null ? "REFERENCE_FAILED" : score > 1 ? "COUNTEREXAMPLE" : "WITHIN_TOLERANCE",
  counterexample_id: cx,
});

const FOUND: ParametricRedTeam = {
  schema: "formamech.parametric-3d-red-team-v1",
  bundle_hash: HASH,
  verdict: "COUNTEREXAMPLES_FOUND",
  config: {
    fem_budget: 4,
    screen_count: 64,
    seed: 0,
    tolerances: { displacement_field_rel_l2: 0.25, peak_von_mises_rel: 0.25, max_displacement_rel: 0.25 },
    fence_half_width: 0.1,
    proposed_designs: [],
  },
  envelope: [{ name: "lx", lower: 16, upper: 24, unit: "mm" }],
  screen: { screened: 80, accepted: 70, refused: 10, unbuildable: 0 },
  probes: [probe(0, 0.6), probe(1, 2.2, "cx-01"), probe(2, null), probe(3, 0.9)],
  counterexamples: [
    {
      id: "cx-01",
      sha256: "ef".repeat(32),
      parameters: { lx: 17, ly: 10, hole_radius: 3.4 },
      errors: { displacement_field_rel_l2: 0.55, peak_von_mises_rel: 0.44, max_displacement_rel: 0.01 },
      score: 2.2,
      worst_quantity: "displacement_field_rel_l2",
    },
  ],
  fences: [
    {
      counterexample_id: "cx-01",
      counterexample_sha256: "ef".repeat(32),
      lower: { lx: 16.2, ly: 10, hole_radius: 3.22 },
      upper: { lx: 17.8, ly: 10.5, hole_radius: 3.4 },
      score: 2.2,
      claim_level: "NOT_VERIFIED",
    },
  ],
  summary: {
    probes: 4,
    probes_solved: 3,
    counterexamples: 1,
    worst_field_error: 0.55,
    worst_peak_stress_error: 0.44,
    worst_displacement_error: 0.01,
    qualification_mean_field_error: 0.065,
    qualification_holdout_count: 3,
  },
  findings: ["1 of 3 exact solves found the surrogate outside the declared tolerance."],
  claim_effect: "x",
  scope: "x",
};

const MANIFEST = {
  schema: "formamech.parametric-3d-bundle-v1",
  bundle_hash: HASH,
  claim_level: "NOT_VERIFIED",
  train_count: 12,
  training_mode: "multi-fidelity-label-efficient",
  loss_history: new Array(150).fill(0),
  spec: {
    name: "holed-block",
    template_name: "holed_block",
    unit: "mm",
    mesh_size_mm: 10,
    parameters: [{ name: "lx", lower: 16, upper: 24, initial: 20, unit: "mm" }],
    fixed_constants: {},
  },
  physics: { youngs_modulus_mpa: 15, poisson_ratio: 0.35, traction_mpa: [0.35, 0, 0] },
  ood_detector: { threshold: 1.25 },
} as unknown as ParametricBundle;

const cap = (name: string, cost = "SOLVER_ORACLE") => ({
  name,
  domain: "surrogate",
  summary: "",
  description: "",
  cost_class: cost,
  default_fem_solves: 12,
  tags: [],
  page: "surrogate",
  epistemic_scope: "",
  idempotent: false,
  version: "1",
  input_schema: { type: "object", properties: {} },
});

const SOLVERS = { selected: "formamech-fem-3d", default: "formamech-fem-3d", solvers: [] };

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

const route = (
  report: unknown | null,
  posted: { body?: Record<string, unknown> }[] = [],
  bundles: string[] = ["bundle"],
  status = 200,
) =>
  vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/bundle/red_team.json"))
      return status !== 200 ? json({ detail: "boom" }, status) : report ? json(report) : json({ detail: "nf" }, 404);
    if (url.endsWith("/api/v1/project")) return json({ bundles });
    if (url.endsWith("/api/v1/session"))
      return json({ session_id: "s", snapshot: { metadata: { active_parametric_bundle_3d: null } }, budget: {}, busy_job: null });
    if (url.endsWith("/bundle.json")) return json(MANIFEST);
    if (url.endsWith("/capabilities/surrogate.red_team_3d")) return json(cap("surrogate.red_team_3d"));
    if (url.endsWith("/capabilities/surrogate.train_parametric_3d"))
      return json(cap("surrogate.train_parametric_3d", "TRAINING_JOB"));
    if (url.endsWith("/api/v1/reference-solvers")) return json(SOLVERS);
    if (url.endsWith("/api/v1/jobs") && init?.method === "POST") {
      const body = JSON.parse(String(init.body)) as Record<string, unknown>;
      posted.push({ body });
      return json({ id: `job${posted.length}`, capability: body.capability, state: "PENDING", dry_run: false });
    }
    if (url.endsWith("/api/v1/jobs")) return json([]);
    if (url.includes("/api/v1/jobs/job")) return json({ id: "job1", capability: "x", state: "RUNNING", dry_run: false, result: null });
    throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
  });

describe("fences", () => {
  it("leave a design outside a fence that is missing a bound", () => {
    const broken = { fences: [{ ...FOUND.fences[0]!, upper: { lx: 17.8, ly: 10.5 } }] };
    expect(fenceContaining(broken, { lx: 17, ly: 10.2, hole_radius: 3.3 })).toBeNull();
  });

  it("hold a design only when every named parameter is inside the closed box", () => {
    expect(fenceContaining(FOUND, { lx: 17, ly: 10.2, hole_radius: 3.3 })?.counterexample_id).toBe("cx-01");
    expect(fenceContaining(FOUND, { lx: 17.8, ly: 10.5, hole_radius: 3.4 })).not.toBeNull();
    expect(fenceContaining(FOUND, { lx: 20, ly: 10.2, hole_radius: 3.3 })).toBeNull();
    expect(fenceContaining(FOUND, { lx: 17, ly: 10.2 })).toBeNull();
    expect(fenceContaining(null, { lx: 17 })).toBeNull();
  });

  it("lower the earned claim and never raise it", () => {
    expect(claimAtDesign("HOLDOUT_VERIFIED", FOUND, { lx: 17, ly: 10.2, hole_radius: 3.3 })).toBe("NOT_VERIFIED");
    expect(claimAtDesign("HOLDOUT_VERIFIED", FOUND, { lx: 20, ly: 10.2, hole_radius: 3.3 })).toBe("HOLDOUT_VERIFIED");
    expect(claimAtDesign("NOT_VERIFIED", { fences: [] }, { lx: 20 })).toBe("NOT_VERIFIED");
  });
});

describe("retraining", () => {
  it("numbers the new bundle beside the old one", () => {
    expect(retrainDir("bundle")).toBe("bundle-r2");
    expect(retrainDir("bundle-r2")).toBe("bundle-r3");
  });

  it("never reuses a folder that already holds a bundle", () => {
    expect(retrainDir("bundle", ["bundle", "bundle-r2"])).toBe("bundle-r3");
    expect(retrainDir("bundle-r2", ["bundle-r3", "bundle-r4"])).toBe("bundle-r5");
  });

  it("keeps every earlier added design, then the worst counterexamples, up to 16", () => {
    const cxs = Array.from({ length: 18 }, (_, i) => ({ parameters: { lx: 16 + i * 0.1 }, score: 1 + i }));
    const plan = retrainDesigns(cxs, [{ lx: 99 }]);
    expect(plan.designs).toHaveLength(16);
    expect(plan.designs[0]).toEqual({ lx: 99 });
    expect(plan.designs[1]).toEqual({ lx: 16 + 17 * 0.1 });
    expect(plan).toMatchObject({ added: 15, dropped: 3 });
    const small = retrainDesigns([{ parameters: { lx: 17 }, score: 2 }], [{ lx: 17 }, { lx: 18 }]);
    expect(small).toEqual({ designs: [{ lx: 17 }, { lx: 18 }], added: 0, dropped: 0 });
  });

  it("retrains like for like from the base bundle and adds the designs", () => {
    expect(retrainArgs("bundle", [{ lx: 17 }], ["bundle-r2"])).toEqual({
      output_dir: "bundle-r3",
      base_bundle_dir: "bundle",
      extra_designs: [{ lx: 17 }],
    });
  });

  it("counts one FEM solve per training design when FEM supervises it", () => {
    const again = { ...MANIFEST, train_count: 14, extra_designs: [{ lx: 18 }, { lx: 19 }] } as ParametricBundle;
    expect(retrainSolves(again, [{ lx: 18 }, { lx: 19 }, { lx: 17 }])).toBe(15);
    const labelFree = { ...MANIFEST, training_mode: "variational-energy-label-free" } as ParametricBundle;
    expect(retrainSolves(labelFree, [{ lx: 17 }])).toBe(0);
    const recorded = { ...labelFree, training: { epochs: 5, use_fem_supervision: true, seed: 0 } } as ParametricBundle;
    expect(retrainSolves(recorded, [{ lx: 17 }])).toBe(13);
  });
});

describe("LineageNote", () => {
  it("says what retraining fixed and what it newly answers", () => {
    render(
      <LineageNote
        l={{
          base_bundle_hash: "ab".repeat(32),
          base_available: true,
          base_report_available: true,
          note: null,
          base_ood_threshold: 1.25,
          ood_threshold: 1.71,
          base_counterexamples_rechecked: [
            { base_counterexample_id: "cx-01", status: "WITHIN_TOLERANCE", score: 0.4, probe_index: 0 },
            { base_counterexample_id: "cx-02", status: "COUNTEREXAMPLE", score: 1.6, probe_index: 1 },
          ],
          base_counterexamples_not_answered: [],
          newly_answered_screened: 9,
          newly_answered_probed: 2,
          newly_answered_wrong: 1,
        }}
      />,
    );
    const note = screen.getByTestId("red-team-lineage");
    expect(note).toHaveTextContent(/Its 2 counterexamples were checked again first: 1 now within tolerance, 1 still wrong/);
    expect(note).toHaveTextContent(/from 1\.25 to 1\.71, so 9 screened designs the old surrogate refused are answered now/);
    expect(note).toHaveTextContent(/2 were checked with FEM and 1 is wrong/);
  });
});

describe("Result", () => {
  it("says a search stopped at the time limit continues when run again", () => {
    const stopped: ParametricRedTeam = {
      ...FOUND,
      verdict: "INCOMPLETE",
      probes: [{ ...probe(0, 0.6), carried: true }, probe(1, 0.9)],
      counterexamples: [],
      fences: [],
      summary: {
        ...FOUND.summary,
        probes: 1,
        probes_solved: 1,
        carried_probes: 1,
        counterexamples: 0,
        stopped_at_time_limit: true,
        seconds_per_solve: 46.2,
      },
    };
    render(<Result d={stopped} />);
    const note = screen.getByTestId("red-team-time-limit");
    expect(note).toHaveTextContent("Stopped before the per-call time limit (about 46 s per exact solve)");
    expect(note).toHaveTextContent("Run the search again to continue where it stopped.");
    expect(screen.getByText(/1 earlier probe was kept and not solved again/)).toBeInTheDocument();
  });

  it("shows no time-limit note when the search ran its budget", () => {
    render(<Result d={FOUND} />);
    expect(screen.queryByTestId("red-team-time-limit")).toBeNull();
  });
});

describe("readiness", () => {
  const p = (bundles: string[]): Project =>
    ({ geometry: [], previews: [], results: [], stale_results: [], bundles }) as unknown as Project;

  it("adds an optional red-team item only when there is a surrogate", () => {
    expect(readiness(p([]), [], null).items.some((i) => i.id === "red-team")).toBe(false);
    const todo = readiness(p(["bundle"]), [], null).items.find((i) => i.id === "red-team");
    expect(todo).toMatchObject({ state: "todo", required: false, page: "surrogate" });
    const warn = readiness(p(["bundle"]), [], null, { verdict: "COUNTEREXAMPLES_FOUND", counterexamples: 2, probes: 8 });
    expect(warn.items.find((i) => i.id === "red-team")).toMatchObject({ state: "warn" });
    const unread = readiness(p(["bundle"]), [], null, { verdict: null, counterexamples: 0, probes: 0 });
    expect(unread.items.find((i) => i.id === "red-team")).toMatchObject({ state: "warn" });
    expect(unread.items.find((i) => i.id === "red-team")?.detail).toMatch(/could not be read/);
    const done = readiness(p(["bundle"]), [], null, { verdict: "NONE_FOUND", counterexamples: 0, probes: 8 });
    const item = done.items.find((i) => i.id === "red-team");
    expect(item?.state).toBe("done");
    expect(item?.detail).toContain("not a proof");
  });
});

describe("ProbeChart", () => {
  it("draws one mark per probe and says how many crossed the line", () => {
    render(<ProbeChart probes={FOUND.probes} />);
    expect(screen.getByRole("img", { name: "4 FEM probes; 1 crossed the tolerance line" })).toBeInTheDocument();
  });
});

describe("BundleRedTeam", () => {
  it("shows the verdict, the counterexample with its receipt and the scope", async () => {
    vi.stubGlobal("fetch", route(FOUND));
    const inspect = vi.fn();
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} manifest={MANIFEST} onInspect={inspect} />);
    expect(await screen.findByText("counterexamples found")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Counterexamples" });
    expect(within(table).getByText("cx-01")).toBeInTheDocument();
    expect(within(table).getByText("55.0%")).toBeInTheDocument();
    expect(screen.getByText(/mean of 6.5% on 3 random designs/)).toBeInTheDocument();
    expect(screen.getByText(/raises no claim/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show cx-01 in the explorer" }));
    expect(inspect).toHaveBeenCalledWith({ lx: 17, ly: 10, hole_radius: 3.4 });
  });

  it.each([
    ["a malformed file", { hello: 1 }, 200],
    ["a server error", null, 500],
  ])("says so when red_team.json cannot be read (%s), also read-only", async (_, report, status) => {
    vi.stubGlobal("fetch", route(report, [], ["bundle"], status));
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} allowRun={false} />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/could not be read/);
    expect(alert).toHaveTextContent(/not verified/);
    expect(screen.queryByText(/Not searched yet/)).toBeNull();
  });

  it("offers the 16 worst when there are more counterexamples than one run takes", async () => {
    const many = Array.from({ length: 18 }, (_, i) => ({
      ...FOUND.counterexamples[0]!,
      id: `cx-${i + 1}`,
      sha256: `${i}`.padStart(64, "0"),
      parameters: { lx: 16 + i * 0.1, ly: 10, hole_radius: 3.4 },
      score: 1.1 + i,
    }));
    vi.stubGlobal("fetch", route({ ...FOUND, counterexamples: many }));
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} manifest={MANIFEST} />);
    expect(await screen.findByRole("button", { name: "Retrain with the 16 worst of 18 counterexamples" })).toBeInTheDocument();
    expect(screen.getByText(/2 left out/)).toBeInTheDocument();
  });

  it("ignores a report written for another bundle", async () => {
    vi.stubGlobal("fetch", route({ ...FOUND, bundle_hash: "00".repeat(32) }));
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText(/Not searched yet/)).toBeInTheDocument();
  });

  it("shows nothing in a read-only view when no search was run", async () => {
    const fetchMock = route(null);
    vi.stubGlobal("fetch", fetchMock);
    const { container } = wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} allowRun={false} />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    await waitFor(() => expect(container.textContent).toBe(""));
  });

  it("starts a search as a job with the chosen budget and tolerance", async () => {
    const posted: { body?: Record<string, unknown> }[] = [];
    vi.stubGlobal("fetch", route(null, posted));
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} />);
    await userEvent.click(await screen.findByText("Try to break it"));
    const budget = screen.getByLabelText("FEM budget in solves");
    await userEvent.clear(budget);
    await userEvent.type(budget, "8");
    const tol = screen.getByLabelText("Tolerance in percent");
    await userEvent.clear(tol);
    await userEvent.type(tol, "15");
    expect(screen.getByText(/spends at most 8 FEM solves, charged as they run/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Start red team" }));
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]?.body).toMatchObject({
      capability: "surrogate.red_team_3d",
      arguments: { bundle_dir: "bundle", fem_budget: 8, max_field_error: 0.15, max_peak_stress_error: 0.15 },
    });
  });

  it("retrains like for like from the base bundle and shows its FEM cost", async () => {
    const posted: { body?: Record<string, unknown> }[] = [];
    vi.stubGlobal("fetch", route(FOUND, posted, ["bundle", "bundle-r2"]));
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} manifest={MANIFEST} />);
    const button = await screen.findByRole("button", { name: "Retrain with the 1 counterexample" });
    await waitFor(() => expect(posted).toHaveLength(0));
    await userEvent.click(button);
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]?.body).toMatchObject({
      capability: "surrogate.train_parametric_3d",
      arguments: {
        output_dir: "bundle-r3",
        base_bundle_dir: "bundle",
        extra_designs: [{ lx: 17, ly: 10, hole_radius: 3.4 }],
      },
    });
    // The manifest says FEM supervised it: 12 sampled designs plus the one added.
    expect(screen.getByText("13 FEM solves")).toBeInTheDocument();
    // One retrain at a time: the button waits for the job.
    expect(button).toBeDisabled();
  });

  it("offers to continue a retrain that stopped at the time limit, with the same arguments", async () => {
    const posted: { body?: Record<string, unknown> }[] = [];
    const base = route(FOUND, posted, ["bundle", "bundle-r2"]);
    const stopped = {
      id: "job1",
      capability: "surrogate.train_parametric_3d",
      state: "REFUSED",
      dry_run: false,
      result: {
        ok: false,
        capability: "surrogate.train_parametric_3d",
        dry_run: false,
        result: null,
        error_code: "TRAINING_STOPPED_AT_TIME_LIMIT",
        error_message: "training stopped before the call's time limit",
        recovery_hint: "Call the same capability again with the same arguments.",
        allowed_next_actions: ["surrogate.train_parametric_3d"],
        artifact_paths: [],
        receipt_sha256: null,
        wall_time_s: 101,
        budget: {},
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) =>
        url.includes("/api/v1/jobs/job") ? json(stopped) : base(url, init),
      ),
    );
    wrap(<BundleRedTeam dir="bundle" bundleHash={HASH} manifest={MANIFEST} />);
    await userEvent.click(await screen.findByRole("button", { name: "Retrain with the 1 counterexample" }));
    const again = await screen.findByRole("button", { name: "Continue training" });
    expect(again).toBeEnabled();
    expect(screen.getByTestId("retrain-stopped")).toHaveTextContent("kept its progress");
    await userEvent.click(again);
    await waitFor(() => expect(posted).toHaveLength(2));
    expect(posted[1]?.body).toEqual(posted[0]?.body);
  });
});

describe("PredictionResult inside a fence", () => {
  it("shows not verified and points to Exact, whatever qualification earned", () => {
    const env = {
      ok: true,
      dry_run: false,
      result: {
        parameters: { lx: 17 },
        mode: "fast",
        accepted: true,
        ood_report: null,
        volume_mm3: 1,
        max_displacement_mm: 0.4,
        peak_von_mises_mpa: 0.3,
        compliance_n_mm: 1,
        min_det_f: 0.9,
        displacement_rel_l2_error: null,
        wall_time_s: 0.1,
        claim_level: "NOT_VERIFIED",
        serving_path: "operator",
        escalated: false,
        reason: "accepted",
        trust_receipt_sha256: null,
        earned_claim_level: "NOT_VERIFIED",
        red_team_fence: FOUND.fences[0],
      },
    } as unknown as Envelope;
    wrap(<PredictionResult env={env} claim="HOLDOUT_VERIFIED" />);
    expect(screen.getByText("claim: not verified")).toBeInTheDocument();
    expect(screen.getByTestId("red-team-fence")).toHaveTextContent("cx-01");
    expect(screen.getByTestId("red-team-fence")).toHaveTextContent("use Exact");
  });
});

describe("ParametricExplorer and the red team", () => {
  it("warns inside a fence and Show loads a counterexample in Exact mode", async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("/api/v1/capabilities/")) return json(cap(url.split("/").pop() ?? ""));
      if (url.endsWith("/api/v1/jobs")) return json([]);
      try {
        return await route(FOUND)(url, init);
      } catch {
        return json({ detail: "nf" }, 404);
      }
    });
    vi.stubGlobal("fetch", fetchMock);
    wrap(<ParametricExplorer />);
    await userEvent.click(await screen.findByRole("button", { name: "Show cx-01 in the explorer" }));
    expect(await screen.findByTestId("explorer-fence")).toHaveTextContent("cx-01");
    expect(screen.getByLabelText("Exact")).toBeChecked();
  });
});
