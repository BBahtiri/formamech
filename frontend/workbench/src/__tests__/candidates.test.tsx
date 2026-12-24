import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CandidateRow, Project, RankingDoc } from "../api/types";
import { CandidatesResult } from "../components/CandidatesResult";
import { CandidatesSection } from "../components/CandidatesSection";
import { analyticPercent, candidateStepFiles, parameterText, planCandidates, rankArguments, yieldText } from "../lib/candidates";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const row = (patch: Partial<CandidateRow>): CandidateRow => ({
  rank: 1,
  candidate_id: "current",
  label: "Current part",
  source: "current",
  verdict: "PASS",
  reasons: ["nominal safety factor 3.08 meets the target 1.50"],
  parameters: {},
  step_file: null,
  n_faces: 6,
  face_kind_counts: { planar: 6 },
  analytic_face_ratio: 1,
  volume_mm3: 1280,
  mass_g: 10.05,
  n_dofs: 300,
  clamped_faces: ["face-0001"],
  loaded_faces: ["face-0002"],
  mesh_id: "m1",
  safety_factor: 3.075,
  held_out_min_sf: 2.796,
  peak_von_mises_mpa: 115.4,
  sf_per_cm3: 2.4,
  hotspot_face: "face-0001",
  hotspot_on_support: true,
  certificate_passed: true,
  verification_tier: "HYPERCIRCLE_CERTIFIED",
  receipt_sha256: "ab".repeat(32),
  fem_solves: 3,
  warnings: [],
  ...patch,
});

const DOC: RankingDoc = {
  schema: "formamech.candidate-ranking-3d-v1",
  rank_by: "lightest",
  held_out: true,
  requirement: {
    allowable_von_mises_mpa: 355,
    safety_factor_target: 1.5,
    overload_factor: 1.1,
    direction_shift_deg: 10,
    held_out_margin: 0.95,
    near_miss_floor: 0.85,
  },
  material: { name: "Structural steel S355", youngs_modulus_mpa: 210000, poisson_ratio: 0.3, density_g_per_cm3: 7.85 },
  selectors: { clamped_sides: ["x_min"], loads: [{ side: "x_max", force_n: [0, 0, -500], pressure_mpa: null }] },
  mesh_size_mm: 6,
  candidates: [
    row({}),
    row({ rank: 2, candidate_id: "holed-block-3d-s1-v000", label: "holed-block-3d #1", source: "family", parameters: { lx: 18.2345, hole_radius: 2.5 }, mass_g: 12.2, n_faces: 7, analytic_face_ratio: 0.857, sf_per_cm3: 2.0 }),
    row({ rank: 3, candidate_id: "bad", label: "weak", source: "family", verdict: "FAIL", safety_factor: 0.7, held_out_min_sf: 0.6, verification_tier: "DISCRETE_FEM_VERIFIED", reasons: ["nominal safety factor 0.70 is below 1.27"] }),
    row({ rank: null, candidate_id: "lug", label: "lug", source: "step", verdict: "UNMATCHED", reasons: ["no face on the x_max side of the bounding box, where the brief needs one"], safety_factor: null, held_out_min_sf: null, mass_g: null, sf_per_cm3: null, hotspot_face: null, fem_solves: 0 }),
    row({ rank: null, candidate_id: "late", label: "late", source: "family", verdict: "SKIPPED", reasons: ["not run: FEM solve budget exhausted"], safety_factor: null, held_out_min_sf: null, mass_g: null, sf_per_cm3: null, hotspot_face: null, fem_solves: 0 }),
  ],
  summary: {
    n_candidates: 5,
    verdict_counts: { PASS: 2, NEAR_MISS: 0, FAIL: 1, REFUSED: 0, UNMATCHED: 1, SKIPPED: 1 },
    fem_solves: 9,
    certified_parts: 2,
    certified_parts_per_solve: 2 / 9,
    solves_per_certified_part: 4.5,
    best_candidate_id: "current",
    held_out_run: true,
    time_limited: false,
  },
  warnings: ["Candidates are compared at the mesh size they were made with."],
  receipt_sha256: "cd".repeat(32),
  ranking_path: "study_3d/candidates_3d/ranking.json",
  csv_path: "study_3d/candidates_3d/ranking.csv",
};

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("candidate helpers", () => {
  it("says which safety factors were followed onto finer meshes", () => {
    const rows = [
      row({ peak_status: "HOLDS" }),
      row({ rank: 2, candidate_id: "b", label: "other", peak_status: "NOT_CHECKED" }),
      row({ rank: 3, candidate_id: "c", label: "sharp", verdict: "UNPROVEN", peak_status: "STILL_CHANGES" }),
    ];
    wrap(<CandidatesResult doc={{ ...DOC, candidates: rows }} />);
    expect(screen.getByText("holds on finer meshes")).toBeInTheDocument();
    expect(screen.getByText("on its own mesh")).toBeInTheDocument();
    expect(screen.getByText("still changes on finer meshes")).toBeInTheDocument();
    expect(screen.getByText("unproven")).toBeInTheDocument();
  });

  it("counts the candidates and the exact solves they cost", () => {
    expect(planCandidates({ includeCurrent: true, familyCounts: { a: 2, b: 0, c: 1 }, steps: 2, heldOut: true })).toEqual({ candidates: 6, solves: 18, leaderSolves: 5 });
    expect(planCandidates({ includeCurrent: false, familyCounts: { a: 2 }, steps: 0, heldOut: false })).toEqual({ candidates: 2, solves: 2, leaderSolves: 3 });
    expect(planCandidates({ includeCurrent: true, familyCounts: { a: -3 }, steps: 0, heldOut: true }).candidates).toBe(1);
  });

  it("leaves families with no variants out of the call", () => {
    const args = rankArguments({
      workspace: "study_3d",
      includeCurrent: true,
      familyCounts: { "parametric-holed-block": 2, "parametric-l-bracket": 0, "parametric-mounting-lug": 1 },
      stepPaths: ["a.step"],
      heldOut: false,
      rankBy: "safety_factor",
      meshSizeMm: 5,
    });
    expect(args).toEqual({
      workspace_dir: "study_3d",
      include_current: true,
      families: [
        { family: "parametric-holed-block", count: 2 },
        { family: "parametric-mounting-lug", count: 1 },
      ],
      step_paths: ["a.step"],
      held_out: false,
      rank_by: "safety_factor",
      mesh_size_mm: 5,
      max_candidates: 16,
    });
  });

  it("does not offer the variants it wrote itself as STEP candidates", () => {
    const files = [
      { path: "part.step", bytes: 1, mtime: 1 },
      { path: "study_3d/candidates_3d/steps/x/v0.step", bytes: 1, mtime: 1 },
    ];
    expect(candidateStepFiles(files).map((f) => f.path)).toEqual(["part.step"]);
  });

  it("writes numbers the way a person reads them", () => {
    expect(analyticPercent(0.857)).toBe("86%");
    expect(analyticPercent(null)).toBe("-");
    expect(parameterText(row({ parameters: { lx: 18.2345, hole_radius: 2.5 } }))).toBe("lx 18.2 · hole_radius 2.5");
    expect(yieldText(0, 6)).toBe("no part passed in 6 exact solves");
    expect(yieldText(2, 9)).toBe("1 certified part per 4.5 exact solves");
    expect(yieldText(3, 3)).toBe("1 certified part per 1 exact solve");
    expect(yieldText(0, 0)).toBe("no solves were run");
  });
});

describe("CandidatesResult", () => {
  it("lists every candidate in rank order with its verdict and numbers", () => {
    wrap(<CandidatesResult doc={DOC} />);
    const table = screen.getByRole("table", { name: "Candidates ranked against the brief" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(5);
    expect(within(rows[0] as HTMLElement).getByText("Current part")).toBeInTheDocument();
    expect(within(rows[0] as HTMLElement).getByText("passes")).toBeInTheDocument();
    expect(within(rows[0] as HTMLElement).getByText("3.075")).toBeInTheDocument();
    expect(within(rows[0] as HTMLElement).getByText("2.796")).toBeInTheDocument();
    expect(within(rows[1] as HTMLElement).getByText(/lx 18.2 · hole_radius 2.5/)).toBeInTheDocument();
    expect(within(rows[2] as HTMLElement).getByText("fails")).toBeInTheDocument();
    expect(within(rows[3] as HTMLElement).getByText("no matching face")).toBeInTheDocument();
    expect(within(rows[4] as HTMLElement).getByText("not run")).toBeInTheDocument();
  });

  it("shows how many load cycles each part takes when the brief asks for them", () => {
    const { unmount } = wrap(<CandidatesResult doc={DOC} />);
    expect(screen.queryByRole("columnheader", { name: "Load cycles" })).toBeNull();
    unmount();
    const load_cycles = { planned_cycles: 1e6, load_ratio: 0, bearable_mpa: 280, sn_curve: { ultimate_tensile_mpa: 470, source: "estimate" }, given: {} };
    const lives = [{ cycles_until_crack: null, never_cracks: true }, { cycles_until_crack: 3.4e6, never_cracks: false }];
    wrap(
      <CandidatesResult
        doc={{ ...DOC, requirement: { ...DOC.requirement, limit_mpa: 280, load_cycles }, candidates: DOC.candidates.map((c, i) => ({ ...c, ...lives[i] })) }}
      />,
    );
    expect(screen.getByRole("columnheader", { name: "Load cycles" })).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "No limit found" })).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "3.4 million" })).toBeInTheDocument();
  });

  it("says what the run found and what it cost", () => {
    wrap(<CandidatesResult doc={DOC} />);
    expect(screen.getByText("2 of 3")).toBeInTheDocument();
    expect(screen.getByText("9")).toBeInTheDocument();
    expect(screen.getByText("1 certified part per 4.5 exact solves")).toBeInTheDocument();
    expect(screen.getByText(/Candidates are compared at the mesh size/)).toBeInTheDocument();
  });

  it("gives the reason a candidate was not checked, and never a safety factor for it", async () => {
    wrap(<CandidatesResult doc={DOC} />);
    const rows = within(screen.getByRole("table")).getAllByRole("row").slice(1);
    const unmatched = rows[3] as HTMLElement;
    expect(within(unmatched).queryByRole("button", { name: "Use this part" })).not.toBeInTheDocument();
    await userEvent.click(within(unmatched).getByRole("button", { name: "Why" }));
    expect(screen.getByRole("list", { name: "Why lug" })).toHaveTextContent("no face on the x_max side");
  });

  it("flags a peak on a clamped or loaded face as mesh dependent", async () => {
    wrap(<CandidatesResult doc={DOC} />);
    const first = within(screen.getByRole("table")).getAllByRole("row")[1] as HTMLElement;
    await userEvent.click(within(first).getByRole("button", { name: "Why" }));
    expect(screen.getByText(/so the number depends on the mesh/)).toBeInTheDocument();
  });

  it("takes a candidate over with the brief applied and points to the check", async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("/capabilities/design.adopt_candidate_3d/invoke")) {
        return json({
          ok: true,
          capability: "design.adopt_candidate_3d",
          dry_run: false,
          result: { workspace_dir: "study_3d_holed-block-3d-s1-v000" },
          error_code: null,
          error_message: null,
          recovery_hint: null,
          allowed_next_actions: [],
          artifact_paths: [],
          receipt_sha256: null,
          wall_time_s: 0.1,
          budget: {},
        });
      }
      if (url.includes("/project") || url.includes("/jobs") || url.includes("/files") || url.includes("/session") || url.includes("/ledger")) return json({});
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    wrap(<CandidatesResult doc={DOC} />);
    const second = within(screen.getByRole("table")).getAllByRole("row")[2] as HTMLElement;
    await userEvent.click(within(second).getByRole("button", { name: "Use this part" }));
    expect(await screen.findByText(/Imported as study_3d_holed-block-3d-s1-v000 with your brief applied/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Check it on Certify" })).toHaveAttribute("href", "/p/certify");
    const call = (fetchMock.mock.calls as unknown as [string, RequestInit][]).find(([u]) => u.includes("adopt_candidate_3d/invoke"));
    expect(JSON.parse(String(call?.[1].body)).arguments).toEqual({
      candidate_id: "holed-block-3d-s1-v000",
      ranking_path: "study_3d/candidates_3d/ranking.json",
    });
  });

  it("shows the refusal of the server instead of pretending the part was taken over", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        json({ ok: false, capability: "x", dry_run: false, result: null, error_code: "INVALID_ARGUMENTS", error_message: "the ranking file was changed after it was made", recovery_hint: null, allowed_next_actions: [], artifact_paths: [], receipt_sha256: null, wall_time_s: 0, budget: {} }),
      ),
    );
    wrap(<CandidatesResult doc={DOC} />);
    const second = within(screen.getByRole("table")).getAllByRole("row")[2] as HTMLElement;
    await userEvent.click(within(second).getByRole("button", { name: "Use this part" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("the ranking file was changed");
    expect(screen.queryByText(/Imported as/)).not.toBeInTheDocument();
  });
});

describe("CandidatesSection", () => {
  const baseProject = (patch: Partial<Project> = {}): Project => ({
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
    rankings: [],
    ...patch,
  });
  const brief = { path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "present" as const, face_count: 2, material: "Structural steel S355", safety_factor_target: 1.5, mtime: 2 };
  const CAP = { name: "design.rank_candidates_3d", domain: "OPTIMIZE", summary: "", cost_class: "SOLVER_ORACLE", default_fem_solves: 3, tags: [], page: "design", description: "", epistemic_scope: "Each row is numerical agreement with the discrete FEM model.", idempotent: true, version: "1", input_schema: { type: "object", properties: {} } };

  const server = (project: Project, extra: (url: string, init?: RequestInit) => Response | null = () => null) =>
    vi.fn(async (url: string, init?: RequestInit) => {
      const custom = extra(url, init);
      if (custom) return custom;
      if (url.endsWith("/project")) return json(project);
      if (url.includes("/capabilities/design.rank_candidates_3d")) return json(CAP);
      if (url.includes("/files")) return json([{ path: "part.step", bytes: 10, mtime: 1 }, { path: "study_3d/candidates_3d/steps/a/v0.step", bytes: 10, mtime: 1 }]);
      if (url.includes("/session")) return json({ session_id: "s", snapshot: { metadata: { fem_solves_remaining: 10, fem_solves_used: 0, max_fem_solves: 10 } }, budget: {}, busy_job: null });
      if (url.endsWith("/jobs") && init?.method === "POST") return json({ id: "j1", capability: "design.rank_candidates_3d", state: "PENDING" });
      if (url.includes("/jobs/j1")) return json({ id: "j1", capability: "design.rank_candidates_3d", state: "RUNNING", dry_run: false, created_at: "", started_at: null, finished_at: null, exit_code: null, error: null, ok: null });
      if (url.includes("/jobs")) return json([]);
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });

  it("sends the person to Geometry when there is no brief to compare against", async () => {
    vi.stubGlobal("fetch", server(baseProject()));
    wrap(<CandidatesSection />);
    expect(await screen.findByText("State the supports and loads first")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Geometry" })).toHaveAttribute("href", "/p/geometry");
  });

  it("shows the cost before running and starts one job with exactly what the form says", async () => {
    const fetchMock = server(baseProject({ briefs: [brief] }));
    vi.stubGlobal("fetch", fetchMock);
    wrap(<CandidatesSection />);
    await screen.findByRole("button", { name: /Compare 5 candidates/ });
    expect(await screen.findByText(/about 20 exact solves, 10 left in this session/)).toBeInTheDocument();
    expect(screen.getByText(/more exact solves than this session has left/)).toBeInTheDocument();
    // the variants this feature wrote are not offered as STEP candidates
    expect(screen.getByRole("button", { name: "part.step" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /candidates_3d/ })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "part.step" }));
    await userEvent.click(screen.getByLabelText(/Also try the load turned up/));
    await userEvent.selectOptions(screen.getByLabelText("Rank by"), "safety_factor");
    // the STEP file makes six candidates
    await userEvent.click(screen.getByRole("button", { name: /Compare 6 candidates/ }));
    await waitFor(() => {
      const posts = (fetchMock.mock.calls as unknown as [string, RequestInit][]).filter(([u, i]) => u.endsWith("/jobs") && i?.method === "POST");
      expect(posts).toHaveLength(1);
      expect(JSON.parse(String((posts[0] as [string, RequestInit])[1].body))).toEqual({
        capability: "design.rank_candidates_3d",
        arguments: {
          workspace_dir: "study_3d",
          include_current: true,
          families: [
            { family: "parametric-holed-block", count: 2 },
            { family: "parametric-l-bracket", count: 2 },
          ],
          step_paths: ["part.step"],
          held_out: false,
          rank_by: "safety_factor",
          mesh_size_mm: 6,
          max_candidates: 16,
        },
        dry_run: false,
      });
    });
  });

  it("refuses more candidates than the cap before anything is sent", async () => {
    vi.stubGlobal("fetch", server(baseProject({ briefs: [brief] })));
    wrap(<CandidatesSection />);
    const lug = await screen.findByLabelText("Mounting lug variants");
    await userEvent.clear(lug);
    await userEvent.type(lug, "12");
    expect(await screen.findByText(/At most 16 candidates at a time/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Compare 17 candidates/ })).toBeDisabled();
  });

  it("opens an earlier ranking from the project without a new solve", async () => {
    const fetchMock = server(
      baseProject({ briefs: [brief], rankings: [{ path: "study_3d/candidates_3d/ranking.json", workspace: "study_3d", n_candidates: 5, certified_parts: 2, best_candidate_id: "current", receipt_sha256: "cd", mtime: 3 }] }),
      (url) => (url.includes("ranking.json") ? json({ ...DOC, ranking_path: undefined, csv_path: undefined }) : null),
    );
    vi.stubGlobal("fetch", fetchMock);
    wrap(<CandidatesSection />);
    await userEvent.click(await screen.findByRole("button", { name: "study_3d · 2 of 5 pass" }));
    expect(await screen.findByRole("table", { name: "Candidates ranked against the brief" })).toBeInTheDocument();
    expect((fetchMock.mock.calls as unknown as [string, RequestInit][]).some(([u, i]) => u.endsWith("/jobs") && i?.method === "POST")).toBe(false);
  });
});
