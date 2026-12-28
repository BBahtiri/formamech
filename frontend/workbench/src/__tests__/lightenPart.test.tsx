import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CandidateRow, LightenDoc, RankingDoc } from "../api/types";
import { CandidatesResult } from "../components/CandidatesResult";
import { LightenPart } from "../components/LightenPart";
import { PocketPictures, pocketPath } from "../components/PocketPictures";

const json = (data: unknown) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });

const brief = {
  workspace: "plate",
  path: "plate/design_brief_3d.json",
  status: "present",
  material: "Aluminium 6061-T6",
  safety_factor_target: 1.5,
  n_clamped: 2,
  n_loaded: 1,
  geometry_id: "g",
};

const sent = (mock: ReturnType<typeof server>) =>
  (mock.mock.calls as unknown as [string, RequestInit | undefined][])
    .filter(([url, init]) => url.endsWith("/jobs") && init?.method === "POST")
    .map(([, init]) => JSON.parse(String(init?.body)));

function server(briefs: unknown[]) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/project")) return json({ name: "p", root: "/p", geometry: [], previews: [], results: [], stale_results: [], bundles: [], receipts: [], briefs });
    if (url.includes("/capabilities/design.lighten_part_3d")) {
      return json({ name: "design.lighten_part_3d", cost_class: "SOLVER_ORACLE", epistemic_scope: "Numerical agreement with the FEM model.", input_schema: { type: "object", properties: {} } });
    }
    if (url.includes("/session")) return json({ session_id: "s", snapshot: { metadata: { fem_solves_remaining: 10, fem_solves_used: 0, max_fem_solves: 10 } }, budget: {}, busy_job: null });
    if (url.includes("/files") || url.endsWith("/jobs") && init?.method !== "POST") return json([]);
    return json({ id: "j1", capability: "design.lighten_part_3d", state: "RUNNING", dry_run: false, created_at: "", started_at: null, finished_at: null, exit_code: null, error: null, ok: null });
  });
}

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe("LightenPart", () => {
  it("asks for the supports and loads first", async () => {
    vi.stubGlobal("fetch", server([]));
    wrap(<LightenPart />);
    expect(await screen.findByText("State the supports and loads first")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Geometry" })).toHaveAttribute("href", "/p/geometry");
  });

  it("starts one job on the part of the brief, and leaves out what is chosen for you", async () => {
    const mock = server([brief]);
    vi.stubGlobal("fetch", mock);
    wrap(<LightenPart />);
    await userEvent.click(await screen.findByRole("button", { name: "Lighten the part" }));
    await waitFor(() => expect(sent(mock)).toHaveLength(1));
    expect(sent(mock)[0]).toEqual({
      capability: "design.lighten_part_3d",
      arguments: { workspace_dir: "plate", reductions_pct: [10, 20, 30, 40] },
      dry_run: false,
    });
  });

  it("sends the versions, the wall and the cutter that you choose", async () => {
    const mock = server([{ ...brief, workspace: "other" }, brief]);
    vi.stubGlobal("fetch", mock);
    wrap(<LightenPart />);
    await userEvent.selectOptions(await screen.findByLabelText("Part"), "plate");
    for (const name of ["10 %", "20 %", "30 %", "50 %"]) await userEvent.click(screen.getByRole("button", { name }));
    expect(await screen.findByText("3 parts to check, about 15 exact solves, 10 left in this session")).toBeInTheDocument();
    expect(screen.getByText(/more exact solves than this session has left/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Thinnest wall that stays (mm)"), "5");
    const radius = screen.getByLabelText("Cutter radius (mm)");
    const go = screen.getByRole("button", { name: "Lighten the part" });
    await userEvent.type(radius, "0");
    expect(go).toBeDisabled();
    await userEvent.clear(radius);
    await userEvent.type(radius, "4");
    await userEvent.click(go);
    await waitFor(() => expect(sent(mock)).toHaveLength(1));
    expect(sent(mock)[0].arguments).toEqual({ workspace_dir: "plate", reductions_pct: [40, 50], min_wall_mm: 5, cutter_radius_mm: 4 });
  });

  it("needs at least one version", async () => {
    vi.stubGlobal("fetch", server([brief]));
    wrap(<LightenPart />);
    await screen.findByRole("button", { name: "Lighten the part" });
    for (const name of ["10 %", "20 %", "30 %", "40 %"]) await userEvent.click(screen.getByRole("button", { name }));
    expect(screen.getByRole("button", { name: "Lighten the part" })).toBeDisabled();
  });
});

describe("PocketPictures", () => {
  const slot = [
    { to: [30, 4], arc: true },
    { to: [10, 4], arc: false },
    { to: [10, 12], arc: true },
    { to: [30, 12], arc: false },
  ] as LightenDoc["versions"][number]["pockets"][number]["outline_mm"];
  const doc: LightenDoc = {
    min_wall_mm: 3.6,
    cutter_radius_mm: 4,
    removable_pct: 60,
    search_solves: 20,
    notes: ["80% less is more than pockets with these walls can take"],
    walls: [{ axis: "z", faces: ["face-0006", "face-0005"], thickness_mm: 8, outline_mm: [[[0, 0], [40, 0], [40, 16], [0, 16]]] }],
    versions: [{ candidate_id: "lighter-20", asked_pct: 20, removed_pct: 19.4, times_softer: 1.345, pockets: [{ wall: 0, depth_mm: 8, area_mm2: 210, outline_mm: slot }] }],
  };

  it("draws a pocket with round corners, seen with the second axis up", () => {
    expect(pocketPath(slot, 4)).toBe("M30 -12A4 4 0 0 0 30 -4L10 -4A4 4 0 0 0 10 -12L30 -12Z");
    expect(pocketPath([], 4)).toBe("");
  });

  it("is part of the ranking, where a version says how many pockets it has", () => {
    const row = { candidate_id: "lighter-20", label: "19% lighter", source: "step", verdict: "PASS", rank: 1, parameters: { pockets: 1 }, reasons: [], warnings: [], face_kind_counts: {} } as unknown as CandidateRow;
    const ranking = { rank_by: "lightest", held_out: true, candidates: [{ ...row, safety_factor: 2, held_out_min_sf: 1.8, mass_g: 100, sf_per_cm3: 0.1, analytic_face_ratio: 1, n_faces: 12 }], summary: { n_candidates: 1, verdict_counts: {}, fem_solves: 3, certified_parts: 1, solves_per_certified_part: 3, best_candidate_id: "lighter-20", held_out_run: true }, requirement: { safety_factor_target: 1.5 }, warnings: [], receipt_sha256: "ab", lighten: doc } as unknown as RankingDoc;
    wrap(<CandidatesResult doc={ranking} />);
    expect(screen.getByText("your part with 1 pocket")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "19% lighter: 1 pocket through the 8 mm wall" })).toBeInTheDocument();
  });

  it("says nothing about the stiffness of a version that was not solved", () => {
    const [version] = doc.versions;
    const unsolved = { ...doc, versions: [{ ...version!, times_softer: undefined }] };
    render(<PocketPictures doc={unsolved} candidates={[{ candidate_id: "lighter-20", label: "19% lighter" } as CandidateRow]} />);
    expect(screen.getByRole("img", { name: "19% lighter: 1 pocket through the 8 mm wall" })).toBeInTheDocument();
    expect(screen.queryByText(/times as far/)).not.toBeInTheDocument();
  });

  it("says what was cut into every version, and what could not be", () => {
    render(<PocketPictures doc={doc} candidates={[{ candidate_id: "lighter-20", label: "19% lighter" } as CandidateRow]} />);
    expect(screen.getByRole("img", { name: "19% lighter: 1 pocket through the 8 mm wall" })).toBeInTheDocument();
    expect(screen.getByText(/gives way about 1.3 times as far/)).toBeInTheDocument();
    expect(screen.getByText(/seen along z \(x to the right, y up\)/)).toBeInTheDocument();
    expect(screen.getByText("80% less is more than pockets with these walls can take.")).toBeInTheDocument();
  });
});
