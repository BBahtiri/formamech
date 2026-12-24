import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CandidateRow, PreviewMesh, RankingDoc, ReshapeDoc } from "../api/types";
import { CandidatesResult } from "../components/CandidatesResult";
import { MovedFaces } from "../components/MovedFaces";
import { ReshapePart } from "../components/ReshapePart";
import { DesignPage } from "../pages/DesignPage";
import { faceColorCss, type FacePaint } from "../lib/faceRoles";

vi.mock("../components/FacePicker", () => ({
  default: ({ roles, onPick }: { roles: Record<string, FacePaint>; onPick: (tag: string | null) => void }) => (
    <div data-testid="face-picker" data-roles={JSON.stringify(roles)}>
      {["side", "end", "hole"].map((tag) => (
        <button key={tag} type="button" onClick={() => onPick(tag)}>
          pick {tag}
        </button>
      ))}
    </div>
  ),
}));

const json = (data: unknown) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });

const brief = (workspace: string) => ({ workspace, path: `${workspace}/design_brief_3d.json`, status: "present", material: "Aluminium 6061-T6", safety_factor_target: 1.5, face_count: 2, mtime: 1 });

const face = (face_tag: string, kind: string, normal_mm: number[]) => ({ face_tag, kind, normal_mm, area_mm2: 100, triangle_indices: [] });
const preview = {
  nodes_mm: [],
  triangles: [],
  geometry_id: "g",
  node_count: 0,
  cell_count: 0,
  face_groups: [face("side", "planar", [0, 0, 1]), face("end", "planar", [1, 0, 0]), face("hole", "cylindrical", [0, 0, 0])],
} as unknown as PreviewMesh;

function server(workspaces: string[]) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/project")) {
      return json({ name: "p", root: "/p", geometry: [], previews: workspaces.map((w) => ({ path: `${w}/geometry_3d/preview_3d.json`, mtime: 1 })), results: [], stale_results: [], bundles: [], receipts: [], briefs: workspaces.map(brief) });
    }
    if (url.includes("preview_3d.json")) return json(preview);
    if (url.includes("design_brief_3d.json")) return json({ geometry_id: "g", faces: [{ face_tag: "end", role: "clamped" }] });
    if (url.includes("/capabilities/design.reshape_part_3d")) {
      return json({ name: "design.reshape_part_3d", cost_class: "SOLVER_ORACLE", epistemic_scope: "Numerical agreement with the FEM model.", input_schema: { type: "object", properties: {} } });
    }
    if (url.includes("/session")) return json({ session_id: "s", snapshot: { metadata: { fem_solves_remaining: 40, fem_solves_used: 0, max_fem_solves: 40 } }, budget: {}, busy_job: null });
    if (url.includes("/files") || url.endsWith("/pages") || url.endsWith("/capabilities") || (url.endsWith("/jobs") && init?.method !== "POST")) return json([]);
    if (url.includes("/capabilities/")) return json({ name: "other", cost_class: "READ", epistemic_scope: "", input_schema: { type: "object", properties: {} } });
    return json({ id: "j1", capability: "design.reshape_part_3d", state: "RUNNING", dry_run: false, created_at: "", started_at: null, finished_at: null, exit_code: null, error: null, ok: null });
  });
}

const sent = (mock: ReturnType<typeof server>) =>
  (mock.mock.calls as unknown as [string, RequestInit | undefined][])
    .filter(([url, init]) => url.endsWith("/jobs") && init?.method === "POST")
    .map(([, init]) => JSON.parse(String(init?.body)));

const wrap = (node: React.ReactNode, at = "/") =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[at]}>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe("ReshapePart", () => {
  it("asks for the supports and loads first", async () => {
    vi.stubGlobal("fetch", server([]));
    wrap(<ReshapePart />);
    expect(await screen.findByText("State the supports and loads first")).toBeInTheDocument();
  });

  it("starts one job, and leaves out what is chosen for you", async () => {
    const mock = server(["plate"]);
    vi.stubGlobal("fetch", mock);
    wrap(<ReshapePart />);
    await userEvent.click(await screen.findByRole("button", { name: "Reshape the part" }));
    await waitFor(() => expect(sent(mock)).toHaveLength(1));
    expect(sent(mock)[0]).toEqual({ capability: "design.reshape_part_3d", arguments: { workspace_dir: "plate" }, dry_run: false });
  });

  it("opens from a link with the goal and the part chosen", async () => {
    vi.stubGlobal("fetch", server(["plate", "arm"]));
    wrap(<DesignPage />, "/p/design?goal=design.reshape_part_3d&part=arm");
    expect(await screen.findByRole("button", { name: /^Reshape a part/, pressed: true })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Reshape the part" })).toBeInTheDocument();
    expect(screen.getAllByLabelText("Part")[0]).toHaveValue("arm");
    await userEvent.click(screen.getByRole("button", { name: /^Create an exact CAD part/ }));
    expect(screen.getByRole("button", { name: /^Reshape a part/ })).toHaveAttribute("aria-pressed", "false");
  });

  it("keeps the faces that you tick or click, for each part on its own", async () => {
    const mock = server(["plate", "arm"]);
    vi.stubGlobal("fetch", mock);
    wrap(<ReshapePart />);
    await userEvent.click(await screen.findByText("Faces that stay where they are"));
    const side = await screen.findByRole("checkbox", { name: /side/ });
    // A clamped face stays anyway, and a hole cannot move.
    expect(screen.queryByRole("checkbox", { name: /end|hole/ })).not.toBeInTheDocument();
    await userEvent.click(await screen.findByText("pick side"));
    await userEvent.click(screen.getByText("pick end"));
    await userEvent.click(screen.getByText("pick hole"));
    expect(side).toBeChecked();
    expect(JSON.parse(screen.getByTestId("face-picker").dataset.roles ?? "")).toEqual({ end: "clamped", side: "kept" });
    expect(screen.getByText(/: 1 chosen/)).toBeInTheDocument();

    await userEvent.click(screen.getByLabelText(/Walls may get thinner/));
    await userEvent.click(screen.getByLabelText("Keep the outer dimensions"));
    expect(screen.getByText(/Only steps and recesses/)).toBeInTheDocument();
    const most = screen.getByLabelText("Furthest a face may move (mm)");
    await userEvent.type(most, "0");
    expect(screen.getByRole("button", { name: "Reshape the part" })).toBeDisabled();
    await userEvent.type(most, ".5");
    await userEvent.click(screen.getByRole("button", { name: "Reshape the part" }));
    await waitFor(() => expect(sent(mock)).toHaveLength(1));
    expect(sent(mock)[0].arguments).toEqual({ workspace_dir: "plate", keep_faces: ["side"], may_thin: false, keep_outside: true, max_move_mm: 0.5 });

    await userEvent.selectOptions(screen.getByLabelText("Part"), "arm");
    expect(await screen.findByRole("checkbox", { name: /side/ })).not.toBeChecked();
  });
});

describe("MovedFaces", () => {
  const doc: ReshapeDoc = {
    workspace_dir: "plate",
    geometry_id: "g",
    safety_factor_target: 1.5,
    safety_factor_found_now: 1.16,
    search_solves: 14,
    notes: ["With these faces the part gets to about 1.8 as its safety factor"],
    faces: [
      { face: "side", normal: [0, 0, 1], behind_mm: 8, inwards_mm: 1.8, outwards_mm: 3.6 },
      { face: "top", normal: [0, 1, 0], behind_mm: 20, inwards_mm: 4, outwards_mm: 9 },
    ],
    left_out: { end: "it is held, loaded or to be kept" },
    versions: [
      { candidate_id: "reshaped-1", aim: 1, expected_safety_factor: 1.52, volume_change_pct: 4, moves: [{ face: "side", by_mm: 1.2 }] },
      { candidate_id: "reshaped-2", aim: 1.15, expected_safety_factor: 1.8, volume_change_pct: 9, moves: [{ face: "side", by_mm: -0.4 }] },
    ],
  };
  const rows = [
    { candidate_id: "reshaped-1", label: "4% heavier" },
    { candidate_id: "reshaped-2", label: "9% heavier" },
  ] as CandidateRow[];

  it("says how far each face moves in every version, and why the others stay", async () => {
    vi.stubGlobal("fetch", server(["plate"]));
    wrap(<MovedFaces doc={doc} candidates={rows} />);
    const table = screen.getByRole("table", { name: "How far each face moves" });
    expect(within(table).getByRole("row", { name: "side faces +z 8 +1.2 −0.4" })).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: "9% heavier (mm)" })).toBeInTheDocument();
    expect(screen.getByText("2 faces stay in every version")).toBeInTheDocument();
    expect(screen.getByText(/it is held, loaded or to be kept/)).toBeInTheDocument();
    expect(screen.getByText("With these faces the part gets to about 1.8 as its safety factor.")).toBeInTheDocument();
  });

  it("paints the faces of the version that you choose", async () => {
    vi.stubGlobal("fetch", server(["plate"]));
    wrap(<MovedFaces doc={doc} candidates={rows} />);
    const painted = async () => JSON.parse((await screen.findByTestId("face-picker")).dataset.roles ?? "");
    expect(await painted()).toEqual({ side: "outwards" });
    await userEvent.click(screen.getByRole("button", { name: "9% heavier" }));
    expect(await painted()).toEqual({ side: "inwards" });
    expect(faceColorCss("clamped")).toBe("rgb(64,140,242)");
  });

  it("shows no picture of a part that has changed since", async () => {
    const mock = server(["plate"]);
    vi.stubGlobal("fetch", mock);
    wrap(<MovedFaces doc={{ ...doc, geometry_id: "older" }} candidates={rows} />);
    await waitFor(() => expect(mock.mock.calls.some(([url]) => url.includes("preview_3d.json"))).toBe(true));
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.queryByTestId("face-picker")).not.toBeInTheDocument();
  });

  it("is part of the ranking, where a version says how many faces moved", () => {
    vi.stubGlobal("fetch", server(["plate"]));
    const row = { candidate_id: "reshaped-1", label: "4% heavier", source: "step", verdict: "PASS", rank: 1, parameters: { moved_faces: 1 }, reasons: [], warnings: [], face_kind_counts: {}, safety_factor: 1.55, held_out_min_sf: 1.5, mass_g: 100, sf_per_cm3: 0.1, analytic_face_ratio: 1, n_faces: 12 } as unknown as CandidateRow;
    const ranking = { rank_by: "lightest", held_out: true, candidates: [row], summary: { n_candidates: 1, verdict_counts: {}, fem_solves: 3, certified_parts: 1, solves_per_certified_part: 3, best_candidate_id: "reshaped-1", held_out_run: true }, requirement: { safety_factor_target: 1.5 }, warnings: [], receipt_sha256: "ab", reshape: doc } as unknown as RankingDoc;
    wrap(<CandidatesResult doc={ranking} />);
    expect(screen.getByText("your part with 1 face moved")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "How far each face moves" })).toBeInTheDocument();
  });
});
