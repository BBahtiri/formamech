import type { ReactElement } from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BushingDesignResult } from "../components/BushingDesignResult";
import { BushingDesignRuns, designTargetText } from "../components/BushingDesignRuns";
import { originBadge, originText } from "../lib/runs";
import { geometryText, parseAdopted, parseDesign } from "../lib/bushingDesign";

const achieved = (f: number, k: number, eta: number | null) => ({
  frequency_hz: f,
  dynamic_stiffness_n_per_mm: k,
  loss_factor: eta,
  case: "radial_x",
  achieved_dynamic_stiffness_n_per_mm: k * 1.01,
  achieved_loss_factor: 0.1,
  stiffness_error_rel: 0.01,
  loss_factor_error_rel: eta === null ? null : 0.04,
});

const candidate = (id: string, verdict: string, over: Record<string, unknown> = {}) => ({
  candidate_id: id,
  stage: "verified",
  geometry: { inner_radius_mm: 15, outer_radius_mm: 20.9, length_mm: 51.8, void_half_angle_deg: 30 },
  wall_mm: 5.9,
  rubber_volume_mm3: 34000,
  compound: "bush1",
  scale: 0.74,
  scale_needed: 0.74,
  scale_bounds: [0.5, 1.4],
  shear_modulus_mpa_at_first_target: { storage: 1.5, loss: 0.13 },
  nominal_shear_strain: 0.017,
  in_calibrated_range: true,
  achieved: [achieved(5, 23000, 0.084), achieved(20, 24000, null)],
  stiffness_error_max_rel: 0.01,
  loss_factor_error_max_rel: 0.04,
  worst_error_over_window: 0.4,
  verdict,
  reasons: verdict === "PASS" ? [] : ["loss factor at 5 Hz: 0.070 against 0.084 (17 %, window 10 %)"],
  fem_shear_strain_peak: 0.19,
  fem_shear_strain_rms: 0.056,
  screening_agreement_rel: 0.0026,
  ...over,
});

const design = (over: Record<string, unknown> = {}) => ({
  schema: "formamech.bushing-hysteresis-design-v1",
  claim: {
    level: "numerical-design",
    statement: "3 of 3 verified candidates meet every target.",
    found_passing_design: true,
    cannot_test: ["The designed part has not been built or tested."],
    scope: "A numerical design.",
  },
  requirements: { amplitude_mm: 0.1, source: { source: "bundled_twin", bushing: "bush1" }, targets: [] },
  options: { stiffness_tolerance_rel: 0.05, loss_factor_tolerance_rel: 0.1, rank_by: "lowest_strain" },
  compounds: [
    {
      name: "bush1",
      source: { bushing: "bush1", specimen: "DYN1" },
      storage_modulus_mpa_at_mid_band: 2.09,
      loss_factor_at_mid_band: 0.127,
      mid_band_hz: 14,
      shear_strain_band: [0.004, 0.04],
      reference_geometry_assumed: true,
    },
  ],
  shortlist: [
    { compound: "bush1", kept: true, reason: "loss factor within reach", loss_factor_error_max_rel: 0.18, loss_factor_at_targets: [0.07] },
    { compound: "bush3", kept: false, reason: "the rubber has to change", loss_factor_error_max_rel: 0.42, loss_factor_at_targets: [0.2] },
  ],
  candidates: [candidate("c01", "PASS", { stage: "screen" }), candidate("c02", "FAIL", { stage: "refine" })],
  verified: [candidate("c11", "PASS"), candidate("c08", "NEAR_MISS")],
  best: candidate("c11", "PASS"),
  solver_check: { iterative_vs_direct_rel: 8e-11 },
  curves: {
    case: "radial_x",
    frequency_hz: [2, 10, 100],
    design_dynamic_stiffness_n_per_mm: [22000, 23500, 25000],
    design_loss_factor: [0.07, 0.09, 0.15],
    target_dynamic_stiffness_n_per_mm: [22500, 23600, 25100],
    target_loss_factor: [0.08, 0.1, 0.16],
  },
  loops: [
    {
      case: "radial_x",
      frequency_hz: 5,
      amplitude_mm: 0.1,
      target: { displacement_mm: [0.1, 0, -0.1, 0, 0.1], force_n: [2300, -200, -2300, 200, 2300] },
      design: { displacement_mm: [0.1, 0, -0.1, 0, 0.1], force_n: [2320, -190, -2320, 190, 2320] },
      target_loss_factor_given: true,
      energy_per_cycle_target_mj: 61,
      energy_per_cycle_design_mj: 57,
    },
  ],
  off_design_amplitude: [
    {
      amplitude_mm: 0.04,
      frequency_hz: 5,
      design_dynamic_stiffness_n_per_mm: 25400,
      design_loss_factor: 0.076,
      compound_in_range: true,
      target_dynamic_stiffness_n_per_mm: 26200,
      target_loss_factor: 0.084,
      target_in_range: true,
    },
    {
      amplitude_mm: 0.25,
      frequency_hz: 5,
      design_dynamic_stiffness_n_per_mm: 21000,
      design_loss_factor: 0.08,
      compound_in_range: false,
    },
  ],
  search: { n_evaluated: 15, n_verified: 3, n_skipped_for_time: 0, wall_time_s: 36 },
  design_path: "study_3d/bushing_design/design.json",
  receipt_sha256: "ab".repeat(32),
  ...over,
});

const wrap = (ui: ReactElement) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("hysteresis-to-part results", () => {
  it("parses a design defensively", () => {
    expect(parseDesign({ schema: "other" })).toBeNull();
    const d = parseDesign(design());
    expect(d?.best?.id).toBe("c11");
    expect(d?.verified).toHaveLength(2);
    expect(d?.curves?.targetK).toHaveLength(3);
    expect(d?.offDesign[1]?.inRange).toBe(false);
    expect(d?.shortlist[1]?.kept).toBe(false);
    expect(d?.best?.achieved[1]?.targetEta).toBeNull();
    const bare = parseDesign(design({ best: null, curves: null, verified: [], loops: [] }));
    expect(bare?.best).toBeNull();
    expect(bare?.curves).toBeNull();
  });

  it("flags a target curve that leaves its twin's calibrated band", () => {
    const flagged = { ...design().curves, target_in_range: [false, true, true] };
    expect(parseDesign(design({ curves: flagged }))?.curves?.targetOutside).toBe(true);
    expect(parseDesign(design())?.curves?.targetOutside).toBe(false);
    wrap(<BushingDesignResult result={design({ curves: flagged })} />);
    expect(screen.getByText(/target twin's physics part alone/)).toBeInTheDocument();
  });

  it("names a part by its dimensions", () => {
    expect(geometryText({ innerRadius: 15, outerRadius: 20.94, length: 51.75, voidHalfAngle: 0 })).toBe("15.0 / 20.9 mm, 51.8 mm long");
    expect(geometryText({ innerRadius: 15, outerRadius: 21, length: 40, voidHalfAngle: 30 })).toContain("voids ±30°");
  });

  it("shows the verdict, the scope, the verified parts and the compound reasons", () => {
    wrap(<BushingDesignResult result={design()} />);
    expect(screen.getByText("a verified part meets every target")).toBeTruthy();
    expect(screen.getByText("A numerical design.")).toBeTruthy();
    expect(screen.getByText("The designed part has not been built or tested.")).toBeTruthy();
    expect(screen.getAllByText("Make it the project's part")).toHaveLength(2);
    expect(screen.getByText("the rubber has to change")).toBeTruthy();
    expect(screen.getByText("outside calibrated range")).toBeTruthy();
    expect(screen.getByRole("img", { name: "Target and designed hysteresis loop" })).toBeTruthy();
    fireEvent.click(screen.getAllByText("Details")[1] as HTMLElement);
    expect(screen.getByText(/17 %, window 10 %/)).toBeTruthy();
  });

  it("says plainly when nothing meets the targets", () => {
    wrap(
      <BushingDesignResult
        result={design({
          claim: { level: "numerical-design", statement: "No verified candidate meets every target.", found_passing_design: false, cannot_test: [], scope: "" },
        })}
      />,
    );
    expect(screen.getByText("no verified part meets every target")).toBeTruthy();
  });

  it("shows a taken-over part with its card check and STEP", () => {
    const adopted = {
      schema: "formamech.bushing-design-adopted-v1",
      claim: { statement: "Designed bushing c11 (PASS) is now the project's part.", meets_targets: false, cannot_test: [] },
      design: { candidate: { candidate_id: "c11", compound: "bush1" } },
      geometry: {
        parameters: { inner_radius_mm: 15, outer_radius_mm: 20.9, length_mm: 51.8, void_half_angle_deg: 0 },
        card_check: {
          rows: [
            {
              case: "radial_x",
              frequency_hz: 5,
              target_dynamic_stiffness_n_per_mm: 23300,
              card_dynamic_stiffness_n_per_mm: 22770,
              stiffness_error_rel: -0.022,
              target_loss_factor: 0.084,
              card_loss_factor: 0.079,
              loss_factor_error_rel: -0.066,
            },
          ],
          within_targets: false,
          warning: "A Prony series cannot carry the rate-independent part of the damping.",
        },
        step: { written: true, path: "study_3d/geometry_3d/bushing_design.step", volume_difference_rel: 0.0115 },
        self_heating: { heat_power_w: 0.28, peak_temperature_rise_k: 0.27 },
      },
    };
    expect(parseAdopted({})).toBeNull();
    expect(parseAdopted(adopted)?.step.written).toBe(true);
    wrap(<BushingDesignResult result={design()} adoptedLatest={adopted} />);
    expect(screen.getByText("Taken over")).toBeTruthy();
    expect(screen.getByText("material card only close to the targets")).toBeTruthy();
    expect(screen.getByText(/rate-independent part of the damping/)).toBeTruthy();
    expect(screen.getByText("study_3d/geometry_3d/bushing_design.step")).toBeTruthy();
  });

  it("does not mark a candidate of another search as taken over", () => {
    const adopted = {
      schema: "formamech.bushing-design-adopted-v1",
      claim: {},
      data: { design_receipt_sha256: "cd".repeat(32) },
      design: { candidate: { candidate_id: "c11" } },
      geometry: {},
    };
    expect(parseAdopted(adopted)?.designReceipt).toBe("cd".repeat(32));
    wrap(<BushingDesignResult result={design()} adoptedLatest={adopted} />);
    expect(screen.queryByText("Taken over")).toBeNull();
  });
});

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

const AGENT_SHA = "c".repeat(64);
const OWN_SHA = "d".repeat(64);

const run = (sha: string, origin: string, client: Record<string, string> | null, at: string) => ({
  entry_sha256: sha,
  index: 3,
  timestamp_utc: at,
  capability: "design.bushing_for_hysteresis",
  session_id: "fm-agent-1",
  origin,
  client,
  arguments: { target_source: "bundled_twin", target_bushing: "bush1", outer_radius_range_mm: [18, 21] },
  receipt_sha256: "ab".repeat(32),
  artifact_paths: [],
  wall_time_s: 40,
  result_available: true,
});

describe("searches other clients of the project ran", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("names who ran a search and what it asked for", () => {
    expect(originText("agent", { kind: "mcp", name: "claude-code" })).toBe("an agent over MCP (claude-code)");
    expect(originBadge("agent", null)).toBe("Agent");
    expect(originBadge("cli", { kind: "cli" })).toBe("CLI");
    expect(originText("unrecorded", null)).toMatch(/did not record/);
    expect(designTargetText({ target_source: "bundled_twin", target_bushing: "bush2", length_range_mm: [30, 60] })).toBe(
      "like bush2, length 30–60 mm",
    );
    expect(designTargetText({ targets: [{}, {}] })).toBe("2 typed targets");
  });

  it("opens an agent's newest search and takes its candidate over with the search's receipt", async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes(`/runs/${AGENT_SHA}`)) {
        return json({
          ...run(AGENT_SHA, "agent", { kind: "mcp", name: "claude-code" }, "2026-12-17T17:42:00Z"),
          result_status: "verified",
          result: design({ design_path: "study_3d/bushing_design/runs/abababababababab.json" }),
        });
      }
      if (url.includes("/runs")) {
        return json({
          schema: "formamech.workbench-runs-v1",
          runs: [
            run(AGENT_SHA, "agent", { kind: "mcp", name: "claude-code" }, "2026-12-17T17:42:00Z"),
            run(OWN_SHA, "workbench", { kind: "workbench" }, "2026-12-17T16:00:00Z"),
          ],
        });
      }
      if (url.includes("/capabilities/design.adopt_bushing_design/invoke")) {
        return json({ ok: false, capability: "x", dry_run: false, result: null, error_code: "INVALID_ARGUMENTS", error_message: "stop here", recovery_hint: null, allowed_next_actions: [], artifact_paths: [], receipt_sha256: null, wall_time_s: 0, budget: {} }, 422);
      }
      if (url.includes("/project")) return json({ name: "p", root: "/work/p" });
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    wrap(<BushingDesignRuns />);
    const table = await screen.findByRole("table");
    expect(within(table).getByText("Agent · claude-code")).toBeTruthy();
    expect(within(table).getByText("Workbench")).toBeTruthy();
    expect(within(table).getAllByText("like bush1, outer radius 18–21 mm")).toHaveLength(2);
    expect(await screen.findByText(/Run by an agent over MCP \(claude-code\)/)).toBeTruthy();
    expect(screen.getByText("a verified part meets every target")).toBeTruthy();
    fireEvent.click(screen.getAllByText("Make it the project's part")[0] as HTMLElement);
    await waitFor(() =>
      expect((fetchMock.mock.calls as unknown as [string][]).some(([u]) => u.includes("adopt_bushing_design/invoke"))).toBe(true),
    );
    const call = (fetchMock.mock.calls as unknown as [string, RequestInit][]).find(([u]) => u.includes("adopt_bushing_design/invoke"));
    expect(JSON.parse(String(call?.[1].body)).arguments).toEqual({
      candidate_id: "c11",
      design_path: "study_3d/bushing_design/runs/abababababababab.json",
      design_receipt_sha256: "ab".repeat(32),
    });
    fireEvent.click(screen.getByRole("button", { name: /Hide the search/ }));
    expect(screen.queryByText("a verified part meets every target")).toBeNull();
  });

  it("withholds a kept result that no longer matches the ledger", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes(`/runs/${AGENT_SHA}`)) {
          return json({ ...run(AGENT_SHA, "agent", null, "2026-12-17T17:42:00Z"), result_status: "changed", result: null });
        }
        if (url.includes("/runs")) return json({ schema: "x", runs: [run(AGENT_SHA, "agent", null, "2026-12-17T17:42:00Z")] });
        return json({ name: "p", root: "/work/p" });
      }),
    );
    wrap(<BushingDesignRuns />);
    expect(await screen.findByText(/no longer matches the hash in the ledger/)).toBeTruthy();
  });

  it("says how to let an agent run the search when none has", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.includes("/runs") ? json({ schema: "x", runs: [] }) : json({ name: "p", root: "/work/p" }),
      ),
    );
    wrap(<BushingDesignRuns />);
    expect(await screen.findByText("formamech mcp serve --workspace /work/p")).toBeTruthy();
  });
});
