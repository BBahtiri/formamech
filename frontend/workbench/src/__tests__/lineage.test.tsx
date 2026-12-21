import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Lineage, LineageRun } from "../api/types";
import { LedgerPanel } from "../components/LedgerPanel";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const run = (index: number, capability: string): LineageRun => ({
  entry_sha256: String(index).padStart(64, "c"),
  index,
  capability,
  timestamp_utc: "2026-12-21T10:00:00Z",
  ok: true,
  client: "workbench",
  receipt_sha256: null,
});

const A = "a".repeat(64);
const B = "b".repeat(64);
const M = "d".repeat(64);

const LINEAGE: Lineage = {
  schema: "formamech.lineage-v1",
  summary: {
    runs: 4,
    runs_with_file_hashes: 3,
    file_versions: 3,
    files: 2,
    files_listed: 2,
    audit_events: 1,
    signoffs: 1,
    changed_outside_a_run: 1,
  },
  ledgers: [
    { kind: "harness", path: ".formamech-agent/ledger.jsonl", entries: 4, chain_intact: true, errors: [] },
    { kind: "audit", path: "hitl-audit-ledger.jsonl", entries: 1, chain_intact: true, errors: [] },
  ],
  files: [
    {
      path: "study_3d/geometry_3d/preview_3d.json",
      kind: "part_mesh",
      status: "current",
      disk_sha256: B,
      disk_bytes: 2048,
      not_hashed: null,
      versions: [
        {
          sha256: B,
          bytes: 2048,
          tree: false,
          made_by: run(3, "cad.generate_sample_3d"),
          inputs: [],
          used_by: [run(4, "certify.check_part_3d")],
          used_by_count: 1,
          signoffs: [
            {
              verdict: "APPROVED",
              reviewer_id: "betim",
              reviewer_role: "LEAD_STRESS_ENGINEER",
              artifact_id: "part",
              timestamp_utc: "2026-12-21T11:00:00Z",
              signature_sha256: "f".repeat(64),
            },
          ],
        },
        { sha256: A, bytes: 1024, tree: false, made_by: run(1, "cad.generate_sample_3d"), inputs: [], used_by: [], used_by_count: 0, signoffs: [] },
      ],
      unhashed_runs: [],
    },
    {
      path: "study_3d/results_3d/latest_fem_3d.npz",
      kind: "fem_result_3d",
      status: "changed_outside_a_run",
      disk_sha256: "e".repeat(64),
      disk_bytes: 9,
      not_hashed: null,
      versions: [
        {
          sha256: M,
          bytes: 8,
          tree: false,
          made_by: run(2, "fem.solve_3d_solid"),
          inputs: [{ path: "study_3d/geometry_3d/preview_3d.json", sha256: A, kind: "part_mesh" }],
          used_by: [],
          used_by_count: 0,
          signoffs: [],
        },
      ],
      unhashed_runs: [],
    },
  ],
  jsonld: { "@context": {}, "@graph": [] },
  scope: "Lineage records which run wrote which bytes and what it read.",
};

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("file lineage in the ledger panel", () => {
  const server = () =>
    vi.fn(async (url: string) => {
      if (url.includes("/ledger/verify")) return json({ ok: true, errors: [] });
      if (url.includes("/ledger/lineage")) return json(LINEAGE);
      if (url.includes("/ledger"))
        return json({
          total: 1,
          offset: 0,
          entries: [
            {
              index: 1,
              capability: "cad.generate_sample_3d",
              ok: true,
              dry_run: false,
              error_code: null,
              timestamp_utc: "2026-12-21T10:00:00Z",
              wall_time_s: 1,
              receipt_sha256: null,
              entry_sha256: "c".repeat(64),
              arguments: {},
              artifact_paths: [],
            },
          ],
        });
      throw new Error(`unexpected ${url}`);
    });

  it("shows each file's state on disk, its versions, inputs and sign-off", async () => {
    vi.stubGlobal("fetch", server());
    wrap(<LedgerPanel />);
    await screen.findByText(/hash chain intact/);
    await userEvent.click(screen.getByRole("tab", { name: "File lineage" }));
    expect(await screen.findByText("session ledger intact")).toBeInTheDocument();
    expect(screen.getByText("hitl-audit-ledger.jsonl intact")).toBeInTheDocument();
    expect(screen.getByText(/1 older runs recorded paths without hashes/)).toBeInTheDocument();

    const rows = screen.getAllByRole("row").slice(1);
    expect(within(rows[0]!).getByText("matches the ledger")).toBeInTheDocument();
    expect(within(rows[0]!).getByText("signed off")).toBeInTheDocument();
    expect(within(rows[1]!).getByText("changed outside a run")).toBeInTheDocument();

    // A result whose file no run wrote says so, with the input version it was made from.
    await userEvent.click(screen.getByRole("button", { name: "study_3d/results_3d/latest_fem_3d.npz" }));
    expect(screen.getByText(/which no run wrote/)).toBeInTheDocument();
    expect(screen.getByText(`@${A.slice(0, 12)}`)).toBeInTheDocument();
    for (const link of screen.getAllByRole("link", { name: "fem.solve_3d_solid" }))
      expect(link.getAttribute("href")).toBe("/c/fem.solve_3d_solid");

    await userEvent.click(screen.getByLabelText(/Only files that differ/));
    expect(screen.getAllByRole("button", { name: /study_3d/ })).toHaveLength(1);
  });

  it("opens the version history with the sign-off and the run that read it", async () => {
    vi.stubGlobal("fetch", server());
    wrap(<LedgerPanel />);
    await screen.findByText(/hash chain intact/);
    await userEvent.click(screen.getByRole("tab", { name: "File lineage" }));
    await userEvent.click(await screen.findByRole("button", { name: "study_3d/geometry_3d/preview_3d.json" }));
    expect(screen.getByText("latest")).toBeInTheDocument();
    expect(screen.getByText("on disk")).toBeInTheDocument();
    expect(screen.getByText(/by betim \(lead stress engineer\)/)).toBeInTheDocument();
    expect(screen.getByText(/Read by 1 run/)).toBeInTheDocument();
  });
});
