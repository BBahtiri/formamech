import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LedgerPanel } from "../components/LedgerPanel";
import { ReadinessCard } from "../components/ReadinessCard";
import { ReceiptVerify } from "../components/ReceiptVerify";
import { signoffArguments } from "../components/SignoffForm";
import type { Project } from "../api/types";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const entry = (index: number, capability: string, ok = true, extra: Record<string, unknown> = {}) => ({
  index,
  capability,
  ok,
  dry_run: false,
  error_code: ok ? null : "REFUSED",
  timestamp_utc: "2026-12-08T10:00:00Z",
  wall_time_s: 1.25,
  receipt_sha256: ok ? "ab".repeat(32) : null,
  entry_sha256: String(index).padStart(64, "c"),
  arguments: {},
  artifact_paths: [],
  ...extra,
});

const PROJECT: Project = {
  name: "p",
  root: "/p",
  created_at: null,
  geometry: [{ path: "a.step", kind: "step", bytes: 1 }],
  previews: [],
  results: [{ path: "study_3d/results_3d/r.npz", mtime: 2 }],
  stale_results: [],
  bundles: [],
  receipts: [],
  ledger: { serving: false, harness: true },
  legacy: { two_d: false, three_d: true },
  job_count: 0,
  next_action: { page: "certify", title: "", detail: "" },
};

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("signoffArguments", () => {
  const base = {
    path: "bundle/bundle.json",
    sha: "ab".repeat(32),
    reviewer: "betim",
    role: "LEAD_STRESS_ENGINEER",
    approved: true,
    note: "matches my check",
    handNote: "beam bending",
    handValue: "12.5",
    modelValue: "12.9",
    unit: "MPa",
  };

  it("builds a complete approval with the hand calculation", () => {
    const { args, problem } = signoffArguments(base);
    expect(problem).toBeNull();
    expect(args).toMatchObject({
      artifact_id: "bundle/bundle.json",
      approved: true,
      hand_calc_value: 12.5,
      model_predicted_value: 12.9,
      unit: "MPa",
    });
  });

  it("refuses an approval without the independent check, a rejection does not need it", () => {
    expect(signoffArguments({ ...base, handValue: "" }).problem).toMatch(/hand calculation/);
    expect(signoffArguments({ ...base, handNote: " " }).args).toBeNull();
    const rejected = signoffArguments({ ...base, approved: false, handNote: "", handValue: "", modelValue: "" });
    expect(rejected.problem).toBeNull();
    expect(rejected.args).not.toHaveProperty("hand_calc_value");
  });

  it("needs the file, the reviewer and a note", () => {
    expect(signoffArguments({ ...base, sha: "" }).problem).toMatch(/Choose the file/);
    expect(signoffArguments({ ...base, reviewer: "" }).problem).toMatch(/who is signing/);
    expect(signoffArguments({ ...base, note: "" }).problem).toMatch(/decision note/);
  });
});

describe("ReceiptVerify", () => {
  const receipt = { receipt_sha256: "x", claim_level: "NOT_VERIFIED" };
  const envelope = (verified: boolean, errors: string[]) =>
    json({
      ok: true,
      capability: "governance.verify_receipt",
      dry_run: false,
      result: { verified, errors },
      error_code: null,
      error_message: null,
      recovery_hint: null,
      allowed_next_actions: [],
      artifact_paths: [],
      receipt_sha256: null,
      wall_time_s: 0.01,
      budget: {},
    });

  it("shows a verified receipt", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => envelope(true, [])));
    wrap(<ReceiptVerify receipt={receipt} fileName="r.json" />);
    await userEvent.click(screen.getByRole("button", { name: "Verify receipt" }));
    expect(await screen.findByText("receipt verified")).toBeInTheDocument();
  });

  it("shows why a tampered receipt fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => envelope(false, ["receipt_sha256 mismatch: recorded a, computed b"])));
    wrap(<ReceiptVerify receipt={receipt} fileName="r.json" />);
    await userEvent.click(screen.getByRole("button", { name: "Verify receipt" }));
    expect(await screen.findByText("receipt does not match")).toBeInTheDocument();
    expect(screen.getByText(/receipt_sha256 mismatch/)).toBeInTheDocument();
  });

  it("sends the receipt object to the capability", async () => {
    const fetchMock = vi.fn(async () => envelope(true, []));
    vi.stubGlobal("fetch", fetchMock);
    wrap(<ReceiptVerify receipt={receipt} fileName="r.json" />);
    await userEvent.click(screen.getByRole("button", { name: "Verify receipt" }));
    await screen.findByText("receipt verified");
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    const call = calls[0];
    expect(call?.[0]).toContain("governance.verify_receipt/invoke");
    expect(JSON.parse(String(call?.[1].body))).toEqual({ arguments: { receipt }, dry_run: false });
  });
});

describe("LedgerPanel and ReadinessCard", () => {
  const entries = [
    entry(1, "cad.generate_sample_3d"),
    entry(2, "fem.solve_3d_solid"),
    entry(3, "surrogate.predict_parametric_3d", false),
  ];
  const mockServer = (verified: boolean) =>
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url.includes("/ledger/verify")) return json({ ok: verified, errors: verified ? [] : ["entry 2 hash mismatch"] });
      if (url.includes("/ledger")) return json({ total: entries.length, offset: 0, entries });
      if (url.endsWith("/project")) return json(PROJECT);
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });

  it("lists newest first, filters, and reports an intact chain", async () => {
    vi.stubGlobal("fetch", mockServer(true));
    wrap(<LedgerPanel />);
    expect(await screen.findByText(/hash chain intact, 3 entries/)).toBeInTheDocument();
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows[0]).toHaveTextContent("surrogate.predict_parametric_3d");
    await userEvent.type(screen.getByLabelText("Filter by capability"), "fem.");
    expect(screen.getAllByRole("row").slice(1)).toHaveLength(1);
    await userEvent.clear(screen.getByLabelText("Filter by capability"));
    await userEvent.click(screen.getByLabelText(/Only refusals/));
    expect(screen.getAllByRole("row").slice(1)).toHaveLength(1);
  });

  it("flags a broken chain loudly", async () => {
    vi.stubGlobal("fetch", mockServer(false));
    wrap(<LedgerPanel />);
    expect(await screen.findByText("hash chain broken")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("entry 2 hash mismatch");
  });

  it("lists chain restarts from older sessions without calling them broken", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/ledger/verify")) return json({ ok: true, errors: [], restarts: [3] });
        if (url.includes("/ledger")) return json({ total: entries.length, offset: 0, entries });
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<LedgerPanel />);
    expect(await screen.findByText(/hash chain intact, 3 entries/)).toBeInTheDocument();
    expect(screen.getByText(/started a new chain when another session opened this project \(at entry 3\)/)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  const lineage = (signoffs: unknown[]) => ({
    ledgers: [],
    files: [],
    jsonld: { "@context": {}, "@graph": signoffs },
  });
  const withLineage = (lin: () => Response, sha256: () => Response = () => json({}, 500)) => {
    const base = mockServer(true);
    return vi.fn(async (url: string, init?: RequestInit) =>
      url.includes("/ledger/lineage") ? lin() : url.includes("/project/sha256") ? sha256() : base(url, init),
    );
  };
  const REPORT = "ab".repeat(32);
  const SIGNED = [
    { "@id": `urn:sha256:${REPORT}`, "@type": "prov:Entity", label: "report.pdf", "fm:sha256": REPORT },
    { "@id": "urn:formamech:reviewer:r1", "@type": ["prov:Agent"], label: "r1" },
    {
      "@id": "urn:formamech:audit:1",
      "@type": ["prov:Activity", "fm:Signoff"],
      "fm:verdict": "APPROVED",
      "fm:subject": "report.pdf",
      wasAssociatedWith: "urn:formamech:reviewer:r1",
      used: [`urn:sha256:${REPORT}`],
    },
  ];

  it("is ready only when the approved file is the one in the project", async () => {
    let disk = "cd".repeat(32);
    vi.stubGlobal("fetch", withLineage(() => json(lineage(SIGNED)), () => json({ path: "report.pdf", sha256: disk, bytes: 1 })));
    const first = wrap(<ReadinessCard here="certify" />);
    await waitFor(() => expect(screen.getByTestId("ready-signoff")).toHaveTextContent("report.pdf changed after it was approved."));
    expect(screen.getByText("not ready yet")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "See what changed" })).toHaveAttribute(
      "href",
      `/p/certify?ledger=graph&trace=${REPORT}#audit-trail`,
    );
    first.unmount();
    disk = REPORT;
    wrap(<ReadinessCard here="certify" />);
    expect(await screen.findByText("ready to release")).toBeInTheDocument();
    expect(screen.getByTestId("ready-signoff")).toHaveTextContent("r1 approved report.pdf, which has not changed since.");
  });

  it("says when an approved file is gone or the sign-offs cannot be read", async () => {
    vi.stubGlobal("fetch", withLineage(() => json(lineage(SIGNED)), () => json({ detail: { code: "not_found", message: "" } }, 404)));
    const first = wrap(<ReadinessCard />);
    await waitFor(() => expect(screen.getByTestId("ready-signoff")).toHaveTextContent("report.pdf is not in the project."));
    first.unmount();
    vi.stubGlobal("fetch", withLineage(() => json({}, 500)));
    wrap(<ReadinessCard />);
    await waitFor(() => expect(screen.getByTestId("ready-signoff")).toHaveTextContent("The sign-offs could not be read."));
    expect(screen.getByText("not ready yet")).toBeInTheDocument();
  });

  it("readiness is not ready without a sign-off and links to certify", async () => {
    vi.stubGlobal("fetch", withLineage(() => json(lineage([]))));
    wrap(<ReadinessCard />);
    expect(await screen.findByText("not ready yet")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("ready-ledger")).toHaveTextContent("All 3 recorded calls verify."));
    await waitFor(() => expect(screen.getByTestId("ready-signoff")).toHaveTextContent("No approved sign-off recorded."));
    expect(screen.getByTestId("ready-geometry")).toHaveTextContent("Geometry is in the project.");
  });
});
