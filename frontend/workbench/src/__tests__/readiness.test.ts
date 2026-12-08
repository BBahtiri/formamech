import { describe, expect, it } from "vitest";
import type { LedgerEntry, Project } from "../api/types";
import { hasApprovedSignoff, readiness } from "../lib/readiness";

const project = (over: Partial<Project> = {}): Project => ({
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
  legacy: { two_d: false, three_d: false },
  job_count: 0,
  next_action: { page: "geometry", title: "", detail: "" },
  ...over,
});

const entry = (over: Partial<LedgerEntry> = {}): LedgerEntry => ({
  index: 1,
  capability: "x",
  ok: true,
  dry_run: false,
  error_code: null,
  timestamp_utc: "2026-01-01T00:00:00Z",
  wall_time_s: 1,
  receipt_sha256: null,
  entry_sha256: "a",
  arguments: {},
  artifact_paths: [],
  ...over,
});

const signoff = (approved: boolean, over: Partial<LedgerEntry> = {}) =>
  entry({ capability: "governance.record_hitl_signoff", arguments: { approved }, ...over });

describe("hasApprovedSignoff", () => {
  it("needs a successful, non-dry-run approval", () => {
    expect(hasApprovedSignoff([signoff(true)])).toBe(true);
    expect(hasApprovedSignoff([signoff(false)])).toBe(false);
    expect(hasApprovedSignoff([signoff(true, { ok: false })])).toBe(false);
    expect(hasApprovedSignoff([signoff(true, { dry_run: true })])).toBe(false);
    expect(hasApprovedSignoff([])).toBe(false);
  });
});

describe("readiness", () => {
  const full = project({
    geometry: [{ path: "a.step", kind: "step", bytes: 1 }],
    results: [{ path: "study_3d/results_3d/r.npz", mtime: 2 }],
  });

  it("is ready only when every required item is done", () => {
    const r = readiness(full, [signoff(true)], true);
    expect(r.ready).toBe(true);
    expect(r.items.find((i) => i.id === "surrogate")?.state).toBe("todo");
  });

  it("an empty project is not ready and points to geometry first", () => {
    const r = readiness(project(), [], null);
    expect(r.ready).toBe(false);
    expect(r.items.filter((i) => i.state === "todo").map((i) => i.id)).toContain("geometry");
  });

  it("stale results and a broken ledger block the release", () => {
    const stale = readiness(project({ ...full, stale_results: ["study_3d/results_3d/r.npz"] }), [signoff(true)], true);
    expect(stale.ready).toBe(false);
    expect(stale.items.find((i) => i.id === "analysis")?.state).toBe("warn");
    const broken = readiness(full, [signoff(true)], false);
    expect(broken.ready).toBe(false);
    expect(broken.items.find((i) => i.id === "ledger")?.state).toBe("warn");
  });

  it("an unchecked ledger is a todo, not a failure", () => {
    expect(readiness(full, [signoff(true)], null).items.find((i) => i.id === "ledger")?.state).toBe("todo");
  });

  it("the surrogate is optional", () => {
    const r = readiness(full, [signoff(true)], true);
    expect(r.items.find((i) => i.id === "surrogate")?.required).toBe(false);
  });
});
