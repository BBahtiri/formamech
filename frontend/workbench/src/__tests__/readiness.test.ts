import { describe, expect, it } from "vitest";
import type { LedgerEntry, Lineage, LineageFile, LineageLedger, PartVerdict, Project, ProvNode } from "../api/types";
import { indexLineage } from "../lib/lineage";
import { readiness, releaseApproval, type Signoffs } from "../lib/readiness";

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

const sha = (c: string) => c.repeat(64);
const urn = (c: string) => `urn:sha256:${sha(c)}`;
const run = (n: number) => `urn:formamech:run:${n}`;
const HITL = "hitl-audit-ledger.jsonl";
const STEP = "bracket.step";
const CHECK = "bracket/certification_3d/part_check.json";
const CLOSURE = "bracket/certification_3d/contract_closure.json";

const entity = (c: string, path: string, kind: string, madeBy?: number): ProvNode => ({
  "@id": urn(c),
  "@type": "prov:Entity",
  label: { cad_file: "CAD file (STEP)", part_check: "part check" }[kind] ?? kind,
  atLocation: [path],
  "fm:sha256": sha(c),
  "fm:kind": kind,
  ...(madeBy === undefined ? {} : { wasGeneratedBy: run(madeBy) }),
});
const activity = (n: number, capability: string, used: string[], receipt: string): ProvNode => ({
  "@id": run(n),
  "@type": ["prov:Activity", "fm:CapabilityRun"],
  "fm:capability": capability,
  "fm:ledgerIndex": n,
  "fm:inputsDeclared": true,
  "fm:receiptSha256": sha(receipt),
  used: used.map(urn),
});
const signoff = (n: number, c: string, verdict = "APPROVED", subject = CLOSURE): ProvNode => ({
  "@id": `urn:formamech:audit:${n}`,
  "@type": ["prov:Activity", "fm:Signoff"],
  "fm:verdict": verdict,
  "fm:subject": subject,
  "fm:ledger": HITL,
  endedAtTime: `2026-12-22T10:00:0${n}Z`,
  wasAssociatedWith: "urn:formamech:reviewer:r1",
  used: [urn(c)],
});

/**
 * STEP a -> check #1 writes b -> closure #2 writes c. Each path's versions are newest first, and `onDisk` says which
 * one the project has now (the newest unless given; null when the file is gone).
 */
const lineage = (
  { step = ["a"], check = ["b"], closure = ["c"] }: { step?: string[]; check?: string[]; closure?: string[] },
  signoffs: ProvNode[],
  {
    onDisk = {},
    extra = [],
    writtenAgain = {},
  }: { onDisk?: Record<string, string | null>; extra?: ProvNode[]; writtenAgain?: Record<string, number[]> } = {},
) => {
  const row = (path: string, versions: string[]): LineageFile => {
    const disk = path in onDisk ? (onDisk[path] ?? null) : (versions[0] ?? null);
    return {
      path,
      kind: null,
      status: disk === null ? "missing" : "current",
      disk_sha256: disk && sha(disk),
      disk_bytes: 1,
      not_hashed: null,
      versions: versions.map((v) => ({
        sha256: sha(v), bytes: 1, tree: false, made_by: null, inputs: [], used_by: [], used_by_count: 0, signoffs: [],
      })),
      unhashed_runs: [],
    };
  };
  return indexLineage({
    files: [row(STEP, step), row(CHECK, check), row(CLOSURE, closure)],
    jsonld: {
      "@context": {},
      "@graph": [
        { "@id": "urn:formamech:reviewer:r1", "@type": ["prov:Agent"], label: "r1" },
        entity("a", STEP, "cad_file"),
        entity("b", CHECK, "part_check", 1),
        { ...entity("c", CLOSURE, "contract_closure", 2), writtenAgainBy: (writtenAgain["c"] ?? []).map(run) },
        activity(1, "certify.check_part_3d", ["a"], "1"),
        activity(2, "certify.close_contract_3d", ["b"], "2"),
        ...extra,
        ...signoffs,
      ],
    },
  } as unknown as Lineage);
};
const ledgers = (intact = true): LineageLedger[] => [
  { kind: "audit", path: HITL, entries: 1, chain_intact: intact, errors: [] },
];
const read = (ix: ReturnType<typeof lineage>): Signoffs => ({ ix, approval: releaseApproval(ix, ledgers()) });
const APPROVED = read(lineage({}, [signoff(1, "c")]));

describe("releaseApproval", () => {
  it("holds while the approved file and what it was made from are the copies in the project", () => {
    expect(releaseApproval(lineage({}, [signoff(1, "c")]), ledgers())).toMatchObject({
      path: CLOSURE,
      standing: "current",
      reviewer: "r1",
      ledgerIntact: true,
    });
    expect(releaseApproval(lineage({}, []), ledgers())).toBeNull();
  });

  it("no longer holds when an input of the approved file was replaced", () => {
    const a = releaseApproval(lineage({ step: ["e", "a"] }, [signoff(1, "c")]), ledgers());
    expect(a?.standing).toBe("inputs_changed");
    expect(a?.outdated.map((f) => f.label)).toEqual(["CAD file (STEP)"]);
  });

  it("does not carry over to a new version of the approved file, and is gone with it", () => {
    expect(releaseApproval(lineage({ closure: ["f", "c"] }, [signoff(1, "c")]), ledgers())?.standing).toBe("changed");
    const gone = lineage({}, [signoff(1, "c")], { onDisk: { [CLOSURE]: null } });
    expect(releaseApproval(gone, ledgers())?.standing).toBe("missing");
  });

  it("still holds when the part was only checked again with the same receipt", () => {
    const again = (receipt: string) =>
      lineage({ check: ["d", "b"] }, [signoff(1, "c")], {
        extra: [entity("d", CHECK, "part_check", 3), activity(3, "certify.check_part_3d", ["a"], receipt)],
      });
    expect(releaseApproval(again("1"), ledgers())?.standing).toBe("current");
    expect(releaseApproval(again("9"), ledgers())?.standing).toBe("inputs_changed");
  });

  it("holds for the same file made again from a new export of the same part", () => {
    // STEP e replaced a, the check has a new file with the same receipt, and closing arrived at the same bytes c.
    const again = (closed: boolean) => {
      const extra = [
        entity("e", STEP, "cad_file"),
        entity("d", CHECK, "part_check", 3),
        activity(3, "certify.check_part_3d", ["e"], "1"),
        activity(4, "certify.close_contract_3d", ["d"], "2"),
      ];
      const ix = lineage({ step: ["e", "a"], check: ["d", "b"] }, [signoff(1, "c")], { extra, writtenAgain: closed ? { c: [4] } : {} });
      return releaseApproval(ix, ledgers());
    };
    expect(again(true)).toMatchObject({ standing: "current", outdated: [] });
    expect(again(false)).toMatchObject({ standing: "current", outdated: [] });
  });

  it("takes the last decision about a file, whatever order the graph lists them in", () => {
    const rejected = [signoff(2, "c", "REJECTED_WITH_FEEDBACK"), signoff(1, "c")];
    expect(releaseApproval(lineage({}, rejected), ledgers())).toBeNull();
    const approvedAgain = [signoff(3, "c"), ...rejected];
    expect(releaseApproval(lineage({}, approvedAgain), ledgers())?.standing).toBe("current");
  });

  it("prefers an approval that still holds over a newer one that does not", () => {
    const ix = lineage({ step: ["e", "a"] }, [signoff(1, "e", "APPROVED", STEP), signoff(2, "c")], {
      extra: [entity("e", STEP, "cad_file")],
    });
    expect(releaseApproval(ix, ledgers())).toMatchObject({ path: STEP, standing: "current" });
  });

  it("compares a signed file that no run recorded by its own hash", () => {
    const ix = lineage({}, [signoff(1, "7", "APPROVED", "report.pdf")], {
      extra: [{ "@id": urn("7"), "@type": "prov:Entity", label: "report.pdf", "fm:sha256": sha("7") }],
    });
    expect(releaseApproval(ix, ledgers())).toMatchObject({ path: "report.pdf", standing: "unknown" });
    const at = (disk: string | null) => releaseApproval(ix, ledgers(), { path: "report.pdf", sha256: disk })?.standing;
    expect(at(sha("7"))).toBe("current");
    expect(at(sha("8"))).toBe("changed");
    expect(at(null)).toBe("missing");
  });
});

describe("readiness", () => {
  const full = project({
    geometry: [{ path: "a.step", kind: "step", bytes: 1 }],
    results: [{ path: "study_3d/results_3d/r.npz", mtime: 2 }],
  });

  it("is ready only when every required item is done", () => {
    const r = readiness(full, [entry()], true, null, APPROVED);
    expect(r.ready).toBe(true);
    expect(r.items.find((i) => i.id === "surrogate")?.state).toBe("todo");
  });

  it("an empty project is not ready and points to geometry first", () => {
    const r = readiness(project(), [], null);
    expect(r.ready).toBe(false);
    expect(r.items.filter((i) => i.state === "todo").map((i) => i.id)).toContain("geometry");
  });

  it("stale results and a broken ledger block the release", () => {
    const stale = readiness(project({ ...full, stale_results: ["study_3d/results_3d/r.npz"] }), [entry()], true, null, APPROVED);
    expect(stale.ready).toBe(false);
    expect(stale.items.find((i) => i.id === "analysis")?.state).toBe("warn");
    const broken = readiness(full, [entry()], false, null, APPROVED);
    expect(broken.ready).toBe(false);
    expect(broken.items.find((i) => i.id === "ledger")?.state).toBe("warn");
  });

  it("an unchecked ledger is a todo, not a failure", () => {
    expect(readiness(full, [entry()], null, null, APPROVED).items.find((i) => i.id === "ledger")?.state).toBe("todo");
  });

  it("the surrogate is optional", () => {
    const r = readiness(full, [entry()], true, null, APPROVED);
    expect(r.items.find((i) => i.id === "surrogate")?.required).toBe(false);
  });

  const signed = (signoffs: Signoffs, over: Partial<Project> = {}) =>
    readiness(project({ ...full, ...over }), [entry()], true, null, signoffs);
  const item = (r: ReturnType<typeof readiness>, id: string) => r.items.find((i) => i.id === id);

  it("names who approved which file", () => {
    expect(item(signed(APPROVED), "signoff")).toMatchObject({
      state: "done",
      detail: "r1 approved contract_closure.json, which has not changed since.",
    });
  });

  it("says what could not be compared behind an approval that holds", () => {
    const base = lineage({}, [signoff(1, "c")], {
      extra: [{ ...activity(2, "x.plugin", ["b"], "2"), "fm:inputsDeclared": false }],
    });
    const step = base.nodes.get(urn("a"));
    if (step?.type === "file") step.disk = "unknown";
    expect(item(signed(read(base)), "signoff")).toMatchObject({
      state: "done",
      detail:
        "r1 approved contract_closure.json, which has not changed since. 1 of the files it was made from could not be compared. A run it came from did not record which files it read.",
    });
  });

  it("an approval of an earlier version is not ready, and links to what changed", () => {
    const r = signed(read(lineage({ step: ["e", "a"] }, [signoff(1, "c")])));
    expect(r.ready).toBe(false);
    expect(item(r, "signoff")).toMatchObject({
      state: "warn",
      detail: "contract_closure.json was approved, but the CAD file (STEP) it was made from changed since.",
      trace: sha("c"),
    });
  });

  it("is never ready while the sign-offs are being read, unreadable, or in an altered ledger", () => {
    expect(item(signed(null), "signoff")?.state).toBe("todo");
    expect(item(signed("error"), "signoff")?.state).toBe("warn");
    const ix = lineage({}, [signoff(1, "c")]);
    const altered = signed({ ix, approval: releaseApproval(ix, ledgers(false)) });
    expect(altered.ready).toBe(false);
    expect(item(altered, "signoff")?.detail).toMatch(/was altered/);
  });

  describe("the part check", () => {
    const check = (workspace: string, verdict: PartVerdict | null) => ({
      path: `${workspace}/certification_3d/part_check.json`,
      workspace,
      verdict,
      receipt_sha256: null,
      mtime: 1,
    });
    const contract = (closed: boolean, workspace = "bracket") => ({
      path: `${workspace}/requirement_contract_3d.json`,
      workspace,
      title: "",
      revision: 1,
      requirement_count: 1,
      contract_sha256: "x",
      closed,
      mtime: 1,
    });

    it("is not asked for when the project has no part check and no contract", () => {
      expect(item(signed(APPROVED), "part-check")).toBeUndefined();
    });

    it.each([
      ["FAIL", "The last check of bracket fails."],
      ["NEAR_MISS", "The last check of bracket is a near miss."],
      ["UNPROVEN", "The last check of bracket could not tell whether it holds."],
      ["REFUSED", "The last check of bracket was refused."],
      [null, "The last check of bracket could not be read."],
    ] as const)("%s blocks the release even with an approval that holds", (verdict, detail) => {
      const r = signed(APPROVED, { part_checks: [check("bracket", verdict)], contracts: [contract(true)] });
      expect(item(r, "signoff")?.state).toBe("done");
      expect(item(r, "part-check")).toMatchObject({ state: "warn", detail, required: true });
      expect(r.ready).toBe(false);
    });

    it("passes with its contract closed", () => {
      const r = signed(APPROVED, { part_checks: [check("bracket", "PASS")], contracts: [contract(true)] });
      expect(item(r, "part-check")).toMatchObject({ state: "done", label: "Requirements proven" });
      expect(r.ready).toBe(true);
      expect(signed(APPROVED, { part_checks: [check("bracket", "PASS")] }).ready).toBe(true);
    });

    it("an open contract, or one without a check, is still to do", () => {
      const open = signed(APPROVED, { part_checks: [check("bracket", "PASS")], contracts: [contract(false)] });
      expect(item(open, "part-check")?.state).toBe("todo");
      expect(open.ready).toBe(false);
      expect(item(signed(APPROVED, { contracts: [contract(false)] }), "part-check")?.detail).toMatch(/No part check/);
    });

    it("a pass on an earlier part does not count for the new one", () => {
      const swapped = read(lineage({ step: ["e", "a"] }, [signoff(1, "c")]));
      const r = signed(swapped, { part_checks: [check("bracket", "PASS")], contracts: [contract(true)] });
      expect(item(r, "part-check")).toMatchObject({ state: "warn", trace: sha("b") });
      expect(item(r, "part-check")?.detail).toMatch(/passes, but the CAD file \(STEP\) it was made from changed since/);
    });

    it("a contract closed on an earlier check has to be closed again", () => {
      const rechecked = read(
        lineage({ step: ["e", "a"], check: ["d", "b"] }, [signoff(1, "c")], {
          extra: [
            entity("e", STEP, "cad_file"),
            entity("d", CHECK, "part_check", 3),
            activity(3, "certify.check_part_3d", ["e"], "9"),
          ],
        }),
      );
      const r = signed(rechecked, { part_checks: [check("bracket", "PASS")], contracts: [contract(true)] });
      expect(item(r, "part-check")).toMatchObject({ state: "warn", trace: sha("c") });
      expect(item(r, "part-check")?.detail).toMatch(/closed on an earlier check/);
    });

    it("looks at the approved part, not at a trial that was checked later", () => {
      const checks = [check("trial", "FAIL"), check("bracket", "PASS")];
      expect(signed(APPROVED, { part_checks: checks }).ready).toBe(true);
      const nothingSigned = signed(read(lineage({}, [])), { part_checks: checks });
      expect(item(nothingSigned, "part-check")?.detail).toBe("The last check of trial fails.");
    });
  });
});
