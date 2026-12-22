import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Lineage, LineageFile, LineageStatus, ProvNode } from "../api/types";
import { LedgerPanel } from "../components/LedgerPanel";
import { SignoffForm } from "../components/SignoffForm";
import {
  defaultTarget,
  edgesBetween,
  indexLineage,
  originOf,
  resolveTarget,
  traceFrom,
  traceHref,
  usesOf,
  type FileNode,
} from "../lib/lineage";
import { edgePath, placeTrace } from "../lib/lineageLayout";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const sha = (c: string) => c.repeat(64);
const file = (c: string) => `urn:sha256:${sha(c)}`;
const run = (n: number) => `urn:formamech:run:${n}`;

const entity = (c: string, path: string, label: string, extra: Partial<ProvNode> = {}): ProvNode => ({
  "@id": file(c),
  "@type": "prov:Entity",
  label,
  atLocation: [path],
  "fm:sha256": sha(c),
  "fm:bytes": 100,
  ...extra,
});
const activity = (n: number, capability: string, used: string[], extra: Partial<ProvNode> = {}): ProvNode => ({
  "@id": run(n),
  "@type": ["prov:Activity", "fm:CapabilityRun"],
  label: capability,
  "fm:capability": capability,
  "fm:ledgerIndex": n,
  "fm:ok": true,
  "fm:inputsDeclared": true,
  endedAtTime: "2026-12-21T10:00:00Z",
  wasAssociatedWith: "urn:formamech:agent:mcp:claude-code",
  used,
  ...extra,
});
const row = (path: string, versions: string[], disk: string | null, status: LineageStatus, kind: string | null = null): LineageFile => ({
  path,
  kind,
  status,
  disk_sha256: disk,
  disk_bytes: 100,
  not_hashed: null,
  versions: versions.map((v) => ({
    sha256: v,
    bytes: 100,
    tree: false,
    made_by: null,
    inputs: [],
    used_by: [],
    used_by_count: 0,
    signoffs: [],
  })),
  unhashed_runs: [],
});

/**
 * part.step (from outside) -> import #1 -> mesh a -> brief #2 -> check #3 (reads mesh and brief) -> part check, signed off.
 * Then a new mesh b (#4) replaces a, a page reads the check (#5), and a step that does not declare its inputs writes x (#6).
 */
const DOC: Lineage = {
  schema: "formamech.lineage-v1",
  summary: { runs: 6, runs_with_file_hashes: 6, file_versions: 6, files: 5, files_listed: 5, audit_events: 1, signoffs: 1, changed_outside_a_run: 0 },
  ledgers: [{ kind: "harness", path: ".formamech-agent/ledger.jsonl", entries: 6, chain_intact: true, errors: [] }],
  files: [
    row("out/x.json", [sha("5")], sha("5"), "current"),
    row("s/geometry_3d/preview_3d.json", [sha("b"), sha("a")], sha("b"), "current", "part_mesh"),
    row("s/certification_3d/part_check.json", [sha("c")], sha("c"), "current", "part_check"),
    row("s/design_brief_3d.json", [sha("d")], sha("d"), "current", "design_brief"),
    row("part.step", [sha("e")], sha("e"), "current", "cad_file"),
  ],
  jsonld: {
    "@context": {},
    "@graph": [
      { "@id": "urn:formamech:agent:mcp:claude-code", "@type": "prov:Agent", label: "mcp claude-code" },
      { "@id": "urn:formamech:reviewer:r1", "@type": ["prov:Agent", "prov:Person"], label: "r1", "fm:role": "LEAD_STRESS_ENGINEER" },
      entity("e", "part.step", "CAD file (STEP)", { "fm:kind": "cad_file" }),
      entity("a", "s/geometry_3d/preview_3d.json", "meshed part", { "fm:kind": "part_mesh", wasGeneratedBy: run(1) }),
      entity("b", "s/geometry_3d/preview_3d.json", "meshed part", { "fm:kind": "part_mesh", wasGeneratedBy: run(4), wasRevisionOf: file("a") }),
      entity("d", "s/design_brief_3d.json", "design brief", { "fm:kind": "design_brief", wasGeneratedBy: run(2) }),
      entity("c", "s/certification_3d/part_check.json", "part check", { "fm:kind": "part_check", wasGeneratedBy: run(3) }),
      entity("5", "out/x.json", "x.json", { wasGeneratedBy: run(6) }),
      activity(1, "cad.import_3d", [file("e")]),
      activity(2, "cad.set_design_brief_3d", [file("a")]),
      activity(3, "certify.check_part_3d", [file("a"), file("d")], { "fm:receiptSha256": sha("9") }),
      activity(4, "cad.generate_sample_3d", []),
      activity(5, "certify.evaluate_contract_3d", [file("c")]),
      activity(6, "export.usd_3d", [], { "fm:inputsDeclared": false }),
      {
        "@id": "urn:formamech:audit:1",
        "@type": ["prov:Activity", "fm:Signoff"],
        "fm:verdict": "APPROVED",
        "fm:trustReceiptSha256": sha("8"),
        endedAtTime: "2026-12-21T11:00:00Z",
        wasAssociatedWith: "urn:formamech:reviewer:r1",
        used: [file("c")],
      },
    ],
  },
  scope: "Lineage records which run wrote which bytes and what it read.",
};

const ix = indexLineage(DOC);
const node = (c: string) => ix.nodes.get(file(c)) as FileNode;

describe("reading the PROV graph", () => {
  it("walks from a certificate back to the file that came from outside, with its sign-off", () => {
    const t = traceFrom(ix, file("c"), "made_from");
    expect(new Set(t.nodes.map((n) => n.id))).toEqual(
      new Set([file("c"), run(3), file("a"), file("d"), run(2), run(1), file("e"), "urn:formamech:audit:1"]),
    );
    expect(t.edges).toContainEqual({ from: file("c"), to: run(3), label: "made by" });
    expect(t.edges).toContainEqual({ from: run(3), to: file("a"), label: "read" });
    expect(t.edges).toContainEqual({ from: "urn:formamech:audit:1", to: file("c"), label: "approved" });
    expect(t.total).toBe(t.nodes.length);
  });

  it("compares each version with the copy on disk", () => {
    expect(node("a").disk).toBe("replaced");
    expect(node("b").disk).toBe("on_disk");
    const at = (r: LineageFile) => (indexLineage({ ...DOC, files: [r] }).nodes.get(file("c")) as FileNode).disk;
    const path = "s/certification_3d/part_check.json";
    expect(at(row(path, [sha("c")], sha("0"), "changed_outside_a_run"))).toBe("changed_outside");
    expect(at(row(path, [sha("c")], null, "missing"))).toBe("missing");
    // Too large to hash, or not listed: never reported as unchanged.
    expect(at(row(path, [sha("c")], null, "not_hashed"))).toBe("unknown");
    expect((indexLineage({ ...DOC, files: [] }).nodes.get(file("c")) as FileNode).disk).toBe("unknown");
  });

  it("says which inputs changed, what came from outside and where the trail may be incomplete", () => {
    const o = originOf(ix, file("c"));
    expect(o.runs).toHaveLength(3);
    expect(o.outdated.map((f) => f.id)).toEqual([file("a")]);
    expect(o.noOrigin.map((f) => f.id)).toEqual([file("e")]);
    expect(o.openEnded).toEqual([]);
    expect(originOf(ix, file("5")).openEnded.map((r) => r.id)).toEqual([run(6)]);
    // A run that declares its inputs and has none is a real start; an entry from before the flag is not known to be.
    expect(originOf(ix, file("b")).openEnded).toEqual([]);
    const old = indexLineage({
      ...DOC,
      jsonld: {
        ...DOC.jsonld,
        "@graph": DOC.jsonld["@graph"].map((n) => (n["@id"] === run(4) ? { ...n, "fm:inputsDeclared": undefined } : n)),
      },
    });
    expect(originOf(old, file("b")).openEnded.map((r) => r.id)).toEqual([run(4)]);
  });

  it("does not call an input changed when the step that read it updated it itself", () => {
    // The brief (#2) reads the loads 6 and writes them back as 7, which the check (#3) reads.
    const loads = "s/state_3d.json";
    const kind = { "fm:kind": "loads_and_supports" };
    const doc = (onDisk: string, alsoReads: string[] = []): Lineage => ({
      ...DOC,
      files: [row(loads, [sha("7"), sha("6")], sha(onDisk), "current"), ...DOC.files],
      jsonld: {
        ...DOC.jsonld,
        "@graph": [
          entity("6", loads, "set of loads and supports", { ...kind, wasGeneratedBy: run(1) }),
          entity("7", loads, "set of loads and supports", { ...kind, wasGeneratedBy: run(2), wasRevisionOf: file("6") }),
          ...DOC.jsonld["@graph"].map((n) =>
            n["@id"] === run(2)
              ? { ...n, used: [file("6")] }
              : n["@id"] === run(3)
                ? { ...n, used: [file("7"), file("d"), ...alsoReads] }
                : n,
          ),
        ],
      },
    });
    const origin = (d: Lineage) => originOf(indexLineage(d), file("c"));
    expect(origin(doc("7")).outdated).toEqual([]);
    expect(origin(doc("7")).updated.map((f) => f.id)).toEqual([file("6")]);
    // Replaced again after the check: the copy the check read is the one that counts.
    expect(origin(doc("0")).outdated.map((f) => f.id)).toEqual([file("7")]);
    // A step that read the first copy and did not replace it does rest on it.
    expect(origin(doc("7", [file("6")])).outdated.map((f) => f.id)).toEqual([file("6")]);
  });

  it("follows a file forward, leaving out runs that only read it", () => {
    const t = traceFrom(ix, file("a"), "used_in");
    expect(new Set(t.nodes.map((n) => n.id))).toEqual(
      new Set([file("a"), run(2), file("d"), run(3), file("c"), "urn:formamech:audit:1"]),
    );
    expect(usesOf(ix, node("c"))).toEqual({ runs: [], files: [], onlyRead: 1 });
    expect(traceFrom(ix, file("a"), "both").nodes.map((n) => n.id)).toContain(file("e"));
  });

  it("counts a run once when it read the same bytes at two paths", () => {
    const twice = indexLineage({
      ...DOC,
      jsonld: {
        ...DOC.jsonld,
        "@graph": DOC.jsonld["@graph"].map((n) => (n["@id"] === run(5) ? { ...n, used: [file("c"), file("c")] } : n)),
      },
    });
    expect((twice.nodes.get(file("c")) as FileNode).usedBy).toEqual([run(5)]);
  });

  it("keeps the nearest steps when the trail is long, and reports the full length", () => {
    const t = traceFrom(ix, file("c"), "made_from", 3);
    expect(t.nodes[0]?.id).toBe(file("c"));
    expect(t.nodes).toHaveLength(3);
    expect(t.total).toBe(8);
    const shown = new Set(t.nodes.map((n) => n.id));
    for (const e of t.edges) expect(shown.has(e.from) && shown.has(e.to)).toBe(true);
  });

  it("resolves a path to the version on disk, a hash to exactly that version", () => {
    expect(resolveTarget(ix, "s/geometry_3d/preview_3d.json")?.id).toBe(file("b"));
    expect(resolveTarget(ix, sha("a"))?.id).toBe(file("a"));
    expect(resolveTarget(ix, "nope.json")).toBeNull();
    expect(defaultTarget(DOC.files)).toBe("s/certification_3d/part_check.json");
    expect(defaultTarget([])).toBeNull();
    expect(traceHref("a b/c.json")).toBe("/p/certify?ledger=graph&trace=a%20b%2Fc.json#audit-trail");
  });

  it("marks only the edges on a way to the selected step", () => {
    const t = traceFrom(ix, file("c"), "made_from");
    const route = [...edgesBetween(t, file("c"), file("d"))].map((e) => [e.from, e.to]);
    expect(route).toEqual([[file("c"), run(3)], [run(3), file("d")]]);
    expect(edgesBetween(t, file("c"), file("c")).size).toBe(0);
  });

  it("places every step above what it rests on, without overlaps", () => {
    const t = traceFrom(ix, file("c"), "made_from");
    const p = placeTrace(t, () => true);
    const at = new Map(p.nodes.map((n) => [n.node.id, n]));
    for (const e of t.edges) {
      const [a, b] = [at.get(e.from)!, at.get(e.to)!];
      expect(a.y + a.height).toBeLessThan(b.y);
    }
    for (const a of p.nodes)
      for (const b of p.nodes)
        if (a !== b && a.y < b.y + b.height && b.y < a.y + a.height) expect(Math.abs(a.x - b.x)).toBeGreaterThanOrEqual(220);
    for (const e of p.edges) expect(edgePath(e.points)).not.toMatch(/NaN|undefined/);
    expect(edgePath([{ x: 0, y: 0 }, { x: 1, y: 2 }])).toBe("M0,0 L1,2");
  });
});

let address = "";
function Address() {
  const l = useLocation();
  address = l.pathname + l.search;
  return null;
}

function open(url: string, doc: Lineage = DOC) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (u: string) => {
      if (u.includes("/ledger/verify")) return json({ ok: true, errors: [] });
      if (u.includes("/ledger/lineage")) return json(doc);
      if (u.includes("/ledger")) return json({ total: 6, offset: 0, entries: [] });
      throw new Error(`unexpected ${u}`);
    }),
  );
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[url]}>
        <LedgerPanel />
        <Address />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("provenance graph on Certify", () => {
  afterEach(() => vi.unstubAllGlobals());

  const graph = () => screen.findByRole("group", { name: "Provenance graph" });
  const step = (g: HTMLElement, name: RegExp) => within(g).getByRole("button", { name });

  it("opens on the newest certificate and says what changed since", async () => {
    open("/p/certify");
    await userEvent.click(await screen.findByRole("tab", { name: "Provenance graph" }));
    const g = await graph();
    expect(address).toBe("/p/certify?ledger=graph");
    expect(step(g, /Part check/)).toHaveAttribute("aria-current", "true");
    expect(step(g, /Approved by r1/)).toBeInTheDocument();
    expect(screen.getByText(/goes back through 3 recorded runs and 3 files/)).toBeInTheDocument();
    const findings = within(screen.getByRole("list", { name: "What to know about this file" }));
    expect(findings.getByText("inputs changed since")).toBeInTheDocument();
    expect(findings.getByRole("button", { name: /Meshed part/ })).toBeInTheDocument();
    expect(findings.getByText("origin not recorded")).toBeInTheDocument();
    expect(findings.queryByText("inputs unchanged")).not.toBeInTheDocument();
  });

  it("does not call inputs changed once every step ran again with the same result", async () => {
    // The brief and the check read mesh a. Mesh b replaced it, and both steps then arrived at the same bytes from b.
    const again = (brief: boolean): Lineage => ({
      ...DOC,
      jsonld: {
        ...DOC.jsonld,
        "@graph": [
          ...DOC.jsonld["@graph"].map((n) =>
            n["@id"] === file("c")
              ? { ...n, writtenAgainBy: [run(8)] }
              : brief && n["@id"] === file("d")
                ? { ...n, writtenAgainBy: [run(7)] }
                : n,
          ),
          activity(7, "cad.set_design_brief_3d", [file("b")]),
          activity(8, "certify.check_part_3d", [file("b"), file("d")]),
        ],
      },
    });
    const findings = () => within(screen.getByRole("list", { name: "What to know about this file" }));
    open("/p/certify?ledger=graph", again(false));
    await graph();
    expect(findings().getByText("inputs changed since")).toBeInTheDocument();
    cleanup();
    open("/p/certify?ledger=graph", again(true));
    await graph();
    expect(findings().getByText("inputs unchanged")).toBeInTheDocument();
    expect(findings().getByText(/belongs to a step that ran again since with the same result/)).toBeInTheDocument();
    expect(findings().getByRole("button", { name: /Meshed part/ })).toBeInTheDocument();
  });

  it("a loads file that saving the brief updated stays updated when the brief is saved again", () => {
    // Import #1 writes loads 1, brief #2 reads them and writes loads 2 and brief d. Runs #3 and #4 do the same again.
    const again = (c: string, first: number, last: number) =>
      entity(c, c === "d" ? "s/design_brief_3d.json" : "s/state_3d.json", c, {
        wasGeneratedBy: run(first),
        writtenAgainBy: [run(last)],
      });
    const twice = indexLineage({
      ...DOC,
      files: [row("s/state_3d.json", [sha("2"), sha("1")], sha("2"), "current"), row("s/design_brief_3d.json", [sha("d")], sha("d"), "current")],
      jsonld: {
        "@context": {},
        "@graph": [
          again("1", 1, 3),
          again("2", 2, 4),
          again("d", 2, 4),
          activity(1, "cad.import_3d", []),
          activity(2, "cad.set_design_brief_3d", [file("1")]),
          activity(3, "cad.import_3d", []),
          activity(4, "cad.set_design_brief_3d", [file("1")]),
        ],
      },
    });
    const origin = originOf(twice, file("d"));
    expect(origin.outdated).toEqual([]);
    expect(origin.updated.map((f) => f.id)).toEqual([file("1")]);
  });

  it("clicks from the certificate back through the run to the file it read", async () => {
    open("/p/certify?ledger=graph");
    const g = await graph();
    const details = () => within(screen.getByRole("region", { name: "Selected step" }));
    await userEvent.click(details().getByRole("button", { name: /Check the part against its brief/ }));
    expect(step(g, /Check the part against its brief/)).toHaveAttribute("aria-pressed", "true");
    expect(step(g, /Check the part against its brief/)).toHaveFocus();
    expect(details().getByRole("link", { name: "certify.check_part_3d" })).toHaveAttribute("href", "/c/certify.check_part_3d");
    expect(details().getByText(/mcp claude-code/)).toBeInTheDocument();
    await userEvent.click(details().getByRole("button", { name: /Meshed part/ }));
    expect(details().getByText("replaced since")).toBeInTheDocument();

    await userEvent.click(details().getByRole("button", { name: "Trace this file" }));
    expect(address).toBe(`/p/certify?ledger=graph&trace=${sha("a")}`);
    expect(step(await graph(), /Meshed part/)).toHaveFocus();
    await userEvent.click(details().getByRole("button", { name: "Show what was made from it" }));
    expect(address).toContain("dir=used_in");
    expect(screen.getByText(/to make 2 files in 2 runs/)).toBeInTheDocument();
    await userEvent.click(details().getByRole("button", { name: "Trace the version on disk" }));
    expect(address).toBe(`/p/certify?ledger=graph&trace=${sha("b")}`);
  });

  it("brings a run into the picture when it is named but not drawn", async () => {
    open(`/p/certify?ledger=graph&trace=${sha("a")}&dir=used_in`);
    expect(within(await graph()).queryByRole("button", { name: /Import a STEP file/ })).not.toBeInTheDocument();
    const details = within(screen.getByRole("region", { name: "Selected step" }));
    await userEvent.click(details.getByRole("button", { name: /Import a STEP file/ }));
    expect(address).toBe(`/p/certify?ledger=graph&trace=${sha("a")}`);
    expect(step(await graph(), /Import a STEP file/)).toHaveAttribute("aria-pressed", "true");
    expect(step(await graph(), /Import a STEP file/)).toHaveFocus();
  });

  it("says when an input could not be compared, instead of calling it unchanged", async () => {
    open("/p/certify?ledger=graph&trace=s%2Fdesign_brief_3d.json", {
      ...DOC,
      files: DOC.files.map((f) => (f.path.endsWith("preview_3d.json") ? { ...f, disk_sha256: null, status: "not_hashed" } : f)),
    });
    await graph();
    expect(within(screen.getByRole("list", { name: "What to know about this file" })).getByText("not compared")).toBeInTheDocument();
    expect(screen.queryByText("inputs unchanged")).not.toBeInTheDocument();
  });

  it("does not call a trail complete when a run did not declare its inputs", async () => {
    open("/p/certify?ledger=graph&trace=out%2Fx.json");
    const g = await graph();
    expect(within(g).getByText("inputs not declared")).toBeInTheDocument();
    expect(screen.getByText("trail may be incomplete")).toBeInTheDocument();
    expect(screen.queryByText("inputs unchanged")).not.toBeInTheDocument();
  });

  it("says so when no run knows the file, and still offers the others", async () => {
    open(`/p/certify?ledger=graph&trace=${sha("7")}`);
    expect(await screen.findByText("No recorded run read or wrote this file")).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("File to trace"), "part.step");
    await graph();
    expect(screen.getByText(/has no recorded origin/)).toBeInTheDocument();
    expect(address).toBe("/p/certify?ledger=graph&trace=part.step");
  });

  it("warns when a ledger behind the graph is broken", async () => {
    open("/p/certify?ledger=graph", {
      ...DOC,
      ledgers: [{ kind: "audit", path: "hitl-audit-ledger.jsonl", entries: 1, chain_intact: false, errors: ["entry 1 tampered"] }],
    });
    await graph();
    expect(screen.getByRole("alert")).toHaveTextContent("hitl-audit-ledger.jsonl: entry 1 tampered");
  });

  it("is empty until a run has recorded a hashed file", async () => {
    open("/p/certify?ledger=graph", { ...DOC, files: [], jsonld: { "@context": {}, "@graph": [] } });
    expect(await screen.findByText("Nothing to trace yet")).toBeInTheDocument();
  });
});

describe("links into the graph", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("lets the person signing see what the exact version they approve was made from", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (u: string) => {
        if (u.includes("sha256")) return json({ path: "part.step", sha256: sha("e") });
        return json([]);
      }),
    );
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter>
          <SignoffForm />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await userEvent.type(screen.getByLabelText(/File you are approving/), "part.step");
    const link = await screen.findByRole("link", { name: "See what this version was made from" });
    expect(link).toHaveAttribute("href", traceHref(sha("e")));
  });
});
