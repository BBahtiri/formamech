/**
 * The project's PROV graph, read for people: which run made a file version, what that run read, and so on back to
 * where the trail starts. Works on the W3C PROV-O document the server builds, the same one that can be downloaded, so
 * the picture and the export never disagree.
 */
import type { Lineage, LineageFile, ProvNode } from "../api/types";

export const shortSha = (sha: string) => sha.slice(0, 12);

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MiB`;
}

export const fileName = (path: string) => path.split("/").pop() || path;

/** Opens the graph on Certify at a file: a project path, or the SHA-256 of one version of it. */
export const traceHref = (target: string) =>
  `/p/certify?ledger=graph&trace=${encodeURIComponent(target)}#audit-trail`;

/** How a file version compares with the copy that is in the project now. */
export type DiskState = "on_disk" | "replaced" | "changed_outside" | "missing" | "unknown";

export interface FileNode {
  type: "file";
  id: string;
  sha256: string;
  label: string;
  paths: string[];
  kind: string | null;
  bytes: number | null;
  tree: boolean;
  madeBy: string | null;
  /** The last run that wrote these bytes: `madeBy`, or a later one that arrived at them again. */
  lastMadeBy: string | null;
  /** The version this one replaced at the same path. */
  replaces: string | null;
  usedBy: string[];
  signoffs: string[];
  disk: DiskState;
}

export interface RunNode {
  type: "run";
  id: string;
  capability: string;
  index: number | null;
  ok: boolean;
  errorCode: string | null;
  time: string | null;
  agent: string;
  receipt: string | null;
  used: string[];
  /** Versions this run was the first to write. */
  wrote: string[];
  /** Versions an earlier run wrote first and this one arrived at again. */
  wroteAgain: string[];
  /** False when the capability does not declare what it reads; null when the entry predates that flag. */
  inputsDeclared: boolean | null;
}

export interface SignoffNode {
  type: "signoff";
  id: string;
  verdict: string;
  reviewer: string;
  role: string;
  time: string | null;
  signature: string | null;
  /** The path or name the reviewer signed under. */
  subject: string;
  /** The ledger the sign-off is recorded in. */
  ledger: string;
  used: string[];
}

export type GraphNode = FileNode | RunNode | SignoffNode;

export interface LineageIndex {
  nodes: Map<string, GraphNode>;
  files: LineageFile[];
}

const hasType = (n: ProvNode, type: string) =>
  Array.isArray(n["@type"]) ? n["@type"].includes(type) : n["@type"] === type;

const DISK_ORDER: DiskState[] = ["on_disk", "changed_outside", "replaced", "missing", "unknown"];

function diskState(sha: string, paths: string[], rows: Map<string, LineageFile>): DiskState {
  const states = paths.map((p): DiskState => {
    const row = rows.get(p);
    if (!row) return "unknown";
    if (row.disk_sha256 === sha) return "on_disk";
    if (row.status === "missing") return "missing";
    if (row.disk_sha256 === null) return "unknown";
    return row.status === "changed_outside_a_run" && row.versions[0]?.sha256 === sha ? "changed_outside" : "replaced";
  });
  return DISK_ORDER.find((s) => states.includes(s)) ?? "unknown";
}

export function indexLineage(doc: Lineage): LineageIndex {
  const graph = doc.jsonld["@graph"];
  const rows = new Map(doc.files.map((f) => [f.path, f]));
  const agents = new Map(graph.filter((n) => hasType(n, "prov:Agent")).map((n) => [n["@id"], n]));
  const nodes = new Map<string, GraphNode>();
  for (const n of graph) {
    if (!hasType(n, "prov:Entity")) continue;
    const sha = n["fm:sha256"] ?? "";
    const paths = n.atLocation ?? [];
    nodes.set(n["@id"], {
      type: "file",
      id: n["@id"],
      sha256: sha,
      label: n.label ?? (paths[0] ? fileName(paths[0]) : shortSha(sha)),
      paths,
      kind: n["fm:kind"] ?? null,
      bytes: n["fm:bytes"] ?? null,
      tree: n["fm:tree"] === true,
      madeBy: n.wasGeneratedBy ?? null,
      lastMadeBy: n.writtenAgainBy?.at(-1) ?? n.wasGeneratedBy ?? null,
      replaces: n.wasRevisionOf ?? null,
      usedBy: [],
      signoffs: [],
      disk: diskState(sha, paths, rows),
    });
  }
  for (const n of graph) {
    const agent = n.wasAssociatedWith ? agents.get(n.wasAssociatedWith) : undefined;
    if (hasType(n, "fm:CapabilityRun")) {
      nodes.set(n["@id"], {
        type: "run",
        id: n["@id"],
        capability: n["fm:capability"] ?? n.label ?? "run",
        index: n["fm:ledgerIndex"] ?? null,
        ok: n["fm:ok"] !== false,
        errorCode: n["fm:errorCode"] ?? null,
        time: n.endedAtTime ?? null,
        agent: agent?.label ?? "unrecorded client",
        receipt: n["fm:receiptSha256"] ?? null,
        used: n.used ?? [],
        wrote: [],
        wroteAgain: [],
        inputsDeclared: n["fm:inputsDeclared"] ?? null,
      });
    } else if (hasType(n, "fm:Signoff")) {
      nodes.set(n["@id"], {
        type: "signoff",
        id: n["@id"],
        verdict: n["fm:verdict"] ?? "",
        reviewer: agent?.label ?? "unknown",
        role: (agent?.["fm:role"] ?? "").toLowerCase().replace(/_/g, " "),
        time: n.endedAtTime ?? null,
        signature: n["fm:trustReceiptSha256"] ?? null,
        subject: n["fm:subject"] ?? "",
        ledger: n["fm:ledger"] ?? "",
        used: n.used ?? [],
      });
    }
  }
  for (const n of graph) {
    for (const id of n.writtenAgainBy ?? []) {
      const run = nodes.get(id);
      if (run?.type === "run") run.wroteAgain.push(n["@id"]);
    }
  }
  for (const n of nodes.values()) {
    if (n.type === "file") {
      const run = n.madeBy ? nodes.get(n.madeBy) : undefined;
      if (run?.type === "run") run.wrote.push(n.id);
    } else {
      for (const id of new Set(n.used)) {
        const file = nodes.get(id);
        if (file?.type === "file") (n.type === "run" ? file.usedBy : file.signoffs).push(n.id);
      }
    }
  }
  return { nodes, files: doc.files };
}

/** The node a link names: a SHA-256, or a path, which means the version on disk or else the newest recorded one. */
export function resolveTarget(ix: LineageIndex, target: string): FileNode | null {
  const byId = (sha: string | null | undefined) => {
    const n = sha ? ix.nodes.get(`urn:sha256:${sha}`) : undefined;
    return n?.type === "file" ? n : null;
  };
  const direct = byId(target);
  if (direct) return direct;
  const row = ix.files.find((f) => f.path === target);
  if (!row) return null;
  const onDisk = row.versions.find((v) => v.sha256 === row.disk_sha256);
  return byId((onDisk ?? row.versions[0])?.sha256);
}

/** Files whose history ends a job: what a person comes here to trace. */
const CERTIFICATE_KINDS = ["contract_closure", "part_check"];
export const isCertificate = (f: LineageFile) =>
  CERTIFICATE_KINDS.includes(f.kind ?? "") || fileName(f.path) === "credibility_passport.json";

/** Where the graph opens when no file was asked for: the newest certificate, else a signed file, else the newest one made here. */
export function defaultTarget(files: readonly LineageFile[]): string | null {
  const withVersions = files.filter((f) => f.versions.length > 0);
  for (const kind of CERTIFICATE_KINDS) {
    const hit = withVersions.find((f) => f.kind === kind);
    if (hit) return hit.path;
  }
  const signed = withVersions.find((f) => f.versions.some((v) => v.signoffs.length > 0));
  const made = withVersions.find((f) => f.versions.some((v) => v.made_by !== null));
  return (signed ?? made ?? withVersions[0])?.path ?? null;
}

export type Direction = "made_from" | "used_in" | "both";
export const DIRECTIONS: readonly { id: Direction; label: string }[] = [
  { id: "made_from", label: "What it was made from" },
  { id: "used_in", label: "What was made from it" },
  { id: "both", label: "Both" },
];

export interface TraceEdge {
  /** The later step. */
  from: string;
  /** What it rests on. */
  to: string;
  label: string;
}

export interface Trace {
  focus: string;
  direction: Direction;
  nodes: GraphNode[];
  edges: TraceEdge[];
  /** Nodes on the whole trail; more than `nodes` when the picture was cut to the nearest ones. */
  total: number;
}

/** Above this the picture stops being readable; the nearest nodes are kept and the view says so. */
export const MAX_TRACE_NODES = 80;

const earlier = (n: GraphNode): string[] => (n.type === "file" ? (n.madeBy ? [n.madeBy] : []) : n.used);
const writers = (ix: LineageIndex, runs: readonly string[]): string[] =>
  runs.filter((id) => {
    const r = ix.nodes.get(id);
    return r?.type === "run" && r.wrote.length > 0;
  });
/** Runs that only looked at a file (a page that re-reads a contract, say) made nothing from it and are left out. */
const later = (n: GraphNode, ix: LineageIndex): string[] =>
  n.type === "file" ? [...writers(ix, n.usedBy), ...n.signoffs] : n.type === "run" ? n.wrote : [];

function walk(ix: LineageIndex, focus: string, next: (n: GraphNode, ix: LineageIndex) => string[]): Map<string, number> {
  const depth = new Map([[focus, 0]]);
  const queue = [focus];
  for (let i = 0; i < queue.length; i++) {
    const id = queue[i] as string;
    const node = ix.nodes.get(id);
    if (!node) continue;
    for (const n of next(node, ix)) {
      if (depth.has(n) || !ix.nodes.has(n)) continue;
      depth.set(n, (depth.get(id) ?? 0) + 1);
      queue.push(n);
    }
  }
  return depth;
}

/** The part of the graph that made a file, or that was made from it, nearest first. */
export function traceFrom(ix: LineageIndex, focus: string, direction: Direction, limit = MAX_TRACE_NODES): Trace {
  const depth = new Map<string, number>();
  const merge = (m: Map<string, number>) => {
    for (const [id, d] of m) if (!depth.has(id)) depth.set(id, d);
  };
  if (direction !== "used_in") merge(walk(ix, focus, earlier));
  if (direction !== "made_from") merge(walk(ix, focus, later));
  // A sign-off is a fact about a file on the trail, so it is always shown next to it.
  for (const [id, d] of [...depth]) {
    const n = ix.nodes.get(id);
    if (n?.type === "file") for (const s of n.signoffs) if (!depth.has(s)) depth.set(s, d + 1);
  }
  const kept = [...depth].sort((a, b) => a[1] - b[1]).slice(0, limit);
  const nodes = kept.map(([id]) => ix.nodes.get(id) as GraphNode);
  const shown = new Set(kept.map(([id]) => id));
  const edges: TraceEdge[] = [];
  for (const n of nodes) {
    for (const to of new Set(earlier(n))) {
      if (!shown.has(to) || to === n.id) continue;
      edges.push({
        from: n.id,
        to,
        label: n.type === "file" ? "made by" : n.type === "run" ? "read" : n.verdict.toLowerCase() || "reviewed",
      });
    }
  }
  return { focus, direction, nodes, edges, total: depth.size };
}

/** Edges on a way between the traced file and the selected node, so the route a click took stands out. */
export function edgesBetween(trace: Trace, a: string, b: string): Set<TraceEdge> {
  const reach = (start: string, forward: boolean) => {
    const seen = new Set([start]);
    const queue = [start];
    for (let id = queue.pop(); id !== undefined; id = queue.pop()) {
      for (const e of trace.edges) {
        const [here, there] = forward ? [e.from, e.to] : [e.to, e.from];
        if (here === id && !seen.has(there)) {
          seen.add(there);
          queue.push(there);
        }
      }
    }
    return seen;
  };
  const out = new Set<TraceEdge>();
  if (a === b) return out;
  for (const [top, bottom] of [[a, b], [b, a]] as const) {
    const below = reach(top, true);
    const above = reach(bottom, false);
    for (const e of trace.edges) if (below.has(e.from) && above.has(e.to)) out.add(e);
  }
  return out;
}

const nodesOf = (ix: LineageIndex, ids: Iterable<string>, focus: string) => {
  const nodes = [...ids].map((id) => ix.nodes.get(id) as GraphNode);
  return {
    files: nodes.filter((n) => n.type === "file" && n.id !== focus) as FileNode[],
    runs: nodes.filter((n) => n.type === "run") as RunNode[],
  };
};

/**
 * A version that each run on the trail that read it replaced itself, such as the loads a saved brief was written
 * into. What came later rests on what the run wrote, not on this copy, so it being replaced says nothing.
 */
function updatedOnTheWay(ix: LineageIndex, f: FileNode, trail: ReadonlySet<string>): boolean {
  const readers = f.usedBy.filter((id) => trail.has(id));
  const replaced = (id: string) => {
    const run = ix.nodes.get(id);
    return (
      run?.type === "run" &&
      [...run.wrote, ...run.wroteAgain].some((w) => {
        const next = ix.nodes.get(w);
        return next?.type === "file" && next.id !== f.id && next.paths.some((p) => f.paths.includes(p));
      })
    );
  };
  return readers.length > 0 && readers.every(replaced);
}

const runOf = (ix: LineageIndex, id: string | null | undefined): RunNode | null => {
  const n = id ? ix.nodes.get(id) : undefined;
  return n?.type === "run" ? n : null;
};

/**
 * The copy in the project of a part check that was run again with the same receipt. Checking an unchanged part writes
 * new timings around the same result, so what rested on the old copy still holds. Only for part checks, whose receipt
 * covers everything in the file but those timings.
 */
function checkedAgain(ix: LineageIndex, f: FileNode): FileNode | null {
  const before = runOf(ix, f.lastMadeBy);
  if (f.kind !== "part_check" || f.disk !== "replaced" || !before?.receipt) return null;
  for (const path of f.paths) {
    const now = resolveTarget(ix, path);
    const again = runOf(ix, now?.lastMadeBy);
    if (now?.disk === "on_disk" && again?.capability === before.capability && again.receipt === before.receipt) return now;
  }
  return null;
}

/** The last run that arrived at a file's content, where `earlier` names the first one that wrote it. */
const lastEarlier = (n: GraphNode, ix: LineageIndex): string[] => {
  if (n.type !== "file") return n.used;
  const made = (checkedAgain(ix, n) ?? n).lastMadeBy;
  return made ? [made] : [];
};

export interface Origin {
  runs: RunNode[];
  /** Every file version on the way back, without the traced one. */
  files: FileNode[];
  /**
   * Files whose bytes are no longer the copy in the project, though the last run that arrived at this file, or at one
   * it was made from, relied on them.
   */
  outdated: FileNode[];
  /** Of those, earlier copies that the step that read them updated itself. */
  updated: FileNode[];
  /** Of those, earlier copies that no longer matter: the step that read or wrote them ran again with the same result. */
  repeated: FileNode[];
  /** Of those, the ones that could not be compared with the copy in the project (too large, or not listed). */
  notCompared: FileNode[];
  /** Of those, the ones no recorded run wrote: imported, edited outside FormaMech, or from before file hashes. */
  noOrigin: FileNode[];
  /** Runs whose inputs may be missing, because the capability does not declare what it reads. */
  openEnded: RunNode[];
}

const isGone = (f: FileNode) => f.disk === "replaced" || f.disk === "changed_outside" || f.disk === "missing";

/** What a person should know before relying on a file, from everything it was made from (never cut short). */
export function originOf(ix: LineageIndex, focus: string): Origin {
  const { files, runs } = nodesOf(ix, walk(ix, focus, earlier).keys(), focus);
  // The first run that wrote a version is its origin. Whether it still holds is a question for the last one: a part
  // imported again from a new export of the same CAD file is the same part, made from the file of today.
  const last = nodesOf(ix, walk(ix, focus, lastEarlier).keys(), focus);
  const replacedOnTheWay = (f: FileNode, trail: readonly RunNode[]) =>
    f.disk === "replaced" && updatedOnTheWay(ix, f, new Set(trail.map((r) => r.id)));
  const gone = files.filter(isGone);
  const updated = gone.filter((f) => replacedOnTheWay(f, runs));
  const outdated = last.files.filter((f) => isGone(f) && !replacedOnTheWay(f, last.runs) && !checkedAgain(ix, f));
  return {
    runs,
    files,
    outdated,
    updated,
    repeated: gone.filter((f) => !updated.includes(f) && !outdated.includes(f)),
    notCompared: files.filter((f) => f.disk === "unknown"),
    noOrigin: files.filter((f) => f.madeBy === null),
    openEnded: runs.filter((r) => r.inputsDeclared === false || (r.inputsDeclared === null && r.used.length === 0)),
  };
}

/** What was made from a file, and how many runs read it without writing one. */
export function usesOf(ix: LineageIndex, focus: FileNode): { runs: RunNode[]; files: FileNode[]; onlyRead: number } {
  return {
    ...nodesOf(ix, walk(ix, focus.id, later).keys(), focus.id),
    onlyRead: focus.usedBy.length - writers(ix, focus.usedBy).length,
  };
}
