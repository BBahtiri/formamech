import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ApiError } from "../api/client";
import type { LineageFile } from "../api/types";
import { Button, EmptyState, EpistemicBanner, ReceiptChip, Spinner, StatusBadge, type Tone } from "../kit";
import { capabilityLabel } from "../lib/labels";
import {
  DIRECTIONS,
  defaultTarget,
  edgesBetween,
  fileName,
  formatBytes,
  indexLineage,
  isCertificate,
  originOf,
  resolveTarget,
  shortSha,
  traceFrom,
  usesOf,
  type Direction,
  type DiskState,
  type FileNode,
  type GraphNode,
  type LineageIndex,
  type RunNode,
  type SignoffNode,
  type Trace,
} from "../lib/lineage";
import { NODE_WIDTH, edgePath, placeTrace } from "../lib/lineageLayout";
import { runTime } from "../lib/runs";
import { BrokenLedgers, useLineage } from "./LineageView";

const DISK: Record<DiskState, { tone: Tone; text: string; detail: string }> = {
  on_disk: { tone: "ok", text: "on disk", detail: "This version is the copy in the project now." },
  replaced: {
    tone: "fallback",
    text: "replaced since",
    detail: "The project now has another version of this file.",
  },
  changed_outside: {
    tone: "refused",
    text: "changed outside a run",
    detail: "The copy in the project was edited or replaced outside FormaMech after this version was recorded.",
  },
  missing: { tone: "neutral", text: "no longer in the project", detail: "The file was recorded but is gone now." },
  unknown: { tone: "unverified", text: "not compared", detail: "The copy in the project was not compared with this version." },
};

const capitalise = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

function nodeTitle(n: GraphNode): string {
  if (n.type === "run") return capabilityLabel(n.capability);
  if (n.type === "signoff") return `${capitalise(n.verdict.toLowerCase() || "reviewed")} by ${n.reviewer}`;
  return n.paths.some((p) => fileName(p) === n.label) ? n.label : capitalise(n.label);
}

/** The one thing about a node that a person must not miss; everything else is in the details. */
function nodeBadge(n: GraphNode): { tone: Tone; text: string } | null {
  if (n.type === "run") {
    if (!n.ok) return { tone: "refused", text: (n.errorCode ?? "failed").toLowerCase() };
    if (n.errorCode) return { tone: "fallback", text: n.errorCode.toLowerCase() };
    return n.inputsDeclared === false ? { tone: "unverified", text: "inputs not declared" } : null;
  }
  if (n.type === "signoff") return null;
  if (n.disk !== "on_disk") return DISK[n.disk];
  return n.madeBy === null ? { tone: "unverified", text: "origin not recorded" } : null;
}

const KIND_NAME = { file: "File", run: "Run", signoff: "Sign-off" } as const;

function NodeCard({ n }: { n: GraphNode }) {
  const badge = nodeBadge(n);
  return (
    <>
      <span className="lineage-kind">
        {KIND_NAME[n.type]}
        {n.type === "run" ? ` · ${n.agent}` : n.type === "signoff" && n.role ? ` · ${n.role}` : ""}
      </span>
      <span className="lineage-title">{nodeTitle(n)}</span>
      <span className="lineage-sub mono">
        {n.type === "file" ? (
          <>
            <span className="lineage-clip">{n.paths[0] ? fileName(n.paths[0]) : "path not recorded"}</span>
            <span>@{n.sha256.slice(0, 7)}</span>
          </>
        ) : (
          <span className="lineage-clip">
            {n.type === "run" && n.index !== null ? `#${n.index} · ` : ""}
            {n.time ? runTime(n.time) : "time not recorded"}
          </span>
        )}
      </span>
      {badge ? (
        <span className="lineage-badge">
          <StatusBadge tone={badge.tone}>{badge.text}</StatusBadge>
        </span>
      ) : null}
    </>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="lineage-fact">
      <dt className="muted">{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

interface Goto {
  /** Select a node that is in the picture, or bring it into the picture first. */
  open: (id: string) => void;
  trace: (sha: string, direction?: Direction) => void;
}

function NodeLinks({ ids, ix, goto }: { ids: readonly string[]; ix: LineageIndex; goto: Goto }) {
  return (
    <ul className="lineage-links">
      {ids.map((id) => {
        const n = ix.nodes.get(id);
        return n ? (
          <li key={id}>
            <button type="button" className="lineage-link" onClick={() => goto.open(id)}>
              {nodeTitle(n)}
              {n.type === "file" ? <span className="muted mono"> @{n.sha256.slice(0, 7)}</span> : null}
              {n.type === "run" && n.index !== null ? <span className="muted mono"> #{n.index}</span> : null}
            </button>
          </li>
        ) : null;
      })}
    </ul>
  );
}

function FileDetails({
  n,
  ix,
  shown,
  goto,
}: {
  n: FileNode;
  ix: LineageIndex;
  /** The direction the graph shows for this file, or null when another file is traced. */
  shown: Direction | null;
  goto: Goto;
}) {
  const row = ix.files.find((f) => n.paths.includes(f.path));
  const onlyRead = usesOf(ix, n).onlyRead;
  const now = n.disk === "on_disk" ? null : row?.versions.find((v) => v.sha256 === row.disk_sha256);
  return (
    <>
      <dl className="lineage-facts">
        <Fact label={n.paths.length > 1 ? "Paths (same content)" : "Path"}>
          {n.paths.length > 0 ? n.paths.map((p) => <div key={p} className="mono lineage-wrap">{p}</div>) : "not recorded"}
        </Fact>
        <Fact label="SHA-256">
          <span className="mono" title={n.sha256}>
            {shortSha(n.sha256)}
          </span>
          {n.bytes !== null ? <span className="muted mono"> · {formatBytes(n.bytes)}{n.tree ? " · folder" : ""}</span> : null}
        </Fact>
        <Fact label="In the project">
          <StatusBadge tone={DISK[n.disk].tone}>{DISK[n.disk].text}</StatusBadge>
          <div className="muted">{DISK[n.disk].detail}</div>
        </Fact>
        <Fact label="Made by">
          {n.madeBy ? (
            <NodeLinks ids={[n.madeBy]} ix={ix} goto={goto} />
          ) : (
            "No recorded run. It was added or changed outside a run, or written by a run that did not record it."
          )}
        </Fact>
        {n.replaces && ix.nodes.has(n.replaces) ? (
          <Fact label="Replaced">
            <NodeLinks ids={[n.replaces]} ix={ix} goto={goto} />
          </Fact>
        ) : null}
        <Fact label="Read by">
          {n.usedBy.length > 0 ? plural(n.usedBy.length, "run") : "no recorded run"}
          {onlyRead > 0 ? <span className="muted"> · {onlyRead} of them wrote no file</span> : null}
        </Fact>
      </dl>
      <div className="row">
        {shown !== null ? null : <Button onClick={() => goto.trace(n.sha256)}>Trace this file</Button>}
        {n.usedBy.length > onlyRead && (shown === null || shown === "made_from") ? (
          <Button variant="tertiary" onClick={() => goto.trace(n.sha256, "used_in")}>
            Show what was made from it
          </Button>
        ) : null}
        {now ? (
          <Button variant="tertiary" onClick={() => goto.trace(now.sha256)}>
            Trace the version on disk
          </Button>
        ) : null}
      </div>
    </>
  );
}

function RunDetails({ n, ix, goto }: { n: RunNode; ix: LineageIndex; goto: Goto }) {
  return (
    <dl className="lineage-facts">
      <Fact label="Capability">
        <Link to={`/c/${encodeURIComponent(n.capability)}`} className="mono lineage-wrap">
          {n.capability}
        </Link>
      </Fact>
      <Fact label="Run by">
        {n.agent}
        {n.time ? <span className="muted" title={n.time}> · {runTime(n.time)}</span> : null}
        {n.index !== null ? <span className="muted mono"> · ledger #{n.index}</span> : null}
      </Fact>
      {n.ok && !n.errorCode ? null : (
        <Fact label="Outcome">
          <StatusBadge tone={n.ok ? "fallback" : "refused"}>{(n.errorCode ?? "failed").toLowerCase()}</StatusBadge>
        </Fact>
      )}
      {n.receipt ? (
        <Fact label="Receipt">
          <ReceiptChip sha={n.receipt} />
        </Fact>
      ) : null}
      <Fact label="Read">
        {n.used.length > 0 ? <NodeLinks ids={[...new Set(n.used)]} ix={ix} goto={goto} /> : null}
        {n.inputsDeclared === false
          ? "This capability does not declare which files it reads, so earlier steps can be missing here."
          : n.used.length > 0
            ? null
            : n.inputsDeclared === true
              ? "No project files. It starts from its own arguments."
              : "No input files were recorded for this run."}
      </Fact>
      <Fact label="Wrote">
        {n.wrote.length > 0 ? <NodeLinks ids={n.wrote} ix={ix} goto={goto} /> : "nothing new"}
      </Fact>
    </dl>
  );
}

function SignoffDetails({ n, ix, goto }: { n: SignoffNode; ix: LineageIndex; goto: Goto }) {
  return (
    <dl className="lineage-facts">
      <Fact label="Decision">
        <StatusBadge tone={n.verdict === "APPROVED" ? "certified" : "refused"}>
          {n.verdict === "APPROVED" ? "signed off" : n.verdict.toLowerCase() || "not recorded"}
        </StatusBadge>
      </Fact>
      <Fact label="Reviewer">
        {n.reviewer}
        {n.role ? <span className="muted"> · {n.role}</span> : null}
        {n.time ? <span className="muted" title={n.time}> · {runTime(n.time)}</span> : null}
      </Fact>
      {n.signature ? (
        <Fact label="Signature">
          <ReceiptChip sha={n.signature} />
        </Fact>
      ) : null}
      <Fact label="For this exact file">
        <NodeLinks ids={n.used} ix={ix} goto={goto} />
      </Fact>
    </dl>
  );
}

/** What to know before relying on the traced file, in words, so the picture is not the only place it is said. */
function Findings({ focus, ix, direction, goto }: { focus: FileNode; ix: LineageIndex; direction: Direction; goto: Goto }) {
  const origin = originOf(ix, focus.id);
  const uses = usesOf(ix, focus);
  const back = direction !== "used_in";
  const sameResult = [...origin.updated, ...origin.repeated];
  const allHere = origin.files.length > 0 && origin.files.every((n) => n.disk === "on_disk" || sameResult.includes(n));
  const row = (tone: Tone, badge: string, text: string, nodes: readonly GraphNode[] = []) => (
    <li key={badge} className="row" style={{ gap: 8 }}>
      <StatusBadge tone={tone}>{badge}</StatusBadge>
      <span>{text}</span>
      {nodes.length > 0 ? <NodeLinks ids={nodes.map((n) => n.id)} ix={ix} goto={goto} /> : null}
    </li>
  );
  return (
    <div className="stack" style={{ gap: 8 }}>
      <p>
        <span className="mono">{focus.paths[0] ?? shortSha(focus.sha256)}</span>{" "}
        {back
          ? focus.madeBy === null
            ? "has no recorded origin: no run in the ledger wrote it. "
            : `goes back through ${plural(origin.runs.length, "recorded run")}${origin.files.length > 0 ? ` and ${plural(origin.files.length, "file")}` : ""}. `
          : ""}
        {direction === "made_from"
          ? ""
          : `${back ? "It" : ""} ${uses.files.length > 0 ? `was used, directly or through later steps, to make ${plural(uses.files.length, "file")} in ${plural(uses.runs.length, "run")}.` : "was not used to make any recorded file."}`}
      </p>
      {direction !== "made_from" ? (
        <p className="muted">
          {uses.onlyRead > 0 ? `${plural(uses.onlyRead, "run")} only read it and wrote no file, so ${uses.onlyRead === 1 ? "it is" : "they are"} not drawn. ` : ""}
          A run can only appear here if its capability declares what it reads.
        </p>
      ) : null}
      <ul className="lineage-findings" aria-label="What to know about this file">
        {focus.disk === "on_disk" ? null : row(DISK[focus.disk].tone, DISK[focus.disk].text, DISK[focus.disk].detail)}
        {!back
          ? null
          : origin.outdated.length > 0
            ? row(
                "fallback",
                "inputs changed since",
                origin.outdated.length === 1
                  ? "One file it was made from is no longer the copy in the project:"
                  : `${origin.outdated.length} files it was made from are no longer the copies in the project:`,
                origin.outdated,
              )
            : allHere
              ? sameResult.length === 0
                ? row("ok", "inputs unchanged", "Every recorded file it was made from is still the copy in the project.")
                : row(
                    "ok",
                    "inputs unchanged",
                    origin.repeated.length === 0
                      ? "Every recorded file it was made from is still the copy in the project, or was updated by a step on the way:"
                      : origin.updated.length === 0
                        ? "Every recorded file it was made from is still the copy in the project, or belongs to a step that ran again since with the same result:"
                        : "Every recorded file it was made from is still the copy in the project, was updated by a step on the way, or belongs to a step that ran again since with the same result:",
                    sameResult,
                  )
              : null}
        {back && origin.openEnded.length > 0
          ? row("unverified", "trail may be incomplete", "Not recorded which files these runs read:", origin.openEnded)
          : null}
        {back && origin.notCompared.length > 0
          ? row("unverified", "not compared", "Not compared with the copy in the project:", origin.notCompared)
          : null}
        {back && origin.noOrigin.length > 0 ? row("neutral", "origin not recorded", "No recorded run made:", origin.noOrigin) : null}
      </ul>
    </div>
  );
}

function Picker({ files, value, onChange }: { files: readonly LineageFile[]; value: string; onChange: (path: string) => void }) {
  const withVersions = files.filter((f) => f.versions.length > 0);
  const certificates = withVersions.filter(isCertificate);
  const others = withVersions.filter((f) => !isCertificate(f));
  const option = (path: string) => (
    <option key={path} value={path}>
      {path}
    </option>
  );
  return (
    <select aria-label="File to trace" className="lineage-picker" value={value} onChange={(e) => onChange(e.target.value)}>
      {withVersions.some((f) => f.path === value) ? null : <option value={value}>{value ? value : "Choose a file"}</option>}
      {certificates.length > 0 ? <optgroup label="Certificates">{certificates.map((f) => option(f.path))}</optgroup> : null}
      {others.length > 0 ? <optgroup label="Other files">{others.map((f) => option(f.path))}</optgroup> : null}
    </select>
  );
}

function Canvas({
  trace,
  selected,
  onSelect,
  register,
}: {
  trace: Trace;
  selected: string;
  onSelect: (id: string) => void;
  register: (id: string, el: HTMLButtonElement | null) => void;
}) {
  const marker = useId();
  const box = useRef<HTMLDivElement>(null);
  const placed = useMemo(() => placeTrace(trace, (n) => nodeBadge(n) !== null), [trace]);
  const route = useMemo(() => edgesBetween(trace, trace.focus, selected), [trace, selected]);

  // Start at the traced file, once: new ledger entries redraw the picture but do not move it. Never scrolls the page.
  const centred = useRef("");
  useEffect(() => {
    const el = box.current;
    const at = placed.nodes.find((p) => p.node.id === trace.focus);
    const view = `${trace.focus} ${trace.direction}`;
    if (!el || !at || centred.current === view) return;
    centred.current = view;
    el.scrollLeft = at.x + NODE_WIDTH / 2 - el.clientWidth / 2;
    el.scrollTop = at.y + at.height / 2 - el.clientHeight / 2;
  }, [placed, trace.focus, trace.direction]);

  return (
    <div ref={box} className="lineage-canvas" role="group" aria-label="Provenance graph">
      <div className="lineage-plane" style={{ width: placed.width, height: placed.height }}>
        <svg width={placed.width} height={placed.height} aria-hidden>
          <defs>
            {(["plain", "route"] as const).map((k) => (
              <marker
                key={k}
                id={`${marker}-${k}`}
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="8"
                markerHeight="8"
                markerUnits="userSpaceOnUse"
                orient="auto"
              >
                <path d="M0,0 L8,4 L0,8 Z" className={`lineage-arrow-${k}`} />
              </marker>
            ))}
          </defs>
          {placed.edges.map(({ edge, points }) => {
            const k = route.has(edge) ? "route" : "plain";
            return (
              <path
                key={`${edge.from} ${edge.to}`}
                d={edgePath(points)}
                className={`lineage-edge lineage-edge-${k}`}
                markerEnd={`url(#${marker}-${k})`}
              />
            );
          })}
        </svg>
        {placed.edges.map(({ edge, label }) => (
          <span
            key={`${edge.from} ${edge.to}`}
            className={`lineage-edge-label ${route.has(edge) ? "on-route" : ""}`}
            style={{ left: label.x, top: label.y }}
            aria-hidden
          >
            {edge.label}
          </span>
        ))}
        {placed.nodes.map(({ node, x, y, height }) => (
          <button
            key={node.id}
            ref={(el) => register(node.id, el)}
            type="button"
            className={`lineage-node lineage-node-${node.type}${node.type === "file" && node.madeBy === null ? " lineage-node-outside" : ""}`}
            style={{ left: x, top: y, width: NODE_WIDTH, height }}
            aria-pressed={node.id === selected}
            aria-current={node.id === trace.focus ? "true" : undefined}
            title={nodeTitle(node)}
            onClick={() => onSelect(node.id)}
          >
            <NodeCard n={node} />
          </button>
        ))}
      </div>
    </div>
  );
}

/**
 * The provenance of one file, drawn: the runs and files it was made from, or what was made from it. Built on the same
 * PROV document the File lineage tab offers for download.
 */
export function LineageGraph() {
  const { data, isLoading, error } = useLineage();
  const [params, setParams] = useSearchParams();
  const [picked, setPicked] = useState<string | null>(null);
  const buttons = useRef(new Map<string, HTMLButtonElement>());
  const focusNext = useRef<string | null>(null);

  const ix = useMemo(() => (data ? indexLineage(data) : null), [data]);
  const asked = params.get("trace");
  const target = asked ?? (data ? defaultTarget(data.files) : null);
  const focus = ix && target ? resolveTarget(ix, target) : null;
  const direction = DIRECTIONS.find((d) => d.id === params.get("dir"))?.id ?? "made_from";
  const trace = useMemo(() => (ix && focus ? traceFrom(ix, focus.id, direction) : null), [ix, focus, direction]);

  // The button that asked for another file is gone after the change, so the keyboard follows to what it asked for.
  useEffect(() => {
    const next = focusNext.current;
    if (next === null || !trace) return;
    focusNext.current = null;
    buttons.current.get(next)?.focus();
  }, [trace]);

  if (isLoading) return <Spinner label="Reading the ledgers" />;
  if (error || !data || !ix) {
    return (
      <div className="banner" role="alert">
        {error instanceof ApiError ? error.message : "The lineage could not be read."}
      </div>
    );
  }
  if (target === null) {
    return (
      <EmptyState
        title="Nothing to trace yet"
        detail="Runs record the hash of each file they read and write. The graph appears here after your next run."
      />
    );
  }

  const goTrace = (next: string, dir: Direction = "made_from", replace = false) => {
    setPicked(null);
    setParams(
      (prev) => {
        prev.set("ledger", "graph");
        prev.set("trace", next);
        if (dir === "made_from") prev.delete("dir");
        else prev.set("dir", dir);
        return prev;
      },
      { replace },
    );
  };
  const goto: Goto = {
    open: (id) => {
      const n = ix.nodes.get(id);
      if (trace?.nodes.some((t) => t.id === id)) {
        setPicked(id);
        buttons.current.get(id)?.focus();
        return;
      }
      // Not drawn: trace the file itself, or for a run a file next to it, so that the run is in the picture.
      const near = n?.type === "run" ? [picked ?? focus?.id, ...n.wrote, ...n.used].find((f) => f && (n.wrote.includes(f) || n.used.includes(f))) : id;
      const file = near ? ix.nodes.get(near) : undefined;
      if (file?.type !== "file") return;
      focusNext.current = id;
      goTrace(file.sha256, n?.type === "run" && !n.wrote.includes(file.id) ? "used_in" : "made_from");
      setPicked(id);
    },
    trace: (sha, dir) => {
      focusNext.current = `urn:sha256:${sha}`;
      goTrace(sha, dir);
    },
  };

  const controls = (
    <div className="row">
      <Picker files={data.files} value={focus?.paths[0] ?? target} onChange={(p) => goTrace(p, direction)} />
      <div className="row" role="group" aria-label="What to show" style={{ gap: 8 }}>
        {DIRECTIONS.map((d) => (
          <button
            key={d.id}
            type="button"
            className={`chip ${d.id === direction ? "chip-active" : ""}`}
            aria-pressed={d.id === direction}
            onClick={() => goTrace(asked ?? target, d.id, true)}
          >
            {d.label}
          </button>
        ))}
      </div>
    </div>
  );
  if (!focus || !trace) {
    return (
      <div className="stack">
        {controls}
        <EmptyState
          title="No recorded run read or wrote this file"
          detail={`${/^[0-9a-f]{64}$/.test(target) ? `The version ${shortSha(target)}` : target} is not in the ledger with a hash. It was added or changed outside a run, or by a run from before file hashes, so its origin is not known.`}
        />
      </div>
    );
  }

  const selected = trace.nodes.find((n) => n.id === picked) ?? focus;
  return (
    <div className="stack">
      {controls}
      <BrokenLedgers ledgers={data.ledgers} />
      <Findings focus={focus} ix={ix} direction={direction} goto={goto} />
      <div className="lineage-layout">
        <Canvas
          trace={trace}
          selected={selected.id}
          onSelect={setPicked}
          register={(id, el) => {
            if (el) buttons.current.set(id, el);
            else buttons.current.delete(id);
          }}
        />
        <section className="lineage-details stack" aria-label="Selected step">
          <div>
            <span className="lineage-kind">{KIND_NAME[selected.type]}</span>
            <h3>{nodeTitle(selected)}</h3>
          </div>
          {selected.type === "file" ? (
            <FileDetails n={selected} ix={ix} shown={selected.id === focus.id ? direction : null} goto={goto} />
          ) : selected.type === "run" ? (
            <RunDetails n={selected} ix={ix} goto={goto} />
          ) : (
            <SignoffDetails n={selected} ix={ix} goto={goto} />
          )}
        </section>
      </div>
      <p className="muted">
        Newest on top. Each arrow points from a step to what it rests on.
        {trace.total > trace.nodes.length
          ? ` Showing the nearest ${trace.nodes.length} of ${trace.total} steps; trace an earlier file to see further.`
          : ""}
      </p>
      <EpistemicBanner>{data.scope}</EpistemicBanner>
    </div>
  );
}
