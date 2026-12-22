import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { LineageFile, LineageLedger, LineageRun, LineageStatus, LineageVersion } from "../api/types";
import { Button, EmptyState, EpistemicBanner, ReceiptChip, Spinner, StatusBadge, type Tone } from "../kit";
import { formatBytes, shortSha, traceHref } from "../lib/lineage";
import { downloadText } from "../lib/robotics";

/** Under the ledger key, so whatever refreshes the ledger refreshes the lineage too. */
export const useLineage = () =>
  useQuery({ queryKey: ["ledger", "lineage"], queryFn: api.lineage, staleTime: 10_000 });

const STATUS: Record<LineageStatus, { tone: Tone; text: string; title: string }> = {
  current: { tone: "ok", text: "matches the ledger", title: "The file on disk is the version the last run wrote." },
  older_version: {
    tone: "fallback",
    text: "older version on disk",
    title: "The file on disk is a version an earlier run wrote, not the latest one.",
  },
  changed_outside_a_run: {
    tone: "refused",
    text: "changed outside a run",
    title: "The file on disk matches no version the ledger recorded: it was edited or replaced outside FormaMech.",
  },
  missing: { tone: "neutral", text: "missing", title: "The ledger recorded this file, but it is no longer in the project." },
  unhashed: {
    tone: "unverified",
    text: "recorded before file hashes",
    title: "Only older runs, which recorded paths without hashes, name this file.",
  },
  not_hashed: { tone: "unverified", text: "too large to hash", title: "The file is listed but was not hashed." },
  unreadable: { tone: "refused", text: "unreadable", title: "The file could not be read." },
};

const when = (t: string) => t.replace("T", " ").replace("Z", "");

/** A ledger whose hash chain does not verify, so what it says (a sign-off, a run) cannot be relied on. */
export function BrokenLedgers({ ledgers }: { ledgers: readonly LineageLedger[] }) {
  const broken = ledgers.filter((l) => !l.chain_intact);
  if (broken.length === 0) return null;
  return (
    <div className="banner" role="alert">
      {broken.map((l) => `${l.path}: ${l.errors.join("; ")}`).join(" · ")}
    </div>
  );
}

function RunRef({ run }: { run: LineageRun }) {
  return (
    <span>
      <Link to={`/c/${run.capability}`} className="mono">
        {run.capability}
      </Link>{" "}
      <span className="muted mono">
        #{run.index} · {run.client} · {when(run.timestamp_utc)}
      </span>
      {run.receipt_sha256 ? (
        <>
          {" "}
          <ReceiptChip sha={run.receipt_sha256} />
        </>
      ) : null}
    </span>
  );
}

function VersionRow({ v, onDisk, latest }: { v: LineageVersion; onDisk: boolean; latest: boolean }) {
  return (
    <li className="stack" style={{ gap: 4 }}>
      <div className="row" style={{ gap: 8 }}>
        <span className="mono" title={v.sha256}>
          {shortSha(v.sha256)}
        </span>
        <span className="muted mono">{formatBytes(v.bytes)}{v.tree ? " · folder" : ""}</span>
        {latest ? <span className="muted">latest</span> : null}
        {onDisk ? <StatusBadge tone="ok">on disk</StatusBadge> : null}
        <Link to={traceHref(v.sha256)}>Show in graph</Link>
      </div>
      <div className="muted">
        Made by {v.made_by ? <RunRef run={v.made_by} /> : "no recorded run"}
      </div>
      {v.inputs.length > 0 ? (
        <div className="muted">
          From:{" "}
          {v.inputs.map((i, n) => (
            <Fragment key={`${i.path}-${i.sha256}`}>
              {n > 0 ? ", " : ""}
              <span className="mono">{i.path}</span> <span className="mono">@{shortSha(i.sha256)}</span>
            </Fragment>
          ))}
        </div>
      ) : null}
      {v.used_by_count > 0 ? (
        <div className="muted">
          Read by {v.used_by_count} {v.used_by_count === 1 ? "run" : "runs"}, last{" "}
          <RunRef run={v.used_by[v.used_by.length - 1]!} />
        </div>
      ) : null}
      {v.signoffs.map((s) => (
        <div key={`${s.signature_sha256}-${s.timestamp_utc}`} className="row" style={{ gap: 8 }}>
          <StatusBadge tone={s.verdict === "APPROVED" ? "certified" : "refused"}>
            {s.verdict === "APPROVED" ? "signed off" : s.verdict.toLowerCase()}
          </StatusBadge>
          <span className="muted">
            by {s.reviewer_id} ({s.reviewer_role.toLowerCase().replace(/_/g, " ")}) · {when(s.timestamp_utc)}
          </span>
          <ReceiptChip sha={s.signature_sha256} />
        </div>
      ))}
    </li>
  );
}

function FileDetail({ f }: { f: LineageFile }) {
  return (
    <div className="stack" style={{ gap: 8 }}>
      {f.status === "changed_outside_a_run" && f.disk_sha256 ? (
        <p className="muted">
          On disk now: <span className="mono">{shortSha(f.disk_sha256)}</span>, which no run wrote. Re-run the step that
          makes it, or check who changed it, before you rely on it.
        </p>
      ) : null}
      <ul className="stack" style={{ gap: 12, margin: 0, paddingLeft: 0, listStyle: "none" }}>
        {f.versions.map((v, i) => (
          <VersionRow key={v.sha256} v={v} latest={i === 0} onDisk={v.sha256 === f.disk_sha256} />
        ))}
      </ul>
      {f.unhashed_runs.length > 0 ? (
        <p className="muted">
          Also named by {f.unhashed_runs.length} older {f.unhashed_runs.length === 1 ? "run" : "runs"} that recorded
          the path without a hash, last <RunRef run={f.unhashed_runs[f.unhashed_runs.length - 1]!} />.
        </p>
      ) : null}
    </div>
  );
}

/** Which run made each project file, from what, who signed it off, and whether the file is still that version. */
export function LineageView() {
  const qc = useQueryClient();
  const { data, isLoading, error } = useLineage();
  const [filter, setFilter] = useState("");
  const [onlyChanged, setOnlyChanged] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  if (isLoading) return <Spinner label="Reading the ledgers" />;
  if (error || !data) {
    return (
      <div className="banner" role="alert">
        {error instanceof ApiError ? error.message : "The lineage could not be read."}
      </div>
    );
  }
  const s = data.summary;
  if (s.files === 0) {
    return (
      <EmptyState
        title="No file lineage yet"
        detail="Runs now record the hash of each file they read and write. The files appear here after your next run."
      />
    );
  }

  const save = async () => {
    setSaveError(null);
    setSaved(null);
    try {
      const env = await api.invoke("governance.export_lineage", {}, false);
      if (!env.ok) {
        setSaveError(env.error_message ?? env.error_code ?? "export failed");
        return;
      }
      const path = (env.result as { jsonld_path?: string } | null)?.jsonld_path;
      setSaved(path ?? "lineage/prov.jsonld");
      for (const k of ["ledger", "files", "project"]) void qc.invalidateQueries({ queryKey: [k] });
    } catch (e) {
      setSaveError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const shown = data.files.filter(
    (f) => f.path.includes(filter.trim()) && (!onlyChanged || f.status === "changed_outside_a_run" || f.status === "older_version"),
  );
  return (
    <div className="stack">
      <div className="row spread">
        <div className="row" style={{ gap: 8 }}>
          {data.ledgers.map((l) => (
            <StatusBadge key={l.path} tone={l.chain_intact ? "ok" : "refused"}>
              {l.kind === "harness" ? "session ledger" : l.path} {l.chain_intact ? "intact" : "broken"}
            </StatusBadge>
          ))}
        </div>
        <div className="row">
          <Button
            onClick={() =>
              downloadText("prov.jsonld", JSON.stringify(data.jsonld, null, 2) + "\n", "application/ld+json")
            }
          >
            Download PROV (JSON-LD)
          </Button>
          <Button onClick={() => void save()}>Save to project</Button>
        </div>
      </div>
      <p className="muted">
        {s.files} files in {s.file_versions} versions from {s.runs_with_file_hashes} of {s.runs} runs
        {s.signoffs > 0 ? `, ${s.signoffs} ${s.signoffs === 1 ? "sign-off" : "sign-offs"}` : ""}
        {s.audit_events > s.signoffs ? `, ${s.audit_events - s.signoffs} serving events` : ""}.
        {s.runs > s.runs_with_file_hashes
          ? ` ${s.runs - s.runs_with_file_hashes} older runs recorded paths without hashes.`
          : ""}
      </p>
      {saved ? (
        <p className="muted" role="status">
          Saved to <span className="mono">{saved}</span>.
        </p>
      ) : null}
      {saveError ? (
        <div className="banner" role="alert">
          {saveError}
        </div>
      ) : null}
      <BrokenLedgers ledgers={data.ledgers} />
      <EpistemicBanner>{data.scope}</EpistemicBanner>
      <div className="row">
        <input
          aria-label="Filter by file"
          placeholder="Filter by file"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          style={{ width: 260 }}
        />
        <label className="row muted" style={{ gap: 6 }}>
          <input type="checkbox" checked={onlyChanged} onChange={(e) => setOnlyChanged(e.target.checked)} /> Only files
          that differ from the ledger
        </label>
        <span className="muted">
          {shown.length} of {data.files.length} shown
          {s.files > s.files_listed ? ` (newest ${s.files_listed} of ${s.files})` : ""}
        </span>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th>File</th>
            <th>On disk</th>
            <th>Versions</th>
            <th>Last made by</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((f) => {
            const st = STATUS[f.status];
            const latest = f.versions[0];
            const signed = f.versions.some((v) => v.signoffs.some((x) => x.verdict === "APPROVED"));
            const isOpen = open === f.path;
            return (
              <Fragment key={f.path}>
                <tr>
                  <td className="mono">
                    <button
                      type="button"
                      className="btn btn-tertiary mono"
                      aria-expanded={isOpen}
                      onClick={() => setOpen(isOpen ? null : f.path)}
                    >
                      {f.path}
                    </button>
                    {signed ? (
                      <>
                        {" "}
                        <StatusBadge tone="certified">signed off</StatusBadge>
                      </>
                    ) : null}
                  </td>
                  <td>
                    <span title={st.title}>
                      <StatusBadge tone={st.tone}>{st.text}</StatusBadge>
                    </span>
                  </td>
                  <td className="mono">{f.versions.length}</td>
                  <td>{latest?.made_by ? <RunRef run={latest.made_by} /> : <span className="muted">none recorded</span>}</td>
                </tr>
                {isOpen ? (
                  <tr>
                    <td colSpan={4}>
                      <FileDetail f={f} />
                    </td>
                  </tr>
                ) : null}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
