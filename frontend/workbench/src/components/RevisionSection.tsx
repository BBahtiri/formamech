import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, CostChip, EmptyState, Spinner } from "../kit";
import { keptChoice } from "../lib/methodChoice";
import { useFiles, useProject } from "../lib/queries";
import { CHECK_REVISION, REVISION_FILE, type RevisionDoc } from "../lib/revision";
import { useHashScroll } from "../lib/scroll";
import { CapabilityTool } from "./CapabilityTool";
import { JobCard } from "./JobCard";
import { RevisionResult } from "./RevisionResult";

const NAME = (workspace: string) => (workspace === "." ? "this project" : workspace);
/** A folder that a revision check made for a new version, which may not have been accepted. */
const NEW_VERSION = /(^|_)rev\d+$/;

/** Revision checks saved in the project, newest first. Open one to read it again without a new solve. */
function EarlierRevisions() {
  const files = useFiles([".json"]).data ?? [];
  const rows = files.filter((f) => f.path.endsWith(REVISION_FILE));
  const [open, setOpen] = useState("");
  const row = rows.find((r) => r.path === open);
  const doc = useQuery({
    queryKey: ["revision-check", row?.path, row?.mtime],
    queryFn: () => api.artifactJson<RevisionDoc>(row!.path),
    enabled: row !== undefined,
  });
  if (rows.length === 0) return null;
  return (
    <section className="stack" aria-label="Earlier revision checks">
      <h3 style={{ margin: 0 }}>Earlier revision checks</h3>
      <div className="row">
        {rows.map((r) => (
          <button
            key={r.path}
            type="button"
            className={`chip ${open === r.path ? "chip-active" : ""}`}
            aria-pressed={open === r.path}
            onClick={() => setOpen(open === r.path ? "" : r.path)}
          >
            {r.path.slice(0, -REVISION_FILE.length - 1) || "this project"}
          </button>
        ))}
      </div>
      {row && doc.isLoading ? <Spinner /> : null}
      {row && doc.isError ? <p className="muted">That check could not be read.</p> : null}
      {row && doc.data ? <RevisionResult doc={doc.data} /> : null}
    </section>
  );
}

/**
 * Certify: check a new CAD version of a part against what the old one had to do. The supports, loads and requirements
 * are taken from the old part, so choosing the new file is all it takes.
 */
export function RevisionSection() {
  const project = useProject().data;
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [workspace, setWorkspace] = useState("");
  const [rebuild, setRebuild] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const briefs = (project?.briefs ?? []).filter((b) => b.status === "present");
  // The part itself is compared with unless the user picks a newer version of it, which may have been turned down.
  const parts = briefs.filter((b) => !NEW_VERSION.test(b.workspace));
  const passed = parts.find((b) => project?.part_checks?.some((c) => c.workspace === b.workspace && c.verdict === "PASS"));
  const chosen = briefs.find((b) => b.workspace === workspace) ?? passed ?? parts[0] ?? briefs[0];
  const quick = useQuery({
    queryKey: ["method-choice", chosen?.workspace],
    queryFn: () => keptChoice(chosen!.workspace),
    enabled: chosen !== undefined,
    retry: false,
  });
  const hasQuickAnswers = quick.data?.chosen === "interpolation" || quick.data?.chosen === "reduced_order_model";
  useHashScroll("revision", project !== undefined);
  if (!project) return <Spinner />;

  const run = async (file: File | undefined) => {
    if (!file || !chosen) return;
    // The new version passes or not; the one it was compared with stays chosen.
    setWorkspace(chosen.workspace);
    setBusy(true);
    setError(null);
    try {
      const up = await api.upload(file);
      const job = await api.submitJob(
        CHECK_REVISION,
        { workspace_dir: chosen.workspace, step_path: up.path, ...(rebuild && hasQuickAnswers ? { rebuild_quick_answers: true } : {}) },
        false,
      );
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section id="revision" className="stack" aria-labelledby="revision-title">
      <h2 id="revision-title" style={{ margin: 0 }}>
        Check a new version
      </h2>
      {chosen ? (
        <Card>
          <div className="stack">
            <h3 style={{ margin: 0 }}>Changed the part in CAD?</h3>
            <p className="muted">
              Choose the new file. It is checked under the same supports, loads and requirements, and you get old against
              new with pass, review, fail, solve again or test needed for each. The old version is not touched.
            </p>
            <div className="row">
              <label className="row muted" style={{ gap: 6 }}>
                Old version
                <select aria-label="Old version" style={{ width: "auto" }} value={chosen.workspace} onChange={(e) => setWorkspace(e.target.value)}>
                  {briefs.map((b) => (
                    <option key={b.workspace} value={b.workspace}>
                      {NAME(b.workspace)}
                    </option>
                  ))}
                </select>
              </label>
              {hasQuickAnswers ? (
                <label className="row muted" style={{ gap: 6 }}>
                  <input type="checkbox" checked={rebuild} onChange={(e) => setRebuild(e.target.checked)} />
                  Also rebuild quick answers for the new shape (more solves)
                </label>
              ) : null}
              <input
                ref={input}
                type="file"
                accept=".step,.stp,.stl"
                hidden
                aria-label="CAD file of the new version"
                onChange={(e) => {
                  void run(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
              <Button variant="secondary" disabled={busy} onClick={() => input.current?.click()}>
                Choose the new CAD file
              </Button>
              {busy ? <Spinner label="Starting" /> : null}
              <CostChip cost="SOLVER_ORACLE" />
            </div>
            {error ? (
              <div className="banner banner-danger" role="alert">
                {error}
              </div>
            ) : null}
            {jobId ? <JobCard jobId={jobId} /> : null}
            <details>
              <summary className="muted" style={{ cursor: "pointer" }}>
                More options: mesh size, new faces for supports and loads, corner radius, dry run
              </summary>
              <CapabilityTool
                // The form keeps what it was first given, so another old version starts it again.
                key={chosen.workspace}
                capability={CHECK_REVISION}
                title="All options"
                intro="Every setting of the check, for a file that is already in the project."
                initial={{ workspace_dir: chosen.workspace }}
                runLabel="Check the new version"
                // The run shows its table where every run of this capability does.
                view={() => null}
              />
            </details>
          </div>
        </Card>
      ) : (
        <EmptyState
          title="No part to compare with yet"
          detail="Once a part has its supports and loads, you can check new CAD versions of it here."
          action={<Link to="/p/geometry">Open Geometry</Link>}
        />
      )}
      <EarlierRevisions />
    </section>
  );
}
