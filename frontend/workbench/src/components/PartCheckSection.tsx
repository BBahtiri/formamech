import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { PartCheckDoc, PartCheckRow } from "../api/types";
import { Button, Card, CostChip, EmptyState, Spinner } from "../kit";
import { inWorkspace } from "../lib/faceRoles";
import { useProject } from "../lib/queries";
import { CapabilityTool } from "./CapabilityTool";
import { JobCard } from "./JobCard";
import { PartCheckResult, VERDICT_LABEL } from "./PartCheckResult";

/** A saved report plus the paths of its sibling files, which are not part of the hashed report itself. */
export function withPaths(doc: PartCheckDoc, row: PartCheckRow): PartCheckDoc {
  const dir = row.path.split("/").slice(0, -1).join("/");
  return {
    ...doc,
    workspace_dir: row.workspace,
    report_path: row.path,
    passport_path: `${dir}/credibility_passport.json`,
    fields_npz: inWorkspace(row.workspace, "results_3d/part_check_fields.npz"),
  };
}

function EarlierCheck({ row, onCheckAgain }: { row: PartCheckRow; onCheckAgain: () => void }) {
  const doc = useQuery({
    queryKey: ["part-check", row.path, row.mtime],
    queryFn: () => api.artifactJson<PartCheckDoc>(row.path),
  });
  if (doc.isLoading) return <Spinner />;
  if (!doc.data) return <p className="muted">That report could not be read.</p>;
  return <PartCheckResult doc={withPaths(doc.data, row)} onCheckAgain={onCheckAgain} />;
}

/** Earlier checks in this project, newest first. Open one to see its numbers again without a new solve. */
function EarlierChecks({ rows, onCheckAgain }: { rows: PartCheckRow[]; onCheckAgain: (workspace: string) => void }) {
  const [open, setOpen] = useState("");
  if (rows.length === 0) return null;
  const row = rows.find((r) => r.path === open);
  return (
    <section className="stack" aria-label="Earlier checks">
      <h3 style={{ margin: 0 }}>Earlier checks</h3>
      <div className="row">
        {rows.map((r) => (
          <button
            key={r.path}
            type="button"
            className={`chip ${open === r.path ? "chip-active" : ""}`}
            onClick={() => setOpen(open === r.path ? "" : r.path)}
          >
            {r.workspace === "." ? "this project" : r.workspace}
            {r.verdict ? ` · ${VERDICT_LABEL[r.verdict]}` : ""}
          </button>
        ))}
      </div>
      {row ? (
        <EarlierCheck
          row={row}
          onCheckAgain={() => {
            setOpen("");
            onCheckAgain(row.workspace);
          }}
        />
      ) : null}
    </section>
  );
}

/**
 * Check your own part against the design brief: exact solve, the Tier 0 and Tier 1.25 checks, and two held-out
 * loads. The brief is stated once on the Geometry page. One click runs it; every other option is under "More options".
 */
export function PartCheckSection() {
  const project = useProject().data;
  const qc = useQueryClient();
  const [workspace, setWorkspace] = useState("");
  const [heldOut, setHeldOut] = useState(true);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!project) return <Spinner />;
  const briefs = (project.briefs ?? []).filter((b) => b.status === "present");
  const stale = (project.briefs ?? []).filter((b) => b.status === "stale");
  const drifted = (project.briefs ?? []).filter((b) => b.status === "drifted");
  const checks = project.part_checks ?? [];
  const chosen = briefs.find((b) => b.workspace === workspace) ?? briefs[0];

  const run = async (dir: string) => {
    setWorkspace(dir);
    setBusy(true);
    setError(null);
    try {
      const job = await api.submitJob("certify.check_part_3d", { workspace_dir: dir, held_out: heldOut }, false);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="stack" aria-labelledby="part-check-title">
      <h2 id="part-check-title" style={{ margin: 0 }}>
        Check your part
      </h2>
      {chosen ? (
        <Card>
          <div className="stack">
            <h3 style={{ margin: 0 }}>Does the part meet its brief?</h3>
            <p className="muted">
              Solves your part under the loads you stated and runs the Tier 0 and Tier 1.25 checks. Then it follows the
              peak stress onto finer meshes until it holds, and solves again with the load turned up and its direction
              turned. If the part does not pass, it ranks the faces to change first.
              Brief: {chosen.face_count} faces set, {chosen.material ?? "material"}, safety factor{" "}
              {chosen.safety_factor_target ?? "target"}. <Link to="/p/geometry">Change the brief</Link>
            </p>
            <div className="row">
              {briefs.length > 1 ? (
                <select aria-label="Part" style={{ width: "auto" }} value={chosen.workspace} onChange={(e) => setWorkspace(e.target.value)}>
                  {briefs.map((b) => (
                    <option key={b.workspace} value={b.workspace}>
                      {b.workspace}
                    </option>
                  ))}
                </select>
              ) : null}
              <label className="row muted" style={{ gap: 6 }}>
                <input type="checkbox" checked={heldOut} onChange={(e) => setHeldOut(e.target.checked)} />
                Also try the load turned up and turned (2 more solves)
              </label>
              <Button variant="primary" disabled={busy} onClick={() => void run(chosen.workspace)}>
                Check the part
              </Button>
              {busy ? <Spinner label="Starting" /> : null}
              <CostChip cost="SOLVER_ORACLE" />
            </div>
            {error ? (
              <div className="banner banner-danger" role="alert">
                {error}
              </div>
            ) : null}
            {jobId ? (
              <JobCard jobId={jobId} renderResult={(e) => (e.ok && e.result ? <PartCheckResult doc={e.result as unknown as PartCheckDoc} onCheckAgain={() => void run(chosen.workspace)} /> : null)} />
            ) : null}
            <details>
              <summary className="muted" style={{ cursor: "pointer" }}>
                More options: corner radius, load factor, direction shift, safety factor, sensitivities, dry run
              </summary>
              <CapabilityTool
                capability="certify.check_part_3d"
                title="All options"
                intro="Every setting of the check. Leave a field empty to use the value from the brief."
                initial={{ workspace_dir: chosen.workspace }}
                runLabel="Check the part"
                view={(r) => <PartCheckResult doc={r as unknown as PartCheckDoc} />}
              />
            </details>
          </div>
        </Card>
      ) : (
        <EmptyState
          title={
            drifted.length > 0
              ? "The supports or loads changed after the brief was saved"
              : stale.length > 0
                ? "The brief belongs to an earlier geometry"
                : "State the supports and loads first"
          }
          detail={
            drifted.length > 0
              ? "Something else (for example the classic interface) edited the faces, so the brief no longer says what an analysis would solve. Open the brief on the Geometry page and save it again."
              : stale.length > 0
                ? "The part changed after the brief was saved, so face tags may no longer mean the same faces. Review the brief on the Geometry page and save it again."
                : "Say which faces are held and which are loaded, and what the part is made of. Then it can be checked."
          }
          action={<Link to="/p/geometry">Open Geometry</Link>}
        />
      )}
      <EarlierChecks rows={checks} onCheckAgain={(dir) => void run(dir)} />
    </section>
  );
}
