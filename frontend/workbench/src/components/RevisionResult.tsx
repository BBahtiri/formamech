import { useQuery } from "@tanstack/react-query";
import { Fragment } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Envelope, PreviewMesh } from "../api/types";
import { Button, Card, EpistemicBanner, ReceiptChip, Spinner, Stat, StatusBadge } from "../kit";
import { inWorkspace, type FacePaint } from "../lib/faceRoles";
import {
  CHECK_REVISION,
  DECISION_TONE,
  DECISION_WORDS,
  needsALook,
  nextLinks,
  type RevisionDoc,
} from "../lib/revision";
import { PartFaces } from "./PartFaces";

const NOWRAP = { whiteSpace: "nowrap" } as const;

/** The new shape with the faces that are not as before painted. */
function ChangedFaces({ doc }: { doc: RevisionDoc }) {
  const path = inWorkspace(doc.revision_dir, "geometry_3d/preview_3d.json");
  const mesh = useQuery({
    queryKey: ["preview-mesh", path, doc.receipt_sha256],
    queryFn: () => api.artifactJson<PreviewMesh>(path),
  });
  if (mesh.isLoading) return <Spinner />;
  if (!mesh.data) return <span className="muted">The new shape could not be drawn.</span>;
  const roles: Record<string, FacePaint> = {};
  for (const tag of doc.shape.faces.changed) roles[tag] = "changed";
  for (const tag of doc.shape.faces.new) roles[tag] = "added";
  return (
    <PartFaces
      mesh={mesh.data}
      roles={roles}
      legend={[
        ["changed", "changed face"],
        ["added", "new or moved face"],
        ["free", "as before"],
      ]}
      height={260}
    />
  );
}

/** A revision check: the decision, what changed, and every requirement old against new. */
export function RevisionResult({ doc }: { doc: RevisionDoc }) {
  const open = doc.rows.filter(needsALook).length;
  const report = doc.markdown_path ?? inWorkspace(doc.revision_dir, "certification_3d/revision_report.md");
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>
            {doc.after.step_file} compared with {doc.before.step_file}
          </h3>
          <StatusBadge tone={DECISION_TONE[doc.decision]}>{DECISION_WORDS[doc.decision]}</StatusBadge>
        </div>
        <p style={{ margin: 0 }}>{doc.shape.summary}</p>
        <span className="muted">
          {open} of {doc.rows.length} checks need a look. New version in{" "}
          <span className="mono">{doc.revision_dir}</span>, old one in <span className="mono">{doc.workspace_dir}</span>.{" "}
          <span className="mono">{doc.solves}</span> FEM solves.
        </span>
        {doc.blocked_reason ? (
          <div className="banner banner-danger" role="alert">
            <span>
              {doc.blocked_reason}. <Link to="/p/geometry">State the supports and loads of the new version</Link>, then
              check it again.
            </span>
          </div>
        ) : null}
        {doc.notes.map((n) => (
          <span key={n} className="muted">
            {n}
          </span>
        ))}
        <div style={{ overflowX: "auto" }}>
          <table className="table" aria-label="Requirements, old and new">
            <thead>
              <tr>
                <th scope="col">Requirement</th>
                <th scope="col">Limit</th>
                <th scope="col">Old</th>
                <th scope="col">New</th>
                <th scope="col">Change</th>
                <th scope="col">Decision</th>
              </tr>
            </thead>
            <tbody>
              {doc.rows.map((r) => (
                <tr key={r.id}>
                  <td>
                    {r.label}
                    {needsALook(r) ? (
                      <span className="muted" style={{ display: "block" }}>
                        {r.why}
                        {nextLinks(r, doc.revision_dir).map((l) => (
                          <Fragment key={l.to}>
                            {" "}
                            <Link to={l.to}>{l.label}</Link>
                          </Fragment>
                        ))}
                      </span>
                    ) : null}
                  </td>
                  <td className="mono" style={NOWRAP}>{r.limit ?? ""}</td>
                  <td className="mono" style={NOWRAP}>{r.before}</td>
                  <td className="mono" style={NOWRAP}>{r.after}</td>
                  <td className="mono" style={NOWRAP}>
                    {r.change_percent === null ? "" : `${r.change_percent >= 0 ? "+" : ""}${r.change_percent.toFixed(1)}%`}
                  </td>
                  <td style={NOWRAP}>
                    <StatusBadge tone={DECISION_TONE[r.decision]}>{DECISION_WORDS[r.decision]}</StatusBadge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {doc.shape.identical ? null : <ChangedFaces doc={doc} />}
        {doc.earlier_results.length > 0 ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">Earlier results</span>
            {doc.earlier_results.map((e) => (
              <span key={e.name}>
                {e.name}: {e.holds ? "still holds" : "no longer holds"} <span className="muted">({e.why})</span>
              </span>
            ))}
          </div>
        ) : null}
        <div className="row">
          <Button variant="tertiary" onClick={() => void api.downloadArtifact(report)}>
            Download the report
          </Button>
          <ReceiptChip sha={doc.receipt_sha256} />
        </div>
        <EpistemicBanner>{doc.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

/** A run of the revision check: its result, or before the run what it takes. */
export function RevisionOfRun({ env }: { env: Envelope }) {
  if (env.capability !== CHECK_REVISION || !env.ok || !env.result) return null;
  if (!env.dry_run) return <RevisionResult doc={env.result as unknown as RevisionDoc} />;
  const plan = (env.result as { details?: { estimated_solves: number; revision_dir: string } }).details;
  if (!plan) return null;
  return (
    <div className="grid grid-3">
      <Stat
        label="FEM solves (estimate)"
        value={plan.estimated_solves}
        hint={`the new version goes to ${plan.revision_dir}`}
      />
    </div>
  );
}
