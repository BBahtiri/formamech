import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { CandidateRankBy, RankingDoc, RankingRow } from "../api/types";
import { Button, Card, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import {
  FAMILIES,
  MAX_CANDIDATES,
  RANK_BY,
  candidateStepFiles,
  planCandidates,
  rankArguments,
} from "../lib/candidates";
import { useCapability, useFiles, useProject, useSession } from "../lib/queries";
import { CandidatesResult } from "./CandidatesResult";
import { JobCard } from "./JobCard";

function EarlierRanking({ row }: { row: RankingRow }) {
  const doc = useQuery({
    queryKey: ["ranking", row.path, row.mtime],
    queryFn: () => api.artifactJson<RankingDoc>(row.path),
  });
  if (doc.isLoading) return <Spinner />;
  if (!doc.data) return <p className="muted">That ranking could not be read.</p>;
  const dir = row.path.split("/").slice(0, -1).join("/");
  return (
    <CandidatesResult
      doc={{ ...doc.data, ranking_path: row.path, csv_path: `${dir}/ranking.csv`, workspace_dir: row.workspace }}
    />
  );
}

function EarlierRankings({ rows }: { rows: RankingRow[] }) {
  const [open, setOpen] = useState("");
  if (rows.length === 0) return null;
  return (
    <section className="stack" aria-label="Earlier rankings">
      <h3 style={{ margin: 0 }}>Earlier rankings</h3>
      <div className="row">
        {rows.map((r) => (
          <button
            key={r.path}
            type="button"
            className={`chip ${open === r.path ? "chip-active" : ""}`}
            onClick={() => setOpen(open === r.path ? "" : r.path)}
          >
            {r.workspace === "." ? "this project" : r.workspace} · {r.certified_parts ?? 0} of {r.n_candidates ?? 0} pass
          </button>
        ))}
      </div>
      {open ? <EarlierRanking row={rows.find((r) => r.path === open) as RankingRow} /> : null}
    </section>
  );
}

const DEFAULT_COUNTS: Record<string, number> = {
  "parametric-holed-block": 2,
  "parametric-l-bracket": 2,
  "parametric-mounting-lug": 0,
};

/**
 * Compare candidate parts against the design brief: variants of the built-in families, STEP files of the project,
 * and the current part. Each is checked as one part is on the Certify page, then ranked.
 */
export function CandidatesSection() {
  const project = useProject().data;
  const session = useSession().data;
  const cap = useCapability("design.rank_candidates_3d").data;
  const stepFiles = candidateStepFiles(useFiles([".step", ".stp"]).data ?? []);
  const qc = useQueryClient();
  const [workspace, setWorkspace] = useState("");
  const [includeCurrent, setIncludeCurrent] = useState(true);
  const [counts, setCounts] = useState<Record<string, number>>(DEFAULT_COUNTS);
  const [steps, setSteps] = useState<string[]>([]);
  const [heldOut, setHeldOut] = useState(true);
  const [rankBy, setRankBy] = useState<CandidateRankBy>("lightest");
  const [mesh, setMesh] = useState(6);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!project) return <Spinner />;
  const briefs = (project.briefs ?? []).filter((b) => b.status === "present");
  const chosen = briefs.find((b) => b.workspace === workspace) ?? briefs[0];
  const plan = planCandidates({ includeCurrent, familyCounts: counts, steps: steps.length, heldOut });
  const remaining = session?.snapshot.metadata.fem_solves_remaining;
  const tooMany = plan.candidates > MAX_CANDIDATES;
  const overBudget = remaining !== undefined && plan.solves > remaining;

  const run = async () => {
    if (!chosen) return;
    setBusy(true);
    setError(null);
    try {
      const job = await api.submitJob(
        "design.rank_candidates_3d",
        rankArguments({ workspace: chosen.workspace, includeCurrent, familyCounts: counts, stepPaths: steps, heldOut, rankBy, meshSizeMm: mesh }),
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
    <section className="stack" aria-labelledby="candidates-title">
      <h2 id="candidates-title" style={{ margin: 0 }}>
        Compare candidates against your brief
      </h2>
      {chosen ? (
        <Card>
          <div className="stack">
            <p className="muted">
              Checks several parts against the one brief you stated on Geometry and ranks them: parts that pass first,
              then by the criterion you pick. A changed version of your part, such as a new STEP file from your CAD tool,
              is held and loaded at the same places as your part. Any other candidate is matched by the side of its
              bounding box where your clamped and loaded faces are; if it has no face there it is listed as having no
              matching face, never guessed. Every
              part is solved as on the Certify page, and the one on top gets the full check. <Link to="/p/geometry">Change the brief</Link>
            </p>
            <fieldset className="stack" style={{ border: 0, padding: 0, margin: 0 }}>
              <legend className="eyebrow">Variants to draw</legend>
              <div className="row">
                {FAMILIES.map((f) => (
                  <label key={f.id} className="row" style={{ gap: 6 }} title={f.detail}>
                    <input
                      type="number"
                      min={0}
                      max={12}
                      aria-label={`${f.label} variants`}
                      style={{ width: 64 }}
                      value={counts[f.id] ?? 0}
                      onChange={(e) => setCounts({ ...counts, [f.id]: Math.max(0, Math.min(12, Number(e.target.value) || 0)) })}
                    />
                    {f.label}
                  </label>
                ))}
              </div>
            </fieldset>
            {stepFiles.length > 0 ? (
              <fieldset className="stack" style={{ border: 0, padding: 0, margin: 0 }}>
                <legend className="eyebrow">STEP files in this project</legend>
                <div className="row">
                  {stepFiles.map((f) => (
                    <button
                      key={f.path}
                      type="button"
                      aria-pressed={steps.includes(f.path)}
                      className={`chip ${steps.includes(f.path) ? "chip-active" : ""}`}
                      onClick={() => setSteps(steps.includes(f.path) ? steps.filter((p) => p !== f.path) : [...steps, f.path])}
                    >
                      {f.path}
                    </button>
                  ))}
                </div>
              </fieldset>
            ) : null}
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
                <input type="checkbox" checked={includeCurrent} onChange={(e) => setIncludeCurrent(e.target.checked)} />
                Include the current part
              </label>
              <label className="row muted" style={{ gap: 6 }}>
                <input type="checkbox" checked={heldOut} onChange={(e) => setHeldOut(e.target.checked)} />
                Also try the load turned up and turned (3 solves each instead of 1)
              </label>
            </div>
            <div className="row">
              <label className="row muted" style={{ gap: 6 }}>
                Rank by
                <select aria-label="Rank by" style={{ width: "auto" }} value={rankBy} onChange={(e) => setRankBy(e.target.value as CandidateRankBy)}>
                  {RANK_BY.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="row muted" style={{ gap: 6 }} title="Mesh size of the variants and STEP files. The current part keeps its own mesh.">
                Mesh size (mm)
                <input
                  type="number"
                  min={2}
                  max={30}
                  step={0.5}
                  aria-label="Mesh size"
                  style={{ width: 80 }}
                  value={mesh}
                  onChange={(e) => setMesh(Math.max(2, Math.min(30, Number(e.target.value) || 6)))}
                />
              </label>
            </div>
            <div className="row">
              <Button variant="primary" disabled={busy || plan.candidates < 1 || tooMany} onClick={() => void run()}>
                Compare {plan.candidates} candidate{plan.candidates === 1 ? "" : "s"}
              </Button>
              {busy ? <Spinner label="Starting" /> : null}
              <CostChip cost="SOLVER_ORACLE" />
              <span className="muted" role="status">
                about {plan.solves + plan.leaderSolves} exact solves
                {remaining !== undefined ? `, ${remaining} left in this session` : ""}
              </span>
            </div>
            {tooMany ? (
              <div className="banner banner-danger" role="alert">
                At most {MAX_CANDIDATES} candidates at a time. Ask for fewer.
              </div>
            ) : null}
            {overBudget ? (
              <div className="banner" role="note">
                That is more exact solves than this session has left. The run checks as many as it can, the current part
                first, then the variants, then the STEP files, and lists the rest as not run.
              </div>
            ) : null}
            {error ? (
              <div className="banner banner-danger" role="alert">
                {error}
              </div>
            ) : null}
            {jobId ? (
              <JobCard jobId={jobId} renderResult={(e) => (e.ok && e.result ? <CandidatesResult doc={e.result as unknown as RankingDoc} /> : null)} />
            ) : null}
            {cap ? <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner> : null}
          </div>
        </Card>
      ) : (
        <EmptyState
          title="State the supports and loads first"
          detail="Candidates are checked against one brief: which faces are held, which are loaded, and what the part is made of. State it on the Geometry page, then come back."
          action={<Link to="/p/geometry">Open Geometry</Link>}
        />
      )}
      <EarlierRankings rows={project.rankings ?? []} />
    </section>
  );
}
