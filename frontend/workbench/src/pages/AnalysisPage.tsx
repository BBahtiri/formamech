import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { AnalysisResult } from "../components/AnalysisResult";
import { BriefNotice } from "../components/BriefNotice";
import { MeshPanel } from "../components/MeshPanel";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { JobCard } from "../components/JobCard";
import { RESUME } from "../lib/convergence";
import { ResultView } from "./ResultView";
import { Card, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import type { Envelope } from "../api/types";
import { capabilityLabel } from "../lib/labels";
import type { FormPatch } from "../lib/robotSelection";
import { useCapabilities, useCapability, useProject } from "../lib/queries";
import { TEST_PIECE, partFolders, runsOnEither, schemaFor } from "../lib/runTarget";

const title = (name: string) => capabilityLabel(name);

// Starting values for the test piece that converge, shown in the form where the schema names no default.
const PRESETS: Record<string, Record<string, unknown>> = {
  "fem.solve_follower_pressure_3d": { pressure_mpa: 0.02, load_steps: 4 },
};

function Runner({ name, prefill, onTestPiece }: { name: string; prefill?: Record<string, unknown>; onTestPiece: boolean }) {
  const { data: cap } = useCapability(name);
  const details = (e: Envelope) => <AnalysisResult env={e} />;
  const [jobId, setJobId] = useState<string | null>(null);
  const [env, setEnv] = useState<Envelope | null>(null);
  // What a run started again from its result changed, so the form shows what is running.
  const [change, setChange] = useState<FormPatch | null>(null);
  const patches = useMemo(() => [change], [change]);
  const parts = partFolders(useProject().data);
  const [picked, setPicked] = useState<string | null>(onTestPiece ? TEST_PIECE : null);
  const target = picked ?? parts[0] ?? TEST_PIECE;
  const either = cap !== undefined && runsOnEither(cap.input_schema);
  const folders = parts.join("\n");
  const shown = useMemo(
    () => (cap ? { ...cap, input_schema: schemaFor(cap.input_schema, target, folders.split("\n").filter(Boolean)) } : cap),
    [cap, target, folders],
  );
  if (!cap || !shown) return <Spinner />;
  const start = { ...(either && target !== TEST_PIECE ? { workspace_dir: target } : PRESETS[cap.name]), ...prefill };
  return (
    <div className="stack">
      <div className="row">
        <h3 style={{ margin: 0 }}>{title(cap.name)}</h3>
        <CostChip cost={cap.cost_class} />
      </div>
      <p className="muted">{cap.summary}</p>
      {either ? (
        <label className="row">
          <span className="muted">Run on</span>
          <select aria-label="Run on" style={{ width: "auto" }} value={target} onChange={(e) => setPicked(e.target.value)}>
            {parts.map((folder) => (
              <option key={folder} value={folder}>
                {parts.length === 1 ? "Your part" : `Your part in ${folder}`}
              </option>
            ))}
            <option value={TEST_PIECE}>A built-in test piece</option>
          </select>
        </label>
      ) : null}
      <CapabilityRunner
        key={`${cap.name}:${JSON.stringify(start)}`}
        cap={shown}
        initial={start}
        patches={patches}
        onJob={(j) => {
          setEnv(null);
          setJobId(j.id);
        }}
        onResult={(e) => {
          setJobId(null);
          setEnv(e);
        }}
      />
      {jobId ? (
        <JobCard
          jobId={jobId}
          renderResult={details}
          onRetry={(job, { [RESUME]: _resumed, ...changed }) => {
            // The form describes the problem. The file a run goes on from fits only that problem, so
            // left in the form it would have the next, edited run refused.
            setChange((last) => ({ version: (last?.version ?? 0) + 1, apply: (form) => ({ ...form, ...changed }) }));
            setJobId(job.id);
          }}
        />
      ) : null}
      {env ? <ResultView env={env}>{details(env)}</ResultView> : null}
      <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner>
    </div>
  );
}

/** Analysis hub: choose the physics, run it as a job, look at the fields. */
export function AnalysisPage() {
  const project = useProject().data;
  const caps = useCapabilities().data ?? [];
  const types = useMemo(() => caps.filter((c) => c.page === "analysis"), [caps]);
  const [params] = useSearchParams();
  const [chosen, setChosen] = useState<string>("");
  // A link such as /p/analysis?physics=fem.solve_tendon_continuum_3d opens that physics.
  const requested = params.get("physics");
  useEffect(() => {
    if (requested && types.some((c) => c.name === requested)) setChosen(requested);
  }, [requested, types]);
  // The soft-robot cards ask for the test piece, which a design brief for some other part would hide.
  const onTestPiece = params.get("on") === "test-piece";
  // The modulus can arrive from the Validate page, where a calibrated material suggests one.
  const modulus = Number(params.get("youngs_modulus_mpa"));
  const prefill = Number.isFinite(modulus) && modulus > 0 ? { youngs_modulus_mpa: modulus } : undefined;
  const groups: [string, typeof types][] = [
    ["Structural", types.filter((c) => c.name.startsWith("fem."))],
    ["Multiphysics", types.filter((c) => c.name.startsWith("multiphysics."))],
  ];

  // Without a meshed part there is nothing to analyse: one empty state that says where to go, not three.
  const noPart = !!project && project.previews.length === 0;

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">Build</span>
        <h1>Analysis</h1>
        <p className="muted">
          Pick the physics you care about, run it, and see the resulting fields on your part. Solves run in the
          background so you can keep working.
        </p>
      </div>

      <BriefNotice />

      <Card>
        <div className="stack">
          <span className="eyebrow">Analysis type</span>
          <select
            aria-label="Analysis type"
            value={chosen}
            disabled={noPart && !chosen}
            onChange={(e) => setChosen(e.target.value)}
            style={{ maxWidth: 420 }}
          >
            <option value="">Choose an analysis…</option>
            {groups.map(([label, items]) => (
              <optgroup key={label} label={label}>
                {items.map((c) => (
                  <option key={c.name} value={c.name}>
                    {title(c.name)}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </div>
      </Card>

      {chosen ? (
        <Runner
          key={`${chosen}:${onTestPiece}`}
          name={chosen}
          prefill={prefill}
          onTestPiece={onTestPiece && chosen === requested}
        />
      ) : noPart ? (
        <EmptyState
          title="Add a part first"
          detail="An analysis runs on a meshed part. Generate one from a template or import a CAD file on the Geometry page."
          action={
            <Link to="/p/geometry" className="btn btn-primary">
              Go to Geometry
            </Link>
          }
        />
      ) : (
        <EmptyState title="Choose an analysis type" detail="Static stress on a 3D solid is the usual first run." />
      )}

      {project && !(noPart && project.results.length === 0) ? (
        <section className="stack">
          <h2>Results</h2>
          {project.results.length === 0 ? (
            <p className="muted">No result files yet. A finished analysis shows up here with its fields.</p>
          ) : null}
          <MeshPanel project={project} withResults />
        </section>
      ) : null}
    </>
  );
}
