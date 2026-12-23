import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { BriefNotice } from "../components/BriefNotice";
import { MeshPanel } from "../components/MeshPanel";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { FractureResult } from "../components/FractureResult";
import { JobCard } from "../components/JobCard";
import { RESUME } from "../lib/convergence";
import { SelfHeatingResult } from "../components/SelfHeatingResult";
import { ResultView } from "./ResultView";
import { Card, CostChip, EmptyState, EpistemicBanner, Spinner, Stat } from "../kit";
import type { Envelope } from "../api/types";
import { formatNumber } from "../lib/run";
import { capabilityLabel } from "../lib/labels";
import type { FormPatch } from "../lib/robotSelection";
import { Utilisation } from "../components/Utilisation";
import { useCapabilities, useCapability, useProject } from "../lib/queries";

const title = (name: string) => capabilityLabel(name);

// Starting values that converge, shown in the form where the schema names no default.
const PRESETS: Record<string, Record<string, unknown>> = {
  "fem.solve_follower_pressure_3d": { pressure_mpa: 0.02, load_steps: 4 },
};

const SUMMARY_FIELDS: [string, string][] = [
  ["max_displacement_mm", "Max displacement (mm)"],
  ["peak_von_mises_mpa", "Peak von Mises (MPa)"],
  ["total_strain_energy_n_mm", "Strain energy (N·mm)"],
  ["max_fbg_microstrain", "Peak fibre strain (µε)"],
  ["total_newton_iterations", "Newton iterations"],
  ["iterations", "Iterations"],
];

/** The headline numbers of a solve that converged, so the result is not only a JSON blob. */
export function SolveSummary({ env }: { env: Envelope }) {
  const r = env.result as Record<string, unknown> | null;
  if (!env.ok || !r || r.converged !== true) return null;
  const stats: [string, string][] = [];
  for (const [key, label] of SUMMARY_FIELDS) {
    const v = r[key];
    if (typeof v === "number" && Number.isFinite(v)) stats.push([label, formatNumber(v)]);
  }
  const tip = r.tip_position_mm;
  if (Array.isArray(tip) && tip.length === 3 && tip.every((v) => typeof v === "number")) {
    stats.unshift(["Tip position (mm)", (tip as number[]).map((v) => formatNumber(v)).join(", ")]);
  }
  if (stats.length === 0) return null;
  return (
    <div className="grid grid-3">
      {stats.map(([label, value]) => (
        <Stat key={label} label={label} value={value} />
      ))}
    </div>
  );
}

function Runner({ name, prefill }: { name: string; prefill?: Record<string, unknown> }) {
  const { data: cap } = useCapability(name);
  const project = useProject().data;
  const details = (e: Envelope) => (
    <>
      <SolveSummary env={e} />
      <Utilisation env={e} project={project} />
      <SelfHeatingResult env={e} />
      <FractureResult env={e} />
    </>
  );
  const [jobId, setJobId] = useState<string | null>(null);
  const [env, setEnv] = useState<Envelope | null>(null);
  // What a run started again from its result changed, so the form shows what is running.
  const [change, setChange] = useState<FormPatch | null>(null);
  const patches = useMemo(() => [change], [change]);
  if (!cap) return <Spinner />;
  return (
    <div className="stack">
      <div className="row">
        <h3 style={{ margin: 0 }}>{title(cap.name)}</h3>
        <CostChip cost={cap.cost_class} />
      </div>
      <p className="muted">{cap.summary}</p>
      <CapabilityRunner
        key={`${cap.name}:${JSON.stringify(prefill ?? {})}`}
        cap={cap}
        initial={{ ...PRESETS[cap.name], ...prefill }}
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
        <Runner name={chosen} prefill={prefill} />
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
