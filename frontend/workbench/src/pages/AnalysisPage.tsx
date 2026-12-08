import { useMemo, useState } from "react";
import { MeshPanel } from "../components/MeshPanel";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { JobCard } from "../components/JobCard";
import { ResultView } from "./ResultView";
import { Card, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import type { Envelope } from "../api/types";
import { humanize } from "../lib/run";
import { useCapabilities, useCapability, useProject } from "../lib/queries";

// Friendly names for the analysis types; anything new falls back to its own name.
const TITLES: Record<string, string> = {
  "fem.solve_3d_solid": "Static stress, 3D solid",
  "fem.solve_linear_buckling_3d": "Linear buckling",
  "fem.solve_shell_plate_3d": "Shell and plate bending",
  "fem.solve_timoshenko_beam_3d": "Beam",
  "fem.solve_sdf_contact_3d": "Contact",
  "fem.solve_snap_3d": "Snap-through",
  "fem.solve_follower_pressure_3d": "Follower pressure",
  "fem.solve_tendon_continuum_3d": "Tendon-driven continuum",
  "fem.solve_visco_hysteresis_3d": "Viscoelastic hysteresis",
  "multiphysics.solve_modal_3d": "Natural frequencies (modal)",
  "multiphysics.solve_thermo_mechanical_3d": "Thermo-mechanical",
  "multiphysics.solve_electro_thermal_3d": "Electro-thermal",
  "multiphysics.solve_transient_dynamics_3d": "Transient dynamics",
  "multiphysics.solve_phase_field_fracture_3d": "Fracture (phase field)",
  "multiphysics.solve_stateful_j2_3d": "Plasticity (J2)",
  "multiphysics.evaluate_fatigue_rainflow": "Fatigue (rainflow)",
};

const title = (name: string) => TITLES[name] ?? humanize(name.split(".").pop() ?? name);

function Runner({ name }: { name: string }) {
  const { data: cap } = useCapability(name);
  const [jobId, setJobId] = useState<string | null>(null);
  const [env, setEnv] = useState<Envelope | null>(null);
  if (!cap) return <Spinner />;
  return (
    <div className="stack">
      <div className="row">
        <h3 style={{ margin: 0 }}>{title(cap.name)}</h3>
        <CostChip cost={cap.cost_class} />
      </div>
      <p className="muted">{cap.summary}</p>
      <CapabilityRunner
        key={cap.name}
        cap={cap}
        onJob={(j) => {
          setEnv(null);
          setJobId(j.id);
        }}
        onResult={(e) => {
          setJobId(null);
          setEnv(e);
        }}
      />
      {jobId ? <JobCard jobId={jobId} /> : null}
      {env ? <ResultView env={env} /> : null}
      <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner>
    </div>
  );
}

/** Analysis hub: choose the physics, run it as a job, look at the fields. */
export function AnalysisPage() {
  const project = useProject().data;
  const caps = useCapabilities().data ?? [];
  const types = useMemo(() => caps.filter((c) => c.page === "analysis"), [caps]);
  const [chosen, setChosen] = useState<string>("");
  const groups: [string, typeof types][] = [
    ["Structural", types.filter((c) => c.name.startsWith("fem."))],
    ["Multiphysics", types.filter((c) => c.name.startsWith("multiphysics."))],
  ];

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

      <Card>
        <div className="stack">
          <span className="eyebrow">Analysis type</span>
          <select
            aria-label="Analysis type"
            value={chosen}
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
        <Runner name={chosen} />
      ) : (
        <EmptyState
          title="Choose an analysis type"
          detail={
            project?.previews.length
              ? "Static stress on a 3D solid is the usual first run."
              : "Add a part on the Geometry page first, then come back to run an analysis."
          }
        />
      )}

      {project ? (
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
