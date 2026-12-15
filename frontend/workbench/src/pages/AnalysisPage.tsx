import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { BriefNotice } from "../components/BriefNotice";
import { MeshPanel } from "../components/MeshPanel";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { JobCard } from "../components/JobCard";
import { SelfHeatingResult } from "../components/SelfHeatingResult";
import { ResultView } from "./ResultView";
import { Card, CostChip, EmptyState, EpistemicBanner, Spinner, Stat, StatusBadge } from "../kit";
import type { Envelope } from "../api/types";
import { formatNumber, humanize } from "../lib/run";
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
  "multiphysics.solve_cyclic_self_heating_3d": "Cyclic self-heating",
  "multiphysics.evaluate_fatigue_rainflow": "Fatigue (rainflow)",
};

const title = (name: string) => TITLES[name] ?? humanize(name.split(".").pop() ?? name);

// Starting values that converge. The schema defaults suit some analyses but not these: the
// pneumatic actuator at its default pressure and a single load step does not converge.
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
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row">
        <StatusBadge tone="ok">converged</StatusBadge>
      </div>
      {stats.length > 0 ? (
        <div className="grid grid-3">
          {stats.map(([label, value]) => (
            <Stat key={label} label={label} value={value} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** Tells the user when a solver stopped without a solution; the job itself still "completes". */
export function ConvergenceNotice({ env }: { env: Envelope }) {
  const r = env.result as { converged?: boolean; reason?: string } | null;
  if (!env.ok || !r || r.converged !== false) return null;
  return (
    <div className="banner" role="alert">
      <strong>The solver did not converge, so there is no solution to show.</strong>
      {r.reason ? ` ${r.reason}.` : ""} Try a smaller load, more load steps or a coarser mesh.
    </div>
  );
}

function Runner({ name, prefill }: { name: string; prefill?: Record<string, unknown> }) {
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
        key={`${cap.name}:${JSON.stringify(prefill ?? {})}`}
        cap={cap}
        initial={{ ...PRESETS[cap.name], ...prefill }}
        onJob={(j) => {
          setEnv(null);
          setJobId(j.id);
        }}
        onResult={(e) => {
          setJobId(null);
          setEnv(e);
        }}
      />
      {jobId ? <JobCard jobId={jobId} renderResult={(e) => (
            <>
              <ConvergenceNotice env={e} />
              <SolveSummary env={e} />
              <SelfHeatingResult env={e} />
            </>
          )} /> : null}
      {env ? (
        <>
          <ConvergenceNotice env={env} />
          <SolveSummary env={env} />
          <SelfHeatingResult env={env} />
          <ResultView env={env} />
        </>
      ) : null}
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
