import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { DiscretizationMesh, DiscretizationVerdict, ParametricDiscretization } from "../api/types";
import { Button, StatusBadge } from "../kit";
import type { Tone } from "../kit";
import { useCapability } from "../lib/queries";
import { independenceNote, solverName } from "../lib/referenceSolver";
import { JobCard } from "./JobCard";
import { ReferenceSolverNote } from "./ReferenceSolverNote";

const percent = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
const mm = (x: number) => `${Number(x.toFixed(2))}`;

/**
 * What remeshing does to a parametric surrogate, read from the
 * discretization_check.json that `surrogate.check_discretization_3d` writes beside
 * the bundle. A report that names a different bundle hash is ignored.
 */
export function useDiscretization(dir: string, bundleHash: string) {
  return useQuery({
    queryKey: ["discretization", dir, bundleHash],
    enabled: dir !== "" && bundleHash !== "",
    retry: false,
    queryFn: async (): Promise<ParametricDiscretization | null> => {
      try {
        const d = await api.artifactJson<ParametricDiscretization>(`${dir}/discretization_check.json`);
        return d.bundle_hash === bundleHash ? d : null;
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
  });
}

const VERDICTS: Record<DiscretizationVerdict, { tone: Tone; label: string; headline: string }> = {
  MESH_STABLE: { tone: "heldout", label: "mesh stable", headline: "Same answer on every mesh tested" },
  MESH_SENSITIVE: { tone: "refused", label: "mesh sensitive", headline: "The answer changes with the mesh" },
  REFERENCE_NOT_CONVERGED: {
    tone: "fallback",
    label: "reference not converged",
    headline: "The FEM reference itself still moves with the mesh",
  },
  INCOMPLETE: { tone: "unverified", label: "incomplete", headline: "The check could not finish" },
};

export interface MeshRow {
  size: number;
  error: number | null;
  drift: number | null;
  refused: number;
  unsolved: number;
}

/** One row per mesh size, worst case over the designs. */
export function meshRows(d: ParametricDiscretization): MeshRow[] {
  const by = new Map<number, DiscretizationMesh[]>();
  for (const design of d.designs) {
    for (const m of design.meshes) {
      const key = Number(m.mesh_size_mm.toFixed(4));
      by.set(key, [...(by.get(key) ?? []), m]);
    }
  }
  const worst = (xs: (number | null)[]) => {
    const v = xs.filter((x): x is number => x != null);
    return v.length ? Math.max(...v) : null;
  };
  return [...by.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([size, ms]) => ({
      size,
      error: worst(ms.map((m) => m.field_relative_l2.surrogate_vs_same_mesh_fem)),
      drift: worst(ms.map((m) => m.field_relative_l2.fem_vs_finest_fem)),
      refused: ms.filter((m) => m.surrogate.accepted !== true).length,
      unsolved: ms.filter((m) => !m.fem.converged).length,
    }));
}

function Result({ d }: { d: ParametricDiscretization }) {
  const v = VERDICTS[d.verdict];
  const s = d.summary;
  const rows = meshRows(d);
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row">
        <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
        <span>{v.headline}.</span>
      </div>
      <span className="muted">
        {s.design_count} unseen design{s.design_count === 1 ? "" : "s"} remeshed at {s.tested_mesh_sizes_mm.map(mm).join(", ")} mm
        (the surrogate was built at {mm(d.spec_mesh_size_mm)} mm). Surrogate error against FEM is at most{" "}
        {percent(s.worst_surrogate_error)}; the surrogate moves at most {percent(s.worst_surrogate_spread)} between meshes; the
        FEM solution itself moves {percent(s.worst_reference_drift_at_spec_mesh)} between the surrogate&apos;s mesh and the finest.
      </span>
      <table className="table" aria-label="Mesh sensitivity by mesh size">
        <thead>
          <tr>
            <th>Mesh size</th>
            <th>Surrogate error vs FEM</th>
            <th>FEM change vs finest</th>
            <th>Surrogate refused</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.size}>
              <td>{mm(r.size)} mm</td>
              <td>{percent(r.error)}</td>
              <td>{r.drift == null ? "finest" : percent(r.drift)}</td>
              <td>{r.refused ? `${r.refused} of ${s.design_count}` : "no"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {d.findings.length ? (
        <ul className="muted" style={{ margin: 0, paddingLeft: 18 }}>
          {d.findings.map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
      ) : null}
      <span className="muted" data-testid="discretization-solver">
        {d.reference_solver
          ? `Reference solves by ${solverName(d.reference_solver)}. ${independenceNote(d.reference_solver)}`
          : "Reference solves by the built-in FEM (this report was written before the solver was recorded)."}
      </span>
      <span className="muted">
        This measures agreement across the tested mesh sizes. Remeshing a curved part changes the discretization and the
        polygonal edges together, so the changes are not error bounds. It does not change the qualification claim and it is
        not experimental validation.
      </span>
    </div>
  );
}

const SCALES = {
  standard: { label: "Standard: 0.7×, 1×, 1.5× the surrogate's mesh size", values: [0.7, 1, 1.5] },
  wide: { label: "Wide: 0.5×, 0.7×, 1×, 1.5×, 2× (slower, finer meshes)", values: [0.5, 0.7, 1, 1.5, 2] },
} as const;

/** What remeshing does to a parametric surrogate, with a form to run the check. */
export function BundleDiscretization({
  dir,
  bundleHash,
  allowRun = true,
}: {
  dir: string;
  bundleHash: string;
  allowRun?: boolean;
}) {
  const qc = useQueryClient();
  const { data: d, isLoading } = useDiscretization(dir, bundleHash);
  const { data: cap } = useCapability("surrogate.check_discretization_3d");
  const [designsText, setDesignsText] = useState("2");
  const designs = Math.min(8, Math.max(1, Math.round(Number(designsText)) || 1));
  const [preset, setPreset] = useState<keyof typeof SCALES>("standard");
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const solves = designs * SCALES[preset].values.length;

  const start = async () => {
    setError(null);
    try {
      const job = await api.submitJob(
        "surrogate.check_discretization_3d",
        { bundle_dir: dir, holdout_count: designs, mesh_scales: [...SCALES[preset].values] },
        false,
      );
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };

  if (isLoading) return null;
  // Read-only views (the FMU export) show nothing when no check was run.
  if (!d && !allowRun) return null;
  return (
    <div className="stack" style={{ borderTop: "1px solid var(--hairline)", paddingTop: 12 }}>
      <span className="eyebrow">Mesh sensitivity</span>
      {d ? (
        <Result d={d} />
      ) : (
        <p className="muted">
          Not checked yet. The check meshes a few unseen designs at several sizes, solves each with FEM and compares it with the
          surrogate, so you can see whether the FEM reference is converged and whether the surrogate answers the same on a
          different mesh.
        </p>
      )}
      {allowRun && cap ? (
        <details>
          <summary>{d ? "Check again" : "Check mesh sensitivity"}</summary>
          <div className="stack" style={{ marginTop: 8 }}>
            <div className="row">
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Unseen designs</span>
                <input
                  type="number"
                  aria-label="Designs to remesh"
                  min={1}
                  max={8}
                  value={designsText}
                  onChange={(e) => setDesignsText(e.target.value)}
                />
              </label>
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Mesh sizes</span>
                <select
                  aria-label="Mesh sizes"
                  value={preset}
                  onChange={(e) => setPreset(e.target.value as keyof typeof SCALES)}
                >
                  {Object.entries(SCALES).map(([key, s]) => (
                    <option key={key} value={key}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="row">
              <Button variant="secondary" onClick={() => void start()}>
                Start mesh check
              </Button>
              <span className="muted">
                Runs as a background job and spends {solves} FEM solve{solves === 1 ? "" : "s"}; finer meshes take longer.
              </span>
            </div>
            <ReferenceSolverNote />
            {error ? (
              <div className="banner" role="alert">
                {error}
              </div>
            ) : null}
            {jobId ? <JobCard jobId={jobId} /> : null}
          </div>
        </details>
      ) : null}
    </div>
  );
}
