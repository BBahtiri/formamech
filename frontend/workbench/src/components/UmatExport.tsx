import type { Tone } from "../kit";
import type { UmatExportResult, UmatParity } from "../api/types";
import { Card, EpistemicBanner, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import { CapabilityTool } from "./CapabilityTool";

/** What the material-point check earned: only "verified" means the file was compiled and compared. */
export function umatParityTone(status: UmatParity["status"]): Tone {
  if (status === "verified") return "ok";
  if (status === "failed") return "refused";
  return "unverified";
}

const PARITY_LABEL: Record<UmatParity["status"], string> = {
  verified: "matches FormaMech",
  failed: "check failed",
  not_run: "not checked",
};

/** The exported UMAT: where the files are, and whether the compiled file agrees with FormaMech. */
export function UmatResultView({ result }: { result: unknown }) {
  const r = result as UmatExportResult;
  if (!r || !r.parity) return null;
  const p = r.parity;
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>UMAT for {r.name}</h3>
            <StatusBadge tone={umatParityTone(p.status)}>{PARITY_LABEL[p.status]}</StatusBadge>
          </div>
          <span className="muted mono">{r.model_name}</span>
        </div>
        {p.status === "not_run" ? (
          <p className="muted">
            The file was written but not compiled: {p.reason ?? "no Fortran compiler was found"}. Install gfortran and run
            the export again to check it against FormaMech before you rely on it.
          </p>
        ) : null}
        {p.status !== "not_run" && p.max_relative_stress_error !== undefined ? (
          <div className="grid grid-3">
            <Card>
              <Stat
                label="Stress agreement"
                value={formatNumber(p.max_relative_stress_error)}
                hint={`worst of ${p.n_points ?? 0} random deformations`}
              />
            </Card>
            <Card>
              <Stat
                label="Tangent agreement"
                value={formatNumber(p.max_relative_tangent_error ?? 0)}
                hint="against a central difference of the Kirchhoff stress"
              />
            </Card>
            <Card>
              <Stat
                label="Cutback at J ≤ 0"
                value={
                  <StatusBadge tone={p.cutback_at_inadmissible_deformation ? "ok" : "refused"}>
                    {p.cutback_at_inadmissible_deformation ? "asks for it" : "missing"}
                  </StatusBadge>
                }
                hint={p.compiler ?? ""}
              />
            </Card>
          </div>
        ) : null}
        <span className="eyebrow">Files</span>
        <ul className="stack" style={{ margin: 0, paddingLeft: "1.2em" }}>
          {r.files.map((f) => (
            <li key={f} className="mono">
              {f}
            </li>
          ))}
        </ul>
        <p className="muted">
          Stress is the Cauchy stress and the tangent is the Jaumann rate of the Kirchhoff stress divided by J, the
          Abaqus finite-strain convention. For 3D solid elements only, in the units of the identified material (N, mm,
          MPa).
        </p>
        <EpistemicBanner>{r.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

/** Deliver: hand an identified neural material to the solver of record as a UMAT. */
export function UmatExport() {
  return (
    <CapabilityTool
      capability="export.umat"
      title="Material for Abaqus and CalculiX (UMAT)"
      intro={
        <>
          Writes a material you identified on the Material page as a Fortran user material for 3D solid elements, with
          an input-deck snippet. The weights are inside the file and stress and tangent are analytic. When gfortran is
          installed the file is compiled and compared with FormaMech at random finite deformations, and a failed
          comparison is reported as an error.
        </>
      }
      initial={{ material_path: "materials/identified.safetensors", output_dir: "exports/umat", name: "identified", verify: true }}
      runLabel="Export the UMAT"
      view={(result) => <UmatResultView result={result} />}
    />
  );
}
