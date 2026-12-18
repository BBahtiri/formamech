import { Link } from "react-router-dom";
import { BushingDesignResult } from "../components/BushingDesignResult";
import { BushingDesignRuns } from "../components/BushingDesignRuns";
import { BushingResult } from "../components/BushingResult";
import { CapabilityTool } from "../components/CapabilityTool";
import { Card, CostChip, EpistemicBanner, Stat, StatusBadge } from "../kit";
import {
  BUSHING_CALIBRATE_CAPABILITY,
  BUSHING_EXPORT_CAPABILITY,
  BUSHING_GEOMETRY_CAPABILITY,
} from "../lib/bushing";
import { BUSHING_ADOPT_CAPABILITY, BUSHING_DESIGN_CAPABILITY } from "../lib/bushingDesign";
import { formatNumber } from "../lib/run";
import { originText } from "../lib/runs";
import { useLatestResult } from "../lib/stiffness";
import { PageView } from "./PageView";

type Obj = Record<string, unknown>;

function GeometrySummary({ result }: { result: unknown }) {
  const r = result as { geometry?: Obj; node_count?: number; dof_count?: number; boundary_conditions?: Obj } | null;
  const g = r?.geometry;
  if (!g) return null;
  const torsion = typeof g.torsional_rate_per_mpa_nmm_per_rad === "number" ? g.torsional_rate_per_mpa_nmm_per_rad : null;
  return (
    <Card>
      <div className="stack">
        <div className="grid grid-4">
          <Stat label="Rubber volume (mm³)" value={formatNumber(Number(g.rubber_volume_mm3))} />
          <Stat label="Free rubber surface (mm²)" value={formatNumber(Number(g.free_surface_mm2))} />
          <Stat label="Nodes" value={formatNumber(r?.node_count ?? 0)} hint={`${formatNumber(r?.dof_count ?? 0)} DOFs`} />
          <Stat
            label="Torsional rate per MPa (N·mm/rad)"
            value={torsion === null ? "–" : formatNumber(torsion)}
            hint={torsion === null ? "voids: no closed form" : "exact formula, checks the FEM"}
          />
        </div>
        <p className="muted" style={{ margin: 0 }}>
          The bushing is now the part of this project: the outer sleeve is fixed and the inner sleeve driven. Every
          analysis on the <Link to="/p/analysis">Analysis page</Link> runs on it, and the next step uses it for the
          material card and the temperature field.
        </p>
      </div>
    </Card>
  );
}

interface ExportFiles {
  abaqus?: string;
  umat?: string;
  calculix?: string;
  twin?: string;
}

function ExportSummary({ result }: { result: unknown }) {
  const r = result as {
    files?: ExportFiles;
    parity?: { status?: string; max_relative_stress_error?: number; reason?: string };
    design_amplitude_mm?: number;
    valid_frequencies_hz?: number[];
    n_branches?: number;
    scope?: string;
  } | null;
  if (!r?.files) return null;
  const status = r.parity?.status ?? "not_run";
  const band = r.valid_frequencies_hz ?? [];
  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h3 style={{ margin: 0 }}>Bushing material for your solver</h3>
          <StatusBadge tone={status === "verified" ? "ok" : status === "failed" ? "refused" : "unverified"}>
            {status === "verified" ? "UMAT matches FormaMech" : status === "failed" ? "UMAT check failed" : "UMAT not checked"}
          </StatusBadge>
        </div>
        <ul style={{ margin: 0 }}>
          <li>
            <span className="mono">{r.files.abaqus}</span>: native Abaqus keywords (neo-Hookean plus a shear Prony series), no
            user code needed.
          </li>
          <li>
            <span className="mono">{r.files.umat}</span> with <span className="mono">{r.files.calculix}</span>: the same law as
            a small-strain UMAT, for CalculiX or any solver with the Abaqus interface.
          </li>
          <li>
            <span className="mono">{r.files.twin}</span>: the amplitude- and frequency-dependent twin, for a multibody force
            element.
          </li>
        </ul>
        <p className="muted" style={{ margin: 0 }}>
          {r.n_branches ?? 0} relaxation branches, design amplitude {formatNumber(r.design_amplitude_mm ?? 0)} mm, valid from{" "}
          {formatNumber(band[0] ?? 0)} to {formatNumber(band[1] ?? 0)} Hz.{" "}
          {status === "verified"
            ? `The compiled UMAT reproduces FormaMech's stresses to ${(r.parity?.max_relative_stress_error ?? 0).toExponential(1)} along a test strain path.`
            : r.parity?.reason ?? ""}
        </p>
        <EpistemicBanner>{r.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

/**
 * The elastomer bushing workflow on one page: build the bushing, calibrate its twin on component tests and check it
 * on runs it did not see, then hand the material to a solver. Each step is a capability that also runs from the
 * CLI, MCP and the other pages; the bushing lands in the same 3D workspace as every other part.
 */
export function BushingPage() {
  const geometry = useLatestResult(BUSHING_GEOMETRY_CAPABILITY);
  const twin = useLatestResult(BUSHING_CALIBRATE_CAPABILITY);
  const design = useLatestResult(BUSHING_DESIGN_CAPABILITY);
  const adopted = useLatestResult(BUSHING_ADOPT_CAPABILITY);
  return (
    <PageView
      pageId="bushing"
      lead={
        <>
          <EpistemicBanner>
            This flow calibrates a bushing twin on part of a test matrix and checks it on the rest. It does not predict a
            bushing from its drawing and coupon tests. The bundled data are the Paderborn rubber-metal bushing tests
            (Schütte and Wohlleben, CC BY 4.0), used as published: they show amplitude and frequency dependence, not
            Mullins softening, housing friction or the temperature rise. A designed bushing (step 3) is 3D FEM of a part that
            has not been built, with rubber inferred from those tests on an assumed geometry.
          </EpistemicBanner>

          <section className="stack">
            <h2>1. The bushing</h2>
            <CapabilityTool
              capability={BUSHING_GEOMETRY_CAPABILITY}
              title="Build the bushing"
              intro={
                <>
                  Sleeve radii and length; kidney voids make the bushing softer along one radial axis. The Paderborn data
                  give no dimensions, so the default is an assumed passenger-car size. Change it to your own drawing.
                </>
              }
              initial={{ inner_radius_mm: 15, outer_radius_mm: 23, length_mm: 60 }}
              runLabel="Build and mesh"
              view={(r) => <GeometrySummary result={r} />}
            />
            {geometry ? null : (
              <p className="muted" style={{ margin: 0 }}>
                You can also skip this step: the next one builds the default bushing when the project has none.
              </p>
            )}
          </section>

          <section className="stack">
            <h2>2. Calibrate the twin and check it on runs it did not see</h2>
            <CapabilityTool
              capability={BUSHING_CALIBRATE_CAPABILITY}
              title="Calibrate and check"
              intro={
                <>
                  Fits a spring, Maxwell arms and friction sliders, plus a bounded data correction, on part of the test
                  matrix and reports the error on the rest against the targets (dynamic stiffness 5 %, loss factor 10 %).
                  Use the bundled Paderborn table, or give a CSV of your own tests with columns amplitude_mm,
                  frequency_hz, dynamic_stiffness_n_per_mm and loss_angle_deg.{" "}
                  <CostChip cost="SOLVER_ORACLE" /> On the bushing it spends 3 FEM solves (static rates, complex-modulus
                  check, heat): about 15 s on the default mesh.
                </>
              }
              initial={{ bushing: "bush1", split: "amplitude-interleaved", hybrid: true }}
              runLabel="Calibrate and check"
              view={(r) => <BushingResult result={r} />}
            />
            {twin ? (
              <details>
                <summary className="muted">
                  Latest calibration in this project
                  {twin.origin === "workbench" ? "" : `, run by ${originText(twin.origin, twin.client)}`}
                </summary>
                <BushingResult result={twin.result} />
              </details>
            ) : null}
          </section>

          <section className="stack">
            <h2>3. Or the other way round: design a bushing for a target behaviour</h2>
            <CapabilityTool
              capability={BUSHING_DESIGN_CAPABILITY}
              title="Find bushings with a target stiffness and loss factor"
              intro={
                <>
                  Say what the bushing must do: dynamic stiffness and loss factor at an amplitude and some frequencies, typed
                  in or read off a measured bushing (the bundled Paderborn ones, or your calibration from step 2). Say what
                  space it must fit in. The search tries radii, lengths and kidney voids with the rubber of the calibrated
                  bushings (each may be made harder or softer within the scale range), solves every part with 3D FEM and
                  verifies the best on a finer mesh. The example asks for a part that behaves like bush1 in a smaller
                  package (outer radius at most 21 mm instead of the assumed 23).{" "}
                  <CostChip cost="SOLVER_ORACLE" /> About 6 FEM solve units and 30 to 60 s; the first run also infers the
                  compounds (about 25 s, then kept in the project).
                </>
              }
              initial={{
                target_source: "bundled_twin",
                target_bushing: "bush1",
                target_frequencies_hz: [5, 20, 60],
                amplitude_mm: 0.1,
                outer_radius_range_mm: [18, 21],
                length_range_mm: [30, 60],
              }}
              runLabel="Search"
              view={(r) => <BushingDesignResult result={r} adoptedLatest={adopted?.result} />}
            />
            <BushingDesignRuns adoptedLatest={adopted?.result} fallback={design?.result} />
          </section>

          <section className="stack">
            <h2>4. Hand the material to your solver</h2>
            <CapabilityTool
              capability={BUSHING_EXPORT_CAPABILITY}
              title="Export"
              intro={
                <>
                  Writes the FEM-checked Prony card for Abaqus, the same law as a small-strain UMAT (compiled and compared
                  with FormaMech when gfortran is installed), and the twin as a force-element card. The 3D temperature
                  and displacement fields go out through <Link to="/p/deliver">Deliver</Link> like any other result.
                </>
              }
              initial={{ name: "bushing" }}
              runLabel="Export"
              view={(r) => <ExportSummary result={r} />}
            />
            <p className="muted" style={{ margin: 0 }}>
              {twin || adopted
                ? "The export takes the material card of whichever came last: the calibration of step 2, or the designed part you made the project's part in step 3."
                : "Run step 2, or take a part from step 3, first: the export uses its material card."}
            </p>
          </section>
        </>
      }
    />
  );
}
