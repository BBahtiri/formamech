import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Suspense, lazy, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { FieldSet, PreviewMesh } from "../api/types";
import { Button, Card, EmptyState, EpistemicBanner, ReceiptChip, Spinner, Stat, StatusBadge, type Tone } from "../kit";
import { inWorkspace } from "../lib/faceRoles";
import { refreshProjectViews, useProject } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { CapabilityTool } from "./CapabilityTool";
import { SensorLogReplay } from "./SensorLogReplay";

const Viewer3D = lazy(() => import("./Viewer3D"));

export type TwinVerdict = "IDENTIFIED" | "AMBIGUOUS" | "REFUSED";

export interface TwinLoad {
  face_tag: string;
  kind: "force" | "pressure";
  force_n?: number[];
  force_90_n?: number[][];
  pressure_mpa?: number;
  pressure_90_mpa?: number[];
  magnitude_n: number;
}

export interface TwinCandidate {
  hypothesis_id: string;
  label: string;
  n_params: number;
  heldout_misfit_ratio: number;
  heldout_calibrated_misfit: number;
  worst_relative_spread: number;
  within_tolerance_of_best: boolean;
  selected: boolean;
}

export interface TwinSensor {
  sensor_id: string;
  kind: "strain" | "displacement";
  measured: number;
  predicted: number;
  sigma: number;
  z: number;
  heldout_z: number | null;
}

export interface SensorTwinResultDoc {
  verdict: TwinVerdict;
  reasons: string[];
  warnings: string[];
  workspace_dir?: string;
  observation: {
    count: number;
    kinds: Record<string, number>;
    noise: Record<string, { source: string; median_sigma: number }>;
    readings_on_learned_response?: number;
  };
  candidates: TwinCandidate[];
  selected: string;
  estimate: {
    loads: TwinLoad[];
    peak_von_mises_mpa: { mean: number; p05: number; p95: number };
    max_displacement_mm: number;
    safety: { allowable_von_mises_mpa: number; safety_factor: number; safety_factor_90: number[] } | null;
    informed_fraction_of_nodes: number;
    unloaded_candidate_faces?: UnloadedFace[];
  };
  sensors: TwinSensor[];
  heldout: { misfit_ratio: number; calibrated_misfit: number };
  epistemic_scope: string;
  receipt_sha256: string;
  fields_npz?: string;
  latest_fields_npz?: string | null;
  proposed_brief?: Record<string, unknown> | null;
  note?: string;
  settings?: { model_error_fraction: number; response_scale?: number; between_test_scale?: number };
  calibration?: TwinCalibration | null;
}

/** A candidate face the answer leaves unloaded, with the most load the readings allow on it. */
export interface UnloadedFace {
  face_tag: string;
  upper_90_n: number | null;
  tested: boolean;
}

export interface TwinCalibration {
  response_scale: number;
  model_error_fraction: number;
  cases: number;
  receipt_sha256: string;
  tests?: number;
  learned_influences?: number;
  between_test_scale?: number;
  between_test_scale_source?: string | null;
  used_as_measured?: boolean;
}

export interface CalibrationDoc {
  response_scale: number;
  model_error_fraction: number;
  model_error_fraction_without_scale: number;
  cases: number;
  readings: number;
  per_sensor: { sensor_id: string; readings: number; rms_relative_residual: number }[];
  influence?: { supports: string[]; column: string; factors: Record<string, number> }[];
  influence_error_fraction?: number;
  between_test_scale?: number;
  between_test_scale_source?: string;
  tests?: number;
  calibration_path: string;
  receipt_sha256: string;
  note: string;
}

export function isCalibration(r: unknown): r is CalibrationDoc {
  return typeof r === "object" && r !== null && "response_scale" in r && "per_sensor" in r;
}

/** One line on how far the model is trusted: measured on a known-load test, or assumed. */
export function modelErrorLine(doc: SensorTwinResultDoc): string {
  const mef = doc.settings?.model_error_fraction;
  const cal = doc.calibration;
  if (cal) {
    const head = `Calibrated on ${cal.cases} known-load reading set(s): the part reads ${fmt(cal.response_scale, 3)} times the model`;
    if (cal.used_as_measured === false) {
      return `${head}; the bands use the stated model error of ${fmt(100 * (mef ?? 0.02), 2)}% of each reading.`;
    }
    const learned = doc.observation.readings_on_learned_response ?? 0;
    const how =
      learned > 0
        ? `${learned} of ${doc.observation.count} readings follow how the test showed these loads reach the sensors`
        : `the bands allow a model error of ${fmt(100 * (mef ?? cal.model_error_fraction), 2)}% of each reading`;
    const between = cal.between_test_scale ?? 0;
    const spread =
      between > 0
        ? ` The bands also allow ${fmt(100 * between, 2)}% for the part responding differently from one test to the next (${(cal.between_test_scale_source ?? "").startsWith("measured") ? "measured" : "assumed until a second known-load test measures it"}).`
        : "";
    return `${head}; ${how}.${spread}`;
  }
  return `Not calibrated: the bands assume the model is within ${fmt(100 * (mef ?? 0.02), 2)}% of each reading. A test under known loads measures this instead.`;
}

export function isSensorTwinResult(r: unknown): r is SensorTwinResultDoc {
  return typeof r === "object" && r !== null && "verdict" in r && "candidates" in r && "estimate" in r;
}

const VERDICT: Record<TwinVerdict, { label: string; tone: Tone }> = {
  IDENTIFIED: { label: "loads identified", tone: "heldout" },
  AMBIGUOUS: { label: "ambiguous", tone: "fallback" },
  REFUSED: { label: "refused", tone: "refused" },
};

const fmt = (v: number, digits = 4) => formatNumber(+v.toPrecision(digits));

function loadText(l: TwinLoad): string {
  if (l.kind === "pressure") {
    const band = l.pressure_90_mpa ?? [];
    return `pressure ${fmt(l.pressure_mpa ?? 0)} MPa (90%: ${fmt(band[0] ?? 0)} to ${fmt(band[1] ?? 0)})`;
  }
  const f = l.force_n ?? [];
  return `force (${f.map((v) => fmt(v)).join(", ")}) N, ${fmt(l.magnitude_n)} N in total`;
}

function unloadedText(u: UnloadedFace): string {
  if (u.upper_90_n === null) return "no load needed (a load here was not tested)";
  return `no load needed; up to ${fmt(u.upper_90_n, 3)} N still fits the readings (90%)`;
}

function TwinFields({ doc }: { doc: SensorTwinResultDoc }) {
  const ws = doc.workspace_dir;
  const preview = useQuery({
    queryKey: ["preview-mesh", ws],
    queryFn: () => api.artifactJson<PreviewMesh>(inWorkspace(ws ?? ".", "geometry_3d/preview_3d.json")),
    enabled: ws !== undefined && doc.fields_npz !== undefined,
  });
  const fields = useQuery<FieldSet>({
    queryKey: ["fields", doc.fields_npz, doc.receipt_sha256],
    queryFn: () => api.fields(doc.fields_npz as string),
    enabled: doc.fields_npz !== undefined,
    retry: false,
  });
  if (!doc.fields_npz) return null;
  if (preview.isLoading || fields.isLoading) return <Spinner />;
  if (!preview.data || !fields.data) return null;
  return (
    <div className="stack" style={{ gap: 6 }}>
      <p className="muted" style={{ margin: 0 }}>
        Pick the field to draw: the stress the readings imply, its spread, or how much the readings fix it at each point
        (1 = fixed by the data, 0 = only the prior).
      </p>
      <Suspense fallback={<Spinner />}>
        <Viewer3D mesh={preview.data} fieldSet={fields.data} height={380} />
      </Suspense>
    </div>
  );
}

function UseAsBrief({ doc }: { doc: SensorTwinResultDoc }) {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [state, setState] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (!doc.proposed_brief) return null;
  const use = async () => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke("cad.set_design_brief_3d", doc.proposed_brief as Record<string, unknown>, false);
      if (!env.ok) {
        setError([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
        return;
      }
      setState("Saved as the design brief.");
      refreshProjectViews(qc);
      void qc.invalidateQueries({ queryKey: ["design-brief"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="row">
      <Button variant={doc.verdict === "IDENTIFIED" ? "primary" : "secondary"} disabled={busy || state !== null} onClick={() => void use()}>
        Use these loads as the design brief
      </Button>
      {state ? (
        <span className="muted">
          {state} <Link to="/p/certify">Check the part against them</Link>
        </span>
      ) : (
        <span className="muted">Then the certified check and every analysis use the loads the part really saw.</span>
      )}
      {error ? (
        <span role="alert" style={{ color: "var(--danger)" }}>
          {error}
        </span>
      ) : null}
    </div>
  );
}

/** What the readings say about the part: the verdict, the loads with their bands, the field and the evidence. */
export function SensorTwinResult({ doc }: { doc: SensorTwinResultDoc }) {
  const v = VERDICT[doc.verdict];
  const peak = doc.estimate.peak_von_mises_mpa;
  const safety = doc.estimate.safety;
  const ranked = doc.candidates.slice(0, 8);
  return (
    <Card>
      <div className="stack" style={{ gap: 10 }}>
        <div className="row spread">
          <h3 style={{ margin: 0 }}>What the readings say</h3>
          <span className="row">
            <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
            <ReceiptChip sha={doc.receipt_sha256} />
          </span>
        </div>
        {doc.reasons.length > 0 ? (
          <div className="banner" role="alert" style={{ borderLeftColor: doc.verdict === "REFUSED" ? "var(--danger)" : "var(--warning)" }}>
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              {doc.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          </div>
        ) : null}
        <p className="muted" style={{ margin: 0 }}>
          {modelErrorLine(doc)}
        </p>
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
          <Stat label="Peak von Mises" value={`${fmt(peak.mean, 3)} MPa`} hint={`90%: ${fmt(peak.p05, 3)} to ${fmt(peak.p95, 3)} MPa`} />
          {safety ? (
            <Stat
              label="Safety factor"
              value={fmt(safety.safety_factor, 3)}
              hint={`90%: ${fmt(safety.safety_factor_90[0] ?? 0, 3)} to ${fmt(safety.safety_factor_90[1] ?? 0, 3)}`}
            />
          ) : null}
          <Stat label="Held-out misfit" value={fmt(doc.heldout.calibrated_misfit, 3)} hint="1 is the noise level" />
          <Stat label="Readings" value={String(doc.observation.count)} hint={Object.entries(doc.observation.kinds).map(([k, n]) => `${n} ${k}`).join(", ")} />
        </div>
        <table className="table" aria-label="Identified loads">
          <thead>
            <tr>
              <th>Face</th>
              <th>Load the readings imply</th>
            </tr>
          </thead>
          <tbody>
            {doc.estimate.loads.map((l) => (
              <tr key={l.face_tag}>
                <td className="mono">{l.face_tag}</td>
                <td>{loadText(l)}</td>
              </tr>
            ))}
            {(doc.estimate.unloaded_candidate_faces ?? []).map((u) => (
              <tr key={u.face_tag}>
                <td className="mono">{u.face_tag}</td>
                <td className="muted">{unloadedText(u)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {doc.warnings.length > 0 ? <p className="muted" style={{ margin: 0 }}>{doc.warnings.join(" ")}</p> : null}
        <UseAsBrief doc={doc} />
        <TwinFields doc={doc} />
        <details>
          <summary className="muted" style={{ cursor: "pointer" }}>
            Explanations compared ({doc.candidates.length})
          </summary>
          <table className="table" aria-label="Explanations compared">
            <thead>
              <tr>
                <th>Explanation</th>
                <th>Unknowns</th>
                <th>Held-out misfit</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {ranked.map((c) => (
                <tr key={c.hypothesis_id}>
                  <td>{c.label}</td>
                  <td className="mono">{c.n_params}</td>
                  <td className="mono">{fmt(c.heldout_misfit_ratio, 3)}</td>
                  <td>{c.selected ? <StatusBadge tone="ok">chosen</StatusBadge> : c.within_tolerance_of_best ? "as good" : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">
            Each explanation is fitted on four fifths of the readings and scored on the rest. Among the ones that score as
            well as the best, the one with the fewest unknowns is chosen.
          </p>
        </details>
        <details>
          <summary className="muted" style={{ cursor: "pointer" }}>
            Each sensor: measured and predicted
          </summary>
          <table className="table" aria-label="Sensors">
            <thead>
              <tr>
                <th>Sensor</th>
                <th>Measured</th>
                <th>Predicted</th>
                <th>Off by (noise units)</th>
              </tr>
            </thead>
            <tbody>
              {doc.sensors.map((s) => {
                const scale = s.kind === "strain" ? 1e6 : 1;
                const unit = s.kind === "strain" ? "µε" : "mm";
                return (
                  <tr key={s.sensor_id}>
                    <td className="mono">{s.sensor_id}</td>
                    <td className="mono">
                      {fmt(s.measured * scale)} {unit}
                    </td>
                    <td className="mono">
                      {fmt(s.predicted * scale)} {unit}
                    </td>
                    <td className="mono">{fmt(s.z, 2)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted">
            Noise:{" "}
            {Object.entries(doc.observation.noise)
              .map(([k, n]) => `${k} ${n.source}`)
              .join("; ")}
            .
          </p>
        </details>
        <EpistemicBanner>{doc.epistemic_scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

interface SimulatedDoc {
  readings_path: string;
  count: number;
  kind: string;
  loads_used: { face_tag: string; force_n?: number[]; pressure_mpa?: number }[];
}

function isSimulated(r: unknown): r is SimulatedDoc {
  return typeof r === "object" && r !== null && "readings_path" in r && "loads_used" in r;
}

/** Puts a sensor file into the project and returns its path. */
function ReadingsUpload({ onDone, label = "Upload readings" }: { onDone: (path: string) => void; label?: string }) {
  const input = useRef<HTMLInputElement>(null);
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const upload = async (files: FileList | null) => {
    const f = files?.[0];
    if (!f) return;
    setBusy(true);
    setError(null);
    try {
      const up = await api.upload(f);
      await qc.invalidateQueries({ queryKey: ["files"] });
      onDone(up.path);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <span className="row">
      <input
        ref={input}
        type="file"
        hidden
        accept=".csv,.json"
        aria-label={label}
        onChange={(e) => void upload(e.target.files)}
      />
      <Button variant="secondary" disabled={busy} onClick={() => input.current?.click()}>
        {label}
      </Button>
      {error ? (
        <span role="alert" style={{ color: "var(--danger)" }}>
          {error}
        </span>
      ) : null}
    </span>
  );
}

/** Readings taken under known loads tell how far the model is from the part; the twin then uses that, not 2%. */
function CalibrateTwin({ workspace }: { workspace: string }) {
  const [path, setPath] = useState<string | null>(null);
  const [scale, setScale] = useState(1);
  return (
    <details>
      <summary className="muted" style={{ cursor: "pointer" }}>
        Have readings under known loads? Calibrate the model of this part
      </summary>
      <div className="stack" style={{ gap: 8 }}>
        <p className="muted" style={{ margin: 0 }}>
          A proof-load or lab test with load cells tells how far the part's model is from the part, and, when the loads
          went on one after another, how each of them reaches each sensor. The twin then uses what was measured for its
          loads and bands instead of assuming 2%. Several tests, or one test with other loads, go in through the agent
          or the command line.
        </p>
        <div className="row">
          <ReadingsUpload onDone={setPath} />
          <label className="row" style={{ gap: 6 }}>
            <span className="muted">The test applied the brief's loads times</span>
            <input
              type="number"
              step="any"
              aria-label="Share of the brief's loads in the test"
              value={Number.isFinite(scale) ? scale : ""}
              onChange={(e) => setScale(Number(e.target.value))}
              style={{ width: 90 }}
            />
          </label>
        </div>
        {path ? (
          <CapabilityTool
            key={`${workspace}|${path}|${scale}`}
            capability="identify.calibrate_sensor_twin_3d"
            title="Calibrate"
            intro={<>Compares the readings with the model under the brief's loads, on the brief's supports.</>}
            initial={{ workspace_dir: workspace, cases: [{ readings_path: path, load_scale: scale }] }}
            runLabel="Calibrate"
            view={(r) =>
              isCalibration(r) ? (
                <div className="stack" style={{ gap: 6 }}>
                  <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
                    <Stat label="Part reads, per model reading" value={fmt(r.response_scale, 3)} />
                    <Stat
                      label="Model error after that"
                      value={`${fmt(100 * r.model_error_fraction, 2)}%`}
                      hint={`${fmt(100 * r.model_error_fraction_without_scale, 2)}% without the scale`}
                    />
                    <Stat label="Readings used" value={String(r.readings)} hint={`${r.cases} reading set(s)`} />
                    <Stat
                      label="Learned load-sensor pairs"
                      value={String((r.influence ?? []).reduce((n, i) => n + Object.keys(i.factors).length, 0))}
                      hint={r.influence_error_fraction === undefined ? undefined : `${fmt(100 * r.influence_error_fraction, 2)}% left after them`}
                    />
                    {r.between_test_scale === undefined ? null : (
                      <Stat
                        label="Test-to-test spread"
                        value={`${fmt(100 * r.between_test_scale, 2)}%`}
                        hint={(r.between_test_scale_source ?? "").startsWith("measured") ? "measured" : "assumed: add a second test"}
                      />
                    )}
                  </div>
                  <span className="muted">{r.note}</span>
                </div>
              ) : null
            }
          />
        ) : null}
      </div>
    </details>
  );
}

/**
 * Validate → "Sensor readings of a part": find the loads an instrumented part really carries and the full stress
 * field behind its gauges. Without readings yet, a layout can be tried on simulated readings from the brief.
 */
export function SensorTwinTool() {
  const project = useProject().data;
  const [workspace, setWorkspace] = useState("");
  const [readings, setReadings] = useState<{ path: string; simulated: boolean } | null>(null);
  if (!project) return <Spinner />;
  const briefs = (project.briefs ?? []).filter((b) => b.status === "present");
  const chosen = briefs.find((b) => b.workspace === workspace) ?? briefs[0];
  if (!chosen) {
    return (
      <EmptyState
        title="State how the part is held first"
        detail="The readings are explained with the part's own FEM model, so it needs the part, its clamped faces and its material. The design brief on the Geometry page holds all three; the faces it loads are the first candidates."
        action={<Link to="/p/geometry">Open Geometry</Link>}
      />
    );
  }
  const ws = chosen.workspace;
  return (
    <div className="stack">
      <div className="row">
        {briefs.length > 1 ? (
          <select aria-label="Part" style={{ width: "auto" }} value={ws} onChange={(e) => setWorkspace(e.target.value)}>
            {briefs.map((b) => (
              <option key={b.workspace} value={b.workspace}>
                {b.workspace}
              </option>
            ))}
          </select>
        ) : null}
        <ReadingsUpload onDone={(path) => setReadings({ path, simulated: false })} />
        <span className="muted">
          A gage table (sensor_id, kind, x_mm, y_mm, z_mm, dx, dy, dz, value, unit, sigma), DIC points (x_mm … uz_mm) or
          a fibre line (x_mm, y_mm, z_mm, microstrain) as CSV, in the part's coordinates.
        </span>
      </div>
      {readings ? (
        <div className="banner" role="status">
          <span className="eyebrow">{readings.simulated ? "Simulated" : "Readings"}</span>
          <span className="mono">{readings.path}</span>
          {readings.simulated ? <span> These numbers come from the model, not from the part.</span> : null}
        </div>
      ) : null}
      <CapabilityTool
        key={`${ws}|${readings?.path ?? ""}`}
        capability="identify.reconstruct_from_sensors_3d"
        title="Find the loads and the stress field"
        intro={
          <>
            Every candidate explanation (which face is loaded, by a force or a pressure) is fitted to the readings with
            exact FEM responses of your part and scored on readings it did not see. You get the loads with their 90%
            bands, the stress everywhere with its spread, and a verdict. Only an identified result becomes the part's
            latest field. Clamped faces and candidate load faces come from the brief unless you set them.
          </>
        }
        initial={{ workspace_dir: ws, ...(readings ? { readings_path: readings.path } : {}) }}
        runLabel="Reconstruct"
        view={(r) =>
          isSensorTwinResult(r) ? (
            <>
              {readings?.simulated ? (
                <div className="banner" role="status">
                  <span className="eyebrow">Simulated</span>
                  <span>These readings were made from the brief, so this shows what the layout can recover, not what the part saw.</span>
                </div>
              ) : null}
              <SensorTwinResult doc={r} />
            </>
          ) : null
        }
      />
      <CalibrateTwin workspace={ws} />
      <SensorLogReplay
        workspace={ws}
        layoutPath={readings?.path ?? null}
        upload={(onDone) => <ReadingsUpload onDone={onDone} label="Upload a log" />}
        onUsePeak={(path) => setReadings({ path, simulated: readings?.simulated ?? false })}
      />
      <details>
        <summary className="muted" style={{ cursor: "pointer" }}>
          No readings yet? Try a sensor layout on simulated readings
        </summary>
        <CapabilityTool
          capability="identify.simulate_sensor_readings_3d"
          title="Simulate readings from the brief"
          intro={
            <>
              Places strain gauges (or displacement sensors) on the free faces, each along the direction the briefed
              load strains it most, and writes the readings with noise. Reconstruct from them to see whether this many
              sensors recover the loads before anything is bonded.
            </>
          }
          initial={{ workspace_dir: ws, count: 12 }}
          runLabel="Simulate readings"
          view={(r) =>
            isSimulated(r) ? (
              <div className="row">
                <span className="muted">
                  Wrote {r.count} {r.kind} readings to <span className="mono">{r.readings_path}</span>.
                </span>
                <Button variant="primary" onClick={() => setReadings({ path: r.readings_path, simulated: true })}>
                  Use these readings
                </Button>
              </div>
            ) : null
          }
        />
      </details>
    </div>
  );
}
