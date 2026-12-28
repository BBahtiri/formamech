import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, Stat, StatusBadge, type Tone } from "../kit";
import { formatNumber } from "../lib/run";
import { DesignViewer } from "./DesignViewer";
import { JobCard } from "./JobCard";

type R = Record<string, unknown>;
const num = (r: R, k: string): number | null => (typeof r[k] === "number" ? (r[k] as number) : null);
const pct = (v: number | null) => (v === null ? "–" : `${formatNumber(v * 100)} %`);
const val = (v: number | null, unit = "") => (v === null ? "–" : `${formatNumber(v)}${unit ? ` ${unit}` : ""}`);

function Grid({ items }: { items: { label: string; value: string; hint?: string }[] }) {
  return (
    <div className="grid grid-4">
      {items.map((i) => (
        <Card key={i.label}>
          <Stat label={i.label} value={i.value} {...(i.hint ? { hint: i.hint } : {})} />
        </Card>
      ))}
    </div>
  );
}

interface MeshRow {
  nodes: number;
  max_displacement_mm: number;
  compliance_mj: number;
  change?: number | null;
}

/** `formamech.mesh-check-v1`: the optimised shape solved again on finer meshes. */
interface MeshCheck {
  status: "HOLDS" | "EXCEEDS_LIMIT" | "STILL_CHANGES" | "NOT_CHECKED";
  reason: string;
  design_mesh: MeshRow;
  meshes: MeshRow[];
}

const MESH_VERDICT: Record<MeshCheck["status"], { tone: Tone; text: string }> = {
  HOLDS: { tone: "certified", text: "holds on finer meshes" },
  EXCEEDS_LIMIT: { tone: "refused", text: "over the limit on a finer mesh" },
  STILL_CHANGES: { tone: "fallback", text: "not verified, still changes on a finer mesh" },
  NOT_CHECKED: { tone: "unverified", text: "not verified, not checked on a finer mesh" },
};

/** Null for results kept by an older FormaMech, which had no such check. */
function meshCheckOf(r: R): MeshCheck | null {
  const c = r["mesh_check"] as Partial<MeshCheck> | null | undefined;
  if (!c || !c.status || !(c.status in MESH_VERDICT) || !c.design_mesh || !Array.isArray(c.meshes)) return null;
  return c as MeshCheck;
}

const sentence = (text: string) => `${text.charAt(0).toUpperCase()}${text.slice(1)}.`;

function MeshSolves({ check }: { check: MeshCheck }) {
  return (
    <details className="chart-data" open={check.status !== "HOLDS"}>
      <summary>The same shape solved on finer meshes</summary>
      <table className="table" aria-label="Solves on finer meshes">
        <thead>
          <tr>
            <th>Mesh</th>
            <th>Nodes</th>
            <th>Max displacement (mm)</th>
            <th>Compliance (mJ)</th>
            <th>Change</th>
          </tr>
        </thead>
        <tbody>
          {[check.design_mesh, ...check.meshes].map((m, i) => (
            <tr key={i}>
              <td>{i === 0 ? "optimiser's" : `finer ${i}`}</td>
              <td className="mono">{m.nodes}</td>
              <td className="mono">{formatNumber(m.max_displacement_mm)}</td>
              <td className="mono">{formatNumber(m.compliance_mj)}</td>
              <td className="mono">{typeof m.change === "number" ? pct(m.change) : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted">
        This shows how far the numbers depend on the mesh. It is not a proven bound on the error.
      </p>
    </details>
  );
}

function Topology({ r }: { r: R }) {
  const certified = r["state"] === "CERTIFIED";
  if (!certified) {
    return (
      <>
        <div className="row">
          <StatusBadge tone="refused">not verified, design refused</StatusBadge>
          <span className="muted">no FEM certificate was issued</span>
        </div>
        <p>{String(r["reason"] ?? "The optimised design could not be verified.")}</p>
        <p className="muted">
          This usually means the optimiser removed material the load path depends on. Try fewer iterations,
          keep more material (a higher volume fraction), or lower the threshold density, then run it again.
          The shape below is what was tried, so you can see where the load path broke.
        </p>
        <Grid
          items={[
            { label: "Material kept", value: pct(num(r, "achieved_volume_fraction")), hint: `target ${pct(num(r, "target_volume_fraction"))}` },
            { label: "Iterations", value: val(num(r, "iterations")) },
          ]}
        />
      </>
    );
  }
  const check = meshCheckOf(r);
  const holds = !check || check.status === "HOLDS";
  const verdict = holds
    ? { tone: "certified" as const, text: check ? "verified by FEM on finer meshes" : "verified by FEM" }
    : MESH_VERDICT[check.status];
  const design = check?.design_mesh;
  return (
    <>
      <div className="row">
        <StatusBadge tone={verdict.tone}>{verdict.text}</StatusBadge>
        <span className="muted">claim: {String(r["claim_level"]).toLowerCase().replace(/_/g, " ")}</span>
      </div>
      <Grid
        items={[
          { label: "Material kept", value: pct(num(r, "achieved_volume_fraction")), hint: `target ${pct(num(r, "target_volume_fraction"))}` },
          {
            label: holds ? "Verified compliance (FEM)" : "Compliance, not verified",
            value: val(num(r, "certified_fem_compliance_mj"), "mJ"),
            hint: design ? `${val(design.compliance_mj, "mJ")} on the optimiser's mesh` : "lower is stiffer",
          },
          {
            label: holds ? "Max displacement (FEM)" : "Max displacement, not verified",
            value: val(num(r, "certified_max_displacement_mm"), "mm"),
            ...(design ? { hint: `${val(design.max_displacement_mm, "mm")} on the optimiser's mesh` } : {}),
          },
          { label: "Iterations", value: val(num(r, "iterations")) },
        ]}
      />
      <p className="muted">{String(r["reason"] ?? "")}</p>
      {check ? <MeshSolves check={check} /> : null}
    </>
  );
}

function Shape({ r }: { r: R }) {
  const minDet = num(r, "min_det_j");
  const check = meshCheckOf(r);
  const finest = check?.meshes[check.meshes.length - 1];
  const before = val(num(r, "initial_max_displacement_mm"), "mm");
  return (
    <>
      <div className="row">
        <StatusBadge tone={minDet !== null && minDet > 0 ? "ok" : "refused"}>
          {minDet !== null && minDet > 0 ? "valid shape, no inverted elements" : "inverted elements"}
        </StatusBadge>
        {check ? <StatusBadge tone={MESH_VERDICT[check.status].tone}>{MESH_VERDICT[check.status].text}</StatusBadge> : null}
        <span className="muted">{val(num(r, "rejected_inversions"))} rejected inversions</span>
      </div>
      <Grid
        items={[
          { label: "Volume saved", value: pct(num(r, "volume_reduction_fraction")), hint: `${val(num(r, "initial_volume_mm3"), "mm³")} → ${val(num(r, "optimized_volume_mm3"), "mm³")}` },
          finest
            ? {
                label: "Max displacement, finest mesh",
                value: val(finest.max_displacement_mm, "mm"),
                hint: `optimiser's mesh: ${val(num(r, "optimized_max_displacement_mm"), "mm")}, before reshaping ${before}`,
              }
            : { label: "Max displacement", value: val(num(r, "optimized_max_displacement_mm"), "mm"), hint: `was ${before}` },
          { label: "Min det J", value: val(minDet), hint: "must stay above 0" },
          { label: "FEM evaluations", value: val(num(r, "fem_evaluations")) },
        ]}
      />
      {(Array.isArray(r["warnings"]) ? (r["warnings"] as string[]) : []).map((w) => (
        <div key={w} className="banner" role="note">
          {w}
        </div>
      ))}
      {/* Where it does not hold, the banner above the result already says why. */}
      {check?.status === "HOLDS" ? <p className="muted">{sentence(check.reason)}</p> : null}
      {check ? <MeshSolves check={check} /> : null}
    </>
  );
}

function Brep({ r, artifacts }: { r: R; artifacts: readonly string[] }) {
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The envelope lists artifacts relative to the project; the result holds an absolute path.
  const rel = artifacts.find((a) => /\.(step|stp)$/i.test(a)) ?? null;
  const passed = r["passed"] === true;

  const mesh = async () => {
    if (!rel) return;
    setError(null);
    try {
      setJobId((await api.submitJob("cad.import_3d", { step_path: rel, mesh_size_mm: 5 }, false)).id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };

  return (
    <>
      <div className="row">
        <StatusBadge tone={passed ? "ok" : "refused"}>{passed ? "watertight and verified" : "failed checks"}</StatusBadge>
        {r["remeshed_fem_verified"] === true ? <StatusBadge tone="certified">round-trip FEM passed</StatusBadge> : null}
      </div>
      <Grid
        items={[
          { label: "Volume", value: val(num(r, "volume_mm3"), "mm³") },
          { label: "Surface area", value: val(num(r, "surface_area_mm2"), "mm²") },
          { label: "Open edges", value: val(num(r, "open_boundary_edge_count")), hint: "0 means watertight" },
          { label: "Bore position error", value: val(num(r, "max_bore_center_error_mm"), "mm") },
        ]}
      />
      <p className="muted">{String(r["reason"] ?? "")}</p>
      {rel ? (
        <div className="row">
          <Button variant="secondary" onClick={() => void api.downloadArtifact(rel)}>
            Download STEP
          </Button>
          <Button variant="primary" onClick={() => void mesh()}>
            Mesh it and analyse
          </Button>
          <span className="muted">Replaces the geometry in the current 3D study.</span>
        </div>
      ) : null}
      {error ? (
        <div className="banner" role="alert">
          {error}
        </div>
      ) : null}
      {jobId ? (
        <div className="stack">
          <JobCard jobId={jobId} />
          <Link to="/p/analysis">Continue to Analysis</Link>
        </div>
      ) : null}
    </>
  );
}

/** Design outcome: verdict, numbers that matter, and the shape itself. */
export function DesignResult({ env }: { env: Envelope }) {
  if (!env.ok || !env.result || env.dry_run) return null;
  const r = env.result as R;
  const schema = String(r["schema"] ?? "");
  const npz = typeof r["artifact_npz"] === "string" ? (r["artifact_npz"] as string) : null;
  let body = null;
  let title = "";
  if (schema.startsWith("formamech.topology-opt")) {
    body = <Topology r={r} />;
    title = "Topology optimisation";
  } else if (schema.startsWith("formamech.ffd-shape-opt")) {
    body = <Shape r={r} />;
    title = "Shape optimisation";
  } else if (schema.startsWith("formamech.brep-synthesis")) {
    body = <Brep r={r} artifacts={env.artifact_paths} />;
    title = "CAD part";
  }
  if (!body) return null;
  return (
    <Card featured>
      <div className="stack">
        <h3 style={{ margin: 0 }}>{title}</h3>
        {body}
        {npz ? <DesignViewer path={npz} /> : null}
      </div>
    </Card>
  );
}
