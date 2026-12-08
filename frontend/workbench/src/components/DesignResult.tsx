import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, Stat, StatusBadge } from "../kit";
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
  return (
    <>
      <div className="row">
        <StatusBadge tone="certified">verified by FEM</StatusBadge>
        <span className="muted">claim: {String(r["claim_level"]).toLowerCase().replace(/_/g, " ")}</span>
      </div>
      <Grid
        items={[
          { label: "Material kept", value: pct(num(r, "achieved_volume_fraction")), hint: `target ${pct(num(r, "target_volume_fraction"))}` },
          { label: "Verified compliance (FEM)", value: val(num(r, "certified_fem_compliance_mj"), "mJ"), hint: "lower is stiffer" },
          { label: "Max displacement (FEM)", value: val(num(r, "certified_max_displacement_mm"), "mm") },
          { label: "Iterations", value: val(num(r, "iterations")) },
        ]}
      />
      <p className="muted">{String(r["reason"] ?? "")}</p>
    </>
  );
}

function Shape({ r }: { r: R }) {
  const minDet = num(r, "min_det_j");
  return (
    <>
      <div className="row">
        <StatusBadge tone={minDet !== null && minDet > 0 ? "ok" : "refused"}>
          {minDet !== null && minDet > 0 ? "valid shape, no inverted elements" : "inverted elements"}
        </StatusBadge>
        <span className="muted">{val(num(r, "rejected_inversions"))} rejected inversions</span>
      </div>
      <Grid
        items={[
          { label: "Volume saved", value: pct(num(r, "volume_reduction_fraction")), hint: `${val(num(r, "initial_volume_mm3"), "mm³")} → ${val(num(r, "optimized_volume_mm3"), "mm³")}` },
          { label: "Max displacement", value: val(num(r, "optimized_max_displacement_mm"), "mm"), hint: `was ${val(num(r, "initial_max_displacement_mm"), "mm")}` },
          { label: "Min det J", value: val(minDet), hint: "must stay above 0" },
          { label: "FEM evaluations", value: val(num(r, "fem_evaluations")) },
        ]}
      />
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
