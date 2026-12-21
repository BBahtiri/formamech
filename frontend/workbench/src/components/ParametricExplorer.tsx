import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, EmptyState, Spinner } from "../kit";
import { useParametricBundles } from "../lib/bundles";
import { BundleDiscretization } from "./BundleDiscretization";
import { BundleErrorBands } from "./BundleErrorBands";
import { BundleQualification, claimOf, useQualification } from "./BundleQualification";
import { BundleRedTeam, useRedTeam } from "./BundleRedTeam";
import { fenceContaining } from "../lib/redTeam";
import { JobCard } from "./JobCard";
import { PredictionResult } from "./PredictionResult";

const MODES = [
  ["fast", "Fast", "Surrogate only. Instant, but not verified."],
  ["certified", "Certified", "Estimates the surrogate's error and solves with FEM when it is too large."],
  ["exact", "Exact", "Solves with FEM. Slowest and fully trusted."],
] as const;

type Mode = (typeof MODES)[number][0];

/** Drag the design parameters of a trained surrogate and see the prediction with its trust tier. */
export function ParametricExplorer() {
  const qc = useQueryClient();
  const { bundles: parametric, loading, preferred } = useParametricBundles();

  const [dir, setDir] = useState("");
  useEffect(() => {
    if (parametric.some((b) => b.dir === dir)) return;
    setDir(preferred);
  }, [parametric, dir, preferred]);
  const current = parametric.find((b) => b.dir === dir);
  // A prediction's receipt carries the claim the bundle was saved with (always
  // not verified); the claim it has since earned lives in its qualification report.
  const qualified = claimOf(useQualification(dir, current?.manifest.bundle_hash ?? "").data);
  const redTeamQuery = useRedTeam(dir, current?.manifest.bundle_hash ?? "");
  const redTeam = redTeamQuery.data;
  // An unreadable red team leaves its fences unknown: nothing is verified then.
  const earned = redTeamQuery.isError ? "NOT_VERIFIED" : qualified;

  const [values, setValues] = useState<Record<string, number>>({});
  useEffect(() => {
    if (!current) return;
    setValues(Object.fromEntries(current.manifest.spec.parameters.map((p) => [p.name, p.initial])));
  }, [current?.dir]); // eslint-disable-line react-hooks/exhaustive-deps

  const [mode, setMode] = useState<Mode>("fast");
  const [env, setEnv] = useState<Envelope | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const predict = async () => {
    setBusy(true);
    setError(null);
    setEnv(null);
    setJobId(null);
    const args = { bundle_dir: dir, parameters: values, mode };
    try {
      if (mode === "fast") {
        setEnv(await api.invoke("surrogate.predict_parametric_3d", args, false));
        for (const k of ["session", "measurements", "project"]) void qc.invalidateQueries({ queryKey: [k] });
      } else {
        const job = await api.submitJob("surrogate.predict_parametric_3d", args, false);
        void qc.invalidateQueries({ queryKey: ["jobs"] });
        setJobId(job.id);
      }
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (loading) return <Spinner />;
  if (!current) {
    return (
      <EmptyState
        title="No parametric surrogate in this project yet"
        detail="Train one below. It learns how a parametric part responds, so later predictions take milliseconds."
      />
    );
  }

  const spec = current.manifest.spec;
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <div className="row">
            <h3 style={{ margin: 0 }}>{spec.name}</h3>
            {parametric.length > 1 ? (
              <select aria-label="Surrogate" style={{ width: "auto" }} value={dir} onChange={(e) => setDir(e.target.value)}>
                {parametric.map((b) => (
                  <option key={b.dir} value={b.dir}>
                    {b.dir}
                  </option>
                ))}
              </select>
            ) : (
              <span className="muted mono">{dir}</span>
            )}
          </div>
          <span className="muted">
            trained on {current.manifest.train_count} designs · E = {current.manifest.physics.youngs_modulus_mpa} MPa
          </span>
        </div>

        <div className="grid grid-3">
          {spec.parameters.map((p) => (
            <label key={p.name} className="stack" style={{ gap: 4 }}>
              <span className="row spread">
                <span>{p.name}</span>
                <span className="mono">
                  {values[p.name]?.toFixed(2) ?? "–"} {p.unit}
                </span>
              </span>
              <input
                type="range"
                aria-label={p.name}
                min={p.lower}
                max={p.upper}
                step={(p.upper - p.lower) / 200}
                value={values[p.name] ?? p.initial}
                onChange={(e) => setValues((v) => ({ ...v, [p.name]: Number(e.target.value) }))}
                style={{ minHeight: 0, padding: 0 }}
              />
              <span className="muted" style={{ fontSize: 12 }}>
                range {p.lower} to {p.upper} {p.unit}
              </span>
            </label>
          ))}
        </div>

        <div className="row">
          {MODES.map(([id, label, hint]) => (
            <label key={id} className="row" style={{ gap: 6 }} title={hint}>
              <input type="radio" name="mode" checked={mode === id} onChange={() => setMode(id)} style={{ width: "auto", minHeight: 0 }} />
              {label}
            </label>
          ))}
          <span className="muted">{MODES.find((m) => m[0] === mode)?.[2]}</span>
        </div>

        {(() => {
          const fence = fenceContaining(redTeam, values);
          return fence ? (
            <p className="muted" data-testid="explorer-fence">
              These values are inside the red-team fence of <span className="mono">{fence.counterexample_id}</span>: a fast
              prediction here is not verified. Certified and Exact solve it with FEM.
            </p>
          ) : null;
        })()}
        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void predict()}>
            Predict
          </Button>
          {busy ? <Spinner label="Predicting" /> : null}
          {mode !== "fast" ? <span className="muted">Runs as a background job.</span> : null}
        </div>
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
        {env ? <PredictionResult env={env} claim={earned} /> : null}
        {jobId ? <JobCard jobId={jobId} renderResult={(e) => <PredictionResult env={e} claim={earned} />} /> : null}
        <BundleQualification dir={dir} bundleHash={current.manifest.bundle_hash} />
        <BundleErrorBands dir={dir} bundleHash={current.manifest.bundle_hash} />
        <BundleDiscretization dir={dir} bundleHash={current.manifest.bundle_hash} />
        <BundleRedTeam
          dir={dir}
          bundleHash={current.manifest.bundle_hash}
          manifest={current.manifest}
          onInspect={(parameters) => {
            setValues((v) => ({ ...v, ...parameters }));
            setMode("exact");
          }}
        />
      </div>
    </Card>
  );
}
