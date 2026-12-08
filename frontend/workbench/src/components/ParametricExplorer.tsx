import { useQueries } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope, ParametricBundle } from "../api/types";
import { Button, Card, EmptyState, Spinner } from "../kit";
import { useProject, useSession } from "../lib/queries";
import { JobCard } from "./JobCard";
import { PredictionResult } from "./PredictionResult";
import { useQueryClient } from "@tanstack/react-query";

const PARAMETRIC_SCHEMA = "formamech.parametric-3d-bundle-v1";

const MODES = [
  ["fast", "Fast", "Surrogate only. Instant, but not verified."],
  ["certified", "Certified", "Adds one FEM check against the surrogate."],
  ["exact", "Exact", "Solves with FEM. Slowest and fully trusted."],
] as const;

type Mode = (typeof MODES)[number][0];

const manifestPath = (dir: string) => (dir === "." ? "bundle.json" : `${dir}/bundle.json`);

/** Drag the design parameters of a trained surrogate and see the prediction with its trust tier. */
export function ParametricExplorer() {
  const qc = useQueryClient();
  const bundles = useProject().data?.bundles ?? [];
  const active = useSession().data?.snapshot.metadata.active_parametric_bundle_3d ?? null;
  const manifests = useQueries({
    queries: bundles.map((dir) => ({
      queryKey: ["bundle-manifest", dir],
      queryFn: () => api.artifactJson<ParametricBundle>(manifestPath(dir)),
      retry: false,
    })),
  });
  const parametric = useMemo(
    () =>
      bundles
        .map((dir, i) => ({ dir, manifest: manifests[i]?.data }))
        .filter((b): b is { dir: string; manifest: ParametricBundle } => b.manifest?.schema === PARAMETRIC_SCHEMA),
    [bundles, manifests],
  );

  const [dir, setDir] = useState("");
  useEffect(() => {
    if (parametric.some((b) => b.dir === dir)) return;
    const preferred = parametric.find((b) => active && (b.dir === active || active.startsWith(`${b.dir}/`)));
    setDir((preferred ?? parametric[0])?.dir ?? "");
  }, [parametric, dir, active]);
  const current = parametric.find((b) => b.dir === dir);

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

  if (bundles.length > 0 && manifests.some((m) => m.isLoading)) return <Spinner />;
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
        {env ? <PredictionResult env={env} /> : null}
        {jobId ? <JobCard jobId={jobId} renderResult={(e) => <PredictionResult env={e} />} /> : null}
      </div>
    </Card>
  );
}
