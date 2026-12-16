import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, EmptyState, Spinner } from "../kit";
import { useParametricBundles } from "../lib/bundles";
import { useCapability } from "../lib/queries";
import { CapabilityRunner } from "./CapabilityRunner";
import { BundleDiscretization } from "./BundleDiscretization";
import { BundleRedTeam } from "./BundleRedTeam";
import { BundleQualification, ClaimBadge } from "./BundleQualification";
import { ResultView } from "../pages/ResultView";

interface FmuResult {
  fmu_path: string;
  fmu_sha256: string;
  format?: string;
  claim_level?: string;
  inputs?: string[];
  outputs?: string[];
}

/** Export a trained surrogate as an FMI 3.0 co-simulation unit that carries its claim. */
function ParametricFmu() {
  const qc = useQueryClient();
  const { bundles, loading, preferred } = useParametricBundles();
  const [chosen, setChosen] = useState("");
  const [name, setName] = useState("model");
  const [env, setEnv] = useState<Envelope | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (loading) return <Spinner />;
  const dir = bundles.some((b) => b.dir === chosen) ? chosen : preferred;
  const current = bundles.find((b) => b.dir === dir);
  if (!current) {
    return (
      <EmptyState
        title="No trained surrogate to export"
        detail="Train a parametric surrogate on the Surrogate page. The FMU carries it, so it can be used in other simulation tools."
      />
    );
  }

  const file = `exports/${name.trim().replace(/\.fmu$/i, "") || "model"}.fmu`;
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setEnv(await api.invoke("export.fmu", { bundle_path: dir, output_path: file }, false));
      for (const k of ["ledger", "files", "project"]) void qc.invalidateQueries({ queryKey: [k] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };
  const result = env?.ok ? (env.result as unknown as FmuResult) : null;

  return (
    <Card>
      <div className="stack">
        <div className="row">
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Surrogate</span>
            <select aria-label="Surrogate to export" value={dir} onChange={(e) => setChosen(e.target.value)}>
              {bundles.map((b) => (
                <option key={b.dir} value={b.dir}>
                  {b.dir}
                </option>
              ))}
            </select>
          </label>
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">File name</span>
            <input aria-label="FMU file name" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
        </div>

        <BundleQualification dir={dir} bundleHash={current.manifest.bundle_hash} allowQualify={false} />
        <BundleDiscretization dir={dir} bundleHash={current.manifest.bundle_hash} allowRun={false} />
        <BundleRedTeam dir={dir} bundleHash={current.manifest.bundle_hash} allowRun={false} />

        <p className="muted">
          The FMU embeds the surrogate and its qualification, and refuses any design outside the range it was trained
          on (the in_envelope and admissible outputs go false and the numbers read zero). It runs through Python with
          FormaMech installed, as the 2D export does; it is not a native binary FMU.
        </p>
        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void run()}>
            Export FMU
          </Button>
          <span className="muted">Writes {file} in the project.</span>
        </div>
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
        {result ? (
          <div className="row">
            <ClaimBadge claim={result.claim_level ?? "NOT_VERIFIED"} />
            <span className="muted">
              {result.inputs?.length ?? 0} inputs, {result.outputs?.length ?? 0} outputs
            </span>
          </div>
        ) : null}
        {env ? <ResultView env={env} /> : null}
      </div>
    </Card>
  );
}

/** FMU export: trained 3D surrogates first, verified 2D bundles below. */
export function FmuExport() {
  const { data: cap } = useCapability("export.fmu");
  const [env, setEnv] = useState<Envelope | null>(null);
  if (!cap) return <Spinner />;
  return (
    <div className="stack">
      <ParametricFmu />
      <details>
        <summary>Export a verified 2D bundle instead</summary>
        <div className="stack" style={{ marginTop: 8 }}>
          <p className="muted">
            A 2D bundle from the qualify pipeline is referenced by path rather than embedded, so the FMU needs the
            bundle folder next to it.
          </p>
          <CapabilityRunner cap={cap} initial={{ output_path: "exports/model.fmu" }} runLabel="Export 2D bundle as FMU" onResult={setEnv} />
          {env ? <ResultView env={env} /> : null}
        </div>
      </details>
    </div>
  );
}
