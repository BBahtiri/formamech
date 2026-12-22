import { useQueryClient } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Spinner } from "../kit";
import { useCapability } from "../lib/queries";
import type { FormPatch } from "../lib/robotSelection";
import { ResultView } from "../pages/ResultView";
import { CapabilityRunner } from "./CapabilityRunner";
import { JobCard } from "./JobCard";

/** Shown above a result that was computed from the synthetic example file. */
export function ExampleNotice() {
  return (
    <div className="banner" role="status">
      <span className="eyebrow">Example</span>
      <span>
        This result comes from the synthetic example file, not from measurements. Whatever tier it shows describes
        those invented numbers, not your part.
      </span>
    </div>
  );
}

/**
 * One task on a page: a short explanation, the capability's own form, and a result view.
 * When the tool reads a data file, "Load an example" puts a synthetic file with the right layout in
 * the project and fills the form with it, so the first run works before the user has their own data (Validate).
 */
export function CapabilityTool({
  capability,
  title,
  intro,
  initial,
  example,
  runLabel,
  view,
  patches,
}: {
  capability: string;
  title: string;
  intro: ReactNode;
  initial?: Record<string, unknown>;
  example?: { kind: string; field: string };
  runLabel?: string;
  view: (result: unknown) => ReactNode;
  /** Changes the page pushes into the form (joints held from the robot's 3D view, a measured fingertip). */
  patches?: (FormPatch | null | undefined)[];
}) {
  const { data: cap } = useCapability(capability);
  const qc = useQueryClient();
  const [env, setEnv] = useState<Envelope | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [filled, setFilled] = useState<Record<string, unknown>>({});
  const [examplePath, setExamplePath] = useState<string | null>(null);
  const [usedExample, setUsedExample] = useState(false);
  const [formKey, setFormKey] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadExample = async () => {
    if (!example) return;
    setBusy(true);
    setError(null);
    try {
      const doc = await api.validationExample(example.kind);
      const file = new File([JSON.stringify(doc, null, 2)], `example_${example.kind}.json`, {
        type: "application/json",
      });
      const up = await api.upload(file);
      await qc.invalidateQueries({ queryKey: ["files"] });
      setFilled({ [example.field]: up.path });
      setExamplePath(up.path);
      setFormKey((k) => k + 1);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="stack" aria-labelledby={`vt-${capability}`}>
      <h3 id={`vt-${capability}`} style={{ margin: 0 }}>
        {title}
      </h3>
      <div className="muted">{intro}</div>
      {example ? (
        <div className="row">
          <Button variant="tertiary" onClick={() => void loadExample()} disabled={busy}>
            Load an example file
          </Button>
          <span className="muted">Synthetic numbers that show the layout. Replace them with your own tests.</span>
          {busy ? <Spinner label="Adding example" /> : null}
        </div>
      ) : null}
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
      {cap ? (
        <CapabilityRunner
          key={formKey}
          cap={cap}
          initial={{ ...initial, ...filled }}
          {...(runLabel ? { runLabel } : {})}
          {...(patches ? { patches } : {})}
          onSubmit={(data) => setUsedExample(example !== undefined && examplePath !== null && data[example.field] === examplePath)}
          onResult={(e) => {
            setJobId(null);
            setEnv(e);
          }}
          onJob={(j) => {
            setEnv(null);
            setJobId(j.id);
          }}
        />
      ) : (
        <Spinner />
      )}
      {usedExample && (env || jobId) ? <ExampleNotice /> : null}
      {env?.ok && env.result && !env.dry_run ? view(env.result) : null}
      {env ? <ResultView env={env} /> : null}
      {jobId ? (
        <JobCard jobId={jobId} renderResult={(e) => (e.ok && e.result ? view(e.result) : null)} />
      ) : null}
    </section>
  );
}
