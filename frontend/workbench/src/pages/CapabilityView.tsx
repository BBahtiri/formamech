import Form from "@rjsf/core";
import type { RJSFSchema } from "@rjsf/utils";
import { customizeValidator } from "@rjsf/validator-ajv8";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import { useCapability } from "../lib/queries";
import { ResultView } from "./ResultView";

// Capability schemas are authored for agents; keep unknown keywords non-fatal.
const validator = customizeValidator({ ajvOptionsOverrides: { strict: false } });
const LONG_RUNNING = new Set(["SOLVER_ORACLE", "TRAINING_JOB"]);

/** Generated page for any capability: schema form, dry run, run, result. */
export default function CapabilityView() {
  const { name = "" } = useParams();
  const { data: cap, error: loadError } = useCapability(name);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [formData, setFormData] = useState<Record<string, unknown>>({});
  const [intent, setIntent] = useState<"run" | "dry">("run");
  const [busy, setBusy] = useState(false);
  const [env, setEnv] = useState<Envelope | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (loadError) {
    return <EmptyState title="Unknown capability" detail={`${name} is not registered.`} />;
  }
  if (!cap) return <Spinner />;

  const asJob = LONG_RUNNING.has(cap.cost_class);

  const submit = async () => {
    setBusy(true);
    setError(null);
    setEnv(null);
    try {
      if (intent === "run" && asJob) {
        const job = await api.submitJob(cap.name, formData, false);
        void qc.invalidateQueries({ queryKey: ["jobs"] });
        navigate(`/jobs/${job.id}`);
        return;
      }
      setEnv(await api.invoke(cap.name, formData, intent === "dry"));
      void qc.invalidateQueries({ queryKey: ["project"] });
    } catch (err) {
      setError(err instanceof ApiError ? `${err.code}: ${err.message}` : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">{cap.page ?? cap.domain}</span>
        <h1 className="mono" style={{ fontSize: 22 }}>
          {cap.name}
        </h1>
        <p className="muted">{cap.summary}</p>
        <div className="row">
          <CostChip cost={cap.cost_class} />
          {asJob ? <span className="muted">Runs as a background job.</span> : null}
        </div>
      </div>

      <div className="card rjsf">
        <Form
          schema={cap.input_schema as RJSFSchema}
          validator={validator}
          formData={formData}
          onChange={(e) => setFormData((e.formData ?? {}) as Record<string, unknown>)}
          onSubmit={() => void submit()}
          showErrorList={false}
          noHtml5Validate
        >
          <div className="row">
            <Button type="submit" variant="primary" disabled={busy} onClick={() => setIntent("run")}>
              {asJob ? "Start job" : "Run"}
            </Button>
            <Button type="submit" disabled={busy} onClick={() => setIntent("dry")}>
              Dry run
            </Button>
            {busy ? <Spinner label="Running" /> : null}
          </div>
        </Form>
      </div>

      {error ? (
        <div className="banner" role="alert" style={{ borderLeftColor: "var(--danger)" }}>
          {error}
        </div>
      ) : null}
      {env ? <ResultView env={env} /> : null}

      {cap.description ? (
        <details>
          <summary className="muted">About this capability</summary>
          <p className="muted" style={{ marginTop: 8 }}>
            {cap.description}
          </p>
        </details>
      ) : null}
      <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner>
    </>
  );
}
