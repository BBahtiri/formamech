import Form from "@rjsf/core";
import type { RJSFSchema } from "@rjsf/utils";
import { customizeValidator } from "@rjsf/validator-ajv8";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { CapabilityDoc, Envelope, Job } from "../api/types";
import { Button, Spinner } from "../kit";
import { runsAsJob } from "../lib/run";
import { ProjectFileWidget, pathUiSchema } from "./ProjectFileWidget";

// Capability schemas are authored for agents; keep unknown keywords non-fatal.
const validator = customizeValidator({ ajvOptionsOverrides: { strict: false } });

export interface RunnerProps {
  cap: CapabilityDoc;
  initial?: Record<string, unknown>;
  /** Called when a background job was started (instead of navigating away). */
  onJob?: (job: Job) => void;
  onResult?: (env: Envelope) => void;
  /** Called with the form data just before a run starts, so a page can remember what the run was given. */
  onSubmit?: (data: Record<string, unknown>) => void;
  runLabel?: string;
}

/** Schema-generated form with Run and Dry run, used by every capability page. */
export function CapabilityRunner({ cap, initial, onJob, onResult, onSubmit, runLabel }: RunnerProps) {
  const qc = useQueryClient();
  const [formData, setFormData] = useState<Record<string, unknown>>(initial ?? {});
  const [intent, setIntent] = useState<"run" | "dry">("run");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const asJob = runsAsJob(cap);

  const submit = async () => {
    setBusy(true);
    setError(null);
    onSubmit?.(formData);
    try {
      if (intent === "run" && asJob) {
        const job = await api.submitJob(cap.name, formData, false);
        void qc.invalidateQueries({ queryKey: ["jobs"] });
        onJob?.(job);
        return;
      }
      const env = await api.invoke(cap.name, formData, intent === "dry");
      for (const key of ["project", "session", "files", "measurements", "ledger"])
        void qc.invalidateQueries({ queryKey: [key] });
      onResult?.(env);
    } catch (err) {
      setError(err instanceof ApiError ? `${err.code}: ${err.message}` : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <div className="card rjsf">
        <Form
          schema={cap.input_schema as RJSFSchema}
          validator={validator}
          widgets={{ ProjectFile: ProjectFileWidget }}
          uiSchema={pathUiSchema(cap.input_schema)}
          formData={formData}
          // An optional list with a minimum length is left empty (the capability then uses its own
          // default) instead of being filled with blank rows that can never validate.
          experimental_defaultFormStateBehavior={{ arrayMinItems: { populate: "requiredOnly" } }}
          onChange={(e) => setFormData((e.formData ?? {}) as Record<string, unknown>)}
          onSubmit={() => void submit()}
          showErrorList={false}
          noHtml5Validate
        >
          <div className="row">
            <Button type="submit" variant="primary" disabled={busy} onClick={() => setIntent("run")}>
              {runLabel ?? (asJob ? "Start job" : "Run")}
            </Button>
            <Button type="submit" disabled={busy} onClick={() => setIntent("dry")}>
              Dry run
            </Button>
            {busy ? <Spinner label="Running" /> : null}
            {asJob ? <span className="muted">Runs as a background job.</span> : null}
          </div>
        </Form>
      </div>
      {error ? (
        <div className="banner" role="alert" style={{ borderLeftColor: "var(--danger)" }}>
          {error}
        </div>
      ) : null}
    </div>
  );
}
