import Form from "@rjsf/core";
import type { IconButtonProps, RJSFSchema } from "@rjsf/utils";
import { customizeValidator } from "@rjsf/validator-ajv8";
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "../api/client";
import type { CapabilityDoc, Envelope, Job } from "../api/types";
import { Button, Spinner } from "../kit";
import { useActiveJob } from "../lib/queries";
import type { FormPatch } from "../lib/robotSelection";
import { runsAsJob } from "../lib/run";
import { labelledUiSchema } from "../lib/schemaLabels";
import { ProjectFileWidget, pathUiSchema } from "./ProjectFileWidget";

// Capability schemas are authored for agents; keep unknown keywords non-fatal.
const validator = customizeValidator({ ajvOptionsOverrides: { strict: false } });

// rjsf draws array buttons as bare icons from a font the Workbench does not ship, which leaves empty
// boxes. These say what they do.
const textButton = (text: string) =>
  function ArrayButton({ onClick, disabled }: IconButtonProps) {
    return (
      <Button type="button" variant="secondary" onClick={onClick} disabled={disabled}>
        {text}
      </Button>
    );
  };
const BUTTONS = {
  AddButton: textButton("Add value"),
  RemoveButton: textButton("Remove"),
  CopyButton: textButton("Copy"),
  MoveUpButton: textButton("Move up"),
  MoveDownButton: textButton("Move down"),
};

export interface RunnerProps {
  cap: CapabilityDoc;
  initial?: Record<string, unknown>;
  /** Called when a background job was started (instead of navigating away). */
  onJob?: (job: Job) => void;
  onResult?: (env: Envelope) => void;
  /** Called with the form data just before a run starts, so a page can remember what the run was given. */
  onSubmit?: (data: Record<string, unknown>) => void;
  runLabel?: string;
  /** Changes the page asks the form to take on: each is applied on mount and whenever its version changes. */
  patches?: (FormPatch | null | undefined)[];
}

const NO_PATCHES: (FormPatch | null | undefined)[] = [];

/** Schema-generated form with Run and Dry run, used by every capability page. */
export function CapabilityRunner({ cap, initial, onJob, onResult, onSubmit, runLabel, patches = NO_PATCHES }: RunnerProps) {
  const qc = useQueryClient();
  const [formData, setFormData] = useState<Record<string, unknown>>(() =>
    patches.reduce((form, patch) => patch?.apply(form) ?? form, initial ?? {}),
  );
  const applied = useRef(patches.map((patch) => patch?.version ?? 0));
  useEffect(() => {
    const fresh = patches.filter((patch, k) => (patch?.version ?? 0) !== (applied.current[k] ?? 0));
    applied.current = patches.map((patch) => patch?.version ?? 0);
    if (fresh.length) setFormData((prev) => fresh.reduce((form, patch) => patch?.apply(form) ?? form, prev));
  }, [patches]);
  const [intent, setIntent] = useState<"run" | "dry">("run");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const asJob = runsAsJob(cap);
  // A background job keeps running after it is submitted: the buttons stay off until it ends, so the
  // same solve or meshing run is not started twice.
  const running = useActiveJob([cap.name]) && asJob;
  const uiSchema = useMemo(
    () => labelledUiSchema(cap.input_schema, pathUiSchema(cap.input_schema), cap.units),
    [cap.input_schema, cap.units],
  );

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
      for (const key of ["project", "session", "files", "measurements", "ledger", "plan", "robot"])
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
          uiSchema={uiSchema}
          templates={{ ButtonTemplates: BUTTONS }}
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
            <Button type="submit" variant="primary" disabled={busy || running} onClick={() => setIntent("run")}>
              {running ? "Running…" : (runLabel ?? (asJob ? "Start job" : "Run"))}
            </Button>
            <Button type="submit" disabled={busy || running} onClick={() => setIntent("dry")}>
              Dry run
            </Button>
            {busy || running ? <Spinner label="Running" /> : null}
            {asJob ? (
              <span className="muted">
                {running ? "This runs in the background; the result appears below." : "Runs as a background job."}
              </span>
            ) : null}
          </div>
        </Form>
      </div>
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
    </div>
  );
}
