import type { UiSchema, WidgetProps } from "@rjsf/utils";
import { useRef } from "react";
import { api } from "../api/client";
import { Button } from "../kit";
import { useFiles, useProject } from "../lib/queries";
import { useQueryClient } from "@tanstack/react-query";

/** What a path-like field expects, by its name. Anything unknown accepts any file. */
const HINTS: Record<string, { suffixes: string[]; bundle?: boolean }> = {
  operator_path: { suffixes: [".safetensors"] },
  observation_path: { suffixes: [".npz"] },
  step_path: { suffixes: [".step", ".stp", ".stl"] },
  observations_path: { suffixes: [".npz", ".csv", ".json"] },
  predictions_path: { suffixes: [".npz"] },
  dataset_json: { suffixes: [".json"] },
  dataset_path: { suffixes: [".json"] },
  input_path: { suffixes: [".json"] },
  robot_path: { suffixes: [".urdf", ".xml"] },
  log_path: { suffixes: [".csv"] },
  validation_log_path: { suffixes: [".csv"] },
  drives_path: { suffixes: [".json"] },
  excitation_path: { suffixes: [".json"] },
  bundle_path: { suffixes: [], bundle: true },
  bundle_dir: { suffixes: [], bundle: true },
};

export function hintFor(name: string): { suffixes: string[]; bundle?: boolean } | null {
  const known = HINTS[name];
  if (known) return known;
  return name.endsWith("_path") ? { suffixes: [] } : null;
}

/** rjsf uiSchema that swaps every path-like string field for the project file picker. */
export function pathUiSchema(schema: Record<string, unknown>): UiSchema {
  const props = (schema["properties"] ?? {}) as Record<string, { type?: string; enum?: unknown }>;
  const ui: UiSchema = {};
  for (const [name, def] of Object.entries(props)) {
    if (def.type === "string" && !def.enum && hintFor(name)) ui[name] = { "ui:widget": "ProjectFile" };
  }
  return ui;
}

/** Text input with the project's files as suggestions, plus an upload button. */
export function FilePathInput({
  id,
  name,
  value,
  onChange,
  disabled,
  required,
}: {
  id: string;
  name: string;
  value: string | undefined;
  onChange: (value: string | undefined) => void;
  disabled?: boolean | undefined;
  required?: boolean | undefined;
}) {
  const hint = hintFor(name) ?? { suffixes: [] };
  const files = useFiles(hint.suffixes).data ?? [];
  const bundles = useProject().data?.bundles ?? [];
  const options = hint.bundle ? bundles : files.map((f) => f.path);
  const input = useRef<HTMLInputElement>(null);
  const qc = useQueryClient();
  const uploadable = !hint.bundle;
  const accept = hint.suffixes.length ? hint.suffixes.join(",") : undefined;

  const onFile = async (f: File | undefined) => {
    if (!f) return;
    const up = await api.upload(f);
    await qc.invalidateQueries({ queryKey: ["files"] });
    onChange(up.path);
  };

  return (
    <div className="row" style={{ flexWrap: "nowrap" }}>
      <input
        id={id}
        list={`${id}-files`}
        value={value ?? ""}
        required={required}
        disabled={disabled}
        placeholder={options.length ? "Choose a file or type a path" : "Type a path inside the project"}
        onChange={(e) => onChange(e.target.value === "" ? undefined : e.target.value)}
      />
      <datalist id={`${id}-files`}>
        {options.map((o) => (
          <option key={o} value={o} />
        ))}
      </datalist>
      {uploadable ? (
        <>
          <input
            ref={input}
            type="file"
            accept={accept}
            hidden
            aria-label={`Upload for ${name}`}
            onChange={(e) => void onFile(e.target.files?.[0])}
          />
          <Button type="button" variant="tertiary" disabled={disabled} onClick={() => input.current?.click()}>
            Upload
          </Button>
        </>
      ) : null}
    </div>
  );
}

/** rjsf widget: every path-like field in a capability form uses the picker. */
export function ProjectFileWidget({ id, name, value, onChange, disabled, required }: WidgetProps) {
  return (
    <FilePathInput
      id={id}
      name={name}
      value={value as string | undefined}
      onChange={onChange}
      disabled={disabled}
      required={required}
    />
  );
}
