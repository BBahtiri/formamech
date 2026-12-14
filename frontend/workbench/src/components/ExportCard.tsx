import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card } from "../kit";
import { ResultView } from "../pages/ResultView";

const FORMATS = [
  ["vtu", "ParaView (.vtu)", "Mesh with displacement and von Mises, for ParaView and other CAE tools."],
  ["glb", "glTF (.glb)", "A lightweight 3D model for the web, AR and design review."],
  [
    "usda",
    "OpenUSD (.usda)",
    "Deformed shape with stress colours and provenance, for Omniverse, Isaac Sim and other USD tools.",
  ],
] as const;

type ExportFormat = (typeof FORMATS)[number][0];

/** The file stem: whatever the user typed, without a trailing export extension, "result" when empty. */
const stem = (typed: string): string => typed.trim().replace(/\.(vtu|glb|usda)$/i, "") || "result";

/** Export the current 3D study's mesh and solved fields. */
export function ExportCard() {
  const qc = useQueryClient();
  const [format, setFormat] = useState<ExportFormat>("vtu");
  const [name, setName] = useState("result");
  const [env, setEnv] = useState<Envelope | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const output_path = `exports/${stem(name)}.${format}`;
      setEnv(
        await api.invoke(
          format === "usda" ? "export.usd_3d" : "export.vtu_or_glb_3d",
          format === "usda"
            ? { workspace_dir: "study_3d", output_path }
            : { workspace_dir: "study_3d", output_path, format },
          false,
        ),
      );
      for (const k of ["ledger", "files", "project"]) void qc.invalidateQueries({ queryKey: [k] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <div className="stack">
        <div className="grid grid-4">
          {FORMATS.map(([id, label, hint]) => (
            <label key={id} className="stack" style={{ gap: 2 }}>
              <span className="row" style={{ gap: 6 }}>
                <input
                  type="radio"
                  name="export-format"
                  checked={format === id}
                  onChange={() => setFormat(id)}
                  style={{ width: "auto", minHeight: 0 }}
                />
                {label}
              </span>
              <span className="muted">{hint}</span>
            </label>
          ))}
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">File name</span>
            <input aria-label="File name" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
        </div>
        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void run()}>
            Export
          </Button>
          <span className="muted">Writes to exports/{stem(name)}.{format} in the project.</span>
        </div>
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
        {env ? <ResultView env={env} /> : null}
      </div>
    </Card>
  );
}
