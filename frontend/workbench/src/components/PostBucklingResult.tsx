import { useState } from "react";
import type { Envelope } from "../api/types";
import { Stat, Tabs } from "../kit";
import { formatNumber } from "../lib/run";
import { CurveChart } from "./CurveChart";
import { PartFields } from "./PartFields";

export const POST_BUCKLING_CAPABILITY = "fem.solve_post_buckling_3d";

/** What the page reads from a `formamech.post-buckling-3d-result-v1` document. */
interface PostBucklingDoc {
  workspace_dir: string;
  meaning: string;
  total_load_n: number;
  linear_buckling_factor: number | null;
  imperfection_mm: number;
  limit_load_factor: number | null;
  limit_step: number | null;
  max_load_factor_reached: number;
  path: { load_n: number[]; load_displacement_mm: number[] };
  peak_von_mises_mpa_at_end: number;
  peak_von_mises_mpa_at_limit: number | null;
  allowable_von_mises_mpa: number | null;
  fields_npz: string;
  limit_fields_npz: string | null;
  receipt_sha256: string;
}

type Shape = "limit" | "end";

const times = (factor: number) => `${formatNumber(factor)} times your load`;

function stressHint(doc: PostBucklingDoc): string | undefined {
  return doc.allowable_von_mises_mpa === null
    ? undefined
    : `your brief allows ${formatNumber(doc.allowable_von_mises_mpa)} MPa`;
}

function Shapes({ doc }: { doc: PostBucklingDoc }) {
  const [shape, setShape] = useState<Shape>("limit");
  const view = (file: string) => (
    <PartFields key="part" workspace={doc.workspace_dir} file={file} version={doc.receipt_sha256} trueScale />
  );
  if (doc.limit_fields_npz === null) return view(doc.fields_npz);
  return (
    <Tabs<Shape>
      label="Shape of the part"
      tabs={[
        { id: "limit", label: "As it gives way" },
        { id: "end", label: "At the end of the path" },
      ]}
      value={shape}
      onChange={setShape}
    >
      {view(shape === "limit" ? doc.limit_fields_npz : doc.fields_npz)}
    </Tabs>
  );
}

/** The load a part can not be pushed past, the path that leads there and beyond, and its shape on the way. */
export function PostBucklingResult({ env }: { env: Envelope }) {
  if (!env.ok || env.dry_run || env.capability !== POST_BUCKLING_CAPABILITY || !env.result) return null;
  const doc = env.result as unknown as PostBucklingDoc;
  if (!Array.isArray(doc.path?.load_n)) return null;
  const travel = doc.path.load_displacement_mm;
  const limit = doc.limit_load_factor;
  const at = doc.limit_step === null ? undefined : travel[doc.limit_step];
  const linear = doc.linear_buckling_factor;
  return (
    <div className="stack">
      <p style={{ margin: 0 }}>{doc.meaning}</p>
      <div className="grid grid-3">
        {limit === null ? (
          <Stat
            label="Carried without giving way (N)"
            value={formatNumber(doc.max_load_factor_reached * doc.total_load_n)}
            hint={times(doc.max_load_factor_reached)}
          />
        ) : (
          <Stat label="Gives way at (N)" value={formatNumber(limit * doc.total_load_n)} hint={times(limit)} />
        )}
        <Stat
          label="Linear buckling load (N)"
          value={linear === null ? "none found" : formatNumber(linear * doc.total_load_n)}
          hint={linear === null ? undefined : `${times(linear)}, for the perfect shape`}
        />
        <Stat
          label={limit === null ? "Largest stress at the end (MPa)" : "Largest stress as it gives way (MPa)"}
          value={formatNumber(doc.peak_von_mises_mpa_at_limit ?? doc.peak_von_mises_mpa_at_end)}
          hint={stressHint(doc)}
        />
      </div>
      <CurveChart
        x={travel}
        y={doc.path.load_n}
        xLabel="Travel of the loaded faces along the load (mm)"
        yLabel="Load (N)"
        label="Load against travel, through the point where the part gives way"
        points={limit === null || at === undefined ? [] : [{ x: at, y: limit * doc.total_load_n, label: "gives way" }]}
        levels={[{ y: doc.total_load_n, label: "your load" }]}
      />
      <Shapes doc={doc} />
      <p className="muted" style={{ margin: 0 }}>
        The part starts {formatNumber(doc.imperfection_mm)} mm out of shape, as real parts do. A larger start lowers the
        load it reaches, so set the imperfection to the flatness your process holds.
      </p>
    </div>
  );
}
