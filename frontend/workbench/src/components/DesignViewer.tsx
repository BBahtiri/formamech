import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy, useMemo, useState } from "react";
import { api } from "../api/client";
import { Spinner } from "../kit";
import { designMeshes } from "../lib/mesh";
import { CurveChart } from "./CurveChart";

const Viewer3D = lazy(() => import("./Viewer3D"));

/** Renders a topology or shape optimisation result file in 3D. */
export function DesignViewer({ path }: { path: string }) {
  const set = useQuery({ queryKey: ["design-fields", path], queryFn: () => api.fields(path), retry: false });
  const design = useMemo(() => (set.data ? designMeshes(set.data) : null), [set.data]);
  const [viewId, setViewId] = useState("");
  if (set.isLoading) return <Spinner />;
  if (set.error) return <p className="muted">Could not read {path}.</p>;
  if (!design) return <p className="muted">{path} is not a design result this view understands.</p>;
  const view = design.views.find((v) => v.id === viewId) ?? design.views[design.views.length - 1];
  if (!view) return null;
  return (
    <div className="stack">
      {design.views.length > 1 ? (
        <div className="row" role="group" aria-label="Shape">
          {design.views.map((v) => (
            <label key={v.id} className="row" style={{ gap: 6 }}>
              <input
                type="radio"
                name={`shape-${path}`}
                checked={view.id === v.id}
                onChange={() => setViewId(v.id)}
                style={{ width: "auto", minHeight: 0 }}
              />
              {v.label}
            </label>
          ))}
        </div>
      ) : null}
      <Suspense fallback={<Spinner />}>
        <Viewer3D
          key={view.id}
          mesh={view.mesh}
          fieldSet={view.fieldSet}
          height={380}
          emptyHint="Drag to rotate, scroll to zoom."
        />
      </Suspense>
      {design.history && design.history.length > 1 ? (
        <div className="stack" style={{ gap: 4 }}>
          <span className="eyebrow">Convergence</span>
          <CurveChart
            x={design.history.map((_, i) => i + 1)}
            y={design.history}
            xLabel="Iteration"
            yLabel="Compliance (mJ)"
            label="Compliance against iteration"
          />
        </div>
      ) : null}
    </div>
  );
}
