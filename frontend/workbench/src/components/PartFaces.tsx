import { Suspense, lazy } from "react";
import type { PreviewMesh } from "../api/types";
import { Spinner } from "../kit";
import { faceColorCss, type FacePaint } from "../lib/faceRoles";

const FacePicker = lazy(() => import("./FacePicker"));

interface Props {
  mesh: PreviewMesh;
  roles: Record<string, FacePaint>;
  /** What each colour in the picture means. */
  legend: [FacePaint, string][];
  selected?: string | null;
  onPick?: (tag: string | null) => void;
  height?: number;
}

const nothing = () => undefined;

/** The part with its faces painted, and a key to the colours. */
export function PartFaces({ mesh, roles, legend, selected = null, onPick = nothing, height = 320 }: Props) {
  return (
    <div className="stack" style={{ gap: 8 }}>
      <Suspense fallback={<Spinner />}>
        <FacePicker mesh={mesh} roles={roles} selected={selected} onPick={onPick} height={height} />
      </Suspense>
      <div className="row muted" style={{ gap: 12 }} aria-label="Colour key">
        {legend.map(([paint, text]) => (
          <span key={paint}>
            <span style={{ color: faceColorCss(paint) }}>■</span> {text}
          </span>
        ))}
      </div>
    </div>
  );
}
