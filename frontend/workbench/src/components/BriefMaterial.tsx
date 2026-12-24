import { Link } from "react-router-dom";
import { Card, Stat } from "../kit";
import { useBrief } from "../lib/brief";
import { forCycles, limitOf } from "../lib/loadCycles";
import { useProject } from "../lib/queries";
import { formatNumber } from "../lib/run";

/**
 * The material linear analyses actually use. The design brief on the Geometry page owns it; this card
 * shows the same values wherever material matters, so there is one owner and no second copy to drift.
 */
export function BriefMaterial() {
  const project = useProject().data;
  const row = project?.briefs?.[0];
  const brief = useBrief(project, row?.workspace ?? null).data;
  const m = brief?.material;
  return (
    <Card>
      <div className="stack">
        <div className="row spread">
          <span className="eyebrow">Material for linear analyses</span>
          <Link to="/p/geometry">{m ? "Change on Geometry" : "Set on Geometry"}</Link>
        </div>
        {m && brief ? (
          <>
            <span>{m.name}</span>
            <div className="grid grid-4">
              <Stat label="Young's modulus (MPa)" value={formatNumber(m.youngs_modulus_mpa)} />
              <Stat label="Poisson's ratio" value={formatNumber(m.poisson_ratio)} />
              <Stat label={`allowable von Mises (MPa)${forCycles(brief.load_cycles)}`} value={formatNumber(limitOf(brief))} />
              <Stat label="target safety factor" value={formatNumber(brief.safety_factor_target)} />
            </div>
            <span className="muted">
              From the design brief. Static analyses and the utilisation check use these values unless an identified
              material model below is made active.
            </span>
          </>
        ) : (
          <span className="muted">
            No design brief yet. State the material, allowable stress and safety factor with the part&apos;s supports and
            loads on the Geometry page; every analysis then uses them.
          </span>
        )}
      </div>
    </Card>
  );
}
