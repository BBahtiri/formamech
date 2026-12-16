import { Card, StatusBadge } from "../kit";
import { useSession } from "../lib/queries";

/** What the harness session currently holds: active material, bundle and budgets. */
export function SessionCard({ show }: { show: ("material" | "bundle" | "budget")[] }) {
  const meta = useSession().data?.snapshot.metadata;
  if (!meta) return null;
  return (
    <Card>
      <div className="grid grid-3">
        {show.includes("material") ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">Identified material model</span>
            {meta.active_material_artifact ? (
              <>
                <span className="mono">{meta.active_material_model ?? meta.active_material_artifact}</span>
                <span className="row" style={{ gap: 6 }}>
                  <StatusBadge tone={meta.active_material_admitted ? "ok" : "fallback"}>
                    {meta.active_material_admitted ? "admitted" : "not admitted"}
                  </StatusBadge>
                  <span className="muted mono">{meta.active_material_artifact}</span>
                </span>
              </>
            ) : (
              <span className="muted">None active. Analyses use the material in the design brief.</span>
            )}
          </div>
        ) : null}
        {show.includes("bundle") ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">Active surrogate</span>
            {meta.active_parametric_bundle_3d ? (
              <span className="mono">{meta.active_parametric_bundle_3d}</span>
            ) : (
              <span className="muted">None yet. Train one below.</span>
            )}
          </div>
        ) : null}
        {show.includes("budget") ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">Session budget</span>
            <span>
              {meta.fem_solves_remaining} of {meta.max_fem_solves} FEM solves left
            </span>
            <span className="muted">
              {meta.training_epochs_remaining} of {meta.max_training_epochs} training epochs left
            </span>
          </div>
        ) : null}
      </div>
    </Card>
  );
}
