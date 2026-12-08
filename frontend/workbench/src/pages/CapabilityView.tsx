import { useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import type { Envelope } from "../api/types";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import { useCapability } from "../lib/queries";
import { ResultView } from "./ResultView";

/** Generated page for any capability: schema form, dry run, run, result. */
export default function CapabilityView() {
  const { name = "" } = useParams();
  const { data: cap, error: loadError } = useCapability(name);
  const navigate = useNavigate();
  const [env, setEnv] = useState<Envelope | null>(null);

  if (loadError) {
    return <EmptyState title="Unknown capability" detail={`${name} is not registered.`} />;
  }
  if (!cap) return <Spinner />;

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
        </div>
      </div>

      <CapabilityRunner
        key={cap.name}
        cap={cap}
        onJob={(job) => navigate(`/jobs/${job.id}`)}
        onResult={setEnv}
      />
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
