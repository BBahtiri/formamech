import { useState } from "react";
import { BriefMaterial } from "../components/BriefMaterial";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { JobCard } from "../components/JobCard";
import { MaterialResult } from "../components/MaterialResult";
import { SessionCard } from "../components/SessionCard";
import { Spinner } from "../kit";
import type { Envelope } from "../api/types";
import { useCapability } from "../lib/queries";
import { PageView } from "./PageView";
import { ResultView } from "./ResultView";

function Identify() {
  const { data: cap } = useCapability("identify.amortized_material");
  const [env, setEnv] = useState<Envelope | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  if (!cap) return <Spinner />;
  return (
    <section className="stack">
      <h2>Identify a material from measurements</h2>
      <p className="muted">
        Give FormaMech a trained operator and a full-field measurement (digital image correlation frames).
        It returns a hyperelastic material in one pass, checks that the material is physically admissible,
        and plots how it responds in uniaxial tension. Choose the files from your project or upload them.
      </p>
      <CapabilityRunner
        cap={cap}
        initial={{ output_path: "materials/identified.safetensors", points: 25, max_stretch: 1.5 }}
        runLabel="Identify material"
        onResult={(e) => {
          setJobId(null);
          setEnv(e);
        }}
        onJob={(j) => setJobId(j.id)}
      />
      {env ? <MaterialResult env={env} /> : null}
      {env ? <ResultView env={env} /> : null}
      {jobId ? <JobCard jobId={jobId} /> : null}
    </section>
  );
}

/** Material hub: what is active, identify a new one, and the other material tools. */
export function MaterialPage() {
  return (
    <PageView
      pageId="material"
      lead={
        <>
          <BriefMaterial />
          <SessionCard show={["material"]} />
          <Identify />
        </>
      }
    />
  );
}
