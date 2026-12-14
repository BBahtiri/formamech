import { LedgerPanel } from "../components/LedgerPanel";
import { ReferenceSolverNote } from "../components/ReferenceSolverNote";
import { ReadinessCard } from "../components/ReadinessCard";
import { SignoffForm } from "../components/SignoffForm";
import { PageView } from "./PageView";

/** Certify hub: is the work reproducible, audited and signed off by a person? */
export function CertifyPage() {
  return (
    <PageView
      pageId="certify"
      lead={
        <>
          <ReadinessCard />
          <section className="stack">
            <h2>Audit trail</h2>
            <ReferenceSolverNote verb="states its accuracy claims against" />
            <LedgerPanel />
          </section>
          <section className="stack" id="signoff">
            <h2>Sign off a release</h2>
            <SignoffForm />
          </section>
          <h2>All certify capabilities</h2>
        </>
      }
    />
  );
}
