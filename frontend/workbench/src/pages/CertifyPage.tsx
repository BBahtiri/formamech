import { ContractSection } from "../components/ContractSection";
import { PartCheckSection } from "../components/PartCheckSection";
import { CertifyPlan } from "../components/CertifyPlan";
import { LedgerPanel } from "../components/LedgerPanel";
import { ReferenceSolverNote } from "../components/ReferenceSolverNote";
import { ReadinessCard } from "../components/ReadinessCard";
import { RevisionSection } from "../components/RevisionSection";
import { SignoffForm } from "../components/SignoffForm";
import { PageView } from "./PageView";

/** Certify hub: does the part meet its brief and its requirements, does a new version of it still do, and is the work reproducible, audited and signed off by a person? */
export function CertifyPage() {
  return (
    <PageView
      pageId="certify"
      lead={
        <>
          <CertifyPlan />
          <PartCheckSection />
          <ContractSection />
          <RevisionSection />
          <ReadinessCard here="certify" />
          <section className="stack" id="audit-trail">
            <h2>Audit trail</h2>
            <ReferenceSolverNote verb="states its accuracy claims against" />
            <LedgerPanel />
          </section>
          <section className="stack" id="signoff">
            <h2>Sign off a release</h2>
            <SignoffForm />
          </section>
        </>
      }
    />
  );
}
