import { useProject } from "../lib/queries";
import { PlanPreview } from "./PlanCheck";

/**
 * The certification chain of the part being worked on (check, evaluate the contract, close it), checked
 * against the project before a solve is spent: which inputs are there, which are missing and what
 * makes them, and the FEM solves against the session budget.
 */
export function CertifyPlan() {
  const project = useProject().data;
  if (!project) return null;
  const briefs = project.briefs ?? [];
  // The part with the newest brief (the one the check below offers first); without a brief, the
  // workspace the runs themselves default to, which the plan check resolves from the session.
  const workspace = briefs[0]?.workspace;
  const at = workspace ? { workspace_dir: workspace } : {};
  const steps = [
    { capability: "certify.check_part_3d", arguments: { ...at } },
    { capability: "certify.evaluate_contract_3d", arguments: { ...at } },
    { capability: "certify.close_contract_3d", arguments: { ...at } },
  ];
  return (
    <section className="stack" aria-labelledby="certify-plan-title">
      <h2 id="certify-plan-title" style={{ margin: 0 }}>
        Before you run
      </h2>
      <PlanPreview
        title={`Check, evaluate and close${workspace ? ` (${workspace})` : ""}`}
        intro="The certification runs of this part, checked against the project without solving anything: what each one reads, whether it is there, and the FEM solves against what the session has left."
        steps={steps}
      />
    </section>
  );
}
