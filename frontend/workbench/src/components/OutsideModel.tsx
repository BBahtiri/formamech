import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { Button, Card, CostChip, EpistemicBanner, ReceiptChip, Spinner, StatusBadge } from "../kit";
import { useFiles } from "../lib/queries";
import type { ModelTestDoc, OutsideCheckDoc, OutsideQuantity } from "../lib/validate";
import { CapabilityTool } from "./CapabilityTool";
import { PartFields } from "./PartFields";

const QUANTITY_LABEL: Record<OutsideQuantity, string> = {
  peak_von_mises: "Peak von Mises stress",
  max_displacement: "Largest displacement",
};

const pct = (v: number | null) => (v === null ? "none" : `${(v * 100).toFixed(1)}%`);

export function isModelTest(r: unknown): r is ModelTestDoc {
  return typeof r === "object" && r !== null && "test_dir" in r && "files" in r;
}

export function isOutsideCheck(r: unknown): r is OutsideCheckDoc {
  return typeof r === "object" && r !== null && "quantities" in r && "worst_case" in r;
}

function Downloads({ paths }: { paths: string[] }) {
  return (
    <div className="row" style={{ flexWrap: "wrap" }}>
      {paths.map((path) => (
        <Button key={path} variant="tertiary" onClick={() => void api.downloadArtifact(path)}>
          Download {path.split("/").pop()}
        </Button>
      ))}
    </div>
  );
}

/** The load cases that were written, and what the user's model has to answer. */
export function ModelTestView({ doc }: { doc: ModelTestDoc }) {
  const { calibration, validation, holdout } = doc.cases;
  const total = calibration + validation + holdout;
  return (
    <Card>
      <div className="stack">
        <h3 style={{ margin: 0 }}>{total} load cases written</h3>
        <p className="muted">
          {calibration} set the interval, {validation} weigh the force balance and {holdout} decide the verdict. None of
          them comes with an answer.
          {doc.practice_cases > 0 ? ` ${doc.practice_cases} solved practice loads are in practice.npz.` : ""}
        </p>
        <p>
          Run your model on <span className="mono">cases.npz</span> and save <span className="mono">case_id</span> with{" "}
          <span className="mono">
            displacement_mm ({total}, {doc.part_nodes}, 3)
          </span>
          , <span className="mono">von_mises_mpa</span>, or both, in one .npz file. Then check it below.
        </p>
        <Downloads paths={doc.files} />
      </div>
    </Card>
  );
}

/** What the verdict is about: the loads it holds for and the bar the model had to clear. */
function Scope({ doc }: { doc: OutsideCheckDoc }) {
  const { load_from, load_to, turn_deg } = doc.test.load_range;
  const { calibration, holdout } = doc.test.cases;
  const fields = [
    ["stress", doc.fields.von_mises_field],
    ["displacement", doc.fields.displacement_field],
  ] as const;
  return (
    <p className="muted" style={{ margin: 0 }}>
      Loads of <span className="mono">{load_from}</span> to <span className="mono">{load_to}</span> times your part&apos;s,
      turned up to <span className="mono">{turn_deg}°</span>: <span className="mono">{calibration}</span> to calibrate,{" "}
      <span className="mono">{holdout}</span> held out. To pass, the interval must hold for{" "}
      <span className="mono">{pct(doc.coverage)}</span> of loads and at most{" "}
      <span className="mono">{pct(doc.max_solver_share)}</span> may go to the solver.
      {fields.map(([name, gap]) =>
        gap ? (
          <span key={name}>
            {" "}
            Whole {name} field: median gap <span className="mono">{pct(gap.median_gap)}</span>, worst{" "}
            <span className="mono">{pct(gap.worst_gap)}</span>.
          </span>
        ) : null,
      )}
    </p>
  );
}

/** Which of the fields on the worst case are the model's own. */
function worstCaseCaption(gave: string[]): string {
  const stress = gave.includes("von_mises_mpa");
  const moved = gave.includes("displacement_mm");
  if (stress && moved) return "The von Mises stress and displacement are your model's.";
  if (stress) return "The von Mises stress is your model's; the displacement is the solver's.";
  return "The displacement is your model's; its von Mises stress was computed from it.";
}

/** How close the model came to the solver, quantity by quantity, and where it was furthest off. */
export function OutsideCheckView({ doc }: { doc: OutsideCheckDoc }) {
  const qualified = doc.verdict === "QUALIFIED";
  const rows = Object.entries(doc.quantities) as [OutsideQuantity, NonNullable<OutsideCheckDoc["quantities"][OutsideQuantity]>][];
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>{doc.model.name} against the solver</h3>
          <StatusBadge tone={qualified ? "ok" : "refused"}>{qualified ? "qualified" : "not qualified"}</StatusBadge>
          <StatusBadge tone={qualified ? "heldout" : "unverified"}>{qualified ? "held out" : "not verified"}</StatusBadge>
        </div>
        <Scope doc={doc} />
        <ul className="stack" style={{ gap: 6, margin: 0, paddingLeft: 20 }}>
          {doc.findings.map((finding) => (
            <li key={finding}>{finding}</li>
          ))}
        </ul>
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Quantity</th>
              <th scope="col">Within {pct(doc.tolerance)}</th>
              <th scope="col">Median gap</th>
              <th scope="col">Worst gap</th>
              <th scope="col">Interval (±)</th>
              <th scope="col">Answered by the model</th>
              <th scope="col">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, q]) => (
              <tr key={name}>
                <th scope="row">{QUANTITY_LABEL[name]}</th>
                <td className="mono">
                  {q.within_tolerance} of {q.held_out_cases}
                </td>
                <td className="mono">{pct(q.median_gap)}</td>
                <td className="mono">{pct(q.worst_gap)}</td>
                <td className="mono">{q.band === null ? "no bound" : pct(q.band)}</td>
                <td className="mono">
                  {q.answered_by_model} of {q.held_out_cases}
                </td>
                <td>
                  <StatusBadge tone={q.verdict === "QUALIFIED" ? "ok" : "refused"}>
                    {q.verdict === "QUALIFIED" ? "passed" : "not passed"}
                  </StatusBadge>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="stack" style={{ gap: 6 }}>
          <p className="muted" style={{ margin: 0 }}>
            The load where the peak stress was furthest off (<span className="mono">{doc.worst_case.case_id}</span>).{" "}
            {worstCaseCaption(doc.model.gave)} The solver&apos;s stress and the gap are beside them.
          </p>
          <PartFields
            workspace={doc.workspace_dir}
            file={doc.worst_case.fields_npz}
            version={doc.report_sha256}
            opensWith="stress_gap_mpa"
          />
        </div>
        <Downloads paths={[doc.markdown_path, doc.report_path, doc.references_path]} />
        <EpistemicBanner>
          Compared with {doc.reference_solver.label}. {doc.limits.join(" ")}
        </EpistemicBanner>
        <ReceiptChip sha={doc.report_sha256} />
      </div>
    </Card>
  );
}

/** The newest check in the project, so that a result can be reopened without another solve. */
function LastCheck() {
  const newest = (useFiles([".json"]).data ?? [])
    .filter((f) => f.path.endsWith("/latest_check.json"))
    .sort((a, b) => b.mtime - a.mtime)[0];
  const [open, setOpen] = useState(false);
  const doc = useQuery({
    queryKey: ["outside-check", newest?.path, newest?.mtime],
    queryFn: () => api.artifactJson<OutsideCheckDoc>(newest?.path ?? ""),
    enabled: open && newest !== undefined,
  });
  const testDir = doc.data?.test_dir;
  const test = useQuery({
    queryKey: ["outside-test", testDir, newest?.mtime],
    queryFn: () => api.artifactJson<{ test_sha256: string }>(`${testDir ?? ""}/test.json`),
    enabled: open && testDir !== undefined,
    // The test can be written again while the page is open.
    staleTime: 0,
  });
  if (!newest) return null;
  return (
    <section className="stack" aria-label="Last check">
      <div>
        <Button variant="tertiary" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide the last check" : "Show the last check"}
        </Button>
      </div>
      {open && doc.isLoading ? <Spinner /> : null}
      {open && doc.isError ? (
        <div className="banner banner-danger" role="alert">
          The last check could not be read.
        </div>
      ) : null}
      {open && doc.data ? (
        <>
          <div className="banner" role="note">
            <span className="eyebrow">Earlier run</span>
            <span>
              {test.data && test.data.test_sha256 !== doc.data.test_sha256
                ? "A new test has been written since. This result is about the old one."
                : "It describes the part and the test as they were then."}
            </span>
          </div>
          <OutsideCheckView doc={doc.data} />
        </>
      ) : null}
    </section>
  );
}

/** A model built elsewhere, checked on load cases of the project's part: write them, then check its answers. */
export function OutsideModelTool() {
  return (
    <>
      <CapabilityTool
        capability="validate.prepare_model_test_3d"
        title="1. Write load cases for your model"
        intro={
          <>
            For a surrogate from PhysicsNeMo, PyTorch or anywhere else. FormaMech draws loads around those of your part
            and writes them with its mesh and supports. It never runs your model. It uses the part and setup from{" "}
            <Link to="/p/geometry">Geometry</Link>. Only practice loads cost solves here. <CostChip cost="SOLVER_ORACLE" />
          </>
        }
        runLabel="Write load cases"
        view={(r) => (isModelTest(r) ? <ModelTestView doc={r} /> : null)}
      />
      <CapabilityTool
        capability="validate.check_outside_model_3d"
        title="2. Check your model's answers"
        intro={
          <>
            Solves the same loads, one solve each, and compares. The solves are kept, so the next version of your model
            costs none. <CostChip cost="SOLVER_ORACLE" />
          </>
        }
        runLabel="Check against the solver"
        view={(r) => (isOutsideCheck(r) ? <OutsideCheckView doc={r} /> : null)}
      />
      <LastCheck />
    </>
  );
}
