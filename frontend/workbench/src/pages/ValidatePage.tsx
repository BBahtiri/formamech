import { useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { useQueryClient } from "@tanstack/react-query";
import { Button, Card, Tabs } from "../kit";
import {
  GroundingView,
  PicpView,
  ScreeningView,
  TestPlanView,
  Vv10View,
  isGroundingResult,
  isPicpResult,
  isScreeningReport,
  isTestPlan,
  isVv10Dossier,
} from "../components/ValidateResults";
import { BushingLink } from "../components/BushingLink";
import { CapabilityTool } from "../components/CapabilityTool";
import { OutsideModelTool } from "../components/OutsideModel";
import { ReferenceSolverCard } from "../components/ReferenceSolverCard";
import { SensorTwinTool } from "../components/SensorTwin";
import { PageView } from "./PageView";

const TOOLS = [
  { id: "tests", label: "Physical tests of a part", detail: "Check a simulation against measurements and plan the next test." },
  {
    id: "sensors",
    label: "Sensor readings of a part",
    detail: "Find the loads an instrumented part really carries, and the stress everywhere, from a few gauges, DIC points or a fibre.",
  },
  { id: "material", label: "Material coupon tests", detail: "Calibrate a hyperelastic material and validate it on a held-back coupon." },
  {
    id: "external",
    label: "A surrogate from elsewhere",
    detail: "Check a model built outside FormaMech against the solver, or qualify predictions against your own references.",
  },
  { id: "archive", label: "An archive of CAE results", detail: "Screen VTU, XDMF, CalculiX or Abaqus results before training on them." },
] as const;

type ToolId = (typeof TOOLS)[number]["id"];

function HowClaimsAreEarned() {
  return (
    <Card>
      <div className="stack" style={{ gap: 8 }}>
        <span className="eyebrow">How a claim is earned</span>
        <ol className="stack" style={{ gap: 6, margin: 0, paddingLeft: 20 }}>
          <li>
            <strong>Agrees with the solver.</strong>{" "}
            <span className="muted">
              A surrogate is checked against converged FEM on designs it never saw (see <Link to="/p/surrogate">Surrogate</Link>),
              with the solver you choose just below. That is numerical agreement, not proof about the real part.
            </span>
          </li>
          <li>
            <strong>Agrees with physical tests.</strong>{" "}
            <span className="muted">
              This page. Tests held back from calibration decide whether the model reproduces measurements, within their
              uncertainty.
            </span>
          </li>
          <li>
            <strong>Signed off by a person.</strong>{" "}
            <span className="muted">
              Evidence, receipts and the audit trail are collected on <Link to="/p/certify">Certify</Link>.
            </span>
          </li>
        </ol>
      </div>
    </Card>
  );
}

/** Uploads CAE result files into the project and points the screening form at them. */
function ArchiveUpload({ onDone }: { onDone: (dir: string) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(0);

  const upload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      for (const f of Array.from(files)) await api.upload(f);
      await qc.invalidateQueries({ queryKey: ["files"] });
      setCount(files.length);
      onDone("uploads");
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="row">
      <input
        ref={input}
        type="file"
        multiple
        hidden
        accept=".vtu,.xdmf,.inp,.bdf,.csv,.json"
        aria-label="Upload CAE result files"
        onChange={(e) => void upload(e.target.files)}
      />
      <Button variant="tertiary" disabled={busy} onClick={() => input.current?.click()}>
        Upload result files
      </Button>
      <span className="muted">
        {count > 0
          ? `${count} file${count === 1 ? "" : "s"} added to the uploads folder.`
          : "Or put the files in a folder of the project and type its name below."}
      </span>
      {error ? (
        <span role="alert" style={{ color: "var(--danger)" }}>
          {error}
        </span>
      ) : null}
    </div>
  );
}

function ArchiveTool() {
  const [dir, setDir] = useState<string | null>(null);
  return (
    <>
      <ArchiveUpload onDone={setDir} />
      <CapabilityTool
        key={dir ?? "none"}
        capability="ingest.screen_cae_archive"
        title="Screen an archive of CAE results"
        intro={
          <>
            Reads every VTU, XDMF, CalculiX (.frd with .inp) and Abaqus or Nastran file with a field sidecar in a
            folder. It flags duplicates, inverted elements and statistical outliers, then makes a split into train,
            development and holdout parts that never shares a sample between them.
          </>
        }
        initial={dir ? { archive_dir: dir } : { archive_dir: "uploads" }}
        runLabel="Screen archive"
        view={(r) => (isScreeningReport(r) ? <ScreeningView report={r} /> : null)}
      />
    </>
  );
}

/** Validate: bring physical evidence in and see what it does to the claims. */
export function ValidatePage() {
  const [params, setParams] = useSearchParams();
  const requested = params.get("tool");
  const tool: ToolId = TOOLS.some((t) => t.id === requested) ? (requested as ToolId) : "tests";
  const current = TOOLS.find((t) => t.id === tool) ?? TOOLS[0];

  return (
    <PageView
      pageId="validate"
      lead={
        <>
          <HowClaimsAreEarned />
          <ReferenceSolverCard />
          <BushingLink detail="Dynamic stiffness and loss factor of a bushing over amplitude and frequency? Calibrate a twin on part of the matrix and check it on the rest." />
          <div className="banner" role="note">
            <span className="eyebrow">Robot joints</span>
            <span>
              Logged a run of your robot? Its drives&apos; friction, rotor inertia and gearbox stiffness are fitted from the
              log, with a verdict per joint, and written back into the robot.{" "}
              <Link to="/p/robotics?controller=robot">Open Your robot on Robotics (steps 3 to 5)</Link>
            </span>
          </div>
          <section className="stack">
            <h2>What do you have?</h2>
            <Tabs
              label="What do you have"
              tabs={TOOLS}
              value={tool}
              onChange={(id) => setParams({ tool: id }, { replace: true })}
            >
            <p className="muted">{current.detail}</p>

            {tool === "tests" ? (
              <>
                <CapabilityTool
                  capability="validate.ground_surrogate_with_tests"
                  title="Ground a simulation with physical tests"
                  intro={
                    <>
                      One file lists your tests: for each, the conditions, what the sensor measured, what the simulation
                      predicted and the measurement uncertainty, marked as calibration or held-back validation. The
                      simulation is corrected by the calibration tests and judged on the held-back ones. Add candidate
                      tests to the file to get a ranked plan as well.
                    </>
                  }
                  example={{ kind: "component_tests", field: "dataset_json" }}
                  initial={{ batch_size: 3 }}
                  runLabel="Ground with tests"
                  view={(r) =>
                    isGroundingResult(r) ? (
                      <>
                        <GroundingView result={r} />
                        {r.physical_test_plan ? <TestPlanView plan={r.physical_test_plan} /> : null}
                      </>
                    ) : null
                  }
                />
                <CapabilityTool
                  capability="active.recommend_physical_test"
                  title="Plan the next tests"
                  intro={
                    <>
                      Ranks candidate tests by the information each adds per unit of cost, and refuses conditions that are
                      held out for validation or marked unsafe. Uses the same file as above.
                    </>
                  }
                  example={{ kind: "component_tests", field: "dataset_json" }}
                  initial={{ batch_size: 3 }}
                  runLabel="Recommend tests"
                  view={(r) => (isTestPlan(r) ? <TestPlanView plan={r} /> : null)}
                />
              </>
            ) : null}

            {tool === "sensors" ? <SensorTwinTool /> : null}

            {tool === "material" ? (
              <CapabilityTool
                capability="validate.experimental_vv10"
                title="Calibrate a material from coupon tests"
                intro={
                  <>
                    Fits a hyperelastic or plasticity model to uniaxial, equibiaxial or shear coupon curves, then checks
                    it against coupons that were held back. The fit runs as a background job. To identify a material
                    from a full-field image measurement instead, use the <Link to="/p/material">Material</Link> page.
                  </>
                }
                example={{ kind: "coupons", field: "dataset_path" }}
                initial={{ u_num_mpa: 0.05 }}
                runLabel="Calibrate"
                view={(r) => (isVv10Dossier(r) ? <Vv10View dossier={r} /> : null)}
              />
            ) : null}

            {tool === "external" ? <OutsideModelTool /> : null}

            {tool === "external" ? (
              <CapabilityTool
                capability="validate.qualify_external_picp"
                title="Or bring your own references"
                intro={
                  <>
                    For references that do not come from this project. Give it the true values, the predictions and a physics residual for a calibration set and a held-back
                    set. It builds prediction intervals, checks their coverage on the held-back set and writes a
                    hash-pinned dossier. Coverage holds when the new cases resemble the calibration cases.
                  </>
                }
                example={{ kind: "external_surrogate", field: "input_path" }}
                initial={{ output_dir: "qualification/external" }}
                runLabel="Qualify"
                view={(r) => (isPicpResult(r) ? <PicpView result={r} /> : null)}
              />
            ) : null}

            {tool === "archive" ? <ArchiveTool /> : null}
            </Tabs>
          </section>
        </>
      }
    />
  );
}
