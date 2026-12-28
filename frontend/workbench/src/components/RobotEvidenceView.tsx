import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, StatusBadge } from "../kit";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import { type EvidenceCheck, OF_CHECK, OF_REQUIREMENT, type RobotEvidence } from "../lib/robotEvidence";
import { RobotStepLink } from "./RobotStepLink";

/** The step on the Robotics page, or the page of a capability that has none there. */
function StepLink({ capability, children }: { capability: string; children: string }) {
  if (/^(robotics|control)\./.test(capability) || capability.startsWith("export."))
    return <RobotStepLink capability={capability}>{children}</RobotStepLink>;
  return <Link to={capabilityHref(capability)}>{children}</Link>;
}

function OpenPoints({ result }: { result: RobotEvidence }) {
  const labels = new Map([...result.checks, ...result.handed_on].map((c) => [c.capability, c.label]));
  if (!result.open_points.length) return <p style={{ margin: 0 }}>The project knows of no open point.</p>;
  return (
    <ol className="stack point-list" style={{ gap: 6, margin: 0, paddingLeft: 20 }} aria-label="Open points">
      {result.open_points.map((p) => (
        <li key={`${p.about}-${p.text}`}>
          {p.text}
          {/[.!?]$/.test(p.text) ? "" : "."}{" "}
          {p.capability ? (
            <StepLink capability={p.capability}>{`Go to: ${labels.get(p.capability) ?? capabilityLabel(p.capability)}`}</StepLink>
          ) : null}
        </li>
      ))}
    </ol>
  );
}

function Requirements({ result }: { result: RobotEvidence }) {
  const checks = new Map(result.checks.map((c) => [c.id, c]));
  if (!result.requirements.length) return null;
  return (
    <div className="stack">
      <table className="table" aria-label="Requirements">
        <thead>
          <tr>
            <th scope="col">Requirement</th>
            <th scope="col">State</th>
            <th scope="col">What its checks say</th>
          </tr>
        </thead>
        <tbody>
          {result.requirements.map((r) => {
            const says = OF_REQUIREMENT[r.state];
            return (
              <tr key={r.id}>
                <th scope="row">
                  <span style={{ color: "var(--ink)", fontSize: 14, fontWeight: 400 }}>{r.text}</span>
                </th>
                <td>
                  <StatusBadge tone={says.tone}>{says.label}</StatusBadge>
                </td>
                <td>
                  {r.shown_by.length === 0 ? <span className="muted">no check named</span> : null}
                  {r.shown_by.map((id) => {
                    const c = checks.get(id);
                    return c ? (
                      <div key={id}>
                        {c.label}: {c.answer ?? OF_CHECK[c.state].label}
                      </div>
                    ) : null;
                  })}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <span className="muted">
        You say which check answers a requirement. Compare its answer with the requirement: FormaMech does not know whether it is
        enough.
      </span>
    </div>
  );
}

function CheckRow({ check }: { check: EvidenceCheck }) {
  const says = OF_CHECK[check.state];
  const against = check.earlier_runs.filter((e) => e.state === "AGAINST").reduce((n, e) => n + e.times, 0);
  return (
    <tr>
      <th scope="row">
        <StepLink capability={check.capability}>{check.label}</StepLink>
      </th>
      <td>
        <StatusBadge tone={says.tone}>{says.label}</StatusBadge>
      </td>
      <td>
        {check.answer ?? check.asks}
        {against > 0 ? <div className="muted">Earlier runs that did not hold: {against}</div> : null}
      </td>
      <td>{check.basis ?? "its result is not in the project"}</td>
    </tr>
  );
}

function Checks({ result }: { result: RobotEvidence }) {
  const rows = [...result.checks, ...result.handed_on];
  const made = rows.filter((c) => c.state !== "NOT_MADE");
  const missing = result.checks.filter((c) => c.state === "NOT_MADE");
  return (
    <div className="stack">
      {made.length ? (
        <table className="table" aria-label="Checks in the package">
          <thead>
            <tr>
              <th scope="col">Check</th>
              <th scope="col">State</th>
              <th scope="col">Answer</th>
              <th scope="col">Basis</th>
            </tr>
          </thead>
          <tbody>
            {made.map((c) => (
              <CheckRow key={c.id} check={c} />
            ))}
          </tbody>
        </table>
      ) : null}
      {missing.length ? <span className="muted">Not checked: {missing.map((c) => c.label).join(", ")}.</span> : null}
    </div>
  );
}

/** export.robot_evidence_package: what is open, what the requirements rest on, and the files to hand over. */
export function RobotEvidenceView({ result }: { result: RobotEvidence }) {
  const [error, setError] = useState<string | null>(null);
  const open = result.open_points.length;
  const download = (path: string) => {
    setError(null);
    api.downloadArtifact(path).catch((e: unknown) => setError(e instanceof ApiError ? e.message : String(e)));
  };
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Evidence for {result.robot.name}</h3>
          <StatusBadge tone={open ? "fallback" : "unverified"}>
            {open === 0 ? "no open point" : `${open} open ${open === 1 ? "point" : "points"}`}
          </StatusBadge>
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <p style={{ margin: 0 }}>{result.reading}</p>
        <div className="row">
          <Button variant="secondary" onClick={() => download(result.package_file)}>
            Download the package (ZIP)
          </Button>
          <Button variant="tertiary" onClick={() => download(result.page_file)}>
            Only the page, to read or print
          </Button>
          <span className="muted">
            {result.files.length} files that the checks read are in it
            {result.left_out.length ? `, ${result.left_out.length} are named but not in it` : ""}.
          </span>
        </div>
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        <h4 style={{ margin: 0 }}>Open points, the worst first</h4>
        <OpenPoints result={result} />
        <h4 style={{ margin: 0 }}>Requirements</h4>
        {result.requirements.length ? <Requirements result={result} /> : <span className="muted">None were given.</span>}
        <h4 style={{ margin: 0 }}>Checks</h4>
        <Checks result={result} />
        <EpistemicBanner>
          {result.scope} Claim: {result.claim_level}.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
