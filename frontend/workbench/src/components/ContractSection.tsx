import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, CostChip, EmptyState, EpistemicBanner, ReceiptChip, Spinner, StatusBadge, WindowBar } from "../kit";
import {
  CONTRACT_LABEL,
  STATUS_LABEL,
  contractTone,
  formatValue,
  requirementTone,
  windowDomain,
  type ContractCloseResult,
  type ContractEvaluateResult,
  type ContractRequirementResult,
} from "../lib/contract";
import { designLinks } from "../lib/designLinks";
import { refreshProjectViews, useProject } from "../lib/queries";

const SCENARIO_LABEL: Record<string, string> = {
  nominal: "your load",
  overload: "load turned up",
  direction_shift: "load direction turned",
  mesh: "checked mesh",
};

function evidenceText(r: ContractRequirementResult): string {
  const unit = r.unit ? ` ${r.unit}` : "";
  if (r.interval) return `${formatValue(r.interval[0])} to ${formatValue(r.interval[1])}${unit}`;
  if (r.scenarios.length > 1) {
    const vs = r.scenarios.map((s) => s.value);
    return `${formatValue(Math.min(...vs))} to ${formatValue(Math.max(...vs))}${unit}`;
  }
  if (r.value !== null) return `${formatValue(r.value)}${unit}`;
  return "no value";
}

function RequirementRow({ r, workspace }: { r: ContractRequirementResult; workspace: string }) {
  const hasValue = r.interval !== null || r.value !== null;
  return (
    <li className="stack" style={{ gap: 6, paddingBottom: 12, borderBottom: "1px solid var(--hairline)" }}>
      <div className="row spread">
        <span>
          <strong>{r.label}</strong> <span className="mono">{r.window}</span>
          <span className="muted"> · {r.evidence_label}</span>
        </span>
        <StatusBadge tone={requirementTone(r)}>{STATUS_LABEL[r.status]}</StatusBadge>
      </div>
      {hasValue ? (
        <WindowBar
          label={r.label}
          domain={windowDomain(r)}
          min={r.min}
          max={r.max}
          interval={r.interval}
          points={r.interval ? [] : r.scenarios.length > 0 ? r.scenarios.map((s) => s.value) : r.value !== null ? [r.value] : []}
          display={evidenceText(r)}
        />
      ) : null}
      <span className="muted">
        {r.reason}
        {r.scenarios.length > 1
          ? ` (${r.scenarios.map((s) => `${SCENARIO_LABEL[s.name] ?? s.name} ${formatValue(s.value)}`).join(", ")})`
          : ""}
      </span>
      {r.status !== "MET" && r.next_step ? (
        <span>
          <span className="eyebrow">Next</span> {r.next_step}
          {designLinks(r.next_capabilities, workspace).map((l) => (
            <span key={l.to}>
              {" "}
              <Link to={l.to}>{l.label}</Link>
            </span>
          ))}
        </span>
      ) : null}
    </li>
  );
}

/**
 * Certify: is every requirement of the contract proven by the receipts in the project? Shows each window against the
 * evidence of the last check, what is still missing, and closes the task only when everything is proven.
 */
export function ContractSection() {
  const project = useProject().data;
  const qc = useQueryClient();
  const [workspace, setWorkspace] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [closed, setClosed] = useState<ContractCloseResult | null>(null);
  const contracts = project?.contracts ?? [];
  const chosen = contracts.find((c) => c.workspace === workspace) ?? contracts[0];
  const check = project?.part_checks?.find((c) => c.workspace === chosen?.workspace);
  const brief = project?.briefs?.find((b) => b.workspace === chosen?.workspace);

  const evaluation = useQuery({
    // Re-judged whenever the contract, the brief or the check changes; otherwise read once.
    queryKey: ["contract-evaluation", chosen?.workspace, chosen?.mtime, check?.mtime ?? 0, brief?.mtime ?? 0],
    queryFn: async () => {
      const env = await api.invoke("certify.evaluate_contract_3d", { workspace_dir: chosen?.workspace }, false);
      if (!env.ok || !env.result) throw new Error([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
      return env.result as unknown as ContractEvaluateResult;
    },
    enabled: Boolean(chosen),
    staleTime: Infinity,
    retry: false,
  });

  if (!project) return <Spinner />;
  if (!chosen) {
    return (
      <section className="stack" id="contract">
        <h2 style={{ margin: 0 }}>Requirements</h2>
        <EmptyState
          title="No requirement contract yet"
          detail="State what the part must achieve (stiffness, displacement, stress, safety factor or mass) and the evidence each needs. Then the task can only be closed once every window is proven."
          action={<Link to="/p/geometry">State the requirements</Link>}
        />
      </section>
    );
  }

  const close = async () => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke("certify.close_contract_3d", { workspace_dir: chosen.workspace }, false);
      if (!env.ok || !env.result) {
        setError([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
        return;
      }
      setClosed(env.result as unknown as ContractCloseResult);
      refreshProjectViews(qc);
      void qc.invalidateQueries({ queryKey: ["contract-evaluation"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  const data = evaluation.data;
  const ev = data?.evaluation;
  const closure = data?.closure;
  const isClosed = Boolean(closure?.current);
  return (
    <section className="stack" id="contract" aria-labelledby="contract-title">
      <div className="row spread">
        <h2 id="contract-title" style={{ margin: 0 }}>
          Requirements
        </h2>
        <span className="row">
          {contracts.length > 1 ? (
            <select aria-label="Part" style={{ width: "auto" }} value={chosen.workspace} onChange={(e) => setWorkspace(e.target.value)}>
              {contracts.map((c) => (
                <option key={c.workspace} value={c.workspace}>
                  {c.workspace}
                </option>
              ))}
            </select>
          ) : null}
          {ev ? <StatusBadge tone={contractTone(ev.status)}>{CONTRACT_LABEL[ev.status]}</StatusBadge> : null}
          {isClosed ? <StatusBadge tone="ok">closed</StatusBadge> : null}
        </span>
      </div>
      <Card>
        <div className="stack">
          <p className="muted" style={{ margin: 0 }}>
            Every window of the contract, judged against the last check of this part
            {data?.contract.revision && data.contract.revision > 1 ? ` (contract revision ${data.contract.revision}: ${data.contract.change_reason})` : ""}.
            {" "}
            <Link to="/p/geometry">Change the requirements</Link>
          </p>
          {evaluation.isLoading ? <Spinner label="Judging" /> : null}
          {evaluation.error ? (
            <div className="banner banner-danger" role="alert">
              {String((evaluation.error as Error).message)}
            </div>
          ) : null}
          {ev?.blocking_reason ? (
            <div className="banner banner-danger" role="alert">
              {ev.blocking_reason}
            </div>
          ) : null}
          {ev ? (
            <ul className="stack" style={{ listStyle: "none", margin: 0, padding: 0, gap: 12 }} aria-label="Requirements and their evidence">
              {ev.requirements.map((r) => (
                <RequirementRow key={r.id} r={r} workspace={chosen.workspace} />
              ))}
            </ul>
          ) : null}
          {error ? (
            <div className="banner banner-danger" role="alert">
              {error}
            </div>
          ) : null}
          {closed ? (
            <div className="banner" role="status">
              <span>Closed. The record names the contract, the check receipt and every window.</span>
              <ReceiptChip sha={closed.closure.closure_sha256} />
            </div>
          ) : null}
          <div className="row">
            <Button variant="secondary" disabled={busy || ev?.status !== "SATISFIED" || isClosed} onClick={() => void close()}>
              Close the task
            </Button>
            <CostChip cost="ZERO_SOLVE" />
            {busy ? <Spinner label="Closing" /> : null}
            <span className="muted">
              {isClosed
                ? "Closed for this contract and this check."
                : ev?.status === "SATISFIED"
                  ? "Every window is proven; closing writes a hashed record."
                  : `Closes once every window is proven (${ev ? `${ev.counts.MET} of ${ev.requirements.length}` : "…"} now).`}
            </span>
            {ev?.evidence.part_check_receipt_sha256 ? <ReceiptChip sha={ev.evidence.part_check_receipt_sha256} /> : null}
          </div>
          {ev ? <EpistemicBanner>{ev.claim.scope}</EpistemicBanner> : null}
        </div>
      </Card>
    </section>
  );
}
