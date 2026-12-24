import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, CostChip, EmptyState, EpistemicBanner, ReceiptChip, Spinner, StatusBadge, WindowBar } from "../kit";
import {
  CONTRACT_LABEL,
  LOAD_CYCLES,
  STATUS_LABEL,
  contractTone,
  formatValue,
  requirementTone,
  valueText,
  windowDomain,
  type ContractCloseResult,
  type ContractEvaluateResult,
  type ContractRequirementResult,
} from "../lib/contract";
import { workspaceOfResult } from "../lib/brief";
import { designLinks } from "../lib/designLinks";
import { capabilityHref, capabilityLabel } from "../lib/labels";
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
  if (r.unit === LOAD_CYCLES) {
    // The fewest count, and a scenario without a limit has the most.
    const vs = r.scenarios.map((s) => s.value ?? Number.POSITIVE_INFINITY);
    const least = Math.min(...vs);
    return `${vs.length > 1 && Number.isFinite(least) ? "at least " : ""}${valueText(Number.isFinite(least) ? least : null, r.unit)}`;
  }
  if (r.scenarios.length > 1) {
    const vs = r.scenarios.flatMap((s) => (s.value === null ? [] : [s.value]));
    return `${formatValue(Math.min(...vs))} to ${formatValue(Math.max(...vs))}${unit}`;
  }
  if (r.value !== null) return `${formatValue(r.value)}${unit}`;
  return "no value";
}

function RequirementRow({ r, workspace }: { r: ContractRequirementResult; workspace: string }) {
  const isCycles = r.unit === LOAD_CYCLES;
  const hasValue = !isCycles && (r.interval !== null || r.value !== null);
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
          points={r.interval ? [] : r.scenarios.length > 0 ? r.scenarios.flatMap((s) => (s.value === null ? [] : [s.value])) : r.value !== null ? [r.value] : []}
          display={evidenceText(r)}
        />
      ) : null}
      {/* Lives differ by powers of ten, which a straight bar cannot show. */}
      {isCycles && r.scenarios.length > 0 ? <span className="mono">{evidenceText(r)}</span> : null}
      <span className="muted">
        {r.reason}
        {r.scenarios.length > 1
          ? ` (${r.scenarios.map((s) => `${SCENARIO_LABEL[s.name] ?? s.name} ${valueText(s.value, isCycles ? r.unit : "")}`).join(", ")})`
          : ""}
      </span>
      {r.status !== "MET" && r.next_step ? (
        <span>
          <span className="eyebrow">Next</span> {r.next_step}
          {[...designLinks(r.next_capabilities, workspace), ...solveLinks(r.next_capabilities)].map((l) => (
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

/** Solves of their own that a window waits for, on the page that runs them. */
const solveLinks = (capabilities: readonly string[]) =>
  capabilities.filter((c) => c.startsWith("multiphysics.")).map((c) => ({ to: capabilityHref(c), label: capabilityLabel(c) }));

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

  // The life and the breaking load are solved on Analysis, and leave their fields here.
  const solved = Math.max(0, ...(project?.results ?? []).filter((r) => workspaceOfResult(r.path) === chosen?.workspace).map((r) => r.mtime));

  const evaluation = useQuery({
    // Re-judged whenever the contract, the brief, the check or a result changes; otherwise read once.
    queryKey: ["contract-evaluation", chosen?.workspace, chosen?.mtime, check?.mtime ?? 0, brief?.mtime ?? 0, solved],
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
          detail="State what the part must achieve (stiffness, displacement, stress, safety factor, mass, life or breaking load) and the evidence each needs. Then the task can only be closed once every window is proven."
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
            Every window of the contract, judged against the last results for this part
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
