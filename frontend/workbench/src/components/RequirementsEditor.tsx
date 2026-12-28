import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { Project } from "../api/types";
import { Button, Card, ReceiptChip, Spinner, StatusBadge } from "../kit";
import {
  EVIDENCE_LABEL,
  changedFrom,
  contractArguments,
  defaultEvidence,
  draftsFromContract,
  newDraftKey,
  qoisFromSchema,
  type ContractDoc,
  type Evidence,
  type QoiSpec,
  type RequirementDraft,
} from "../lib/contract";
import { inWorkspace } from "../lib/faceRoles";
import { refreshProjectViews, useCapability } from "../lib/queries";

/** The saved contract of a workspace, read only when the project scan says one exists. */
export function useContract(project: Project | undefined, workspace: string) {
  const row = project?.contracts?.find((c) => c.workspace === workspace);
  return {
    row,
    query: useQuery({
      queryKey: ["requirement-contract", workspace, row?.mtime ?? 0],
      queryFn: () => (row ? api.artifactJson<ContractDoc>(inWorkspace(workspace, "requirement_contract_3d.json")) : Promise.resolve(null)),
      enabled: Boolean(project) && workspace !== "",
      retry: false,
    }),
  };
}

function unitOf(q: QoiSpec | undefined): string {
  return q?.unit ? ` (${q.unit})` : "";
}

/**
 * What the part must achieve: windows on stiffness, displacement, stress, safety factor, mass, life or breaking load,
 * each with the evidence that has to prove it. Saved beside the brief; an agent can only close the task once the receipts prove every window.
 */
export function RequirementsEditor({
  project,
  workspace,
  briefSaved,
}: {
  project: Project;
  workspace: string;
  briefSaved: boolean;
}) {
  const qc = useQueryClient();
  const { data: cap } = useCapability("cad.set_requirement_contract_3d");
  const qois = useMemo(() => qoisFromSchema(cap?.input_schema), [cap]);
  const { row, query } = useContract(project, workspace);
  const saved = query.data ?? null;
  const [drafts, setDrafts] = useState<RequirementDraft[]>([]);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);

  useEffect(() => {
    if (query.isLoading) return;
    setDrafts(draftsFromContract(saved));
    setReason("");
  }, [saved?.contract_sha256, query.isLoading, workspace]);

  const byKey = useMemo(() => new Map(qois.map((q) => [q.key, q])), [qois]);
  const changed = changedFrom(drafts, saved, qois);
  const replacing = Boolean(saved) && changed;

  const update = (key: string, patch: Partial<RequirementDraft>) => {
    setDone(null);
    setDrafts((ds) =>
      ds.map((d) => {
        if (d.key !== key) return d;
        const next = { ...d, ...patch };
        const q = byKey.get(next.qoi);
        if (patch.qoi && q && !q.evidence.includes(next.evidence)) next.evidence = defaultEvidence(q);
        return next;
      }),
    );
  };
  const add = () => {
    const q = qois.find((x) => !drafts.some((d) => d.qoi === x.key)) ?? qois[0];
    if (!q) return;
    setDone(null);
    setDrafts((ds) => [...ds, { key: newDraftKey(), qoi: q.key, min: "", max: "", evidence: defaultEvidence(q), note: "" }]);
  };
  const remove = (key: string) => {
    setDone(null);
    setDrafts((ds) => ds.filter((d) => d.key !== key));
  };

  const save = async () => {
    const built = contractArguments(drafts, qois);
    if (!built.ok) {
      setError(built.error);
      return;
    }
    if (replacing && reason.trim() === "") {
      setError("Say why the requirements changed. The new contract is recorded with the one it replaces.");
      return;
    }
    setBusy(true);
    setError(null);
    setDone(null);
    try {
      const args: Record<string, unknown> = { workspace_dir: workspace, requirements: built.requirements };
      if (saved?.title) args.title = saved.title;
      if (saved?.statement) args.statement = saved.statement;
      if (replacing) {
        args.replace = true;
        args.change_reason = reason.trim();
      }
      const env = await api.invoke("cad.set_requirement_contract_3d", args, false);
      if (!env.ok) {
        setError([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
        return;
      }
      const r = env.result as { contract: ContractDoc } | null;
      setDone(`Saved ${built.requirements.length} requirement${built.requirements.length === 1 ? "" : "s"} (revision ${r?.contract.revision ?? 1}).`);
      refreshProjectViews(qc);
      void qc.invalidateQueries({ queryKey: ["requirement-contract"] });
      void qc.invalidateQueries({ queryKey: ["contract-evaluation"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <section className="stack" aria-labelledby="requirements-title">
        <div className="row spread">
          <h3 id="requirements-title" style={{ margin: 0 }}>
            What must the part achieve?
          </h3>
          <span className="row">
            {saved ? <StatusBadge tone="neutral">contract revision {saved.revision}</StatusBadge> : null}
            {row?.closed ? <StatusBadge tone="ok">closed</StatusBadge> : null}
            {saved ? <ReceiptChip sha={saved.contract_sha256} /> : null}
          </span>
        </div>
        <p className="muted" style={{ margin: 0 }}>
          State each requirement as a window and the evidence that must prove it. The task closes only when the check
          proves every window; an interval that crosses a limit counts as unproven, not as met.
        </p>
        {!briefSaved ? (
          <p className="muted" style={{ margin: 0 }}>
            Save the brief first: a contract is written for the loads and material it states.
          </p>
        ) : null}
        {query.isLoading || qois.length === 0 ? <Spinner /> : null}
        {drafts.length > 0 ? (
          <div style={{ overflowX: "auto" }}>
          <table className="table" aria-label="Requirements">
            <thead>
              <tr>
                <th>Quantity</th>
                <th>Minimum</th>
                <th>Maximum</th>
                <th>Proven by</th>
                <th>
                  <span className="sr-only">Remove</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {drafts.map((d) => {
                const q = byKey.get(d.qoi);
                return (
                  <tr key={d.key}>
                    <td>
                      <select aria-label="Quantity" style={{ width: "auto" }} value={d.qoi} onChange={(e) => update(d.key, { qoi: e.target.value })} title={q?.definition}>
                        {qois.map((x) => (
                          <option key={x.key} value={x.key}>
                            {x.label}
                            {unitOf(x)}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <input
                        aria-label={`Minimum ${q?.label.toLowerCase() ?? ""}${unitOf(q)}`}
                        inputMode="decimal"
                        className="mono"
                        style={{ minWidth: 96 }}
                        placeholder="none"
                        value={d.min}
                        onChange={(e) => update(d.key, { min: e.target.value })}
                      />
                    </td>
                    <td>
                      <input
                        aria-label={`Maximum ${q?.label.toLowerCase() ?? ""}${unitOf(q)}`}
                        inputMode="decimal"
                        className="mono"
                        style={{ minWidth: 96 }}
                        placeholder="none"
                        value={d.max}
                        onChange={(e) => update(d.key, { max: e.target.value })}
                      />
                    </td>
                    <td>
                      <select aria-label="Proven by" style={{ width: "auto" }} value={d.evidence} onChange={(e) => update(d.key, { evidence: e.target.value as Evidence })}>
                        {(q?.evidence ?? []).map((ev) => (
                          <option key={ev} value={ev}>
                            {EVIDENCE_LABEL[ev]}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <Button variant="tertiary" aria-label={`Remove ${q?.label ?? d.qoi}`} onClick={() => remove(d.key)}>
                        Remove
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          </div>
        ) : null}
        {replacing ? (
          <label className="stack" style={{ gap: 4 }}>
            <span>Why the requirements changed</span>
            <input value={reason} maxLength={500} onChange={(e) => setReason(e.target.value)} placeholder="for example: the customer accepted 150 N/mm" />
          </label>
        ) : null}
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {done ? (
          <div className="banner" role="status">
            <span>{done}</span>
            <Link to="/p/certify#contract">See what is proven</Link>
          </div>
        ) : null}
        <div className="row">
          <Button variant="tertiary" disabled={qois.length === 0 || drafts.length >= 24} onClick={add}>
            Add requirement
          </Button>
          <Button variant="secondary" disabled={busy || !briefSaved || drafts.length === 0 || !changed} onClick={() => void save()}>
            {replacing ? "Replace the contract" : "Save requirements"}
          </Button>
          {busy ? <Spinner label="Saving" /> : null}
          {saved?.change_reason ? <span className="muted">Last change: {saved.change_reason}</span> : null}
        </div>
      </section>
    </Card>
  );
}
