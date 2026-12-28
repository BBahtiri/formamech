import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, StatusBadge } from "../kit";
import { traceHref } from "../lib/lineage";
import { useHashScroll } from "../lib/scroll";
import { FilePathInput } from "./ProjectFileWidget";
import { ResultView } from "../pages/ResultView";

const ROLES = [
  ["LEAD_STRESS_ENGINEER", "Lead stress engineer"],
  ["VALIDITY_OWNER", "Validity owner"],
  ["CHIEF_ENGINEER", "Chief engineer"],
] as const;

/** What an approval must include; exported so it can be tested. */
export function signoffArguments(f: {
  path: string;
  sha: string;
  reviewer: string;
  role: string;
  approved: boolean | null;
  note: string;
  handNote: string;
  handValue: string;
  modelValue: string;
  unit: string;
}): { args: Record<string, unknown> | null; problem: string | null } {
  if (!f.path || !f.sha) return { args: null, problem: "Choose the file you are approving." };
  if (!f.reviewer.trim()) return { args: null, problem: "Enter who is signing." };
  if (f.approved === null) return { args: null, problem: "Choose approve or reject." };
  if (!f.note.trim()) return { args: null, problem: "Write a short decision note." };
  const args: Record<string, unknown> = {
    artifact_id: f.path,
    artifact_sha256: f.sha,
    reviewer_id: f.reviewer.trim(),
    reviewer_role: f.role,
    approved: f.approved,
    decision_note: f.note.trim(),
  };
  if (f.approved) {
    const hand = Number(f.handValue);
    const model = Number(f.modelValue);
    if (!f.handNote.trim() || f.handValue === "" || f.modelValue === "" || !Number.isFinite(hand) || !Number.isFinite(model)) {
      return {
        args: null,
        problem: "An approval needs your independent hand calculation: a short note, your value and the model's value.",
      };
    }
    args["hand_calc_note"] = f.handNote.trim();
    args["hand_calc_value"] = hand;
    args["model_predicted_value"] = model;
    if (f.unit.trim()) args["unit"] = f.unit.trim();
  }
  return { args, problem: null };
}

/** Human-in-the-loop release sign-off. The ledger records who approved exactly which bytes. */
export function SignoffForm() {
  const qc = useQueryClient();
  // A link from a report names the file to sign.
  const [params] = useSearchParams();
  const asked = params.get("sign") ?? "";
  const [path, setPath] = useState(asked);
  useEffect(() => {
    if (asked) setPath(asked);
  }, [asked]);
  useHashScroll("signoff", true);
  const [sha, setSha] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [role, setRole] = useState<string>(ROLES[0][0]);
  // No default decision: approving a release must be a deliberate choice, never a pre-ticked one.
  const [approved, setApproved] = useState<boolean | null>(null);
  const [note, setNote] = useState("");
  const [handNote, setHandNote] = useState("");
  const [handValue, setHandValue] = useState("");
  const [modelValue, setModelValue] = useState("");
  const [unit, setUnit] = useState("");
  const [env, setEnv] = useState<Envelope | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // The hash names exactly what is being approved, so it is computed, never typed.
  useEffect(() => {
    setSha("");
    if (!path) return;
    let live = true;
    api.sha256(path).then(
      (r) => live && setSha(r.sha256),
      () => live && setSha(""),
    );
    return () => {
      live = false;
    };
  }, [path]);

  const submit = async () => {
    const { args, problem } = signoffArguments({ path, sha, reviewer, role, approved, note, handNote, handValue, modelValue, unit });
    if (!args) {
      setError(problem);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setEnv(await api.invoke("governance.record_hitl_signoff", args, false));
      for (const k of ["ledger", "ledger-verify", "project", "session"]) void qc.invalidateQueries({ queryKey: [k] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <div className="stack">
        <p className="muted">
          A release needs a named engineer. The sign-off is bound to the file&apos;s SHA-256, so changing the file
          afterwards invalidates it.
        </p>
        <label className="stack" style={{ gap: 4 }}>
          <span className="muted">File you are approving</span>
          <FilePathInput id="signoff-file" name="artifact_path" value={path} onChange={(v) => setPath(v ?? "")} />
          <span className="muted mono" style={{ fontSize: 12 }}>
            {sha ? `sha256 ${sha}` : path ? "Could not hash that path." : ""}
          </span>
        </label>
        {sha ? <Link to={traceHref(sha)}>See what this version was made from</Link> : null}
        {!sha ? (
          <p className="muted">Choose the file first. The rest of the form opens once its hash is known.</p>
        ) : (
          <>
            <div className="grid grid-3">
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Your name or id</span>
                <input aria-label="Reviewer" value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
              </label>
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Role</span>
                <select aria-label="Role" value={role} onChange={(e) => setRole(e.target.value)}>
                  {ROLES.map(([v, l]) => (
                    <option key={v} value={v}>
                      {l}
                    </option>
                  ))}
                </select>
              </label>
              <div className="stack" style={{ gap: 4 }}>
                <span className="muted" id="decision-label">Decision</span>
                <div className="row" role="radiogroup" aria-labelledby="decision-label">
                  <label className="row" style={{ gap: 6 }}>
                    <input type="radio" name="decision" checked={approved === true} onChange={() => setApproved(true)} style={{ width: "auto", minHeight: 0 }} />
                    Approve
                  </label>
                  <label className="row" style={{ gap: 6 }}>
                    <input type="radio" name="decision" checked={approved === false} onChange={() => setApproved(false)} style={{ width: "auto", minHeight: 0 }} />
                    Reject
                  </label>
                </div>
              </div>
            </div>
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Decision note</span>
              <textarea aria-label="Decision note" rows={2} value={note} onChange={(e) => setNote(e.target.value)} />
            </label>
            {approved ? (
              <div className="stack" style={{ gap: 8 }}>
                <span className="eyebrow">Independent hand calculation (required to approve)</span>
                <div className="grid grid-4">
                  <label className="stack" style={{ gap: 4 }}>
                    <span className="muted">What you checked</span>
                    <input aria-label="Hand calculation note" value={handNote} onChange={(e) => setHandNote(e.target.value)} />
                  </label>
                  <label className="stack" style={{ gap: 4 }}>
                    <span className="muted">Your value</span>
                    <input aria-label="Hand calculation value" type="number" step="any" value={handValue} onChange={(e) => setHandValue(e.target.value)} />
                  </label>
                  <label className="stack" style={{ gap: 4 }}>
                    <span className="muted">Model&apos;s value</span>
                    <input aria-label="Model value" type="number" step="any" value={modelValue} onChange={(e) => setModelValue(e.target.value)} />
                  </label>
                  <label className="stack" style={{ gap: 4 }}>
                    <span className="muted">Unit</span>
                    <input aria-label="Unit" value={unit} onChange={(e) => setUnit(e.target.value)} />
                  </label>
                </div>
              </div>
            ) : null}
            <div className="row">
              <Button variant="primary" disabled={busy || approved === null} onClick={() => void submit()}>
                {approved === false ? "Record rejection" : "Record approval"}
              </Button>
              {env ? <StatusBadge tone={env.ok ? "ok" : "refused"}>{env.ok ? "recorded" : "refused"}</StatusBadge> : null}
            </div>
          </>
        )}
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {env ? <ResultView env={env} /> : null}
      </div>
    </Card>
  );
}
