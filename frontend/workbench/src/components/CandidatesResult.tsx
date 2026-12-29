import { useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { CandidateRow, CandidateVerdict, RankingDoc } from "../api/types";
import { Button, Card, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
import { CANDIDATE_VERDICT_LABEL, analyticPercent, isChecked, parameterText, peakText, yieldText } from "../lib/candidates";
import { cyclesText, untilCrackText } from "../lib/loadCycles";
import { refreshProjectViews } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { MovedFaces } from "./MovedFaces";
import { PocketPictures } from "./PocketPictures";
import { downloadJson } from "./ReceiptVerify";

const num = (v: number | null): string => (v === null ? "-" : formatNumber(v));

function verdictTone(c: CandidateRow): Tone {
  switch (c.verdict as CandidateVerdict) {
    case "PASS":
      return c.verification_tier === "HYPERCIRCLE_CERTIFIED" ? "certified" : "ok";
    case "NEAR_MISS":
      return "fallback";
    case "UNPROVEN":
      return "unverified";
    case "FAIL":
    case "REFUSED":
      return "refused";
    default:
      return "unverified";
  }
}

function originText(c: CandidateRow): string {
  if (c.source === "current") return "your part";
  const pockets = c.parameters.pockets;
  if (pockets !== undefined) return `your part with ${pockets} pocket${pockets === 1 ? "" : "s"}`;
  const moved = c.parameters.moved_faces;
  if (moved !== undefined) return `your part with ${moved} face${moved === 1 ? "" : "s"} moved`;
  const drawn = parameterText(c);
  return `${c.source === "step" ? "STEP file" : "variant"}${drawn ? ` · ${drawn}` : ""}`;
}

interface Adopted {
  workspace: string;
  note: string;
}

/**
 * The candidates of one ranking, best first: the verdict and the numbers behind it, with the reason a part was
 * not checked when it was not. A candidate can be taken into its own workspace with the brief applied.
 */
export function CandidatesResult({ doc }: { doc: RankingDoc }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState<string>("");
  const [busy, setBusy] = useState<string>("");
  const [adopted, setAdopted] = useState<Record<string, Adopted>>({});
  const [error, setError] = useState<string | null>(null);
  const s = doc.summary;
  const checked = doc.candidates.filter(isChecked).length;
  const best = doc.candidates.find((c) => c.candidate_id === s.best_candidate_id);
  const planned = doc.requirement.load_cycles?.planned_cycles;
  const columns = planned === undefined ? 8 : 9;

  const adopt = async (c: CandidateRow) => {
    setBusy(c.candidate_id);
    setError(null);
    try {
      const env = await api.invoke(
        "design.adopt_candidate_3d",
        { candidate_id: c.candidate_id, ...(doc.ranking_path ? { ranking_path: doc.ranking_path } : {}) },
        false,
      );
      if (!env.ok || !env.result) {
        setError(env.error_message ?? "The candidate could not be taken over.");
      } else {
        const { workspace_dir, warnings = [] } = env.result as { workspace_dir: string; warnings?: string[] };
        const ws = String(workspace_dir);
        setAdopted((a) => ({
          ...a,
          [c.candidate_id]: { workspace: ws, note: [`Imported as ${ws} with your brief applied.`, ...warnings].join(" ") },
        }));
        refreshProjectViews(qc);
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy("");
    }
  };

  return (
    <Card featured>
      <div className="stack">
        <div className="grid grid-4">
          <Stat label="Passing the brief" value={`${s.certified_parts} of ${checked}`} hint={`${s.n_candidates} candidates`} />
          <Stat label="Exact solves" value={s.fem_solves} hint={s.held_out_run ? "with the held-out loads" : "nominal load only"} />
          <Stat
            label="Solves per passing part"
            value={s.solves_per_certified_part === null ? "none" : formatNumber(s.solves_per_certified_part)}
            hint={yieldText(s.certified_parts, s.fem_solves)}
          />
          <Stat label="Best" value={best ? best.label : "none"} hint={best ? `rank 1 of ${checked}` : "nothing passed"} />
        </div>

        {doc.warnings.map((w) => (
          <div key={w} className="banner" role="note">
            {w}
          </div>
        ))}
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}

        {doc.lighten ? <PocketPictures doc={doc.lighten} candidates={doc.candidates} /> : null}
        {doc.reshape ? <MovedFaces doc={doc.reshape} candidates={doc.candidates} /> : null}

        <div style={{ overflowX: "auto" }}>
          <table className="table" aria-label="Candidates ranked against the brief">
            <thead>
              <tr>
                <th>#</th>
                <th>Part</th>
                <th>Result</th>
                <th title="Nominal load. The target is the safety factor of the brief.">Safety factor</th>
                <th title="The lower of the two held-out solves: the load turned up, the load direction turned.">Held-out</th>
                {planned !== undefined ? (
                  <th title={`Until a crack starts under your load. The brief asks for ${cyclesText(planned, 4)}.`}>Load cycles</th>
                ) : null}
                <th>Mass (g)</th>
                <th title="Safety factor per cubic centimetre of material">SF per cm³</th>
                <th title="Faces, and the share that are planes, cylinders or cones">Faces</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {doc.candidates.map((c) => {
                const isOpen = open === c.candidate_id;
                const done = adopted[c.candidate_id];
                return (
                  <Fragment key={c.candidate_id}>
                    <tr>
                      <td>{c.rank ?? "-"}</td>
                      <td>
                        <div className="stack" style={{ gap: 0 }}>
                          <span>{c.label}</span>
                          <span className="muted" style={{ fontSize: "0.85em" }}>
                            {originText(c)}
                          </span>
                        </div>
                      </td>
                      <td>
                        <StatusBadge tone={verdictTone(c)}>{CANDIDATE_VERDICT_LABEL[c.verdict]}</StatusBadge>
                      </td>
                      <td>
                        <div className="stack" style={{ gap: 0 }}>
                          <span className="mono">{num(c.safety_factor)}</span>
                          {isChecked(c) ? (
                            <span className="muted" style={{ fontSize: "0.85em" }}>
                              {peakText(c.peak_status)}
                            </span>
                          ) : null}
                        </div>
                      </td>
                      <td className="mono">{num(c.held_out_min_sf)}</td>
                      {planned !== undefined ? <td className="mono">{untilCrackText(c) ?? "-"}</td> : null}
                      <td className="mono">{num(c.mass_g)}</td>
                      <td className="mono">{num(c.sf_per_cm3)}</td>
                      <td className="mono" title={Object.entries(c.face_kind_counts).map(([k, n]) => `${n} ${k}`).join(", ")}>
                        {c.n_faces} · {analyticPercent(c.analytic_face_ratio)}
                      </td>
                      <td>
                        <div className="row" style={{ gap: 6 }}>
                          <Button variant="tertiary" aria-expanded={isOpen} onClick={() => setOpen(isOpen ? "" : c.candidate_id)}>
                            {isOpen ? "Hide" : "Why"}
                          </Button>
                          {c.source !== "current" && c.verdict !== "UNMATCHED" && c.verdict !== "SKIPPED" ? (
                            <Button variant="tertiary" disabled={busy === c.candidate_id || done !== undefined} onClick={() => void adopt(c)}>
                              Use this part
                            </Button>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                    {done ? (
                      <tr>
                        <td />
                        <td colSpan={columns}>
                          <span role="status">
                            {done.note} <Link to="/p/certify">Check it on Certify</Link>
                          </span>
                        </td>
                      </tr>
                    ) : null}
                    {isOpen ? (
                      <tr>
                        <td />
                        <td colSpan={columns}>
                          <div className="stack" style={{ gap: 4 }}>
                            <ul className="stack" style={{ gap: 2, margin: 0, paddingLeft: 18 }} aria-label={`Why ${c.label}`}>
                              {c.reasons.map((r) => (
                                <li key={r}>{r}</li>
                              ))}
                            </ul>
                            {c.hotspot_face ? (
                              <span className="muted">
                                Stress peaks on <span className="mono">{c.hotspot_face}</span>
                                {c.hotspot_on_support && (c.peak_status ?? "NOT_CHECKED") === "NOT_CHECKED"
                                  ? ", a clamped or loaded face, so the number depends on the mesh"
                                  : ""}.
                              </span>
                            ) : null}
                            {isChecked(c) ? (
                              <span className="muted mono">
                                clamped {c.clamped_faces.join(", ")} · loaded {c.loaded_faces.join(", ")} · {c.fem_solves} exact solve
                                {c.fem_solves === 1 ? "" : "s"}
                              </span>
                            ) : null}
                            {c.receipt_sha256 ? <ReceiptChip sha={c.receipt_sha256} /> : null}
                          </div>
                        </td>
                      </tr>
                    ) : null}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="row">
          <ReceiptChip sha={doc.receipt_sha256} />
          {doc.csv_path ? (
            <Button variant="tertiary" onClick={() => void api.downloadArtifact(doc.csv_path as string)}>
              Download CSV
            </Button>
          ) : null}
          <Button variant="tertiary" onClick={() => downloadJson(`candidate-ranking-${doc.receipt_sha256.slice(0, 12)}.json`, doc)}>
            Download ranking
          </Button>
        </div>
      </div>
    </Card>
  );
}
