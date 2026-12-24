import { useState } from "react";
import type { CandidateRow, ReshapeDoc } from "../api/types";
import { usePartPreview } from "../lib/brief";
import { normalLabel, type FacePaint } from "../lib/faceRoles";
import { useProject } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { PartFaces } from "./PartFaces";

const wall = (mm: number): string => formatNumber(Math.round(mm * 10) / 10);
const factor = (sf: number): string => sf.toFixed(2);
const signed = (by: number): string => `${by < 0 ? "−" : "+"}${formatNumber(Math.abs(by))}`;

/** Which faces every version moves and how far, in a picture of the part and in a table. */
export function MovedFaces({ doc, candidates }: { doc: ReshapeDoc; candidates: CandidateRow[] }) {
  const project = useProject().data;
  const preview = usePartPreview(project, doc.workspace_dir).data;
  const [shown, setShown] = useState("");
  const name = (id: string) => candidates.find((c) => c.candidate_id === id)?.label ?? id;
  const version = doc.versions.find((v) => v.candidate_id === shown) ?? doc.versions[0];
  if (!version) return null;
  const moving = doc.faces.filter((f) => doc.versions.some((v) => v.moves.some((m) => m.face === f.face)));
  const still = [...doc.faces.filter((f) => !moving.includes(f)).map((f) => [f.face, "moving it does not pay"] as const), ...Object.entries(doc.left_out)];
  const paint: Record<string, FacePaint> = Object.fromEntries(
    version.moves.map((m) => [m.face, m.by_mm > 0 ? "outwards" : "inwards"]),
  );
  return (
    <section className="stack" aria-label="The faces that every version moves" style={{ gap: 8 }}>
      <span className="muted">
        The search finds a safety factor of about <span className="mono">{factor(doc.safety_factor_found_now)}</span> for
        your part as it is, where <span className="mono">{factor(doc.safety_factor_target)}</span> is asked for. It counts the
        load turned up and turned as well.
      </span>
      {preview && preview.geometry_id === doc.geometry_id ? (
        <>
          <div className="row" role="group" aria-label="Version in the picture">
            {doc.versions.map((v) => (
              <button
                key={v.candidate_id}
                type="button"
                className={`chip ${v === version ? "chip-active" : ""}`}
                aria-pressed={v === version}
                onClick={() => setShown(v.candidate_id)}
              >
                {name(v.candidate_id)}
              </button>
            ))}
          </div>
          <PartFaces
            mesh={preview}
            roles={paint}
            legend={[
              ["outwards", "moves outwards"],
              ["inwards", "moves inwards"],
              ["free", "stays"],
            ]}
          />
        </>
      ) : null}
      <div style={{ overflowX: "auto" }}>
        <table className="table" aria-label="How far each face moves">
          <thead>
            <tr>
              <th>Face</th>
              <th title="How thick the part is behind this face, where it is thinnest">Wall now (mm)</th>
              {doc.versions.map((v) => (
                <th key={v.candidate_id}>{name(v.candidate_id)} (mm)</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {moving.map((f) => (
              <tr key={f.face}>
                <td>
                  <span className="mono">{f.face}</span>{" "}
                  {normalLabel(f.normal) ? <span className="muted">faces {normalLabel(f.normal)}</span> : null}
                </td>
                <td className="mono">{wall(f.behind_mm)}</td>
                {doc.versions.map((v) => {
                  const by = v.moves.find((m) => m.face === f.face)?.by_mm;
                  return (
                    <td key={v.candidate_id} className="mono">
                      {by === undefined ? "stays" : signed(by)}
                    </td>
                  );
                })}
              </tr>
            ))}
            <tr>
              <td className="muted">Safety factor the search expects</td>
              <td className="mono">{factor(doc.safety_factor_found_now)}</td>
              {doc.versions.map((v) => (
                <td key={v.candidate_id} className="mono">
                  {factor(v.expected_safety_factor)}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <span className="muted" style={{ fontSize: 12 }}>
        Plus is outwards, minus is inwards. What a version really carries is in the table of candidates, from its own check.
      </span>
      {doc.notes.map((note) => (
        <span key={note} className="muted">
          {note}.
        </span>
      ))}
      {still.length > 0 ? (
        <details>
          <summary className="muted" style={{ cursor: "pointer" }}>
            {still.length} faces stay in every version
          </summary>
          <ul className="muted" style={{ margin: "8px 0 0" }}>
            {still.map(([face, why]) => (
              <li key={face}>
                <span className="mono">{face}</span>: {why}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </section>
  );
}
