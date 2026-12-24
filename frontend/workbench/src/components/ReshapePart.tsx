import { useState } from "react";
import type { BriefRow } from "../api/types";
import { Spinner } from "../kit";
import { useBrief, usePartPreview } from "../lib/brief";
import { describeFace, facesFromPreview, type FacePaint } from "../lib/faceRoles";
import { useProject } from "../lib/queries";
import { MakeVersions, optionalNumber } from "./MakeVersions";
import { PartFaces } from "./PartFaces";

/** Versions that the search makes, each aiming at a little more than the brief asks for. */
const VERSIONS = 3;

/** The part in 3D and a list, to say which of its flat faces have to stay where they are. */
function FacesThatStay({ brief, keep, onKeep }: { brief: BriefRow; keep: string[]; onKeep: (keep: string[]) => void }) {
  const project = useProject().data;
  const preview = usePartPreview(project, brief.workspace);
  const roles = useBrief(project, brief.workspace).data?.faces ?? [];
  if (preview.isLoading) return <Spinner />;
  if (!preview.data) return null;
  const paint: Record<string, FacePaint> = Object.fromEntries(roles.map((f) => [f.face_tag, f.role]));
  for (const tag of keep) paint[tag] = "kept";
  const free = facesFromPreview(preview.data).filter((f) => f.kind === "plane" && !roles.some((r) => r.face_tag === f.face_tag));
  const toggle = (tag: string) => onKeep(keep.includes(tag) ? keep.filter((t) => t !== tag) : [...keep, tag]);
  return (
    <div className="grid grid-2" style={{ alignItems: "start" }}>
      <PartFaces
        mesh={preview.data}
        roles={paint}
        onPick={(tag) => (tag && free.some((f) => f.face_tag === tag) ? toggle(tag) : undefined)}
        legend={[
          ["free", "may move"],
          ["kept", "stays, as you chose"],
          ["clamped", "clamped, stays"],
          ["loaded", "loaded, stays"],
        ]}
      />
      <fieldset className="stack" style={{ border: 0, padding: 0, margin: 0, gap: 6, maxHeight: 320, overflowY: "auto" }}>
        <legend className="muted">Tick what another part touches, or click it in the picture</legend>
        {free.map((f) => (
          <label key={f.face_tag} className="row" style={{ gap: 8 }}>
            <input type="checkbox" checked={keep.includes(f.face_tag)} onChange={() => toggle(f.face_tag)} />
            <span className="mono">{f.face_tag}</span>
            <span className="muted">{describeFace(f)}</span>
          </label>
        ))}
      </fieldset>
    </div>
  );
}

/** The flat faces of the person's own part move: outwards where it is too weak, inwards where it is too strong. */
export function ReshapePart() {
  const [kept, setKept] = useState<Record<string, string[]>>({});
  const [thin, setThin] = useState(true);
  const [outside, setOutside] = useState(false);
  const [most, setMost] = useState("");
  const [choosing, setChoosing] = useState(false);
  const furthest = optionalNumber(most);
  const nothingMoves = !thin && outside;

  return (
    <MakeVersions
      capability="design.reshape_part_3d"
      needsBrief="Faces then move to where that load needs them."
      intro={(brief) => (
        <>
          Moves the flat faces of your part: outwards where it is too weak, inwards where it is stronger than it has to be.
          Held and loaded faces, holes and rounds stay where they are. Each version is a STEP file and gets the same exact
          check as on Certify, so you see which one meets its safety factor of {brief.safety_factor_target ?? "the brief"} with
          the least material.
        </>
      )}
      args={(brief) => {
        const keep = kept[brief.workspace] ?? [];
        return furthest === null
          ? null
          : {
              ...(keep.length > 0 ? { keep_faces: keep } : {}),
              ...(thin ? {} : { may_thin: false }),
              ...(outside ? { keep_outside: true } : {}),
              ...(furthest ? { max_move_mm: furthest } : {}),
            };
      }}
      versions={VERSIONS}
      runLabel="Reshape the part"
      first="the lightest"
      moreOptions="safety factors to aim at, mesh size, held-out loads, dry run"
    >
      {(brief) => (
        <>
          <div className="row">
            <label className="row" style={{ gap: 8 }}>
              <input type="checkbox" checked={thin} onChange={(e) => setThin(e.target.checked)} />
              Walls may get thinner where there is strength to spare
            </label>
            <label className="row" style={{ gap: 8 }}>
              <input type="checkbox" checked={outside} onChange={(e) => setOutside(e.target.checked)} />
              Keep the outer dimensions
            </label>
            <label className="row muted" style={{ gap: 8 }}>
              Furthest a face may move (mm)
              <input type="number" min={0.1} step="any" value={most} placeholder="by its wall" onChange={(e) => setMost(e.target.value)} style={{ width: 130 }} />
            </label>
          </div>
          {nothingMoves ? (
            <span className="muted" role="note">
              Only steps and recesses inside the outer dimensions can move like this.
            </span>
          ) : null}
          <details onToggle={(e) => setChoosing(e.currentTarget.open)}>
            <summary style={{ cursor: "pointer" }}>
              Faces that stay where they are
              {(kept[brief.workspace] ?? []).length > 0 ? `: ${(kept[brief.workspace] ?? []).length} chosen` : ""}
            </summary>
            {choosing ? (
              <FacesThatStay
                key={brief.workspace}
                brief={brief}
                keep={kept[brief.workspace] ?? []}
                onKeep={(keep) => setKept((old) => ({ ...old, [brief.workspace]: keep }))}
              />
            ) : null}
          </details>
        </>
      )}
    </MakeVersions>
  );
}
