import { useState } from "react";
import { MakeVersions, optionalNumber } from "./MakeVersions";

const REDUCTIONS = [10, 20, 30, 40, 50, 60];

/** Pockets in the person's own part: the walls that carry the least are cut through in the CAD file. */
export function LightenPart() {
  const [reductions, setReductions] = useState<number[]>([10, 20, 30, 40]);
  const [wall, setWall] = useState("");
  const [cutter, setCutter] = useState("");
  const minWall = optionalNumber(wall);
  const radius = optionalNumber(cutter);
  const usable = reductions.length > 0 && minWall !== null && radius !== null;

  return (
    <MakeVersions
      capability="design.lighten_part_3d"
      needsBrief="Pockets are cut where that load needs the least material."
      intro={(brief) => (
        <>
          Cuts pockets through the flat walls of your part where your loads need the least material, and writes each
          version as a STEP file. Held and loaded faces, holes and the rim of every wall stay as they are. Each version then
          gets the same exact check as on Certify, so you see how light the part can get and still meet its safety factor
          of {brief.safety_factor_target ?? "the brief"}.
        </>
      )}
      args={() =>
        usable
          ? {
              reductions_pct: reductions,
              ...(minWall ? { min_wall_mm: minWall } : {}),
              ...(radius ? { cutter_radius_mm: radius } : {}),
            }
          : null
      }
      versions={reductions.length}
      runLabel="Lighten the part"
      first="the heaviest"
      moreOptions="faces to keep, directions, mesh size, held-out loads, dry run"
    >
      {() => (
        <>
          <fieldset className="stack" style={{ border: 0, padding: 0, margin: 0 }}>
            <legend className="eyebrow">How much lighter</legend>
            <div className="row">
              {REDUCTIONS.map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`chip ${reductions.includes(r) ? "chip-active" : ""}`}
                  aria-pressed={reductions.includes(r)}
                  onClick={() =>
                    setReductions((old) => (old.includes(r) ? old.filter((o) => o !== r) : [...old, r].sort((a, b) => a - b)))
                  }
                >
                  {r} %
                </button>
              ))}
            </div>
          </fieldset>
          <div className="row">
            <label className="row muted" style={{ gap: 8 }}>
              Thinnest wall that stays (mm)
              <input type="number" min={0.2} step="any" value={wall} placeholder="by its size" onChange={(e) => setWall(e.target.value)} style={{ width: 130 }} />
            </label>
            <label className="row muted" style={{ gap: 8 }}>
              Cutter radius (mm)
              <input type="number" min={0.1} step="any" value={cutter} placeholder="to fit" onChange={(e) => setCutter(e.target.value)} style={{ width: 130 }} />
            </label>
          </div>
        </>
      )}
    </MakeVersions>
  );
}
