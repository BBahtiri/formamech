import type { Axis, CandidateRow, LightenDoc, PocketEdge } from "../api/types";
import { formatNumber } from "../lib/run";

type Point = [number, number];

/** The two axes of the plane across an axis, in the order of the coordinates. */
const ACROSS: Record<Axis, [Axis, Axis]> = { x: ["y", "z"], y: ["z", "x"], z: ["x", "y"] };

const at = (p: Point) => `${p[0]} ${-p[1]}`;

/** The outline of a pocket as an SVG path. The picture is seen with the second axis up, so arcs turn the other way. */
export function pocketPath(edges: PocketEdge[], radius: number): string {
  const last = edges[edges.length - 1];
  if (!last) return "";
  return `M${at(last.to)}${edges.map((e) => (e.arc ? `A${radius} ${radius} 0 0 0 ${at(e.to)}` : `L${at(e.to)}`)).join("")}Z`;
}

function Wall({ wall, pockets, radius, label }: {
  wall: LightenDoc["walls"][number];
  pockets: LightenDoc["versions"][number]["pockets"];
  radius: number;
  label: string;
}) {
  const points = wall.outline_mm.flat();
  const u = points.map((p) => p[0]);
  const v = points.map((p) => -p[1]);
  const left = Math.min(...u);
  const top = Math.min(...v);
  const width = Math.max(...u) - left;
  const height = Math.max(...v) - top;
  const edge = Math.max(width, height) * 0.02;
  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={`${left - edge} ${top - edge} ${width + 2 * edge} ${height + 2 * edge}`}
      style={{ width: "100%", maxHeight: 180 }}
    >
      <path
        d={wall.outline_mm.map((line) => `M${line.map(at).join("L")}Z`).join("")}
        fill="var(--surface-4)"
        fillRule="evenodd"
        stroke="var(--ink-muted)"
        vectorEffect="non-scaling-stroke"
      />
      {pockets.map((p, k) => (
        <path key={k} d={pocketPath(p.outline_mm, radius)} fill="var(--surface-1)" stroke="var(--accent)" vectorEffect="non-scaling-stroke" />
      ))}
    </svg>
  );
}

/** Where the pockets of every lighter version are, wall by wall, and how stiff the part still is. */
export function PocketPictures({ doc, candidates }: { doc: LightenDoc; candidates: CandidateRow[] }) {
  return (
    <section className="stack" aria-label="The pockets of every version" style={{ gap: 8 }}>
      <span className="muted">
        Every pocket goes straight through a wall. At least <span className="mono">{formatNumber(doc.min_wall_mm)} mm</span> stay
        beside it, and its corners have the radius of the cutter, <span className="mono">{formatNumber(doc.cutter_radius_mm)} mm</span>.
      </span>
      <div className="grid grid-2">
        {doc.versions.map((version) => {
          const name = candidates.find((c) => c.candidate_id === version.candidate_id)?.label ?? version.candidate_id;
          const used = doc.walls
            .map((wall, k) => ({ wall, k, pockets: version.pockets.filter((p) => p.wall === k) }))
            .filter((w) => w.pockets.length > 0);
          return (
            <figure key={version.candidate_id} className="stack" style={{ gap: 4, margin: 0 }}>
              <figcaption>
                {name}
                {version.times_softer !== undefined && (
                  <span className="muted">, gives way about {version.times_softer.toFixed(1)} times as far under your loads</span>
                )}
              </figcaption>
              {used.map(({ wall, k, pockets }) => {
                const count = `${pockets.length} pocket${pockets.length === 1 ? "" : "s"}`;
                return (
                  <div key={k} className="stack" style={{ gap: 2 }}>
                    <Wall
                      wall={wall}
                      pockets={pockets}
                      radius={doc.cutter_radius_mm}
                      label={`${name}: ${count} through the ${formatNumber(wall.thickness_mm)} mm wall`}
                    />
                    <span className="muted" style={{ fontSize: 12 }}>
                      {count} through {formatNumber(wall.thickness_mm)} mm, from <span className="mono">{wall.faces[0]}</span> to{" "}
                      <span className="mono">{wall.faces[1]}</span>, seen along {wall.axis} ({ACROSS[wall.axis].join(" to the right, ")} up)
                    </span>
                  </div>
                );
              })}
            </figure>
          );
        })}
      </div>
      {doc.notes.map((note) => (
        <span key={note} className="muted">
          {note}.
        </span>
      ))}
    </section>
  );
}
