import type { PeakStressDoc, SharpCornerDoc } from "../api/types";
import { Bar, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import { RoundCorners } from "./RoundCorners";

/** An estimate, with the two digits that it can carry. */
const about = (value: number): string => formatNumber(Number(value.toPrecision(2)));
const percent = (share: number): string => `${about(Math.abs(share) * 100)}%`;

function summary(doc: PeakStressDoc): string {
  const more = `it may still rise by ${percent(doc.may_still_rise_by)}`;
  if (doc.status === "HOLDS") {
    return `The last finer mesh changed the peak by ${percent(doc.change ?? 0)}, so ${more}.`;
  }
  return `The peak changed on the last mesh as well${doc.stopped ? `, and the study ended there: ${doc.stopped}` : ""}. By the last change, ${more}.`;
}

/**
 * The peak stress on finer and finer meshes. A stress from one mesh says little on its own: around a hole it comes out
 * too low, and at the edge of a support it has no end.
 */
export function PeakStress({ doc, limit }: { doc: PeakStressDoc | undefined; limit: number }) {
  if (doc === undefined || doc.status === "NOT_CHECKED") return null;
  const holds = doc.status === "HOLDS";
  const max = Math.max(limit, ...doc.on_meshes.map((m) => m.stress_mpa)) * 1.1;
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row" style={{ gap: 8 }}>
        <h4 style={{ margin: 0 }}>Peak stress on finer meshes</h4>
        <StatusBadge tone={holds ? "ok" : "fallback"}>{holds ? "holds" : "still changes"}</StatusBadge>
      </div>
      <span className="muted">{summary(doc)}</span>
      {doc.on_meshes.map((m, i) => (
        <Bar
          key={i}
          label={`${i === 0 ? "Your mesh" : `Finer mesh ${i}`}, ${formatNumber(m.element_size_mm)} mm`}
          value={m.stress_mpa}
          max={max}
          tone={m.stress_mpa <= limit ? "ok" : "bad"}
          display={`${formatNumber(m.stress_mpa)} MPa`}
          marker={{ at: limit, label: `limit for the target, ${formatNumber(limit)} MPa` }}
        />
      ))}
      <span className="muted">
        The length is that of the elements at the peak. The finer meshes were{" "}
        {doc.meshed_from === "cad_file" ? "made from your CAD file" : "made by cutting the elements of your mesh"}.
      </span>
    </div>
  );
}

/**
 * Inner corners that the CAD file draws without a radius. Their stress rises with every finer mesh, so the check says
 * which radius each one needs instead.
 */
export function SharpCorners({
  corners,
  assumed,
  workspace,
  onCheckAgain,
}: {
  corners: SharpCornerDoc[] | undefined;
  assumed: number | undefined;
  /** Where the part is, so that its corners can be rounded. */
  workspace?: string;
  onCheckAgain?: () => void;
}) {
  if (corners === undefined || corners.length === 0 || assumed === undefined) return null;
  const weak = corners.filter((c) => c.radius_mm > assumed);
  return (
    <div className="stack" style={{ gap: 6 }}>
      <h4 style={{ margin: 0 }}>Inner corners without a radius</h4>
      <span className="muted">
        In a perfectly sharp corner a model has no highest stress. This is the radius with which each one carries your
        loads, estimated from its stress. The check assumes that the real part has at least{" "}
        <span className="mono">{formatNumber(assumed)} mm</span>.
      </span>
      <table className="table" aria-label="Inner corners without a radius">
        <thead>
          <tr>
            <th>Between</th>
            <th>At (mm)</th>
            <th>Angle</th>
            <th>Radius it needs</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {(weak.length > 0 ? weak : corners.slice(0, 1)).map((c) => (
            <tr key={c.faces.join()}>
              <td className="mono">{c.faces.join(" and ")}</td>
              <td className="mono">{c.xyz_mm.map((v) => formatNumber(v)).join(", ")}</td>
              <td className="mono">{formatNumber(c.angle_deg)}°</td>
              <td className="mono">{c.radius_mm < 0.01 ? "under 0.01 mm" : `about ${about(c.radius_mm)} mm`}</td>
              <td>
                <StatusBadge tone={c.radius_mm > assumed ? "refused" : "ok"}>{c.radius_mm > assumed ? "too sharp" : "enough"}</StatusBadge>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {weak.length > 0 && workspace !== undefined ? (
        <RoundCorners workspace={workspace} count={weak.length} onCheckAgain={onCheckAgain} />
      ) : weak.length > 0 ? (
        <span>
          Draw the radius of the real part in your CAD tool and import it again. If the part has a radius there that the
          file leaves out, state it under More options (corner radius) and check again.
        </span>
      ) : corners.length > 1 ? (
        <span className="muted">
          {corners.length === 2 ? "The other one needs" : `The other ${corners.length - 1} need`} less.
        </span>
      ) : null}
    </div>
  );
}
