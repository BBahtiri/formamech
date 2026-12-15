import { Link } from "react-router-dom";
import { StatusBadge } from "../kit";
import { useProject } from "../lib/queries";

/**
 * Tells the user which supports and loads an analysis will solve: the ones in their design brief, or the
 * defaults of the sample (left end fixed, right end pulled). Shown where analyses are run.
 */
export function BriefNotice() {
  const project = useProject().data;
  if (!project || project.previews.length === 0) return null;
  const briefs = project.briefs ?? [];
  const current = briefs.find((b) => b.status === "present");
  if (current) {
    return (
      <div className="banner" role="status">
        <StatusBadge tone="ok">design brief</StatusBadge>
        <span>
          Static stress solves your supports and loads ({current.face_count} faces set, {current.material ?? "your material"}).
          Other analyses use the same faces.
        </span>
        <Link to="/p/geometry">Change the brief</Link>
        <Link to="/p/certify">Check the part against it</Link>
      </div>
    );
  }
  return (
    <div className="banner" role="status">
      <StatusBadge tone="fallback">{briefs.some((b) => b.status === "drifted") ? "brief out of date" : "default loads"}</StatusBadge>
      <span>
        {briefs.some((b) => b.status === "drifted")
          ? "The supports or loads were changed after the brief was saved, so the brief and the analysis no longer agree. Save the brief again to make them one."
          : briefs.some((b) => b.status === "stale")
            ? "The saved brief belongs to an earlier geometry, so the default supports and loads are used."
            : "No design brief yet, so the part is solved with the default supports and loads of its sample: one end fixed, the other end pulled by 0.2 mm."}
      </span>
      <Link to="/p/geometry">State your own supports and loads</Link>
    </div>
  );
}
