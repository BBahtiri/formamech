import { Link } from "react-router-dom";
import type { ImportedBrief } from "../api/types";

/** What became of the supports, loads and material when the part of the project was replaced by a changed one. */
export function KeptBrief({ brief }: { brief: ImportedBrief | undefined }) {
  if (brief?.status === "carried") {
    return (
      <>
        <span>
          Your supports, loads and material were kept: every one of these faces is still where it was.{" "}
          <Link to="/p/geometry">See them</Link>
        </span>
        {brief.warnings?.map((w) => (
          <div key={w} className="banner" role="note">
            {w}
          </div>
        ))}
      </>
    );
  }
  if (brief?.status === "lost") {
    return (
      <span>
        Your supports and loads could not be kept ({brief.reason}). <Link to="/p/geometry">State them again</Link>
      </span>
    );
  }
  return null;
}
