import { Link } from "react-router-dom";

/** Points from a general page to the bushing workflow, saying what that page's step means for a bushing. */
export function BushingLink({ detail }: { detail: string }) {
  return (
    <div className="banner" role="note">
      <span className="eyebrow">Rubber bushing</span>
      <span>
        {detail} <Link to="/p/bushing">Open the elastomer bushing workflow</Link>
      </span>
    </div>
  );
}
