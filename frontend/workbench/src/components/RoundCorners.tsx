import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { ImportedBrief } from "../api/types";
import { Button, Spinner } from "../kit";
import { refreshProjectViews } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { KeptBrief } from "./KeptBrief";

interface Rounded {
  step_file: string;
  corners: { faces: string[]; radius_mm: number }[];
  brief: ImportedBrief;
}

/**
 * Gives the corners that a part check found too sharp their radius in the CAD file. The part of the project is then
 * the new one, with the same supports and loads, and can be checked again at once.
 */
export function RoundCorners({
  workspace,
  count,
  onCheckAgain,
}: {
  workspace: string;
  /** How many corners are too sharp. */
  count: number;
  onCheckAgain?: () => void;
}) {
  const qc = useQueryClient();
  const [radius, setRadius] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<Rounded | null>(null);
  const own = Number(radius);
  const usable = radius.trim() === "" || (Number.isFinite(own) && own >= 0.01);

  const round = async () => {
    setBusy(true);
    setError(null);
    try {
      const args = { workspace_dir: workspace, ...(radius.trim() === "" ? {} : { radius_mm: own }) };
      const env = await api.invoke("design.round_corners_3d", args, false);
      if (!env.ok || !env.result) {
        setError(env.error_message ?? "The corners could not be rounded.");
      } else {
        setDone(env.result as unknown as Rounded);
        refreshProjectViews(qc);
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (done) {
    return (
      <div className="stack" role="status" style={{ gap: 6 }}>
        <span>
          {done.corners.map((c) => `${formatNumber(c.radius_mm)} mm between ${c.faces.join(" and ")}`).join(", ")}. The
          new file is <span className="mono">{done.step_file}</span>, and your old one is still beside it.
        </span>
        <KeptBrief brief={done.brief} />
        {done.brief.status === "carried" ? (
          onCheckAgain ? (
            <div className="row">
              <Button variant="primary" onClick={onCheckAgain}>
                Check it again
              </Button>
            </div>
          ) : (
            <span className="muted">Check the part again to see whether it holds now.</span>
          )
        ) : null}
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 6 }}>
      <span>
        You can round {count > 1 ? "them" : "it"} here: FormaMech writes the radius into a copy of your CAD file and
        keeps your supports and loads. If the real part has a radius there already that the file leaves out, state it under More
        options (corner radius) instead.
      </span>
      <div className="row">
        <label className="row muted" style={{ gap: 8 }}>
          Radius (mm)
          <input
            type="number"
            min={0.01}
            step="any"
            value={radius}
            placeholder="as needed"
            onChange={(e) => setRadius(e.target.value)}
            style={{ width: 130 }}
          />
        </label>
        <Button disabled={busy || !usable} onClick={() => void round()}>
          Round {count > 1 ? "them" : "it"} in the CAD file
        </Button>
        {busy ? <Spinner label="Rounding" /> : null}
      </div>
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
    </div>
  );
}
