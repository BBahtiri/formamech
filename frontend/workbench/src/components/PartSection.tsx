import { useQuery } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { EmptyState, Spinner } from "../kit";
import { useProject } from "../lib/queries";
import { useHashScroll } from "../lib/scroll";

const PREVIEW = "geometry_3d/preview_3d.json";

/** The part folders of the project, newest first. `.` is the project itself. */
function useParts(): string[] | undefined {
  const project = useProject().data;
  return project?.previews
    .filter((p) => p.path.endsWith(PREVIEW))
    .sort((a, b) => b.mtime - a.mtime)
    .map((p) => p.path.slice(0, -PREVIEW.length - 1) || ".");
}

/** A range input that says what it stands at. */
export function Slider({
  label,
  shown,
  from,
  to,
  value,
  onChange,
}: {
  label: string;
  shown: string;
  from: number;
  to: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="stack" style={{ gap: 4 }}>
      <span className="row spread">
        <span>{label}</span>
        <span className="mono">{shown}</span>
      </span>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={shown}
        min={from}
        max={to}
        step={10 ** Math.floor(Math.log10((to - from) / 50))}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ minHeight: 0, padding: 0 }}
      />
    </label>
  );
}

/**
 * Questions about one part of the project that are answered at once, after a step that got the part
 * ready for them. The step stays in reach, to do it again.
 */
export function PartSection<Known>({
  id,
  title,
  queryKey,
  read,
  ask,
  prepare,
  first = "Get the part ready",
  again,
}: {
  id: string;
  title: string;
  queryKey: string;
  /** What the project keeps about a part, or `null` when it is not ready. */
  read: (part: string) => Promise<Known | null>;
  ask: (part: string, known: Known) => ReactNode;
  /** The step that gets it ready, with the arguments that name the part. */
  prepare: (workspace: Record<string, unknown>) => ReactNode;
  /** What the step is called while nothing is kept yet. */
  first?: string;
  again: string;
}) {
  const parts = useParts();
  const [chosen, setChosen] = useState("");
  const part = parts?.includes(chosen) ? chosen : parts?.[0];
  const known = useQuery({
    queryKey: [queryKey, part],
    queryFn: () => read(part as string),
    enabled: part !== undefined,
    retry: false,
  });
  useHashScroll(id, parts !== undefined && !known.isLoading);
  if (!parts) return <Spinner />;
  return (
    <section id={id} className="stack" aria-labelledby={`${id}-title`}>
      <div className="row spread">
        <h2 id={`${id}-title`}>{title}</h2>
        {parts.length > 1 ? (
          <select aria-label="Part" style={{ width: "auto" }} value={part} onChange={(e) => setChosen(e.target.value)}>
            {parts.map((p) => (
              <option key={p} value={p}>
                {p === "." ? "this project" : p}
              </option>
            ))}
          </select>
        ) : null}
      </div>
      {part === undefined ? (
        <EmptyState
          title="No part in this project yet"
          detail="Import or generate one, and say where it is held and loaded."
          action={<Link to="/p/geometry">Go to Geometry</Link>}
        />
      ) : known.isLoading ? (
        <Spinner />
      ) : known.isError ? (
        <div className="banner banner-danger" role="alert">
          What is kept for this part could not be read: {String(known.error)}
        </div>
      ) : known.data ? (
        <div key={part}>{ask(part, known.data)}</div>
      ) : null}
      {part !== undefined && !known.isLoading ? (
        <details open={!known.data}>
          <summary>{known.data ? again : first}</summary>
          {prepare(part === "." ? {} : { workspace_dir: part })}
        </details>
      ) : null}
    </section>
  );
}
