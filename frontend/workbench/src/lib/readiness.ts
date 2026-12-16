import type { LedgerEntry, Project, RedTeamVerdict } from "../api/types";

/** What the red team of the project's surrogate found; null when it was not run. */
export interface RedTeamState {
  /** null when red_team.json exists but could not be read. */
  verdict: RedTeamVerdict | null;
  counterexamples: number;
  /** FEM solves that could be compared. */
  probes: number;
}

export type ReadinessState = "done" | "todo" | "warn";

export interface ReadinessItem {
  id: string;
  label: string;
  detail: string;
  state: ReadinessState;
  required: boolean;
  /** Where to fix it. */
  page: string;
}

/** An engineer approved a release: a successful sign-off entry with approved = true. */
export function hasApprovedSignoff(entries: LedgerEntry[]): boolean {
  return entries.some(
    (e) => e.ok && !e.dry_run && e.capability === "governance.record_hitl_signoff" && e.arguments["approved"] === true,
  );
}

/**
 * What stands between this project and a release package. Pure so it can be
 * tested: the pages only render the answer.
 */
export function readiness(
  project: Project,
  entries: LedgerEntry[],
  ledgerVerified: boolean | null,
  redTeam: RedTeamState | null = null,
): { items: ReadinessItem[]; ready: boolean } {
  const hasGeometry = project.geometry.length > 0 || project.previews.length > 0;
  const hasResults = project.results.length > 0;
  const stale = project.stale_results.length > 0;
  const items: ReadinessItem[] = [
    {
      id: "geometry",
      label: "A part to work on",
      detail: hasGeometry ? "Geometry is in the project." : "Add or generate a part first.",
      state: hasGeometry ? "done" : "todo",
      required: true,
      page: "geometry",
    },
    {
      id: "analysis",
      label: "A completed analysis",
      detail: !hasResults
        ? "No result files yet."
        : stale
          ? "Results are older than the geometry. Re-run the analysis."
          : "Results match the current geometry.",
      state: !hasResults ? "todo" : stale ? "warn" : "done",
      required: true,
      page: "analysis",
    },
    {
      id: "surrogate",
      label: "A surrogate model",
      detail: project.bundles.length ? `${project.bundles.length} trained.` : "Optional: only needed for fast what-if answers.",
      state: project.bundles.length ? "done" : "todo",
      required: false,
      page: "surrogate",
    },
    ...(project.bundles.length
      ? [
          {
            id: "red-team",
            label: "Surrogate red-teamed",
            detail: !redTeam
              ? "Not searched yet: qualification shows the typical error, the red team looks for the worst."
              : redTeam.verdict === null
                ? "red_team.json could not be read, so its fences are unknown and predictions read not verified."
                : redTeam.verdict === "COUNTEREXAMPLES_FOUND"
                ? `${redTeam.counterexamples} counterexample${redTeam.counterexamples === 1 ? "" : "s"} fenced as not verified. Retrain with them, or use Exact there.`
                : redTeam.verdict === "NONE_FOUND"
                  ? `None found in ${redTeam.probes} compared FEM solves (not a proof).`
                  : "The last search was incomplete: not every budgeted FEM solve could be compared.",
            state: (!redTeam ? "todo" : redTeam.verdict === "NONE_FOUND" ? "done" : "warn") as ReadinessState,
            required: false,
            page: "surrogate",
          },
        ]
      : []),
    {
      id: "ledger",
      label: "An intact audit trail",
      detail:
        ledgerVerified === null
          ? "Not checked yet."
          : ledgerVerified
            ? `All ${entries.length} recorded calls verify.`
            : "The ledger hash chain does not verify.",
      state: ledgerVerified === true ? "done" : ledgerVerified === false ? "warn" : "todo",
      required: true,
      page: "certify",
    },
    {
      id: "signoff",
      label: "Engineer sign-off",
      detail: hasApprovedSignoff(entries) ? "An engineer approved the release." : "No approved sign-off recorded.",
      state: hasApprovedSignoff(entries) ? "done" : "todo",
      required: true,
      page: "certify",
    },
  ];
  return { items, ready: items.every((i) => !i.required || i.state === "done") };
}
