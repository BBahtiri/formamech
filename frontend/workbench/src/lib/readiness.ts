import type { LedgerEntry, LineageLedger, PartVerdict, Project, RedTeamVerdict } from "../api/types";
import { fileName, originOf, resolveTarget, type FileNode, type LineageIndex, type SignoffNode } from "./lineage";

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
  /** SHA-256 of a file whose provenance graph shows what changed. */
  trace?: string;
}

/** How a file that a release rests on compares with the project now. */
export type Standing =
  | "current"
  /** The project has another version of it. */
  | "changed"
  /** It is the same, but files it was made from are not. */
  | "inputs_changed"
  | "missing"
  /** Too large to compare, or no recorded run names it. */
  | "unknown";

interface FileStanding {
  standing: Standing;
  outdated: FileNode[];
  /** Files it was made from that are too large or not listed to compare. */
  notCompared: number;
  /** A run it came from did not say which files it reads, so an input may have changed unseen. */
  openEnded: boolean;
}

function standingOf(ix: LineageIndex, file: FileNode): FileStanding {
  const { outdated, notCompared, openEnded } = originOf(ix, file.id);
  const standing: Standing =
    file.disk === "missing"
      ? "missing"
      : file.disk === "unknown"
        ? "unknown"
        : file.disk !== "on_disk"
          ? "changed"
          : outdated.length > 0
            ? "inputs_changed"
            : "current";
  return { standing, outdated, notCompared: notCompared.length, openEnded: openEnded.length > 0 };
}

/** The approval a release rests on, and whether it is still about what is in the project. */
export interface Approval extends FileStanding {
  path: string;
  sha256: string;
  reviewer: string;
  /** False when the ledger that holds the sign-off was altered, so it proves nothing. */
  ledgerIntact: boolean;
}

/** SHA-256 of a file that no recorded run names, read from the project; null when it is not there. */
export interface DiskFile {
  path: string;
  sha256: string | null;
}

/**
 * The newest approval that still holds, else the newest one. The last decision about a file version counts, so a later
 * rejection takes an approval back. `disk` settles an approved file that is not in the lineage.
 */
export function releaseApproval(
  ix: LineageIndex,
  ledgers: readonly LineageLedger[],
  disk: DiskFile | null = null,
): Approval | null {
  const signoffs = [...ix.nodes.values()]
    .filter((n): n is SignoffNode => n.type === "signoff")
    .sort((a, b) => (a.time ?? "").localeCompare(b.time ?? ""));
  const decisions = new Map<string, SignoffNode>();
  for (const s of signoffs) {
    for (const id of s.used) {
      decisions.delete(id);
      decisions.set(id, s);
    }
  }
  const approvals: Approval[] = [];
  for (const [id, s] of decisions) {
    const file = ix.nodes.get(id);
    if (s.verdict !== "APPROVED" || file?.type !== "file") continue;
    const path = file.paths.includes(s.subject) ? s.subject : (file.paths[0] ?? s.subject);
    const found = standingOf(ix, file);
    if (found.standing === "unknown" && disk?.path === path) {
      found.standing = disk.sha256 === null ? "missing" : disk.sha256 === file.sha256 ? "current" : "changed";
    }
    approvals.unshift({
      ...found,
      path,
      sha256: file.sha256,
      reviewer: s.reviewer,
      ledgerIntact: ledgers.every((l) => l.path !== s.ledger || l.chain_intact),
    });
  }
  return approvals.find((a) => a.standing === "current" && a.ledgerIntact) ?? approvals[0] ?? null;
}

/** What the sign-offs in the project say; `error` when they could not be read, null while they are being read. */
export type Signoffs = { ix: LineageIndex; approval: Approval | null } | "error" | null;

const changedInputs = (files: readonly FileNode[]) =>
  files.length === 1 ? `the ${files[0]?.label}` : `${files.length} of the files`;

function signoffItem(signoffs: Signoffs): ReadinessItem {
  const item = (state: ReadinessState, detail: string, trace?: string): ReadinessItem => ({
    id: "signoff",
    label: "Engineer sign-off",
    detail,
    state,
    required: true,
    page: "certify",
    ...(trace ? { trace } : {}),
  });
  if (signoffs === null) return item("todo", "Comparing the approved file with the project.");
  if (signoffs === "error") return item("warn", "The sign-offs could not be read.");
  const a = signoffs.approval;
  if (!a) return item("todo", "No approved sign-off recorded.");
  const name = fileName(a.path);
  if (!a.ledgerIntact) return item("warn", "The ledger that holds the sign-off was altered, so it cannot be relied on.");
  switch (a.standing) {
    case "current":
      return item(
        "done",
        `${a.reviewer} approved ${name}, which has not changed since.` +
          (a.notCompared > 0 ? ` ${a.notCompared} of the files it was made from could not be compared.` : "") +
          (a.openEnded ? " A run it came from did not record which files it read." : ""),
      );
    case "changed":
      return item("warn", `${name} changed after it was approved. The new version needs its own sign-off.`, a.sha256);
    case "inputs_changed":
      return item(
        "warn",
        `${name} was approved, but ${changedInputs(a.outdated)} it was made from changed since.`,
        a.sha256,
      );
    case "missing":
      return item("warn", `The approved file ${a.path} is not in the project.`);
    case "unknown":
      return item("warn", `The approved file ${a.path} could not be compared with the project.`);
  }
}

const VERDICT_DETAIL: Record<Exclude<PartVerdict, "PASS">, string> = {
  NEAR_MISS: "is a near miss",
  UNPROVEN: "could not tell whether it holds",
  FAIL: "fails",
  REFUSED: "was refused",
};

/**
 * The part check of the workspace the approved file is in, or the newest one, with its requirement contract. Null when
 * the project has neither: not every release is a checked part.
 */
function partCheckItem(project: Project, signoffs: Signoffs): ReadinessItem | null {
  const checks = project.part_checks ?? [];
  const contracts = project.contracts ?? [];
  const { ix, approval } = signoffs === null || signoffs === "error" ? { ix: null, approval: null } : signoffs;
  const inside = (w: string) => w === "." || Boolean(approval?.path.startsWith(`${w}/`));
  const signed = approval
    ? [...checks, ...contracts]
        .map((r) => r.workspace)
        .filter(inside)
        .sort((a, b) => (b === "." ? 0 : b.length) - (a === "." ? 0 : a.length))[0]
    : undefined;
  const workspace = signed ?? checks[0]?.workspace ?? contracts[0]?.workspace;
  if (workspace === undefined) return null;
  const check = checks.find((c) => c.workspace === workspace);
  const contract = contracts.find((c) => c.workspace === workspace);
  const item = (state: ReadinessState, detail: string, trace?: string): ReadinessItem => ({
    id: "part-check",
    label: contract ? "Requirements proven" : "A passing part check",
    detail,
    state,
    required: true,
    page: "certify",
    ...(trace ? { trace } : {}),
  });
  const where = workspace === "." ? "the part" : workspace;
  if (!check) return item("todo", `No part check of ${where} yet, so its requirements are not proven.`);
  if (check.verdict !== "PASS") {
    return item("warn", `The last check of ${where} ${check.verdict ? VERDICT_DETAIL[check.verdict] : "could not be read"}.`);
  }
  const stale = (path: string) => {
    const file = ix ? resolveTarget(ix, path) : null;
    const found = file && ix ? standingOf(ix, file) : null;
    return file && found && (found.standing === "changed" || found.standing === "inputs_changed") ? { file, ...found } : null;
  };
  const oldCheck = stale(check.path);
  if (oldCheck) {
    return item(
      "warn",
      oldCheck.standing === "changed"
        ? `The saved check of ${where} was changed outside a run. Check the part again.`
        : `The last check of ${where} passes, but ${changedInputs(oldCheck.outdated)} it was made from changed since.`,
      oldCheck.file.sha256,
    );
  }
  if (!contract) return item("done", `The last check of ${where} passes.`);
  if (!contract.closed) return item("todo", `The last check of ${where} passes, but its requirement contract is not closed.`);
  const oldClosure = stale(`${workspace === "." ? "" : `${workspace}/`}certification_3d/contract_closure.json`);
  if (oldClosure) {
    return item("warn", `The contract of ${where} was closed on an earlier check. Close it again.`, oldClosure.file.sha256);
  }
  return item("done", `The last check of ${where} passes and its contract is closed.`);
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
  signoffs: Signoffs = null,
): { items: ReadinessItem[]; ready: boolean } {
  const hasGeometry = project.geometry.length > 0 || project.previews.length > 0;
  const hasResults = project.results.length > 0;
  const stale = project.stale_results.length > 0;
  const partCheck = partCheckItem(project, signoffs);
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
    ...(partCheck ? [partCheck] : []),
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
    signoffItem(signoffs),
  ];
  return { items, ready: items.every((i) => !i.required || i.state === "done") };
}
