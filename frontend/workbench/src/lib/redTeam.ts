import type { ParametricBundle, ParametricRedTeam, RedTeamFence } from "../api/types";

/**
 * The first fence of a red-team report that holds a design, or null. The same
 * rule as `fence_containing` on the server: every parameter the fence names must
 * lie within its closed bounds, and a parameter the design does not name counts
 * as outside.
 */
export function fenceContaining(
  report: Pick<ParametricRedTeam, "fences"> | null | undefined,
  parameters: Record<string, number>,
): RedTeamFence | null {
  if (!report) return null;
  for (const fence of report.fences) {
    const names = Object.keys(fence.lower);
    if (names.length === 0) continue;
    const inside = names.every((name) => {
      const v = parameters[name];
      const lo = fence.lower[name];
      const hi = fence.upper[name];
      return v !== undefined && lo !== undefined && hi !== undefined && lo <= v && v <= hi;
    });
    if (inside) return fence;
  }
  return null;
}

/** The claim a design may carry: the earned claim, lowered to NOT_VERIFIED inside a fence. */
export function claimAtDesign(
  earned: string,
  report: Pick<ParametricRedTeam, "fences"> | null | undefined,
  parameters: Record<string, number>,
): string {
  return fenceContaining(report, parameters) ? "NOT_VERIFIED" : earned;
}

/** At most this many designs can be added to one training run (the server's limit). */
export const MAX_EXTRA_DESIGNS = 16;

/**
 * Output folder for a retrained bundle: bundle → bundle-r2 → bundle-r3, skipping
 * any folder that already holds a bundle so a retrain never writes over one.
 */
export function retrainDir(dir: string, existing: readonly string[] = []): string {
  const m = /^(.*)-r(\d+)$/.exec(dir);
  const base = m ? (m[1] as string) : dir;
  const taken = new Set(existing);
  let n = m ? Number(m[2]) + 1 : 2;
  while (taken.has(`${base}-r${n}`)) n += 1;
  return `${base}-r${n}`;
}

const sameDesign = (a: Record<string, number>, b: Record<string, number>) =>
  Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([k, v]) => b[k] === v);

/**
 * The designs a retrain trains on beyond the sampled ones: every design the bundle
 * was already given (so an old counterexample cannot come back), then the new
 * counterexamples worst first, up to the server's limit. `added` counts the new
 * ones that fit and `dropped` the ones left out.
 */
export function retrainDesigns(
  counterexamples: readonly { parameters: Record<string, number>; score: number }[],
  earlier: readonly Record<string, number>[] = [],
): { designs: Record<string, number>[]; added: number; dropped: number } {
  const designs: Record<string, number>[] = [];
  for (const d of earlier) if (!designs.some((x) => sameDesign(x, d))) designs.push(d);
  const kept = designs.length;
  const fresh = [...counterexamples]
    .sort((a, b) => b.score - a.score)
    .map((c) => c.parameters)
    .filter((d) => !designs.some((x) => sameDesign(x, d)));
  const room = Math.max(0, MAX_EXTRA_DESIGNS - kept);
  designs.push(...fresh.slice(0, room));
  return { designs, added: designs.length - kept, dropped: Math.max(0, fresh.length - room) };
}

type Manifest = ParametricBundle & { loss_history?: number[] };

/**
 * FEM solves a retrain spends: one per training design when FEM supervises it
 * (the bundle's sampled designs plus the given ones), none when it trains label
 * free. The server's dry run gives the same number.
 */
export function retrainSolves(manifest: Manifest, designs: readonly Record<string, number>[]): number {
  const supervised = manifest.training?.use_fem_supervision ?? manifest.training_mode.startsWith("multi-fidelity");
  if (!supervised) return 0;
  const sampled = Math.max(2, manifest.train_count - (manifest.extra_designs?.length ?? 0));
  return sampled + designs.length;
}

/**
 * Arguments that retrain a bundle like for like, plus the given designs. The
 * server reads everything else from the base bundle: template, mesh, material
 * (an embedded neural material too), load, network, precision, the same sampled
 * designs, training mode, epochs and seed, and records which bundle it came from.
 */
export function retrainArgs(
  dir: string,
  designs: Record<string, number>[],
  existing: readonly string[] = [],
): Record<string, unknown> {
  return {
    output_dir: retrainDir(dir, existing),
    base_bundle_dir: dir,
    extra_designs: designs.slice(0, MAX_EXTRA_DESIGNS),
  };
}

/** True when a parsed red_team.json has the shape the Workbench reads. */
export function isRedTeamReport(d: unknown): boolean {
  if (typeof d !== "object" || d === null) return false;
  const r = d as Record<string, unknown>;
  return (
    typeof r.bundle_hash === "string" &&
    typeof r.verdict === "string" &&
    Array.isArray(r.fences) &&
    Array.isArray(r.counterexamples) &&
    Array.isArray(r.probes) &&
    typeof r.summary === "object" &&
    r.summary !== null
  );
}
