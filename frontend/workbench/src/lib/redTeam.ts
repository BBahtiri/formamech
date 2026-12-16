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

/** The material model a retrain from Young's modulus and Poisson's ratio reproduces. */
export const PLAIN_MATERIAL = "compressible_neo_hookean";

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

type Manifest = ParametricBundle & {
  loss_history?: number[];
  spec: ParametricBundle["spec"] & { mesh_size_mm?: number };
  physics: ParametricBundle["physics"] & { traction_mpa?: number[] };
};

/** Why a bundle cannot be retrained from its manifest here, or null when it can. */
export function retrainBlocker(manifest: Manifest): string | null {
  const model = manifest.physics.material_model ?? PLAIN_MATERIAL;
  return model === PLAIN_MATERIAL
    ? null
    : `This surrogate uses the material ${model}, which a retrain from Young's modulus and Poisson's ratio would not reproduce. Retrain it from the training form with that material.`;
}

const sameDesign = (a: Record<string, number>, b: Record<string, number>) =>
  Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([k, v]) => b[k] === v);

/**
 * The designs a retrain adds: the counterexamples, worst first, then the designs
 * the bundle was already trained on on purpose, up to the server's limit.
 */
export function retrainDesigns(
  counterexamples: readonly { parameters: Record<string, number>; score: number }[],
  earlier: readonly Record<string, number>[] = [],
): { designs: Record<string, number>[]; dropped: number } {
  const worstFirst = [...counterexamples].sort((a, b) => b.score - a.score).map((c) => c.parameters);
  const all: Record<string, number>[] = [];
  for (const d of [...worstFirst, ...earlier]) if (!all.some((x) => sameDesign(x, d))) all.push(d);
  return { designs: all.slice(0, MAX_EXTRA_DESIGNS), dropped: Math.max(0, all.length - MAX_EXTRA_DESIGNS) };
}

/**
 * Arguments that retrain a bundle the way it was trained, plus the given designs.
 * Read from the bundle's own manifest, so nothing is typed again: the same number
 * of sampled designs (the manifest's count minus the designs it added on purpose),
 * the same epochs, supervision, mesh, material constants and load, and never the
 * session's active material.
 */
export function retrainArgs(
  dir: string,
  manifest: Manifest,
  designs: Record<string, number>[],
  existing: readonly string[] = [],
): Record<string, unknown> {
  const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, Math.round(x)));
  const sampled = manifest.train_count - (manifest.extra_designs?.length ?? 0);
  const args: Record<string, unknown> = {
    output_dir: retrainDir(dir, existing),
    train_count: clamp(sampled, 2, 32),
    epochs: clamp(manifest.loss_history?.length ?? 10, 1, 200),
    use_fem_supervision: manifest.training_mode.startsWith("multi-fidelity"),
    use_active_material: false,
    youngs_modulus_mpa: manifest.physics.youngs_modulus_mpa,
    poisson_ratio: manifest.physics.poisson_ratio,
    extra_designs: designs.slice(0, MAX_EXTRA_DESIGNS),
  };
  if (manifest.spec.mesh_size_mm !== undefined) args.mesh_size_mm = manifest.spec.mesh_size_mm;
  if (manifest.physics.traction_mpa?.length) args.traction_x_mpa = manifest.physics.traction_mpa[0];
  return args;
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
