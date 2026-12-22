import { Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { formatNumber } from "../lib/run";
import type { SoleLawDoc, SolePad, SolePadSpec } from "../lib/robotics";
import { XYChart } from "./XYChart";
import { RobotStepLink } from "./RobotStepLink";

/** Force of the law at ``depthMm`` (N): F = a d + b d^2 with d in mm. */
export function soleForce(law: SoleLawDoc, depthMm: number): number {
  const d = Math.max(depthMm, 0);
  return law.a_n_per_mm * d + law.b_n_per_mm2 * d * d;
}

/** One line on the soles a stand or walk stood on, for those views. */
export function soleLine(pad: SolePadSpec, sinkMm: number, what: string): string {
  return `On soft soles: ${formatNumber(pad.thickness_mm)} mm of pad at ${formatNumber(pad.youngs_modulus_mpa)} MPa, sinking ${formatNumber(sinkMm)} mm ${what}.`;
}

/** robotics.sole_pad: how hard the sole pad pushes back, measured with the contact FEM. */
export function SolePadView({ sole }: { sole: SolePad }) {
  const law = sole.law;
  const cases = sole.fem.cases;
  const top = law.valid_to_depth_mm;
  const grid = Array.from({ length: 41 }, (_, i) => (top * i) / 40);
  const simple = sole.law.a_n_per_mm / sole.confinement_factor;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Soft soles for {sole.robot}</h3>
          <StatusBadge tone="ok">measured by FEM</StatusBadge>
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat
              label="Sink with the whole weight on one foot"
              value={<span className="mono">{`${formatNumber(sole.one_foot_sink_mm)} mm`}</span>}
              hint={`${formatNumber(sole.one_foot_load_n)} N on each of the foot's ${sole.points_per_foot} sole points; ${formatNumber((100 * sole.one_foot_sink_mm) / sole.pad.thickness_mm)}% of the pad`}
            />
          </Card>
          <Card>
            <Stat
              label="Stiffness at that load"
              value={<span className="mono">{`${formatNumber(sole.stiffness_at_load_n_per_mm)} N/mm`}</span>}
              hint={`per sole point, on a ${formatNumber(sole.patch_mm[0] ?? 0)} x ${formatNumber(sole.patch_mm[1] ?? 0)} mm patch`}
            />
          </Card>
          <Card>
            <Stat
              label="Stiffer than E A / h by"
              value={<span className="mono">{`${formatNumber(sole.confinement_factor)} x`}</span>}
              hint={`the pad is held at its faces and cannot bulge freely; E A / h alone gives ${formatNumber(simple)} N/mm`}
            />
          </Card>
          <Card>
            <Stat
              label="Pad"
              value={<span className="mono">{`${formatNumber(sole.pad.thickness_mm)} mm, ${formatNumber(sole.pad.youngs_modulus_mpa)} MPa`}</span>}
              hint={`Poisson's ratio ${formatNumber(sole.pad.poisson_ratio)}, damping ratio ${formatNumber(sole.pad.damping_ratio)}; material from the ${sole.material_source}`}
            />
          </Card>
          <Card>
            <Stat
              label="Fitted law"
              value={<span className="mono">{`F = ${formatNumber(law.a_n_per_mm)} d + ${formatNumber(law.b_n_per_mm2)} d²`}</span>}
              hint={`N with d in mm; misses the FEM by at most ${formatNumber(100 * law.fit_max_error)}%; measured to ${formatNumber(top)} mm`}
            />
          </Card>
          <Card>
            <Stat
              label="Contact FEM"
              value={<span className="mono">{`${sole.fem.fem_solves} solves, ${formatNumber(sole.fem.wall_time_s)} s`}</span>}
              hint={`${sole.fem.element}; ${sole.fem.floor}`}
            />
          </Card>
        </div>
        <XYChart
          ariaLabel="Force on one sole point against how far the floor presses into the pad: FEM cases and the fitted law"
          xLabel="Floor pressed into the pad (mm)"
          yLabel="Force on one sole point (N)"
          series={[
            { label: "Fitted law", x: grid, y: grid.map((d) => soleForce(law, d)), color: "var(--chart-2)" },
            {
              label: "Contact FEM",
              x: cases.map((c) => c.depth_mm),
              y: cases.map((c) => c.force_n),
              color: "var(--chart-5)",
              markers: true,
            },
          ]}
        />
        <p className="muted">
          Saved as <span className="mono">{sole.sole_file}</span>. Switch on soft soles to{" "}
          <RobotStepLink capability="control.humanoid_stand">stand</RobotStepLink> and{" "}
          <RobotStepLink capability="control.humanoid_walk">walk</RobotStepLink> on this pad: the
          walk&apos;s floor uses the law at each sole point, the stand&apos;s floor its stiffness at the standing load. MuJoCo, when it runs, keeps its own contact softness.
        </p>
        <ReceiptChip sha={sole.receipt_sha256} />
        <EpistemicBanner>{sole.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
