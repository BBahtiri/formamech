import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import { type FingertipPad, downloadText, toCsv } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import { RobotStepLink } from "./RobotStepLink";
import { XYChart } from "./XYChart";

const SQUEEZE_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-5)"];

/** robotics.fingertip_pad: how much the user's own fingertip holds before it slips, from the contact FEM. */
export function FingertipPadView({ tip, onUse }: { tip: FingertipPad; onUse?: () => void }) {
  const levels = tip.levels;
  const top = levels[levels.length - 1];
  if (!top) return null;
  const [low, high] = tip.range_n;
  const point = tip.friction_mu * top.normal_force_n;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Your fingertip on {tip.robot}</h3>
          <StatusBadge tone="ok">measured by FEM</StatusBadge>
        </div>
        <div className="grid grid-3">
          <Card>
            <Stat
              label="Starts to lose the object at"
              value={<span className="mono">{`${formatNumber(top.half_slip_tangential_force_n)} N sideways`}</span>}
              hint={`squeezed with ${formatNumber(top.normal_force_n)} N; half the contact slips there, before the ${formatNumber(point)} N that friction times squeeze promises`}
            />
          </Card>
          <Card>
            <Stat
              label="Twist it holds"
              value={<span className="mono">{`${formatNumber(top.twist_capacity_n_mm)} N mm`}</span>}
              hint={`by friction over a contact patch of ${formatNumber(top.patch_radius_mm)} mm radius`}
            />
          </Card>
          <Card>
            <Stat
              label="Object sinks in"
              value={<span className="mono">{`${formatNumber(top.depth_mm)} mm`}</span>}
              hint={`${formatNumber((100 * top.depth_mm) / tip.geometry.thickness_mm)}% of the ${formatNumber(tip.geometry.thickness_mm)} mm under the contact`}
            />
          </Card>
          <Card>
            <Stat
              label="Good for squeezes of"
              value={<span className="mono">{`${formatNumber(low)} to ${formatNumber(high)} N`}</span>}
              hint={`on objects of ${formatNumber(tip.object_radius_mm)} mm radius with friction ${formatNumber(tip.friction_mu)}`}
            />
          </Card>
          <Card>
            <Stat
              label="Your part"
              value={<span className="mono">{`${formatNumber(tip.material.youngs_modulus_mpa)} MPa`}</span>}
              hint={`Poisson's ratio ${formatNumber(tip.material.poisson_ratio)}, from the ${tip.material.source}; ${tip.contact_faces.join(", ")} touches the object, ${tip.bonded_faces.join(", ")} sits on the finger`}
            />
          </Card>
          <Card>
            <Stat
              label="Contact FEM"
              value={<span className="mono">{`${tip.fem.fem_solves} solves, ${formatNumber(tip.fem.wall_time_s)} s`}</span>}
              hint={`${tip.fem.nodes} nodes, ${formatNumber(tip.fem.node_spacing_mm)} mm apart on the contact face; ${top.loaded_nodes} of them touch`}
            />
          </Card>
        </div>
        <XYChart
          ariaLabel="Share of the contact that slips against the sideways force on the fingertip, one curve per squeeze"
          xLabel="Sideways force on the fingertip (N)"
          yLabel="Contact slipping (%)"
          series={levels.map((level, k) => ({
            label: `Squeezed with ${formatNumber(level.normal_force_n)} N`,
            x: level.tangential_force_n,
            y: level.slipping_share.map((share) => 100 * share),
            color: SQUEEZE_COLORS[k % SQUEEZE_COLORS.length] ?? "var(--chart-1)",
          }))}
        />
        <XYChart
          ariaLabel="Squeeze against how far the object sinks into the fingertip"
          xLabel="Object pressed into the fingertip (mm)"
          yLabel="Squeeze (N)"
          series={[
            {
              label: "Contact FEM",
              x: [0, ...tip.press.map((p) => p.depth_mm)],
              y: [0, ...tip.press.map((p) => p.force_n)],
              color: "var(--chart-2)",
            },
          ]}
        />
        <table className="table" aria-label="What the fingertip holds at each squeeze">
          <thead>
            <tr>
              <th>Squeeze</th>
              <th>Slips at</th>
              <th>Twist it holds</th>
              <th>Contact patch radius</th>
              <th>Sinks in</th>
            </tr>
          </thead>
          <tbody>
            {levels.map((level) => (
              <tr key={level.normal_force_n}>
                <td className="mono">{formatNumber(level.normal_force_n)} N</td>
                <td className="mono">{formatNumber(level.half_slip_tangential_force_n)} N</td>
                <td className="mono">{formatNumber(level.twist_capacity_n_mm)} N mm</td>
                <td className="mono">{formatNumber(level.patch_radius_mm)} mm</td>
                <td className="mono">{formatNumber(level.depth_mm)} mm</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">
          Saved as <span className="mono">{tip.fingertip_file}</span>. Now{" "}
          <RobotStepLink capability="robotics.robot_grasp_check" {...(onUse ? { onClick: onUse } : {})}>
            check a grip with this fingertip
          </RobotStepLink>
          : it reads this file, so it takes no further solve.
        </p>
        <div className="row">
          <Button
            variant="tertiary"
            onClick={() =>
              downloadText(
                "fingertip.csv",
                toCsv([
                  { header: "squeeze_n", values: levels.map((l) => l.normal_force_n) },
                  { header: "slip_force_n", values: levels.map((l) => l.half_slip_tangential_force_n) },
                  { header: "twist_n_mm", values: levels.map((l) => l.twist_capacity_n_mm) },
                  { header: "patch_radius_mm", values: levels.map((l) => l.patch_radius_mm) },
                  { header: "depth_mm", values: levels.map((l) => l.depth_mm) },
                ]),
              )
            }
          >
            Download as CSV
          </Button>
          <ReceiptChip sha={tip.receipt_sha256} />
        </div>
        <EpistemicBanner>{tip.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
