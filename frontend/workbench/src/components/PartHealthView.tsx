import { Bar, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
import { type PartHealth } from "../lib/robotics";
import { formatNumber } from "../lib/run";
import { MultiLineChart } from "./MultiLineChart";
import { RobotStepLink } from "./RobotStepLink";

const pct = (v: number) => `${Math.round(v * 100)}%`;
const xyz = (p: number[] | undefined) => (p ? `(${p.map((v) => formatNumber(v)).join(", ")}) mm` : "");

/** The verdict of a part check in a few words, with the badge tone that goes with it. */
export function partHealthVerdict(h: PartHealth): { label: string; tone: Tone } {
  if (h.verdict === "FAIL") return { label: "over its limit", tone: "refused" };
  if (h.verdict === "REFUSED") return { label: "not judged", tone: "unverified" };
  return { label: "within its limits", tone: "ok" };
}

/** How long the part lasts at this run's loads, in steps, in words. */
export function lifeLine(h: PartHealth): { value: string; hint: string } {
  const f = h.fatigue;
  if (f.skipped) return { value: "not estimated", hint: f.skipped };
  const budget = `damage ${f.damage == null ? "beyond 1" : formatNumber(f.damage)} over ${formatNumber(f.service_steps ?? 0)} steps (budget ${formatNumber(f.max_damage ?? 0)})`;
  if (f.below_endurance) return { value: "no damage", hint: `every stress range is below the endurance limit; ${budget}` };
  if (f.steps_to_crack == null) return { value: "fails in one cycle", hint: budget };
  return { value: `${formatNumber(f.steps_to_crack)} steps`, hint: `to a crack, median S-N; ${budget}` };
}

/** control.humanoid_walk with part_health: the user's part on the robot, its stress and fatigue over the walk. */
export function PartHealthView({ health }: { health: PartHealth }) {
  const v = partHealthVerdict(health);
  const { part, peak, evidence, fatigue, limits, gate, loads } = health;
  const life = lifeLine(health);
  const limit = limits.stress_limit_mpa;
  const ratio = evidence.quasi_static_ratio;
  const stopped = gate?.stopped_at;
  return (
    <section className="stack" aria-label="The part mounted on the robot">
      <div className="row">
        <h4 style={{ margin: 0 }}>The part on {health.provenance.mounted_on ?? "the robot"}</h4>
        <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
        {stopped ? <StatusBadge tone="fallback">stopped the walk</StatusBadge> : null}
      </div>
      <p className="muted" style={{ margin: 0 }}>
        {part.material.name}, {formatNumber(part.mass_kg * 1000)} g, held at {part.mount_faces.join(", ")}
        {part.carried_mass_kg > 0 ? `, carrying ${formatNumber(part.carried_mass_kg)} kg on ${part.tool_faces.join(", ")}` : ""}.
        Its stress comes from the motion of its link at every control step: its own inertia and weight, and the carried
        mass, on a {part.analysis_cell_type.toUpperCase()} mesh of {formatNumber(part.dofs)} degrees of freedom.
      </p>
      {health.reasons.length > 0 ? (
        <ul className="stack" style={{ margin: 0, paddingLeft: 18 }}>
          {health.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      ) : null}
      <Bar
        label="Peak von Mises"
        value={peak.von_mises_mpa}
        max={Math.max(limits.allowable_von_mises_mpa, peak.von_mises_mpa) * 1.1}
        display={`${formatNumber(peak.von_mises_mpa)} MPa`}
        tone={peak.utilisation > 1 ? "bad" : peak.utilisation > 0.8 ? "warn" : "ok"}
        marker={{ at: limit, label: `limit ${formatNumber(limit)} MPa (allowable / ${formatNumber(limits.safety_factor)})` }}
      />
      <div className="grid grid-3">
        <Card>
          <Stat
            label="Peak stress"
            value={<span className="mono">{`${pct(peak.utilisation)} of its limit`}</span>}
            hint={`${formatNumber(peak.von_mises_mpa)} MPa at ${formatNumber(peak.time_s)} s, at ${xyz(peak.xyz_mm)}; limit ${formatNumber(limits.allowable_von_mises_mpa)} MPa over a safety factor of ${formatNumber(limits.safety_factor)}`}
          />
        </Card>
        <Card>
          <Stat label="Fatigue life" value={<span className="mono">{life.value}</span>} hint={life.hint} />
        </Card>
        <Card>
          <Stat
            label="Loads on the part"
            value={<span className="mono">{`${formatNumber(loads.peak_specific_force_g)} g`}</span>}
            hint={`peak specific force; up to ${formatNumber(loads.peak_angular_acceleration_rad_s2)} rad/s² of angular acceleration; 95% of the load varies below ${formatNumber(loads.load_band_hz)} Hz`}
          />
        </Card>
        <Card>
          <Stat
            label="Quasi-static check"
            value={<span className="mono">{ratio == null ? "–" : `${formatNumber(ratio)}×`}</span>}
            hint={`first natural frequency ${part.first_frequency_hz == null ? "not computed" : `${formatNumber(part.first_frequency_hz)} Hz`} over the load band; at least ${formatNumber(evidence.quasi_static_required)}× needed, or the part would ring`}
          />
        </Card>
        <Card>
          <Stat
            label="Stress jump at the hotspot"
            value={<span className="mono">{pct(evidence.stress_jump_rel)}</span>}
            hint={`between the ${evidence.cells_at_hotspot} cells that meet there; above ${pct(evidence.stress_jump_tolerance)} the mesh is too coarse or the corner is singular`}
          />
        </Card>
        <Card>
          <Stat
            label="Step gate"
            value={stopped ? `stopped at ${formatNumber(stopped.time_s)} s` : gate?.stop_when_overstressed ? "watched every step" : "reported only"}
            hint={
              stopped
                ? stopped.reason
                : `${gate?.nodes_watched ?? 0} nodes checked at ${gate?.steps_observed ?? 0} control steps; the robot stands if the part goes over its limit before a lift-off`
            }
          />
        </Card>
      </div>
      <MultiLineChart
        ariaLabel="Von Mises stress at the hotspot of the part over the walk, with its limit"
        x={peak.series_time_s}
        xLabel="Time (s)"
        yLabel="Von Mises at the hotspot (MPa)"
        series={[{ label: "Hotspot", y: peak.series_von_mises_mpa, color: "var(--chart-2)" }]}
        refs={[{ y: limit, label: "limit", color: "var(--danger)" }]}
      />
      {fatigue.skipped ? null : (
        <p className="muted" style={{ margin: 0 }}>
          This life repeats one and the same walk.{" "}
          <RobotStepLink capability="robotics.part_life">See how long the part lasts when every walk differs</RobotStepLink>.
        </p>
      )}
      {health.warnings.length > 0 ? (
        <ul className="muted stack" style={{ margin: 0, paddingLeft: 18 }} aria-label="Warnings about the part check">
          {health.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      ) : null}
      <div className="row">
        <ReceiptChip sha={health.receipt_sha256} />
        {fatigue.material.source ? <span className="muted">S-N law: {fatigue.material.source}</span> : null}
      </div>
      <EpistemicBanner>
        {health.scope} Energy bound: {evidence.certificate}. Claim: {health.claim_level}.
      </EpistemicBanner>
    </section>
  );
}
