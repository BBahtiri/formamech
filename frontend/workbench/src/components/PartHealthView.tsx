import { Bar, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge, type Tone } from "../kit";
import type { ArmPartGate, HumanoidPartGate, PartHealth, PartPace } from "../lib/robotics";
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

/** What the part's life counts: an arm's moves there and back, a walk's steps, or stands like this one. */
function counted(f: PartHealth["fatigue"]): { what: string; life: number | null | undefined; service: number } {
  if (f.cycle !== undefined) return { what: "moves", life: f.cycles_to_crack, service: f.service_cycles ?? 0 };
  if (f.service_runs !== undefined) return { what: "runs like this", life: f.runs_to_crack, service: f.service_runs };
  return { what: "steps", life: f.steps_to_crack, service: f.service_steps ?? 0 };
}

/** How long the part lasts at this run's loads, in steps of a walk or moves of an arm, in words. */
export function lifeLine(h: PartHealth): { value: string; hint: string } {
  const f = h.fatigue;
  if (f.skipped) return { value: "not estimated", hint: f.skipped };
  const { what, life, service } = counted(f);
  const budget = `damage ${f.damage == null ? "beyond 1" : formatNumber(f.damage)} over ${formatNumber(service)} ${what}${f.cycle === undefined ? "" : " there and back"} (budget ${formatNumber(f.max_damage ?? 0)})`;
  if (f.below_endurance) return { value: "no damage", hint: `every stress range is below the endurance limit; ${budget}` };
  if (life == null) return { value: "fails in one cycle", hint: budget };
  // An S-N law says nothing that far out: the digits of a life like 1e+40 would only look exact.
  const shown = life > 1e12 ? `more than ${formatNumber(1e12)}` : formatNumber(life);
  return { value: `${shown} ${what}`, hint: `to a crack, median S-N; ${budget}` };
}

/** The part at rest: what no controller and no slower motion can take off it. */
function StandingCard({ standing }: { standing: PartHealth["standing"] }) {
  const at = Object.entries(standing ?? {});
  if (at.length === 0) return null;
  return (
    <Card>
      <Stat
        label="Standing still"
        value={<span className="mono">{`${pct(Math.max(...at.map(([, share]) => share)))} of its limit`}</span>}
        hint={`${at.map(([where, share]) => `${pct(share)} ${where}`).join(", ")}: what the weight alone does, however slowly the robot moves`}
      />
    </Card>
  );
}

/** What the balance controller did to keep the part below its limit, and how the run went without that. */
function ControllerCard({ gate }: { gate: HumanoidPartGate }) {
  const kept = gate.controller;
  if (!kept) {
    return (
      <Card>
        <Stat label="Limit in the controller" value="only watched" hint="this run's controller does not know the part: switch hold_in_controller on" />
      </Card>
    );
  }
  const { without } = kept;
  const ended =
    without == null || without.completed
      ? ""
      : without.steps_completed === undefined
        ? " and the robot fell"
        : `, and the walk ended after ${without.steps_completed} ${without.steps_completed === 1 ? "step" : "steps"}`;
  return (
    <Card>
      <Stat
        label="Limit in the controller"
        value={<span className="mono">{`${pct(gate.peak_utilisation)} with it${without ? `, ${pct(without.peak_utilisation)} without` : ""}`}</span>}
        hint={`peak stress over the limit${ended}. It keeps what it plans below ${formatNumber(kept.held_mpa)} MPa and ${
          kept.held_back_share > 0 ? `changed the motion in ${formatNumber(100 * kept.held_back_share)}% of the control steps` : "never had to change the motion"
        }${kept.gave_way_share > 0 ? `; in ${formatNumber(100 * kept.gave_way_share)}% it gave way to the balance` : ""}. The rest of the limit is for landings, pushes and vibration`}
      />
    </Card>
  );
}

/** The pace that the part survives, when the walk that was asked for took it over its limit. */
function PaceCard({ pace }: { pace: PartPace }) {
  const asked = pace.tried[0];
  const last = pace.tried[pace.tried.length - 1];
  if (!asked || !last) return null;
  const found = pace.times_longer !== null;
  const speed = (t: typeof asked) => `${formatNumber(t.speed_mm_s)} mm/s`;
  return (
    <Card>
      <Stat
        label="Pace the part survives"
        value={<span className="mono">{found ? speed(last) : "none tried"}</span>}
        hint={
          found
            ? `steps that last ${formatNumber(last.times_longer)} times as long as you asked for. At ${speed(asked)} a landing took the part to ${pct(asked.peak_utilisation)} of its limit`
            : `${pct(asked.peak_utilisation)} of its limit as asked, ${pct(last.peak_utilisation)} with steps ${formatNumber(last.times_longer)} times as long: carry less, stiffen the part or take shorter steps`
        }
      />
    </Card>
  );
}

function HumanoidGateCards({ health, gate }: { health: PartHealth; gate: HumanoidPartGate }) {
  const stopped = gate.stopped_at;
  return (
    <>
      <ControllerCard gate={gate} />
      {gate.pace ? <PaceCard pace={gate.pace} /> : null}
      <StandingCard standing={health.standing} />
      {gate.kind === "walk" ? (
        <Card>
          <Stat
            label="Step gate"
            value={stopped ? `stopped at ${formatNumber(stopped.time_s)} s` : gate.stop_when_overstressed ? "watched every step" : "reported only"}
            hint={
              stopped
                ? stopped.reason
                : `${gate.nodes_watched} nodes checked at ${gate.steps_observed} control steps; the robot stands if the part goes over its limit before a lift-off`
            }
          />
        </Card>
      ) : null}
    </>
  );
}

/** What the filter did for the part on an arm, what the pose alone costs it, and how long the move takes for it. */
function ArmGateCards({ health, gate, jointsAlone }: { health: PartHealth; gate: ArmPartGate; jointsAlone?: number | undefined }) {
  const bare = gate.unfiltered_peak_utilisation;
  const forPart = gate.move_time_for_part_s;
  return (
    <>
      <Card>
        {gate.kind === "filter" ? (
          <Stat
            label="Filter for the part"
            value={<span className="mono">{`${pct(gate.peak_utilisation)} with it${bare == null ? "" : `, ${pct(bare)} without`}`}</span>}
            hint={`peak stress over the limit. It keeps the part below ${formatNumber(gate.held_mpa ?? 0)} MPa, checked at ${gate.nodes_watched} nodes; the rest is for following errors and vibration`}
          />
        ) : (
          <Stat label="Filter for the part" value="only watched" hint="this run's filter did not hold the part below its limit: use filter_type fast with hold_in_filter on" />
        )}
      </Card>
      <StandingCard standing={health.standing} />
      {gate.kind === "filter" ? (
        <Card>
          <Stat
            label="Fastest move the part survives"
            value={forPart == null ? "none this way" : <span className="mono">{`${formatNumber(forPart)} s`}</span>}
            hint={
              forPart == null
                ? "somewhere on the way the part is over what the filter keeps even at rest: carry less, take another way or stiffen the part"
                : `straight from start to target${jointsAlone === undefined ? "" : `; ${formatNumber(jointsAlone)} s if only the joints counted`}. The robot was driven this way`
            }
          />
        </Card>
      ) : null}
    </>
  );
}

/**
 * The user's part on the robot, its stress and fatigue over a run with part_health: a stand or a walk
 * (control.humanoid_stand, control.humanoid_walk) or an arm's move (control.robot_mpc_track).
 */
export function PartHealthView({ health, jointsAlone }: { health: PartHealth; /** Seconds the move takes at the joints' own pace. */ jointsAlone?: number | undefined }) {
  const v = partHealthVerdict(health);
  const { part, peak, evidence, fatigue, limits, gate, loads } = health;
  const life = lifeLine(health);
  const limit = limits.stress_limit_mpa;
  const humanoid = gate !== null && (gate.kind === "stand" || gate.kind === "walk") ? gate : null;
  const arm = gate !== null && (gate.kind === "filter" || gate.kind === "none") ? gate : null;
  const kept = arm?.held_mpa ?? humanoid?.controller?.held_mpa;
  return (
    <section className="stack" aria-label="The part mounted on the robot">
      <div className="row">
        <h4 style={{ margin: 0 }}>The part on {health.provenance.mounted_on ?? "the robot"}</h4>
        <StatusBadge tone={v.tone}>{v.label}</StatusBadge>
        {humanoid?.stopped_at ? <StatusBadge tone="fallback">stopped the walk</StatusBadge> : null}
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
            hint={`${formatNumber(peak.von_mises_mpa)} MPa at ${formatNumber(peak.time_s)} s${humanoid?.peak_during ? `, in ${humanoid.peak_during}` : ""}, at ${xyz(peak.xyz_mm)}; limit ${formatNumber(limits.allowable_von_mises_mpa)} MPa over a safety factor of ${formatNumber(limits.safety_factor)}`}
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
            label="Its own vibration"
            value={<span className="mono">{part.first_frequency_hz == null ? "unknown" : `${formatNumber(part.first_frequency_hz)} Hz`}</span>}
            hint={`counted in the stress, with ${formatNumber(100 * evidence.vibration_damping)}% damping (assumed). On a slightly softer mount with half of it, the peak would be ${formatNumber(evidence.on_a_softer_mount_mpa)} MPa; if that differs by more than ${pct(evidence.softer_mount_tolerance)}, the stress is not judged`}
          />
        </Card>
        <Card>
          <Stat
            label="Stress jump at the hotspot"
            value={<span className="mono">{pct(evidence.stress_jump_rel)}</span>}
            hint={`between the ${evidence.cells_at_hotspot} cells that meet there; above ${pct(evidence.stress_jump_tolerance)} the mesh is too coarse or the corner is singular`}
          />
        </Card>
        {arm ? <ArmGateCards health={health} gate={arm} jointsAlone={jointsAlone} /> : null}
        {humanoid ? <HumanoidGateCards health={health} gate={humanoid} /> : null}
      </div>
      <MultiLineChart
        ariaLabel={`Von Mises stress at the hotspot of the part over the ${arm ? "move" : humanoid?.kind === "stand" ? "stand" : "walk"}, with its limit`}
        x={peak.series_time_s}
        xLabel="Time (s)"
        yLabel="Von Mises at the hotspot (MPa)"
        series={[{ label: "Hotspot", y: peak.series_von_mises_mpa, color: "var(--chart-2)" }]}
        refs={[
          { y: limit, label: "limit", color: "var(--danger)" },
          ...(kept != null ? [{ y: kept, label: arm ? "filter keeps" : "controller keeps", color: "var(--success)" }] : []),
        ]}
      />
      {fatigue.skipped ? null : (
        <p className="muted" style={{ margin: 0 }}>
          This life repeats one and the same {arm ? "move" : humanoid?.kind === "stand" ? "stand" : "walk"}.{" "}
          {arm ? null : (
            <>
              <RobotStepLink capability="robotics.part_life">See how long the part lasts when every walk differs</RobotStepLink>, or{" "}
            </>
          )}
          <RobotStepLink capability="robotics.part_life_used">{arm ? "Add this run to what the part has been through" : "add this run to what the part has been through"}</RobotStepLink>.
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
