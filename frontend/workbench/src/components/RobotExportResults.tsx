import { api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import {
  FORMAT_LABEL,
  type FlexiblePart,
  type PartStiffness,
  type RobotExport,
  type Ros2Package,
  stiffnessUnit,
} from "../lib/robotExports";
import { formatNumber } from "../lib/run";
import { RobotStepLink } from "./RobotStepLink";

const vec = (v: number[]) => v.map((x) => formatNumber(x)).join(", ");
const AXES = ["x", "y", "z"];

/** The part's 6x6 interface stiffness and its six springs at the elastic centre. */
export function PartStiffnessView({ result }: { result: PartStiffness }) {
  const s = result.spring_model;
  const held = Object.entries(result.held_faces)
    .map(([tag, comps]) => (comps.length === 3 ? tag : `${tag} (${comps.join("")})`))
    .join(", ");
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Interface stiffness of the part</h3>
          <StatusBadge tone="unverified">numerical, not tested on a rig</StatusBadge>
        </div>
        <p className="muted">
          Held on <span className="mono">{held}</span>, loaded faces <span className="mono">{result.interface_faces.join(", ")}</span> moving as
          one rigid interface. E = <span className="mono">{formatNumber(result.material.youngs_modulus_mpa)} MPa</span>, ν ={" "}
          <span className="mono">{formatNumber(result.material.poisson_ratio)}</span>, {formatNumber(result.n_dofs)} unknowns.
        </p>
        <div className="grid grid-3">
          <Stat label="Elastic centre" value={`${vec(result.elastic_center_mm)} mm`} hint="where the springs act" />
          <Stat
            label="Six-spring model error"
            value={`${formatNumber(100 * s.relative_error)} %`}
            hint="translation-rotation coupling it leaves out"
          />
          <Stat label="Symmetry error" value={formatNumber(result.symmetry_error_rel)} hint="relative, Betti check" />
        </div>
        <table className="table" aria-label="Springs of the part at its elastic centre">
          <thead>
            <tr>
              <th>Spring</th>
              <th>Direction (part frame)</th>
              <th>Stiffness</th>
            </tr>
          </thead>
          <tbody>
            {s.translation_stiffness_n_per_mm.map((k, i) => (
              <tr key={`t${i}`}>
                <td>Slide {AXES[i]}</td>
                <td className="mono">{vec(s.translation_axes[i] ?? [])}</td>
                <td className="mono">{formatNumber(k)} N/mm</td>
              </tr>
            ))}
            {s.rotation_stiffness_n_mm_per_rad.map((k, i) => (
              <tr key={`r${i}`}>
                <td>Hinge {AXES[i]}</td>
                <td className="mono">{vec(s.rotation_axes[i] ?? [])}</td>
                <td className="mono">{formatNumber(k)} N mm/rad</td>
              </tr>
            ))}
          </tbody>
        </table>
        <details>
          <summary>Full 6x6 stiffness about the interface centre ({vec(result.reference_point_mm)} mm)</summary>
          <table className="table" aria-label="6 by 6 interface stiffness">
            <thead>
              <tr>
                <th />
                {result.dof_labels.map((l) => (
                  <th key={l} className="mono">
                    {l}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.stiffness_6x6.map((row, i) => (
                <tr key={result.dof_labels[i]}>
                  <th className="mono">{result.dof_labels[i]}</th>
                  {row.map((v, j) => (
                    <td key={j} className="mono" title={stiffnessUnit(i, j)}>
                      {formatNumber(v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">Translations in mm and rotations in rad; forces in N and moments in N mm. Hover a value for its unit.</p>
        </details>
        <p className="muted">
          Next: <RobotStepLink capability="robotics.mount_part_on_robot">mount the part</RobotStepLink> with “compliant” on, then{" "}
          <RobotStepLink capability="export.robot_model">export the robot or the part alone</RobotStepLink>.
        </p>
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
          <span className="chip mono" title={result.mesh_sha256}>
            mesh {result.mesh_sha256.slice(0, 12)}
          </span>
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

/** The part as a reduced flexible body: its modes against the full mesh and the six-spring model. */
export function FlexiblePartView({ result }: { result: FlexiblePart }) {
  const reduced = result.verdict === "REDUCED";
  const first = result.clamped_modes[0];
  const lumped = result.lumped_frequencies_hz[0];
  const lumpedGap = first && lumped !== undefined ? (lumped - first.frequency_hz) / first.frequency_hz : undefined;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Flexible body of the part</h3>
          <StatusBadge tone={reduced ? "ok" : "refused"}>
            {reduced ? "reduced, checked against the full mesh" : "escalated: not enough modes"}
          </StatusBadge>
          <StatusBadge tone="unverified">numerical, not tested on a rig</StatusBadge>
        </div>
        <p className="muted">
          Mount on <span className="mono">{result.mount_faces.join(", ")}</span>, tool on{" "}
          <span className="mono">{result.tool_faces.join(", ")}</span>, each moving as one rigid interface. E ={" "}
          <span className="mono">{formatNumber(result.material.youngs_modulus_mpa)} MPa</span>, ν ={" "}
          <span className="mono">{formatNumber(result.material.poisson_ratio)}</span>, ρ ={" "}
          <span className="mono">{formatNumber(result.material.density_kg_m3)} kg/m³</span>; {formatNumber(result.n_dofs)} unknowns
          reduced to <span className="mono">{result.size}</span>.
        </p>
        <div className="grid grid-3">
          <Stat label="Modes kept" value={result.n_modes} hint={`plus 12 interface coordinates, up to ${formatNumber(result.cutoff_hz)} Hz`} />
          <Stat
            label="First frequency, mount held"
            value={first ? `${formatNumber(first.frequency_hz)} Hz` : "none below the cutoff"}
            hint={first ? `full mesh ${formatNumber(first.full_frequency_hz)} Hz` : undefined}
          />
          <Stat label="Mass" value={`${formatNumber(result.mass_kg)} kg`} hint={`carried within ${formatNumber(result.rigid_body_mass_error_rel)} (relative)`} />
        </div>
        {!reduced ? (
          <div className="banner" role="alert">
            <span className="eyebrow">Escalated to the full mesh</span>
            <span>
              {result.n_modes} modes were not enough for every frequency below {formatNumber(result.cutoff_hz)} Hz to be within{" "}
              {formatNumber(100 * result.tolerance)} % of the full mesh, so this body is not exported. The full mesh&apos;s
              frequencies are <span className="mono">{vec(result.full_model_frequencies_hz)} Hz</span>. Lower the cutoff or raise
              the number of modes and run it again.
            </span>
          </div>
        ) : null}
        <table className="table" aria-label="Natural frequencies with the mount held">
          <thead>
            <tr>
              <th>Mode</th>
              <th>Reduced body</th>
              <th>Full mesh</th>
              <th>Error</th>
            </tr>
          </thead>
          <tbody>
            {result.clamped_modes.map((m, i) => (
              <tr key={i}>
                <td>{i + 1}</td>
                <td className="mono">{formatNumber(m.frequency_hz)} Hz</td>
                <td className="mono">{formatNumber(m.full_frequency_hz)} Hz</td>
                <td className="mono">{formatNumber(100 * m.relative_error)} %</td>
              </tr>
            ))}
          </tbody>
        </table>
        {lumpedGap !== undefined ? (
          <p className="muted">
            The six-spring model of step 6, with the whole part rigid on its springs, rings first at{" "}
            <span className="mono">{formatNumber(lumped ?? 0)} Hz</span> ({formatNumber(100 * lumpedGap)} % from the reduced
            body) and has six modes in all; the reduced body has {result.clamped_modes.length} below the cutoff.
          </p>
        ) : null}
        {result.notes.length ? (
          <ul className="muted" style={{ margin: 0 }}>
            {result.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        ) : null}
        <p className="muted">
          Next: <RobotStepLink capability="export.robot_model">export the robot or the part alone</RobotStepLink> with “flexible” on,
          for Simscape Multibody.
        </p>
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
          <span className="chip mono" title={result.mesh_sha256}>
            mesh {result.mesh_sha256.slice(0, 12)}
          </span>
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

function checkText(c: RobotExport["checks"][string]): string {
  if (!c.ok) return c.reason ?? "failed";
  if (c.read_back === false) return "not read back here";
  if (c.mass_matrix_max_rel_diff !== undefined) {
    return `mass matrix within ${formatNumber(c.mass_matrix_max_rel_diff)}, gravity torques within ${formatNumber(
      c.gravity_torque_max_rel_diff ?? 0,
    )} (relative)`;
  }
  return `masses and inertias within ${formatNumber(c.mass_properties_max_rel_diff ?? 0)} (relative)`;
}

const FORMAT_OF_FILE: Record<string, string> = { urdf: "urdf", mjcf: "mjcf", usd: "usd" };

/** The exported files, how faithfully each carries the dynamics, and what a format cannot hold. */
export function RobotExportView({ result }: { result: RobotExport }) {
  const c = result.compliance;
  const notes = Object.entries(result.notes).flatMap(([fmt, list]) => list.map((n) => ({ fmt, n })));
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>{result.robot} exported</h3>
          <span className="muted mono">{result.output_dir}</span>
        </div>
        <div className="grid grid-3">
          <Stat label="Moving joints" value={result.dof} />
          <Stat label="Total mass" value={`${formatNumber(result.total_mass_kg)} kg`} hint="robot and part" />
          <Stat label="Part" value={c ? "on six springs" : result.part_surface_exported ? "rigid, with its mesh" : "none or rigid"} />
        </div>
        <table className="table" aria-label="Exported files">
          <thead>
            <tr>
              <th>File</th>
              <th>Check</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {result.files.map((f) => {
              const check = FORMAT_OF_FILE[f.format] ? result.checks[f.format] : undefined;
              return (
                <tr key={f.path}>
                  <td>
                    {FORMAT_LABEL[f.format] ?? f.format}
                    <div className="mono muted" title={f.sha256}>
                      {f.path}
                    </div>
                  </td>
                  <td>
                    {check ? (
                      <span className="row">
                        <StatusBadge tone={!check.ok ? "refused" : check.read_back === false ? "neutral" : "ok"}>
                          {!check.ok ? "failed" : check.read_back === false ? "written" : "read back"}
                        </StatusBadge>
                        <span className="muted">{checkText(check)}</span>
                      </span>
                    ) : (
                      <span className="muted">{f.format === "stl" ? "surface for drawing and contact" : "for Simscape Multibody"}</span>
                    )}
                  </td>
                  <td>
                    <Button variant="tertiary" onClick={() => void api.downloadArtifact(`${result.output_dir}/${f.path}`)}>
                      Download
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {c ? (
          <div className="banner" role="status">
            <span className="eyebrow">Compliant part</span>
            <span>
              The stiffest spring rings at <span className="mono">{formatNumber(c.highest_frequency_hz)} Hz</span>, so the MJCF time step is set to{" "}
              <span className="mono">{formatNumber(1e6 * c.mjcf_timestep_s)} µs</span> for a stable explicit spring. Damping is{" "}
              <span className="mono">{formatNumber(100 * c.damping_ratio)} %</span> of critical. If that step is too small for your
              simulation, mount the part rigid instead.
            </span>
          </div>
        ) : null}
        {result.flexible_part ? (
          <div className="banner" role="status">
            <span className="eyebrow">Flexible part</span>
            <span>
              The part&apos;s reduced flexible body ({result.flexible_part.n_modes} modes up to{" "}
              <span className="mono">{formatNumber(result.flexible_part.cutoff_hz)} Hz</span>, first at{" "}
              <span className="mono">{formatNumber(result.flexible_part.first_frequencies_hz[0] ?? 0)} Hz</span>) is in the CSV
              files and the MATLAB script: in Simscape Multibody, give them to a Reduced Order Flexible Solid with frame 1 on{" "}
              <span className="mono">{result.flexible_part.mount_link}</span>, in place of the rigid part. The URDF, MJCF and USD
              files keep the part rigid or on its springs.
            </span>
          </div>
        ) : null}
        {notes.length ? (
          <div className="stack" style={{ gap: 4 }}>
            <span className="eyebrow">What each format cannot carry</span>
            <ul className="muted" style={{ margin: 0 }}>
              {notes.map(({ fmt, n }) => (
                <li key={`${fmt}-${n}`}>
                  <span className="mono">{fmt.toUpperCase()}</span>: {n}
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        <div className="row">
          <ReceiptChip sha={result.manifest_sha256} />
          <span className="chip mono" title={result.model_sha256}>
            robot {result.model_sha256.slice(0, 12)}
          </span>
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

const DEG = 180 / Math.PI;

/** The generated ROS 2 package: the limits its node enforces, its topics and its files. */
export function Ros2PackageView({ result }: { result: Ros2Package }) {
  const range = (j: Ros2Package["joints"][number]) => {
    if (j.lower === null || j.upper === null) return "unlimited";
    const k = j.kind === "slide" ? 1000 : DEG;
    const unit = j.kind === "slide" ? "mm" : "deg";
    return `${formatNumber(j.lower * k)} to ${formatNumber(j.upper * k)} ${unit}, margin ${formatNumber(j.margin * k)} ${unit}`;
  };
  const rate = (j: Ros2Package["joints"][number], value: number, per: string) =>
    j.kind === "slide" ? `${formatNumber(value * 1000)} mm/${per}` : `${formatNumber(value * DEG)} deg/${per}`;
  const tested = result.tested_in;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>
            ROS 2 package <span className="mono">{result.package}</span>
          </h3>
          <StatusBadge tone={tested ? "ok" : "unverified"}>
            {tested ? "the filter you tested in simulation" : "filter not tested in a run"}
          </StatusBadge>
          <StatusBadge tone="unverified">not run on ROS here</StatusBadge>
        </div>
        <div>
          <p style={{ margin: 0 }}>The node keeps:</p>
          <ul style={{ margin: 0 }}>
            {result.keeps.map((k) => (
              <li key={k}>{k}</li>
            ))}
          </ul>
        </div>
        {tested ? null : (
          <p style={{ margin: 0 }}>
            It knows nothing of a floor or an area to keep out of. To add them,{" "}
            <RobotStepLink capability="control.robot_mpc_track">drive the robot with the fast filter</RobotStepLink> and
            generate the package again: the node then runs the filter you saw working.
          </p>
        )}
        <div className="grid grid-3">
          <Stat label="Control rate" value={`${formatNumber(result.control_rate_hz)} Hz`} />
          {tested && tested.closest_mm !== null ? (
            <Stat
              label="Closest in the test"
              value={`${formatNumber(tested.closest_mm)} mm`}
              hint={`with ${tested.payload_range_kg.map((v) => formatNumber(v)).join(" to ")} kg at the tool; ${tested.acted ? "the filter changed the move" : "the filter had nothing to do"}`}
            />
          ) : (
            <Stat label="Joints guarded" value={result.joints.length} />
          )}
          <Stat label="Files" value={result.files.length} hint={result.output_dir} />
        </div>
        <pre className="mono" style={{ margin: 0 }}>
          {`colcon build --packages-select ${result.package}\nros2 launch ${result.package} safety.launch.py`}
        </pre>
        <table className="table" aria-label="Limits the node enforces">
          <thead>
            <tr>
              <th>Joint</th>
              <th>Position limits</th>
              <th>Speed limit</th>
              <th>Acceleration limit</th>
            </tr>
          </thead>
          <tbody>
            {result.joints.map((j) => (
              <tr key={j.name}>
                <td className="mono">{j.name}</td>
                <td className="mono">{range(j)}</td>
                <td className="mono">{rate(j, j.max_velocity, "s")}</td>
                <td className="mono">{rate(j, j.max_acceleration, "s²")}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">
          Targets in on <span className="mono">{result.topics.command_in}</span>, safe targets out on{" "}
          <span className="mono">{result.topics.command_out}</span>, the remaining margin on{" "}
          <span className="mono">{result.topics.limit_margin}</span>. Without fresh joint states or commands, or when the robot
          does not follow, the node brakes and holds.
        </p>
        <details>
          <summary>Files of the package</summary>
          <ul style={{ margin: 0 }}>
            {result.files.map((f) => (
              <li key={f.path} className="row">
                <span className="mono">{f.path}</span>
                <Button variant="tertiary" onClick={() => void api.downloadArtifact(`${result.output_dir}/${f.path}`)}>
                  Download
                </Button>
              </li>
            ))}
          </ul>
        </details>
        <div className="row">
          <ReceiptChip sha={result.manifest_sha256} />
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
