import { api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import {
  FORMAT_LABEL,
  type PartStiffness,
  type RobotExport,
  type Ros2Package,
  stiffnessUnit,
} from "../lib/robotExports";
import { formatNumber } from "../lib/run";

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
        <p className="muted">Next: mount the part with “compliant” on in step 7, then export the robot or the part alone in step 11.</p>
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
                      <span className="muted">surface for drawing and contact</span>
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
    const k = j.kind === "prismatic" ? 1000 : DEG;
    const unit = j.kind === "prismatic" ? "mm" : "deg";
    return `${formatNumber(j.lower * k)} to ${formatNumber(j.upper * k)} ${unit}, margin ${formatNumber(j.margin * k)} ${unit}`;
  };
  const speed = (j: Ros2Package["joints"][number]) =>
    j.kind === "prismatic" ? `${formatNumber(j.max_velocity * 1000)} mm/s` : `${formatNumber(j.max_velocity * DEG)} deg/s`;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>
            ROS 2 package <span className="mono">{result.package}</span>
          </h3>
          <StatusBadge tone="unverified">guard logic tested, not run on ROS here</StatusBadge>
        </div>
        <div className="grid grid-3">
          <Stat label="Control rate" value={`${formatNumber(result.control_rate_hz)} Hz`} />
          <Stat label="Joints guarded" value={result.joints.length} />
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
            </tr>
          </thead>
          <tbody>
            {result.joints.map((j) => (
              <tr key={j.name}>
                <td className="mono">{j.name}</td>
                <td className="mono">{range(j)}</td>
                <td className="mono">{speed(j)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">
          Targets in on <span className="mono">{result.topics.command_in}</span>, safe targets out on{" "}
          <span className="mono">{result.topics.command_out}</span>, the remaining margin on{" "}
          <span className="mono">{result.topics.limit_margin}</span>. Without fresh joint states or commands the node holds the last
          safe target.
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
