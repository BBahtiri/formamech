import { api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import type { ControllerCode } from "../lib/robotExports";
import { formatNumber } from "../lib/run";
import { RobotStepLink } from "./RobotStepLink";

/** After a stand or walk that got there: on to its controller as C code. */
export function ControllerCodeLink({ controller }: { controller: { file: string; next_step: string } | undefined }) {
  if (!controller) return null;
  return (
    <p className="muted" style={{ margin: 0 }}>
      The robot got there, so its controller is kept in <span className="mono">{controller.file}</span>.{" "}
      <RobotStepLink capability={controller.next_step}>Get it as C code for the robot</RobotStepLink>.
    </p>
  );
}

/** export.humanoid_controller_c99: does the C code do what was tested, is it fast enough, and what to do with it. */
export function ControllerCodeView({ result }: { result: ControllerCode }) {
  const { checks } = result;
  const root = `${result.output_dir}/${result.package}`;
  const held = result.held_joints.length;
  const heldAt = new Map<string, string[]>();
  for (const j of result.held_joints) {
    const at = `${formatNumber(j.position)} ${j.unit}`;
    heldAt.set(at, [...(heldAt.get(at) ?? []), j.joint]);
  }
  const what = result.motion === "walk" ? "Walking" : "Balance";
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>
            {what} controller of {result.robot} as C code
          </h3>
          <StatusBadge tone={checks.compiled ? "ok" : "unverified"}>
            {checks.compiled ? "same torques as the tested run" : "not compiled here"}
          </StatusBadge>
          {checks.compiled && checks.mujoco ? (
            <StatusBadge tone={checks.mujoco.passed ? "ok" : "fallback"}>
              {checks.mujoco.passed ? "gets there in MuJoCo too" : "does not get there in MuJoCo"}
            </StatusBadge>
          ) : null}
          <StatusBadge tone="unverified">not run on a robot</StatusBadge>
        </div>
        {checks.compiled ? null : <p style={{ margin: 0 }}>The folder is written, but {checks.reason}.</p>}
        <div className="grid grid-3">
          {checks.compiled ? (
            <>
              <Stat
                label="C code in charge, FormaMech's floor"
                value={checks.native.text}
                hint={`torques within ${formatNumber(checks.native.max_torque_difference_nm)} N m of the tested controller's`}
              />
              {checks.mujoco ? (
                <Stat
                  label="C code in charge, MuJoCo"
                  value={checks.mujoco.text}
                  hint={
                    checks.mujoco.fault
                      ? `it switched off: ${checks.mujoco.fault}`
                      : `at most ${formatNumber(checks.mujoco.path_gap_mm)} mm from the run on FormaMech's floor`
                  }
                />
              ) : null}
              <Stat
                label="Time per control step"
                value={`${formatNumber(checks.step_time_ms.mean)} ms of ${formatNumber(checks.step_time_ms.available)} ms`}
                hint={`99 of 100 within ${formatNumber(checks.step_time_ms.p99)} ms, longest ${formatNumber(checks.step_time_ms.max)} ms, on this computer (${checks.machine})`}
              />
              <Stat label="Memory" value={`${formatNumber(checks.memory_bytes / 1024)} kB`} hint="fixed, no heap" />
            </>
          ) : (
            <Stat label="Tested in simulation" value={result.python.text} hint="with the Python controller" />
          )}
          <Stat
            label="Motors"
            value={result.joints.length}
            hint={`a torque each, every ${formatNumber(result.control_period_s * 1000)} ms`}
          />
          {result.part ? (
            <Stat
              label="Your part's stress limit"
              value={`kept below ${formatNumber(result.part.held_mpa)} MPa`}
              hint={`${
                checks.compiled && checks.native.peak_part_share !== undefined
                  ? `it planned for at most ${Math.round(100 * checks.native.peak_part_share)}% of the limit of ${formatNumber(result.part.limit_mpa)} MPa`
                  : `the part's limit is ${formatNumber(result.part.limit_mpa)} MPa`
              }; ${result.part.material}${result.part.carried_kg > 0 ? `, carrying ${formatNumber(result.part.carried_kg)} kg` : ""}`}
            />
          ) : null}
        </div>
        <p style={{ margin: 0 }}>
          The folder is <span className="mono">{root}</span>. Run its test on the robot&apos;s own computer first. It says
          whether the torques are the same there and how long a step takes:
        </p>
        <pre className="mono" style={{ margin: 0 }}>
          {`cmake -S . -B build && cmake --build build\ncd build && ctest --verbose`}
        </pre>
        <p style={{ margin: 0 }}>
          In a ROS 2 workspace the folder is a package. Its README has the lines to call from your control loop.
        </p>
        <table className="table" aria-label="Motors in the order of the C code">
          <thead>
            <tr>
              <th>No.</th>
              <th>Joint</th>
              <th>Start position</th>
              <th>Effort limit</th>
            </tr>
          </thead>
          <tbody>
            {result.joints.map((j) => (
              <tr key={j.name}>
                <td className="mono">{j.index}</td>
                <td className="mono">{j.name}</td>
                <td className="mono">{`${formatNumber(Number(j.start.toFixed(3)))} ${j.unit}`}</td>
                <td className="mono">{`${formatNumber(j.effort_limit)} ${j.effort_unit}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {held ? (
          <div>
            <p style={{ margin: 0 }}>
              The tested run held {held === 1 ? "one joint" : `${held} joints`} still. Hold {held === 1 ? "it" : "them"} there on
              the robot too, with position control:
            </p>
            <ul style={{ margin: 0 }}>
              {[...heldAt].map(([at, joints]) => (
                <li key={at}>
                  at {at}: <span className="mono">{joints.join(", ")}</span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        <details>
          <summary>Files in the folder</summary>
          <ul style={{ margin: 0 }}>
            {result.files.map((f) => (
              <li key={f.path} className="row">
                <span className="mono">{f.path}</span>
                <Button
                  variant="tertiary"
                  aria-label={`Download ${f.path}`}
                  onClick={() => void api.downloadArtifact(`${result.output_dir}/${f.path}`)}
                >
                  Download
                </Button>
              </li>
            ))}
          </ul>
        </details>
        <div>
          <p style={{ margin: 0 }}>Not tested:</p>
          <ul style={{ margin: 0 }}>
            {result.not_tested.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
        <div className="row">
          <ReceiptChip sha={result.manifest_sha256} />
        </div>
        <EpistemicBanner>
          The C code was compared with the tested controller in simulation. Masses, inertias and limits come from the robot
          file, which FormaMech has not checked against the real robot.
        </EpistemicBanner>
      </div>
    </Card>
  );
}
