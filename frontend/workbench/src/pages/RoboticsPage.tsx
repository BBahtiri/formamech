import { useSearchParams } from "react-router-dom";
import { CapabilityTool } from "../components/CapabilityTool";
import {
  ArmView,
  MpcView,
  RolloutView,
  SlipView,
  isArmRun,
  isCoupledRollout,
  isMpcResult,
  WrenchTraceView,
  isSlipSweep,
  isWrenchTrace,
} from "../components/ControllerResults";
import {
  RobotGripView,
  RobotImportView,
  RobotMountView,
  RobotMpcView,
  RobotPoseView,
  RobotReachView,
} from "../components/RobotResults";
import { SafetyExplorer } from "../components/SafetyExplorer";
import { SelfCheckView } from "../components/SelfCheckResults";
import { isSelfCheck } from "../lib/selfCheck";
import { isRobotGrip, isRobotImport, isRobotMount, isRobotMpc, isRobotPose, isRobotReach } from "../lib/robotics";
import { FlexiblePartView, PartStiffnessView, RobotExportView, Ros2PackageView } from "../components/RobotExportResults";
import { JointDrivesFitView, JointExcitationView, SimulatedJointLogView } from "../components/JointDriveResults";
import { isJointDrivesFit, isJointExcitation, isSimulatedJointLog } from "../lib/jointDrives";
import { SoftRobotCards } from "../components/SoftRobotCards";
import { ContactCheckView, EffectiveMassView, PadDesignView } from "../components/ContactSafetyResults";
import { isContactCheck, isEffectiveMass, isPadDesign } from "../lib/contactSafety";
import { isFlexiblePart, isPartStiffness, isRobotExport, isRos2Package } from "../lib/robotExports";
import { Tabs } from "../kit";
import { PageView } from "./PageView";

const CONTROLLERS = [
  { id: "robot", label: "Your robot", detail: "Import a URDF or MJCF robot and run the same controllers on it." },
  { id: "mpc", label: "Track a target (MPC)", detail: "A real-time planner behind the safety filter." },
  { id: "arm", label: "Steer a tendon arm", detail: "Closed-loop shape control around an obstacle." },
  { id: "slip", label: "Tactile slip", detail: "How far a gripper pad can be sheared before it slips." },
  {
    id: "drift",
    label: "Material drift",
    detail: "A soft finger notices its material changing, measures itself again and re-qualifies its safety filter.",
  },
  { id: "cosim", label: "Co-simulate (Newton)", detail: "Press a tool into an elastic object with the reaction fed back." },
  { id: "import", label: "Import a simulator log", detail: "Bring contact forces from MuJoCo, Newton or ROS 2 into the project." },
] as const;

type ControllerId = (typeof CONTROLLERS)[number]["id"];

function Controllers() {
  const [params, setParams] = useSearchParams();
  const requested = params.get("controller");
  const id: ControllerId = CONTROLLERS.some((c) => c.id === requested) ? (requested as ControllerId) : "robot";
  const current = CONTROLLERS.find((c) => c.id === id) ?? CONTROLLERS[0];
  return (
    <section className="stack">
      <h2>Controllers</h2>
      <Tabs
        label="Controllers"
        tabs={CONTROLLERS}
        value={id}
        onChange={(next) => setParams({ controller: next }, { replace: true })}
      >
      <p className="muted">{current.detail}</p>

      {id === "robot" ? <YourRobot /> : null}

      {id === "mpc" ? (
        <CapabilityTool
          capability="control.mpc_track"
          title="Model-predictive control with the safety filter"
          intro={
            <>
              The planner chooses the command by optimising over the next moments with a model that assumes a nominal
              mass or friction, and the plant has the actual one. The wall is at 1.0, so the default target of 1.2 is
              beyond it: watch the controller drive through the wall without the filter and stop at it with the filter.
              Pick a target below 1.0 to see plain tracking.
            </>
          }
          initial={{
            scenario: "block_wall",
            target_position: 1.2,
            true_uncertainty: 1.0,
            steps: 80,
            horizon: 12,
            safety_filter: true,
            compare_unfiltered: true,
          }}
          runLabel="Run the controller"
          view={(r) => (isMpcResult(r) ? <MpcView result={r} /> : null)}
        />
      ) : null}

      {id === "arm" ? (
        <CapabilityTool
          capability="control.steer_tendon_arm_clik"
          title="Steer a tendon-driven arm"
          intro={
            <>
              Uses the same Cosserat arm as the tendon analysis on the Analysis page. With no target given it aims at the
              tip of a pose the arm can reach (tendon tensions 5, 2, 0, 0 N). The sphere below sits on the arm&apos;s
              natural path, so the controller has to bend around it. Each update solves the arm several times, so this
              runs as a background job and takes about a minute.
            </>
          }
          initial={{
            length_mm: 180,
            num_disks: 4,
            youngs_modulus_mpa: 58000,
            poisson_ratio: 0.33,
            outer_radius_mm: 1.1,
            inner_radius_mm: 0,
            start_tensions_n: [0.5, 0.5, 0, 0],
            max_tension_n: 15,
            iterations: 10,
            tolerance_mm: 1,
            obstacle_center_mm: [23, 6, 105],
            obstacle_radius_mm: 9,
            safety_filter: true,
            safety_margin_mm: 0.5,
            max_clearance_loss_per_step: 0.5,
          }}
          runLabel="Steer the arm"
          view={(r) => (isArmRun(r) ? <ArmView run={r} /> : null)}
        />
      ) : null}

      {id === "slip" ? (
        <CapabilityTool
          capability="control.tactile_slip_sweep"
          title="Shear a tactile pad until it slips"
          intro={
            <>
              Presses a probe into the elastomer pad of the tactile contact analysis and shears it in steps, solving the
              contact each time. It reports the shear at which the first taxel reaches the friction limit, which is the
              number a grasp controller needs to keep a safe margin. One solve per step.
            </>
          }
          initial={{
            youngs_modulus_mpa: 0.25,
            poisson_ratio: 0.48,
            friction_mu: 0.65,
            probe_x_mm: 9,
            probe_y_mm: 12,
            depth_mm: 0.6,
            indenter_radius_mm: 4,
            shear_max_mm: 1.2,
            steps: 7,
          }}
          runLabel="Sweep the shear"
          view={(r) => (isSlipSweep(r) ? <SlipView sweep={r} /> : null)}
        />
      ) : null}

      {id === "drift" ? (
        <CapabilityTool
          capability="control.soft_finger_self_check"
          title="Let a soft finger notice its own material drift"
          intro={
            <>
              A soft finger grasps over and over behind the adaptive safety filter. Part way through, its material
              changes: a jam overstretches it and leaves Mullins softening (the law the Rate-dependent response analysis
              solves in 3D), a cut takes some of its stiffness, or it ages. The finger watches the energy balance of its own
              model and, when it no longer adds up, lets go, measures itself with a gentle excitation that stays below the
              deflection it has already reached, re-fits its stiffness and damping and re-qualifies the filter before it
              grasps again. The same run without self-awareness is shown alongside. The finger is simulated, and the new
              state is written to the project as not verified. Takes a few seconds.
            </>
          }
          initial={{
            drift: "cut",
            severity: 0.3,
            drift_start_s: 9,
            duration_s: 24,
            deflection_limit_mm: 20,
            grasp_deflection_mm: 15,
            compare_unaware: true,
          }}
          runLabel="Run the self-check"
          view={(r) => (isSelfCheck(r) ? <SelfCheckView result={r} /> : null)}
        />
      ) : null}

      {id === "cosim" ? (
        <CapabilityTool
          capability="robotics.rollout_newton"
          title="Couple a tool to an elastic object"
          intro={
            <>
              A sphere presses an elastic object and the contact force is fed back to the tool. The run compares the
              one-way case, where the tool ignores the object, with the two-way case, where the object pushes back, over
              several push depths at once. The scene is a built-in test lattice, or with the scene set to project part,
              the 3D mesh of this project: clamped at its bottom, pressed from above on its upward-facing surface. A part
              needs its Young&apos;s modulus typed in, because the mesh does not store the material, and a tetrahedral mesh
              from the Geometry page. The built-in stand-in answers in seconds. Choose the Newton backend for an elastic
              solid: it needs the optional newton and warp-lang packages and the formamech-newton plugin, runs about five
              environment-steps a second on a CPU, and suits soft parts (pads, grippers) because it steps explicitly: a stiff
              or finely meshed part is refused with the number of steps it would need. It stays stable only while the
              deepest push is shallower than the element size.
            </>
          }
          initial={{
            backend: "builtin",
            scene: "lattice",
            batch_size: 8,
            steps: 120,
            depth_spread: 0.5,
          }}
          runLabel="Run the co-simulation"
          view={(r) => (isCoupledRollout(r) ? <RolloutView rollout={r} /> : null)}
        />
      ) : null}

      {id === "import" ? (
        <CapabilityTool
          capability="robotics.import_wrench_trace"
          title="Import a contact-wrench log"
          intro={
            <>
              A CSV or JSON file with the columns t, fx, fy, fz and optionally tx, ty, tz, as logged by MuJoCo, Newton,
              Genesis or ROS 2. Forces are in N. Torques are converted to N mm, so tell it the log&apos;s unit: the default
              multiplier of 1000 is for N m. The file is hashed, so the log you analysed can be told apart later.
            </>
          }
          example={{ kind: "wrench_trace", field: "input_path" }}
          initial={{ source_simulator: "mujoco", body_name: "end_effector", torque_unit_scale_to_n_mm: 1000 }}
          runLabel="Import the log"
          view={(r) => (isWrenchTrace(r) ? <WrenchTraceView trace={r} /> : null)}
        />
      ) : null}
      </Tabs>
    </section>
  );
}

/** The same planner, filters and IK as the built-in plants, on a robot the user brings. */
function YourRobot() {
  return (
    <div className="stack">
      <CapabilityTool
        capability="robotics.import_robot"
        title="1. Import the robot"
        intro={
          <>
            Upload a URDF or MuJoCo MJCF file with the file picker, or keep the built-in six-joint demo arm. The robot is
            saved in the project with a hash, and every step below works on that saved robot. Anything FormaMech cannot
            model faithfully (a floating base, ball joints, included files) is refused with the reason, and what it leaves
            out (mimic joints, transmissions, tendons) is listed after the import.
          </>
        }
        initial={{ builtin: "demo_arm_6dof" }}
        runLabel="Import the robot"
        view={(r) => (isRobotImport(r) ? <RobotImportView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.robot_pose"
        title="2. Check a pose and a payload"
        intro={
          <>
            Joint positions in degrees (mm for sliders), in joint order. It shows where the tool is, whether each joint is
            in range, how close the pose is to a singularity, the torque each joint needs to hold the arm and payload still,
            and the heaviest payload the arm can hold at this pose.
          </>
        }
        initial={{ joint_positions: [0, 45, -100, 0, -35, 0], payload_kg: 2 }}
        runLabel="Check the pose"
        view={(r) => (isRobotPose(r) ? <RobotPoseView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.design_joint_excitation"
        title="3. Plan a run that reveals the drives"
        intro={
          <>
            A robot file holds rigid joints at best; real drives add friction that changes with speed, the inertia of the
            motor behind its gearbox, and a gearbox that winds up under torque. This plans a run of each joint, inside its
            limits, that tells those apart, and writes it as a CSV for the robot&apos;s own position controller. Name the
            joints whose gearbox stiffness you want under unload: they are centred where gravity hardly loads them, so
            their torque crosses zero, where free play and the softest stiffness show.
          </>
        }
        initial={{ unload_joints: ["shoulder_lift"], period_s: 8, periods: 2 }}
        runLabel="Plan the run"
        view={(r) => (isJointExcitation(r) ? <JointExcitationView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.simulate_joint_log"
        title="4. Try it in simulation first (optional)"
        intro={
          <>
            Runs the planned trajectory on this robot with drives whose values are known (made-up example drives, with a
            harmonic drive on the joints named, or a drives file) and writes the log a real run would give, sensor noise
            included. Fitting that log in the next step shows how close the fit comes before you spend time on the robot.
            It steps every drive through the whole run, so it runs as a background job of about 40 seconds.
          </>
        }
        initial={{ harmonic_drive_joints: ["shoulder_lift"] }}
        runLabel="Simulate the log"
        view={(r) => (isSimulatedJointLog(r) ? <SimulatedJointLogView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.identify_joint_drives"
        title="5. Fit the drives from a log"
        intro={
          <>
            Upload the log of the planned run (a CSV with time_s, q_ and tau_ columns per joint, and motor_ columns where
            a motor encoder is logged), or keep the simulated one. Each joint gets its rotor inertia and friction, and its
            gearbox stiffness where the motor side is logged, with a spread, and a verdict that says whether the log fixes
            them. Identified joints are written into the robot, so the pose check, MPC and the exports below use them.
          </>
        }
        initial={{ apply_to_robot: true }}
        runLabel="Fit the drives"
        view={(r) => (isJointDrivesFit(r) ? <JointDrivesFitView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.part_interface_stiffness"
        title="6. Measure how stiff your part is (optional)"
        intro={
          <>
            A linear FEM of the part from the Geometry page: the faces its design brief clamps hold it, and the loaded faces
            move as one rigid interface in each of six directions. You get the 6x6 stiffness and six springs at the
            part&apos;s elastic centre, which the mount and the exports below can carry into MuJoCo and Isaac. Material from
            the brief unless you give one.
          </>
        }
        initial={{}}
        runLabel="Measure the stiffness"
        view={(r) => (isPartStiffness(r) ? <PartStiffnessView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.reduce_flexible_part"
        title="7. Make your part a flexible body (optional)"
        intro={
          <>
            Six springs say how stiff the part is, not at what frequency it rings or how its mass moves when it does. This
            reduces the same mesh to its two interfaces (the brief&apos;s held faces as the mount, the loaded faces as the
            tool) and the normal modes below a cutoff frequency in Hz, and checks each frequency against the full mesh. Set
            the cutoff above what your drives and contacts excite. If the modes allowed are not enough, it says so and gives
            the full mesh&apos;s frequencies instead. The export in step 12 writes the body for Simscape Multibody.
          </>
        }
        initial={{ cutoff_hz: 1000, tolerance: 0.01, max_modes: 40 }}
        runLabel="Reduce the part"
        view={(r) => (isFlexiblePart(r) ? <FlexiblePartView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.mount_part_on_robot"
        title="8. Mount your part on the robot"
        intro={
          <>
            Uses the 3D mesh of this project from the Geometry page: its exact volume, mass, centre of mass and inertia at
            the density of the design brief&apos;s material, or the density you give here (steel about 7850, aluminium 2700,
            PLA 1240 kg/m³), fixed to the tool link unless you name another. The pose check and the controllers then carry the part as a rigid payload. Switch on compliant to
            record the springs from step 6 for the exports.
          </>
        }
        initial={{ offset_mm: [0, 0, 0], rpy_deg: [0, 0, 0], compliant: false }}
        runLabel="Mount the part"
        view={(r) => (isRobotMount(r) ? <RobotMountView result={r} /> : null)}
      />
      <CapabilityTool
        capability="control.robot_reach_clik"
        title="9. Reach a target around an obstacle"
        intro={
          <>
            The closed-loop IK controller of the tendon arm, on this robot&apos;s exact Jacobian and inside its joint limits.
            The sphere below sits where the demo arm would swing through on its way to the target: switch the safety
            filter off to watch it pass through the sphere, and on to watch it go around. Kinematic only.
          </>
        }
        initial={{
          start_joint_positions: [0, 30, -60, 0, 30, 0],
          target_mm: [400, 300, 300],
          obstacle_center_mm: [475, 215, 308],
          obstacle_radius_mm: 60,
          safety_filter: true,
          safety_margin_mm: 5,
        }}
        runLabel="Reach the target"
        view={(r) => (isRobotReach(r) ? <RobotReachView run={r} /> : null)}
      />
      <CapabilityTool
        capability="control.robot_mpc_track"
        title="10. Drive it with MPC behind the safety filter"
        intro={
          <>
            Torque MPC on the robot&apos;s rigid-body dynamics, within the joints&apos; effort limits. In the example the
            controller thinks the tool carries nothing while it carries 4 kg, so the arm sags as it swings over a table at
            150 mm. The filter only knows the payload is between 0 and 4 kg, and keeps the arm off the table; the run
            without the filter is shown alongside. It rolls the robot forward for every candidate torque, so it runs as a
            background job of about 20 seconds.
          </>
        }
        initial={{
          start_joint_positions: [-60, 45, -100, 0, -35, 0],
          target_joint_positions: [60, 45, -100, 0, -35, 0],
          payload_range_kg: [0, 4],
          true_payload_kg: 4,
          assumed_payload_kg: 0,
          floor_z_mm: 150,
          safety_filter: true,
          safety_margin_mm: 5,
          steps: 100,
        }}
        runLabel="Run the controller"
        view={(r) => (isRobotMpc(r) ? <RobotMpcView run={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.robot_grasp_check"
        title="11. Check a grip"
        intro={
          <>
            Two or more points on the robot&apos;s links touch an object: two fingertips, or both hands around a box. Each
            squeezes towards the object with the grip force (N) and they share its weight and acceleration. You get how
            close each contact is to slipping, the smallest squeeze that holds, and the joint torques for the grip at this
            pose. Switch on tactile to solve the worst contact as a soft pad with the contact FEM (up to 11 solves, about
            ten seconds): it shows how much of the contact already slips before the grip lets go. The pad material can come
            from the design brief of the part on the Geometry page. The example is a two-finger gripper on the demo
            arm: two contacts 40 mm either side of the tool tip around a 0.5 kg ball. For a humanoid, name its left and
            right hand links.
          </>
        }
        initial={{
          joint_positions: [0, 45, -100, 0, -35, 0],
          contacts: [
            { link: "tool_tip", point_mm: [0, 40, 0] },
            { link: "tool_tip", point_mm: [0, -40, 0] },
          ],
          object_mass_kg: 0.5,
          grasp_force_n: 20,
          friction_mu: 0.6,
          object_radius_mm: 30,
          safety_factor: 1.5,
          tactile: false,
          pad_youngs_modulus_mpa: 2,
          pad_poisson_ratio: 0.48,
        }}
        runLabel="Check the grip"
        view={(r) => (isRobotGrip(r) ? <RobotGripView grip={r} /> : null)}
      />
      <CapabilityTool
        capability="export.robot_model"
        title="12. Export the robot to MuJoCo, Isaac and ROS"
        intro={
          <>
            Writes the robot with your part on it as URDF, MJCF and OpenUSD with physics: full inertias, joint limits,
            effort limits and the part&apos;s surface mesh. A part mounted as compliant hangs on its six springs in MJCF and
            USD. The URDF and MJCF files are read back and their dynamics compared with the robot here. Switch on part only
            to export just the part, held by a fixed mount, for your own scene. Switch on flexible to add the flexible body
            from step 7 as matrices and a MATLAB script for Simscape Multibody.
          </>
        }
        initial={{ formats: ["urdf", "mjcf", "usd"], part_only: false, flexible: false, damping_ratio: 0.05 }}
        runLabel="Export"
        view={(r) => (isRobotExport(r) ? <RobotExportView result={r} /> : null)}
      />
      <CapabilityTool
        capability="export.ros2_robot_safety_package"
        title="13. Generate a ROS 2 safety node"
        intro={
          <>
            A ROS 2 package with a node between your controller and the robot driver: it keeps every joint target inside
            the limits above, less a margin, and within each joint&apos;s speed limit, and holds the last safe target when
            commands or joint states stop. Kinematic limits only; it is not a certified safety function.
          </>
        }
        initial={{ control_rate_hz: 250, margin_fraction: 0.02 }}
        runLabel="Generate the package"
        view={(r) => (isRos2Package(r) ? <Ros2PackageView result={r} /> : null)}
      />
      <h3 id="contact-with-a-person">Contact with a person (ISO 10218-2 pre-check)</h3>
      <CapabilityTool
        capability="robotics.robot_effective_mass"
        title="14. The robot's effective mass at the tool"
        intro={
          <>
            The mass a person would feel if the tool hit them: from the robot&apos;s rigid-body model with your part on it,
            at the joint positions you give, along the direction the tool moves (robot base frame, down by default). A
            payload adds to it. Joints are taken as free, so brakes and controller stiffness are not counted.
          </>
        }
        initial={{ joint_positions: [0, 45, -100, 0, -35, 0], contact_direction: [0, 0, -1], payload_kg: 0 }}
        runLabel="Compute the effective mass"
        view={(r) => (isEffectiveMass(r) ? <EffectiveMassView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.contact_pressure_check"
        title="15. Pre-check the force and pressure on a person"
        intro={
          <>
            Takes your part&apos;s contact face (the face its design brief loads, unless you name one) as rigid, with the
            radius of its edges and any pad, and presses it into each body region&apos;s soft layer on its spring with
            contact FEM, the way a measuring device is pressed. For each body region it compares the collision at your
            speed, and clamping at your clamping force, with the limits you enter, zone by zone (the face, each pair of
            edges, the corners), and gives the highest speed that stays within them. FormaMech ships no body-region
            values: add each region the tool may touch with its force and pressure limits, effective mass, spring
            constant and soft layer, and where they come from (the standard you work to, your risk assessment). The
            robot&apos;s effective mass comes from step 14 unless you type one. One solve per region, a few minutes each,
            as a background job.
          </>
        }
        initial={{
          body_regions: [],
          speed_mm_s: 250,
          joint_positions: [0, 45, -100, 0, -35, 0],
          edge_radius_mm: 0.5,
        }}
        runLabel="Run the pre-check"
        view={(r) => (isContactCheck(r) ? <ContactCheckView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.contact_pad_redesign"
        title="16. Find the least change that passes"
        intro={
          <>
            Tries changes to the contact face of step 15, least change first: rounder edges, then a compliant pad over
            the face, thin and stiff first, then softer, then thicker. Each change is solved first on the body region that
            failed worst, and only a change that passes there is tried on the others. A pad that passes is written as a
            STEP file to bond onto the face; rounder edges are a radius to set in your CAD. Run step 15 again on the
            changed tool before you measure.
          </>
        }
        initial={{ edge_radii_mm: [1, 2, 3, 5], moduli_mpa: [5, 2, 1], thicknesses_mm: [3, 5, 8], max_candidates: 8 }}
        runLabel="Search a change"
        view={(r) => (isPadDesign(r) ? <PadDesignView result={r} /> : null)}
      />
    </div>
  );
}

/** Robotics hub: soft-robot physics, then controllers, then the contact safety filter on its own. */
export function RoboticsPage() {
  return (
    <PageView
      pageId="robotics"
      lead={
        <>
          <section className="stack">
            <h2>Soft-robot physics</h2>
            <p className="muted">
              Actuators, tendon arms and tactile fingers are analyses like any other: they use the material and
              geometry of this project. Each card opens the Analysis page ready on that physics.
            </p>
            <SoftRobotCards />
          </section>
          <Controllers />
          <section className="stack">
            <h2>Safety filter on its own</h2>
            <SafetyExplorer />
          </section>
        </>
      }
    />
  );
}
