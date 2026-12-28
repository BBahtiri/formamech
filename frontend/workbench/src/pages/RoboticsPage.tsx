import { useEffect, useMemo, useState } from "react";
import { useLocation, useSearchParams } from "react-router-dom";
import { CapabilityTool } from "../components/CapabilityTool";
import { ContactLogSteps } from "../components/ContactLogSteps";
import {
  ArmView,
  MpcView,
  RolloutView,
  SlipView,
  isArmRun,
  isCoupledRollout,
  isMpcResult,
  isSlipSweep,
} from "../components/ControllerResults";
import {
  RobotGripView,
  RobotImportView,
  RobotMountView,
  RobotMpcView,
  RobotPoseView,
  RobotReachView,
} from "../components/RobotResults";
import { RobotCard } from "../components/RobotCard";
import { SafetyExplorer } from "../components/SafetyExplorer";
import { SelfCheckView } from "../components/SelfCheckResults";
import { isSelfCheck } from "../lib/selfCheck";
import { HumanoidStandView } from "../components/HumanoidStandView";
import { HumanoidWalkView } from "../components/HumanoidWalkView";
import { FingertipPadView } from "../components/FingertipPadView";
import { SolePadView } from "../components/SolePadView";
import { isFingertipPad, isHumanoidStand, isHumanoidWalk, isRobotGrip, isSolePad, isRobotImport, isRobotMount, isRobotMpc, isRobotPose, isRobotReach } from "../lib/robotics";
import { FlexiblePartView, PartStiffnessView, RobotExportView, Ros2PackageView } from "../components/RobotExportResults";
import { ControllerCodeView } from "../components/ControllerCodeView";
import { JointDrivesFitView, JointExcitationView, SimulatedJointLogView } from "../components/JointDriveResults";
import { isJointDrivesFit, isJointExcitation, isSimulatedJointLog } from "../lib/jointDrives";
import { MotorHeatView, MotorThermalFitView, WarmUpLogView } from "../components/MotorHeatResults";
import { useRobotStatus } from "../lib/queries";
import { EVIDENCE, isRobotEvidence, requirementsOf } from "../lib/robotEvidence";
import { countLog, isRunBand } from "../lib/runBand";
import { useLatestResult } from "../lib/stiffness";
import { isMotorHeat, isMotorThermalFit, isWarmUpLog } from "../lib/motorHeat";
import { PartLifeView } from "../components/PartLifeView";
import { isPartLife, lookAtWorst } from "../lib/partLife";
import { PartLifeUsedView } from "../components/PartLifeUsedView";
import { countAgain, isPartLifeUsed } from "../lib/partLifeUsed";
import { RobotEvidenceView } from "../components/RobotEvidenceView";
import { RunBandView } from "../components/RunBandView";
import { WorkingLimitsView } from "../components/WorkingLimitsView";
import { isWorkingLimits, lookAtEdge } from "../lib/workingLimits";
import { SoftRobotCards } from "../components/SoftRobotCards";
import { ContactCheckView, EffectiveMassView, PadDesignView } from "../components/ContactSafetyResults";
import { isContactCheck, isEffectiveMass, isPadDesign } from "../lib/contactSafety";
import { isControllerCode, isFlexiblePart, isPartStiffness, isRobotExport, isRos2Package } from "../lib/robotExports";
import { Tabs } from "../kit";
import { type FormPatch, RobotSelectionProvider, useRobotSelection } from "../lib/robotSelection";
import { scrollToGroup } from "../lib/scrollToGroup";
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
  { id: "import", label: "Check a contact log", detail: "Did the contact slip or the tool jam? Read it off a force log from a robot test, MuJoCo, Newton or ROS 2." },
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

      {id === "import" ? <ContactLogSteps /> : null}
      </Tabs>
    </section>
  );
}

/** The same planner, filters and IK as the built-in plants, on a robot the user brings. */
function YourRobot() {
  return (
    <RobotSelectionProvider>
      <YourRobotSteps />
    </RobotSelectionProvider>
  );
}

function YourRobotSteps() {
  const sel = useRobotSelection();
  const holds = sel?.patchFor(false);
  const grip = sel?.patchFor(true);
  const { hash, key } = useLocation();
  const [rest, setRest] = useState<FormPatch | null>(null);
  const [counted, setCounted] = useState<FormPatch | null>(null);
  const [tip, setTip] = useState<FormPatch | null>(null);
  const [walk, setWalk] = useState<FormPatch | null>(null);
  const [drive, setDrive] = useState<FormPatch | null>(null);
  // Links from a result or another page name the group of steps they mean (#motor-heat).
  useEffect(() => scrollToGroup(hash.slice(1)), [hash, key]);
  return (
    <div className="stack">
      <RobotCard />
      <CapabilityTool
        capability="robotics.import_robot"
        title="1. Import the robot"
        intro={
          <>
            Upload a URDF or MuJoCo MJCF file with the file picker, or keep the built-in six-joint demo arm (or pick the
            demo biped to try steps 14 and 15). The robot is
            saved in the project with a hash, and every step below works on that saved robot. Its meshes are saved for the
            3D view, where you can pick a hand or fingertip for the grip check or a joint to hold still. Anything FormaMech cannot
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
        patches={[holds]}
        title="2. Check a pose and a payload"
        intro={
          <>
            Joint positions in degrees (mm for sliders), in joint order. It shows where the tool is, whether each joint is
            in range, how close the pose is to a singularity, the torque each joint needs to hold the arm and payload still,
            and the heaviest payload the arm can hold at this pose. With joint friction in the robot (from its file or
            fitted in step 5), also the torque to start moving and the heaviest payload it can start to lift.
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
            them. Identified joints are written into the robot, and their friction then acts in the pose check, the MPC
            and its safety filter, the humanoid stand and walk, and the exports below.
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
            the full mesh&apos;s frequencies instead. The export in step 16 writes the body for Simscape Multibody.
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
        patches={[holds]}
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
        patches={[holds, drive]}
        title="10. Drive it with MPC behind the safety filter"
        intro={
          <>
            Torque MPC on the robot&apos;s rigid-body dynamics, within the joints&apos; effort limits. In the example the
            arm swings over a table at 150 mm, carrying 4 kg the controller does not know of, and something that sticks
            out of the table is in its way. The filter lifts the arm over it; the run without the filter is shown
            alongside. If the robot has joint friction, it holds each joint until the torque breaks it loose; the
            controller pushes against it unless you switch the compensation off. The fast filter
            needs about 2 ms a step: it is the one you can put on the robot, and the run saves it for the ROS 2 node.
            The rollout filter simulates the robot ahead for every candidate torque, payload and friction: more careful,
            but far too slow for a real controller. Switch on the part check to keep the part you mounted in step 8 within
            its own stress limit, whatever payload of the range it carries: the robot takes the fastest move that the part
            survives, the fast filter holds back anything harder and brakes only as hard as the part takes, and you get the
            part&apos;s peak stress and its life over the moves you give. That uses the part&apos;s design brief and one FEM
            solve. Runs as a background job of 10 to 60 seconds.
          </>
        }
        initial={{
          start_joint_positions: [-60, 45, -100, 0, -35, 0],
          target_joint_positions: [60, 45, -100, 0, -35, 0],
          payload_range_kg: [0, 4],
          true_payload_kg: 4,
          assumed_payload_kg: 0,
          floor_z_mm: 150,
          keep_out_center_mm: [560, 0, 120],
          keep_out_radius_mm: 90,
          safety_filter: true,
          filter_type: "fast",
          safety_margin_mm: 5,
          part_health: false,
        }}
        runLabel="Run the controller"
        view={(r) => (isRobotMpc(r) ? <RobotMpcView run={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.fingertip_pad"
        title="11. Put your own soft fingertip on it (optional)"
        intro={
          <>
            A soft fingertip starts to slip at its edge well before friction alone says it should. This presses an object
            into the part of this project, flat or domed, and drags it sideways until half the contact slips, at three
            squeezes. The design brief on the Geometry page says the rest: the faces it holds sit on the finger, the face it
            loads touches the object, and its material is the rubber. The result is saved beside the robot, and step 12 grips
            with it. Mesh the part with quadratic tetrahedra, fine where it touches and coarse elsewhere: 2000 nodes take
            about a minute, 4000 are the most.
          </>
        }
        initial={{ object_radius_mm: 30, squeeze_force_n: 20, friction_mu: 0.6 }}
        runLabel="Measure the fingertip"
        view={(r) =>
          isFingertipPad(r) ? (
            <FingertipPadView
              tip={r}
              onUse={() =>
                setTip((p) => ({
                  version: (p?.version ?? 0) + 1,
                  apply: (form) => ({
                    ...form,
                    own_fingertip: true,
                    tactile: false,
                    friction_mu: r.friction_mu,
                    object_radius_mm: r.object_radius_mm,
                  }),
                }))
              }
            />
          ) : null
        }
      />
      <CapabilityTool
        capability="robotics.robot_grasp_check"
        patches={[grip, tip]}
        title="12. Check a grip"
        intro={
          <>
            Two or more points on the robot&apos;s links touch an object: two fingertips, or both hands around a box. Each
            squeezes towards the object with the grip force (N) and they share its weight and acceleration. You get how
            close each contact is to slipping, the smallest squeeze that holds, and the joint torques for the grip at this
            pose. Switch on tactile to solve the worst contact as a soft pad with the contact FEM (up to 11 solves, about
            ten seconds): it shows how much of the contact already slips before the grip lets go. That is a flat built-in
            pad; to check your own fingertip from step 11 instead, switch on that one, and the smallest squeeze your pads
            hold at comes with it. The example is a two-finger gripper on the demo arm: two contacts 40 mm either side of
            the tool tip around a 0.5 kg ball. For a humanoid, name its left and right hand links.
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
        capability="robotics.sole_pad"
        title="13. Give the feet soft soles"
        intro={
          <>
            Optional, for a humanoid: a pad of rubber or foam bonded under each foot. The contact FEM presses the patch of
            sole around one contact point at four depths and fits how hard it pushes back; a thin pad of nearly
            incompressible rubber is several times stiffer than its modulus alone suggests, because it cannot bulge. The law
            is saved beside the robot, and steps 14 and 15 stand and walk on it when you switch on soft soles. The pad&apos;s
            material can come from the design brief. Spends 4 FEM solves, about 15 to 30 seconds.
          </>
        }
        initial={{ thickness_mm: 6, youngs_modulus_mpa: 3, poisson_ratio: 0.45, damping_ratio: 0.3 }}
        runLabel="Measure the soles"
        view={(r) => (isSolePad(r) ? <SolePadView sole={r} /> : null)}
      />
      <CapabilityTool
        capability="control.humanoid_stand"
        patches={[holds]}
        title="14. Stand a humanoid on its own feet"
        intro={
          <>
            For a humanoid: import the built-in demo biped in step 1, or a G1 or H1 with fix floating base on. Its pelvis
            gets its six degrees of freedom back and its feet stand on a floor with friction, at their collision spheres or
            boxes. A whole-body balance controller keeps the centre of mass over the feet within the joints&apos; effort
            limits while a push of 100 N for 0.1 s hits the pelvis; the same robot with every joint held stiff runs
            alongside, so you see what the controller buys. Only the legs move unless you hold or free joints. Switch on
            the MuJoCo check to run the controller on MuJoCo&apos;s floor too. Switch on the part check to see what the push
            does to the part you mounted in step 8, and to give the controller the part&apos;s stress limit. It runs faster
            than real time, as a background job of a few seconds.
          </>
        }
        initial={{
          duration_s: 2,
          push: { force_n: [100, 0, 0], start_s: 0.5, duration_s: 0.1 },
          friction_mu: 0.8,
          compare_stiff_hold: true,
          mujoco_check: false,
          part_health: false,
        }}
        runLabel="Stand it up"
        view={(r) => (isHumanoidStand(r) ? <HumanoidStandView stand={r} /> : null)}
      />
      <CapabilityTool
        capability="control.humanoid_walk"
        patches={[holds, walk]}
        title="15. Walk a humanoid"
        intro={
          <>
            The same humanoid as in step 14 takes a few steps forward on a flat floor. The legs bend a little first, then a
            footstep plan and a centre-of-mass path from ZMP preview control drive the whole-body balance controller, which
            steers the capture point and swings each foot in turn. Before every lift-off a step gate checks that the stance
            foot alone can still steer the robot; if it cannot, the robot keeps both feet down and stands instead of
            falling. Add a payload to walk with a load in the hand. Switch on the MuJoCo check to walk on MuJoCo&apos;s floor
            too and compare. Switch on sensors to see what the robot&apos;s own IMU, encoders and ankle force sensors tell it
            about where it is, and to save them as a ROS 2 bag. Switch on the part check to follow the part you mounted in
            step 8 through the walk: its stress at every control step from its own motion and its fatigue life over the
            service steps you give (this walk repeated; step 25 takes walks that differ). When landings would take the part over its stress limit, the robot takes the same steps
            more slowly until the part survives them. The check takes the faces that hold the part and its material from the
            part&apos;s design brief and spends one FEM solve. The walk runs faster than real time, as a background job of a
            few seconds, plus the time of that solve.
          </>
        }
        initial={{
          steps: 4,
          step_length_mm: 60,
          single_support_s: 0.6,
          double_support_s: 0.2,
          swing_height_mm: 40,
          friction_mu: 0.8,
          mujoco_check: false,
          sensors: false,
          part_health: false,
        }}
        runLabel="Walk it"
        view={(r) => (isHumanoidWalk(r) ? <HumanoidWalkView walk={r} /> : null)}
      />
      <CapabilityTool
        capability="export.robot_model"
        title="16. Export the robot to MuJoCo, Isaac and ROS"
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
        title="17. Generate a ROS 2 safety node"
        intro={
          <>
            A ROS 2 package with a node between your controller and the robot driver. It runs the fast filter you tested
            in step 10, from the same file: joint limits, floor, keep-out sphere, the robot&apos;s own links and, if the
            run had the part check on, your part&apos;s stress limit. Without
            such a run it knows the joint limits and the links only. It brakes when commands or joint states stop. It is
            not a certified safety function.
          </>
        }
        initial={{ tested_filter: true }}
        runLabel="Generate the package"
        view={(r) => (isRos2Package(r) ? <Ros2PackageView result={r} /> : null)}
      />
      <CapabilityTool
        capability="export.humanoid_controller_c99"
        title="18. Get the humanoid's controller as C code"
        intro={
          <>
            Takes the last stand or walk of step 14 or 15 that got there and writes its controller as C code for the
            robot&apos;s computer: joint positions, speeds and the base&apos;s motion in, a torque for every motor out. The C
            code is compared with the tested controller at every control step, then drives the simulated robot through the
            same run by itself. If the run had the part check on, the C code keeps your part below its stress limit too.
            The folder builds with CMake or in a ROS 2 workspace. Your robot has to supply the base&apos;s position, tilt
            and speed from its own estimator.
          </>
        }
        initial={{ mujoco_check: false }}
        runLabel="Write the C code"
        view={(r) => (isControllerCode(r) ? <ControllerCodeView result={r} /> : null)}
      />
      <h3 id="contact-with-a-person">Contact with a person (ISO 10218-2 pre-check)</h3>
      <CapabilityTool
        capability="robotics.robot_effective_mass"
        title="19. The robot's effective mass at the tool"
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
        title="20. Pre-check the force and pressure on a person"
        intro={
          <>
            Takes your part&apos;s contact face (the face its design brief loads, unless you name one) as rigid, with the
            radius of its edges and any pad, and presses it into each body region&apos;s soft layer on its spring with
            contact FEM, the way a measuring device is pressed. For each body region it compares the collision at your
            speed, and clamping at your clamping force, with the limits you enter, zone by zone (the face, each pair of
            edges, the corners), and gives the highest speed that stays within them. FormaMech ships no body-region
            values: add each region the tool may touch with its force and pressure limits, effective mass, spring
            constant and soft layer, and where they come from (the standard you work to, your risk assessment). The
            robot&apos;s effective mass comes from step 19 unless you type one. One solve per region, a few minutes each,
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
        title="21. Find the least change that passes"
        intro={
          <>
            Tries changes to the contact face of step 20, least change first: rounder edges, then a compliant pad over
            the face, thin and stiff first, then softer, then thicker. Each change is solved first on the body region that
            failed worst, and only a change that passes there is tried on the others. A pad that passes is written as a
            STEP file to bond onto the face; rounder edges are a radius to set in your CAD. Run step 20 again on the
            changed tool before you measure.
          </>
        }
        initial={{ edge_radii_mm: [1, 2, 3, 5], moduli_mpa: [5, 2, 1], thicknesses_mm: [3, 5, 8], max_candidates: 8 }}
        runLabel="Search a change"
        view={(r) => (isPadDesign(r) ? <PadDesignView result={r} /> : null)}
      />
      <h3 id="motor-heat">Motor heat: how long can it keep going?</h3>
      <CapabilityTool
        capability="robotics.motor_heat"
        patches={[rest]}
        title="22. Repeat a run until a motor gets too hot"
        intro={
          <>
            A joint that is strong enough for a move can still overheat when the robot repeats it for a shift. This takes
            the last run of step 10, 14 or 15 (a walk repeats one steady stride), or a joint log of the real robot, and
            follows the winding of every motor: which one reaches its limit first and after how long, what each settles at,
            and the shortest rest per cycle that keeps the robot going. Enter your motors from their datasheets once; they
            are kept in the project. Until then made-up motors show how the check works, and it gives no verdict. The
            friction of the drives you fitted in step 5 heats the motors too.
          </>
        }
        initial={{ ambient_c: 25, margin_k: 10, rest_s: 0, example_motors: true }}
        runLabel="Check the motors"
        view={(r) =>
          isMotorHeat(r) ? (
            <MotorHeatView
              result={r}
              onUseRest={(rest_s) => setRest((p) => ({ version: (p?.version ?? 0) + 1, apply: (form) => ({ ...form, rest_s }) }))}
            />
          ) : null
        }
      />
      <CapabilityTool
        capability="robotics.simulate_motor_temperature_log"
        title="23. Try the temperature fit in simulation (optional)"
        intro={
          <>
            Datasheet values hold for a bare motor on a test flange; inside your robot it sheds heat through the joint
            around it. A warm-up log of the robot tells how well. This writes the log such a warm-up would give, with
            motors whose values are known: the last run, there and back, in blocks with pauses, then a cool-down. Fit it in
            the next step to see how close the fit comes, and use it as the template for the log you record.
          </>
        }
        initial={{ work_min: 40, cool_min: 20, block_s: 240, pause_s: 60, ambient_c: 25 }}
        runLabel="Simulate the warm-up"
        view={(r) => (isWarmUpLog(r) ? <WarmUpLogView result={r} /> : null)}
      />
      <CapabilityTool
        capability="robotics.identify_motor_thermal"
        title="24. Fit the motors to a warm-up log"
        intro={
          <>
            Upload a log of the robot warming up and cooling down (a CSV with time_s, q_ and tau_ columns per joint,
            winding_ or housing_ temperatures in °C and ambient_c, over ten minutes or more), or keep the simulated one.
            Each motor gets the heat capacities of its winding and housing and how well heat leaves them, with a spread,
            and a verdict that says whether the log fixes them. Values fitted to a real log replace the datasheet&apos;s in
            step 22; those of a simulated log do not.
          </>
        }
        initial={{}}
        runLabel="Fit the motors"
        view={(r) => (isMotorThermalFit(r) ? <MotorThermalFitView result={r} /> : null)}
      />
      <h3 id="part-life">Life of your part: how many steps does it last?</h3>
      <CapabilityTool
        capability="robotics.part_life"
        patches={[holds]}
        title="25. Walk many times, never twice the same"
        intro={
          <>
            Step 15 counts what one walk does to the part you mounted in step 8 and repeats it. A real robot carries more
            one time and less the next, takes longer and shorter steps, and gets pushed. Give the ranges it will see, and
            it walks as many times as you ask, each time with its own payload, steps, pace and push. You get the steps
            until a crack starts with a likely range, what wears the part most, and the hardest walk ready to look at in
            step 15. The faces that hold the part, its material and its S-N curve come from the part&apos;s design brief. It
            spends one or two FEM solves and a few seconds per walk, as a background job.
          </>
        }
        initial={{
          walks: 24,
          payload_kg: [0, 1],
          step_length_mm: [40, 80],
          single_support_s: [0.5, 0.7],
          push: { force_n: 50, duration_s: 0.1 },
        }}
        runLabel="Walk many times"
        view={(r) =>
          isPartLife(r) ? <PartLifeView result={r} onLookAtWorst={() => setWalk((last) => lookAtWorst(r, last))} /> : null
        }
      />
      <CapabilityTool
        capability="robotics.part_life_used"
        patches={[counted]}
        title="26. Keep count while the robot works"
        intro={
          <>
            Step 25 says how long the part should last. This counts what it has been through. Add a joint log of the real
            robot (a CSV with time_s and q_ columns, and the IMU of its base if it stands on legs; no torques needed), or
            keep the last simulated run, and say how often the robot did it. The part on the robot then has a record: how
            much of its life is used, how many hours are left at this work, and how sure that is. Log at a few hundred
            samples a second, or shocks fall between two of them. It spends one FEM solve per log.
          </>
        }
        initial={{ action: "add" }}
        runLabel="Update the record"
        view={(r) =>
          isPartLifeUsed(r) ? (
            <PartLifeUsedView key={r.receipt_sha256} result={r} onCountAgain={(entry) => setCounted((last) => countAgain(entry, last))} />
          ) : null
        }
      />
      <CapabilityTool
        capability="robotics.working_limits"
        patches={[holds]}
        title="27. Find how heavy and how fast it can work"
        intro={
          <>
            The steps above check one move or one walk with one payload. This looks for the edge. For an arm it takes the
            move you drove last, or the target you give, and finds the shortest time it can take with each payload: until a
            joint is at its top speed or out of torque, a motor gets too hot when the move repeats for ever, the part you
            mounted reaches its stress limit, or the payload slips in the grip you checked last. Three points of the edge
            are then driven in a simulation. A humanoid walks in longer and longer steps until it falls or meets a limit.
            What your project does not know yet, such as the motors&apos; heat values, is listed with the step that gives
            it. Seconds for a move, a minute or so for a humanoid, and one FEM solve if a part is on the robot.
          </>
        }
        initial={{}}
        runLabel="Find the limits"
        view={(r) =>
          isWorkingLimits(r) ? (
            <WorkingLimitsView
              result={r}
              onLookAt={() => (r.task === "walk" ? setWalk : setDrive)((last) => lookAtEdge(r, last))}
            />
          ) : null
        }
      />
      <CapabilityTool
        capability="robotics.run_band"
        title="28. See how far the real robot may be off, and check its log"
        intro={
          <>
            Every step above simulates one robot, the one in the file. The real one rubs a little more, weighs a little
            less and holds its joints more or less stiffly. This drives your last run with 200 robots that could all be the
            real one and shows how far the tool can leave its path, how likely a joint or your part reaches its limit, and
            what is worth measuring. Once the robot has run, name its joint log (time_s, and q_ and tau_ columns of every
            joint that moved). You see whether it fits, and if not, what explains it best, such as a heavier payload or a
            joint that rubs. For arms on a fixed base. About 2 s for each second of the run.
          </>
        }
        initial={{}}
        runLabel="Try many robots"
        view={(r) => (isRunBand(r) ? <RunBandView key={r.receipt_sha256} result={r} onCount={() => setCounted((last) => countLog(r, last))} /> : null)}
      />
      <RobotEvidenceStep />
    </div>
  );
}

/** The last step: everything above, collected for the person who has to judge the robot. */
function RobotEvidenceStep() {
  const { data: status } = useRobotStatus();
  const file = status?.robot?.file;
  const last = useLatestResult(EVIDENCE, (r) => isRobotEvidence(r) && r.robot.file === file)?.result ?? null;
  const known = isRobotEvidence(last) ? last : null;
  const patches = useMemo(() => [requirementsOf(status, known)], [status, known]);
  return (
    <CapabilityTool
      capability={EVIDENCE}
      patches={patches}
      title="29. Hand the evidence to a safety engineer"
      intro={
        <>
          Whoever judges whether your robot is safe asks of every number where it comes from, what was assumed and what was
          not looked at. This collects it from the steps above: your requirements with the checks that answer them, every
          check with the run behind it, and first of all what speaks against the robot and what is open. Runs that did not
          hold are named too. You get a page to read or print, and a ZIP with the results, the files they were made from
          and their SHA-256. It computes nothing again, assesses no risk and names no clause of a standard. Your
          requirements are kept for the next package.
        </>
      }
      initial={{}}
      runLabel="Collect the evidence"
      view={(r) => (isRobotEvidence(r) ? <RobotEvidenceView key={r.receipt_sha256} result={r} /> : null)}
    />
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
