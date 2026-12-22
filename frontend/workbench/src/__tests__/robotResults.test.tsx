import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import {
  RobotFigure,
  RobotGripView,
  RobotImportView,
  RobotMountView,
  RobotMpcView,
  RobotPoseView,
  RobotReachView,
} from "../components/RobotResults";
import { hintFor } from "../components/ProjectFileWidget";
import { capabilityLabel } from "../lib/labels";
import {
  type RobotGrip,
  type RobotImport,
  type RobotMount,
  type RobotMpc,
  type RobotPose,
  type RobotReach,
  isRobotGrip,
  isRobotImport,
  isRobotMpc,
  isRobotPose,
  isRobotReach,
  projectSegments,
} from "../lib/robotics";
import { formatNumber, runsAsJob } from "../lib/run";
// Real outputs of the Python runs on the demo arm (tests/robotics/test_robot_fixture.py keeps them current).
import fixture from "./robotResults.fixture.json";
// The demo arm's 3D view file as robotics.import_robot writes it.
import visualFixture from "./robotVisual.fixture.json";
import { RobotSelectionProvider, applyLocks, useRobotSelection } from "../lib/robotSelection";
import { isRobotVisual, visualFileFor } from "../lib/robotics";
import type { RobotDrawing } from "../lib/robotics";

// WebGL is not available in jsdom: the viewer is replaced by its links as buttons, with their roles.
vi.mock("../components/RobotViewer3D", () => ({
  default: ({
    drawing,
    label,
    roles = {},
    onPick,
  }: {
    drawing: RobotDrawing;
    label: string;
    roles?: Record<string, string>;
    onPick?: (l: string | null) => void;
  }) => (
    <div role="img" aria-label={label}>
      {Object.keys(drawing.links).map((l) => (
        <button key={l} type="button" onClick={() => onPick?.(l)}>
          {`3d ${l}${roles[l] ? ` (${roles[l]})` : ""}`}
        </button>
      ))}
    </div>
  ),
}));

beforeEach(() => {
  vi.spyOn(api, "artifactJson").mockResolvedValue(visualFixture);
});

const imp = fixture.imp as unknown as RobotImport;
const pose = fixture.pose as unknown as RobotPose;
const reach = fixture.reach as unknown as RobotReach;
const mpc = fixture.mpc as unknown as RobotMpc;
const grip = fixture.grip as unknown as RobotGrip;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("bring your own robot", () => {
  it("tells each result apart by its schema, not by a field another run also has", () => {
    expect(isRobotImport(imp)).toBe(true);
    expect(isRobotPose(pose)).toBe(true);
    expect(isRobotReach(reach)).toBe(true);
    expect(isRobotMpc(mpc)).toBe(true);
    expect(isRobotPose(reach)).toBe(false);
    expect(isRobotReach({ tip_error_mm: [1] })).toBe(false);
  });

  it("shows what joint friction asks of the arm, only on a robot that has some", () => {
    const { unmount } = wrap(<RobotPoseView result={pose} />);
    expect(screen.queryByText("To start moving")).toBeNull();
    unmount();
    if (!pose.dynamics.available) throw new Error("the fixture has dynamics");
    const rubbing: RobotPose = {
      ...pose,
      dynamics: {
        ...pose.dynamics,
        joint_friction: [15, 15, 8, 3, 3, 1],
        starting_torques: [15, 77.7, 30.5, 4, 3, 1],
        can_start_moving: false,
        max_moving_payload_kg: 1.5,
      },
    };
    wrap(<RobotPoseView result={rubbing} />);
    expect(screen.getByText("Heaviest payload it can start to lift")).toBeInTheDocument();
    expect(screen.getByText("1.5 kg")).toBeInTheDocument();
    expect(screen.getByText("too weak to start moving")).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "To start moving" })).toBeInTheDocument();
    expect(screen.getByText("77.7 N m")).toBeInTheDocument();
  });

  it("says whether the controller pushed against the joint friction and what the filter covers", () => {
    const { unmount } = wrap(<RobotMpcView run={mpc} />);
    expect(screen.queryByText("Joint friction")).toBeNull();
    unmount();
    const run: RobotMpc = {
      ...mpc,
      joint_friction: { applied: true, coulomb: [7.5, 7.5, 4, 1.5, 1.5, 0.5], viscous: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], compensated: false, filter_range: [0.7, 1.3] },
      closed_loop: { ...mpc.closed_loop, friction_loss_j: [2, 1, 0.5, 0, 0, 0] },
    };
    wrap(<RobotMpcView run={run} />);
    expect(screen.queryByText(/too fast to stop/)).toBeNull();
    expect(screen.getByText("Joint friction")).toBeInTheDocument();
    expect(screen.getByText("not compensated")).toBeInTheDocument();
    expect(screen.getByText(/up to 7.5 N m; 3.5 J turned into heat; .* the filter covers 70% to 130% of it/)).toBeInTheDocument();
  });

  it("shows the imported robot's joints, mass and tool link", () => {
    wrap(<RobotImportView result={imp} />);
    expect(screen.getByRole("heading", { name: "formamech_demo_arm" })).toBeInTheDocument();
    expect(screen.getByText("ready for dynamics")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "Joints of the robot" });
    expect(table.querySelectorAll("tbody tr")).toHaveLength(6);
    expect(screen.getAllByText("-180 to 180 deg").length).toBeGreaterThan(0);
    expect(screen.getByText("-100 to 100 deg")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "3D view" })).toHaveAttribute("aria-selected", "true");
    fireEvent.click(screen.getByRole("tab", { name: "Side and top views" }));
    expect(screen.getAllByRole("img", { name: /the robot at its home pose/ })).toHaveLength(2);
  });

  it("draws the imported robot in 3D from the shapes saved next to it", async () => {
    expect(isRobotVisual(visualFixture)).toBe(true);
    expect(visualFileFor("robots/formamech_demo_arm.robot.json")).toBe("robots/formamech_demo_arm.visual.json");
    wrap(<RobotImportView result={imp} />);
    expect(await screen.findByRole("img", { name: /the robot at its home pose in 3D/ })).toBeInTheDocument();
    expect(api.artifactJson).toHaveBeenCalledWith("robots/formamech_demo_arm.visual.json");
  });

  it("picks a link in 3D as a grip contact and holds the joint that moves it", async () => {
    let seen: ReturnType<typeof useRobotSelection> = null;
    function Probe() {
      seen = useRobotSelection();
      return null;
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <RobotSelectionProvider>
          <RobotImportView result={imp} />
          <Probe />
        </RobotSelectionProvider>
      </QueryClientProvider>,
    );
    fireEvent.click(await screen.findByRole("button", { name: "3d tool_tip" }));
    expect(screen.getByText(/moved by wrist_3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Use as a grip contact" }));
    fireEvent.click(screen.getByRole("button", { name: "Hold wrist_3" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Let wrist_3 move" })).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Remove grip contact tool_tip" })).toBeInTheDocument();
    // The list is the keyboard way to the same pick.
    fireEvent.change(screen.getByRole("combobox", { name: "Pick a link" }), { target: { value: "forearm_link" } });
    expect(screen.getByText(/moved by elbow/)).toBeInTheDocument();
    expect(within(screen.getByRole("img", { name: /in 3D/ })).getByText("3d tool_flange (locked)")).toBeInTheDocument();

    const sel = seen as unknown as NonNullable<ReturnType<typeof useRobotSelection>>;
    expect(sel.contacts).toEqual([{ link: "tool_tip", point_mm: [0, 0, 0] }]);
    const form = sel.patchFor(true)?.apply({ joint_positions: [0, 45, -100, 0, -35, 7] });
    expect(form).toEqual({
      joint_positions: [0, 45, -100, 0, -35],
      locked_joints: { wrist_3: 0 },
      contacts: [{ link: "tool_tip", point_mm: [0, 0, 0] }],
    });
  });

  it("re-orders joint positions when held joints change, and gives a freed joint its hold value", () => {
    const joints = imp.summary.joints;
    const held = applyLocks({ target_joint_positions: [1, 2, 3, 4, 5, 6] }, joints, { elbow: 0 });
    expect(held).toEqual({ target_joint_positions: [1, 2, 4, 5, 6], locked_joints: { elbow: 0 } });
    expect(applyLocks(held, joints, {})).toEqual({ target_joint_positions: [1, 2, 0, 4, 5, 6] });
    // A start written for some other set of joints is left for the user to see; an optional pose is dropped.
    expect(applyLocks({ start_joint_positions: [1, 2], joint_positions: [1, 2] }, joints, { elbow: 0 })).toEqual({
      start_joint_positions: [1, 2],
      locked_joints: { elbow: 0 },
    });
  });

  it("says when an imported robot can only do kinematics, and which links lack mass", () => {
    const light: RobotImport = { ...imp, dynamics: { ready: false, massless_links: ["wrist_3_link"] } };
    wrap(<RobotImportView result={light} />);
    expect(screen.getByText("kinematics only: links without mass")).toBeInTheDocument();
    expect(screen.getByText("wrist_3_link")).toBeInTheDocument();
  });

  it("reports the pose, the holding torques and the heaviest payload", () => {
    wrap(<RobotPoseView result={pose} />);
    expect(screen.getByText("inside the joint limits")).toBeInTheDocument();
    expect(screen.getByText("holds the payload")).toBeInTheDocument();
    expect(screen.getByText("Heaviest payload it can hold here")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Joints at this pose" }).querySelectorAll("tbody tr")).toHaveLength(6);
  });

  it("says when dynamics are unavailable instead of showing zero torques", () => {
    const noMass: RobotPose = { ...pose, dynamics: { available: false, reason: "these moving links carry no mass" } };
    wrap(<RobotPoseView result={noMass} />);
    expect(screen.getByText("not available")).toBeInTheDocument();
    expect(screen.getByText("these moving links carry no mass")).toBeInTheDocument();
    expect(screen.queryByText("Holding torque")).not.toBeInTheDocument();
  });

  it("draws the reach before and after, with the obstacle", () => {
    const { container } = wrap(<RobotReachView run={reach} />);
    expect(screen.getByText("Reach a target")).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: /before and after/ })).toHaveLength(2);
    expect(container.querySelectorAll("circle[stroke='var(--danger)']").length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: "Tool error per update" })).toBeInTheDocument();
  });

  it("compares the MPC with and without the filter and shows the table it must stay above", () => {
    const { container } = wrap(<RobotMpcView run={mpc} />);
    expect(screen.getAllByText("Without the filter").length).toBeGreaterThan(0);
    expect(screen.getAllByText("With the filter").length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: "Clearance over time" })).toBeInTheDocument();
    // The floor is drawn in the side view only.
    expect(container.querySelectorAll("rect[fill='var(--danger-tint)']")).toHaveLength(1);
  });

  it("says when the arm was too fast for the filter to see it stop", () => {
    wrap(<RobotMpcView run={{ ...mpc, closed_loop: { ...mpc.closed_loop, filter_covers_braking: false } }} />);
    expect(screen.getByText("too fast to stop within the filter's look-ahead")).toBeInTheDocument();
  });

  it("shows self-collision only for robots whose file has collision shapes", () => {
    // The demo arm has none, so nothing is claimed about it.
    wrap(<RobotPoseView result={pose} />);
    expect(screen.queryByText("Closest between its own links")).not.toBeInTheDocument();
    expect(screen.queryByText("touches itself")).not.toBeInTheDocument();
    const touching = {
      pairs_checked: 329,
      pairs_touching_at_home: ["left_shoulder_roll_link / torso_link"],
      pairs_touching_at_start: [],
      shape_sources: { collision: 31, unread_mesh: 0 },
      min_clearance_mm: -12.5,
      closest_links: ["torso_link", "left_elbow_link"],
      at_step: 4,
      first_contact_step: 3,
      in_collision: true,
    };
    wrap(<RobotPoseView result={{ ...pose, self_collision: touching }} />);
    expect(screen.getByText("touches itself")).toBeInTheDocument();
    expect(screen.getByText("-12.5 mm")).toBeInTheDocument();
    expect(screen.getByText(/torso_link and left_elbow_link; 329 link pairs checked as capsules, 1 touching by design left out/)).toBeInTheDocument();
    wrap(<RobotReachView run={{ ...reach, self_collision: touching }} />);
    expect(screen.getByText("touches itself at update 3")).toBeInTheDocument();
  });

  it("charts the clearance between the robot's own links when the MPC filter keeps them apart", () => {
    const checks = { pairs_checked: 329, pairs_touching_at_home: [], pairs_touching_at_start: [], shape_sources: { collision: 31, unread_mesh: 0 } };
    const run: RobotMpc = {
      ...mpc,
      self_collision: { checked: true, ...checks },
      closed_loop: { ...mpc.closed_loop, self_clearance_mm: [40, 10, 0.8], min_self_clearance_mm: 0.8, self_collided: false },
      unfiltered: mpc.unfiltered && { ...mpc.unfiltered, self_clearance_mm: [40, 5, -8.5], min_self_clearance_mm: -8.5, self_collided: true },
    };
    wrap(<RobotMpcView run={mpc} />);
    expect(screen.queryByRole("img", { name: /Clearance between the robot's own links over time/ })).not.toBeInTheDocument();
    wrap(<RobotMpcView run={run} />);
    expect(screen.getByText("0.8 mm")).toBeInTheDocument();
    expect(screen.getByText(/-8.5 mm without the filter; 329 link pairs checked as capsules/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Clearance between the robot's own links over time/ })).toBeInTheDocument();
  });

  it("says whether the grip holds, the squeeze it needs and how much of the soft pad slips", () => {
    expect(isRobotGrip(grip)).toBe(true);
    expect(isRobotGrip(mpc)).toBe(false);
    wrap(<RobotGripView grip={grip} />);
    expect(screen.getByText("holds by friction")).toBeInTheDocument();
    expect(screen.getByText("pad holds")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Forces at each contact" })).toBeInTheDocument();
    expect(screen.getByText("Smallest grip force that holds")).toBeInTheDocument();
    expect(screen.getByText(`${formatNumber(grip.min_grasp_force_n ?? 0)} N per contact`)).toBeInTheDocument();
    expect(screen.getByText("Half the pad slips at")).toBeInTheDocument();
    expect(screen.getByLabelText(/Tangential force on the pad as it is sheared/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download as CSV" })).toBeInTheDocument();
    expect(screen.getByText(/equal-share|share the rest of the load equally/)).toBeInTheDocument();
  });

  it("says why the pad was not checked when the grip already slips", () => {
    const slipping: RobotGrip = {
      ...grip,
      holds: false,
      tactile: { available: false, reason: "the grip already slips as a whole at this force", fem_solves: 0 },
    };
    wrap(<RobotGripView grip={slipping} />);
    expect(screen.getByText("slips")).toBeInTheDocument();
    expect(screen.getByText("not run")).toBeInTheDocument();
    expect(screen.getByText(/already slips as a whole/)).toBeInTheDocument();
  });

  it("says whether a pinch holds the twist of an off-centre object, with and without soft pads", () => {
    const base = { checked: true as const, axis: [0, -1, 0], required_n_mm: 147.1, point_contacts_hold_n_mm: 0, holds_with_point_contacts: false };
    const { unmount } = wrap(
      <RobotGripView
        grip={{
          ...grip,
          twist: { ...base, pads: null, holds: false, note: "two point contacts cannot hold a twist about the line through them; switch on tactile to check what the fingertip pads hold" },
        }}
      />,
    );
    expect(screen.getByText("Twist about the line between the fingers")).toBeInTheDocument();
    expect(screen.getByText("147.1 N mm, point contacts hold none")).toBeInTheDocument();
    expect(screen.getByText("the object swivels")).toBeInTheDocument();
    expect(screen.getByText(/switch on tactile/)).toBeInTheDocument();
    unmount();
    wrap(
      <RobotGripView
        grip={{
          ...grip,
          twist: {
            ...base,
            pads: { capacity_n_mm: [100, 100], holds_n_mm: 200, patch_radius_mm: 3.7, method: "FEM", normal_force_to_hold_n: 15.9 },
            holds: true,
            margin: 0.26,
          },
        }}
      />,
    );
    expect(screen.getByText("147.1 of 200 N mm the pads hold")).toBeInTheDocument();
    expect(screen.getByText("the pinch holds the twist")).toBeInTheDocument();
    expect(screen.getByText(/friction over a 3.7 mm patch on each fingertip \(FEM\)$/)).toBeInTheDocument();
  });

  it("says how closely MuJoCo reproduced the run when it was replayed there", () => {
    wrap(<RobotMpcView run={mpc} />);
    expect(screen.queryByText("Replayed in MuJoCo")).not.toBeInTheDocument();
    const replayRun = {
      steps: 25,
      max_joint_difference: [1e-10, 0, 0, 0, 0, 0],
      worst_joint: "shoulder_pan",
      max_joint_difference_any: 1e-10,
      tool_difference_mm: [0, 3.5e-10],
      max_tool_difference_mm: 3.5e-10,
      mujoco_joint_positions: [],
      mjcf_sha256: "ab".repeat(32),
      mujoco_version: "4.2.0",
    };
    const run: RobotMpc = {
      ...mpc,
      mujoco_replay: {
        schema: "formamech.robot-mujoco-replay-v1",
        runs: { closed_loop: replayRun },
        max_tool_difference_mm: 3.5e-10,
        agrees: true,
        agreement_tolerance_mm: 1,
        joint_units: ["deg"],
        scope: "Replayed open loop in MuJoCo.",
      },
    };
    wrap(<RobotMpcView run={run} />);
    expect(screen.getByText("Replayed in MuJoCo")).toBeInTheDocument();
    expect(screen.getByText("MuJoCo agrees")).toBeInTheDocument();
    expect(screen.getByText("3.50e-10 mm")).toBeInTheDocument();
    expect(screen.getByText(/MuJoCo 4.2.0, 25 steps/)).toBeInTheDocument();
  });

  it("shows the mounted part's mass", () => {
    const mount: RobotMount = {
      schema: "formamech.robot-mounted-part-v1",
      link: "formamech_part",
      parent_link: "tool_tip",
      mesh_sha256: "cd".repeat(32),
      density_kg_m3: 2700,
      volume_mm3: 200000,
      mass_kg: 0.54,
      com_in_part_mm: [0, 0, 20],
      bounding_box_mm: [100, 50, 40],
      robot_total_mass_kg: 18.24,
      robot_file: "robots/formamech_demo_arm.robot.json",
      model_sha256: "ef".repeat(32),
      receipt_sha256: "01".repeat(32),
      scope: "Rigid mass properties.",
    };
    wrap(<RobotMountView result={mount} />);
    expect(screen.getByText("0.54 kg")).toBeInTheDocument();
    expect(screen.getByText("Part mounted on tool_tip")).toBeInTheDocument();
  });

  it("projects each joint segment and skips the floor in the top view", () => {
    const segs = projectSegments(imp.home_drawing, 0, 1);
    expect(segs).toHaveLength(imp.home_drawing.segments.length);
    const { container } = render(
      <RobotFigure layers={[{ drawing: imp.home_drawing, style: "pose" }]} floorZ={0} label="test" />,
    );
    expect(container.querySelectorAll("svg")).toHaveLength(2);
    expect(container.querySelectorAll("rect")).toHaveLength(1);
  });

  it("wires the robot capabilities into the rest of the Workbench", () => {
    expect(hintFor("robot_path")?.suffixes).toEqual([".urdf", ".xml"]);
    expect(runsAsJob({ name: "control.robot_mpc_track", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(runsAsJob({ name: "control.robot_reach_clik", cost_class: "ZERO_SOLVE" })).toBe(false);
    expect(capabilityLabel("robotics.import_robot")).toBe("Import your robot (URDF, MJCF)");
    expect(capabilityLabel("robotics.robot_grasp_check")).toBe("Check a grip with your robot");
    expect(runsAsJob({ name: "robotics.robot_grasp_check", cost_class: "SOLVER_ORACLE" })).toBe(true);
  });
});
