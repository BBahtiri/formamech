import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { ControllerCodeView } from "../components/ControllerCodeView";
import { capabilityLabel } from "../lib/labels";
import { type ControllerCode, isControllerCode, isRos2Package } from "../lib/robotExports";
import { runsAsJob } from "../lib/run";
// A real output of the harness on the demo biped (tests/harness/test_controller_export_capability.py keeps it current).
import fixture from "./controllerCode.fixture.json";

const code = fixture as unknown as ControllerCode;
const EXPORT = "export.humanoid_controller_c99";

const wrap = (node: React.ReactNode) => render(<MemoryRouter>{node}</MemoryRouter>);

describe("the humanoid controller as C code", () => {
  it("is told apart by its schema, has a plain name and runs as a job", () => {
    expect(isControllerCode(code)).toBe(true);
    expect(isRos2Package(code)).toBe(false);
    expect(capabilityLabel(EXPORT)).toBe("Get the humanoid's controller as C code");
    expect(runsAsJob({ name: EXPORT, cost_class: "ZERO_SOLVE" })).toBe(true);
  });

  it("shows what the C code did, how long a step takes and what nobody tested", () => {
    wrap(<ControllerCodeView result={code} />);
    expect(screen.getByRole("heading", { name: "Walking controller of formamech_demo_biped as C code" })).toBeInTheDocument();
    expect(screen.getByText("same torques as the tested run")).toBeInTheDocument();
    expect(screen.getByText("gets there in MuJoCo too")).toBeInTheDocument();
    expect(screen.getByText("not run on a robot")).toBeInTheDocument();
    expect(screen.getByText("C code in charge, FormaMech's floor")).toBeInTheDocument();
    expect(screen.getByText(/ ms of 2 ms$/)).toBeInTheDocument();
    const motors = within(screen.getByRole("table", { name: "Motors in the order of the C code" })).getAllByRole("row");
    expect(motors).toHaveLength(13);
    expect(screen.queryByText(/The tested run held/)).toBeNull();
    for (const line of code.not_tested) expect(screen.getByText(line)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /^Download formamech_demo_biped_walk/ })).toHaveLength(code.files.length);
  });

  it("does not call a robot that fell in MuJoCo a pass", () => {
    if (!code.checks.compiled || !code.checks.mujoco) throw new Error("the fixture has both runs");
    const mujoco = { ...code.checks.mujoco, passed: false, text: "1 of 2 steps, 30 mm, then fell: it leans 35 deg", fault: "FALL" };
    wrap(<ControllerCodeView result={{ ...code, checks: { ...code.checks, mujoco } }} />);
    expect(screen.getByText("does not get there in MuJoCo")).toBeInTheDocument();
    expect(screen.getByText("it switched off: FALL")).toBeInTheDocument();
  });

  it("says so when the code was not compiled, and which joints to hold", () => {
    const held_joints = ["waist_yaw_joint", "waist_roll_joint"].map((joint) => ({ joint, position: 0, unit: "deg" }));
    wrap(<ControllerCodeView result={{ ...code, held_joints, checks: { compiled: false, reason: "no C compiler here" } }} />);
    expect(screen.getByText("not compiled here")).toBeInTheDocument();
    expect(screen.queryByText("same torques as the tested run")).toBeNull();
    expect(screen.getByText("The folder is written, but no C compiler here.")).toBeInTheDocument();
    expect(screen.getByText(/^The tested run held 2 joints still/)).toBeInTheDocument();
    expect(screen.getByText("waist_yaw_joint, waist_roll_joint")).toBeInTheDocument();
  });

  it("says that the code keeps the mounted part below its limit, and how close the run came", () => {
    const part = {
      link: "formamech_part",
      material: "Aluminium 6061-T6",
      limit_mpa: 7.3,
      held_mpa: 6.18,
      margin_share: 0.15,
      peak_share: 0.996,
      carried_kg: 0.5,
      nodes: 4,
      mesh_sha256: "",
      provenance: {},
    };
    if (!code.checks.compiled) throw new Error("the fixture is a compiled run");
    const checks = { ...code.checks, native: { ...code.checks.native, peak_part_share: 0.847 } };
    const { unmount } = wrap(<ControllerCodeView result={{ ...code, part, checks }} />);
    expect(screen.getByText("kept below 6.18 MPa")).toBeInTheDocument();
    expect(screen.getByText(/at most 85% of the limit of 7.3 MPa; Aluminium 6061-T6, carrying 0.5 kg/)).toBeInTheDocument();
    unmount();
    wrap(<ControllerCodeView result={code} />);
    expect(screen.queryByText("Your part's stress limit")).toBeNull();
  });
});
