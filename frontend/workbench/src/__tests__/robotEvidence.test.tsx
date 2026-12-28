import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render as renderAlone, screen, waitFor, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { CapabilityDoc, RobotStatus } from "../api/types";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { CredibilityView } from "../components/CredibilityTable";
import { RobotEvidenceView } from "../components/RobotEvidenceView";
import { capabilityLabel } from "../lib/labels";
import { EVIDENCE, type RobotEvidence, isRobotEvidence, requirementsOf } from "../lib/robotEvidence";
// A real package: the demo arm with a bracket, five requirements, and the log of an arm in MuJoCo.
import fixture from "./robotEvidence.fixture.json";

const evidence = fixture as unknown as RobotEvidence;
const render = (ui: ReactElement) =>
  renderAlone(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
afterEach(() => vi.restoreAllMocks());

describe("evidence for a safety engineer", () => {
  it("puts what is open first, each with the step that closes it", () => {
    render(<RobotEvidenceView result={evidence} />);
    expect(isRobotEvidence(evidence)).toBe(true);
    expect(capabilityLabel(EVIDENCE)).toBe("Collect the evidence for your robot");
    expect(screen.getByText("6 open points")).toBeInTheDocument();
    const points = within(screen.getByRole("list", { name: "Open points" })).getAllByRole("listitem");
    expect(points[0]).toHaveTextContent(/Requirement mass of the part: 36.29 g/);
    expect(within(points[0]!).getByRole("link")).toHaveAttribute("href", expect.stringContaining("/p/certify"));
    const contact = points.find((p) => p.textContent?.startsWith("Contact with a person was not checked"))!;
    expect(within(contact).getByRole("link", { name: "Go to: Contact with a person" })).toHaveAttribute(
      "href",
      expect.stringContaining("vt-robotics.contact_pressure_check"),
    );
    expect(points.at(-1)).toHaveTextContent(/9 earlier runs on the same robot did not hold/);
    expect(screen.getByText(/It is no risk assessment, no certificate/)).toBeInTheDocument();
  });

  it("says of a requirement only what its checks say", () => {
    render(<RobotEvidenceView result={evidence} />);
    const rows = within(screen.getByRole("table", { name: "Requirements" })).getAllByRole("row");
    expect(rows).toHaveLength(6);
    expect(rows[3]).toHaveTextContent(/Holds a casting of 8 kg.*its checks hold.*holds 4 kg, at most 13.3 kg at this pose/);
    expect(rows[4]).toHaveTextContent(/not shown.*Contact with a person: not made/);
    expect(rows[5]).toHaveTextContent(/An operator can stop it.*not shown.*no check named/);
    expect(screen.getByText(/FormaMech does not know whether it is enough/)).toBeInTheDocument();
    const checks = screen.getByRole("table", { name: "Checks in the package" });
    expect(checks).toHaveTextContent(/Real robot against the plan.*Earlier runs that did not hold: 9.*given as the real robot's/);
    expect(checks).toHaveTextContent(/ROS 2 safety node/);
    expect(screen.getByText(/^Not checked: Your fingertip, Grasp/)).toBeInTheDocument();
  });

  it("hands over the package and the page, and says when a file is gone", async () => {
    const get = vi.spyOn(api, "downloadArtifact").mockResolvedValueOnce().mockRejectedValueOnce(new Error("not found"));
    render(<RobotEvidenceView result={evidence} />);
    fireEvent.click(screen.getByRole("button", { name: "Download the package (ZIP)" }));
    expect(get).toHaveBeenLastCalledWith("robots/formamech_demo_arm.evidence.zip");
    fireEvent.click(screen.getByRole("button", { name: /Only the page/ }));
    expect(get).toHaveBeenLastCalledWith("robots/formamech_demo_arm.evidence.html");
    expect(await screen.findByRole("alert")).toHaveTextContent("not found");
  });

  it("does not call a robot without open points good", () => {
    const { rerender } = render(<RobotEvidenceView result={{ ...evidence, open_points: [], requirements: [] }} />);
    expect(screen.getByText("no open point")).toBeInTheDocument();
    expect(screen.getByText("None were given.")).toBeInTheDocument();
    expect(screen.queryByText(/safe\b/)).toBeNull();
    rerender(<></>);
  });

  it("fills in the requirements of the robot in work, and not those of another one", () => {
    const file = evidence.robot.file;
    const status = (of: string) => ({ robot: { file: of }, robots: [file, "robots/other.robot.json"] }) as unknown as RobotStatus;
    const mine = requirementsOf(status(file), evidence)!;
    const form = mine.apply({ robot: "" });
    expect(form["intended_use"]).toBe("Moves castings of 4 kg between two tables. People walk by.");
    expect((form["requirements"] as { shown_by: string[] }[])[1]).toEqual({
      text: "The bracket does not break in five years",
      shown_by: ["certify.check_part_3d", "control.robot_mpc_track"],
    });
    const other = requirementsOf(status("robots/other.robot.json"), evidence)!;
    expect(other.version).not.toBe(mine.version);
    expect(other.apply(form)["requirements"]).toEqual([]);
    expect(requirementsOf(undefined, evidence)).toBeUndefined();
  });

  it("asks for a requirement with the names of the checks, not with those of the capabilities", async () => {
    const invoke = vi.spyOn(api, "invoke").mockResolvedValue({ ok: true } as never);
    const cap = {
      name: EVIDENCE,
      cost_class: "ZERO_SOLVE",
      units: {},
      input_schema: {
        type: "object",
        properties: {
          intended_use: { type: "string", maxLength: 2000, title: "What the robot is for" },
          requirements: {
            type: "array",
            title: "Requirements",
            items: {
              type: "object",
              title: "Requirement",
              properties: {
                text: { type: "string", minLength: 1, maxLength: 1000, title: "What it has to do" },
                shown_by: {
                  type: "array",
                  title: "Checks that answer it",
                  uniqueItems: true,
                  items: {
                    type: "string",
                    enum: ["robotics.robot_pose", "robotics.run_band"],
                    "x-labels": { "robotics.robot_pose": "Pose and payload", "robotics.run_band": "Real robot against the plan" },
                  },
                },
              },
              required: ["text"],
            },
          },
        },
      },
    } as unknown as CapabilityDoc;
    render(<CapabilityRunner cap={cap} runLabel="Collect the evidence" />);
    expect(screen.getByLabelText("What the robot is for").tagName).toBe("TEXTAREA");
    fireEvent.click(screen.getByRole("button", { name: "Add requirement" }));
    expect(screen.getByText("Requirement 1")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/What it has to do/), { target: { value: "Holds 4 kg" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "Pose and payload" }));
    expect(screen.queryByText("robotics.robot_pose")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Collect the evidence" }));
    await waitFor(() => expect(invoke).toHaveBeenCalled());
    expect(invoke.mock.calls[0]![1]).toEqual({ requirements: [{ text: "Holds 4 kg", shown_by: ["robotics.robot_pose"] }] });
  });

  it("reads the life on the robot as a statement of the credibility table", () => {
    const claim = { id: "life_on_robot", text: "The part has used at most 2% of its life.", result: "PLAN", found: null };
    const table = { standard: "ASME V&V 40-2018", reading: "", claims: [claim], factors: [], scope: "", schema: "" };
    render(<CredibilityView table={table as never} reportPath={undefined} />);
    expect(screen.getByRole("list", { name: "Statements" })).toHaveTextContent("plan to replace it");
    expect(screen.getByRole("columnheader", { name: "Life on the robot", hidden: true })).toBeInTheDocument();
  });
});
