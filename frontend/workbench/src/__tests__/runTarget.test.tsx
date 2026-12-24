import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Project } from "../api/types";
import { idleArguments, wholeVectors } from "../lib/formArguments";
import { TEST_PIECE, newPartFolder, partFolders, runsOnEither, schemaFor } from "../lib/runTarget";
import { AnalysisPage } from "../pages/AnalysisPage";
import { GeometryPage } from "../pages/GeometryPage";

const PRESSURE = "fem.solve_follower_pressure_3d";
const SCHEMA = {
  type: "object",
  properties: {
    workspace_dir: { type: "string", title: "Folder of the part" },
    pressure_mpa: { type: "number", title: "Pressure (MPa)" },
    length_mm: { type: "number", title: "Length of the test piece (mm)" },
  },
  "x-part-arguments": ["workspace_dir"],
  "x-test-piece-arguments": ["length_mm"],
};
// As fem.solve_sdf_contact_3d has it.
const TOOL_SCHEMA = {
  type: "object",
  properties: {
    workspace_dir: { type: "string" },
    tool_shape: { type: "string", enum: ["ball", "block", "part"], default: "ball" },
    tool_radius_mm: { type: "number", default: 5, "x-only-with": { tool_shape: ["ball"] } },
    tool_part_dir: { type: "string", title: "Other part", "x-part-folder": true, "x-only-with": { tool_shape: ["part"] } },
    tool_part_in_place: { type: "boolean", default: false, title: "Leave it there", "x-only-with": { tool_shape: ["part"] } },
    aim_x_mm: { type: "number", "x-only-with": { tool_part_in_place: [false] } },
  },
  additionalProperties: false,
  "x-part-arguments": ["workspace_dir"],
  "x-test-piece-arguments": [],
};
const names = (schema: Record<string, unknown>) => Object.keys(schema["properties"] as object);
const project = (...parts: [folder: string, mtime: number][]) =>
  ({
    previews: parts.map(([folder, mtime]) => ({ path: `${folder}/geometry_3d/preview_3d.json`, mtime })),
    results: [],
  }) as unknown as Project;

describe("where an analysis runs", () => {
  it("asks only for what applies there", () => {
    expect(names(schemaFor(SCHEMA, "arm"))).toEqual(["workspace_dir", "pressure_mpa"]);
    expect(names(schemaFor(SCHEMA, TEST_PIECE))).toEqual(["pressure_mpa", "length_mm"]);
  });

  it("leaves the form of an analysis that runs in one place alone", () => {
    const plain = { type: "object", properties: SCHEMA.properties };
    expect(runsOnEither(plain)).toBe(false);
    expect(schemaFor(plain, TEST_PIECE)).toBe(plain);
  });

  it("asks for an argument only beside the values it means something with", () => {
    expect(idleArguments(TOOL_SCHEMA, {})).toEqual(["tool_part_dir", "tool_part_in_place"]);
    expect(idleArguments(TOOL_SCHEMA, { tool_shape: "block" })).toEqual(["tool_radius_mm", "tool_part_dir", "tool_part_in_place"]);
    expect(idleArguments(TOOL_SCHEMA, { tool_shape: "part", tool_part_in_place: true })).toEqual(["tool_radius_mm", "aim_x_mm"]);
    // A value left over from a part does not count for a ball.
    expect(idleArguments(TOOL_SCHEMA, { tool_shape: "ball", tool_part_in_place: true })).not.toContain("aim_x_mm");
    expect(idleArguments(SCHEMA, {})).toEqual([]);
  });

  it("knows what a switch that nobody has set leaves open", () => {
    const schema = {
      type: "object",
      properties: {
        ductile: { type: "boolean" },
        crack_model: { type: "string", default: "cohesive", "x-only-with": { ductile: [false, null] } },
        elongation_percent: { type: "number", "x-only-with": { ductile: [true, null] } },
      },
    };
    expect(idleArguments(schema, {})).toEqual([]);
    expect(idleArguments(schema, { ductile: true })).toEqual(["crack_model"]);
    expect(idleArguments(schema, { ductile: false })).toEqual(["elongation_percent"]);
  });

  it("takes an optional point as a whole", () => {
    const aim = { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3 };
    const schema = { type: "object", properties: { aim_mm: aim, held_mm: aim, faces: { type: "array", minItems: 1 } }, required: ["held_mm"] };
    const after = (before: Record<string, unknown>, next: Record<string, unknown>) => wholeVectors(schema, before, next);
    expect(after({}, { aim_mm: [undefined] })["aim_mm"]).toHaveLength(3);
    expect(after({ aim_mm: [1, 2, 3] }, { aim_mm: [1, 3] })).toEqual({});
    expect(after({ aim_mm: [1, 2, 3] }, { aim_mm: [1, 2, 4] })).toEqual({ aim_mm: [1, 2, 4] });
    // What has to be there, and lists of any length, stay as they are typed.
    expect(after({}, { held_mm: [1], faces: ["a"] })).toEqual({ held_mm: [1], faces: ["a"] });
  });

  it("offers the other parts of the project, or says how to get one", () => {
    const other = (parts: string[]) =>
      (schemaFor(TOOL_SCHEMA, "arm", parts)["properties"] as Record<string, Record<string, unknown>>)["tool_part_dir"];
    expect(other(["bumper", "arm"])).toMatchObject({ type: "string", enum: ["bumper"] });
    expect(other(["arm"])).toMatchObject({ type: "null", title: "Other part", "x-only-with": { tool_shape: ["part"] } });
    expect(String(other(["arm"])?.["description"])).toContain("Geometry page");
  });

  it("names the folder of a new part after its file", () => {
    expect(newPartFolder("Bumper v2 (final).STEP", [])).toBe("bumper_v2_final");
    expect(newPartFolder("l-bracket", ["l_bracket", "l_bracket_2"])).toBe("l_bracket_3");
    expect(newPartFolder("../../..", [])).toBe("part");
  });

  it("offers the part worked on last first, each once", () => {
    expect(partFolders(project(["old", 1], ["new", 3], ["old", 2]))).toEqual(["new", "old"]);
    expect(partFolders(undefined)).toEqual([]);
  });
});

describe("Run on", () => {
  afterEach(() => vi.unstubAllGlobals());

  const open = (path: string, listed: Project, schema: Record<string, unknown> = SCHEMA) => {
    const json = (data: unknown) => new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });
    const cap = {
      name: PRESSURE,
      domain: "fem",
      summary: "s",
      cost_class: "SOLVER_ORACLE",
      default_fem_solves: 1,
      tags: [],
      page: "analysis",
      description: "",
      epistemic_scope: "scope",
      idempotent: false,
      version: "1",
      input_schema: schema,
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/api/v1/capabilities")) return json([cap]);
        if (url.endsWith(`/capabilities/${PRESSURE}`)) return json(cap);
        if (url.endsWith("/api/v1/project")) return json(listed);
        return new Response("{}", { status: 404 });
      }),
    );
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={[path]}>
          <AnalysisPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
  };

  it("starts on the part of the project, and can go to the test piece", async () => {
    open(`/p/analysis?physics=${PRESSURE}`, project(["arm", 1]));
    const where = await screen.findByLabelText("Run on");
    await waitFor(() => expect(where).toHaveValue("arm"));
    expect(screen.getByRole("option", { name: "Your part" })).toBeInTheDocument();
    expect(await screen.findByDisplayValue("arm")).toBeInTheDocument();
    expect(screen.queryByLabelText(/Length of the test piece/)).not.toBeInTheDocument();
    await userEvent.selectOptions(where, "A built-in test piece");
    expect(await screen.findByLabelText(/Length of the test piece/)).toBeInTheDocument();
    // Its own starting values, which converge.
    expect(screen.getByLabelText(/^Pressure/)).toHaveValue(0.02);
  });

  it("names the folders when there is more than one part", async () => {
    open(`/p/analysis?physics=${PRESSURE}`, project(["arm", 1], ["hand", 2]));
    await waitFor(() => expect(screen.getByLabelText("Run on")).toHaveValue("hand"));
    expect(screen.getByRole("option", { name: "Your part in arm" })).toBeInTheDocument();
  });

  it("opens on the test piece when the link asks for it", async () => {
    open(`/p/analysis?physics=${PRESSURE}&on=test-piece`, project(["arm", 1]));
    expect(await screen.findByLabelText(/Length of the test piece/)).toBeInTheDocument();
    expect(screen.getByLabelText("Run on")).toHaveValue(TEST_PIECE);
  });

  it("sends only what belongs to the chosen tool", async () => {
    open(`/p/analysis?physics=${PRESSURE}`, project(["arm", 2], ["bumper", 1]), TOOL_SCHEMA);
    const shape = await screen.findByLabelText("Tool shape");
    await userEvent.type(await screen.findByLabelText("Tool radius (mm)"), "2");
    expect(screen.queryByLabelText("Other part")).not.toBeInTheDocument();
    await userEvent.selectOptions(shape, "Another part of the project");
    expect(screen.queryByLabelText("Tool radius (mm)")).not.toBeInTheDocument();
    await userEvent.selectOptions(await screen.findByLabelText("Other part"), "bumper");
    await userEvent.click(screen.getByRole("button", { name: "Dry run" }));
    const sent = await waitFor(() => {
      const call = vi.mocked(fetch).mock.calls.find(([, init]) => init?.method === "POST");
      expect(call).toBeDefined();
      return JSON.parse(String(call?.[1]?.body)) as { arguments: Record<string, unknown> };
    });
    expect(sent.arguments).toEqual({ workspace_dir: "arm", tool_shape: "part", tool_part_dir: "bumper", tool_part_in_place: false });
    // Back to the ball, its radius is still there.
    await userEvent.selectOptions(shape, "Ball");
    expect(await screen.findByLabelText("Tool radius (mm)")).toHaveValue(52);
  });
});

describe("Geometry page", () => {
  afterEach(() => vi.unstubAllGlobals());

  const open = (listed: Project) => {
    const json = (data: unknown) => new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/api/v1/project")) return json(listed);
        if (url.includes("/jobs")) return json(url.endsWith("/jobs") ? [] : { id: "j1" });
        if (url.includes("/upload")) return json({ path: "uploads/part" });
        return new Response("{}", { status: 404 });
      }),
    );
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter>
          <GeometryPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
  };
  const started = async () => {
    await userEvent.click((await screen.findAllByRole("button", { name: "Generate" }))[0] as HTMLElement);
    return waitFor(() => {
      const call = vi.mocked(fetch).mock.calls.find(([, init]) => init?.method === "POST");
      expect(call).toBeDefined();
      return (JSON.parse(String(call?.[1]?.body)) as { arguments: Record<string, unknown> }).arguments;
    });
  };

  it("puts the first part where every page looks for it", async () => {
    open(project());
    expect(await started()).toMatchObject({ template: "box", workspace_dir: "study_3d" });
    expect(screen.queryByLabelText("Put it")).not.toBeInTheDocument();
  });

  it("can add a second part beside the first", async () => {
    open(project(["study_3d", 1]));
    const place = await screen.findByLabelText("Put it");
    expect(place).toHaveValue("study_3d");
    await userEvent.selectOptions(place, "Beside it, as a part of its own");
    expect(await started()).toMatchObject({ template: "box", workspace_dir: "box" });
  });

  it("says the unit of an STL file, which the file does not, and of no other", async () => {
    open(project());
    await screen.findAllByRole("button", { name: "Generate" });
    const imported = () =>
      vi
        .mocked(fetch)
        .mock.calls.filter(([url]) => String(url).endsWith("/jobs"))
        .flatMap(([, init]) => (init?.method === "POST" ? [JSON.parse(String(init.body)) as { arguments: Record<string, unknown> }] : []))
        .map((sent) => sent.arguments);
    await userEvent.selectOptions(screen.getByLabelText("Unit of an STL file"), "cm");
    await userEvent.upload(screen.getByLabelText("CAD file"), new File(["solid"], "bracket.STL"));
    await waitFor(() => expect(imported()).toHaveLength(1));
    expect(imported()[0]).toMatchObject({ step_path: "uploads/part", stl_unit: "cm" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Choose file" })).toBeEnabled());
    await userEvent.upload(screen.getByLabelText("CAD file"), new File(["ISO-10303-21;"], "bracket.step"));
    await waitFor(() => expect(imported()).toHaveLength(2));
    expect(imported()[1]).not.toHaveProperty("stl_unit");
  });
});
