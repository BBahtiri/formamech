import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Envelope, Project } from "../api/types";
import { signoffArguments } from "../components/SignoffForm";
import { Utilisation } from "../components/Utilisation";
import { maxAbs } from "../components/viewerMath";
import { extent } from "../lib/chartMath";
import { capabilityHref, capabilityLabel, formatDuration } from "../lib/labels";
import { pageStates } from "../lib/projectState";
import { fieldLabel, fieldTitle, labelledUiSchema } from "../lib/schemaLabels";
import { effectiveStiffness } from "../lib/stiffness";
import { ResultView } from "../pages/ResultView";
import { Palette, openPalette } from "../shell/Palette";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

// cmdk measures its list; jsdom has no ResizeObserver.
class NoResize {
  observe() {}
  unobserve() {}
  disconnect() {}
}

const project = (over: Partial<Project> = {}): Project => ({
  name: "p",
  root: "/p",
  created_at: null,
  geometry: [],
  previews: [],
  results: [],
  stale_results: [],
  bundles: [],
  receipts: [],
  ledger: { serving: false, harness: false },
  legacy: { two_d: false, three_d: false },
  job_count: 0,
  next_action: { page: "geometry", title: "Add geometry", detail: "" },
  ...over,
});

describe("schema labels", () => {
  it("turns agent keys into engineering labels with units", () => {
    expect(fieldLabel("youngs_modulus_mpa")).toBe("Young's modulus (MPa)");
    expect(fieldLabel("stiffness_xyz_n_per_m")).toContain("(N/m)");
    expect(fieldLabel("anything", "Expected queries")).toBe("Expected queries");
    expect(fieldLabel("speed_mm_s")).toBe("Speed (mm/s)");
    expect(fieldLabel("activation_temperature_k")).toBe("Activation temperature (K)");
    expect(fieldLabel("specific_heat_mj_per_t_k")).toBe("Specific heat (mJ/(t·K))");
    expect(fieldLabel("convection_w_per_mm2_k")).toBe("Convection (W/(mm²·K))");
    // A `k` that is no temperature stays part of the name.
    expect(fieldLabel("cusum_k")).toBe("Cusum k");
    expect(fieldTitle("nodal_temperature_rise_k")).toEqual({ label: "Temperature rise", unit: "K" });
    // A multiplier between units has no unit of its own.
    expect(fieldLabel("length_unit_scale_to_mm", "Multiplier to mm")).toBe("Multiplier to mm");
  });

  it("hides plumbing, shows defaults and lays short arrays out in a row", () => {
    const ui = labelledUiSchema({
      type: "object",
      properties: {
        workspace_dir: { type: "string" },
        load_n: { type: "number", default: 100 },
        state: { type: "array", items: { type: "number" }, minItems: 2, maxItems: 2 },
        aim_mm: { type: "array", items: { type: "number" }, minItems: 3, maxItems: 3 },
      },
      required: ["state"],
    });
    expect(ui.workspace_dir).toMatchObject({ "ui:widget": "hidden" });
    expect(ui.load_n).toMatchObject({ "ui:title": "Load (N)", "ui:placeholder": "Default: 100" });
    expect(ui.state).toMatchObject({
      "ui:classNames": "array-inline",
      "ui:options": { addable: false, removable: false },
    });
    // A vector that may be left out starts empty. Without a button there would be no way to give it.
    expect(ui.aim_mm).toMatchObject({ "ui:classNames": "array-inline", "ui:options": { orderable: false } });
    expect(ui.aim_mm["ui:options"]).not.toHaveProperty("addable");
  });

  it("labels with the harness's unit when the capability lists one", () => {
    const ui = labelledUiSchema(
      {
        type: "object",
        properties: {
          void_half_angle_deg: { type: "number" },
          torque_unit_scale_to_n_mm: { type: "number" },
          target_frequencies_hz: { type: "array", items: { type: "number" } },
        },
      },
      {},
      {
        void_half_angle_deg: { unit: "deg" },
        target_frequencies_hz: { unit: "Hz" },
      },
    );
    expect(ui.void_half_angle_deg).toMatchObject({ "ui:title": "Void half angle (°)" });
    expect((ui.target_frequencies_hz as { items: (u: unknown, i: number) => unknown }).items(null, 0)).toEqual({
      "ui:title": "Value 1 (Hz)",
    });
    // Without a server unit the label falls back to the name.
    expect(ui.torque_unit_scale_to_n_mm).toMatchObject({ "ui:title": fieldLabel("torque_unit_scale_to_n_mm") });
    expect(fieldLabel("load_n", undefined, "kN")).toBe("Load (kN)");
  });

  it("names result fields in words with their unit", () => {
    expect(fieldTitle("nodal_von_mises_mpa")).toEqual({ label: "Von Mises stress", unit: "MPa" });
    expect(fieldTitle("nodal_displacement")).toEqual({ label: "Displacement magnitude", unit: "mm" });
  });
});

describe("capability labels", () => {
  it("opens analysis capabilities on the Analysis page and the rest on their own form", () => {
    expect(capabilityLabel("fem.solve_3d_solid")).toBe("Static stress, 3D solid");
    expect(capabilityHref("fem.solve_3d_solid")).toBe("/p/analysis?physics=fem.solve_3d_solid");
    expect(capabilityHref("governance.verify_session_ledger")).toBe("/c/governance.verify_session_ledger");
  });

  it("formats job durations for people", () => {
    expect(formatDuration("2026-12-16T07:00:00Z", "2026-12-16T07:00:12.5Z")).toBe("12.5 s");
    expect(formatDuration("2026-12-16T07:00:00Z", "2026-12-16T07:02:05Z")).toBe("2 min 5 s");
    expect(formatDuration("2026-12-16T07:00:00Z", null)).toBe("–");
  });
});

describe("a solve without a solution", () => {
  it("says so and offers no next steps that would build on it", () => {
    render(
      <MemoryRouter>
        <ResultView
          env={{
            ok: true, capability: "fem.solve_3d_solid", dry_run: false,
            result: { converged: false, reason: "SNAP did not converge" },
            error_code: null, error_message: null, recovery_hint: null,
            allowed_next_actions: ["surrogate.train_parametric_3d"],
            artifact_paths: [], receipt_sha256: null, wall_time_s: 1, budget: {},
          }}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText("did not converge")).toHaveClass("badge-fallback");
    expect(screen.queryByText("Next steps", { exact: false })).not.toBeInTheDocument();
  });
});

describe("large arrays", () => {
  it("finds extremes without spreading into Math.max", () => {
    const big = new Float64Array(500_000).map((_, i) => Math.sin(i) * i);
    expect(() => maxAbs(big)).not.toThrow();
    expect(maxAbs([-3, 2, 1])).toBe(3);
    expect(maxAbs([], 1e-12)).toBe(1e-12);
    expect(extent([3, -1, 7])).toEqual([-1, 7]);
  });
});

describe("project state", () => {
  it("counts what the project holds per page, not capabilities", () => {
    const states = pageStates(project({ results: [{ path: "r.npz", mtime: 1 }], geometry: [] }));
    expect(states.get("analysis")).toEqual({ count: 1, noun: "result" });
    expect(states.has("geometry")).toBe(false);
    expect(states.has("robotics")).toBe(false);
    expect(pageStates(project({ robots: ["robots/arm.robot.json"] })).get("robotics")).toEqual({
      count: 1,
      noun: "robot",
    });
  });
});

describe("effective stiffness", () => {
  it("divides the largest face load by the peak displacement, along the load axis", () => {
    const k = effectiveStiffness({
      reactions_n: { fix: [-54.4, 0, 0], pull: [54.4, 0, 0] },
      max_displacement_mm: 0.2,
    });
    expect(k?.axis).toBe(0);
    expect(k?.nPerM).toBeCloseTo(272_000, -2);
  });

  it("gives nothing without a displacement", () => {
    expect(effectiveStiffness({ reactions_n: { a: [1, 0, 0] }, max_displacement_mm: 0 })).toBeNull();
    expect(effectiveStiffness(null)).toBeNull();
  });
});

describe("sign-off", () => {
  it("has no default decision", () => {
    const { problem } = signoffArguments({
      path: "a.npz",
      sha: "ab",
      reviewer: "BB",
      role: "LEAD_STRESS_ENGINEER",
      approved: null,
      note: "checked",
      handNote: "",
      handValue: "",
      modelValue: "",
      unit: "",
    });
    expect(problem).toBe("Choose approve or reject.");
  });
});

describe("command palette", () => {
  it("is a modal dialog that returns focus to its opener", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json([])));
    vi.stubGlobal("ResizeObserver", NoResize);
    Element.prototype.scrollIntoView ??= () => {};
    wrap(
      <>
        <button type="button" onClick={openPalette}>
          Search
        </button>
        <Palette />
      </>,
    );
    const opener = screen.getByRole("button", { name: "Search" });
    await userEvent.click(opener);
    const dialog = await screen.findByRole("dialog", { name: "Search pages and capabilities" });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(opener).toHaveFocus());
  });
});

describe("utilisation", () => {
  const env = (peak: number): Envelope => ({
    ok: true,
    capability: "fem.solve_3d_solid",
    dry_run: false,
    result: { converged: true, peak_von_mises_mpa: peak },
    error_code: null,
    error_message: null,
    recovery_hint: null,
    allowed_next_actions: [],
    artifact_paths: ["study_3d/results_3d/latest_fem_3d.npz"],
    receipt_sha256: null,
    wall_time_s: 1,
    budget: {},
  });
  const withBrief = project({
    briefs: [
      { path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "present", face_count: 2, material: "Al" },
    ] as Project["briefs"],
  });
  const brief = {
    schema: "x",
    geometry_id: "g",
    faces: [],
    material: { name: "Al 6061-T6", youngs_modulus_mpa: 69000, poisson_ratio: 0.33, density_g_per_cm3: 2.7, allowable_von_mises_mpa: 276 },
    safety_factor_target: 1.5,
    brief_sha256: "ab",
  };

  it("compares the peak stress with the allowable and the target safety factor", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json(brief)));
    wrap(<Utilisation env={env(138)} project={withBrief} />);
    expect(await screen.findByText("Meets the safety factor target of 1.5.", { exact: false })).toBeInTheDocument();
    expect(screen.getByText("50 %")).toBeInTheDocument();
  });

  it("says when the peak is above the allowable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json(brief)));
    wrap(<Utilisation env={env(300)} project={withBrief} />);
    expect(await screen.findByText("Above the allowable stress.", { exact: false })).toBeInTheDocument();
  });

  it("asks for a brief instead of guessing", async () => {
    wrap(<Utilisation env={env(138)} project={project()} />);
    expect(await screen.findByRole("link", { name: "State the material and safety factor" })).toHaveAttribute(
      "href",
      "/p/geometry",
    );
  });
});
