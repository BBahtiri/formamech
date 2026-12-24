import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Project } from "../api/types";
import { ContractSection } from "../components/ContractSection";
import { RequirementsEditor } from "../components/RequirementsEditor";
import {
  changedFrom,
  contractArguments,
  qoisFromSchema,
  requirementTone,
  windowDomain,
  type ContractDoc,
  type ContractEvaluateResult,
  type QoiSpec,
  type RequirementDraft,
} from "../lib/contract";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const QOIS: Record<string, QoiSpec> = {
  stiffness_n_per_mm: { key: "stiffness_n_per_mm", label: "Stiffness along the load", unit: "N/mm", evidence: ["FEM", "FEM_HELD_OUT", "CERTIFIED_BOUND"], definition: "" },
  max_displacement_mm: { key: "max_displacement_mm", label: "Largest displacement", unit: "mm", evidence: ["FEM", "FEM_HELD_OUT"], definition: "" },
  mass_g: { key: "mass_g", label: "Mass", unit: "g", evidence: ["FEM"], definition: "" },
};
const SCHEMA = { properties: { requirements: { items: { properties: { qoi: { "x-qois": QOIS } } } } } };
const CAP = {
  name: "cad.set_requirement_contract_3d",
  domain: "cad",
  summary: "",
  cost_class: "ZERO_SOLVE",
  default_fem_solves: 0,
  tags: [],
  page: "geometry",
  description: "",
  epistemic_scope: "",
  idempotent: true,
  version: "1",
  input_schema: SCHEMA,
};

const CONTRACT: ContractDoc = {
  schema: "formamech.requirement-contract-v1",
  title: "",
  statement: "",
  load_case_sha256: "a".repeat(64),
  revision: 1,
  supersedes: null,
  change_reason: "",
  requirements: [{ id: "stiffness", qoi: "stiffness_n_per_mm", min: 180, max: 220, evidence: "CERTIFIED_BOUND", note: "" }],
  contract_sha256: "c".repeat(64),
};

const project = (patch: Partial<Project> = {}): Project => ({
  name: "p",
  root: "/p",
  created_at: null,
  geometry: [],
  previews: [{ path: "study_3d/geometry_3d/preview_3d.json", mtime: 1 }],
  results: [],
  stale_results: [],
  bundles: [],
  receipts: [],
  ledger: { serving: false, harness: true },
  legacy: { two_d: false, three_d: true },
  job_count: 0,
  next_action: { page: "certify", title: "", detail: "" },
  briefs: [{ path: "study_3d/design_brief_3d.json", workspace: "study_3d", status: "present", face_count: 2, material: "S355", safety_factor_target: 2, mtime: 1 }],
  part_checks: [{ path: "study_3d/certification_3d/part_check.json", workspace: "study_3d", verdict: "PASS", receipt_sha256: "r".repeat(64), mtime: 2 }],
  contracts: [],
  ...patch,
});

const envelope = (result: unknown, ok = true, extra: object = {}) => ({
  ok,
  capability: "x",
  dry_run: false,
  result,
  error_code: ok ? null : "CONTRACT_NOT_SATISFIED",
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: null,
  wall_time_s: 0.01,
  budget: {},
  ...extra,
});

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

const draft = (patch: Partial<RequirementDraft>): RequirementDraft => ({
  key: "k",
  qoi: "stiffness_n_per_mm",
  min: "",
  max: "",
  evidence: "FEM",
  note: "",
  ...patch,
});

describe("contract helpers", () => {
  const qois = qoisFromSchema(SCHEMA);

  it("reads the quantities from the capability schema", () => {
    expect(qois.map((q) => q.key).sort()).toEqual(["mass_g", "max_displacement_mm", "stiffness_n_per_mm"]);
    expect(qoisFromSchema(undefined)).toEqual([]);
  });

  it("builds arguments and refuses windows a person must fix", () => {
    const ok = contractArguments([draft({ min: "180", max: "220", evidence: "CERTIFIED_BOUND" }), draft({ qoi: "mass_g", max: "150", evidence: "FEM" })], qois);
    expect(ok).toEqual({
      ok: true,
      requirements: [
        { qoi: "stiffness_n_per_mm", evidence: "CERTIFIED_BOUND", min: 180, max: 220 },
        { qoi: "mass_g", evidence: "FEM", max: 150 },
      ],
    });
    expect(contractArguments([draft({})], qois)).toMatchObject({ ok: false, error: expect.stringContaining("minimum, a maximum") });
    expect(contractArguments([draft({ min: "220", max: "180" })], qois)).toMatchObject({ ok: false, error: expect.stringContaining("below") });
    expect(contractArguments([draft({ qoi: "mass_g", max: "1", evidence: "CERTIFIED_BOUND" })], qois)).toMatchObject({ ok: false });
    expect(contractArguments([draft({ min: "abc" })], qois)).toMatchObject({ ok: false, error: expect.stringContaining("numbers") });
  });

  it("tells a changed contract from the saved one", () => {
    expect(changedFrom([draft({ min: "180", max: "220", evidence: "CERTIFIED_BOUND" })], CONTRACT, qois)).toBe(false);
    expect(changedFrom([draft({ min: "150", max: "220", evidence: "CERTIFIED_BOUND" })], CONTRACT, qois)).toBe(true);
  });

  it("gives each status its trust tone and keeps 'certified' for certified intervals", () => {
    expect(requirementTone({ status: "MET", evidence: "CERTIFIED_BOUND" })).toBe("certified");
    expect(requirementTone({ status: "MET", evidence: "FEM_HELD_OUT" })).toBe("heldout");
    expect(requirementTone({ status: "UNPROVEN", evidence: "CERTIFIED_BOUND" })).toBe("fallback");
    expect(requirementTone({ status: "VIOLATED", evidence: "FEM" })).toBe("refused");
    expect(requirementTone({ status: "MISSING", evidence: "FEM" })).toBe("unverified");
  });

  it("puts the window and the evidence on one axis with room around them", () => {
    const [lo, hi] = windowDomain({ min: 180, max: 220, value: null, interval: [171, 196], scenarios: [] });
    expect(lo).toBeLessThan(171);
    expect(hi).toBeGreaterThan(220);
    expect(windowDomain({ min: null, max: 0.5, value: 0.3, interval: null, scenarios: [] })[0]).toBe(0);
  });
});

describe("RequirementsEditor", () => {
  it("saves new requirements for the workspace", async () => {
    const calls: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (url.includes("/capabilities/cad.set_requirement_contract_3d/invoke")) {
          calls.push(JSON.parse(String(init?.body)));
          return json(envelope({ contract: { ...CONTRACT, revision: 1 } }));
        }
        if (url.includes("/capabilities/cad.set_requirement_contract_3d")) return json(CAP);
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<RequirementsEditor project={project()} workspace="study_3d" briefSaved />);
    const add = await screen.findByRole("button", { name: "Add requirement" });
    await waitFor(() => expect(add).toBeEnabled());
    await userEvent.click(add);
    await userEvent.type(screen.getByLabelText("Minimum stiffness along the load (N/mm)"), "180");
    await userEvent.type(screen.getByLabelText("Maximum stiffness along the load (N/mm)"), "220");
    await userEvent.selectOptions(screen.getByLabelText("Proven by"), "CERTIFIED_BOUND");
    await userEvent.click(screen.getByRole("button", { name: "Save requirements" }));
    await screen.findByText(/Saved 1 requirement/);
    expect(calls[0]).toMatchObject({
      arguments: {
        workspace_dir: "study_3d",
        requirements: [{ qoi: "stiffness_n_per_mm", min: 180, max: 220, evidence: "CERTIFIED_BOUND" }],
      },
    });
  });

  it("asks why before it replaces a saved contract", async () => {
    const calls: { arguments: Record<string, unknown> }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (url.includes("/invoke")) {
          calls.push(JSON.parse(String(init?.body)));
          return json(envelope({ contract: { ...CONTRACT, revision: 2 } }));
        }
        if (url.includes("/capabilities/cad.set_requirement_contract_3d")) return json(CAP);
        if (url.includes("requirement_contract_3d.json")) return json(CONTRACT);
        throw new Error(`unexpected ${url}`);
      }),
    );
    const p = project({ contracts: [{ path: "study_3d/requirement_contract_3d.json", workspace: "study_3d", title: "", revision: 1, requirement_count: 1, contract_sha256: CONTRACT.contract_sha256, closed: false, mtime: 3 }] });
    wrap(<RequirementsEditor project={p} workspace="study_3d" briefSaved />);
    const min = await screen.findByLabelText("Minimum stiffness along the load (N/mm)");
    await waitFor(() => expect(min).toHaveValue("180"));
    expect(screen.getByRole("button", { name: "Save requirements" })).toBeDisabled();
    await userEvent.clear(min);
    await userEvent.type(min, "150");
    await userEvent.click(screen.getByRole("button", { name: "Replace the contract" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Say why");
    expect(calls).toHaveLength(0);
    await userEvent.type(screen.getByLabelText("Why the requirements changed"), "customer accepted 150");
    await userEvent.click(screen.getByRole("button", { name: "Replace the contract" }));
    await screen.findByText(/revision 2/);
    expect(calls[0]?.arguments).toMatchObject({ replace: true, change_reason: "customer accepted 150" });
  });
});

describe("ContractSection", () => {
  const evaluation = (status: "SATISFIED" | "OPEN"): ContractEvaluateResult => ({
    workspace_dir: "study_3d",
    contract: CONTRACT,
    closure: null,
    evaluation: {
      status,
      contract_sha256: CONTRACT.contract_sha256,
      contract_revision: 1,
      title: "",
      blocking_reason: null,
      counts: { MET: status === "SATISFIED" ? 1 : 0, VIOLATED: 0, UNPROVEN: status === "SATISFIED" ? 0 : 1, MISSING: 0 },
      requirements: [
        {
          id: "stiffness",
          qoi: "stiffness_n_per_mm",
          label: "Stiffness along the load",
          unit: "N/mm",
          min: 180,
          max: 220,
          window: "180 to 220 N/mm",
          evidence: "CERTIFIED_BOUND",
          evidence_label: "the whole Tier 1.25 certified interval",
          note: "",
          value: null,
          interval: status === "SATISFIED" ? [186, 205] : [171, 196],
          scenarios: [],
          status: status === "SATISFIED" ? "MET" : "UNPROVEN",
          reason: status === "SATISFIED" ? "inside" : "the certified interval [171, 196] N/mm straddles the limit 180 N/mm",
          next_step: status === "SATISFIED" ? "" : "A finer mesh narrows the interval.",
          next_capabilities: [],
        },
      ],
      evidence: { part_check_receipt_sha256: "r".repeat(64), part_check_path: null, verdict: "PASS", verification_tier: "HYPERCIRCLE_CERTIFIED", brief_sha256: null, geometry_id: null },
      claim: { numerical_only: true, experimental_validation_tier: "UNVALIDATED", scope: "Numerical evidence only." },
      evaluation_sha256: "e".repeat(64),
    },
  });
  const withContract = project({
    contracts: [{ path: "study_3d/requirement_contract_3d.json", workspace: "study_3d", title: "", revision: 1, requirement_count: 1, contract_sha256: CONTRACT.contract_sha256, closed: false, mtime: 3 }],
  });

  it("links a window that the part cannot meet to what changes the part", async () => {
    const open = evaluation("OPEN");
    Object.assign(open.evaluation.requirements[0] ?? {}, { status: "VIOLATED", next_step: "Change the design.", next_capabilities: ["design.reshape_part_3d", "design.rank_candidates_3d"] });
    vi.stubGlobal("fetch", vi.fn(async (url: string) => (url.endsWith("/api/v1/project") ? json(withContract) : json(envelope(open)))));
    wrap(<ContractSection />);
    const list = await screen.findByRole("list", { name: "Requirements and their evidence" });
    expect(within(list).getAllByRole("link").map((l) => l.getAttribute("href"))).toEqual(["/p/design?goal=design.reshape_part_3d&part=study_3d"]);
  });

  it("shows lives as people say them, and links the solve that a window waits for", async () => {
    const open = evaluation("OPEN");
    const first = open.evaluation.requirements[0];
    if (!first) throw new Error("no requirement");
    const life = { ...first, unit: "load cycles", min: 1e6, max: null, window: "at least 1 million load cycles", interval: null };
    open.evaluation.requirements = [
      {
        ...life,
        id: "life-to-crack",
        label: "Load cycles until a crack starts",
        status: "MET",
        reason: "every scenario lies inside",
        scenarios: [
          { name: "nominal", value: null, inside: true },
          { name: "overload", value: 3.2e6, inside: true },
        ],
      },
      { ...life, id: "life", label: "Load cycles until the part breaks", value: null, status: "MET", reason: "no end", scenarios: [{ name: "nominal", value: null, inside: true }] },
      {
        ...life,
        id: "breaking-load",
        label: "Breaking load",
        unit: "times the load",
        status: "MISSING",
        reason: "not solved yet",
        next_step: "Run it.",
        next_capabilities: ["multiphysics.solve_phase_field_fracture_3d"],
      },
    ];
    vi.stubGlobal("fetch", vi.fn(async (url: string) => (url.endsWith("/api/v1/project") ? json(withContract) : json(envelope(open)))));
    wrap(<ContractSection />);
    const list = await screen.findByRole("list", { name: "Requirements and their evidence" });
    expect(within(list).getByText("at least 3.2 million load cycles")).toBeInTheDocument();
    expect(within(list).getByText(/your load No limit found, load turned up 3.2 million load cycles/)).toBeInTheDocument();
    expect(within(list).getByText("No limit found")).toBeInTheDocument();
    expect(within(list).getAllByRole("link").map((l) => l.getAttribute("href"))).toEqual(["/p/analysis?physics=multiphysics.solve_phase_field_fracture_3d"]);
  });

  it("shows an unproven window, the next step and keeps the task open", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/api/v1/project")) return json(withContract);
        if (url.includes("certify.evaluate_contract_3d/invoke")) return json(envelope(evaluation("OPEN")));
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<ContractSection />);
    const list = await screen.findByRole("list", { name: "Requirements and their evidence" });
    expect(within(list).getByText("unproven")).toBeInTheDocument();
    expect(within(list).getByText(/straddles the limit/)).toBeInTheDocument();
    expect(within(list).getByText(/finer mesh narrows/)).toBeInTheDocument();
    expect(within(list).getByRole("img", { name: /Stiffness along the load: 171 to 196 N\/mm/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Close the task" })).toBeDisabled();
    expect(screen.getByText(/0 of 1 now/)).toBeInTheDocument();
  });

  it("closes a satisfied contract and shows the closure receipt", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/api/v1/project")) return json(withContract);
        if (url.includes("certify.evaluate_contract_3d/invoke")) return json(envelope(evaluation("SATISFIED")));
        if (url.includes("certify.close_contract_3d/invoke")) {
          return json(envelope({ workspace_dir: "study_3d", closure: { closure_sha256: "f".repeat(64), part_check_receipt_sha256: "r".repeat(64) }, closure_path: "x" }));
        }
        if (url.includes("/api/")) return json([]);
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<ContractSection />);
    const close = await screen.findByRole("button", { name: "Close the task" });
    await waitFor(() => expect(close).toBeEnabled());
    await userEvent.click(close);
    expect(await screen.findByText(/Closed\. The record names/)).toBeInTheDocument();
    expect(screen.getByText(`receipt ${"f".repeat(12)}`)).toBeInTheDocument();
  });

  it("points to the Geometry page when there is no contract", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json(project())));
    wrap(<ContractSection />);
    expect(await screen.findByText("No requirement contract yet")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "State the requirements" })).toHaveAttribute("href", "/p/geometry");
  });
});
