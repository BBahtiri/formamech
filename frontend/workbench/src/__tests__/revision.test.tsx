import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { api } from "../api/client";
import type { Envelope, Job, PreviewMesh, Project } from "../api/types";
import { RevisionSection } from "../components/RevisionSection";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import { CHECK_REVISION, type RevisionDoc } from "../lib/revision";
import { ResultView } from "../pages/ResultView";
import fixture from "./revision.fixture.json";

vi.mock("../components/PartFaces", () => ({
  PartFaces: ({ roles }: { roles: Record<string, string> }) => <div data-testid="faces">{JSON.stringify(roles)}</div>,
}));

afterEach(() => vi.restoreAllMocks());

// A real check of a box made thinner, which no longer carries its load.
const DOC = fixture as unknown as RevisionDoc;

const envelope = (over: Partial<Envelope>): Envelope =>
  ({
    ok: true,
    capability: CHECK_REVISION,
    dry_run: false,
    result: DOC,
    error_code: null,
    allowed_next_actions: [],
    artifact_paths: [],
    receipt_sha256: "cd",
    wall_time_s: 1,
    budget: {},
    ...over,
  }) as unknown as Envelope;

function show(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

const project = (over: Partial<Project> = {}): Project =>
  ({
    name: "p",
    root: "/p",
    previews: [],
    results: [],
    stale_results: [],
    bundles: [],
    briefs: [
      { workspace: "box_rev2", status: "present", mtime: 2 },
      { workspace: "box", status: "present", mtime: 1 },
    ],
    part_checks: [
      // It passes its part check, and was still not accepted as the part.
      { workspace: "box_rev2", verdict: "PASS", path: "box_rev2/certification_3d/part_check.json", mtime: 2 },
      { workspace: "box", verdict: "PASS", path: "box/certification_3d/part_check.json", mtime: 1 },
    ],
    ...over,
  }) as unknown as Project;

test("the result says the decision, what changed, and each requirement old against new", async () => {
  vi.spyOn(api, "artifactJson").mockResolvedValue({} as PreviewMesh);
  show(<ResultView env={envelope({})} />);
  expect(screen.getByText(DOC.shape.summary)).toBeInTheDocument();
  const table = screen.getByRole("table", { name: "Requirements, old and new" });
  const safety = within(table).getByText("Safety factor").closest("tr")!;
  expect(safety).toHaveTextContent("3.3");
  expect(safety).toHaveTextContent("1.22");
  expect(safety).toHaveTextContent("fail");
  // A row to look at says why; a passed one does not.
  expect(safety).toHaveTextContent("under the briefed load");
  expect(within(table).getByText("Mass").closest("tr")).not.toHaveTextContent("briefed");
  expect(within(safety).getByRole("link", { name: capabilityLabel("design.reshape_part_3d") })).toHaveAttribute(
    "href",
    expect.stringContaining(`part=${DOC.revision_dir}`),
  );
  expect(await screen.findByTestId("faces")).toHaveTextContent('"face-0006":"added"');
});

test("a blocked check says what has to be stated, and where", () => {
  vi.spyOn(api, "artifactJson").mockResolvedValue({} as PreviewMesh);
  show(<ResultView env={envelope({ result: { ...DOC, decision: "BLOCKED", blocked_reason: "face-0002 is gone" } })} />);
  expect(screen.getByRole("alert")).toHaveTextContent("face-0002 is gone");
  expect(screen.getByRole("link", { name: /supports and loads of the new version/ })).toHaveAttribute("href", "/p/geometry");
});

test("a dry run says how many solves it takes at most and where the new version goes", () => {
  show(
    <ResultView
      env={envelope({ dry_run: true, result: { details: { estimated_solves: 12, revision_dir: "box_rev2" } } })}
    />,
  );
  expect(screen.getByText("FEM solves (estimate)")).toBeInTheDocument();
  expect(screen.getByText("12")).toBeInTheDocument();
  expect(screen.getByText(/goes to box_rev2/)).toBeInTheDocument();
});

test("choosing a file checks it against the part, not against a newer version of it", async () => {
  vi.spyOn(api, "project").mockResolvedValue(project());
  vi.spyOn(api, "files").mockResolvedValue([]);
  vi.spyOn(api, "artifactJson").mockRejectedValue(new Error("none"));
  vi.spyOn(api, "capability").mockRejectedValue(new Error("not needed"));
  vi.spyOn(api, "upload").mockResolvedValue({ path: "uploads/v2.step", bytes: 3, sha256: "ef" });
  const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ id: "j1", state: "queued" } as unknown as Job);
  vi.spyOn(api, "job").mockResolvedValue({ id: "j1", state: "running", capability: CHECK_REVISION } as unknown as Job);
  show(<RevisionSection />);
  expect(await screen.findByRole("combobox", { name: "Old version" })).toHaveValue("box");
  await userEvent.upload(screen.getByLabelText("CAD file of the new version"), new File(["x"], "v2.step"));
  await vi.waitFor(() =>
    expect(submit).toHaveBeenCalledWith(CHECK_REVISION, { workspace_dir: "box", step_path: "uploads/v2.step" }, false),
  );
});

test("an earlier check opens again without a new solve", async () => {
  vi.spyOn(api, "project").mockResolvedValue(project());
  vi.spyOn(api, "files").mockResolvedValue([
    { path: "box_rev2/certification_3d/revision_check.json", bytes: 1, mtime: 3 },
  ]);
  vi.spyOn(api, "artifactJson").mockImplementation((path: string) =>
    path.endsWith("revision_check.json") ? Promise.resolve(DOC as never) : Promise.reject(new Error("none")),
  );
  vi.spyOn(api, "capability").mockRejectedValue(new Error("not needed"));
  const submit = vi.spyOn(api, "submitJob");
  show(<RevisionSection />);
  await userEvent.click(await screen.findByRole("button", { name: "box_rev2" }));
  expect(await screen.findByRole("table", { name: "Requirements, old and new" })).toBeInTheDocument();
  expect(submit).not.toHaveBeenCalled();
});

test("without a part that has a brief there is one thing to do", async () => {
  vi.spyOn(api, "project").mockResolvedValue(project({ briefs: [], part_checks: [] }));
  vi.spyOn(api, "files").mockResolvedValue([]);
  show(<RevisionSection />);
  expect(await screen.findByRole("link", { name: "Open Geometry" })).toBeInTheDocument();
});

test("the capability has a name and leads to its section", () => {
  expect(capabilityLabel(CHECK_REVISION)).toBe("Check a new version of a part");
  expect(capabilityHref(CHECK_REVISION)).toBe("/p/certify#revision");
});
