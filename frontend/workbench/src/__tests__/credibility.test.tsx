import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { ApiError, api } from "../api/client";
import type { BandCheckSummary, CredibilityTableDoc, Envelope, EvidenceStatus, LedgerVerify, PartCheckDoc } from "../api/types";
import { BandChecks, BandRecheckPlan, BandRecheckResult } from "../components/BandChecks";
import { CredibilityTable } from "../components/CredibilityTable";
import { SignoffForm } from "../components/SignoffForm";
import { RECHECK_BANDS, checksText } from "../lib/bandChecks";
import { CREDIBILITY_TABLE } from "../lib/credibility";
import { capabilityHref, capabilityLabel } from "../lib/labels";
import { ResultView } from "../pages/ResultView";

beforeEach(() => {
  vi.spyOn(api, "capabilities").mockResolvedValue([]);
});
afterEach(() => vi.restoreAllMocks());

function show(ui: React.ReactElement, at = "/") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[at]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

const envelope = (over: Partial<Envelope>): Envelope =>
  ({ ok: true, capability: "", dry_run: false, result: null, error_code: null, artifact_paths: [], allowed_next_actions: [], ...over }) as unknown as Envelope;

// -- the credibility table ---------------------------------------------------------------------

const RECEIPT = "aa".repeat(32);
const PASSPORT_PATH = "box/certification_3d/credibility_passport.json";

function table(tested: EvidenceStatus = "NONE", receipt = RECEIPT): CredibilityTableDoc {
  return {
    standard: "ASME V&V 40-2018",
    claims: [
      { id: "part_check", text: "The part keeps a safety factor of 1.5.", result: "PASS", found: null },
      { id: "other_loads", text: "Quick answers are within 1 % of the solver.", result: "BROKEN", found: null },
    ],
    factors: [
      {
        id: "use_error",
        name: "Use error",
        group: "Verification: calculation",
        asks: "Were the inputs entered correctly?",
        status: { part_check: "PARTLY", other_loads: "AGAINST" },
        evidence: [{ claims: ["part_check"], status: "PARTLY", text: "The software checked the mesh.", source: null }],
        next: { text: "Have somebody sign it off.", capability: "governance.record_hitl_signoff" },
      },
      {
        id: "test_samples",
        name: "Test samples",
        group: "Validation: test",
        asks: "Were real parts tested?",
        status: { part_check: tested, other_loads: tested },
        evidence: tested === "NONE" ? [] : [{ claims: ["part_check"], status: tested, text: "12 readings from 1 test.", source: null }],
        next: { text: "Load a real part.", capability: "identify.calibrate_sensor_twin_3d" },
      },
    ],
    reading: tested === "NONE" ? "No test of a real part is in this project." : "One test is in this project.",
    files: [{ path: "box/certification_3d/part_check.json", sha256: receipt }],
    scope: "It is no statement of conformity.",
  };
}

const passport = (t: CredibilityTableDoc | null, sha = "bb".repeat(32)) => ({
  passport_sha256: sha,
  ...(t ? { credibility_table: t } : {}),
});

const check = (over: Partial<PartCheckDoc> = {}): PartCheckDoc =>
  ({
    receipt_sha256: RECEIPT,
    workspace_dir: "box",
    report_path: "box/certification_3d/part_check.json",
    passport_path: PASSPORT_PATH,
    credibility_passport: passport(table()),
    ...over,
  }) as unknown as PartCheckDoc;

test("the table says for each statement what is answered, what is missing and where to get it", async () => {
  vi.spyOn(api, "artifactJson").mockResolvedValue(passport(table()));
  show(<CredibilityTable check={check()} />);
  expect(await screen.findByText("No test of a real part is in this project.")).toBeInTheDocument();
  expect(screen.getByText("It is no statement of conformity.")).toBeInTheDocument();
  const statements = within(screen.getByRole("list", { name: "Statements" })).getAllByRole("listitem");
  expect(statements.map((s) => s.textContent)).toEqual([
    "passesThe part keeps a safety factor of 1.5.",
    "no longer holdsQuick answers are within 1 % of the solver.",
  ]);

  await userEvent.click(screen.getByText(/Evidence for each of the 2 credibility factors/));
  const rows = screen.getByRole("table", { name: "Evidence by credibility factor of ASME V&V 40-2018" });
  const use = within(rows).getByRole("rowheader", { name: /Use error/ }).closest("tr")!;
  expect(use).toHaveTextContent("in part");
  expect(use).toHaveTextContent("speaks against it");
  expect(use).toHaveTextContent("The software checked the mesh.");
  // The sign-off opens with the report filled in, because it counts for the bytes it names.
  expect(within(use).getByRole("link", { name: "Have somebody sign it off." })).toHaveAttribute(
    "href",
    "/p/certify?sign=box%2Fcertification_3d%2Fpart_check.json#signoff",
  );
  const tests = within(rows).getByRole("rowheader", { name: /Test samples/ }).closest("tr")!;
  expect(within(tests).getAllByText("no evidence yet")).toHaveLength(2);
});

test("evidence that came later is taken in without a new check", async () => {
  const kept = vi.spyOn(api, "artifactJson").mockResolvedValue(passport(table()));
  const invoke = vi.spyOn(api, "invoke").mockImplementation(async () => {
    kept.mockResolvedValue(passport(table("PARTLY"), "cc".repeat(32)));
    return envelope({ capability: CREDIBILITY_TABLE });
  });
  show(<CredibilityTable check={check()} />);
  await userEvent.click(await screen.findByRole("button", { name: "Update with the latest evidence" }));
  expect(await screen.findByText("One test is in this project.")).toBeInTheDocument();
  expect(invoke).toHaveBeenCalledWith(
    CREDIBILITY_TABLE,
    { workspace_dir: "box", report_path: "box/certification_3d/part_check.json" },
    false,
  );
  const download = vi.spyOn(api, "downloadArtifact").mockResolvedValue();
  await userEvent.click(screen.getByRole("button", { name: "Download as a page" }));
  expect(download).toHaveBeenCalledWith("box/certification_3d/credibility_passport.html");
});

test("a run of the table on its own shows it, not only its data", () => {
  const result = { credibility_table: table(), report_path: "box/certification_3d/part_check.json" };
  show(<ResultView env={{ ...envelope({ capability: CREDIBILITY_TABLE, result }), wall_time_s: 0.1 }} />);
  expect(screen.getByText("No test of a real part is in this project.")).toBeInTheDocument();
  expect(screen.getByRole("list", { name: "Statements" })).toBeInTheDocument();
});

test("a refusal says why the table could not be made", async () => {
  vi.spyOn(api, "artifactJson").mockResolvedValue(passport(table()));
  vi.spyOn(api, "invoke").mockResolvedValue(envelope({ ok: false, error_message: "the part was changed after this check" }));
  show(<CredibilityTable check={check()} />);
  await userEvent.click(await screen.findByRole("button", { name: "Update with the latest evidence" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("the part was changed after this check");
});

test("an earlier check keeps its own table when its folder holds a later one", async () => {
  vi.spyOn(api, "artifactJson").mockResolvedValue(passport(table("PARTLY", "dd".repeat(32))));
  show(<CredibilityTable check={check()} />);
  expect(await screen.findByText("No test of a real part is in this project.")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Update with the latest evidence" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Download as a page" })).toBeNull();
});

test("a report from before there was a table can get one", async () => {
  vi.spyOn(api, "artifactJson").mockResolvedValue(passport(null));
  show(<CredibilityTable check={check({ credibility_passport: passport(null) })} />);
  expect(await screen.findByText(/made before its evidence was sorted/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Sort the evidence" })).toBeEnabled();
});

test("a check that was refused has no table", () => {
  const { credibility_passport: _, ...refused } = check();
  const { container } = show(<CredibilityTable check={refused as PartCheckDoc} />);
  expect(container).toBeEmptyDOMElement();
});

test("the sign-off form takes the file from the address", async () => {
  const sha = vi.spyOn(api, "sha256").mockResolvedValue({ path: "", sha256: "ee".repeat(32), bytes: 1 });
  vi.spyOn(api, "project").mockRejectedValue(new ApiError(404, "NOT_FOUND", ""));
  show(<SignoffForm />, "/p/certify?sign=box%2Fcertification_3d%2Fpart_check.json");
  await waitFor(() => expect(sha).toHaveBeenCalledWith("box/certification_3d/part_check.json"));
});

// -- later checks of the error bands -----------------------------------------------------------

const summary = (over: Partial<BandCheckSummary> = {}): BandCheckSummary => ({
  bands_sha256: "ab",
  status: "NOTHING_AGAINST",
  coverage: 0.9,
  checked: { range: 6, asked: 4 },
  outside: { range: 0, asked: 0 },
  more_to_confirm: 38,
  ...over,
});

test("the counts are read out, with what they mean for the next answer", () => {
  expect(checksText(summary())).toBe(
    "10 loads solved since they were measured, none of the answers outside of a band. 38 more, all within, would confirm them anew.",
  );
  expect(checksText(summary({ status: "BROKEN", outside: { range: 1, asked: 4 } }))).toContain(
    "5 of the answers outside of a band. That is more than the bands allow, so every load is solved",
  );
  expect(checksText(summary({ status: "CONFIRMED", checked: { range: 1, asked: 0 } }))).toBe(
    "1 load solved since they were measured, none of the answers outside of a band.",
  );
});

test("the bands on a page show what the ledger holds about them, and no other bands", async () => {
  const held = { ...summary(), bands_of: "other_loads" as const, entry: 7, timestamp_utc: "" };
  vi.spyOn(api, "verifyLedger").mockResolvedValue({ ok: true, errors: [], band_checks: [held] } as LedgerVerify);
  const first = show(<BandChecks part="box" of="other_loads" bandsSha="ab" />);
  expect(await screen.findByText("bands hold so far")).toBeInTheDocument();
  first.unmount();
  show(<BandChecks part="box" of="other_loads" bandsSha="cd" />);
  expect(await screen.findByText("not checked since")).toBeInTheDocument();
});

test("a re-check shows every band, and which one no longer holds", () => {
  const band = { half_width: 0.01, largest_gap: 0.004, outside: { range: 0, asked: 0 }, broken: false };
  show(
    <BandRecheckResult
      result={{
        bands_of: "other_loads",
        meaning: "The error bands no longer hold.",
        warnings: ["Quick answers of this kind are off."],
        limits: ["Same mesh."],
        checks: summary({ status: "BROKEN" }),
        bands: [
          { ...band, band: "max_displacement_mm" },
          { ...band, band: "peak_von_mises_mpa", largest_gap: null, outside: { range: 1, asked: 4 }, broken: true },
        ],
      }}
    />,
  );
  expect(screen.getByText("Quick answers of this kind are off.")).toBeInTheDocument();
  const [, displacement, stress] = within(screen.getByRole("table")).getAllByRole("row");
  expect(displacement).toHaveTextContent("Largest displacement ± 1 %0.4 %0 of 40 of 6");
  expect(stress).toHaveTextContent("Peak stress, nodes no longer holds± 1 %no solution4 of 41 of 6");
});

test("a dry run says which loads would be solved and how long that takes", () => {
  const details = { from_asked: 4, from_range: 6, solves: 10, estimated_seconds: 12 };
  show(<BandRecheckPlan env={envelope({ capability: RECHECK_BANDS, dry_run: true, result: { details } })} />);
  expect(screen.getByText("4 that you asked before, 6 from the whole range")).toBeInTheDocument();
  expect(screen.getByText("Time it takes (estimate)")).toBeInTheDocument();
});

test("both steps have a name and a place in the Workbench", () => {
  expect(capabilityLabel(RECHECK_BANDS)).toBe("Check whether the error bands still hold");
  expect(capabilityHref(RECHECK_BANDS)).toBe("/p/surrogate#part-loads");
  expect(capabilityLabel(CREDIBILITY_TABLE)).toBe("Show how credible the part check is");
});
