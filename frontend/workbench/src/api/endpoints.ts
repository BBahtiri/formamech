/**
 * Every API path the app calls. A Python contract test (tests/workbench_api/
 * test_frontend_contract.py) checks each one exists in the server's OpenAPI
 * document, so a backend rename breaks CI instead of a page.
 */
export const ENDPOINTS = {
  pages: "/api/v1/pages",
  capabilities: "/api/v1/capabilities",
  capability: "/api/v1/capabilities/{name}",
  invoke: "/api/v1/capabilities/{name}/invoke",
  jobs: "/api/v1/jobs",
  job: "/api/v1/jobs/{job_id}",
  jobCancel: "/api/v1/jobs/{job_id}/cancel",
  jobEvents: "/api/v1/jobs/{job_id}/events",
  project: "/api/v1/project",
  uploads: "/api/v1/project/uploads/{filename}",
  artifact: "/api/v1/project/artifacts/{path}",
  sha256: "/api/v1/project/sha256",
  files: "/api/v1/project/files",
  measurements: "/api/v1/project/measurements",
  fields: "/api/v1/project/fields",
  validationExample: "/api/v1/examples/{kind}",
  reuseCurves: "/api/v1/reuse/curves",
  ledger: "/api/v1/ledger",
  ledgerVerify: "/api/v1/ledger/verify",
  ledgerLineage: "/api/v1/ledger/lineage",
  runs: "/api/v1/runs",
  run: "/api/v1/runs/{entry_sha256}",
  session: "/api/v1/session",
  sessionBudget: "/api/v1/session/budget",
  doctor: "/api/v1/doctor",
  referenceSolvers: "/api/v1/reference-solvers",
  planCheck: "/api/v1/plan/check",
  robotStatus: "/api/v1/robot/status",
} as const;

export function fill(template: string, params: Record<string, string>): string {
  return template.replace(/\{(\w+)\}/g, (_, key: string) =>
    encodeURIComponent(params[key] ?? ""),
  );
}
