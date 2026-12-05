---
name: formamech-agent
description: Operate FormaMech's full verified solid mechanics, 3D FEM, multiphysics, neural operator, generative design, and ASME V&V 10 platform via the Universal Agent Harness (MCP, CLI, or Python SDK).
---

# FormaMech Agent Harness Skill

Use this skill whenever an engineering task requires 2D/3D CAD import, finite-strain FEM, multiphysics (shells, buckling, dynamics, plasticity, thermo-mechanics, modal, contact), neural surrogate training/serving, generative topology/shape optimization, CAE archive ingestion, or experimental ASME V&V 10 validation.

## Standard Autonomous Workflow

1. **Discover capabilities progressively:**
   - MCP: call `discover_capabilities` (optionally with `domain` in `discover|cad|fem|multiphysics|surrogate|optimize|ingest_validate|export|governance`).
   - CLI: `formamech agent capabilities --domain <domain>`.
2. **Inspect exact schema before invoking:**
   - MCP: `describe_capability({"name": "<capability>"})`.
   - CLI: `formamech agent describe <capability>`.
3. **Dry-run costly solves/training when uncertain:**
   - Pass `"dry_run": true` to verify argument types and remaining FEM/epoch budget before execution.
4. **Execute & Chain Verified Steps:**
   - Every invocation appends a SHA-256 hash-chained entry to `.formamech-agent/ledger.jsonl` and returns a structured `HarnessEnvelope` with `receipt_sha256`, `artifact_paths`, `budget`, and `allowed_next_actions`.
5. **Verify Before Reporting:**
   - Call `governance.verify_session_ledger` (and `governance.verify_receipt` when serving bundles) before presenting final engineering numbers or exported `.vtu`/`.glb`/`.fmu` artifacts.
   - Always state epistemic scope explicitly: numerical FEM verification (`ClaimLevel`) vs. physical coupon validation (`ExperimentalValidationTier`).

## Resource & Epistemic Safety Guards (CloakFEM Circuit-Breaker)

- **Pre-Assembly Mesh Pathology Refusal:** All 3D/2D FEM invocations inspect tetrahedral/triangular signed measure, aspect ratio (`max_mesh_aspect_ratio`), and minimum dihedral angle (`min_dihedral_angle_deg`) before allocating stiffness matrices. On `PATHOLOGICAL_MESH_REFUSED`, coarsen or remesh the geometry rather than retrying the same degenerate mesh.
- **Per-Call Wall-Time, RSS & Conditioning Ceilings:** Every capability runs under bounded per-call wall-time (`max_call_wall_time_s`), RSS (`max_call_rss_mb`), and sparse conditioning checks (`max_estimated_condition_number`). On `CALL_RESOURCE_LIMIT`, reduce DOFs or split the sweep.
- **Epistemic Firewall:** Tool calls can **never** pass `claim_level`, `experimental_validation_tier`, or `bypass_*` keys (`EPISTEMIC_ELEVATION_FORBIDDEN`). Verification tiers are strictly solver-computed read-only outputs; physical validation requires running `validate.experimental_vv10` against blind physical coupon holdouts.
