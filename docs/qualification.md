# Continuous Model Qualification and Deployment Gates

FormaMech separates **model training** from **numerical model qualification**.
Newly compiled CAD candidates default to `claim_level = "NOT_VERIFIED"` and do
not inherit verification evidence from shipped specimen bundles. The
qualification pipeline (`formamech qualify`) turns FormaMech's verification
components into a repeatable, fail-closed engineering lifecycle.

> **Epistemic scope (ASME V&V 10):** Qualification establishes *numerical
> verification against a declared discrete FEM reference within the approved
> parameter envelope*. It does not constitute experimental validation, physical
> specimen certification, or regulatory approval.

## 1. Qualification lifecycle

```mermaid
flowchart LR
    B["Candidate Bundle"] --> P["QualificationPolicy JSON"]
    P --> Q["formamech qualify run"]
    Q --> R["Verification Families & reduce_families"]
    R -->|"All required PASS"| M["QUALIFIED Manifest + CAD Calibration"]
    R -->|"Any required FAIL/NOT_RUN"| F["NOT_QUALIFIED (Exit 3)"]
    M --> G["DeploymentGate (predict / export / MCP)"]
```

Every qualification run evaluates seven auditable families and reduces them
fail-closed through `piginot.verification.reducer.reduce_families`:

1. **`integrity`**: Verifies bundle manifest SHA-256 and file digests.
2. **`partition_hygiene`**: Enforces non-empty evaluation partitions and zero
   canonical-fingerprint overlap across `TRAIN`, `DEV`, and `HOLDOUT`.
3. **`admissibility`**: Runs Tier 0 zero-FEM checks (`det F > floor`, finite
   fields, exact Dirichlet compliance) across all evaluated cases.
4. **`fem_accuracy_dev`**: Compares displacement rel-$L_2$, recovered first-Piola
   stress rel-$L_2$, and declared QoIs against authoritative converged FEM solves.
5. **`calibration`**: Fits a bundle-bound split-conformal + functional-band
   `CadCalibrationRecord` strictly on `DEV` cases (and checks empirical
   coverage on `HOLDOUT` when configured).
6. **`dwr_trust`**: Verifies live goal-oriented DWR adjoint effectivities against
   true FEM QoI errors on `DEV`.
7. **`holdout_verification`**: Required when `target_claim_level` is
   `HOLDOUT_VERIFIED`; re-evaluates field and QoI accuracy tolerances on unseen
   `HOLDOUT` cases.

## 2. Running qualification from the CLI

Run qualification with a built-in preset (`dev` or `holdout`) or a custom
`formamech.qualification-policy-v1` JSON file:

```text
formamech qualify run bundles/notched-v1-cp-freeze \
  --preset dev \
  --sample-dev 9 \
  --backend torch-fem \
  --output .formamech-runs/qual-notched
```

Outputs written to `--output`:

- `qualification-manifest.json` — RFC 8785 canonical, SHA-256-bound evidence
  manifest (`formamech.qualification-manifest-v1`).
- `qualification-report.md` — Audit-ready Markdown dossier.
- `cad-calibration.json` — Split-conformal & functional-band sidecar fitted on
  `DEV`.

Pass `--emit-qualified-bundle <dest>` to also write a newly hashed bundle copy
carrying the granted claim level (`DEVELOPMENT_VERIFIED` or `HOLDOUT_VERIFIED`,
never above `HOLDOUT_VERIFIED`). If qualification fails, no promoted bundle is
emitted and the CLI exits with code `3`.

To run qualification automatically after `formamech compile`:

```text
formamech compile \
  --spec inputs/problem.json \
  --config inputs/config.json \
  --output run \
  --qualify-policy policy.json
```

## 3. Enforcing deployment gates

Verify a bundle against its qualification manifest:

```text
formamech qualify verify bundles/notched-v1-cp-freeze \
  --manifest .formamech-runs/qual-notched/qualification-manifest.json \
  --min-claim DEVELOPMENT_VERIFIED
```

Enforce the same fail-closed gate during serving, export, and MCP execution:

- `formamech predict <bundle> --request req.json --require-qualified --qualification-manifest manifest.json`
- `formamech export fmu <bundle> --output model.fmu --require-qualified --qualification-manifest manifest.json`
- `formamech export onnx <bundle> --output model.onnx --require-qualified --qualification-manifest manifest.json`
- `formamech mcp serve --workspace . --require-qualified` (and the
  `verify_qualification` MCP tool)

## 4. CI regression detection

Compare an older and newer qualification manifest to flag verdict downgrades,
claim-level downgrades, family regressions, or metric degradation:

```text
formamech qualify diff old/qualification-manifest.json new/qualification-manifest.json --output diff.json
```

Exits with code `0` when no regression is detected and code `3` on regression.

## 5. Python API & container usage

```python
from formamech.qualify import (
    QualificationPolicy,
    diff_qualification_manifests,
    run_qualification,
    verify_qualification_manifest,
)

policy = QualificationPolicy.default_holdout_policy()
manifest = run_qualification(
    bundle_dir="bundles/notched-v1-cp-freeze",
    policy=policy,
    output_dir=".formamech-runs/qual-notched",
    backend_name="torch-fem",
)
print(manifest.verdict, manifest.granted_claim_level)
```

For reproducible CI/CD execution, build the included headless container image
(`docker/Dockerfile`):

```text
docker build -f docker/Dockerfile -t formamech-cli .
docker run --rm -v "$(pwd):/work" -w /work formamech-cli qualify verify bundles/notched-v1-cp-freeze --manifest .formamech-runs/qual-notched/qualification-manifest.json
```

## Reuse economics after a revision

`N*` tells you when a trained surrogate pays for itself. After a parameter,
boundary-operator, or geometry change the harder question is whether to serve,
adapt with test-time LoRA, retrain, or just run exact FEM for the queries you
still expect. `piginot.verification.amortization.reuse_decision` answers it:

| Path | Total cost for `Q` queries |
| --- | --- |
| Exact FEM | `Q * T_FEM` |
| Test-time LoRA | `N_cal * T_FEM + Q * (T_lora + T_infer + p_rollback * T_FEM + (1 - p_rollback) * r_f * T_FEM)` |
| Retrain | `T_retrain + N_cal * T_FEM + Q * (T_infer + r_f * T_FEM)` |
| Serve (no revision only) | `Q * (T_infer + r_f * T_FEM)` |

`r_f` (`fem_fallback_rate`) is the share of served predictions whose check
refuses them, so they are solved again with exact FEM: each pays the prediction
and the solve. Left at `0`, the costs assume every prediction is served, which
overstates the saving whenever the funnel refuses some. Ties resolve to exact
FEM. The decision also reports each path's break-even query count (`None` if it
never beats FEM).

The same rate enters the surrogate's own break-even count,
`N* = (T_train + N_cal * T_FEM) / ((1 - r_f) * T_FEM - T_infer)`. An external
qualification (`formamech qualify external`) uses its PI-CP holdout's
escalation rate as `r_f`, so the dossier, FormaBench's economics axis and the
Workbench's *pays off after* line count the queries sent back to the solver.
When `(1 - r_f) * T_FEM <= T_infer` the surrogate never pays off: `N*` is
`None` and `breaks_even` is `false`. `surrogate.estimate_archive_breakeven`
takes the same rate as `fem_fallback_rate`, and the Workbench's revision reuse
gate has a *Sent back to FEM (%)* field.

The same logic is available everywhere:

- Python: `reuse_decision(ReuseCosts(...), revision=..., expected_queries=...)`.
- MCP / CLI / tool export: `governance.decide_reuse`.
- Enforcement: pass `reuse_gate` (the same object) to any training capability and the
  harness refuses with `BREAK_EVEN_NOT_MET` when exact FEM is cheaper; set
  `reuse_costs` and `expected_queries` on `ContinualQualificationConfig` to gate the
  continual loop; pass `reuse=` to `adapt_operator_at_test_time`.
- Browser: Workbench, Showcase explorer, "Revision Reuse Gate" tab.
- Records: the decision lands in the cycle receipt, `DesignPopulationPackage.reuse_decision`
  and the qualification report.


## One-pass material identification (`identify.amortized_material`)

A trained amortized operator maps DIC frames and reaction forces to a polyconvex hyperelastic
law in one forward pass. The harness capability returns the admissibility checks (stress-free
reference, objectivity) and a uniaxial response curve; the Workbench shows the same record in
Showcase tab 7. Claims stay `UNVALIDATED` until a blind physical holdout passes
(`validate.experimental_vv10`). On the EUCLID Isihara dataset (synthetic FEM with DIC noise) the
blind stress error was 4.8% against 27.5% for the untrained template.
