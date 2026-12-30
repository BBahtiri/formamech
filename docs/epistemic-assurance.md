# Epistemic Assurance, PI-CP & CLPM Governance

FormaMech treats trustworthy Physics AI as an explicit engineering contract
rather than an opaque scalar confidence score. Every qualification dossier,
prediction interval, and continual-learning promotion is governed by six
orthogonal assurance layers and tamper-evident RFC 8785 SHA-256 receipts.

## 1. Six Orthogonal Epistemic Assurance Layers

Every external and internal qualification dossier explicitly separates:

1. **Numerical Verification:** Agreement with a declared discrete reference
   solver (mesh convergence, dual-backend parity, Newton equilibrium residual,
   DWR adjoint error attribution). Numerical claim levels are strictly capped
   at `ClaimLevel.HOLDOUT_VERIFIED` in the byte-frozen verification status
   module.
2. **Experimental Validation:** Comparison against blind physical measurements
   (DIC, fiber-optic strains, thermocouples, load cells, synchrotron X-ray)
   with quantified experimental uncertainty
   $u_{\mathrm{val}} = \sqrt{u_{\mathrm{num}}^2 + u_{\mathrm{input}}^2 + u_{\mathrm{exp}}^2}$
   per ASME V&V 10 (`validate.experimental_vv10`). Numerical verification alone
   always remains `ExperimentalValidationTier.UNVALIDATED`.
3. **Statistical Coverage (PI-CP & conservative one-sided bounds):** Finite-sample marginal coverage
   $\mathbb{P}(y_{\mathrm{new}} \in C(x_{\mathrm{new}})) \ge 1 - \alpha$
   under **exchangeability** of calibration and test inputs, audited with exact
   beta-binomial acceptance tests. This is a statistical marginal guarantee,
   *not* a worst-case deterministic bound; out-of-distribution (OOD) inputs
   trigger an explicit exchangeability warning and fail-closed FEM escalation.
   For answers about your own part, `surrogate.recheck_bands_3d` goes on checking the
   coverage with new solves, in a way that allows any number of looks
   ([Do the bands still hold?](quick-answers.md#do-the-bands-still-hold)).
4. **Physical Admissibility:** Structural invariants checked on predicted
   states ($\det F > 0$, exact Dirichlet compliance, non-negative dissipation
   $\dot{\mathcal{D}} \ge 0$, zero contact interpenetration).
5. **Formal Mathematical Guarantees:** Worst-case deterministic bounds (e.g.,
   certified coercive DWR upper bounds or formal forward-invariance proofs).
   Statistical conformal intervals never assert formal worst-case proofs.
6. **Regulatory Certification (Explicit Non-Claim):** FormaMech generates
   hash-pinned evidence structured after **ASME V&V 10**, **ASME V&V 40**,
   the unpublished **draft SAE ARP6983 / EUROCAE ED-324**, the **EU AI Act Annex IV**
   documentation list, and emerging **ASME VVUQ 70** practices, but **never claims
   regulatory certification, compliance or authority sign-off** (FDA, EASA, FAA,
   ISO 26262). ARP6983 / ED-324 is still a draft (EUROCAE WG-114 lists ED-324 as
   "Draft", target publication 31 Dec 2026), so FormaMech's one-sided bounds are
   *informed by* it and no result is reported as passing it. The Annex IV export is
   a documentation template, not a conformity assessment.

---

## 2. Physics-Informed Conformal Prediction (PI-CP)

Located in `piginot.bounds.picp` (NumPy-only, zero FEM/Torch runtime
dependencies), `PhysicsInformedConformalCalibrator` couples split conformal
prediction with local PDE / equilibrium / DWR residual norms $R(x) \ge 0$:

$$
s_i(x) = \frac{|y_i(x) - f_\theta(x)|}{1 + \lambda \, R_i(x) / r_{\mathrm{scale}}},
\qquad
C(x) = f_\theta(x) \pm q_{1-\alpha}\!\left(1 + \lambda \, \frac{R(x)}{r_{\mathrm{scale}}}\right).
$$

- **Exact $\lambda = 0$ backward compatibility:** Setting `lam=0.0` recovers
  standard split conformal prediction (`split_conformal_bound`) identically.
- **Spatially adaptive two-sided & draft ARP6983/ED-324 one-sided bounds:** Tightens bands in
  low-residual interior zones and widens them at stress concentrations or
  high-residual regions, while simultaneously calibrating conservative one-sided
  draft ARP6983/ED-324 upper shifts protecting against peak underprediction.
- **Pointwise and functional modes:** Supports both 1D sample-level
  (`PicpMode.POINTWISE`) and 2D simultaneous field-level
  (`PicpMode.FUNCTIONAL`, per-case supremum score) exchangeability.
- **Validation-only $\lambda$ tuning:** `tune_lambda()` grid-searches
  $\lambda \ge 0$ strictly on a held-out validation split (never peeking at
  blind holdout) subject to a configurable width-inflation cap.
- **Fail-closed FEM guard trigger:** `predict_intervals(..., tolerance=..., ood_flags=...)`
  automatically flags `escalate_to_fem = (half_width > tolerance) | ood_flagged`
  and raises `exchangeability_warning=True` whenever OOD inputs appear.

---

## 3. Model-Agnostic External Surrogate Qualification

Any engineer running a PyTorch, NVIDIA PhysicsNeMo, Transolver, or custom
surrogate can qualify predictions with FormaMech in a few lines of Python or
from the CLI without migrating their model architecture. For a part in a
FormaMech project, [check your own model against the solver](check-your-own-model.md)
instead: FormaMech writes the load cases, solves the references and computes the
residuals itself. To bring your own references:

```python
from piginot.qualify import (
    ExternalQualificationPolicy,
    ExternalSurrogateMetadata,
    qualify_external_surrogate,
)

dossier = qualify_external_surrogate(
    metadata=ExternalSurrogateMetadata(
        model_name="my-surrogate-v1",
        framework="physicsnemo",
        qoi_name="von_mises_stress",
        unit="MPa",
    ),
    y_cal_true=y_cal,
    y_cal_pred=pred_cal,
    r_cal=res_cal,
    y_holdout_true=y_ho,
    y_holdout_pred=pred_ho,
    r_holdout=res_ho,
    policy=ExternalQualificationPolicy(alpha=0.10, lam=1.0, tolerance=5.0),
)
dossier.save("qualification_out")
```

### CLI & MCP Usage

```bash
# Run PI-CP external qualification and emit JSON + Markdown dossiers
formamech qualify external study_input.json --output .formamech-runs/picp-dossier

# Verify RFC 8785 SHA-256 tamper integrity of a saved dossier
formamech qualify verify-external .formamech-runs/picp-dossier/external-qualification-dossier.json

# Invoke through the Universal Agent Harness / MCP server
formamech agent invoke validate.qualify_external_picp \
  --workspace .formamech-runs/agent-ws \
  --args-json '{"input_path":"study_input.json","output_dir":"picp_out"}'
```

---

## 4. Governed Continual Qualification Loop (CLPM) over CLI & MCP

FormaMech exposes its fail-closed `ContinualQualificationLoop` state machine
(`OBSERVING -> COLLECTING_FALLBACKS -> REPLAY_CURATED -> ADAPTING -> SHADOW_QUALIFYING -> PROMOTED | ROLLED_BACK`)
directly through the CLI and the sandboxed Agent Harness / MCP server:

- **`governance.continual_status`** / `formamech continual status`: Verifies
  `SignedAuditLedger` SHA-256 chain integrity and reports `ShardedMeshDataset3D`
  split counts and fallback backlog.
- **`governance.continual_query_fallbacks`** / `formamech continual query-fallbacks`:
  Lists queued `FEM_FALLBACK` and `OOD_REFUSED` ledger events and checks
  readiness against `min_fallbacks_to_trigger`.
- **`governance.continual_run_cycle`** / `formamech continual run-cycle`:
  Executes one governed shadow qualification cycle enforcing:
  - Fail-closed `SignedAuditLedger` hash-chain integrity (never appends to a
    corrupt chain),
  - `ShardedMeshDataset3D` zero-leakage split lock (refuses `HOLDOUT` leakage),
  - Zero frozen-`HOLDOUT` regression and finite/non-negative metric guards,
  - Optional cryptographic senior-engineer HITL signoff
    (`require_hitl_signoff=True` + `hitl_signoff_path`),
  - Atomic active-checkpoint pointer promotion or deterministic rollback with
    shadow directory cleanup and RFC 8785 receipt logging.

```bash
# 1) Preflight audit ledger & fallback backlog
formamech continual query-fallbacks --ledger audit-ledger.jsonl

# 2) Execute one fail-closed CLPM promotion / rollback cycle
formamech continual run-cycle \
  --cycle-id cycle-2026-12 \
  --active-checkpoint ckpt-v1 \
  --ledger audit-ledger.jsonl \
  --dataset dataset-3d \
  --workdir clpm-workdir \
  --solved-fallbacks solved_fallbacks.json \
  --shadow-evaluation shadow_eval.json
```
